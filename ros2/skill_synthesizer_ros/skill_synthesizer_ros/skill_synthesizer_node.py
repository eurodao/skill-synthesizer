# Copyright 2026 euroDAO
# SPDX-License-Identifier: GPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3 of the License.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


from __future__ import annotations

import json
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import get_rmw_implementation_identifier
from skill_interfaces.action import SynthesizeSkill
from skill_interfaces.msg import DraftReady, SynthesisProgress
from skill_recorder_ros.pipeline_import import PipelineImportError, activate_pipeline_venv

STOP_WAIT_S = 12.0
SHUTDOWN_POLL_S = 0.5


class SynthesizerStartupError(RuntimeError):
    pass


class SkillSynthesizerNode(Node):
    def __init__(self, *, parameter_overrides: list[Parameter] | None = None) -> None:
        super().__init__("skill_synthesizer", parameter_overrides=parameter_overrides)
        for name, default in (
            ("task_class", ""),
            ("model_config", ""),
            ("catalog", ""),
            ("model_policy", ""),
            ("drafts_folder", ""),
            ("pipeline_venv", ""),
            ("allow_fake", False),
        ):
            self.declare_parameter(name, default)
        activate_pipeline_venv(self._text("pipeline_venv"))
        try:
            from skill_synthesizer.api import (
                DeploymentSettings,
                SynthesisError,
                known_parts,
                synthesize_skill_draft_from_demo,
            )
            from skill_synthesizer.segmenter.service_clients import check_synthesis_services
            from skill_synthesizer.task_domains.registry import DEFAULT_TASK_CLASS
        except ImportError as exc:
            raise PipelineImportError(
                "import skill_synthesizer failed. Set ROS parameter pipeline_venv or "
                "SKILL_PIPELINE_VENV to this repository's uv venv. "
                f"Original error: {exc}"
            ) from exc
        for name in ("model_config", "drafts_folder", "catalog"):
            if not self._text(name):
                raise SynthesizerStartupError(f"parameter {name} must be set")
        self._allow_fake = self.get_parameter("allow_fake").get_parameter_value().bool_value
        try:
            self._ai_models = DeploymentSettings.from_yaml(
                Path(self._text("model_config")).expanduser(),
                Path(self._text("model_policy")).expanduser()
                if self._text("model_policy") else None,
            )
            check_synthesis_services(self._ai_models, allow_fake=self._allow_fake)
        except Exception as exc:
            raise SynthesizerStartupError(f"model_config cannot be used: {exc}") from exc
        self._task_class = self._text("task_class") or DEFAULT_TASK_CLASS
        self._known_parts = known_parts
        self._synthesize = synthesize_skill_draft_from_demo
        self._synthesis_error = SynthesisError
        self._drafts_folder = Path(self._text("drafts_folder")).expanduser()

        self._stop = threading.Event()
        self._busy = False
        self._busy_lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._progress_pub = self.create_publisher(
            SynthesisProgress, "~/progress", _qos(10, DurabilityPolicy.VOLATILE)
        )
        self._draft_ready_pub = self.create_publisher(
            DraftReady, "~/draft_ready", _qos(1, DurabilityPolicy.TRANSIENT_LOCAL)
        )
        self._action_server = ActionServer(
            self,
            SynthesizeSkill,
            "~/synthesize",
            execute_callback=self._execute_callback,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=ReentrantCallbackGroup(),
        )
        self.get_logger().info(
            f"skill_synthesizer ready: rmw={get_rmw_implementation_identifier()} "
            f"task_class={self._task_class} drafts_folder={self._drafts_folder}"
        )

    def interrupt_synthesis(self) -> None:
        self._stop.set()
        self._idle.wait(STOP_WAIT_S)

    def _text(self, name: str) -> str:
        return str(self.get_parameter(name).value).strip()

    def _goal_callback(self, _request: object) -> GoalResponse:
        with self._busy_lock:
            if self._busy:
                self.get_logger().error("rejecting goal: a synthesis is already running")
                return GoalResponse.REJECT
            self._busy = True
            self._stop.clear()
            self._idle.clear()
            return GoalResponse.ACCEPT

    def _cancel_callback(self, _goal_handle: object) -> CancelResponse:
        self._stop.set()
        return CancelResponse.ACCEPT

    def _execute_callback(self, goal_handle: ServerGoalHandle) -> SynthesizeSkill.Result:
        try:
            return self._execute(goal_handle)
        finally:
            with self._busy_lock:
                self._busy = False
            self._idle.set()

    def _execute(self, goal_handle: ServerGoalHandle) -> SynthesizeSkill.Result:
        result = SynthesizeSkill.Result()
        try:
            catalog = self._text("catalog")
            if not catalog:
                raise ValueError("Set the ROS parameter catalog to a parts catalog path")
            parts = self._known_parts(Path(catalog).expanduser())
            draft = self._synthesize(
                goal_handle.request.demo_folder,
                task_class=self._task_class,
                catalog=parts,
                ai_models=self._ai_models,
                allow_fake=self._allow_fake,
                drafts_folder=self._drafts_folder,
                stop_event=self._stop,
                on_progress=lambda state: self._emit(goal_handle, state, state),
            )
            draft_file = Path(draft["draft_file"])
            skillspec_json = draft_file.read_text(encoding="utf-8")
        except Exception as exc:
            stopped = isinstance(exc, self._synthesis_error) and exc.code == "stopped"
            result.job_outcome = "STOPPED" if stopped else "FAILED"
            result.message = str(exc)
            self._emit(goal_handle, result.job_outcome, result.message)
            if self.context.ok():
                if stopped and goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
            return result

        result.success = True
        result.skill_id = draft["skill_id"]
        result.version = draft["version"]
        result.draft_uri = draft_file.as_uri()
        result.skillspec_json = skillspec_json
        result.needs_attention_json = json.dumps(draft["needs_attention"], ensure_ascii=False)
        result.job_outcome = "DONE"
        result.message = f"{len(draft['needs_attention'])} places need a person to look at"
        self._draft_ready_pub.publish(
            DraftReady(
                skill_id=result.skill_id, version=result.version, draft_uri=result.draft_uri
            )
        )
        self._emit(goal_handle, "DONE", result.message)
        goal_handle.succeed()
        return result

    def _emit(self, goal_handle: ServerGoalHandle, job_state: str, message: str) -> None:
        self.get_logger().info(f"[{job_state}] {message}")
        if not self.context.ok():
            return
        goal_handle.publish_feedback(
            SynthesizeSkill.Feedback(job_state=job_state, message=message)
        )
        stamp = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        self._progress_pub.publish(
            SynthesisProgress(job_state=job_state, message=message, stamp_iso=stamp)
        )


def _qos(depth: int, durability: DurabilityPolicy) -> QoSProfile:
    return QoSProfile(
        depth=depth,
        history=HistoryPolicy.KEEP_LAST,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=durability,
    )


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    try:
        node = SkillSynthesizerNode()
    except (PipelineImportError, SynthesizerStartupError) as exc:
        print(str(exc), file=sys.stderr)
        rclpy.try_shutdown()
        raise SystemExit(1) from exc
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        while rclpy.ok():
            executor.spin_once(timeout_sec=SHUTDOWN_POLL_S)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.interrupt_synthesis()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
