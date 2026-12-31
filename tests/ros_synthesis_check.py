import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from skill_interfaces.action import SynthesizeSkill
from skill_synthesizer_ros.skill_synthesizer_node import SkillSynthesizerNode
from synthesis_samples import make_demo, model_server, write_fake_models, write_server_models


@contextmanager
def synthesis(tmp_path, models, policy=None, *, allow_fake=False):
    demo = make_demo(tmp_path)
    parameters = {
        "catalog": Path(__file__).parents[1] / "examples/catalog.json",
        "model_config": models, "model_policy": policy or "",
        "drafts_folder": tmp_path / "drafts", "pipeline_venv": sys.prefix,
    }
    rclpy.init()
    shell = SkillSynthesizerNode(parameter_overrides=[
        *(Parameter(name, value=str(value)) for name, value in parameters.items()),
        Parameter("allow_fake", value=allow_fake),
    ])
    caller = rclpy.create_node("draft_caller")
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(shell)
    executor.add_node(caller)
    try:
        client = ActionClient(caller, SynthesizeSkill, "/skill_synthesizer/synthesize")
        assert client.wait_for_server(timeout_sec=5)
        goal = client.send_goal_async(SynthesizeSkill.Goal(demo_folder=str(demo)))
        executor.spin_until_future_complete(goal, timeout_sec=5)
        assert goal.result().accepted
        yield executor, goal.result(), goal.result().get_result_async()
    finally:
        shell.interrupt_synthesis()
        executor.shutdown()
        caller.destroy_node()
        shell.destroy_node()
        rclpy.shutdown()


def test_synthesis_saves_the_returned_draft(tmp_path):
    with synthesis(tmp_path, write_fake_models(tmp_path / "fake.yaml"), allow_fake=True) as (executor, _, result):
        executor.spin_until_future_complete(result, timeout_sec=30)
        answer = result.result()
        assert answer.status == GoalStatus.STATUS_SUCCEEDED, answer
        assert answer.result.success and answer.result.job_outcome == "DONE"
        saved = Path(answer.result.draft_uri.removeprefix("file://"))
        assert json.loads(saved.read_text()) == json.loads(answer.result.skillspec_json)


def test_cancel_synthesis_leaves_no_draft(tmp_path):
    with model_server(hang_on="perceive") as server:
        settings = write_server_models(tmp_path / "server.yaml", server.url)
        with synthesis(tmp_path, *settings, allow_fake=True) as (executor, handle, result):
            deadline = time.monotonic() + 30
            while not server.hanging.is_set():
                executor.spin_once(timeout_sec=0.02)
                assert not result.done(), result.result()
                assert time.monotonic() < deadline
            executor.spin_until_future_complete(handle.cancel_goal_async(), timeout_sec=5)
            executor.spin_until_future_complete(result, timeout_sec=10)
            assert result.result().status == GoalStatus.STATUS_CANCELED
            assert result.result().result.job_outcome == "STOPPED"
            assert not (tmp_path / "drafts").exists()
