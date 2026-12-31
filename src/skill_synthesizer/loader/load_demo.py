from __future__ import annotations

from pathlib import Path
from typing import Literal

from skill_format.path_ref import encode_record_path
from skill_format.skill_data import ClockSync
from skill_recorder.demo_format.demo_manifest import ManifestData
from skill_recorder.demo_format.learning_modes import required_roles_for
from skill_recorder.demo_format.workspace import WorkspaceRootNotFoundError, find_workspace_root

from skill_synthesizer.ai_models.model_call_types import Frame
from skill_synthesizer.synthesis_format.synced_demo import (
    AudioTrack,
    DemoProvenance,
    SyncedDemo,
    Timeline,
    TrajectorySamples,
)

from .raw_samples import SampleReader
from .streams import AUDIO_KEY, AlignmentContext, default_stream_plugins
from .sync_settings import SyncSettings


def load_synced_demo(
    *,
    manifest: ManifestData,
    sync_settings: SyncSettings,
    reader: SampleReader,
    store_root: str | Path | None = None,
    ws_root: str | Path | None = None,
) -> SyncedDemo:
    """Align the source streams to one timeline and require the streams specified by the learning mode."""
    roles = sync_settings.roles
    mode = manifest["learning_mode"]

    required = required_roles_for(mode)
    missing_settings = required - set(roles)
    if missing_settings:
        raise ValueError(
            f"SyncSettings for learning mode {mode!r} is missing roles {sorted(missing_settings)}. "
            f"Configured roles: {sorted(roles)}. Required roles: {sorted(required)}"
        )

    streams = reader.read_streams(roles)

    empty_required = sorted(r for r in required if not streams.get(r))
    if empty_required:
        raise ValueError(
            f"Learning mode {mode!r} has no samples for required roles: {empty_required}"
            f" (reader={type(reader).__name__})"
        )

    # The first stream processor that accepts the role collects its samples.
    plugins = default_stream_plugins()
    for role in roles:
        samples = streams.get(role, [])
        if not samples:
            continue
        for plugin in plugins:
            if plugin.matches(samples):
                plugin.ingest(roles[role], samples)
                break

    all_times: list[float] = []
    for plugin in plugins:
        all_times.extend(plugin.sample_times())
    if not all_times:
        raise ValueError("Cannot build a timeline without samples")

    t_start = min(all_times)
    t_end = max(all_times)
    duration = max(0.0, t_end - t_start)

    hz = sync_settings.sync_rate_hz
    if hz <= 0:
        raise ValueError(f"sync_rate_hz must be positive, got {hz}")
    n_steps = int(round(duration * hz))
    grid_rel: list[float] = [k / hz for k in range(n_steps + 1)]
    offset_s = sync_settings.offset_ms / 1000.0
    ctx = AlignmentContext(t_start=t_start, grid_rel=grid_rel, offset=offset_s)

    video: list[Frame] = []
    audio: AudioTrack | None = None
    trajectory: TrajectorySamples | None = None
    signals_index: list[str] = []
    for plugin in plugins:
        contribution = plugin.finalize(ctx)
        if contribution.video is not None:
            video = contribution.video
        if contribution.audio is not None:
            audio = contribution.audio
        if contribution.trajectory is not None:
            trajectory = contribution.trajectory
        signals_index.extend(contribution.signal_topics)

    # A stream can have samples but lack any usable audio chunks.
    if audio is None:
        raise ValueError(
            f"The required audio stream has no {AUDIO_KEY!r} "
            "chunk payload"
        )

    timeline = Timeline(
        sync_rate_hz=hz,
        t_start=0.0,
        t_end=round(duration, 9),
        duration_s=round(duration, 9),
    )

    provenance = _build_provenance(
        manifest,
        sync_settings,
        demo_origin=reader.demo_origin,
        store_root=store_root,
        ws_root=ws_root,
    )

    # Without tf_static, camera extrinsics need calibration.
    quality_warnings: list[str] = []
    if "tf_static" not in roles:
        quality_warnings.append(
            "tf_static was not recorded. Camera extrinsics require calibration"
        )

    return SyncedDemo(
        timeline=timeline,
        video=video,
        trajectory=trajectory,
        signals_index=signals_index,
        audio=audio,
        provenance=provenance,
        warnings=quality_warnings,
    )


def _build_provenance(
    manifest: ManifestData,
    sync_settings: SyncSettings,
    *,
    demo_origin: Literal["recorded", "procedural"],
    store_root: str | Path | None = None,
    ws_root: str | Path | None = None,
) -> DemoProvenance:
    """Build provenance from the manifest and synchronization settings."""
    bag = manifest["bag"]
    bag_path = bag["path"] or bag.get("uri")
    if not bag_path or not bag_path.strip():
        raise ValueError(
            "manifest.bag requires path or uri ("
            f"demo_id={manifest['demo_id']!r})"
        )
    bag_uri = bag.get("uri")

    rec = manifest["recorder"]
    recorder = rec["name"]
    if not recorder.strip():
        raise ValueError(
            "manifest.recorder requires a name ("
            f"demo_id={manifest['demo_id']!r})"
        )

    mc = manifest["clock"]
    clock = ClockSync(authority=mc.get("time_authority") or "header_stamp")
    if source := mc.get("sync_source") or sync_settings.topic_for(sync_settings.master_clock):
        clock["source"] = source
    if "max_observed_skew_ms" in mc:
        clock["max_skew_ms"] = mc["max_observed_skew_ms"]

    resolved_ws = ws_root
    if resolved_ws is None:
        try:
            resolved_ws = find_workspace_root()
        except WorkspaceRootNotFoundError:
            resolved_ws = None
    bag_path_s = encode_record_path(bag_path, store_root=store_root, ws_root=resolved_ws)
    bag_uri_s = None
    if bag_uri is not None:
        bag_uri_s = encode_record_path(bag_uri, store_root=store_root, ws_root=resolved_ws)

    return DemoProvenance(
        demo_origin=demo_origin,
        demo_id=manifest["demo_id"],
        learning_mode=manifest["learning_mode"],
        bag_path=bag_path_s,
        bag_uri=bag_uri_s,
        recorder=recorder,
        recorder_version=rec["version"],
        recorded_at=manifest["recorded_at"],
        operator_id=manifest["operator_id"],
        topics=list(sync_settings.roles.values()),
        frames=manifest["frames"],
        clock=clock,
        task_hint=manifest.get("task_hint"),
        task_class=manifest.get("task_class"),
        board_brand=manifest.get("board_brand"),
        board_model=manifest.get("board_model"),
        product_model_id=manifest.get("product_model_id"),
        board_status=manifest.get("board_status"),
    )
