from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from trackmaniarl.core.data import Transition
from trackmaniarl.trackmania.actions import (
    build_brake_tap_action_table,
    continuous_control_to_discrete_index,
)
from trackmaniarl.trackmania.demonstrations import (
    Demonstration,
    DemonstrationRecordingConfig,
    DemonstrationRecordingRequest,
    DemonstrationResamplingConfig,
    DemonstrationResamplingRequest,
    DemonstrationTransitionContext,
    demonstration_transitions,
    load_demonstration,
    record_demonstration,
    resample_demonstration,
    save_demonstration,
)
from trackmaniarl.trackmania.environment import TrackmaniaEnvironmentConfig
from trackmaniarl.trackmania.features import LidarFeaturePipeline
from trackmaniarl.trackmania.geometry import BoundaryGeometry, build_geometry_asset
from trackmaniarl.trackmania.geometry.types import GeometryBuildRequest
from trackmaniarl.trackmania.openplanet_client.telemetry import TelemetryFrame


class _IdentityPipeline:
    def reset_episode(self) -> None:
        return

    def transform_observation(self, observation: Any) -> np.ndarray:
        return np.asarray(observation, dtype=np.float32).copy()

    def collate(self, transitions: list[Transition]) -> list[Transition]:
        return transitions


class _TelemetryClient:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = list(frames)
        self.cursor = 0

    def read(self) -> TelemetryFrame:
        frame = self.frames[min(self.cursor, len(self.frames) - 1)]
        self.cursor += 1
        return TelemetryFrame(frame)

    def read_next(self) -> TelemetryFrame:
        return self.read()


def _geometry(tmp_path: Path) -> BoundaryGeometry:
    left = np.asarray([[float(x), 0.0, -5.0] for x in range(101)], dtype=np.float32)
    right = left + np.asarray([0.0, 0.0, 10.0], dtype=np.float32)
    np.save(tmp_path / "left.npy", left)
    np.save(tmp_path / "right.npy", right)
    map_path = tmp_path / "map.Map.Gbx"
    map_path.write_bytes(b"map")
    asset = build_geometry_asset(
        GeometryBuildRequest(
            tmp_path / "geometry.npz",
            tmp_path / "left.npy",
            tmp_path / "right.npy",
            "test-map",
            map_path,
            spacing_m=1.0,
            lookahead_points=0,
        )
    )
    return BoundaryGeometry(asset, expected_map_uid="test-map")


def _config(geometry: BoundaryGeometry) -> TrackmaniaEnvironmentConfig:
    return TrackmaniaEnvironmentConfig(
        geometry_path=geometry.path,
        expected_map_uid=geometry.map_uid,
        action_repeat_frames=2,
        decision_interval_ms=None,
        start_timeout_s=15.0,
        start_poll_s=0.0,
        velocity_to_mps_scale=1.0,
        minimum_finish_steps=50,
        no_progress_steps=100,
        slow_progress_window_steps=80,
        minimum_progress_per_window_m=1.0,
    )


def _frames(count: int = 61) -> np.ndarray:
    frames = np.zeros((count, 33), dtype=np.float32)
    frames[:, 3] = np.linspace(0.0, 36_000.0, count)
    frames[:, 4] = np.linspace(0.0, 100.0, count)
    frames[:, 7] = 40.0
    frames[:, 10] = 1.0
    frames[:, 31] = 1.0
    frames[-1, 2] = 1.0
    return frames


def _demonstration(geometry: BoundaryGeometry) -> Demonstration:
    frames = _frames()
    _, table = build_brake_tap_action_table()
    action = continuous_control_to_discrete_index(
        np.asarray([1.0, 0.0, 0.0], dtype=np.float32), table
    )
    return Demonstration(
        map_uid=geometry.map_uid,
        geometry_sha256=geometry.sha256,
        action_repeat_frames=2,
        frames=frames,
        actions=np.full(len(frames) - 1, action, dtype=np.int64),
        controls=np.tile(np.asarray([1.0, 0.0, 0.0], dtype=np.float32), (len(frames) - 1, 1)),
        finish_time_s=36.0,
    )


def _lap_frames(*race_times_ms: float) -> list[np.ndarray]:
    """Frames for one full-throttle run: an idle frame, a reset, then the driven lap."""

    baseline = _frames(1)[0]
    baseline[2] = 0.0
    baseline[31] = 1.0
    idle = baseline.copy()
    idle[3] = 1_000.0
    reset = baseline.copy()
    reset[3] = 0.0
    driven = []
    for race_time_ms in race_times_ms:
        frame = baseline.copy()
        frame[3] = race_time_ms
        driven.append(frame)
    driven[-1][2] = 1.0
    return [idle, reset, *driven]


def _assert_recording_preserved(
    tmp_path: Path, demo: Demonstration, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "raced.npz"
    compress = np.savez_compressed

    def rival(file: Any, **values: Any) -> None:
        compress(file, **values)
        target.write_bytes(b"rival recording")

    def fail(file: Any, **values: Any) -> None:
        file.write(b"incomplete")
        raise OSError("failed recording")

    with monkeypatch.context() as changes:
        changes.setattr(np, "savez_compressed", rival)
        with pytest.raises(FileExistsError):
            save_demonstration(target.with_suffix(""), demo)
        assert target.read_bytes() == b"rival recording"
        changes.setattr(np, "savez_compressed", fail)
        with pytest.raises(OSError, match="failed recording"):
            save_demonstration(tmp_path / "partial.npz", demo)
    assert not (tmp_path / "partial.npz").exists()
    assert not list(tmp_path.glob("*.tmp"))


def _assert_masked_history(tmp_path: Path, demo: Demonstration) -> None:
    pipeline = LidarFeaturePipeline(
        {
            "geometry_path": tmp_path / "geometry.npz",
            "history_length": 4,
            "mask_current_control_inputs": True,
        }
    )
    first = pipeline.transform_observation(demo.frames[0])["telemetry"]
    assert torch.count_nonzero(first[:, 17:20]) == 0
    second = pipeline.transform_observation(demo.frames[1])["telemetry"]
    assert torch.count_nonzero(second[-1, 17:20]) == 0
    assert torch.count_nonzero(second[-2, 17:20]) > 0
    pipeline.reset_episode()
    reset = pipeline.transform_observation(demo.frames[0])["telemetry"]
    torch.testing.assert_close(reset, first)


def _assert_invalid_recordings(path: Path) -> None:
    with np.load(path, allow_pickle=False) as data:
        valid = dict(data)
    broken = path.with_name("broken.npz")
    for field, value, message in (
        ("actions", valid["actions"].astype(np.float32) + 0.25, "integers"),
        ("action_repeat_frames", np.array(2.5), "integers"),
        ("decision_interval_ms", np.array(float("inf")), "interval"),
        ("finish_time_s", np.array(float("nan")), "timing"),
        ("controls", valid["controls"] * 2, "control values"),
    ):
        np.savez(broken, **{**valid, field: value})
        with pytest.raises(ValueError, match=message):
            load_demonstration(broken)


def test_demonstration_round_trip_and_transition_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    geometry = _geometry(tmp_path)
    path = save_demonstration(tmp_path / "lap", _demonstration(geometry))

    loaded = load_demonstration(path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_demonstration(path, loaded)
    assert path.read_bytes() == original
    _assert_recording_preserved(tmp_path, loaded, monkeypatch)
    _assert_masked_history(tmp_path, loaded)
    _assert_invalid_recordings(path)
    context = DemonstrationTransitionContext(_config(geometry), geometry)
    transitions = demonstration_transitions(path, _IdentityPipeline(), context)

    assert loaded.finish_time_s == 36.0
    assert loaded.decision_interval_ms is None
    assert len(transitions) == 60
    assert transitions[-1].terminated
    assert transitions[-1].info["is_demo"] is True
    assert transitions[-1].info["sampling/projected_lap_time_s"] == 36.0
    assert not any(row.info["demonstration_steering_switch"] for row in transitions)


def test_resample_demonstration_uses_the_online_decision_interval(tmp_path: Path) -> None:
    geometry = _geometry(tmp_path)
    demonstration = _demonstration(geometry)
    frames = demonstration.frames.copy()
    frames[:, 3] = np.arange(len(frames), dtype=np.float32) * 10.0
    demonstration = replace(demonstration, frames=frames, finish_time_s=0.6)

    selected_frames, selected_actions = resample_demonstration(
        DemonstrationResamplingRequest(demonstration, 20.0, DemonstrationResamplingConfig())
    )

    assert np.array_equal(selected_frames[:, 3], frames[::2, 3])
    assert len(selected_actions) == len(selected_frames) - 1


def test_recorder_aligns_each_control_with_the_transition_start_frame(
    tmp_path: Path,
) -> None:
    geometry = _geometry(tmp_path)
    baseline, reset, start, middle, finish = _lap_frames(10.0, 20.0, 30.0)
    start[30] = 0.0
    middle[30] = 1.0
    finish[30] = -1.0

    demo = record_demonstration(
        DemonstrationRecordingRequest(
            _TelemetryClient([baseline, reset, start, middle, finish]),
            _config(geometry),
            geometry,
            DemonstrationRecordingConfig(1.0, 0.0, status=lambda _message: None),
        )
    )

    assert demo.controls[:, 2].tolist() == [0.0, 1.0]
