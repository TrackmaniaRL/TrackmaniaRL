from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from trackmaniarl.trackmania.demonstrations.data import save_demonstration
from trackmaniarl.trackmania.demonstrations.ghost import (
    GhostAssetRequest,
    build_ghost_assets,
    ghost_demonstration,
    load_ghost_lap,
)
from trackmaniarl.trackmania.environment import OpenPlanetEnvironmentFactory
from trackmaniarl.trackmania.features import LidarFeaturePipeline
from trackmaniarl.trackmania.features.lidar_config import LidarFeatureConfig
from trackmaniarl.trackmania.geometry import BoundaryGeometry

RADIUS_M = 60.0
SPEED_MPS = 20.0
FINISH_MS = 4_730.0


def _left_turn_ghost(path: Path) -> Path:
    """A lap that starts facing +Z and turns a quarter circle to the driver's left (+X)."""

    samples = []
    for time_ms in np.arange(0.0, FINISH_MS, 50.0):
        angle = SPEED_MPS * time_ms / 1_000.0 / RADIUS_M
        samples.append(
            {
                "time_ms": float(time_ms),
                "position": [RADIUS_M * (1 - np.cos(angle)), 12.0, RADIUS_M * np.sin(angle)],
                "velocity": [SPEED_MPS * np.sin(angle), 0.0, SPEED_MPS * np.cos(angle)],
                "rotation": [0.0, np.sin(angle / 2), 0.0, np.cos(angle / 2)],
                "speed": SPEED_MPS,
                "extras": {"steer": -0.4, "gas": 1, "brake": 0, "wheel_slip": [0, 0, 1, 1]},
            }
        )
    document = {
        "map_uid": "ghost-test-map",
        "samples": samples,
        "checkpoints": [
            {"time_ms": 2_000.0, "checkpoint_index": 0, "lap": 0, "finish": False},
            {"time_ms": FINISH_MS, "checkpoint_index": 1, "lap": 0, "finish": False},
        ],
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _with_input_events(path: Path) -> Path:
    """Add tick-exact input changes that fall between the 50 ms samples."""

    document = json.loads(path.read_text(encoding="utf-8"))
    document["inputs"] = [
        {"time_ms": -900, "steer": 0.0, "throttle": 1, "brake": 0},
        {"time_ms": 1_230, "steer": -0.4, "throttle": 1, "brake": 0},
        {"time_ms": 2_510, "steer": -0.4, "throttle": 1, "brake": 1},
        {"time_ms": 2_540, "steer": -0.4, "throttle": 1, "brake": 0},
    ]
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_ghost_demonstration_loads_as_finishing_transitions(tmp_path: Path) -> None:
    ghost = _with_input_events(_left_turn_ghost(tmp_path / "ghost.json"))
    map_path = tmp_path / "map.Map.Gbx"
    map_path.write_bytes(b"map")
    assets = build_ghost_assets(GhostAssetRequest(ghost, map_path, tmp_path / "assets"))
    geometry = BoundaryGeometry(assets.geometry_path, expected_map_uid="ghost-test-map")
    path = save_demonstration(
        tmp_path / "demo", ghost_demonstration(load_ghost_lap(ghost), geometry.sha256)
    )
    factory = OpenPlanetEnvironmentFactory(
        {
            "geometry_path": str(assets.geometry_path),
            "expected_map_uid": "ghost-test-map",
            "decision_interval_ms": 50.0,
            "action_repeat_frames": 1,
            "demonstration_control_aggregation": True,
            "minimum_finish_steps": 1,
        }
    )
    pipeline = LidarFeaturePipeline(
        LidarFeatureConfig(
            assets.geometry_path,
            expected_map_uid="ghost-test-map",
            include_control_inputs=False,
        )
    )

    transitions = factory.load_demonstration(path, pipeline)

    assert len(transitions) == int(np.ceil(FINISH_MS / 50.0))
    assert transitions[-1].terminated


def test_ghost_import_rejects_unsafe_uid_before_writing(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    ghost = _left_turn_ghost(tmp_path / "ghost.json")
    document = json.loads(ghost.read_text(encoding="utf-8"))
    for uid in ("../escaped", r"..\escaped"):
        document["map_uid"] = uid
        ghost.write_text(json.dumps(document), encoding="utf-8")
        for override in (None, uid):
            with subtests.test(uid=uid, override=override):
                with pytest.raises(ValueError, match=r"map UID|asset path"):
                    build_ghost_assets(
                        GhostAssetRequest(
                            ghost, tmp_path / "map.Map.Gbx", tmp_path / "assets", map_uid=override
                        )
                    )
                assert sorted(path.name for path in tmp_path.iterdir()) == ["ghost.json"]


def test_ghost_import_rejects_output_symlink_before_any_write(tmp_path: Path) -> None:
    ghost = _left_turn_ghost(tmp_path / "ghost.json")
    output = tmp_path / "assets"
    output.mkdir()
    victim = tmp_path / "existing-file"
    victim.write_bytes(b"preserve")
    try:
        (output / "ghost-test-map.pace.npz").symlink_to(victim)
    except OSError:
        pytest.skip("creating symlinks requires OS permission")
    with pytest.raises(ValueError, match="asset path"):
        build_ghost_assets(GhostAssetRequest(ghost, tmp_path / "map.Map.Gbx", output))
    assert victim.read_bytes() == b"preserve"
    assert len(list(output.iterdir())) == 1
