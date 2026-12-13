from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from trackmaniarl.experiments.graph_iqn_v5 import (
    RECOVERY_V5_DIM,
    RECOVERY_V5_LAYOUT,
    BoundaryGraphFeaturePipelineV5,
)
from trackmaniarl.trackmania.geometry import GEOMETRY_ASSET_VERSION


def _geometry(path: Path) -> Path:
    center = np.zeros((700, 3), dtype=np.float32)
    center[:, 0] = np.arange(700, dtype=np.float32)
    np.savez_compressed(
        path,
        version=np.array(GEOMETRY_ASSET_VERSION),
        map_uid=np.array("test-map"),
        map_sha256=np.array("test-map-hash"),
        left=center - np.array([0.0, 0.0, 2.0], dtype=np.float32),
        center=center,
        right=center + np.array([0.0, 0.0, 2.0], dtype=np.float32),
        spacing_m=np.array(1.0),
        recorded_count=np.array(600),
    )
    return path


def _frame(time_ms: float, position: tuple[float, float], speed: float) -> np.ndarray:
    values = np.zeros(33, dtype=np.float32)
    x, z = position
    values[3], values[4], values[6] = time_ms, x, z
    values[7], values[10] = speed, 1.0
    values[16], values[17], values[18] = speed, 8_000.0, 4.0
    values[29], values[31] = 0.9, 1.0
    return values


@pytest.fixture
def pipeline(tmp_path: Path) -> BoundaryGraphFeaturePipelineV5:
    return BoundaryGraphFeaturePipelineV5(_geometry(tmp_path / "g.npz"), "test-map")


def test_v5_recovery_detects_speed_loss_and_edge_approach(
    pipeline: BoundaryGraphFeaturePipelineV5,
) -> None:
    first = pipeline.transform_observation(_frame(1_000, (100, 0), 80))
    second = pipeline.transform_observation(_frame(1_050, (103, 1), 60))
    named = dict(zip(RECOVERY_V5_LAYOUT, second["recovery"].tolist(), strict=True))

    torch.testing.assert_close(first["recovery"], torch.zeros(RECOVERY_V5_DIM))
    assert named["decision_interval_error"] == pytest.approx(0.0)
    assert named["speed_loss"] == pytest.approx(1.0)
    assert named["forward_speed_loss"] == pytest.approx(1.0)
    assert named["progress_advance"] > 0.0
    assert named["clearance_loss"] > 0.0
    assert named["edge_approach"] > 0.0
    assert named["retained_speed_deficit"] > 0.0
    assert named["recovery_memory"] > 0.0


def test_v5_reset_clears_temporal_recovery_state(pipeline: BoundaryGraphFeaturePipelineV5) -> None:
    pipeline.transform_observation(_frame(1_000, (100, 0), 80))
    pipeline.transform_observation(_frame(1_050, (102, 1), 50))
    pipeline.reset_episode()

    reset = pipeline.transform_observation(_frame(0, (0, 0), 0))

    torch.testing.assert_close(reset["recovery"], torch.zeros(RECOVERY_V5_DIM))
