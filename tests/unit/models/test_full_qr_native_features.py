"""Compare native graph features against the reference pipeline on synthetic frames."""

from pathlib import Path

import numpy as np
import pytest
import torch

from tests.unit.experiments.test_graph_recovery import _frame, _geometry
from trackmaniarl.trackmania.features.graph.recovery import BoundaryGraphFeaturePipelineV5
from trackmaniarl.trackmania.native_headless.full_qr.native_features import (
    GRAPH_FIELDS,
    NativeGraphFeaturePipeline,
    NativeGraphFrame,
)


def test_native_feature_history_requires_valid_frames_and_matches_v5(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    geometry = _geometry(tmp_path / "g.npz")
    with subtests.test(history="valid frames and reset"):
        _check_v5_equivalence(geometry)
    with subtests.test(history="invalid channels and skipped decisions"):
        _check_frame_rejection(geometry)


def _check_v5_equivalence(geometry: Path) -> None:
    native = NativeGraphFeaturePipeline(geometry, "test-map")
    historical = BoundaryGraphFeaturePipelineV5(geometry, "test-map")
    initial = None
    for time_ms, position, speed in [(0, (100, 0), 80), (50, (103, 1), 60), (100, (107, 2), 30)]:
        values = _frame(time_ms, position, speed)
        values[[19, 20, 21, 22, 27, 28]] = (0.3, 0.5, 0.7, 0.9, 3, 120)
        observation = NativeGraphFrame(tuple(float(values[i]) for i in GRAPH_FIELDS))
        actual = native.transform_observation(observation)
        # Poison unused API channels with arbitrary finite values. They must not
        # influence the historical computation, while native leaves them absent.
        unused = sorted(set(range(33)) - set(GRAPH_FIELDS))
        values[unused] = np.arange(len(unused), dtype=np.float32) + 1234
        expected = historical.transform_observation(values)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        if initial is None:
            initial = actual
            first = observation
    native.reset_episode()
    restored = native.transform_observation(first)
    assert initial is not None
    for key in initial:
        torch.testing.assert_close(restored[key], initial[key], rtol=0, atol=0)


def _check_frame_rejection(geometry: Path) -> None:
    with pytest.raises(ValueError, match="23"):
        NativeGraphFrame((0.0,))
    values = _frame(0, (100, 0), 80)
    channels = tuple(float(values[i]) for i in GRAPH_FIELDS)
    with pytest.raises(ValueError, match="finite"):
        NativeGraphFrame((float("nan"), *channels[1:]))
    pipeline = NativeGraphFeaturePipeline(geometry, "test-map")
    pipeline.transform_observation(NativeGraphFrame(channels))
    with pytest.raises(ValueError, match="exactly50ms"):
        pipeline.transform_observation(NativeGraphFrame((100.0, *channels[1:])))
    # Rejection precedes history mutation, so the correct next frame still works.
    pipeline.transform_observation(NativeGraphFrame((50.0, *channels[1:])))
