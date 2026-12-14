"""Check recovery metadata and reject mismatched recordings."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from tests.unit.learning._imitation_fixtures import (
    _recovery_contract,
    _recovery_save_request,
    _RecoveryPipeline,
)
from trackmaniarl.core.contracts import FeaturePipeline
from trackmaniarl.trackmania.imitation_learning import (
    INTERVENTION_KEY,
    SAMPLE_WEIGHT_KEY,
    STATE_ERROR_KEY,
    STUDENT_ACTION_KEY,
    RecoveryArrays,
    RecoveryContract,
    RecoveryLoadRequest,
    RecoveryMetadata,
    load_behavior_cloning_recovery,
    save_behavior_cloning_recovery,
)

_ACTION_IDS = (0, 1, 3, 39, 72, 73, 75)


def _load_request(
    path: Path, contract: RecoveryContract | None = None, *, previous_action: bool = False
) -> RecoveryLoadRequest:
    return RecoveryLoadRequest(
        [path],
        cast(FeaturePipeline, _RecoveryPipeline()),
        _ACTION_IDS,
        contract or _recovery_contract(),
        frozenset({"b" * 64}),
        previous_action_conditioning=previous_action,
    )


def _weighted_recovery(path: Path) -> Path:
    arrays = RecoveryArrays(
        np.arange(3 * 33, dtype=np.float32).reshape(3, 33),
        np.asarray([0, 3, 6], dtype=np.int64),
        np.asarray([True, False, False]),
        _ACTION_IDS,
    )
    metadata = RecoveryMetadata(
        np.asarray([0.25, 3.0, 6.0], dtype=np.float32),
        np.asarray([0, 2, 4], dtype=np.int64),
        np.asarray([False, True, True]),
        np.asarray([0.1, 0.8, 1.4], dtype=np.float32),
    )
    return save_behavior_cloning_recovery(_recovery_save_request(path, arrays, metadata))


def _assert_archive_provenance(path: Path) -> None:
    with np.load(path, allow_pickle=False) as data:
        assert str(data["source_demonstration_sha256"].item()) == "b" * 64
        assert str(data["source_checkpoint_sha256"].item()) == "c" * 64


def _conditioned_recovery(path: Path) -> Path:
    arrays = RecoveryArrays(
        np.zeros((3, 33), dtype=np.float32),
        np.asarray([2, 4, 1], dtype=np.int64),
        np.asarray([True, False, False]),
        _ACTION_IDS,
    )
    return save_behavior_cloning_recovery(_recovery_save_request(path, arrays))


def test_recovery_round_trip_preserves_weights_and_checks_provenance(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    path = _weighted_recovery(tmp_path / "weighted-recovery")
    with subtests.test(case="DAgger metadata"):
        _check_dagger_metadata(path)
    expected = _recovery_contract()
    for message, contract in (
        ("map UID", replace(expected, map_uid="another-map")),
        ("decision interval", replace(expected, decision_interval_ms=20.0)),
    ):
        with subtests.test(mismatched=message), pytest.raises(ValueError, match=message):
            load_behavior_cloning_recovery(_load_request(path, contract))
    wrong_teacher = replace(
        _load_request(path), expected_source_demonstration_sha256=frozenset({"d" * 64})
    )
    with (
        subtests.test(mismatched="teacher"),
        pytest.raises(ValueError, match="recovery source demonstration"),
    ):
        load_behavior_cloning_recovery(wrong_teacher)
    with subtests.test(case="exclusive save"):
        original = path.read_bytes()
        with pytest.raises(FileExistsError):
            _conditioned_recovery(path)
        assert path.read_bytes() == original
        assert not list(tmp_path.glob("*.tmp"))


def _check_dagger_metadata(path: Path) -> None:
    observations = load_behavior_cloning_recovery(_load_request(path))[0].observations

    assert [float(item[SAMPLE_WEIGHT_KEY]) for item in observations] == [0.25, 3.0, 6.0]
    assert [int(item[STUDENT_ACTION_KEY]) for item in observations] == [0, 2, 4]
    assert [bool(item[INTERVENTION_KEY]) for item in observations] == [False, True, True]
    assert [float(item[STATE_ERROR_KEY]) for item in observations] == pytest.approx([0.1, 0.8, 1.4])
    _assert_archive_provenance(path)


def test_populates_previous_action_for_conditioned_model(tmp_path: Path) -> None:
    path = _conditioned_recovery(tmp_path / "conditioned-recovery")

    lap = load_behavior_cloning_recovery(_load_request(path, previous_action=True))[0]

    assert [int(item["previous_action"]) for item in lap.observations] == [7, 2, 4]
