from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.integration.runtime.distributed_evaluation_support import _finished_evaluation
from tests.integration.runtime.test_distributed_submission import (
    _base_payload,
    _close,
    _coordinator,
)
from trackmaniarl.distributed.coordinator.service import Coordinator


def _new_coordinator(tmp_path: Path) -> Coordinator:
    coordinator = _coordinator(tmp_path, "leader-recovery")
    coordinator.run.learner.state_dict_for_policy = lambda policy: {"value": policy["value"]}
    return coordinator


def test_restore_first_leader_finishes_pending_second_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coordinator = _new_coordinator(tmp_path)
    baseline = coordinator._checkpoint()
    coordinator._checkpoint_writer.wait()
    value = _base_payload(0)
    value["evaluations"] = [_finished_evaluation(36.0)]
    value["evaluation_snapshot"] = coordinator.codec.encode({"value": 123})
    coordinator.journal.append("session", 0, coordinator.codec.encode(value))
    codec = coordinator._checkpoint_writer.codec
    original_save = codec.save

    def fail_second(state: Any, path: Path) -> None:
        if path.name.startswith("fastest-eval"):
            raise OSError("interrupted second promotion")
        original_save(state, path)

    with monkeypatch.context() as context:
        context.setattr(codec, "save", fail_second)
        with pytest.raises(OSError, match="interrupted second promotion"):
            coordinator.restore_checkpoint(baseline)
    directory = coordinator.run.run_dir / "checkpoints"
    best = next(directory.glob("best-eval-*.pt"))
    assert coordinator.journal.pruned_through == 0
    _close(coordinator)

    resumed = _new_coordinator(tmp_path)
    try:
        resumed.restore_checkpoint(best)
        fastest = list(directory.glob("fastest-eval-*.pt"))
        assert len(fastest) == 1
        assert resumed.run.checkpoint_codec.load(fastest[0])["learner"]["value"] == 123
        assert resumed.journal.pending_evaluation_promotions() == []
        assert resumed.counters.evaluations == 1
    finally:
        _close(resumed)
