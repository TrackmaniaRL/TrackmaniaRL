from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from tests.unit._composite_value_fixtures import (
    _batch,
    _scalar_model,
)
from trackmaniarl.algorithms.value_based import DiscreteValueLearner
from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec


def _warm_start_checkpoint(tmp_path: Path) -> Path:
    source = _scalar_model()
    learner = DiscreteValueLearner(source, execution={"device": "cpu"})
    learner.setup({"seed": 0})
    checkpoint = tmp_path / "warm-start.pt"
    TorchCheckpointCodec().save({"learner": learner.state_dict()}, checkpoint)
    return checkpoint


def _optimizer_parameter_ids(optimizer: torch.optim.Optimizer) -> tuple[int, ...]:
    return tuple(id(parameter) for group in optimizer.param_groups for parameter in group["params"])


def test_offline_pretraining_restores_trainability_and_syncs_targets(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    with subtests.test(initialization="warm-started encoder"):
        _check_encoder_freeze_and_release(tmp_path)
    with subtests.test(initialization="fresh model", target_interval=1000):
        _check_exact_target_sync()


def _check_encoder_freeze_and_release(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text('{"run_id": "warm-start"}', encoding="utf-8")
    model = _scalar_model()
    initially_frozen = model.encoder.network[0].bias
    initially_frozen.requires_grad_(False)
    learner = DiscreteValueLearner(
        model,
        model_initialization_checkpoint=_warm_start_checkpoint(tmp_path),
        warm_start_submodules=("encoder",),
        freeze_warm_start_during_offline_pretraining=True,
    )
    learner.setup({"seed": 7, "run_dir": run_dir})
    encoder_before = deepcopy(model.encoder.state_dict())
    head_before = deepcopy(model.head.state_dict())
    optimizer_ids = _optimizer_parameter_ids(learner.optimizer)
    learner.begin_offline_pretraining()
    learner.update(_batch())

    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    assert all(parameter.requires_grad for parameter in model.head.parameters())
    torch.testing.assert_close(encoder_before, model.encoder.state_dict(), rtol=0, atol=0)
    assert any(
        not torch.equal(value, head_before[name]) for name, value in model.head.state_dict().items()
    )
    assert _optimizer_parameter_ids(learner.optimizer) == optimizer_ids
    report = json.loads((run_dir / "warm-start.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["warm_start"] == report

    learner.end_offline_pretraining()
    assert not initially_frozen.requires_grad
    assert model.encoder.network[0].weight.requires_grad


def _check_exact_target_sync() -> None:
    model = _scalar_model()
    learner = DiscreteValueLearner(model, target_update_interval=1_000)
    learner.setup({"seed": 7})
    learner.begin_offline_pretraining()
    learner.update(_batch())
    assert any(
        not torch.equal(value, learner.target_model.state_dict()[name])
        for name, value in model.state_dict().items()
    )
    learner.end_offline_pretraining()
    torch.testing.assert_close(
        model.state_dict(), learner.target_model.state_dict(), rtol=0, atol=0
    )
