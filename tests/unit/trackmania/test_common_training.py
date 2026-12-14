"""Exercise native and Connect transitions with synthetic data."""

import copy
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from trackmaniarl.algorithms.common.execution import TorchExecutionConfig
from trackmaniarl.algorithms.value_based import DiscreteValueLearner
from trackmaniarl.core.data import BatchRequest, TrainingBatch
from trackmaniarl.models.composite import CompositeModules, CompositeValueModel
from trackmaniarl.models.encoders import MlpSensorEncoder
from trackmaniarl.models.heads import FixedQuantileHead
from trackmaniarl.models.strategies import FixedQuantileStrategy
from trackmaniarl.models.temporal import IdentityTemporalCore
from trackmaniarl.trackmania.common_training import (
    COMMON6_PROFILE,
    ClockSpec,
    CommonReplayStore,
    CommonSampler,
    CommonTrainingContract,
    CommonTransitionInput,
    DurationUpdateBudget,
    RewardMeasurement,
    RewardSpec,
    make_learner,
    make_transition,
)
from trackmaniarl.trackmania.common_training.contract import sha256
from trackmaniarl.trackmania.common_training.learning import lazy_targets
from trackmaniarl.trackmania.common_training.replay import collate_rows
from trackmaniarl.trackmania.native_headless.training.learning import NativeRaggedLearner
from trackmaniarl.trackmania.native_headless.training.sampler import CONTRACT


def contract(**changes: Any) -> CommonTrainingContract:
    base = CommonTrainingContract(
        clock=ClockSpec(
            clock_id="synthetic-fixture-clock",
            unit="milliseconds",
            seconds_per_tick=0.001,
            semantics="synthetic-simulated-time/v1",
            evidence_sha256=sha256("clock"),
            synthetic=True,
        ),
        reward=RewardSpec(reference_sha256=sha256("geometry"), projection_profile="fixture/v1"),
        reset_profile="fixture-neutral/v1",
        input_schedule="fixture-applied/v1",
        observation_semantics="fixture-position-velocity-rpm-gear/v1",
    )
    return replace(base, **changes)


def endpoint(backend: str, *, position: float = 1.0) -> dict[str, Any]:
    raw: np.ndarray[Any, np.dtype[np.float64]] | dict[str, str]
    if backend == "windows-connect33":
        raw = np.zeros(33, dtype=np.float64)
        raw[4:10] = [position, 10, 20, 1, 2, 3]
        raw[17:19] = [200, 1]
    else:
        data = bytearray(76)
        struct.pack_into("<10f", data, 0, 1, 0, 0, 0, position, 10, 20, 1, 2, 3)
        struct.pack_into("<fI", data, 40, 200, 1)
        raw = {"native76Hex": data.hex()}
    return {"backend": backend, "raw": raw}


def source(  # noqa: PLR0913 - explicit test fixture axes
    *,
    backend: str = "windows-connect33",
    elapsed_ms: int = 50,
    terminated: bool = False,
    truncated: bool = False,
) -> CommonTransitionInput:
    return CommonTransitionInput(
        observation=endpoint(backend),
        next_observation=None if terminated else endpoint(backend, position=2),
        action=39,
        before_timestamp=1000,
        after_timestamp=1000 + elapsed_ms,
        reward_measurement=RewardMeasurement(
            progress_before_units=1,
            progress_after_units=2,
            deviation_after_units=3,
            finished=terminated,
        ),
        terminated=terminated,
        truncated=truncated,
        raw_transition_sha256=sha256([backend, elapsed_ms, terminated, truncated]),
    )


def _native_batch(batch: TrainingBatch) -> TrainingBatch:
    durations = [round(1000 * dt) for dt in batch.metadata["elapsed_seconds"]]
    return replace(
        batch,
        observations=torch.zeros(len(batch.rewards), 44),
        next_observations=torch.arange(len(batch.next_observations) * 44).float().reshape(-1, 44),
        metadata={
            "native_ragged_contract": CONTRACT,
            "n_step": 1,
            "sequence_length": 1,
            "gamma": 0.995,
            "delta_native": durations,
        },
    )


def _assert_encoded_successors(
    learner: DiscreteValueLearner, mixed: TrainingBatch, terminal: TrainingBatch
) -> None:
    encoded: list[torch.Tensor] = []

    def record(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        encoded.append(args[0].detach().clone())

    with learner.target_model.encoder.register_forward_pre_hook(record):
        missing_truncation = replace(
            mixed,
            data={"bootstrap_row_indices": torch.tensor([2])},
            next_observations=mixed.next_observations[1:],
        )
        with pytest.raises(ValueError, match="nonterminal rows"):
            learner.update(missing_truncation)
        assert learner.update_count == 0
        learner.update(terminal)
        assert encoded == []
        learner.update(mixed)
        assert len(encoded) == 1
        torch.testing.assert_close(encoded[0], mixed.next_observations, rtol=0, atol=0)


def _assert_native_successors(mixed: TrainingBatch, terminal: TrainingBatch) -> None:
    execution = TorchExecutionConfig(device="cpu", torch_threads=1)
    model = CompositeValueModel(
        CompositeModules(
            MlpSensorEncoder(44, 8),
            IdentityTemporalCore(8),
            FixedQuantileHead({"feature_dim": 8, "action_count": 78, "quantile_count": 32}),
            FixedQuantileStrategy(32),
        )
    )
    native = NativeRaggedLearner(model, execution=execution)
    native.setup({"seed": 7})
    mixed = _native_batch(mixed)
    _assert_encoded_successors(native, mixed, _native_batch(terminal))
    # Merely copying the sampler metadata cannot opt an ordinary updater into ragged NEXT.
    dense = DiscreteValueLearner(copy.deepcopy(model), execution=execution)
    dense.setup({"seed": 7})
    with pytest.raises(ValueError, match="observation sample axes"):
        dense.update(mixed)


def test_terminal_is_ragged_and_truncation_requires_actual_next() -> None:
    selected = contract()
    terminal = make_transition(source(terminated=True, elapsed_ms=20), selected)
    truncated = make_transition(source(truncated=True), selected)
    continuing = make_transition(source(elapsed_ms=10), selected)
    batch = collate_rows([terminal, truncated, continuing], [0, 1, 2], selected)
    assert batch.next_observations.shape == (2, 8)
    assert batch.data["bootstrap_row_indices"].tolist() == [1, 2]
    assert batch.bootstrap_discounts.tolist() == pytest.approx([0, 0.995, 0.995**0.2])
    calls = []

    def evaluate(actual: torch.Tensor) -> torch.Tensor:
        calls.append(actual.shape)
        return torch.full((len(actual), 32), 2.0)

    targets = lazy_targets(batch, selected, evaluate)
    assert calls == [(2, 8)]
    assert targets[0].tolist() == pytest.approx([terminal.reward] * 32)
    assert targets[1, 0] == pytest.approx(truncated.reward + 2 * 0.995)
    terminal_batch = collate_rows([terminal], [0], selected)
    lazy_targets(terminal_batch, selected, lambda _: pytest.fail("terminal NEXT was encoded"))
    cpu = TorchExecutionConfig(device="cpu", torch_threads=1)
    _assert_encoded_successors(make_learner(selected, execution=cpu), batch, terminal_batch)
    _assert_native_successors(batch, terminal_batch)
    for invalid in (
        replace(source(truncated=True), next_observation=None),
        replace(source(), terminated=True),
        replace(source(terminated=True), truncated=True),
    ):
        with pytest.raises(ValueError, match=r"NEXT|both"):
            make_transition(invalid, selected)


def test_cpu_update_checkpoint_replay_sampler_and_optimizer_resume(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for name, profile in (("default", None), ("common6", COMMON6_PROFILE)):
        with subtests.test(profile=name):
            _assert_resume(tmp_path / f"{name}.pt", profile)


def _assert_resume(checkpoint: Path, profile: str | None) -> None:
    selected = contract(**({"observation_profile": profile} if profile else {}))
    replay, sampler = CommonReplayStore(selected, 8), CommonSampler(selected, seed=1729)
    budget = DurationUpdateBudget(selected)
    for index in range(8):
        row = make_transition(
            source(
                backend="native-headless" if index % 2 else "windows-connect33",
                terminated=index % 3 == 0,
                truncated=index % 3 == 1,
            ),
            selected,
        )
        replay.append(row)
        budget.credit(row)
    first, twin = make_learner(selected), make_learner(selected)
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            first.model.parameters(),
            twin.model.parameters(),
            strict=True,
        )
    )
    before = [parameter.detach().clone() for parameter in first.model.parameters()]
    metrics, priorities = first.update(
        sampler.sample(replay, BatchRequest(8, gamma=selected.gamma))
    )
    budget.consume()
    assert all(np.isfinite(value) for value in metrics.values())
    assert len(priorities.priorities) == 8
    assert any(not torch.equal(a, b) for a, b in zip(before, first.model.parameters(), strict=True))
    torch.save(
        {
            "learner": first.state_dict(),
            "replay": replay.state_dict(),
            "sampler": sampler.state_dict(),
            "budget": budget.state_dict(),
        },
        checkpoint,
    )
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    restored_budget = DurationUpdateBudget(selected)
    restored_budget.load_state_dict(saved["budget"])
    assert restored_budget.state_dict() == budget.state_dict()
    del saved["budget"]["elapsed_seconds_exact_numerator"]
    del saved["budget"]["elapsed_seconds_exact_denominator"]
    with pytest.raises(ValueError, match="exact elapsed"):
        restored_budget.load_state_dict(saved["budget"])
    twin.load_state_dict(saved["learner"])
    other_replay, other_sampler = CommonReplayStore(selected, 8), CommonSampler(selected)
    other_replay.load_state_dict(saved["replay"])
    other_sampler.load_state_dict(saved["sampler"])
    actual = sampler.sample(replay, BatchRequest(8, gamma=selected.gamma))
    restored = other_sampler.sample(other_replay, BatchRequest(8, gamma=selected.gamma))
    assert actual.transition_ids == restored.transition_ids
    assert torch.equal(actual.bootstrap_discounts, restored.bootstrap_discounts)
    first.update(actual)
    twin.update(restored)
    assert first.update_count == twin.update_count == 2
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            first.model.parameters(),
            twin.model.parameters(),
            strict=True,
        )
    )
    wrong = make_learner(replace(selected, reset_profile="different"))
    initial = copy.deepcopy(wrong.state_dict())
    with pytest.raises(ValueError, match="incompatible"):
        wrong.load_state_dict(saved["learner"])
    assert wrong.update_count == 0
    assert initial["common_contract"] == wrong.state_dict()["common_contract"]
