"""Exercise the native environment with synthetic telemetry."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.unit.experiments.test_graph_recovery import _geometry
from trackmaniarl.algorithms import DiscreteValueLearner, StableDiscreteSoftActorCritic
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.models.factory import CompositeValueModelFactory
from trackmaniarl.models.sensor_actor_critic import SensorActorCriticModelFactory
from trackmaniarl.trackmania.native_headless import NativeTelemetryEnvironment
from trackmaniarl.trackmania.native_headless.environments.protocols import NativeLifecycleError
from trackmaniarl.trackmania.native_headless.full_qr.environment import (
    FullQrEnvironment,
    FullQrEnvironmentSettings,
    FullQrReset,
    FullQrStep,
)
from trackmaniarl.trackmania.native_headless.full_qr.native_features import (
    NativeGraphFeaturePipeline,
    NativeGraphFrame,
)
from trackmaniarl.trackmania.native_headless.full_qr.reward_events import (
    EventStreamIdentity,
    RewardEventCollector,
)
from trackmaniarl.trackmania.reward.config import RewardConfig


def test_observations_own_reused_numpy_and_torch_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment, provider, pipeline = setup()
    numpy_buffer = np.zeros(2, dtype=np.float32)
    tensor_buffer = torch.zeros(2, dtype=torch.float32)

    def reused_buffers(frame: NativeGraphFrame) -> dict[str, Any]:
        numpy_buffer.fill(frame.channels[0])
        tensor_buffer.fill_(frame.channels[0])
        return {"nested": ({"numpy": numpy_buffer}, [tensor_buffer])}

    monkeypatch.setattr(pipeline, "transform_observation", reused_buffers)
    initial, _ = environment.reset()
    first, _, _, _, _ = environment.step(0)
    second, _, _, _, _ = environment.step(0)
    for observation, expected in ((initial, 0), (first, 50), (second, 100)):
        nested = observation["nested"]
        assert isinstance(nested, tuple)
        assert isinstance(nested[0], dict)
        assert isinstance(nested[1], list)
        assert nested[0]["numpy"].dtype == np.float32
        assert nested[1][0].dtype == torch.float32
        np.testing.assert_array_equal(nested[0]["numpy"], [expected, expected])
        torch.testing.assert_close(nested[1][0], torch.full((2,), expected, dtype=torch.float32))
    first["nested"][0]["numpy"][0] = -1
    first["nested"][1][0][0] = -1
    assert numpy_buffer[0] == 100
    assert tensor_buffer[0].item() == 100
    assert initial["nested"][0]["numpy"][0] == 0
    assert second["nested"][1][0][0].item() == 100
    assert provider.events.consumed_through_ms == 100
    environment.close()


def _native_learner(algorithm: str, encoder: str) -> tuple[Any, torch.nn.Module]:
    shapes = {"physics": [60], "track": [3, 88], "context": [29], "recovery": [8]}
    dimension = 192 if encoder == "graph" else 32
    component = (
        {"class_path": "trackmaniarl.trackmania.models.graph.recovery:BatchedIncidentEncoder"}
        if encoder == "graph"
        else {
            "class_path": "trackmaniarl.models.encoders:StructuredMlpSensorEncoder",
            "kwargs": {"input_shapes": shapes, "output_dim": dimension, "hidden_dim": 32},
        }
    )
    if algorithm == "sd-sac":
        model = SensorActorCriticModelFactory(
            algorithm, component, {"feature_dim": dimension, "action_count": 78}
        ).build()
        learner = StableDiscreteSoftActorCritic(model, execution={"device": "cpu"})
    else:
        heads = {"dqn": "ScalarQHead", "qr": "FixedQuantileHead", "iqn": "ImplicitQuantileHead"}
        strategies = {
            "dqn": "ScalarValueStrategy",
            "qr": "FixedQuantileStrategy",
            "iqn": "RandomQuantileStrategy",
        }
        head_config = {"feature_dim": dimension, "action_count": 78}
        strategy_config = {}
        if algorithm == "qr":
            head_config["quantile_count"] = 8
            strategy_config = {"quantile_count": 8}
        elif algorithm == "iqn":
            strategy_config = {"train_quantile_count": 8, "target_quantile_count": 8}
        model = CompositeValueModelFactory(
            encoder=component,
            temporal={
                "class_path": "trackmaniarl.models.temporal:IdentityTemporalCore",
                "kwargs": {"input_dim": dimension},
            },
            head={
                "class_path": f"trackmaniarl.models.heads:{heads[algorithm]}",
                "kwargs": head_config if algorithm == "dqn" else {"config": head_config},
            },
            strategy={
                "class_path": f"trackmaniarl.models.strategies:{strategies[algorithm]}",
                "kwargs": strategy_config,
            },
        ).build()
        learner = DiscreteValueLearner(model, execution={"device": "cpu"})
    return learner, model


def test_native_observations_support_discrete_learners_and_encoders(
    subtests: pytest.Subtests, tmp_path: Path
) -> None:
    """Compare interchangeable models on identical synthetic SDK transitions."""
    geometry = _geometry(tmp_path / "g.npz")
    for algorithm, encoder in (
        ("dqn", "graph"),
        ("qr", "graph"),
        ("iqn", "mlp"),
        ("sd-sac", "graph"),
    ):
        with subtests.test(algorithm=algorithm, encoder=encoder):
            _check_native_update(algorithm, encoder, geometry)


def _check_native_update(algorithm: str, encoder: str, geometry: Path) -> None:
    environment, _, _ = setup()
    assert isinstance(environment, NativeTelemetryEnvironment)
    environment.pipeline = NativeGraphFeaturePipeline(geometry, "test-map")
    learner, model = _native_learner(algorithm, encoder)
    learner.setup({"seed": 17})
    try:
        observation, _ = environment.reset(seed=17)
        next_observation, reward, terminated, truncated, _ = environment.step(39)

        def stack(values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return {name: torch.stack([value] * 4) for name, value in values.items()}

        batch = TrainingBatch(
            data={},
            observations=stack(observation),
            next_observations=stack(next_observation),
            actions=torch.full((4,), 39),
            rewards=torch.full((4,), reward),
            terminated=torch.full((4,), terminated),
            truncated=torch.full((4,), truncated),
            bootstrap_discounts=torch.full((4,), 0.995),
            transition_ids=list(range(4)),
        )
        before = [parameter.detach().clone() for parameter in model.parameters()]
        metrics, _ = learner.update(batch)
        assert metrics
        assert all(np.isfinite(value) for value in metrics.values())
        assert any(
            not torch.equal(old, current)
            for old, current in zip(before, model.parameters(), strict=True)
        )
        action = int(learner.policy().act(next_observation, PolicyMode.EVALUATION))
        assert 0 <= action < 78
        environment.step(action)
    finally:
        environment.close()


def frame(clock: int) -> NativeGraphFrame:
    return NativeGraphFrame(
        (clock, clock / 20, 0, 0, 50, 0, 0, 1, 0, 0, 50, 5000, 2, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0)
    )


class Pipeline:
    def reset_episode(self) -> None:
        self.times = []

    def transform_observation(self, value: NativeGraphFrame) -> dict[str, np.ndarray]:
        self.times.append(value.channels[0])
        return {"synthetic": np.asarray(value.channels, dtype=np.float32)}


class Provider:
    def __init__(self) -> None:
        self.closed = 0
        self.generation = 0
        self.clock = 0
        self.coverage = True
        self.foreign = False
        self.eof = False
        self.reuse = False
        self.finish = False

    def reset(self, *, seed: int | None = None) -> FullQrReset:
        if not self.reuse:
            self.generation += 1
        self.clock = 0
        self.identity = EventStreamIdentity(
            "foreign" if self.foreign else "actor0", str(self.generation)
        )
        self.events = RewardEventCollector(self.identity)
        return FullQrReset(frame(0), self.events)

    def advance(self, action: int) -> FullQrStep | None:
        self.clock += 50
        if self.eof:
            return None
        self.events.record_motor(
            self.identity, sequence=self.clock // 50, race_time_ms=self.clock, large_motor=255
        )
        self.events.record_ui_boundary(
            self.identity, race_time_ms=self.clock, finish_active=self.finish
        )
        if self.coverage:
            self.events.seal_motor_through(self.identity, self.clock)
        return FullQrStep(frame(self.clock), 0.0)

    def close(self) -> None:
        self.closed += 1


def setup() -> tuple[FullQrEnvironment, Provider, Pipeline]:
    provider, pipeline = Provider(), Pipeline()
    trajectory = np.zeros((10_001, 3), dtype=np.float32)
    trajectory[:, 0] = np.arange(len(trajectory))
    environment = FullQrEnvironment(
        provider,
        pipeline,
        FullQrEnvironmentSettings(
            trajectory,
            RewardConfig(maximum_race_time_s=150, collision_penalty=0.15, collision_cooldown_s=0),
            actor="actor0",
        ),
    )
    return environment, provider, pipeline


def test_sdk_mapping_collision_delivery_and_fresh_reset_history() -> None:
    environment, provider, pipeline = setup()
    initial, info = environment.reset(seed=17)
    assert initial["synthetic"].shape == (23,)
    assert info["episode"] == "1"
    observation, reward, terminated, truncated, info = environment.step(77)
    assert np.isfinite(reward)
    assert not terminated
    assert not truncated
    assert info["collision_detected"]
    assert info["reward_collision"] == -0.15
    assert observation["synthetic"][0] == 50
    assert pipeline.times == [0, 50]
    assert provider.events.consumed_through_ms == 50
    environment.reset()
    assert pipeline.times == [0]
    assert provider.events.consumed_through_ms == 0
    assert environment.step(0)[4]["episode"] == "2"
    environment.close()
    environment.close()
    assert provider.closed == 1


def test_missing_source_or_eof_is_fatal_without_transition(subtests: pytest.Subtests) -> None:
    for fault in ("coverage", "eof"):
        with subtests.test(fault=fault):
            environment, provider, _ = setup()
            environment.reset()
            if fault == "coverage":
                provider.coverage = False
            else:
                provider.eof = True
            with pytest.raises(NativeLifecycleError, match="no transition returned"):
                environment.step(0)
            assert provider.closed == 1
            assert provider.events.consumed_through_ms == 0
            with pytest.raises(NativeLifecycleError):
                environment.reset()
