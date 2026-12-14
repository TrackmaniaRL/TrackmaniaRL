"""Game-free checks for the installed V5/V6 QR-DQN and IQN references."""

from __future__ import annotations

from importlib.resources import files
from math import isfinite
from pathlib import Path

import pytest
import torch

from tests.unit.experiments.test_graph_recovery import _frame
from tests.unit.trackmania._lidar_fixtures import _asset
from trackmaniarl.algorithms.value_based.policy import DiscreteValuePolicy
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay import UniformSampler
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.models.composite import CompositeValueModel
from trackmaniarl.models.contracts import RiskSpec, ValuePhase
from trackmaniarl.models.heads import FixedQuantileHead, ImplicitQuantileHead
from trackmaniarl.models.temporal import IdentityTemporalCore
from trackmaniarl.recipes import GRAPH_RECIPES
from trackmaniarl.recipes.graph import (
    BatchedIncidentEncoder,
    BoundaryGraphFeaturePipelineV5,
    IncidentGatedTrackGnnSimbaEncoderV6,
)


def _recipe(tmp_path: Path, name: str) -> RunSpec:
    source = files("trackmaniarl.recipes").joinpath(GRAPH_RECIPES[name]).read_text(encoding="utf-8")
    config = tmp_path / "run.yaml"
    config.write_text(
        source.replace("REPLACE_WITH_YOUR_MAP_UID", "trackmaniarl-test"), encoding="utf-8"
    )
    geometry = _asset(tmp_path)
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/my-map.geometry.npz").write_bytes(geometry.read_bytes())
    (tmp_path / "maps").mkdir()
    map_bytes = (tmp_path / "trackmaniarl-test.Map.Gbx").read_bytes()
    (tmp_path / "maps/my-map.Map.Gbx").write_bytes(map_bytes)
    spec = RunSpec.from_yaml(config)
    assert spec.run_id == spec.metadata["profile"] == name
    assert spec.training.n_step == spec.training.sequence_length == 1
    assert spec.components.environment.kwargs["config"]["limit_progress_by_kinematics"] is True
    assert spec.training.gamma == 0.995
    assert spec.training.batch_size == 256
    assert spec.components.replay_store.kwargs["capacity"] == 1_000_000
    assert spec.components.learner.kwargs["learning_rate"] == 1e-4
    assert spec.components.learner.kwargs["target_update_interval"] == 1000
    assert spec.training.offline_pretrain_updates == 0
    assert spec.distributed.actor_execution.device == "cpu"
    # Preserve the recipe's model and learning settings on a small CPU fixture.
    spec.components.replay_store.kwargs["capacity"] = 8
    spec.components.learner.kwargs["execution"].update(device="cpu", torch_threads=1)
    return spec


@torch.no_grad()
def _check_outputs(model: CompositeValueModel, frames: dict[str, torch.Tensor]) -> None:
    assert isinstance(model.encoder, BatchedIncidentEncoder)
    assert isinstance(model.temporal, IdentityTemporalCore)
    features = model.encode_frames(frames)
    assert features.shape == (2, 192)
    assert model.head.value is not None
    support = model.support(features, ValuePhase.EVALUATE)
    quantiles = model.head.evaluate_all(features, support)
    assert quantiles.shape == (2, 64, 78)
    scores = model.expected_all_actions(features, support, RiskSpec())
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores, quantiles.mean(dim=1))


def test_graph_recipe_learns_from_uniform_replay(tmp_path: Path, subtests: pytest.Subtests) -> None:
    for name, head in (("graph-qr-v1", FixedQuantileHead), ("graph-iqn-v1", ImplicitQuantileHead)):
        with subtests.test(recipe=name):
            case = tmp_path / name
            case.mkdir()
            _check_graph_recipe(case, name, head)


def _check_graph_recipe(tmp_path: Path, name: str, head: type) -> None:
    spec = _recipe(tmp_path, name)
    run = resolve_run(spec, base_dir=tmp_path)
    try:
        run.learner.setup(run.learner_context())
        model = run.learner.model
        assert isinstance(model.head, head)
        assert isinstance(run.sampler, UniformSampler)
        pipeline = run.feature_pipeline
        assert isinstance(pipeline, BoundaryGraphFeaturePipelineV5)
        observations = [
            pipeline.transform_observation(_frame(50 * i, (3 * i, 0), speed))
            for i, speed in enumerate((90.0, 60.0, 20.0))
        ]
        for i in range(2):
            run.replay_store.append(
                Transition(
                    observations[i],
                    77 - i,
                    3.0,
                    observations[i + 1],
                    i == 1,
                    False,
                    episode_id="sample",
                    step=i,
                )
            )
        batch = run.sampler.sample(run.replay_store, spec.training.batch_request(batch_size=2))
        _check_outputs(model, batch.observations)
        before = model.head.advantage.weight.detach().clone()
        metrics, _ = run.learner.update(batch)
        assert isfinite(metrics["loss/value"])
        assert not torch.equal(before, model.head.advantage.weight)
        torch.testing.assert_close(run.learner.target_model.head.advantage.weight, before)
        _check_masked_policy(run.learner.policy(), observations[1], tmp_path)
    finally:
        run.logger.close()


@torch.no_grad()
def _check_masked_policy(
    policy: DiscreteValuePolicy, observation: dict[str, torch.Tensor], tmp_path: Path
) -> None:
    # Reload exactly the same synthetic frame and weights through the original
    # V6 computation, then compare the scores and greedy action under a mask.
    checkpoint = tmp_path / "frame.pt"
    torch.save((observation, policy.export_state()), checkpoint)
    frame, weights = torch.load(checkpoint, weights_only=True)
    reference = IncidentGatedTrackGnnSimbaEncoderV6(
        context_residual_scale=0.02, spatial_residual_scale=0.02
    )
    policy.load_state(weights)
    reference.load_state_dict(policy.model.encoder.state_dict(), strict=True)
    inputs = {key: value.unsqueeze(0) for key, value in frame.items()}
    features = reference.eval()(inputs)
    torch.testing.assert_close(policy.model.encoder(inputs), features, atol=0, rtol=0)
    support = policy.model.support(features, ValuePhase.EVALUATE)
    scores = policy.model.head.evaluate_all(features, support).mean(dim=1)[0]
    allowed = (1, 25, 45, 70)
    policy.policy_action_ids = allowed
    expected = allowed[int(scores[list(allowed)].argmax())]
    assert policy.act(frame, PolicyMode.EVALUATION) == expected
    assert policy.last_q_max == pytest.approx(scores[expected].item())


def test_scheduled_evaluation_checks_loaded_geometry_without_reset(tmp_path: Path) -> None:
    run = resolve_run(_recipe(tmp_path, "graph-qr-v1"), base_dir=tmp_path)
    try:
        pipeline = run.feature_pipeline
        pipeline.transform_observation(_frame(0, (0, 0), 90.0))
        pinned = run.spec.evaluation.maps[0]
        run.environment_factory.validate_scheduled_evaluation_map(pinned, pipeline)
        second = pipeline.transform_observation(_frame(50, (3, 0), 30.0))
        assert second["recovery"][7] > 0
        # Same UID and map bytes, different boundary extension.
        other = _asset(tmp_path, lookahead_points=80)
        with pytest.raises(ValueError, match="V5 feature geometry"):
            pipeline.validate_scheduled_evaluation_map(
                pinned.model_copy(update={"geometry_path": other})
            )
    finally:
        run.logger.close()


@torch.no_grad()
def test_batch_adapter_preserves_axes_and_gates_learned_correction() -> None:
    encoder = BatchedIncidentEncoder().eval()
    frames = {
        "physics": torch.zeros(2, 3, 60),
        "track": torch.zeros(2, 3, 3, 88),
        "context": torch.zeros(2, 3, 29),
        "recovery": torch.zeros(2, 3, 8),
    }
    frames["recovery"][:, 0, 6] = 0.4
    frames["recovery"][:, 1, 7] = 0.25
    frames["recovery"][:, 2, 6:] = 0.5
    initial = encoder(frames)
    assert initial.shape == (2, 3, 192)
    encoder.recovery_adapter[-1].bias.fill_(1)
    adapted = encoder(frames)
    torch.testing.assert_close(adapted[:, :2], initial[:, :2], atol=0, rtol=0)
    torch.testing.assert_close(adapted[:, 2] - initial[:, 2], 0.01 * torch.ones(2, 192).tanh())
    single = {key: leaf[0, 2] for key, leaf in frames.items()}
    torch.testing.assert_close(encoder(single), adapted[0, 2])
    frames["recovery"] = frames["recovery"].transpose(0, 1)
    with pytest.raises(ValueError, match="recovery must have shape"):
        encoder(frames)
