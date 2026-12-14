"""Exercise the documented no-control LiDAR window against recurrent replay."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.integration.trackmania.workflow_fixtures import base_config, bc_config
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.models.composite import BatchLayout
from trackmaniarl.models.contracts import RiskSpec, ValuePhase

_ACTIONS = [0, 1, 3, 39, 72, 73, 75]


def _config(directory: Path) -> dict[str, Any]:
    config = base_config(directory)
    components = config["components"]
    components["environment"]["kwargs"]["config"]["compact_action_ids"] = _ACTIONS
    components["feature_pipeline"]["kwargs"]["config"].update(
        include_track_relative=False,
        include_control_inputs=False,
    )
    components["learner"]["kwargs"].pop("action_selector")
    components["learner"]["kwargs"].update(execution={"device": "cpu"}, burn_in=2)
    config["training"]["sequence_length"] = 8
    model = components["model_factory"]["kwargs"]
    model["encoder"]["kwargs"]["config"].update(
        telemetry_dim=17, hidden_dim=8, output_dim=8, spatial_bins=12
    )
    model["temporal"] = {
        "class_path": "trackmaniarl.models.temporal:GruTemporalCore",
        "kwargs": {"input_dim": 8, "hidden_dim": 8},
    }
    model["head"]["kwargs"]["config"].update(action_count=len(_ACTIONS), feature_dim=8)
    return config


def _train_bc(config: dict[str, Any], path: Path) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    source = bc_config(deepcopy(config))
    source["training"]["sequence_length"] = 1
    components = source["components"]
    components["model_factory"]["kwargs"].update(
        action_ids=_ACTIONS, history_length=8, telemetry_dim=17, spatial_bins=12, burn_in=2
    )
    components["environment"]["kwargs"]["config"]["compact_action_ids"] = _ACTIONS
    components["feature_pipeline"]["kwargs"]["config"].update(
        history_length=8, mask_current_control_inputs=False
    )
    components["learner"]["kwargs"]["execution"] = {"device": "cpu"}
    run = resolve_run(RunSpec.model_validate(source), base_dir=path.parent)
    try:
        run.learner.setup(run.learner_context())
        pipeline = run.feature_pipeline
        frames = []
        for step in range(8):
            raw = pipeline.synthetic_observation()
            raw[3], raw[4], raw[7] = step * 10, step, step + 1
            frames.append(pipeline.transform_observation(raw))
        batch = {key: torch.stack([x[key] for x in frames]) for key in frames[-1]}
        run.learner.train_batch(batch, torch.arange(8) % 7, torch.ones(7))
        run.checkpoint_codec.save(
            {
                **pipeline.warm_start_metadata(run.spec),
                "schema_version": "trackmaniarl-bc-policy-v2",
                "learner": run.learner.state_dict(),
            },
            path,
        )
        with torch.no_grad():
            return frames[-1], run.learner.model(batch)[-1]
    finally:
        run.logger.close()


def test_lidar_window_to_replay_gru_preserves_full_window_preferences(tmp_path: Path) -> None:
    config = _config(tmp_path)
    path = tmp_path / "student.pt"
    window, logits = _train_bc(config, path)
    config["components"]["learner"]["kwargs"].update(
        model_initialization_checkpoint=str(path), warm_start_action_prior=True
    )
    run = resolve_run(RunSpec.model_validate(config), base_dir=tmp_path)
    try:
        context = run.learner_context()
        context.pop("run_dir", None)
        run.learner.setup(context)
        model = run.learner.model
        torch.testing.assert_close(model.state_dict(), run.learner.target_model.state_dict())
        hidden = model.initial_policy_state(1, torch.device("cpu"))
        for step in range(8):
            raw = run.feature_pipeline.synthetic_observation()
            raw[3], raw[4], raw[7] = step * 10, step, step + 1
            frame = run.feature_pipeline.transform_observation(raw)
            torch.testing.assert_close(frame, {k: v[step] for k, v in window.items()})
            features, hidden = model.policy_step({k: v[None] for k, v in frame.items()}, hidden)
        encoded = model.encode_sequence(
            {k: v[None] for k, v in window.items()}, BatchLayout.SEQUENCE, 2
        )
        torch.testing.assert_close(features, encoded[:, -1])
        support = model.support(features, ValuePhase.EVALUATE)
        q = model.expected_all_actions(features, support, RiskSpec())[0]
        torch.testing.assert_close(q, 0.1 * (logits - logits.mean()))
        q.square().sum().backward()
        assert model.temporal.recurrent.weight_ih_l0.grad.abs().sum() > 0
    finally:
        run.logger.close()

    for change in ("sequence", "sensor", "controls"):
        bad = deepcopy(config)
        lidar = bad["components"]["feature_pipeline"]["kwargs"]["config"]
        if change == "sequence":
            bad["training"]["sequence_length"] = 6
        elif change == "sensor":
            lidar["max_speed_mps"] = 50
        else:
            lidar.update(include_control_inputs=True, mask_current_control_inputs=True)
        invalid = resolve_run(RunSpec.model_validate(bad), base_dir=tmp_path)
        try:
            with pytest.raises(ValueError, match="sensor_contract"):
                invalid.learner.setup(invalid.learner_context())
        finally:
            invalid.logger.close()
