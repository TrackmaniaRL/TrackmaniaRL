"""Tiny CPU variants of the generated RunSpecs, retaining each actual model factory."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import torch

from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.trackmania.imitation_learning import BehaviorCloningLearner
from trackmaniarl.trackmania.imitation_learning.vision.model import (
    VisionBehaviorCloningModelFactory,
)

VALUE_ALGORITHMS = ("q", "qr", "iqn", "fqf")
OFF_POLICY = (*VALUE_ALGORITHMS, "sac", "redq", "tqc", "sd-sac")
ALGORITHMS = (*OFF_POLICY, "ppo")
_CPU = {"device": "cpu", "precision": "float32", "torch_threads": 1}
_WIDTH = 8


def assert_action(action: Any) -> None:
    if isinstance(action, (int, np.integer)):
        assert 0 <= action < 78
        return
    vector = np.asarray(action)
    assert vector.shape == (3,)
    assert np.all(vector >= [0, 0, -1])
    assert np.all(vector <= [1, 1, 1])


def compact_model(components: dict[str, Any], algorithm: str) -> None:
    learner = components["learner"]["kwargs"]
    learner["execution"] = _CPU.copy()
    if algorithm == "ppo":
        learner.update(update_epochs=1, minibatch_size=4)
    if algorithm == "redq":
        # Exercise the actor in an eight-transition smoke test.
        learner["policy_update_interval"] = 2
    factory = components["model_factory"]
    model = factory.setdefault("kwargs", {})
    if algorithm in VALUE_ALGORITHMS:
        _compact_value_model(model, algorithm)
    elif "encoder" in model:
        model["config"] = {"feature_dim": _WIDTH, "critic_count": 3, "quantile_count": 5}
    elif factory["class_path"].endswith(":VisionActorCriticModelFactory"):
        model["config"] = {"hidden_dim": _WIDTH, "critic_count": 3, "quantile_count": 5}
    elif algorithm == "tqc":
        model["config"] = {"hidden_dim": _WIDTH, "critics": 2, "quantiles": 5}
    else:
        model["hidden_dim"] = _WIDTH
        if algorithm == "redq":
            model["critic_count"] = 3
    if "encoder" in model:
        _compact_encoder(model["encoder"])


def _compact_value_model(model: dict[str, Any], algorithm: str) -> None:
    model["temporal"]["kwargs"]["input_dim"] = _WIDTH
    head = model["head"]["kwargs"]
    head.get("config", head)["feature_dim"] = _WIDTH
    if algorithm == "fqf":
        model["strategy"]["kwargs"].update(feature_dim=_WIDTH, fraction_count=4)
    if algorithm == "iqn":
        for key in ("train_quantile_count", "target_quantile_count", "evaluation_quantile_count"):
            model["strategy"]["kwargs"][key] = 4


def _compact_encoder(encoder: dict[str, Any]) -> None:
    settings = encoder.setdefault("kwargs", {})
    if "config" in settings:
        settings["config"].update(hidden_dim=16, output_dim=_WIDTH)
    else:
        settings["output_dim"] = _WIDTH
        if "lidar" in settings:
            settings["lidar"].update(hidden_dim=16, output_dim=_WIDTH)
        if encoder["class_path"].endswith(":MlpSensorEncoder"):
            settings["hidden_dim"] = 16


def trained_vision_checkpoint(path: Path, spec: RunSpec) -> Path:
    factory = VisionBehaviorCloningModelFactory((0, 36, 72), {"hidden_dim": _WIDTH})
    learner = BehaviorCloningLearner(execution=_CPU)
    learner.setup({"seed": 17, "model_factory": factory})
    key = "encoder.convolution.0.weight"
    before = learner.state_dict()["model"][key].clone()
    images = torch.rand(3, 4, 8, 8)
    metrics = learner.train_batch({"images": images}, torch.tensor([0, 1, 2]), torch.ones(3))
    assert all(np.isfinite(v) for v in metrics.values())
    state = learner.state_dict()
    assert not torch.equal(before, state["model"][key])
    run = resolve_run(spec)
    with closing(run.logger):
        metadata = run.feature_pipeline.warm_start_metadata(spec)
    TorchCheckpointCodec().save(
        {**metadata, "schema_version": "trackmaniarl-bc-policy-v2", "learner": state}, path
    )
    return path


def assert_initialized_encoder(spec: RunSpec, checkpoint: Path, algorithm: str) -> None:
    """Compare every tensor before RL training and verify the target snapshot too."""
    source = TorchCheckpointCodec().load(checkpoint)["learner"]["model"]
    reference = {
        key.removeprefix("encoder."): value
        for key, value in source.items()
        if key.startswith("encoder.")
    }
    assert reference
    probe = resolve_run(spec)
    with closing(probe.logger):
        context = probe.learner_context()
        context.pop("run_dir")  # isolated probe, Trainer writes the manifest for the real run
        probe.learner.setup(context)
        branch = "encoder" if algorithm in VALUE_ALGORITHMS else "actor.encoder"
        learner: Any = probe.learner
        for model in (learner.model, getattr(learner, "target_model", None)):
            if model is not None:
                encoder = model.get_submodule(branch)
                torch.testing.assert_close(encoder.state_dict(), reference, rtol=0, atol=0)


def assert_transfer_record(run_dir: Path, source: Path) -> None:
    report = json.loads((run_dir / "warm-start.json").read_text(encoding="utf-8"))
    assert Path(report["source"]) == source
    assert report["matched"]
    assert all(k.startswith(("encoder.", "actor.encoder.")) for k in report["matched"])
