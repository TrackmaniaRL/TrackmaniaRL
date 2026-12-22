"""Initialize dueling IQN action preferences from a driving BC classifier."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
import yaml

from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.models.bc_transfer import value_prior
from trackmaniarl.models.heads import ImplicitQuantileHead
from trackmaniarl.models.loading import WarmStartOptions, apply_bc_weights, bc_model_state
from trackmaniarl.trackmania.actions import BRAKE_TAP_ACTION_IDS
from trackmaniarl.trackmania.imitation_learning.camera.config import (
    camera_identity,
    require_canonical_actions,
)
from trackmaniarl.trackmania.imitation_learning.camera.labels import LABEL_VERSION


def initialize_iqn_head(head: Any, state: dict[str, torch.Tensor]) -> None:
    """Preserve classifier argmax while leaving return calibration to RL.

    The quantile embedding initially equals one (SiLU inverse of one in bias).
    Quantiles begin identical, but their IQN gradients differ and can learn a
    distribution. Centered, scaled classification logits are only an action prior.
    """
    if (
        not isinstance(head, ImplicitQuantileHead)
        or head.value is None
        or state["head.weight"].shape != head.advantage.weight.shape
        or state["head.bias"].shape != head.advantage.bias.shape
    ):
        raise ValueError("BC classifier does not match the dueling IQN action space")
    head.load_state_dict({**head.state_dict(), **value_prior(head, state)})


def export_iqn_checkpoint(
    config_path: Path, checkpoint_path: Path, *, preserve_exploration: bool = False
) -> tuple[Path, Path]:
    """Return the new IQN initialization checkpoint and its warm-start configuration."""
    config_path = config_path.resolve()
    output = checkpoint_path.resolve().with_name("iqn-bc-initialized.pt")
    target_config = config_path.with_stem(config_path.stem + "-warm")
    for path in (output, target_config):
        if path.exists():
            raise FileExistsError(path)
    codec = TorchCheckpointCodec()
    checkpoint = codec.load(checkpoint_path)
    if checkpoint.get("schema_version") != "trackmaniarl-bc-policy-v2":
        raise ValueError("export requires a selected BC policy checkpoint")
    if checkpoint.get("label_estimator") != LABEL_VERSION:
        raise ValueError("unsupported camera label estimator")
    source = checkpoint.get("learner", {})
    state = bc_model_state(source)
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError("BC checkpoint contains non-finite model tensors")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    spec = RunSpec.model_validate(config)
    identity = camera_identity(spec)
    if checkpoint.get("camera_identity") != identity:
        raise ValueError(
            "camera preprocessing, capture, map or action contract differs or is missing"
        )
    run = resolve_run(spec, base_dir=config_path.parent)
    try:
        # A custom factory may supply an action order omitted from the YAML.
        environment = getattr(run.environment_factory, "config", None)
        require_canonical_actions(getattr(environment, "compact_action_ids", None))
        _configure_warm_start(config, output, preserve_exploration=preserve_exploration)
        learner: Any = run.learner
        learner.setup(
            {"seed": run.spec.seed, "run_dir": output.parent, "model_factory": run.model_factory}
        )
        head = learner.model.head
        if not isinstance(head, ImplicitQuantileHead) or head.value is None:
            raise ValueError("driving BC export requires a dueling IQN head")
        apply_bc_weights(
            learner.model,
            source,
            WarmStartOptions(
                submodules=("encoder", "temporal"),
                metadata={"action_ids": BRAKE_TAP_ACTION_IDS},
                action_prior=True,
            ),
        )
        learner.target_model.load_state_dict(learner.model.state_dict())
        # Reserve both names exclusively, including when two exports race.
        with ExitStack() as cleanup:
            output.touch(exist_ok=False)
            cleanup.callback(output.unlink, missing_ok=True)
            with target_config.open("x", encoding="utf-8") as stream:
                cleanup.callback(target_config.unlink, missing_ok=True)
                codec.save(
                    {
                        "learner": learner.state_dict(),
                        "required_warm_start_metadata": ("camera_identity",),
                        "camera_identity": identity,
                        "label_estimator": LABEL_VERSION,
                        "dataset_fingerprint": source.get("dataset_fingerprint"),
                    },
                    output,
                )
                yaml.safe_dump(config, stream, sort_keys=False)
            cleanup.pop_all()
    finally:
        run.logger.close()
    print(f"IQN initialization: {output}\nRL config: {target_config}")
    return output, target_config


def _configure_warm_start(
    config: dict[str, Any], output: Path, *, preserve_exploration: bool
) -> None:
    config["run_id"] += "-bc-start"
    kwargs = config["components"]["learner"]["kwargs"]
    kwargs["model_initialization_checkpoint"] = str(output)
    kwargs["warm_start_submodules"] = ["encoder", "temporal", "head"]
    if not preserve_exploration:
        config.setdefault("distributed", {}).update(
            epsilon_start=0.15,
            epsilon_final=0.03,
            epsilon_decay_transitions=200_000,
            epsilon_decay_updates=None,
        )
        kwargs["exploration_epsilon"] = 0.15
    config["training"]["warmup_transitions"] = 1000
    RunSpec.model_validate(config)
