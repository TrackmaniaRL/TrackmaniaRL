"""Construct CPU inference sessions without starting a training runtime."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trackmaniarl._version import __version__
from trackmaniarl.core.contracts import FeaturePipeline, Policy, PolicyMode, ReplicablePolicy
from trackmaniarl.core.fingerprint import policy_fingerprint
from trackmaniarl.core.pytree import policy_observation_snapshot
from trackmaniarl.core.runtime import _instantiate, isolated_runtime, learner_setup_context
from trackmaniarl.core.spec import ComponentSpec, RunSpec

_FORMAT = "trackmaniarl-policy-v1"
_CONTEXT_VERSION = 1
_TRAINING_ONLY_OPTIONS = (
    "model_initialization_checkpoint",
    "warm_start_submodules",
    "warm_start_required_tensors",
    "warm_start_action_prior",
    "warm_start_metadata",
    "freeze_warm_start_during_offline_pretraining",
    "base_dir",
)
_CONTROL_SETTINGS = (
    "expected_map_uid",
    "compact_action_ids",
    "control_backend",
    "restart_input",
    "decision_interval_ms",
    "action_repeat_frames",
    "steering_curve_path",
    "reward_points_path",
    "geometry_path",
)


@dataclass(frozen=True, slots=True)
class InferencePolicy:
    """A stateful inference session for one observation stream."""

    policy: Policy
    pipeline: FeaturePipeline

    def reset(self) -> None:
        for component in (self.pipeline, self.policy):
            reset = getattr(component, "reset_episode", None)
            if callable(reset):
                reset()

    def predict(self, observation: Any) -> Any:
        prepared = self.pipeline.transform_observation(observation)
        return self.policy.act(policy_observation_snapshot(prepared), PolicyMode.EVALUATION)


class PolicyReconstructionError(ValueError):
    """The component cannot be rebuilt using the portable inference context."""


@dataclass(frozen=True, slots=True)
class PolicyDefinition:
    """The portable policy configuration and the root for its relative assets."""

    config: dict[str, Any]
    root: Path

    @classmethod
    def from_spec(cls, spec: RunSpec, root: Path) -> PolicyDefinition:
        components = spec.components.model_dump(mode="json")
        config = {
            name: components[name] for name in ("learner", "model_factory", "feature_pipeline")
        }
        for key in _TRAINING_ONLY_OPTIONS:
            config["learner"]["kwargs"].pop(key, None)
        if environment := components["environment"]:
            config.update(_environment_metadata(environment["kwargs"]))
        config["profile"] = spec.model_dump(mode="json", include={"metadata"})["metadata"].get(
            "profile"
        )
        config["seed"] = spec.training_seed
        config["learner_context"] = {
            "version": _CONTEXT_VERSION,
            "total_transitions": spec.training.total_transitions,
        }
        return cls(config, root)

    @classmethod
    def load(cls, state: Mapping[str, Any], root: Path) -> InferencePolicy:
        if state.get("format") != _FORMAT or state.get("package") != __version__:
            raise ValueError("expected an inference policy from the installed TrackmaniaRL version")
        definition = cls(state["config"], root)
        if state["identity"] != policy_fingerprint(definition.config, root):
            raise ValueError("policy configuration, code or map assets differ from export")
        return definition._restore(state["policy"])

    def build(self, learner_state: Mapping[str, Any] | None = None) -> InferencePolicy:
        config, root = self.config, self.root
        with isolated_runtime():
            pipeline = _instantiate(
                ComponentSpec.model_validate(config["feature_pipeline"]), base_dir=root
            )
            factory = config["model_factory"]
            model = _instantiate(ComponentSpec.model_validate(factory)) if factory else None
            learner = ComponentSpec.model_validate(config["learner"])
            if _is_builtin_learner(learner):
                learner.kwargs["execution"] = {"device": "cpu", "precision": "float32"}
            instance = _instantiate(
                learner, model_factory=model, seed=config["seed"], base_dir=root
            )
            instance.setup(
                learner_setup_context(
                    model,
                    pipeline,
                    seed=config["seed"],
                    total_transitions=_inference_budget(config),
                    restoring_checkpoint=True,
                )
            )
            if learner_state is not None:
                load = getattr(instance, "load_policy_state_dict", instance.load_state_dict)
                load(learner_state)
            return InferencePolicy(instance.policy(), pipeline)

    def bundle(
        self, actor: ReplicablePolicy, *, version: int, training_id: str | None
    ) -> dict[str, Any]:
        policy_state = dict(actor.export_state())
        # A replicable actor may still require a logger or a training directory.
        try:
            self._restore(policy_state)
        except Exception as error:
            raise PolicyReconstructionError(
                f"Cannot reconstruct inference policy without training resources: {error}"
            ) from error
        return {
            "format": _FORMAT,
            "package": __version__,
            "config": self.config,
            "identity": policy_fingerprint(self.config, self.root),
            "policy_version": version,
            "training_run_id": training_id,
            "policy": policy_state,
        }

    def _restore(self, policy_state: Mapping[str, Any]) -> InferencePolicy:
        actor = self.build()
        if not isinstance(actor.policy, ReplicablePolicy):
            raise TypeError("inference requires a replicable policy")
        with isolated_runtime():
            actor.policy.load_state(policy_state)
            actor.reset()
        return actor


def _environment_metadata(options: Mapping[str, Any]) -> dict[str, Any]:
    settings = options.get("config")
    controls = {}
    if isinstance(settings, Mapping):
        controls = {key: settings[key] for key in _CONTROL_SETTINGS if key in settings}
    return {"controls": controls, "capture": options.get("capture")}


def _is_builtin_learner(learner: ComponentSpec) -> bool:
    module = learner.class_path.partition(":")[0]
    return module == "trackmaniarl.algorithms" or module.startswith("trackmaniarl.algorithms.")


def _inference_budget(config: Mapping[str, Any]) -> int | None:
    if "learner_context" not in config:
        return None  # Older v1 bundles had only the seed.
    context = config["learner_context"]
    if (
        not isinstance(context, Mapping)
        or type(context.get("version")) is not int
        or context["version"] != _CONTEXT_VERSION
    ):
        raise ValueError("Unsupported policy learner context version")
    total = context.get("total_transitions")
    if type(total) is not int or total < 1:
        raise ValueError("Policy total_transitions must be a positive integer")
    return total
