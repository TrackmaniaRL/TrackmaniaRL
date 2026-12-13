"""Local training and prediction from trusted, reconstructible components."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from trackmaniarl._version import __version__
from trackmaniarl.core.attempts import checkpoint_attempt, original_attempt, reserve_attempt
from trackmaniarl.core.builtins import TorchCheckpointCodec
from trackmaniarl.core.contracts import (
    EnvironmentFactory,
    FeaturePipeline,
    Policy,
    PolicyMode,
    ReplicablePolicy,
)
from trackmaniarl.core.fingerprint import policy_fingerprint, run_fingerprint
from trackmaniarl.core.local_progress import validate_local_progress
from trackmaniarl.core.pytree import policy_observation_snapshot
from trackmaniarl.core.runtime import (
    _instantiate,
    import_symbol,
    isolated_runtime,
    learner_setup_context,
    resolve_run,
)
from trackmaniarl.core.spec import ComponentSpec, RunSpec
from trackmaniarl.core.training import Trainer, TrainingResult

_FORMAT = "trackmaniarl-policy-v1"


@dataclass(frozen=True, slots=True)
class FitResult(TrainingResult):
    """Local progress, last retained recovery point and final inference artifact."""

    last_checkpoint: Path | None
    policy_path: Path | None
    training_run_id: str | None
    run_dir: Path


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


def _configuration(
    source: RunSpec | str | Path, directory: str | Path | None
) -> tuple[RunSpec, Path]:
    if isinstance(source, RunSpec):
        return source, Path(directory or ".").resolve()
    path = Path(source).resolve()
    return RunSpec.from_yaml(path), Path(directory or path.parent).resolve()


def fit(  # noqa: PLR0913 - explicit lifecycle options
    source: RunSpec | str | Path,
    *,
    directory: str | Path | None = None,
    resume: str | Path | None = None,
    stop_file: str | Path | None = None,
) -> FitResult:
    """Train synchronously. New attempts use a free run ID beside existing artifacts."""
    spec, root = _configuration(source, directory)
    if spec.runtime == "async":
        raise ValueError("use trackmaniarl train for an explicitly asynchronous run")
    if spec.training.offline_pretrain_updates:
        raise ValueError("Local training does not import demonstrations. Use offline-pretrain.")
    if stop_file is not None and Path(stop_file).exists():
        raise ValueError(f"Stop file already exists. Remove it before starting: {stop_file}")
    spec = reserve_attempt(spec, root) if resume is None else checkpoint_attempt(spec, root, resume)
    run = resolve_run(spec, base_dir=root)
    with closing(run.logger):
        trainer = Trainer(run, resume_checkpoint=resume, stop_file=stop_file)
        result = trainer.train()
        policy = run.learner.policy()
        exported = None
        if isinstance(policy, ReplicablePolicy):
            output = run.run_dir / f"policy-{result.updates:08d}.pt"
            try:
                _save_policy(
                    run.spec,
                    root,
                    policy,
                    output,
                    version=result.updates,
                    training_id=trainer.training_run_id,
                )
            except _PolicyReconstructionError as error:
                warnings.warn(
                    f"Skipping optional policy export. {error}", RuntimeWarning, stacklevel=2
                )
            else:
                exported = output
        return FitResult(
            result.episodes,
            result.transitions,
            result.updates,
            result.checkpoints,
            result.evaluation,
            next(
                (
                    path
                    for path in reversed(result.checkpoints)
                    if path.parent == run.run_dir / "checkpoints"
                ),
                None,
            ),
            exported,
            trainer.training_run_id,
            run.run_dir,
        )


def evaluate(  # noqa: PLR0913 - explicit lifecycle options
    actor: InferencePolicy,
    environment: EnvironmentFactory,
    *,
    trials: int = 4,
    seed: int = 1_000_000,
    max_steps: int = 2_000,
    details: bool = False,
) -> dict[str, float]:
    """Report mean return and optionally end counts, lengths and per-trial returns."""
    if trials < 1 or max_steps < 1:
        raise ValueError("trials and max_steps must be positive")
    scores = []
    breakdown: dict[str, float] = {"terminated": 0.0, "truncated": 0.0, "capped": 0.0}
    for trial in range(seed, seed + trials):
        with ExitStack() as cleanup:
            env = environment.create(seed=trial)
            for name in ("close", "release_controls"):
                callback = getattr(env, name, None)
                if callable(callback):
                    cleanup.callback(callback)
            actor.reset()
            observation, _ = env.reset(seed=trial)
            score = 0.0
            steps = 0
            for _ in range(max_steps):
                steps += 1
                observation, reward, terminated, truncated, _ = env.step(actor.predict(observation))
                score += float(reward)
                if terminated or truncated:
                    break
            if details:
                breakdown["terminated"] += float(terminated)
                breakdown["truncated"] += float(truncated)
                breakdown["capped"] += float(not (terminated or truncated))
                breakdown[f"trial/{trial - seed}/steps"] = float(steps)
                breakdown[f"trial/{trial - seed}/return"] = score
            scores.append(score)
    summary = {"score": mean(scores), "trials": float(trials)}
    return summary | breakdown if details else summary


def _policy_config(spec: RunSpec) -> dict[str, Any]:
    components = spec.components.model_dump(mode="json")
    config = {name: components[name] for name in ("learner", "model_factory", "feature_pipeline")}
    options = config["learner"]["kwargs"]
    for key in (
        "model_initialization_checkpoint",
        "warm_start_submodules",
        "warm_start_required_tensors",
        "warm_start_action_prior",
        "warm_start_metadata",
        "freeze_warm_start_during_offline_pretraining",
        "base_dir",
    ):
        options.pop(key, None)
    environment = components["environment"]
    if environment:
        settings = environment["kwargs"].get("config", {})
        if not isinstance(settings, Mapping):
            settings = {}
        config["controls"] = {
            key: settings[key]
            for key in (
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
            if key in settings
        }
        config["capture"] = environment["kwargs"].get("capture")
    config["profile"] = spec.model_dump(mode="json", include={"metadata"})["metadata"].get(
        "profile"
    )
    config["seed"] = spec.training_seed
    config["learner_context"] = {"version": 1, "total_transitions": spec.training.total_transitions}
    return config


class _PolicyReconstructionError(ValueError):
    """The component cannot be rebuilt using the portable inference context."""


def _inference_budget(config: Mapping[str, Any]) -> int | None:
    if "learner_context" not in config:
        return None  # Older v1 bundles had only the seed.
    context = config["learner_context"]
    if (
        not isinstance(context, Mapping)
        or type(context.get("version")) is not int
        or context["version"] != 1
    ):
        raise ValueError("Unsupported policy learner context version")
    total = context.get("total_transitions")
    if type(total) is not int or total < 1:
        raise ValueError("Policy total_transitions must be a positive integer")
    return total


def _save_policy(  # noqa: PLR0913 - explicit lifecycle options
    spec: RunSpec,
    root: Path,
    actor: ReplicablePolicy,
    output: Path,
    *,
    version: int,
    training_id: str | None,
    overwrite: bool = True,
) -> None:
    config = _policy_config(spec)
    policy_state = dict(actor.export_state())
    # A replicable actor may still rely on a logger, run_dir or another
    # training-only dependency. Do not publish a bundle we cannot reconstruct.
    try:
        _restore_actor(config, root, policy_state)
    except Exception as error:
        raise _PolicyReconstructionError(
            f"Cannot reconstruct inference policy without training resources: {error}"
        ) from error
    TorchCheckpointCodec().save(
        {
            "format": _FORMAT,
            "package": __version__,
            "config": config,
            "identity": policy_fingerprint(config, root),
            "policy_version": version,
            "training_run_id": training_id,
            "policy": policy_state,
        },
        output,
        overwrite=overwrite,
    )


def export_policy(  # noqa: PLR0913 - explicit lifecycle options
    source: RunSpec | str | Path,
    checkpoint: str | Path,
    output: str | Path,
    *,
    directory: str | Path | None = None,
) -> Path:
    """Extract the evaluated policy or current online weights from a matching checkpoint."""
    spec, root = _configuration(source, directory)
    spec = original_attempt(spec, root, checkpoint) or spec
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(destination)
    codec = _instantiate(spec.components.checkpoint_codec)
    state = codec.load(Path(checkpoint))
    if state.get("run_fingerprint") != run_fingerprint(spec, root):
        raise ValueError("policy export requires the original training configuration and assets")
    if "counters" in state:
        validate_local_progress(spec, import_symbol(spec.components.learner.class_path), state)
    actor = _reconstruct(_policy_config(spec), root, learner_state=state["learner"])
    if not isinstance(actor.policy, ReplicablePolicy):
        raise TypeError("policy export requires export_state and load_state")
    version = (
        state["counters"]["updates"]
        if "counters" in state
        else state.get("evaluated_policy_version")
    )
    if version is None:
        version = state["distributed"]["updates"]
    if type(version) is not int or version < 0:
        raise ValueError("Expected a nonnegative integer policy version")
    _save_policy(
        spec,
        root,
        actor.policy,
        destination,
        version=version,
        training_id=state.get("training_run_id"),
        overwrite=False,
    )
    return destination


def _reconstruct(
    config: dict[str, Any],
    root: Path,
    *,
    learner_state: Mapping[str, Any] | None = None,
) -> InferencePolicy:
    # Construct only the inference dependencies. Do not initialize a logger, replay,
    # game environment, external tracker or remote runtime from an exported policy.
    with isolated_runtime():
        pipeline = _instantiate(
            ComponentSpec.model_validate(config["feature_pipeline"]), base_dir=root
        )
        factory = config["model_factory"]
        model = _instantiate(ComponentSpec.model_validate(factory)) if factory else None
        learner = ComponentSpec.model_validate(config["learner"])
        if learner.class_path.startswith("trackmaniarl.algorithms"):
            learner.kwargs["execution"] = {"device": "cpu", "precision": "float32"}
        instance = _instantiate(learner, model_factory=model, seed=config["seed"], base_dir=root)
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


def initial_policy(
    source: RunSpec | str | Path, *, directory: str | Path | None = None
) -> InferencePolicy:
    """Create a fresh CPU baseline without loading warm-start or optimizer state."""
    spec, root = _configuration(source, directory)
    return _reconstruct(_policy_config(spec), root)


def load_policy(path: str | Path, *, directory: str | Path | None = None) -> InferencePolicy:
    """Open a trusted inference bundle on CPU. Resolve relative map assets under directory."""
    state = TorchCheckpointCodec().load(Path(path))
    if state.get("format") != _FORMAT or state.get("package") != __version__:
        raise ValueError("expected an inference policy from the installed TrackmaniaRL version")
    root = Path(directory or Path(path).parent).resolve()
    config = state["config"]
    if state["identity"] != policy_fingerprint(config, root):
        raise ValueError("policy configuration, code or map assets differ from export")
    return _restore_actor(config, root, state["policy"])


def _restore_actor(
    config: dict[str, Any], root: Path, policy_state: Mapping[str, Any]
) -> InferencePolicy:
    actor = _reconstruct(config, root)
    if not isinstance(actor.policy, ReplicablePolicy):
        raise TypeError("inference requires a replicable policy")
    with isolated_runtime():
        actor.policy.load_state(policy_state)
        actor.reset()
    return actor
