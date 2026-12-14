"""Local training and prediction from trusted, reconstructible components."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.checkpoints.schema import training_learner_state
from trackmaniarl.core.config.fingerprint import run_fingerprint
from trackmaniarl.core.config.resolved import revalidate_spec
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.contracts import EnvironmentFactory, ReplicablePolicy
from trackmaniarl.core.policy.inference import InferencePolicy as InferencePolicy
from trackmaniarl.core.policy.inference import PolicyDefinition, PolicyReconstructionError
from trackmaniarl.core.runtime.attempts import checkpoint_attempt, original_attempt, reserve_attempt
from trackmaniarl.core.runtime.resolution import (
    ResolvedRun,
    _instantiate,
    import_symbol,
    resolve_run,
)
from trackmaniarl.core.training.progress import validate_local_progress
from trackmaniarl.core.training.support import TrainingResult, restored_training_run_id
from trackmaniarl.core.training.trainer import Trainer


@dataclass(frozen=True, slots=True)
class FitResult(TrainingResult):
    """Local progress, last retained recovery point and final inference artifact."""

    last_checkpoint: Path | None
    policy_path: Path | None
    training_run_id: str | None
    run_dir: Path


def _configuration(
    source: RunSpec | str | Path, directory: str | Path | None
) -> tuple[RunSpec, Path]:
    if isinstance(source, RunSpec):
        return revalidate_spec(source), Path(directory or ".").resolve()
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
        exported = _export_final_policy(run, result.updates, trainer.training_run_id)
    checkpoints = run.run_dir / "checkpoints"
    last = next((p for p in reversed(result.checkpoints) if p.parent == checkpoints), None)
    return FitResult(
        episodes=result.episodes,
        transitions=result.transitions,
        updates=result.updates,
        checkpoints=result.checkpoints,
        evaluation=result.evaluation,
        last_checkpoint=last,
        policy_path=exported,
        training_run_id=trainer.training_run_id,
        run_dir=run.run_dir,
    )


def _export_final_policy(run: ResolvedRun, updates: int, training_id: str | None) -> Path | None:
    policy = run.learner.policy()
    if not isinstance(policy, ReplicablePolicy):
        return None
    definition = PolicyDefinition.from_spec(run.spec, run.base_dir)
    try:
        bundle = definition.bundle(policy, version=updates, training_id=training_id)
    except PolicyReconstructionError as error:
        warnings.warn(f"Skipping optional policy export. {error}", RuntimeWarning, stacklevel=3)
        return None
    output = run.run_dir / f"policy-{updates:08d}.pt"
    TorchCheckpointCodec().save(bundle, output)
    return output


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
    if type(trials) is not int or type(max_steps) is not int or trials < 1 or max_steps < 1:
        raise ValueError("trials and max_steps must be positive integers")
    scores = []
    breakdown: dict[str, float] = {"terminated": 0.0, "truncated": 0.0, "capped": 0.0}
    for index, trial_seed in enumerate(range(seed, seed + trials)):
        trial = _evaluate_trial(actor, environment, seed=trial_seed, max_steps=max_steps)
        scores.append(trial.score)
        if details:
            breakdown["terminated"] += float(trial.terminated)
            breakdown["truncated"] += float(trial.truncated)
            breakdown["capped"] += float(trial.capped)
            breakdown[f"trial/{index}/steps"] = float(trial.steps)
            breakdown[f"trial/{index}/return"] = trial.score
    summary = {"score": mean(scores), "trials": float(trials)}
    return summary | breakdown if details else summary


@dataclass(frozen=True, slots=True)
class _TrialResult:
    score: float
    steps: int
    terminated: bool
    truncated: bool

    @property
    def capped(self) -> bool:
        return not (self.terminated or self.truncated)


def _evaluate_trial(  # noqa: PLR0913 - a trial has its own seed and step budget
    actor: InferencePolicy, environment: EnvironmentFactory, *, seed: int, max_steps: int
) -> _TrialResult:
    with ExitStack() as cleanup:
        env = environment.create(seed=seed)
        # ExitStack releases controls before closing, even if a callback fails.
        for name in ("close", "release_controls"):
            callback = getattr(env, name, None)
            if callable(callback):
                cleanup.callback(callback)
        actor.reset()
        observation, _ = env.reset(seed=seed)
        score = 0.0
        for steps in range(1, max_steps + 1):
            observation, reward, terminated, truncated, _ = env.step(actor.predict(observation))
            score += float(reward)
            if terminated or truncated:
                return _TrialResult(score, steps, terminated, truncated)
        return _TrialResult(score, max_steps, terminated=False, truncated=False)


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
    learner_state = training_learner_state(state)
    version = _checkpoint_policy_version(spec, state)
    definition = PolicyDefinition.from_spec(spec, root)
    actor = definition.build(learner_state)
    if not isinstance(actor.policy, ReplicablePolicy):
        raise TypeError("policy export requires export_state and load_state")
    bundle = definition.bundle(actor.policy, version=version, training_id=state["training_run_id"])
    TorchCheckpointCodec().save(bundle, destination, overwrite=False)
    return destination


def _checkpoint_policy_version(spec: RunSpec, state: Mapping[str, Any]) -> int:
    if "counters" in state:
        validate_local_progress(spec, import_symbol(spec.components.learner.class_path), state)
        return int(state["counters"]["updates"])

    restored_training_run_id(state, spec)
    distributed = state.get("distributed")
    if not isinstance(distributed, Mapping):
        raise ValueError("Training checkpoint is missing counters")
    updates = distributed.get("updates")
    if type(updates) is not int or updates < 0:
        raise ValueError("Expected a nonnegative integer update count")
    version = state.get("evaluated_policy_version")
    if version is None:
        return updates
    if type(version) is not int or not 0 <= version <= updates:
        raise ValueError("Expected an evaluated policy version between zero and trainer updates")
    return version


def initial_policy(
    source: RunSpec | str | Path, *, directory: str | Path | None = None
) -> InferencePolicy:
    """Create a fresh CPU baseline without loading warm-start or optimizer state."""
    spec, root = _configuration(source, directory)
    return PolicyDefinition.from_spec(spec, root).build()


def load_policy(path: str | Path, *, directory: str | Path | None = None) -> InferencePolicy:
    """Open a trusted inference bundle on CPU. Resolve relative map assets under directory."""
    state = TorchCheckpointCodec().load(Path(path))
    root = Path(directory or Path(path).parent).resolve()
    return PolicyDefinition.load(state, root)
