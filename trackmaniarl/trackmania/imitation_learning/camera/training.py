"""Train a camera policy on complete laps and keep the lowest validation loss."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import time_ns
from typing import Any, cast

import numpy as np
import torch

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import (
    ResolvedRun,
    prepare_run,
    record_run_attempt,
    resolve_run,
)
from trackmaniarl.trackmania.geometry import file_sha256
from trackmaniarl.trackmania.imitation_learning import (
    BehaviorCloningLearner,
    BehaviorCloningValidationBatch,
    class_weights,
)
from trackmaniarl.trackmania.imitation_learning.camera.config import camera_identity
from trackmaniarl.trackmania.imitation_learning.camera.dataset import (
    DrivingEpisode,
    load_episodes,
    require_deployable_labels,
    sample_endpoints,
    sequence_batch,
)
from trackmaniarl.trackmania.imitation_learning.camera.recording import recording_contract
from trackmaniarl.trackmania.vision.driving import DrivingVisionFeaturePipeline

_VALIDATION_FRACTION = 0.2


@dataclass(frozen=True, slots=True)
class _CameraDataset:
    episodes: list[DrivingEpisode]
    training: list[DrivingEpisode]
    validation: list[DrivingEpisode]
    validation_points: list[tuple[int, int]]
    identity: dict[str, Any]
    allowed_actions: torch.Tensor
    generator: np.random.Generator


def train_camera_policy(config_path: Path, demos: Path, *, steps: int | None = None) -> Path:
    """Fit a camera policy to recorded laps and return its best validation checkpoint."""
    config_path = config_path.resolve()
    spec = RunSpec.from_yaml(config_path)
    spec = spec.model_copy(update={"run_id": f"{spec.run_id}-{time_ns()}"})
    run = resolve_run(spec, base_dir=config_path.parent)
    try:
        learner = cast(BehaviorCloningLearner, run.learner)
        if learner.horizontal_flip_augmentation:
            raise ValueError("camera BC does not support horizontal_flip_augmentation")
        dataset = _load_dataset(run, config_path, demos)
        prepare_run(run)
        learner.setup(run.learner_context())
        print(f"Effective BC device: {learner.device}")
        record_run_attempt(run)
        _bind_dataset(run, dataset, learner)
        return _fit(run, dataset, learner.max_steps if steps is None else steps)
    finally:
        run.logger.close()


def _load_dataset(run: ResolvedRun, config_path: Path, demos: Path) -> _CameraDataset:
    if not isinstance(run.feature_pipeline, DrivingVisionFeaturePipeline):
        raise ValueError("camera BC requires DrivingVisionFeaturePipeline")
    identity = camera_identity(run.spec)
    allowed = torch.tensor(sorted(identity["deployment_action_ids"]))
    episodes = load_episodes(demos, run.feature_pipeline, recording_contract(config_path))
    for episode in episodes:
        require_deployable_labels(episode, allowed)

    # Sampling continues from the same random stream as the episode-level split.
    generator = np.random.default_rng(run.spec.seed)
    order = generator.permutation(len(episodes))
    validation_count = max(1, round(len(episodes) * _VALIDATION_FRACTION))
    validation = [episodes[i] for i in order[:validation_count]]
    return _CameraDataset(
        episodes=episodes,
        training=[episodes[i] for i in order[validation_count:]],
        validation=validation,
        # Evaluate every held-out frame in the same order at each interval.
        validation_points=[
            (index, end)
            for index, episode in enumerate(validation)
            for end in range(len(episode.actions))
        ],
        identity=identity,
        allowed_actions=allowed,
        generator=generator,
    )


def _bind_dataset(
    run: ResolvedRun, dataset: _CameraDataset, learner: BehaviorCloningLearner
) -> None:
    manifest = _dataset_manifest(dataset, run.spec)
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    learner.bind_dataset(fingerprint)
    (run.run_dir / "bc-dataset.json").write_text(
        json.dumps({**manifest, "fingerprint": fingerprint}, indent=2), encoding="utf-8"
    )


def _dataset_manifest(dataset: _CameraDataset, spec: RunSpec) -> dict[str, Any]:
    episodes = dataset.episodes
    max_gap = max(e.max_gap_ms for e in episodes)
    return {
        "schema_version": "trackmaniarl-driving-dataset-v2",
        "source_laps": {e.path.name: e.source_lap for e in episodes},
        "label_estimator": episodes[0].estimator,
        "max_observation_gap_ms": max_gap,
        "max_unlabelled_tail_ms": max(0.0, max_gap - float(dataset.identity["interval_ms"])),
        "camera_identity": dataset.identity,
        "training": [str(e.path.resolve()) for e in dataset.training],
        "validation": [str(e.path.resolve()) for e in dataset.validation],
        "sha256": {str(e.path.resolve()): file_sha256(e.path) for e in episodes},
        "feature_pipeline": spec.components.feature_pipeline.model_dump(mode="json"),
    }


def _fit(run: ResolvedRun, dataset: _CameraDataset, total_steps: int) -> Path:
    learner = cast(BehaviorCloningLearner, run.learner)
    training = run.spec.training
    assert learner.model is not None
    burn_in = cast(int, learner.model.burn_in)
    if total_steps < 1 or training.sequence_length <= burn_in:
        raise ValueError("steps must be positive and sequence length must exceed burn-in")
    weights = class_weights(
        torch.cat([e.actions for e in dataset.training]),
        learner.model_action_count,
        power=learner.class_weight_power,
    )
    best_loss, stale = float("inf"), 0
    best_path = run.run_dir / "checkpoints" / "bc-best-validation.pt"
    for step in range(1, total_steps + 1):
        endpoints = sample_endpoints(dataset.training, training.batch_size, dataset.generator)
        observations, labels = sequence_batch(dataset.training, endpoints, training.sequence_length)
        metrics = learner.train_batch(observations, labels, weights)
        if step % training.metrics_interval_updates == 0:
            run.logger.log("bc/train", metrics, step=step)
        if step % learner.validation_interval and step != total_steps:
            continue
        validation = _validate(run, dataset, weights)
        loss = validation["loss"]
        print(
            f"BC {step}/{total_steps}: loss={loss:.4f}, accuracy={validation['accuracy']:.3f}",
            flush=True,
        )
        run.logger.log("bc/validation", validation, step=step)
        learner.step_scheduler(loss)
        if loss < best_loss:
            best_loss, stale = loss, 0
            _save_policy(run, dataset, best_path)
        else:
            stale += 1
        if stale >= learner.early_stopping_patience:
            break
    print(f"BC checkpoint: {best_path}", flush=True)
    return best_path


def _save_policy(run: ResolvedRun, dataset: _CameraDataset, path: Path) -> None:
    run.checkpoint_codec.save(
        {
            "schema_version": "trackmaniarl-bc-policy-v2",
            "camera_identity": dataset.identity,
            "label_estimator": dataset.episodes[0].estimator,
            "learner": run.learner.state_dict(),
        },
        path,
    )


def _validate(run: ResolvedRun, dataset: _CameraDataset, weights: torch.Tensor) -> dict[str, Any]:
    learner = cast(BehaviorCloningLearner, run.learner)
    training = run.spec.training
    allowed = dataset.allowed_actions
    totals = _ValidationTotals(torch.zeros(len(weights)), torch.zeros(len(weights)))
    lap_hits = [0] * len(dataset.validation)
    points = dataset.validation_points
    for offset in range(0, len(points), training.batch_size):
        batch = points[offset : offset + training.batch_size]
        observations, labels = sequence_batch(dataset.validation, batch, training.sequence_length)
        report = learner.evaluate_batch(observations, labels, weights)
        totals.add(report)
        choices = allowed[report.logits[:, allowed].argmax(dim=-1)]
        for (lap, _), hit in zip(batch, (choices == labels).tolist(), strict=True):
            lap_hits[lap] += int(hit)
    return totals.metrics(dataset.validation, lap_hits)


@dataclass(slots=True)
class _ValidationTotals:
    per_action_correct: torch.Tensor
    per_action_count: torch.Tensor
    loss_numerator: float = 0.0
    loss_denominator: float = 0.0
    correct: int = 0
    frames: int = 0
    switch_correct: int = 0
    switch_count: int = 0

    def add(self, report: BehaviorCloningValidationBatch) -> None:
        self.loss_numerator += report.loss_numerator
        self.loss_denominator += report.loss_denominator
        self.correct += report.correct
        self.frames += report.total
        self.per_action_correct += report.per_action_correct.cpu()
        self.per_action_count += report.per_action_count.cpu()
        self.switch_correct += report.steering_transition_correct
        self.switch_count += report.steering_transition_count

    def metrics(self, episodes: list[DrivingEpisode], lap_hits: list[int]) -> dict[str, Any]:
        if (
            not isfinite(self.loss_numerator)
            or not isfinite(self.loss_denominator)
            or self.loss_denominator <= 0
        ):
            raise ValueError("invalid driving BC validation loss")
        observed = self.per_action_count > 0
        accuracy = self.per_action_correct[observed] / self.per_action_count[observed]
        return {
            "loss": self.loss_numerator / self.loss_denominator,
            "accuracy": self.correct / self.frames,
            "masked_accuracy": sum(lap_hits) / self.frames,
            "masked_accuracy_by_lap": {
                e.source_lap: hits / len(e.actions)
                for e, hits in zip(episodes, lap_hits, strict=True)
            },
            "balanced_accuracy": float(accuracy.mean()),
            "steering_switch_accuracy": self.switch_correct / max(1, self.switch_count),
            "steering_switch_count": self.switch_count,
            "frames": self.frames,
        }
