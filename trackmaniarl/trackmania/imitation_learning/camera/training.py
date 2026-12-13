"""Train a camera policy on complete laps and keep the lowest validation loss."""

from __future__ import annotations

import hashlib
import json
from math import isfinite
from pathlib import Path
from time import time_ns
from typing import Any

import numpy as np
import torch

from trackmaniarl.core.runtime import prepare_run, record_run_attempt, resolve_run
from trackmaniarl.core.spec import RunSpec
from trackmaniarl.trackmania.driving_vision import DrivingVisionFeaturePipeline
from trackmaniarl.trackmania.geometry import file_sha256
from trackmaniarl.trackmania.imitation_learning import class_weights
from trackmaniarl.trackmania.imitation_learning.camera.config import camera_identity
from trackmaniarl.trackmania.imitation_learning.camera.dataset import (
    load_episodes,
    require_deployable_labels,
    sample_endpoints,
    sequence_batch,
)
from trackmaniarl.trackmania.imitation_learning.camera.recording import recording_contract


def train_camera_policy(config_path: Path, demos: Path, *, steps: int | None = None) -> Path:
    """Fit a camera policy to recorded laps and return its best validation checkpoint."""
    config_path = config_path.resolve()
    spec = RunSpec.from_yaml(config_path)
    spec = spec.model_copy(update={"run_id": f"{spec.run_id}-{time_ns()}"})
    run = resolve_run(spec, base_dir=config_path.parent)
    try:
        learner: Any = run.learner
        if learner.horizontal_flip_augmentation:
            raise ValueError("camera BC does not support horizontal_flip_augmentation")
        if not isinstance(run.feature_pipeline, DrivingVisionFeaturePipeline):
            raise ValueError("camera BC requires DrivingVisionFeaturePipeline")
        identity = camera_identity(spec)
        allowed = torch.tensor(sorted(identity["deployment_action_ids"]))
        episodes = load_episodes(demos, run.feature_pipeline, recording_contract(config_path))
        for episode in episodes:
            require_deployable_labels(episode, allowed)
        prepare_run(run)
        learner.setup(run.learner_context())
        print(f"Effective BC device: {learner.device}")
        record_run_attempt(run)
        generator = np.random.default_rng(spec.seed)
        order = generator.permutation(len(episodes))
        validation_count = max(1, round(len(episodes) * 0.2))
        validation = [episodes[i] for i in order[:validation_count]]
        training = [episodes[i] for i in order[validation_count:]]
        manifest = {
            "schema_version": "trackmaniarl-driving-dataset-v2",
            "source_laps": {e.path.name: e.source_lap for e in episodes},
            "label_estimator": episodes[0].estimator,
            "max_observation_gap_ms": max(e.max_gap_ms for e in episodes),
            "max_unlabelled_tail_ms": max(
                0.0, max(e.max_gap_ms for e in episodes) - float(identity["interval_ms"])
            ),
            "camera_identity": identity,
            "training": [str(e.path.resolve()) for e in training],
            "validation": [str(e.path.resolve()) for e in validation],
            "sha256": {str(e.path.resolve()): file_sha256(e.path) for e in episodes},
            "feature_pipeline": spec.components.feature_pipeline.model_dump(mode="json"),
        }
        fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        learner.bind_dataset(fingerprint)
        (run.run_dir / "bc-dataset.json").write_text(
            json.dumps({**manifest, "fingerprint": fingerprint}, indent=2), encoding="utf-8"
        )
        weights = class_weights(
            torch.cat([e.actions for e in training]), 78, power=learner.class_weight_power
        )
        batch_size, length = spec.training.batch_size, spec.training.sequence_length
        # Evaluate every held-out frame, not a noisy subset dominated by straight driving.
        validation_points = [
            (index, end)
            for index, episode in enumerate(validation)
            for end in range(len(episode.actions))
        ]
        best_loss, stale = float("inf"), 0
        best_path = run.run_dir / "checkpoints" / "bc-best-validation.pt"
        total_steps = learner.max_steps if steps is None else steps
        if total_steps < 1 or length <= learner.model.burn_in:
            raise ValueError("steps must be positive and sequence length must exceed burn-in")
        for step in range(1, total_steps + 1):
            endpoints = sample_endpoints(training, batch_size, generator)
            observations, labels = sequence_batch(training, endpoints, length)
            metrics = learner.train_batch(observations, labels, weights)
            if step % spec.training.metrics_interval_updates == 0:
                run.logger.log("bc/train", metrics, step=step)
            if step % learner.validation_interval and step != total_steps:
                continue
            numerator, denominator, correct, count = 0.0, 0.0, 0, 0
            per_action_correct, per_action_count = torch.zeros(78), torch.zeros(78)
            switch_correct, switch_count = 0, 0
            lap_hits = [0] * len(validation)
            for offset in range(0, len(validation_points), batch_size):
                observations, labels = sequence_batch(
                    validation, validation_points[offset : offset + batch_size], length
                )
                report = learner.evaluate_batch(observations, labels, weights)
                choices = allowed[report.logits[:, allowed].argmax(dim=-1)]
                for (lap, _), hit in zip(
                    validation_points[offset : offset + batch_size],
                    (choices == labels).tolist(),
                    strict=True,
                ):
                    lap_hits[lap] += int(hit)
                numerator += report.loss_numerator
                denominator += report.loss_denominator
                correct += report.correct
                count += report.total
                per_action_correct += report.per_action_correct.cpu()
                per_action_count += report.per_action_count.cpu()
                switch_correct += report.steering_transition_correct
                switch_count += report.steering_transition_count
            if not isfinite(numerator) or not isfinite(denominator) or denominator <= 0:
                raise ValueError("invalid driving BC validation loss")
            loss = numerator / denominator
            balanced = float(
                (per_action_correct / per_action_count.clamp_min(1))[per_action_count > 0].mean()
            )
            print(
                f"BC {step}/{total_steps}: loss={loss:.4f}, accuracy={correct / count:.3f}",
                flush=True,
            )
            run.logger.log(
                "bc/validation",
                {
                    "loss": loss,
                    "accuracy": correct / count,
                    "masked_accuracy": sum(lap_hits) / count,
                    "masked_accuracy_by_lap": {
                        e.source_lap: hits / len(e.actions)
                        for e, hits in zip(validation, lap_hits, strict=True)
                    },
                    "balanced_accuracy": balanced,
                    "steering_switch_accuracy": switch_correct / max(1, switch_count),
                    "steering_switch_count": switch_count,
                    "frames": count,
                },
                step=step,
            )
            learner.scheduler.step(loss)
            if loss < best_loss:
                best_loss, stale = loss, 0
                run.checkpoint_codec.save(
                    {
                        "schema_version": "trackmaniarl-bc-policy-v2",
                        "camera_identity": identity,
                        "label_estimator": episodes[0].estimator,
                        "learner": learner.state_dict(),
                    },
                    best_path,
                )
            else:
                stale += 1
            if stale >= learner.early_stopping_patience:
                break
        print(f"BC checkpoint: {best_path}", flush=True)
        return best_path
    finally:
        run.logger.close()
