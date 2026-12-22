"""Write the evaluation timeline and verify immutable inputs before publishing results."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trackmaniarl.core.config.spec import EvaluationSuiteSpec
from trackmaniarl.evaluation import EvaluationResult
from trackmaniarl.trackmania.openplanet_client.session import PLUGIN_PROTOCOL_VERSION

_TRIAL_FIELDS = (
    "map_id",
    "map_uid",
    "trial_index",
    "steps",
    "finished",
    "finish_time_s",
    "finish_time_source",
    "termination_reason",
    "crashed",
    "collision_signal_observed_steps",
    "collision_signal_positive_steps",
    "collision_signal_first_step",
    "collision_signal_first_race_time_s",
    "collision_signal_first_progress_pct",
    "collision_signal_fields",
    "crash_terminal_reason",
    "reward",
    "action_latency_ms",
    "action_latency_ms_p95",
    "vision_capture_ms",
    "vision_capture_ms_p95",
    "vision_capture_measurement_count",
    "vision_pairing_delay_ms",
    "vision_pairing_delay_ms_p95",
    "vision_pairing_measurement_count",
    "controller_apply_ms",
    "telemetry_wait_ms",
    "control_brake_tap_fraction",
    "issued_control_measurement_count",
    "issued_control_measurements_valid",
    "issued_gas_mean",
    "issued_brake_mean",
    "issued_pedal_overlap_gt_025_fraction",
    "step_race_time_ms_p99",
    "step_race_time_ms_max",
    "step_race_time_measurement_count",
    "step_race_time_measurements_valid",
    "telemetry_skipped_frames_total",
    "telemetry_skipped_frames_mean",
    "telemetry_skipped_frames_max",
    "telemetry_steps_with_skipped_frames_fraction",
    "telemetry_skipped_frames_measurement_count",
    "telemetry_skipped_frames_measurements_valid",
    "throughput_fps",
    "progress_pct",
    "peak_progress_pct",
    "telemetry_error",
    "controller_error",
    "progress_bins",
)


@dataclass(frozen=True, slots=True)
class TrialKey:
    map_id: str
    index: int


@dataclass(slots=True)
class EvaluationArtifacts:
    """Keep provenance, the live trial log and the final report for one suite together."""

    run_dir: Path | None
    suite: EvaluationSuiteSpec
    checkpoint: str | None = field(default=None, init=False)
    checkpoint_sha256: str | None = field(default=None, init=False)
    _benchmark_files: dict[str, str] = field(default_factory=dict, init=False)
    _training: dict[str, Any] | None = field(default=None, init=False)

    def set_checkpoint(self, checkpoint: str | Path) -> None:
        """Attach the exact policy checkpoint to the next versioned evaluation artifact."""

        self.checkpoint = str(checkpoint)
        self.checkpoint_sha256 = _file_sha256(Path(checkpoint))
        self._benchmark_files.clear()
        self._training = None

    def bind_training(self, evidence: dict[str, Any]) -> None:
        self._training = dict(evidence)

    def bind_benchmark_files(self) -> None:
        """Pin the local benchmark configuration and source attempt before driving."""
        self._benchmark_files = self._benchmark_digests()

    def _benchmark_digests(self) -> dict[str, str]:
        if self.run_dir is None:
            raise ValueError("benchmark provenance requires an artifact directory")
        return {
            "benchmark_manifest_sha256": _file_sha256(self.run_dir / "manifest.json"),
            "benchmark_attempts_sha256": _file_sha256(self.run_dir / "manifest-attempts.jsonl"),
        }

    def record_trial(
        self, trial: TrialKey, event: str, result: EvaluationResult | None = None
    ) -> None:
        if self.run_dir is None:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "evaluation-timeline.jsonl").open("a", encoding="utf-8") as file:
            json.dump(
                {
                    "utc": datetime.now(UTC).isoformat(),
                    "event": event,
                    "map_id": trial.map_id,
                    "trial_index": trial.index,
                    "result": None if result is None else asdict(result),
                },
                file,
            )
            file.write("\n")

    def write(
        self,
        results: list[EvaluationResult],
        metrics: dict[str, float],
        *,
        status: str = "complete",
    ) -> None:
        if self.run_dir is None:
            return
        target = self.run_dir / "evaluation.json"
        payload = self._artifact_payload(results, metrics)
        payload["status"] = status
        payload["expected_trials"] = len(self.suite.maps) * self.suite.trials_per_map
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, target)

    def _artifact_payload(
        self, results: list[EvaluationResult], metrics: dict[str, float]
    ) -> dict[str, Any]:
        if (
            self.checkpoint is not None
            and _file_sha256(Path(self.checkpoint)) != self.checkpoint_sha256
        ):
            raise RuntimeError("Checkpoint changed during evaluation; refusing a false binding")
        if self._benchmark_files and self._benchmark_digests() != self._benchmark_files:
            raise RuntimeError("Benchmark manifest or attempts changed during evaluation")
        return {
            "schema_version": "1",
            **self._benchmark_files,
            "training": self._training,
            "plugin_protocol_version": PLUGIN_PROTOCOL_VERSION,
            "suite": {"name": self.suite.name, "version": self.suite.version},
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256,
            "metrics": metrics,
            "trials": [self._trial_payload(result) for result in results],
        }

    @staticmethod
    def _trial_payload(result: EvaluationResult) -> dict[str, Any]:
        return {name: getattr(result, name) for name in _TRIAL_FIELDS}


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
