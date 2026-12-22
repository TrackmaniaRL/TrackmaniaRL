"""Strict, serializable configuration boundary for a TrackmaniaRL SDK run."""

from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from trackmaniarl.core.data import BatchRequest

DEFAULT_EVALUATION_TIME_BUCKETS_S: tuple[float, ...] = (40.0, 38.0, 36.0)


def _require_finite_values[T](value: T) -> T:
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("configuration values must be finite")
    if isinstance(value, dict):
        for item in value.values():
            _require_finite_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _require_finite_values(item)
    return value


class ComponentSpec(BaseModel):
    """A locally installed project component selected by import path."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    class_path: str = Field(pattern=r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*:[A-Za-z_]\w*$")
    kwargs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("kwargs")
    @classmethod
    def _finite_kwargs(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _require_finite_values(value)


def _checked_learner_seed(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**32:
        raise ValueError("learner seed must be an unsigned 32-bit integer")
    return value


class ComponentsSpec(BaseModel):
    """The required components for a complete training run."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    learner: ComponentSpec
    environment: ComponentSpec | None = None
    model_factory: ComponentSpec | None = None
    replay_store: ComponentSpec
    sampler: ComponentSpec
    feature_pipeline: ComponentSpec
    logger: ComponentSpec = Field(
        default_factory=lambda: ComponentSpec(
            class_path="trackmaniarl.core.runtime.logging:JsonlRunLogger"
        )
    )
    additional_loggers: tuple[ComponentSpec, ...] = ()
    checkpoint_codec: ComponentSpec = Field(
        default_factory=lambda: ComponentSpec(
            class_path="trackmaniarl.core.checkpoints.codecs:TorchCheckpointCodec"
        )
    )
    evaluator: ComponentSpec | None = None

    @field_validator("learner")
    @classmethod
    def _validate_seed_override(cls, learner: ComponentSpec) -> ComponentSpec:
        if "seed" in learner.kwargs:
            _checked_learner_seed(learner.kwargs["seed"])
        return learner


class TrainingSpec(BaseModel):
    """Bounded off-policy training schedule executed by ``trackmaniarl train``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    total_transitions: PositiveInt = 10_000
    max_episode_steps: PositiveInt = 2_000
    batch_size: PositiveInt = 256
    sequence_length: PositiveInt = 1
    reset_after_on_policy_rollout: bool = False
    n_step: PositiveInt = 1
    gamma: float = Field(default=0.99, ge=0.0, le=1.0)
    beta: float | None = Field(default=None, ge=0.0, le=1.0)
    warmup_transitions: int = Field(default=1_000, ge=0)
    offline_pretrain_updates: int = Field(default=0, ge=0)
    updates_per_transition: float = Field(default=1.0, gt=0.0)
    checkpoint_interval_updates: PositiveInt | None = 1_000
    checkpoint_keep_last: PositiveInt | None = None
    evaluation_snapshot_keep_last: PositiveInt | None = 2
    checkpoint_milestones: tuple[PositiveInt, ...] = ()
    save_final_checkpoint: bool = True
    metrics_interval_updates: PositiveInt = 50
    per_beta_final: float | None = Field(default=None, ge=0.0, le=1.0)
    per_beta_anneal_transitions: PositiveInt | None = None
    evaluate_every_episodes: PositiveInt | None = None
    evaluation_stop_min_finish_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    evaluation_stop_median_s: float | None = Field(default=None, gt=0.0)
    evaluation_stop_consecutive_batches: PositiveInt | None = None
    max_episode_artifacts: PositiveInt = 100

    @property
    def evaluation_snapshot_retention(self) -> int | None:
        """Apply both the evaluation limit and the existing checkpoint limit."""
        limits = (self.checkpoint_keep_last, self.evaluation_snapshot_keep_last)
        bounded = [limit for limit in limits if limit is not None]
        return min(bounded) if bounded else None

    @field_validator("checkpoint_milestones")
    @classmethod
    def _ordered_checkpoint_milestones(cls, values: tuple[int, ...], info: Any) -> tuple[int, ...]:
        if values != tuple(sorted(set(values))):
            raise ValueError("checkpoint_milestones must be strictly increasing")
        total = info.data.get("total_transitions")
        if values and total is not None and values[-1] > total:
            raise ValueError("checkpoint_milestones cannot exceed total_transitions")
        return values

    @field_validator("per_beta_final")
    @classmethod
    def _beta_final_requires_beta(cls, value: float | None, info: Any) -> float | None:
        if value is not None and info.data.get("beta") is None:
            raise ValueError("per_beta_final requires training.beta")
        return value

    @model_validator(mode="after")
    def _evaluation_stop_is_complete(self) -> TrainingSpec:
        values = (
            self.evaluation_stop_min_finish_rate,
            self.evaluation_stop_median_s,
            self.evaluation_stop_consecutive_batches,
        )
        if any(value is not None for value in values) and any(value is None for value in values):
            raise ValueError("evaluation stop requires finish rate, median time, and batch count")
        return self

    def batch_request(
        self,
        *,
        batch_size: int | None = None,
        beta: float | None = None,
        transition_count: int = 0,
    ) -> BatchRequest:
        """Build the sole replay request used by the local runtime."""

        return BatchRequest(
            batch_size=self.batch_size if batch_size is None else batch_size,
            sequence_length=self.sequence_length,
            beta=self.beta if beta is None else beta,
            n_step=self.n_step,
            gamma=self.gamma,
            transition_count=transition_count,
        )

    def replay_beta(self, transitions: int) -> float | None:
        if self.beta is None or self.per_beta_final is None:
            return self.beta
        duration = self.per_beta_anneal_transitions or self.total_transitions
        fraction = min(1.0, max(0, transitions) / duration)
        return self.beta + fraction * (self.per_beta_final - self.beta)


class ActorExecutionSpec(BaseModel):
    """Optional execution override for the actor-local policy replica."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    device: Literal["auto", "cuda", "rocm", "mps", "cpu"] = "cpu"
    precision: Literal["auto", "bfloat16", "float16", "float32"] = "float32"
    torch_threads: PositiveInt | None = None


class DistributedSpec(BaseModel):
    """Actor/learner exchange settings shared by local and remote runtimes."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    port: int = Field(default=8787, ge=1, le=65535)
    rollout_chunk_transitions: PositiveInt = 128
    rollout_flush_s: float = Field(default=2.0, gt=0.0)
    policy_refresh_s: float = Field(default=5.0, gt=0.0)
    heartbeat_s: float = Field(default=5.0, gt=0.0)
    actor_timeout_s: float = Field(default=20.0, gt=0.0)
    actor_stall_timeout_s: float | None = Field(default=None, gt=0.0)
    max_inflight_chunks: PositiveInt = 4
    spool_max_bytes: PositiveInt = 2 * 1024**3
    max_message_bytes: PositiveInt = 16 * 1024**2
    soft_policy_lag_updates: PositiveInt = 1_000
    hard_policy_lag_updates: PositiveInt = 5_000
    max_update_credit: PositiveInt = 512
    strict_update_budget: bool = False
    epsilon_profiles: tuple[float, ...] = (1.0, 0.4, 0.1, 0.02)
    epsilon_start: float = Field(default=0.5, ge=0.0, le=1.0)
    epsilon_final: float = Field(default=0.05, ge=0.0, le=1.0)
    epsilon_decay_transitions: PositiveInt = 1_500_000
    epsilon_decay_updates: PositiveInt | None = None
    actor_execution: ActorExecutionSpec | None = None
    token_env: str = Field(default="TRACKMANIARL_DISTRIBUTED_TOKEN", min_length=1)

    @field_validator("epsilon_profiles")
    @classmethod
    def _epsilon_profiles(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if not values or any(value < 0.0 or value > 1.0 for value in values):
            raise ValueError("epsilon_profiles must contain multipliers between 0 and 1")
        return values


class EvaluationMapSpec(BaseModel):
    """Immutable local map and geometry asset used by TrackMania evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    map_path: Path | None = None
    geometry_path: Path | None = None
    reward_points_path: Path | None = None
    expected_map_uid: str = Field(min_length=1)

    @model_validator(mode="after")
    def _reward_asset_is_configured(self) -> EvaluationMapSpec:
        if (self.geometry_path is None) == (self.reward_points_path is None):
            raise ValueError("evaluation requires exactly one geometry or reward points asset")
        if self.geometry_path is not None and self.map_path is None:
            raise ValueError("boundary geometry evaluation requires map_path")
        return self


class EvaluationSuiteSpec(BaseModel):
    """Versioned local-map suite; game engine seeds are intentionally absent."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    maps: tuple[EvaluationMapSpec, ...] = Field(min_length=1)
    trials_per_map: PositiveInt = 1
    time_buckets_s: tuple[float, ...] = DEFAULT_EVALUATION_TIME_BUCKETS_S
    target_median_s: float | None = None
    target_mean_s: float | None = None
    max_step_race_time_ms: float | None = None
    reject_telemetry_skips: bool = False
    min_finish_rate: float = 0.9

    @field_validator("maps")
    @classmethod
    def _unique_map_ids(cls, maps: tuple[EvaluationMapSpec, ...]) -> tuple[EvaluationMapSpec, ...]:
        if len({item.id for item in maps}) != len(maps):
            raise ValueError("evaluation map ids must be unique")
        return maps

    @field_validator("time_buckets_s")
    @classmethod
    def _positive_time_buckets(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if any(value <= 0.0 for value in values):
            raise ValueError("time_buckets_s must contain positive finish times")
        return values

    @field_validator("target_median_s")
    @classmethod
    def _positive_target_median(cls, value: float | None) -> float | None:
        if value is not None and value <= 0.0:
            raise ValueError("target_median_s must be positive")
        return value

    @field_validator("target_mean_s")
    @classmethod
    def _positive_target_mean(cls, value: float | None) -> float | None:
        if value is not None and value <= 0.0:
            raise ValueError("target_mean_s must be positive")
        return value

    @field_validator("max_step_race_time_ms")
    @classmethod
    def _positive_max_step_race_time(cls, value: float | None) -> float | None:
        if value is not None and value <= 0.0:
            raise ValueError("max_step_race_time_ms must be positive")
        return value

    @field_validator("min_finish_rate")
    @classmethod
    def _valid_finish_rate(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("min_finish_rate must be between 0 and 1")
        return value


class RunSpec(BaseModel):
    """All user-controlled configuration for one TrackMania RL run."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    api_version: Literal["2.0"]
    runtime: Literal["local", "async"] | None = None
    run_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    seed: int = Field(default=0, ge=0, lt=2**32)
    artifacts_dir: Path = Field(default_factory=lambda: Path("artifacts"))
    components: ComponentsSpec
    training: TrainingSpec = Field(default_factory=TrainingSpec)
    distributed: DistributedSpec = Field(default_factory=DistributedSpec)
    evaluation: EvaluationSuiteSpec | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def training_seed(self) -> int:
        """A learner-specific seed takes precedence over the shared run seed."""
        # Component kwargs are mutable until the configuration is resolved.
        return _checked_learner_seed(self.components.learner.kwargs.get("seed", self.seed))

    @field_validator("metadata")
    @classmethod
    def _finite_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _require_finite_values(value)

    @model_validator(mode="after")
    def _evaluation_schedule_is_active(self) -> RunSpec:
        cadence = self.training.evaluate_every_episodes
        stop_enabled = self.training.evaluation_stop_min_finish_rate is not None
        if cadence is not None and self.components.evaluator is None:
            raise ValueError("scheduled evaluation requires components.evaluator")
        if stop_enabled and cadence is None:
            raise ValueError("evaluation stop requires training.evaluate_every_episodes")
        if stop_enabled and self.components.evaluator is None:
            raise ValueError("evaluation stop requires components.evaluator")
        if stop_enabled and self.evaluation is None:
            raise ValueError("evaluation stop requires an evaluation suite")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunSpec:
        config_path = Path(path)
        with config_path.open(encoding="utf-8") as file:
            data = yaml.safe_load(file)
        if not isinstance(data, dict):
            raise TypeError(f"{config_path} must contain a YAML mapping")
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        """Serialize the validated run specification as portable, deterministic YAML."""

        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)
