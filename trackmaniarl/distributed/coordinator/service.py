"""Central asynchronous rollout coordinator and learner loop."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from threading import Condition, RLock
from time import monotonic
from typing import Any
from uuid import uuid4

import grpc

from trackmaniarl.core.config.spec import DEFAULT_EVALUATION_TIME_BUCKETS_S
from trackmaniarl.core.runtime.resolution import ResolvedRun
from trackmaniarl.core.training.support import TrainingResult
from trackmaniarl.distributed.codec import WireCodec
from trackmaniarl.distributed.coordinator import checkpoint as coordinator_checkpoint
from trackmaniarl.distributed.coordinator import learning, offline, rpc
from trackmaniarl.distributed.coordinator import policy as coordinator_policy
from trackmaniarl.distributed.coordinator import runtime as coordinator_runtime
from trackmaniarl.distributed.coordinator import support as coordinator_support
from trackmaniarl.distributed.coordinator.evaluation import assignments, delivery, leaders
from trackmaniarl.distributed.coordinator.history import RecoveryHistory
from trackmaniarl.distributed.coordinator.ingestion import rollouts as coordinator_ingest
from trackmaniarl.distributed.coordinator.ingestion.replay_admission import ReplayAdmission
from trackmaniarl.distributed.coordinator.types import CoordinatorConfig
from trackmaniarl.distributed.journal.store import RolloutJournal
from trackmaniarl.distributed.protocol import (
    require_distributed_token,
    require_loopback_bind,
)


class Coordinator:
    """Own the replay, learner and network-facing rollout journal."""

    _evaluation_due: set[str]
    _evaluation_assignments: dict[str, dict[str, Any]]
    _evaluation_schedule_frontier: int
    _fingerprint_manifest: dict[str, Any] | None

    def __init__(self, run: ResolvedRun, config: CoordinatorConfig) -> None:
        require_distributed_token(config.token)
        if getattr(run.learner, "on_policy", False):
            raise ValueError(
                "Distributed training does not support on-policy learners; "
                "use trackmaniarl train for PPO"
            )
        from trackmaniarl.distributed.evaluation_contract import validate_scheduled_evaluation

        if (
            run.spec.evaluation is not None
            and run.spec.training.evaluate_every_episodes is not None
        ):
            validate_scheduled_evaluation(
                run.spec, run.environment_factory, run.feature_pipeline, run.base_dir
            )
        self._configure(run, config)
        self._initialize_transport()
        self._initialize_metrics()
        self._initialize_evaluation()

    def _configure(self, run: ResolvedRun, config: CoordinatorConfig) -> None:
        self.token = config.token
        self.run = run
        self.bind = require_loopback_bind(config.bind)
        self._local_bound_port = config.bound_port
        self.fingerprint = config.fingerprint
        self.training_run_id = uuid4().hex
        self.resume_checkpoint = config.resume_checkpoint
        self.restore_mode = config.restore_mode
        self.external_stop = config.external_stop
        self.demo_paths = config.demo_paths
        self.codec = WireCodec(run.spec.distributed.max_message_bytes)
        self.journal = RolloutJournal(run.run_dir / "distributed" / "rollouts.sqlite3")
        self.counters = coordinator_support._Counters()
        # Only the learner thread mutates training state. A failed operation
        # deliberately leaves this false so interruption cannot promote it.
        self._checkpoint_safe = True

    def _initialize_transport(self) -> None:
        self._lock = RLock()
        self._submission_decode_lock = RLock()
        self._admission = Condition(self._lock)
        self._active_submissions: set[tuple[str, int]] = set()
        self._replay_admission = ReplayAdmission()
        self._admission_closed = False
        self._policy_generation = uuid4().hex
        self._recovered_credit = False
        self._policy_payload = b""
        self._last_policy_publish = 0.0
        self._last_policy_update = -1
        self._server: grpc.Server | None = None
        self._bound_port: int | None = None
        self._rpc_executor: ThreadPoolExecutor | None = None
        self._checkpoints: list[Path] = []
        self._last_progress_print = 0
        self._last_heartbeats: dict[str, float] = {}
        self._timed_out_actors: set[str] = set()
        delivery.load(self)
        self._last_ingest_at = monotonic()
        self._rollouts: Queue[tuple[int, float]] = Queue(
            maxsize=coordinator_support.ROLLOUT_QUEUE_MAXSIZE
        )
        self._journal_enqueued_at: dict[int, float] = {}

    def _initialize_metrics(self) -> None:
        # A new coordinator gets a distinct segment even when it resumes a run.
        self._metric_segment_id = uuid4().hex
        self._metrics = coordinator_support._MetricAccumulator()
        self._metric_window_started = monotonic()
        self._started_at = self._metric_window_started
        self._segment_initial_transitions = self.counters.transitions
        self._last_checkpoint_transitions = self.counters.transitions
        self._last_metric_credit = 0.0
        self._growing_credit_windows = 0
        self._last_logging_s = 0.0
        self._last_metric_transitions = self.counters.transitions
        self._last_metric_updates = self.counters.updates

    def _initialize_evaluation(self) -> None:
        evaluation = self.run.spec.evaluation
        self._time_buckets = (
            evaluation.time_buckets_s
            if evaluation is not None
            else DEFAULT_EVALUATION_TIME_BUCKETS_S
        )
        self._best_evaluation: tuple[float, float, float] | None = None
        self._fastest_evaluation: tuple[float, float, float] | None = None
        self._evaluation_policy_states: dict[int, Mapping[str, Any]] = {}
        self._consecutive_evaluation_passes = 0
        self._evaluation_stop_reason: str | None = None
        self._recovering = False
        self._recovery_history: RecoveryHistory | None = None
        self._checkpoint_writer = coordinator_support._AsyncCheckpointWriter(
            self.run.checkpoint_codec
        )

    @property
    def bound_port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("distributed learner has not bound its gRPC port")
        return self._bound_port

    def run_forever(self) -> TrainingResult:
        return coordinator_runtime.run_forever(self)

    def run_offline_pretraining(self) -> TrainingResult:
        """Train only from configured demonstrations without opening the actor server."""

        return coordinator_runtime.run_offline_pretraining(self)

    def _external_stop_requested(self) -> bool:
        """Subclasses can check an experiment budget at this boundary."""
        return bool(self.external_stop is not None and self.external_stop.is_set())

    # Bind the RPC handlers and recovery operations to their single owner.
    # This keeps their signatures next to the implementation.
    _log_run_failure = coordinator_runtime.log_run_failure
    _close_runtime = coordinator_runtime.close_runtime
    _prepare_training = coordinator_runtime.prepare_training
    _start_server = rpc.start_server
    _request = rpc.request
    _response = rpc.response
    _log_rollout_rejected = rpc.log_rollout_rejected
    _register = rpc.register
    _submit = rpc.submit
    _policy = rpc.policy
    _heartbeat = rpc.heartbeat
    _epsilon = rpc.epsilon

    _import_demonstrations = offline.import_demonstrations
    _offline_pretrain = offline.offline_pretrain
    _learn = learning.learn
    _should_stop = coordinator_policy.should_stop
    _publish_policy = coordinator_policy.publish_policy
    _log_wal_error = coordinator_ingest.log_wal_error
    _journal_rows = coordinator_ingest.journal_rows
    _decode_journal_payload = coordinator_ingest.decode_journal_payload
    _ingest = coordinator_ingest.ingest
    _log_episode = coordinator_ingest.log_episode
    _drain_rollouts = coordinator_ingest.drain_rollouts
    _recover_journal = coordinator_ingest.recover_journal
    _finish_evaluation_batch = assignments.finish_evaluation_batch
    _record_evaluation_stop = assignments.record_evaluation_stop
    _record_evaluation_leaders = leaders.record_evaluation_leaders
    _checkpoint = coordinator_checkpoint.checkpoint
    restore_checkpoint = coordinator_checkpoint.restore_checkpoint
