"""Missing policy measurements must survive collection, transport and reporting."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from trackmaniarl.core.contracts import ActionSelectionRequest, PolicyMode
from trackmaniarl.distributed.actor.metrics import EpisodeMetrics, summarize_episode
from trackmaniarl.distributed.actor.requests import SpoolRequest
from trackmaniarl.distributed.actor.spool import _spool_value
from trackmaniarl.distributed.codec import WireCodec
from trackmaniarl.distributed.coordinator.evaluation.assignments import _evaluation_batch_stats
from trackmaniarl.distributed.coordinator.ingestion.rollouts import log_episode
from trackmaniarl.distributed.coordinator.ingestion.validation import _validate_submit_payload
from trackmaniarl.distributed.coordinator.support import _Counters
from trackmaniarl.distributed.protocol import PROTOCOL_VERSION
from trackmaniarl.observability.wandb_metrics import _event_metrics
from trackmaniarl.trackmania.actions import TrackmaniaActionSelector


def _episode_summary(metrics: EpisodeMetrics, steps: int = 1) -> dict[str, Any]:
    info = metrics.summary_info(0.3, 7, steps)
    return {**summarize_episode(0.0, info, steps), "episode_id": "actor/session/episode"}


def _wire_round_trip(request: SpoolRequest, codec: WireCodec) -> dict[str, Any]:
    runtime = Mock(sequence=0)
    runtime._request_base.return_value = {
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": "test",
        "actor_id": "actor",
        "session_id": "session",
    }
    payload = _spool_value(runtime, request)
    decoded = codec.decode(codec.encode(payload))
    _validate_submit_payload(decoded, codec)
    assert isinstance(decoded, dict)
    return decoded


def test_nullable_summary_survives_wire_validation_and_ingest_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    summary = _episode_summary(EpisodeMetrics.from_policy(object()))
    codec = WireCodec(1024 * 1024)
    payload = _wire_round_trip(SpoolRequest([], [summary], 7), codec)
    records: list[tuple[str, dict[str, Any]]] = []
    coordinator = Mock(
        _metric_segment_id="test-segment",
        counters=_Counters(
            episodes=1, finishes=0, best_finish_time_s=0.0, updates=7, transitions=0
        ),
        journal=SimpleNamespace(identity="test-journal"),
        _recovering=False,
        run=SimpleNamespace(
            replay_store=[],
            logger=SimpleNamespace(log=lambda event, data, **_: records.append((event, data))),
        ),
    )
    with caplog.at_level(logging.INFO, logger="trackmaniarl.distributed.coordinator"):
        log_episode(coordinator, payload, {**payload["episodes"][0], "journal_row_id": 1})
    assert records[0][1]["exploration_epsilon"] is None
    assert records[0][1]["q_margin/mean"] is None
    assert records[0][1]["start/brake_only_fraction"] is None
    assert records[0][1]["start/global_fraction"] is None
    assert records[0][1]["peak_progress_pct"] is None
    assert records[0][1]["finish_time_s"] is None
    assert "epsilon=unused" in caplog.text
    assert "q_margin(start=unknown, min=unknown)" in caplog.text


def test_start_pedals_and_progress_separate_early_decisions_from_final_state() -> None:
    policy = SimpleNamespace(last_exploration_kind="neighbor")
    metrics = EpisodeMetrics.from_policy(policy)
    for step in range(52):
        info = {
            "progress_pct": 12 if step == 50 else 0.5 if step >= 2 else 0,
            "race_time_ms": 50 * (step + 1),
            "control_brake": float(step < 40),
            "control_gas": float(step >= 40),
        }
        metrics.record_diagnostics(37, policy, info)
        metrics.record_reward(1.0, info)
    summary = _episode_summary(metrics, 52)
    assert summary["peak_progress_pct"] == 12
    assert summary["progress_pct"] == 0.5
    assert summary["start/first_progress_s"] == pytest.approx(0.15)
    assert summary["start/first_progress_step"] == 3
    assert summary["start/reached_one_pct"] == 0
    assert summary["start/pedal_samples"] == 50
    assert summary["start/brake_only_fraction"] == 0.8
    assert summary["start/gas_only_fraction"] == 0.2
    assert summary["start/neighbor_fraction"] == 1
    assert _event_metrics("train/episode", summary)["episode/start_brake_only_fraction"] == 0.8
    sustained = EpisodeMetrics.from_policy(policy)
    for _ in range(3000):
        info = {"control_gas": 0.8, "control_brake": 0.4905}
        sustained.record_diagnostics(37, policy, info)
        sustained.record_reward(1.0, info)
    overlap = _episode_summary(sustained, 3000)
    assert overlap["start/both_fraction"] == 0.0
    assert overlap["control/pedal_overlap_gt_025_fraction"] == 1.0
    assert overlap["control/pedal_coverage"] == 1.0
    projected = _event_metrics("train/episode", overlap)
    assert projected["episode/control_pedal_overlap_gt_025_fraction"] == 1.0
    assert projected["episode/control_pedal_coverage"] == 1.0


def test_exploration_branch_is_measured_before_stabilization_and_hold_reset() -> None:
    q = torch.zeros((1, 78))
    q[0, 37] = 1
    greedy = q.argmax(-1)
    selector = TrackmaniaActionSelector(
        {"global_exploration_probability": 0.0, "exploration_hold_steps": 2}
    )
    explore = ActionSelectionRequest(PolicyMode.ONLINE, 1.0)
    first = selector.select(q, greedy, explore)
    assert selector.last_exploration_kind == "neighbor"
    assert first.item() % 6 == 37 % 6
    assert selector.select(q, greedy, explore).item() == first.item()
    assert selector.last_exploration_kind == "held"
    selector.select(q, greedy, ActionSelectionRequest(PolicyMode.EVALUATION, 0.0))
    assert selector.last_exploration_kind == "greedy"
    global_selector = TrackmaniaActionSelector({"global_exploration_probability": 1.0})
    global_selector.select(q, greedy, explore)
    assert global_selector.last_exploration_kind == "global"


def test_collision_rates_require_full_sensor_coverage(subtests: pytest.Subtests) -> None:
    clear = {"collision": False, "collision_detected": False}
    keyboard = {**clear, "collision_signal_available": False}
    penalty = {"collision": True, "collision_detected": True}
    suppressed = {"collision": False, "collision_detected": True}

    def summary(*steps: dict[str, bool]) -> dict[str, Any]:
        metrics = EpisodeMetrics.from_policy(object())
        for info in steps:
            metrics.record_reward(0.0, info)
        return _episode_summary(metrics, len(steps))

    codec = WireCodec(1024 * 1024)
    legacy = summary(clear)
    del legacy["collision/signal_observed_steps"], legacy["collision/penalty_observed_steps"]
    for case, other, observed in (
        ("keyboard", summary(keyboard), 0),
        ("partial", summary(clear, keyboard), 1),
        ("empty", summary(), 0),
        ("legacy", legacy, 0),
    ):
        with subtests.test(case=case):
            batch = [summary(penalty), other]
            payload = _wire_round_trip(SpoolRequest([], [], 7, batch, codec.encode({})), codec)
            stats = _evaluation_batch_stats(payload["evaluations"], ())
            assert stats["collision_signal_observed_steps"] == observed + 1
            assert stats["collision_signal_coverage_complete"] == 0
            assert stats["collision_rate"] is None
            assert stats["collision_detected_rate"] is None

    measured = [summary(clear), summary(penalty, suppressed), summary(suppressed)]
    stats = _evaluation_batch_stats(measured, ())
    assert stats["collision_signal_observed_steps"] == 4
    assert stats["collision_signal_coverage_complete"] == 1
    assert stats["collision_rate"] == pytest.approx(1 / 3)
    assert stats["collision_detected_rate"] == pytest.approx(2 / 3)
    remote = _event_metrics("eval/summary", stats)
    assert remote["evaluation/collision_detected_rate"] == pytest.approx(2 / 3)
