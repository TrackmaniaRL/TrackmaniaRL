"""Missing policy measurements must survive collection, transport and reporting."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.integration.runtime.test_distributed_submission import _base_payload
from trackmaniarl.core.contracts import ActionSelectionRequest, PolicyMode
from trackmaniarl.distributed.actor_metrics import EpisodeMetrics, summarize_episode
from trackmaniarl.distributed.codec import WireCodec
from trackmaniarl.distributed.coordinator_ingest import log_episode
from trackmaniarl.distributed.coordinator_validation import _validate_submit_payload
from trackmaniarl.observability.wandb_metrics import _event_metrics
from trackmaniarl.trackmania.actions import TrackmaniaActionSelector


def _episode_summary(metrics: EpisodeMetrics, steps: int = 1) -> dict[str, Any]:
    info = metrics.summary_info(0.3, 7, steps)
    return {**summarize_episode(0.0, info, steps), "episode_id": "actor/session/episode"}


def test_nullable_summary_survives_wire_validation_and_ingest_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    summary = _episode_summary(EpisodeMetrics.from_policy(object()))
    codec = WireCodec(1024 * 1024)
    payload = _base_payload(0)
    payload["episodes"] = [summary]
    decoded = codec.decode(codec.encode(payload))
    _validate_submit_payload(decoded, codec)
    records: list[tuple[str, dict[str, Any]]] = []
    coordinator = SimpleNamespace(
        _metric_segment_id="test-segment",
        counters=SimpleNamespace(
            episodes=1, finishes=0, best_finish_time_s=0.0, updates=7, transitions=0
        ),
        run=SimpleNamespace(
            replay_store=[],
            logger=SimpleNamespace(log=lambda event, data, **_: records.append((event, data))),
        ),
    )
    with caplog.at_level(logging.INFO, logger="trackmaniarl.distributed.coordinator"):
        log_episode(coordinator, payload, decoded["episodes"][0])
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
