"""Missing policy measurements must survive collection, transport and reporting."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from tests.integration.runtime.test_distributed_submission import _base_payload
from trackmaniarl.distributed.actor_metrics import EpisodeMetrics, summarize_episode
from trackmaniarl.distributed.codec import WireCodec
from trackmaniarl.distributed.coordinator_ingest import log_episode
from trackmaniarl.distributed.coordinator_validation import _validate_submit_payload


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
    assert "epsilon=unused" in caplog.text
    assert "q_margin(start=unknown, min=unknown)" in caplog.text
