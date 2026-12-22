from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.integration.runtime.distributed_runtime_support import (
    _transition,
    _TransitionSpec,
    _TransitionState,
)
from tests.integration.runtime.test_distributed_submission import (
    _base_payload,
    _close,
    _coordinator,
    _request,
    _submit,
)
from trackmaniarl.core.replay import PrioritizedSampler
from trackmaniarl.distributed.actor.metrics import summarize_episode
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.protocol import transition_to_wire

_EPISODE_ID = "actor/session/episode"


class _EpisodeOutcome(StrEnum):
    FINISHED = "finished"
    FAILED = "time_limit"


def _episode_summary(
    episode_id: str, outcome: _EpisodeOutcome, finish_time_s: float
) -> dict[str, Any]:
    summary = summarize_episode(
        1.0,
        {
            "policy_version": 0,
            "termination_reason": outcome.value,
            "race_time_ms": finish_time_s * 1_000.0,
        },
        2,
    )
    return {**summary, "episode_id": episode_id}


def _summary_payload(
    sequence: int, outcome: _EpisodeOutcome, finish_time_s: float
) -> dict[str, Any]:
    payload = _base_payload(sequence)
    payload["episodes"] = [_episode_summary(_EPISODE_ID, outcome, finish_time_s)]
    return payload


def _elite_coordinator(tmp_path: Path, run_id: str) -> Coordinator:
    coordinator = _coordinator(tmp_path, run_id)
    sampler = PrioritizedSampler(coordinator.run.feature_pipeline, elite_time_s=37.0, seed=0)
    object.__setattr__(coordinator.run, "sampler", sampler)
    return coordinator


def _episode_event(coordinator: Coordinator) -> dict[str, Any]:
    event = dict(coordinator.run.logger.records)["train/episode"]
    return dict(event)


def _episode_paces(coordinator: Coordinator) -> list[float]:
    store = coordinator.run.replay_store
    return [store.sampling_pace_s(index) for index in (0, 1)]


def _assert_paces(coordinator: Coordinator, expected: float | None) -> None:
    paces = _episode_paces(coordinator)
    if expected is None:
        assert all(np.isinf(pace) for pace in paces)
        return
    assert paces == pytest.approx([expected, expected])


def _submit_episode_chunks(coordinator: Coordinator, sequences: tuple[int, int]) -> None:
    for step, sequence in enumerate(sequences):
        payload = _base_payload(sequence)
        state = _TransitionState.TERMINATES if step == 1 else _TransitionState.CONTINUES
        transition = _transition(_TransitionSpec("actor", step, 1.0, state))
        payload["transitions"] = [transition_to_wire(transition)]
        _submit(coordinator, _request(coordinator, payload))


def test_episode_policy_versions_are_checked_before_ack(tmp_path: Path) -> None:
    coordinator = _coordinator(tmp_path, "episode-policy")
    try:
        coordinator.counters.updates = 2
        payload = _summary_payload(0, _EpisodeOutcome.FAILED, 0.0)
        summary = payload["episodes"][0]
        del summary["policy_version"]
        with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
            _submit(coordinator, _request(coordinator, payload))

        # The learner has updated twice but has yet to publish its weights.
        summary["policy_version"] = payload["policy_version"] = 2
        response = _submit(coordinator, _request(coordinator, payload))
        assert coordinator.codec.decode(response.value)["reason"] == "future_policy_version"

        coordinator.counters.policy_version = 2
        payload["policy_version"] = 0
        payload["transitions"] = [transition_to_wire(_transition(_TransitionSpec("actor", 0, 1.0)))]
        with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
            _submit(coordinator, _request(coordinator, payload))
        assert not coordinator.journal.has_history()

        summary["policy_version"] = 0
        response = _submit(coordinator, _request(coordinator, payload))
        assert coordinator.codec.decode(response.value)["accepted"]
    finally:
        _close(coordinator)


def test_finished_summary_relabels_transitions_from_earlier_chunks(tmp_path: Path) -> None:
    coordinator = _elite_coordinator(tmp_path, "completed-episode-pace")
    payload = _summary_payload(2, _EpisodeOutcome.FINISHED, 36.5)
    try:
        _submit_episode_chunks(coordinator, (0, 1))
        _submit(coordinator, _request(coordinator, payload))
        coordinator._drain_rollouts(10)
        _assert_paces(coordinator, 36.5)
        event = _episode_event(coordinator)
        assert event["episode_id"] == _EPISODE_ID
        assert event["replay/labeled_transitions"] == 2
        assert event["phase"] == "training"
        assert event["accepted_transitions_at_ingest"] == 2
        assert event["accepted_transitions_semantics"] == "after_entire_submitted_chunk"
        assert event["actor_session_id"] == "session"
        assert event["actor_chunk_sequence"] == 2
        assert event["metric_segment_id"] == coordinator._metric_segment_id
        assert event["policy_version"] == 0
    finally:
        _close(coordinator)
