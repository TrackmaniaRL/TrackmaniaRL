"""Parity checks for the incremental uniform sequence index."""

from __future__ import annotations

from random import Random

from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay.sequence_index import SequenceIndex
from trackmaniarl.core.replay.store import InMemoryReplayStore


def _eligible(store: InMemoryReplayStore, length: int, n_step: int) -> set[int]:
    return {
        item
        for item in store.available_ids()
        if store.is_n_step_eligible(item, n_step)
        and len(set(store.history_ids(item, length))) == length
    }


def test_incremental_indexes_match_full_scan_with_interleaved_eviction() -> None:
    rng, draws = Random(18), Random(19)
    store = InMemoryReplayStore(capacity=31)
    indexes = (SequenceIndex(store, 2, 1), SequenceIndex(store, 3, 3))
    steps = [0, 0, 0]
    episodes = [0, 0, 0]
    for iteration in range(400):
        actor = rng.randrange(3)
        ended = rng.random() < 0.18
        step = steps[actor]
        store.append(
            Transition(
                observation=float(step),
                action=0,
                reward=1.0,
                next_observation=float(step + 1),
                terminated=ended,
                truncated=False,
                episode_id=f"{actor}/{episodes[actor]}",
                step=step,
            )
        )
        steps[actor] = 0 if ended else step + 1
        episodes[actor] += int(ended)
        # Multiple mutations between samples and skipped history are both common.
        if iteration % 4 == 0:
            for index in indexes:
                case = (iteration, index.length, index.n_step)
                index.synchronize()
                expected = _eligible(store, index.length, index.n_step)
                assert {item for item in index.ids if item is not None} == expected, case
                assert int(index.tree.total) == len(expected), case
                if expected:
                    assert set(index.draw(draws, len(expected))) == expected, case
