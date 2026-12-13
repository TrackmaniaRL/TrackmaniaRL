"""Parity checks for the incremental uniform sequence index."""

from __future__ import annotations

from random import Random

import pytest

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


@pytest.mark.parametrize(("length", "n_step"), [(2, 1), (3, 3)])
def test_incremental_index_matches_full_scan_with_interleaved_eviction(
    length: int, n_step: int
) -> None:
    rng = Random(18)
    store = InMemoryReplayStore(capacity=31)
    index = SequenceIndex(store, length, n_step)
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
            index.synchronize()
            expected = _eligible(store, length, n_step)
            assert {item for item in index.ids if item is not None} == expected
            assert int(index.tree.total) == len(expected)
            if expected:
                assert set(index.draw(rng, len(expected))) == expected
