from __future__ import annotations

import numpy as np
import torch

from tests.integration.runtime.distributed_runtime_support import (
    _Pipeline,
    _Policy,
    _transition,
    _TransitionSpec,
    _TransitionState,
)
from trackmaniarl.core.data import BatchRequest
from trackmaniarl.core.replay import (
    InMemoryReplayStore,
    _make_batch,
)
from trackmaniarl.core.replay.batches import _BatchBuild
from trackmaniarl.distributed.actor_transport import PolicyReference
from trackmaniarl.distributed.codec import WireCodec


def _interleaved_store() -> tuple[InMemoryReplayStore, list[int], list[int]]:
    store = InMemoryReplayStore()
    actor_a_ids = []
    actor_b_ids = []
    for step in range(3):
        actor_a_ids.append(store.append(_transition(_TransitionSpec("a", step, float(step + 1)))))
        actor_b_ids.append(store.append(_transition(_actor_b_transition(step))))
    return store, actor_a_ids, actor_b_ids


def _actor_b_transition(step: int) -> _TransitionSpec:
    state = _TransitionState.TERMINATES if step == 2 else _TransitionState.CONTINUES
    return _TransitionSpec("b", step, float(10 + step), state)


def test_interleaved_actors_build_episode_local_n_step_returns() -> None:
    store, actor_a_ids, actor_b_ids = _interleaved_store()

    assert store.n_step_ids(actor_a_ids[0], 3) == actor_a_ids
    assert store.n_step_ids(actor_b_ids[0], 3) == actor_b_ids
    batch = _make_batch(
        _BatchBuild(
            store,
            _Pipeline(),
            [actor_a_ids[0], actor_b_ids[0]],
            BatchRequest(batch_size=2, n_step=3, gamma=0.5),
        )
    )

    np.testing.assert_allclose(batch.rewards, [2.75, 18.5])
    np.testing.assert_allclose(batch.bootstrap_discounts, [0.125, 0.0])


def test_policy_snapshot_is_identical_and_replacement_is_atomic() -> None:
    codec = WireCodec(1024 * 1024)
    original = {"weight": torch.randn(4, 3), "bias": torch.randn(4)}
    restored = codec.decode(codec.encode(original))
    assert torch.equal(restored["weight"], original["weight"])
    assert torch.equal(restored["bias"], original["bias"])

    reference = PolicyReference(_Policy(1), epsilon=1.0, version=0)
    before = reference.get()
    reference.replace(_Policy(2), epsilon=0.1, version=7, generation="second")
    assert reference.snapshot()[1:] == (0.1, 7, "second")
    after = reference.get()
    assert (before[0].act(None), before[1:]) == (1, (1.0, 0))
    assert (after[0].act(None), after[1:]) == (2, (0.1, 7))
