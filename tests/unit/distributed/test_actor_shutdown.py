"""Actor cleanup also runs when startup or environment teardown fails."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from trackmaniarl.distributed.actor.runtime import ActorRuntime


def test_actor_joins_policy_worker_after_rpc_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel_closed = threading.Event()
    retired = threading.Event()
    actor = object.__new__(ActorRuntime)
    actor.actor_id, actor.stop_reason = "test", "learner requested stop"
    actor.stop = threading.Event()
    actor.collection_done = threading.Event()
    environment = SimpleNamespace(close=lambda: None)
    actor._components = lambda: (object(), SimpleNamespace(create=lambda **_: environment))
    actor._register = lambda: {}
    actor._initialize_policy = lambda _: None
    actor._actor_seed = lambda: 0
    actor._collect = lambda *_: None
    actor._raise_background_failure = lambda: None
    # Skip only the first spool-drain grace, so cancellation is deterministic;
    # the real final worker join must still wait for the policy service.
    actor._join_senders = lambda _: None
    actor.client = SimpleNamespace(close=channel_closed.set)

    def policy_refresh() -> None:
        assert channel_closed.wait(1)
        retired.set()

    worker = threading.Thread(target=policy_refresh, name="trackmaniarl-policy-refresh")

    def start(_: object) -> list[threading.Thread]:
        worker.start()
        return [worker]

    monkeypatch.setattr(
        "trackmaniarl.distributed.actor.runtime.actor_background.start_background_workers", start
    )
    actor.run_forever()
    assert retired.is_set()
    assert not worker.is_alive()
