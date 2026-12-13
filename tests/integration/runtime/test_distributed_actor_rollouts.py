from __future__ import annotations

import threading
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from tests.integration.runtime.distributed_runtime_support import _Pipeline
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.data import Transition
from trackmaniarl.distributed.actor import ActorRuntime
from trackmaniarl.distributed.actor_requests import SpoolRequest


class _InterruptPolicy:
    action_count = 2

    def act(self, observation: Any, mode: PolicyMode = PolicyMode.ONLINE) -> int:
        del observation, mode
        return 0


class _InterruptedEnvironment:
    def __init__(self, stop: threading.Event) -> None:
        self.stop = stop
        self.steps = 0

    def reset(self, *, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
        del seed
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert action == 0
        self.steps += 1
        if self.steps == 1:
            return np.ones(1, dtype=np.float32), 1.0, False, False, {}
        self.stop.set()
        raise TimeoutError("telemetry packet missing")


@dataclass(slots=True)
class _InterruptionProbe:
    transitions: list[list[Transition]] = field(default_factory=list)

    def spool(self, request: SpoolRequest) -> None:
        self.transitions.append(list(request.transitions))


def _interruption_actor(probe: _InterruptionProbe) -> ActorRuntime:
    actor = object.__new__(ActorRuntime)
    actor.spec = SimpleNamespace(
        training=SimpleNamespace(max_episode_steps=3),
        distributed=SimpleNamespace(
            rollout_chunk_transitions=128, rollout_flush_s=60.0, strict_update_budget=False
        ),
    )
    actor.actor_id = "actor"
    actor.session_id = "session"
    actor.stop = threading.Event()
    actor.evaluate = threading.Event()
    actor._actor_seed = lambda: 7
    actor._policy = lambda: (_InterruptPolicy(), 0.0, 1)
    actor._spool = probe.spool
    return actor


def test_actor_marks_mid_episode_telemetry_interruption_as_truncated() -> None:
    probe = _InterruptionProbe()
    actor = _interruption_actor(probe)

    actor._collect(_InterruptedEnvironment(actor.stop), _Pipeline())

    transition = next(batch[0] for batch in probe.transitions if batch)
    assert not transition.terminated
    assert transition.truncated
    assert transition.info["termination_reason"] == "telemetry_interruption"


def test_capture_pause_restarts_episode_without_fabricating_failed_step() -> None:
    from trackmaniarl.core.environment_errors import EnvironmentPausedError

    probe = _InterruptionProbe()
    actor = _interruption_actor(probe)

    class Environment:
        steps = 0
        resets = 0

        def reset(self, *, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
            self.resets += 1
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
            self.steps += 1
            if self.steps == 2:
                raise EnvironmentPausedError("background")
            if self.steps == 3:
                actor.stop.set()
            return np.ones(1, dtype=np.float32), 1.0, False, False, {}

    env = Environment()
    actor._collect(env, _Pipeline())
    transitions = [t for batch in probe.transitions for t in batch]
    assert len(transitions) == 2
    assert transitions[0].truncated
    assert transitions[0].info["termination_reason"] == "capture_interruption"
    assert transitions[0].episode_id != transitions[1].episode_id
    assert transitions[1].step == 0
    assert env.resets == 3
