"""Shared fixtures for replay sampler contract tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay import InMemoryReplayStore


class _ReplayOrigin(Enum):
    DEMONSTRATION = "demonstration"
    ONLINE = "online"
    UNMARKED = "unmarked"


@dataclass(frozen=True, slots=True)
class _EpisodeSpec:
    episode_id: str
    steps: int
    pace_s: float
    origin: _ReplayOrigin = _ReplayOrigin.UNMARKED


def _store(*, episodes: int = 2, steps: int = 4, demos: int = 0) -> InMemoryReplayStore:
    store = InMemoryReplayStore(capacity=episodes * steps)
    for episode in range(episodes):
        for step in range(steps):
            store.append(
                Transition(
                    observation=float(step),
                    action=0.0,
                    reward=1.0,
                    next_observation=float(step + 1),
                    terminated=step == steps - 1,
                    truncated=False,
                    episode_id=f"episode-{episode}",
                    step=step,
                    info={"is_demo": episode * steps + step < demos},
                )
            )
    return store


def _paced_transition(spec: _EpisodeSpec, step: int) -> Transition:
    return Transition(
        observation=float(step),
        action=0.0,
        reward=1.0,
        next_observation=float(step + 1),
        terminated=step == spec.steps - 1,
        truncated=False,
        episode_id=spec.episode_id,
        step=step,
        info=_paced_info(spec),
    )


def _paced_info(spec: _EpisodeSpec) -> dict[str, float | bool]:
    info: dict[str, float | bool] = {"sampling/projected_lap_time_s": spec.pace_s}
    if spec.origin is not _ReplayOrigin.UNMARKED:
        info["is_demo"] = spec.origin is _ReplayOrigin.DEMONSTRATION
    return info


def _paced_store(specs: Sequence[_EpisodeSpec], capacity: int = 64) -> InMemoryReplayStore:
    store = InMemoryReplayStore(capacity=capacity)
    for spec in specs:
        _append_paced_episode(store, spec)
    return store


def _append_paced_episode(store: InMemoryReplayStore, spec: _EpisodeSpec) -> None:
    for step in range(spec.steps):
        store.append(_paced_transition(spec, step))


def _behavior_store() -> InMemoryReplayStore:
    store = InMemoryReplayStore(capacity=3)
    for step in range(3):
        store.append(_behavior_transition(step))
    return store


def _behavior_transition(step: int) -> Transition:
    return Transition(
        observation=float(step),
        action=0.0,
        reward=1.0,
        next_observation=float(step + 1),
        terminated=step == 2,
        truncated=False,
        episode_id="episode-0",
        step=step,
        info={
            "_trackmaniarl_behavior_log_probability": -float(step),
            "_trackmaniarl_behavior_value": float(step) + 0.5,
            "_trackmaniarl_behavior_latent_action": [float(step), -float(step)],
        },
    )
