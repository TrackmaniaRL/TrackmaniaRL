"""Environment-neutral episode collection over core runtime contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol

from trackmaniarl.core.collection.observation_endpoints import (
    prepare_bootstrap_observation,
    validate_endpoint_step_limit,
)
from trackmaniarl.core.collection.timing import defer_rollout_gc
from trackmaniarl.core.contracts import FeaturePipeline, Policy, ReplayStore
from trackmaniarl.core.data import EpisodeArtifact, Transition
from trackmaniarl.core.pytree import policy_observation_snapshot, tree_snapshot


class Environment(Protocol):
    def reset(self, *, seed: int | None = None) -> tuple[Any, Mapping[str, Any]]: ...

    def step(self, action: Any) -> tuple[Any, float, bool, bool, Mapping[str, Any]]: ...


@dataclass(frozen=True, slots=True)
class CollectionResult:
    transitions: int
    total_reward: float
    artifact: EpisodeArtifact
    completed_episodes: int = 1


@dataclass(slots=True)
class _EpisodeTrace:
    telemetry: list[Mapping[str, Any]] = field(default_factory=list)
    actions: list[Any] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    observation_refs: list[str] = field(default_factory=list)
    info: Mapping[str, Any] = field(default_factory=dict)

    def record(self, record: _EpisodeRecord) -> None:
        self.telemetry.append(
            {
                "step": record.step,
                "action_latency_ms": record.latency_ms,
                **tree_snapshot(self.info),
            }
        )
        self.actions.append(record.action)
        self.rewards.append(record.reward)
        self.observation_refs.append(str(self.info.get("observation_ref", "")))


@dataclass(frozen=True, slots=True)
class _EpisodeRecord:
    step: int
    action: Any
    reward: float
    latency_ms: float


@dataclass(frozen=True, slots=True)
class _EpisodeStep:
    environment: Environment
    episode_id: str
    step: int
    max_steps: int


@dataclass(frozen=True, slots=True)
class _EpisodeTransition:
    context: _EpisodeStep
    observations: tuple[Any, Any]
    outcome: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class _EpisodeEndState:
    terminated: bool
    truncated: bool
    info: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RolloutCollectionConfig:
    policy: Policy
    environment: Environment
    max_episode_steps: int
    seed: int = 0
    start_episode_index: int = 0
    reset_at_rollout_end: bool = False


@dataclass(slots=True)
class _RolloutTrace:
    telemetry: list[Mapping[str, Any]] = field(default_factory=list)
    actions: list[Any] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    observation_refs: list[str] = field(default_factory=list)
    completed_episodes: int = 0

    def record(self, step: int, result: tuple[Mapping[str, Any], float, bool, Any]) -> None:
        info, reward, ended, action = result
        self.completed_episodes += int(ended)
        self.telemetry.append({"step": step, **tree_snapshot(info)})
        self.actions.append(action)
        self.rewards.append(reward)
        self.observation_refs.append(str(info.get("observation_ref", "")))


class EpisodeCollector:
    """Turn one environment episode into replay transitions and an artifact."""

    def __init__(self, store: ReplayStore, pipeline: FeaturePipeline, policy: Policy) -> None:
        self.store = store
        self.pipeline = pipeline
        self.policy = policy

    def collect(
        self, environment: Environment, episode_id: str, max_steps: int
    ) -> CollectionResult:
        validate_endpoint_step_limit(self.pipeline, environment, max_steps)
        observation, reset_info = environment.reset()
        self._reset_episode_state()
        prepared = self.pipeline.transform_observation(observation)
        trace = _EpisodeTrace()
        for step in range(max_steps):
            context = _EpisodeStep(environment, episode_id, step, max_steps)
            prepared, ended = self._collect_step(context, prepared, trace)
            if ended:
                break
        return self._episode_result(episode_id, trace, reset_info)

    def _collect_step(
        self, context: _EpisodeStep, prepared: Any, trace: _EpisodeTrace
    ) -> tuple[Any, bool]:
        action, policy_info, latency_ms = self._timed_act(prepared)
        current = tree_snapshot(prepared)
        recorded_action = tree_snapshot(action)
        policy_info = tree_snapshot(policy_info)
        outcome = self._episode_outcome(context, action)
        next_observation, reward, terminated, truncated, info = outcome
        info = tree_snapshot(info)
        next_prepared = prepare_bootstrap_observation(
            self.pipeline, next_observation, flags=(terminated, truncated)
        )
        transition = self._transition(
            _EpisodeTransition(
                context,
                (current, tree_snapshot(next_prepared)),
                (tree_snapshot(recorded_action), reward, terminated, truncated, info, policy_info),
            )
        )
        self.store.append(transition)
        trace.info = info
        trace.record(_EpisodeRecord(context.step, recorded_action, float(reward), latency_ms))
        return next_prepared, terminated or truncated

    def _timed_act(self, observation: Any) -> tuple[Any, Mapping[str, Any], float]:
        started = perf_counter()
        action, policy_info = self._act(observation)
        return action, policy_info, (perf_counter() - started) * 1000.0

    def _episode_outcome(self, context: _EpisodeStep, action: Any) -> tuple[Any, ...]:
        next_observation, reward, terminated, truncated, info = context.environment.step(action)
        reached_limit = context.step + 1 == context.max_steps
        if reached_limit and not terminated and not truncated:
            if getattr(self.pipeline, "requires_environment_endpoint", False) is True:
                raise ValueError(
                    "environment endpoint required; collector limit is not a transition"
                )
            return (
                next_observation,
                reward,
                terminated,
                True,
                {
                    **info,
                    "termination_reason": "max_steps",
                },
            )
        return next_observation, reward, terminated, truncated, info

    @staticmethod
    def _transition(build: _EpisodeTransition) -> Transition:
        action, reward, terminated, truncated, info, policy_info = build.outcome
        prepared, next_prepared = build.observations
        return Transition(
            observation=prepared,
            action=action,
            reward=float(reward),
            next_observation=next_prepared,
            terminated=terminated,
            truncated=truncated,
            info=tree_snapshot({**info, **policy_info}),
            episode_id=build.context.episode_id,
            step=build.context.step,
        )

    def _episode_result(
        self, episode_id: str, trace: _EpisodeTrace, reset_info: Mapping[str, Any]
    ) -> CollectionResult:
        artifact = EpisodeArtifact(
            episode_id=episode_id,
            telemetry=trace.telemetry,
            actions=trace.actions,
            rewards=trace.rewards,
            observation_refs=trace.observation_refs,
            metadata=self._artifact_metadata(trace, reset_info),
        )
        return CollectionResult(len(trace.rewards), sum(trace.rewards), artifact)

    def _act(self, observation: Any) -> tuple[Any, Mapping[str, Any]]:
        observation = policy_observation_snapshot(observation)
        sample = getattr(self.policy, "act_with_info", None)
        if not callable(sample):
            return self.policy.act(observation), {}
        action, info = sample(observation)
        if not isinstance(info, Mapping):
            raise TypeError("Policy act_with_info() must return action and a mapping")
        return action, info

    def _reset_episode_state(self) -> None:
        for component in (self.pipeline, self.policy):
            reset = getattr(component, "reset_episode", None)
            if callable(reset):
                reset()

    @staticmethod
    def _artifact_metadata(trace: _EpisodeTrace, reset_info: Mapping[str, Any]) -> dict[str, str]:
        if not trace.rewards:
            return {
                "termination": "empty",
                "telemetry_health": str(reset_info.get("telemetry_health", "unknown")),
            }
        return {
            "termination": str(trace.info.get("termination_reason", "max_steps")),
            "telemetry_health": str(
                trace.info.get("telemetry_health", reset_info.get("telemetry_health", "unknown"))
            ),
        }


class FixedStepRolloutCollector:
    """Collect fixed-size on-policy segments without resetting at segment boundaries."""

    def __init__(
        self, store: ReplayStore, pipeline: FeaturePipeline, config: RolloutCollectionConfig
    ) -> None:
        if getattr(pipeline, "requires_environment_endpoint", False) is True:
            raise ValueError(
                "native endpoint pipeline requires episode collection and ragged replay"
            )
        self.store = store
        self.pipeline = pipeline
        self.policy = config.policy
        self.environment = config.environment
        self.max_episode_steps = config.max_episode_steps
        self.seed = config.seed
        self.episode_index = config.start_episode_index
        self.episode_step = 0
        self.prepared: Any = None
        self.reset_info: Mapping[str, Any] = {}
        self.reset_at_rollout_end = config.reset_at_rollout_end
        self._ending_rollout = False

    def set_policy(self, policy: Policy) -> None:
        self.policy = policy

    def collect(self, transition_count: int, rollout_id: str) -> CollectionResult:
        self._warm_up_policy()
        with defer_rollout_gc(reset_at_rollout_end=self.reset_at_rollout_end):
            return self._collect_rollout(transition_count, rollout_id)

    def _warm_up_policy(self) -> None:
        if self.prepared is not None:
            return
        warm_up = getattr(self.policy, "warm_up", None)
        synthetic = getattr(self.pipeline, "synthetic_observation", None)
        if not callable(warm_up) or not callable(synthetic):
            return
        # No environment reset has occurred yet. The cold forward pass and its
        # device transfers must finish before the race clock starts.
        warm_up(self.pipeline.transform_observation(synthetic()))
        self._reset_episode_state()

    def _collect_rollout(self, transition_count: int, rollout_id: str) -> CollectionResult:
        trace = _RolloutTrace()
        for rollout_step in range(transition_count):
            self._ending_rollout = (
                self.reset_at_rollout_end and rollout_step == transition_count - 1
            )
            self._ensure_episode()
            trace.record(rollout_step, self._collect_rollout_step())
        if self.reset_at_rollout_end:
            release = getattr(self.environment, "release_controls", None)
            if callable(release):
                release()
        return self._rollout_result(transition_count, rollout_id, trace)

    def _collect_rollout_step(self) -> tuple[Mapping[str, Any], float, bool, Any]:
        action, policy_info, latency_ms = self._act()
        recorded_action = tree_snapshot(action)
        policy_info = tree_snapshot(policy_info)
        info, reward, episode_ended = self._step((action, recorded_action), policy_info)
        details = {
            "episode_step": self.episode_step - 1,
            "action_latency_ms": latency_ms,
            **dict(info),
        }
        return details, reward, episode_ended, recorded_action

    @staticmethod
    def _rollout_result(
        transition_count: int, rollout_id: str, trace: _RolloutTrace
    ) -> CollectionResult:
        artifact = EpisodeArtifact(
            episode_id=rollout_id,
            telemetry=trace.telemetry,
            actions=trace.actions,
            rewards=trace.rewards,
            observation_refs=trace.observation_refs,
            metadata={"termination": "fixed_rollout", "telemetry_health": "ok"},
        )
        return CollectionResult(
            transition_count, sum(trace.rewards), artifact, trace.completed_episodes
        )

    def _ensure_episode(self) -> None:
        if self.prepared is not None:
            return
        observation, self.reset_info = self.environment.reset(seed=self.seed + self.episode_index)
        self._reset_episode_state()
        self.prepared = self.pipeline.transform_observation(observation)
        self.episode_step = 0

    def _act(self) -> tuple[Any, Mapping[str, Any], float]:
        started = perf_counter()
        observation = policy_observation_snapshot(self.prepared)
        sample = getattr(self.policy, "act_with_info", None)
        if callable(sample):
            action, info = sample(observation)
        else:
            action, info = self.policy.act(observation), {}
        if not isinstance(info, Mapping):
            raise TypeError("Policy act_with_info() must return action and a mapping")
        return action, info, (perf_counter() - started) * 1000.0

    def _step(
        self, actions: tuple[Any, Any], policy_info: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], float, bool]:
        action, recorded_action = actions
        current = tree_snapshot(self.prepared)
        next_observation, reward, terminated, truncated, info = self.environment.step(action)
        info = tree_snapshot(info)
        self.episode_step += 1
        end_state = self._apply_episode_limit(_EpisodeEndState(terminated, truncated, info))
        if self._ending_rollout and not end_state.terminated and not end_state.truncated:
            end_state = _EpisodeEndState(
                False, True, {**end_state.info, "termination_reason": "rollout_boundary"}
            )
        truncated, info = end_state.truncated, end_state.info
        next_prepared = prepare_bootstrap_observation(
            self.pipeline, next_observation, flags=(terminated, truncated)
        )
        transition = self._rollout_transition(
            tree_snapshot(recorded_action),
            (current, tree_snapshot(next_prepared)),
            (reward, terminated, truncated, info, policy_info),
        )
        self.store.append(transition)
        self.prepared = next_prepared
        if terminated or truncated:
            self._finish_episode()
        return info, float(reward), terminated or truncated

    def _apply_episode_limit(self, state: _EpisodeEndState) -> _EpisodeEndState:
        if self.episode_step != self.max_episode_steps or state.terminated or state.truncated:
            return state
        return _EpisodeEndState(
            state.terminated, True, {**state.info, "termination_reason": "max_steps"}
        )

    def _rollout_transition(
        self, action: Any, observations: tuple[Any, Any], outcome: tuple[Any, ...]
    ) -> Transition:
        reward, terminated, truncated, info, policy_info = outcome
        current, next_prepared = observations
        return Transition(
            observation=current,
            action=action,
            reward=float(reward),
            next_observation=next_prepared,
            terminated=terminated,
            truncated=truncated,
            info=tree_snapshot({**info, **policy_info}),
            episode_id=f"episode-{self.episode_index:08d}",
            step=self.episode_step - 1,
        )

    def _finish_episode(self) -> None:
        self.prepared = None
        self.episode_index += 1

    def _reset_episode_state(self) -> None:
        for component in (self.pipeline, self.policy):
            reset = getattr(component, "reset_episode", None)
            if callable(reset):
                reset()
