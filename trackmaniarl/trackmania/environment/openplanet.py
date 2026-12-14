"""First-party OpenPlanet environment factory for the current SDK runtime."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from pathlib import Path
from time import monotonic, perf_counter, sleep
from typing import Any

import numpy as np

import trackmaniarl.trackmania.environment.step as environment_step
from trackmaniarl.core.collection.environment_errors import EnvironmentResetError
from trackmaniarl.core.contracts import FeaturePipeline
from trackmaniarl.core.data import Transition
from trackmaniarl.trackmania.actions import select_brake_tap_actions
from trackmaniarl.trackmania.control import Controller, GamepadController, KeyboardController
from trackmaniarl.trackmania.control.steering import SteeringCurve
from trackmaniarl.trackmania.environment.config import (
    TrackmaniaEnvironmentConfig as TrackmaniaEnvironmentConfig,
)
from trackmaniarl.trackmania.geometry import BoundaryGeometry
from trackmaniarl.trackmania.geometry.pace import PaceDemonstrationRequest, ReferencePaceProfile
from trackmaniarl.trackmania.openplanet_client.session import OpenPlanetSessionClient
from trackmaniarl.trackmania.openplanet_client.telemetry import (
    OpenPlanetClient,
    OpenPlanetClientConfig,
    TelemetryFrame,
)
from trackmaniarl.trackmania.reward import TrajectoryReward
from trackmaniarl.trackmania.reward.points import RewardPoints


def _validated_live_map_uid(
    expected_map_uid: str | None, geometry: BoundaryGeometry | RewardPoints
) -> str:
    map_uid = (expected_map_uid or "").strip()
    if not map_uid or _is_placeholder_uid(map_uid):
        raise ValueError(
            "Trackmania live runs require the real expected_map_uid; replace the scaffold "
            "placeholder with the UID reported by `trackmaniarl track check`"
        )
    _validate_geometry_identity(map_uid, geometry)
    return map_uid


def _is_placeholder_uid(map_uid: str) -> bool:
    return map_uid.startswith("REPLACE_") or (map_uid.startswith("<") and map_uid.endswith(">"))


def _validate_geometry_identity(map_uid: str, geometry: BoundaryGeometry | RewardPoints) -> None:
    if not geometry.map_uid.strip():
        raise ValueError("geometry asset is missing its source map UID")
    if geometry.map_uid != map_uid:
        raise ValueError("geometry asset map UID does not match the configured expected_map_uid")
    if not geometry.map_sha256.strip() and not isinstance(geometry, RewardPoints):
        raise ValueError(
            "geometry asset is missing its source map checksum; rebuild it with "
            "`trackmaniarl track build-geometry --map-path ...`"
        )


@dataclass(frozen=True, slots=True)
class _MapContext:
    geometry: BoundaryGeometry | RewardPoints
    expected_map_uid: str


class OpenPlanetEnvironment:
    def release_controls(self) -> None:
        """Release input while the actor waits between completed episodes."""
        self.controller.apply(np.zeros(3, dtype=np.float32))

    def __init__(
        self,
        config: TrackmaniaEnvironmentConfig,
        controller: Controller,
        *,
        evaluation_map: Any | None = None,
    ) -> None:
        self.config, self.controller = config, controller
        self.client = self._create_client(config)
        map_context = self._map_context(config, evaluation_map)
        self.geometry = map_context.geometry
        self._expected_map_uid = map_context.expected_map_uid
        self.reward = self._create_reward(config, self.geometry)
        self.evaluation_map = evaluation_map
        self._session = self._create_session(config)
        self._action_count, self._action_table = select_brake_tap_actions(config.compact_action_ids)
        self._finish_confirmation_pending = True
        self._last_race_time_ms: float | None = None

    @staticmethod
    def _create_client(config: TrackmaniaEnvironmentConfig) -> OpenPlanetClient:
        client = OpenPlanetClientConfig(
            config.host,
            config.port,
            config.timeout_s,
        )
        return OpenPlanetClient(client)

    @staticmethod
    def _create_session(config: TrackmaniaEnvironmentConfig) -> OpenPlanetSessionClient:
        return OpenPlanetSessionClient(config.host, config.session_port, timeout_s=config.timeout_s)

    @staticmethod
    def _map_context(
        config: TrackmaniaEnvironmentConfig, evaluation_map: Any | None
    ) -> _MapContext:
        geometry_path = evaluation_map.geometry_path if evaluation_map else config.geometry_path
        expected_uid = (
            evaluation_map.expected_map_uid if evaluation_map else config.expected_map_uid
        )
        points_path = (
            getattr(evaluation_map, "reward_points_path", None)
            if evaluation_map
            else config.reward_points_path
        )
        geometry = (
            RewardPoints(points_path, expected_map_uid=expected_uid)
            if points_path is not None
            else BoundaryGeometry(geometry_path)
        )
        return _MapContext(geometry, _validated_live_map_uid(expected_uid, geometry))

    @staticmethod
    def _create_reward(
        config: TrackmaniaEnvironmentConfig, geometry: BoundaryGeometry | RewardPoints
    ) -> TrajectoryReward:
        if isinstance(geometry, RewardPoints):
            return TrajectoryReward(geometry.reward_center, config.reward_config(None))
        reference = geometry.racing_line if config.use_racing_line else geometry.reward_center
        pace_profile = OpenPlanetEnvironment._pace_profile(config, geometry, reference)
        return TrajectoryReward(reference, config.reward_config(pace_profile))

    @staticmethod
    def _pace_profile(
        config: TrackmaniaEnvironmentConfig,
        geometry: BoundaryGeometry,
        reference: np.ndarray,
    ) -> ReferencePaceProfile | None:
        if config.pace_reference_path is None:
            return None
        request = PaceDemonstrationRequest(
            config.pace_reference_path,
            geometry,
            reference,
            config.velocity_to_mps_scale,
        )
        return ReferencePaceProfile.from_demonstration(request)

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        del seed
        try:
            return self._reset_episode()
        except BaseException as error:
            # A failed telemetry/map/reward reset must not leave the countdown
            # throttle held, including when interrupted before the first action.
            try:
                self.controller.apply(np.zeros(3, dtype=np.float32))
            except Exception as release_error:
                error.add_note(f"Failed to release reset controls: {release_error!r}")
            raise

    def _reset_episode(self) -> tuple[np.ndarray, dict[str, Any]]:
        if self.evaluation_map is not None:
            self.geometry.validate_map(self.evaluation_map.map_path)
        self._session.verify_loaded_map(self._expected_map_uid)
        frame = self._restart_race()
        confirmation_race_ms = float(frame.values[3])
        if self.config.reset_settle_s:
            sleep(self.config.reset_settle_s)
        # Session confirmation can block for multiple simulation ticks. Never
        # hand its older, pre-confirmation frame to the first policy decision.
        frame = self.client.read()
        observation_race_ms = float(frame.values[3])
        if observation_race_ms < confirmation_race_ms or bool(frame.values[2]):
            raise EnvironmentResetError("Race changed or finished while confirming reset readiness")
        self.reward.reset(
            frame.values[list(self.config.position_indices)],
            velocity=frame.values[list(self.config.velocity_indices)],
            race_time_ms=float(frame.values[3]),
        )
        self._episode_started_at = monotonic()
        self._last_race_time_ms = float(frame.values[3])
        return frame.values, {
            "telemetry_health": "ok",
            "reset_confirmation_race_time_ms": confirmation_race_ms,
            "reset_observation_race_time_ms": observation_race_ms,
            "reset/countdown_throttle": self.config.countdown_throttle,
            "reset/race_time_ms": self._last_race_time_ms,
        }

    def _reset_controls(self) -> None:
        self.controller.reset()
        if self.config.countdown_throttle:
            # Arm acceleration before polling for a positive race clock. Keep
            # it held through readiness/settling and first policy inference;
            # step() then applies the policy's full command without overrides.
            self.controller.apply(np.asarray([1.0, 0.0, 0.0], dtype=np.float32))

    def _restart_race(self) -> TelemetryFrame:
        previous_race_time_ms = self._last_race_time_ms
        for attempt in range(2):
            self._confirm_finish_if_needed()
            try:
                if previous_race_time_ms is None:
                    # A finish screen may stop telemetry entirely. Restart before
                    # reading, and discard packets from the previous controller.
                    self.client.close()
                self._reset_controls()
                frame = self._wait_for_active_run(previous_race_time_ms)
            except TimeoutError:
                if self.config.countdown_throttle:
                    self.controller.apply(np.zeros(3, dtype=np.float32))
                self._finish_confirmation_pending = True
                self._recover_reset_timeout()
                if attempt:
                    raise
            else:
                self._session.confirm_ready(self._expected_map_uid)
                self._finish_confirmation_pending = False
                return frame
        raise AssertionError("unreachable")

    def _recover_reset_timeout(self) -> None:
        self.client.close()
        self._confirm_finish_if_needed()
        sleep(0.25)
        self._reset_controls()
        sleep(0.25)

    def _confirm_finish_if_needed(self) -> None:
        if not self._finish_confirmation_pending or not self.config.confirm_finish_before_reset:
            return
        if self.config.countdown_throttle:
            self.controller.apply(np.zeros(3, dtype=np.float32))
        self.controller.confirm_finish()

    def _wait_for_active_run(self, previous_race_time_ms: float | None) -> TelemetryFrame:
        deadline = monotonic() + self.config.start_timeout_s
        restart_observed = previous_race_time_ms is not None and previous_race_time_ms <= 0.0
        while True:
            frame = self.client.read()
            race_time_ms = float(frame.values[3])
            if previous_race_time_ms is None:
                # With no prior clock, require a frame from the first second of
                # the requested race rather than accepting an old running lap.
                restart_observed = restart_observed or race_time_ms < 1_000.0
                previous_race_time_ms = race_time_ms
            else:
                restart_observed = restart_observed or race_time_ms < previous_race_time_ms
            if (
                restart_observed
                and race_time_ms > 0.0
                and not bool(frame.values[2])
                and race_time_ms >= self.config.start_race_time_ms
            ):
                return frame
            if monotonic() >= deadline:
                self._raise_start_timeout()
            if self.config.start_poll_s:
                sleep(self.config.start_poll_s)

    def _raise_start_timeout(self) -> None:
        raise TimeoutError(
            "Trackmania did not confirm a new race after reset within "
            f"{self.config.start_timeout_s:g}s. Check that the configured "
            f"{self.config.control_backend} restart input resets the race timer, "
            "then restart the loaded map."
        )

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return environment_step.step(self, action, perf_counter)

    def close(self) -> None:
        try:
            self.controller.close()
        finally:
            self.client.close()


class OpenPlanetEnvironmentFactory:
    def __init__(
        self,
        config: TrackmaniaEnvironmentConfig | dict[str, Any],
        *,
        controller: Controller | None = None,
        base_dir: str | Path = ".",
    ) -> None:
        parsed = TrackmaniaEnvironmentConfig.model_validate(config)
        self.config = _resolve_environment_paths(parsed, Path(base_dir))
        self._controller = controller

    def validate_training_discount(self, gamma: float) -> None:
        if not isclose(gamma, self.config.reward_gamma, rel_tol=0.0, abs_tol=1.0e-12):
            raise ValueError(
                "Potential-based reward shaping requires training.gamma to equal "
                f"environment.config.reward_gamma; got {gamma} and {self.config.reward_gamma}"
            )

    def validate_scheduled_evaluation_map(self, evaluation_map: Any, pipeline: Any) -> None:
        """Attest the already-loaded training map; this backend cannot switch maps."""
        if (
            type(self) is not OpenPlanetEnvironmentFactory
            and "validate_scheduled_evaluation_map" not in type(self).__dict__
        ):
            raise ValueError("factory subclasses must explicitly attest their map binding")
        from trackmaniarl.trackmania.evaluation.contract import validate_pipeline_binding
        from trackmaniarl.trackmania.reward.points import load_reward_asset

        config = self.config
        if (
            not config.expected_map_uid
            or config.expected_map_uid != evaluation_map.expected_map_uid
        ):
            raise ValueError("scheduled evaluation map UID differs from the training environment")
        training = load_reward_asset(
            config.geometry_path, config.reward_points_path, config.expected_map_uid
        )
        evaluated = load_reward_asset(
            evaluation_map.geometry_path,
            evaluation_map.reward_points_path,
            evaluation_map.expected_map_uid,
        )
        if type(training) is not type(evaluated) or training.sha256 != evaluated.sha256:
            raise ValueError(
                "scheduled evaluation reward asset differs from the training environment"
            )
        evaluated.validate_map(evaluation_map.map_path)
        validate_pipeline_binding(pipeline, evaluated, evaluation_map)

    def create(self, *, seed: int, evaluation_map: Any | None = None) -> OpenPlanetEnvironment:
        del seed
        controller = self._controller
        if controller is None:
            controller = (
                KeyboardController()
                if self.config.control_backend == "keyboard"
                else GamepadController(
                    restart_input=self.config.restart_input,
                    steering_curve=_steering_curve(self.config),
                )
            )
        return OpenPlanetEnvironment(self.config, controller, evaluation_map=evaluation_map)

    def load_demonstration(self, path: str | Path, pipeline: FeaturePipeline) -> list[Transition]:
        from trackmaniarl.trackmania.demonstrations import (
            DemonstrationTransitionContext,
            demonstration_transitions,
        )

        if self.config.geometry_path is None:
            raise ValueError(
                "telemetry demonstrations require boundary geometry; camera training needs RGB data"
            )
        geometry = BoundaryGeometry(
            self.config.geometry_path, expected_map_uid=self.config.expected_map_uid
        )
        context = DemonstrationTransitionContext(self.config, geometry)
        return demonstration_transitions(path, pipeline, context)


def _resolve_environment_paths(
    config: TrackmaniaEnvironmentConfig, base_dir: Path
) -> TrackmaniaEnvironmentConfig:
    resolved = config
    for name in (
        "geometry_path",
        "reward_points_path",
        "pace_reference_path",
        "steering_curve_path",
    ):
        path = getattr(resolved, name)
        if path is not None and not path.is_absolute():
            resolved = resolved.model_copy(update={name: (base_dir / path).resolve()})
    return resolved


def _steering_curve(config: TrackmaniaEnvironmentConfig) -> SteeringCurve | None:
    path = config.steering_curve_path
    return None if path is None else SteeringCurve.load(path)
