"""Synchronous screen capture paired with the Openplanet reward/control environment."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from trackmaniarl.core.collection.environment_errors import EnvironmentPausedError
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.contracts import FeaturePipeline
from trackmaniarl.core.data import Transition
from trackmaniarl.trackmania.environment import OpenPlanetEnvironmentFactory
from trackmaniarl.trackmania.environment.config import TrackmaniaEnvironmentConfig
from trackmaniarl.trackmania.vision.capture import WindowCaptureConfig, WindowsClientCapture


class CaptureRegion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    left: int = 0
    top: int = 0
    width: int = Field(default=1280, ge=1)
    height: int = Field(default=720, ge=1)


class FrameSource(Protocol):
    def capture(self) -> np.ndarray[Any, Any]: ...

    def close(self) -> None: ...


class ScreenFrameSource:
    """Capture a configured desktop rectangle; the game must remain visible."""

    def __init__(self, region: CaptureRegion) -> None:
        try:
            import mss
        except ImportError as exc:
            raise ImportError("Live vision requires pip install 'trackmaniarl[vision]'") from exc
        self._screen = mss.mss()
        self._region = region.model_dump()

    def capture(self) -> np.ndarray[Any, Any]:
        bgra = np.asarray(self._screen.grab(self._region))
        return np.ascontiguousarray(bgra[:, :, 2::-1])

    def close(self) -> None:
        self._screen.close()


class VisionEnvironment:
    """Replace policy telemetry with RGB while retaining telemetry-based rewards."""

    def __init__(  # noqa: PLR0913 - capture resources and observation modes are independent
        self,
        environment: Any,
        frames: FrameSource,
        *,
        include_telemetry: bool = False,
        include_command_history: bool = False,
    ) -> None:
        if include_command_history and not include_telemetry:
            raise ValueError("issued command history requires include_telemetry")
        self.environment = environment
        self.frames = frames
        self.include_telemetry = include_telemetry
        self.include_command_history = include_command_history
        self._previous_command = np.zeros(3, dtype=np.float32)

    def _capture(self, info: dict[str, Any]) -> np.ndarray[Any, Any]:
        started = perf_counter()
        frame = self.frames.capture()
        info["vision/capture_ms"] = (perf_counter() - started) * 1000.0
        if isinstance(self.frames, WindowFrameSource):
            info.update(
                {f"vision/client_{key}": value for key, value in self.frames.region.items()}
            )
        return frame

    def _observation(self, telemetry: Any, info: dict[str, Any]) -> Any:
        received = perf_counter()
        images = self._capture(info)
        # A host-side lower bound, not the age of the rendered frame or telemetry packet.
        info["vision/pairing_delay_ms"] = (perf_counter() - received) * 1000.0
        if not self.include_telemetry:
            return images
        observation = {"telemetry": telemetry, "images": images}
        if self.include_command_history:
            observation["previous_command"] = self._previous_command.copy()
        return observation

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        with self._release_on_pause():
            prepare = getattr(self.frames, "prepare_episode", None)
            if callable(prepare):
                prepare()
            telemetry, info = self.environment.reset(seed=seed)
            self._previous_command = np.zeros(3, dtype=np.float32)
            return self._observation(telemetry, info), info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        with self._release_on_pause():
            validate = getattr(self.frames, "validate", None)
            if callable(validate):
                validate()
            telemetry, reward, terminated, truncated, info = self.environment.step(action)
            if self.include_command_history:
                if "control/issued_command" not in info:
                    raise ValueError(
                        "issued command history requires the controller boundary report"
                    )
                self._previous_command = np.asarray(
                    info["control/issued_command"], dtype=np.float32
                )
            return self._observation(telemetry, info), reward, terminated, truncated, info

    @contextmanager
    def _release_on_pause(self) -> Iterator[None]:
        try:
            yield
        except EnvironmentPausedError:
            self.environment.controller.apply(np.zeros(3, dtype=np.float32))
            raise

    def close(self) -> None:
        try:
            self.environment.close()
        finally:
            self.frames.close()

    def release_controls(self) -> None:
        """Forward rollout pauses to the controller behind the image wrapper."""
        self.environment.release_controls()


class VisionEnvironmentFactory:
    def __init__(  # noqa: PLR0913 - capture and observation mode are independent keyword options
        self,
        config: TrackmaniaEnvironmentConfig | dict[str, Any],
        *,
        capture: CaptureRegion | Mapping[str, Any] | None = None,
        window_capture: WindowCaptureConfig | Mapping[str, Any] | None = None,
        include_telemetry: bool = False,
        include_command_history: bool = False,
        base_dir: str | Path = ".",
    ) -> None:
        if include_command_history and not include_telemetry:
            raise ValueError("issued command history requires include_telemetry")
        if capture is not None and window_capture is not None:
            raise ValueError("Choose capture or window_capture, not both")
        self._factory = OpenPlanetEnvironmentFactory(config, base_dir=base_dir)
        self.config = self._factory.config
        self.capture = CaptureRegion.model_validate({} if capture is None else capture)
        self.window_capture = (
            None if window_capture is None else WindowCaptureConfig.model_validate(window_capture)
        )
        self.include_telemetry = include_telemetry
        self.include_command_history = include_command_history

    def validate_training_discount(self, gamma: float) -> None:
        self._factory.validate_training_discount(gamma)

    def validate_scheduled_evaluation_map(self, evaluation_map: Any, pipeline: Any) -> None:
        """Verify the map used by the underlying OpenPlanet environment."""
        if (
            type(self) is not VisionEnvironmentFactory
            and "validate_scheduled_evaluation_map" not in type(self).__dict__
        ):
            raise ValueError("factory subclasses must explicitly attest their map binding")
        self._factory.validate_scheduled_evaluation_map(evaluation_map, pipeline)

    def create(self, *, seed: int, evaluation_map: Any | None = None) -> VisionEnvironment:
        frames = (
            ScreenFrameSource(self.capture)
            if self.window_capture is None
            else WindowFrameSource(self.window_capture)
        )
        try:
            environment = self._factory.create(seed=seed, evaluation_map=evaluation_map)
        except BaseException:
            frames.close()
            raise
        return VisionEnvironment(
            environment,
            frames,
            include_telemetry=self.include_telemetry,
            include_command_history=self.include_command_history,
        )

    def validate_demonstration_set(
        self, paths: tuple[Path, ...], pipeline: FeaturePipeline, spec: RunSpec
    ) -> None:
        from trackmaniarl.trackmania.imitation_learning.camera.config import camera_identity
        from trackmaniarl.trackmania.imitation_learning.camera.replay import (
            DrivingReplayContext,
            validate_recordings,
        )

        identity = camera_identity(spec)
        context = DrivingReplayContext(self.config, self.capture.model_dump(), pipeline)
        validate_recordings(paths, context, identity["deployment_action_ids"])

    def load_demonstration(self, path: str | Path, pipeline: FeaturePipeline) -> list[Transition]:
        from trackmaniarl.trackmania.imitation_learning.camera.replay import (
            DrivingReplayContext,
            load_demonstration_transitions,
        )
        from trackmaniarl.trackmania.vision.driving import DrivingVisionFeaturePipeline

        if not isinstance(pipeline, DrivingVisionFeaturePipeline):
            raise ValueError("Telemetry-only demonstrations have no RGB frames for vision training")
        if not self.include_telemetry:
            raise ValueError("camera/control demonstrations require include_telemetry")
        if self.include_command_history:
            raise ValueError("human demonstrations do not include issued commands")
        if self.window_capture is not None:
            raise ValueError("v1 fixed-crop demonstrations are incompatible with window_capture")
        return load_demonstration_transitions(
            path, DrivingReplayContext(self.config, self.capture.model_dump(), pipeline)
        )


class WindowFrameSource(ScreenFrameSource):
    """Capture the client area; reject geometry changes during an individual grab."""

    def __init__(self, config: WindowCaptureConfig) -> None:
        self._window = WindowsClientCapture(config)
        super().__init__(CaptureRegion(width=config.client_width, height=config.client_height))

    @property
    def region(self) -> dict[str, int]:
        return dict(self._region)

    def prepare_episode(self) -> None:
        self._region = self._window.prepare_episode()

    def validate(self) -> None:
        self._region = self._window.bounds()

    def capture(self) -> np.ndarray[Any, Any]:
        from trackmaniarl.trackmania.vision.capture import (
            CaptureWindowError,
            CaptureWindowUnavailableError,
        )

        with self._window.physical_pixels():
            self.validate()
            region = self.region
            result = super().capture()
            if self._window.bounds() != region:
                raise CaptureWindowUnavailableError(
                    "Window moved during frame capture; frame discarded"
                )
        if result.shape[:2] != (region["height"], region["width"]):
            raise CaptureWindowError("Captured frame dimensions differ from the game client")
        return result
