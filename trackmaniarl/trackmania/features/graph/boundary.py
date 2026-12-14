"""Project telemetry and boundary geometry into a graph observation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gymnasium import spaces

from trackmaniarl.builtins.features import GymnasiumObservationCollator
from trackmaniarl.core.data import Transition
from trackmaniarl.trackmania.geometry import BoundaryGeometry


def mask_control_labels(physics: torch.Tensor) -> torch.Tensor:
    masked = physics.clone()
    masked[..., 4:7] = 0.0
    masked[..., 10:12] = 0.0
    masked[..., -1] = 0.0
    return masked


class BoundaryGraphFeaturePipeline:
    """Build boundary-graph and physics features from 33-field telemetry."""

    def __init__(
        self,
        geometry_path: str | Path,
        expected_map_uid: str,
        base_dir: str | Path = ".",
    ) -> None:
        path = self._resolve_path(geometry_path, base_dir)
        self.expected_map_uid = expected_map_uid
        self._install_geometry(BoundaryGeometry(path, expected_map_uid=expected_map_uid))
        self.observation_space = self._build_observation_space()
        self._collator = GymnasiumObservationCollator(self.observation_space)
        self.reset_episode()

    @staticmethod
    def _build_observation_space() -> spaces.Dict:
        physics_low = np.full(60, -1_000.0, dtype=np.float32)
        physics_high = np.full(60, 1_000.0, dtype=np.float32)
        physics_low[-1], physics_high[-1] = 0.0, 77.0
        return spaces.Dict(
            {
                "physics": spaces.Box(physics_low, physics_high, dtype=np.float32),
                "track": spaces.Box(-500.0, 500.0, (3, 88), dtype=np.float32),
            }
        )

    def set_evaluation_map(self, map_spec: Any) -> None:
        if map_spec.expected_map_uid != self.expected_map_uid:
            raise ValueError("evaluation map does not match feature geometry")
        geometry = BoundaryGeometry(
            map_spec.geometry_path, expected_map_uid=map_spec.expected_map_uid
        )
        self._install_geometry(geometry)
        self.reset_episode()

    def reset_episode(self) -> None:
        self._progress_index = 0
        self._last_time_ms: float | None = None
        self._last_acceleration = 0.0
        self._last_speed_mps = 0.0

    def transform_observation(self, observation: Any) -> dict[str, torch.Tensor]:
        if isinstance(observation, Mapping):
            return self._validate_prepared(observation)
        values = np.asarray(observation, dtype=np.float32).reshape(-1)
        if values.shape != (33,) or not np.isfinite(values).all():
            raise ValueError("graph features require finite 33-field telemetry")
        position = values[[4, 5, 6]]
        nearest = self._nearest(position)
        track, curvature = self._track_features(position, values[[10, 12]], nearest)
        physics = self._physics(values, nearest, curvature)
        return {"physics": torch.from_numpy(physics), "track": torch.from_numpy(track)}

    def collate(self, transitions: list[Transition]) -> dict[str, Any]:
        return dict(self._collator.collate_transitions(transitions))

    def synthetic_observation(self) -> np.ndarray:
        values = np.zeros(33, dtype=np.float32)
        values[4:7] = self._reward_center[0]
        direction = self._reward_center[1] - self._reward_center[0]
        values[10:13] = direction / max(float(np.linalg.norm(direction)), 1.0e-6)
        return values

    def _validate_prepared(self, observation: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if set(observation) != {"physics", "track"}:
            raise ValueError("prepared observation requires physics and track")
        result = {
            "physics": torch.as_tensor(observation["physics"], dtype=torch.float32),
            "track": torch.as_tensor(observation["track"], dtype=torch.float32),
        }
        if result["physics"].shape != (60,) or result["track"].shape != (3, 88):
            raise ValueError("prepared observation has invalid shape")
        if not all(torch.isfinite(value).all() for value in result.values()):
            raise ValueError("prepared observation contains non-finite values")
        result["physics"] = mask_control_labels(result["physics"])
        return result

    def _nearest(self, position: np.ndarray) -> int:
        line = self._reward_center
        start = max(0, self._progress_index - 10)
        stop = min(len(line), self._progress_index + 101)
        local = np.linalg.norm(line[start:stop] - position, axis=1)
        self._progress_index = start + int(np.argmin(local))
        return self._progress_index

    def _track_features(
        self, position: np.ndarray, direction_xz: np.ndarray, nearest: int
    ) -> tuple[np.ndarray, np.ndarray]:
        indices = self._lookahead_indices(nearest)
        heading = direction_xz / max(float(np.linalg.norm(direction_xz)), 1e-6)
        rotation = np.array(((heading[1], -heading[0]), (heading[0], heading[1])), dtype=np.float32)
        channels: list[np.ndarray] = []
        for line in (self._left, self._center, self._right):
            relative = line[indices][:, [0, 2]] - position[[0, 2]]
            channels.append((relative @ rotation.T).reshape(-1))
        track = np.asarray(channels, dtype=np.float32).reshape(3, 88)
        return track, self._curvature(indices)

    def _lookahead_indices(self, nearest: int) -> np.ndarray:
        targets = self._distance[nearest] + 2.5 * np.arange(1, 45, dtype=np.float32)
        indices = np.searchsorted(self._distance, targets).clip(0, len(self._distance) - 1)
        return np.asarray(indices, dtype=np.int64)

    def _curvature(self, indices: np.ndarray) -> np.ndarray:
        center = self._center
        before = center[np.maximum(indices - 1, 0)][:, [0, 2]]
        current = center[indices][:, [0, 2]]
        after = center[np.minimum(indices + 1, len(center) - 1)][:, [0, 2]]
        first, second = current - before, after - current
        cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        dot = np.sum(first * second, axis=1)
        curvature = np.arctan2(cross, dot) / np.maximum(
            0.5 * (np.linalg.norm(first, axis=1) + np.linalg.norm(second, axis=1)), 1e-6
        )
        return np.asarray(np.clip(curvature * 10.0, -1.0, 1.0), dtype=np.float32)

    def _physics(self, values: np.ndarray, nearest: int, curvature: np.ndarray) -> np.ndarray:
        derivatives = self._motion_derivatives(values)
        base = self._physics_base(values, nearest, derivatives)
        masked_action = np.zeros(1, dtype=np.float32)
        return np.concatenate((base, curvature.astype(np.float32), masked_action))

    def _motion_derivatives(self, values: np.ndarray) -> tuple[float, float]:
        time_ms, speed_mps = float(values[3]), float(values[16])
        frame_scale = (
            0.0
            if self._last_time_ms is None
            else min(1.0, 10.0 / max(time_ms - self._last_time_ms, 1.0))
        )
        acceleration = (speed_mps - self._last_speed_mps) * frame_scale
        jerk = acceleration - self._last_acceleration
        self._last_time_ms, self._last_speed_mps, self._last_acceleration = (
            time_ms,
            speed_mps,
            acceleration,
        )
        return acceleration, jerk

    def _physics_base(
        self, values: np.ndarray, nearest: int, derivatives: tuple[float, float]
    ) -> np.ndarray:
        acceleration, jerk = derivatives
        speed_mps = float(values[16])
        yaw = float(np.arctan2(values[10], values[12]))
        pitch = float(np.arcsin(np.clip(values[11], -1.0, 1.0)))
        progress = nearest / max(len(self._reward_center) - 1, 1)
        motion = np.array(
            [speed_mps * 3.6, acceleration, jerk, progress, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )
        return np.concatenate((motion, self._vehicle_features(values, (yaw, pitch))))

    @staticmethod
    def _vehicle_features(values: np.ndarray, orientation: tuple[float, float]) -> np.ndarray:
        yaw, pitch = orientation
        return np.array(
            [
                values[18] / 5.0,
                yaw,
                pitch,
                0.0,
                0.0,
                np.clip(values[19], 0.0, 1.0),
                np.clip(values[20], 0.0, 1.0),
                0.0,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _cumulative_distance(line: np.ndarray) -> np.ndarray:
        return np.concatenate(
            (np.zeros(1), np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
        )

    @staticmethod
    def _resolve_path(path: str | Path, base_dir: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else Path(base_dir) / candidate

    def _install_geometry(self, geometry: BoundaryGeometry) -> None:
        recorded = geometry.recorded_count
        self._reward_center = geometry.reward_center
        self._left = geometry.left[:recorded]
        self._center = geometry.center[:recorded]
        self._right = geometry.right[:recorded]
        self._distance = self._cumulative_distance(self._reward_center)
