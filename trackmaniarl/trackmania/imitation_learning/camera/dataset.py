"""Keep each lap separate and slice training windows on demand."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from trackmaniarl.trackmania.driving_vision import DrivingVisionFeaturePipeline


@dataclass(frozen=True)
class DrivingEpisode:
    path: Path
    images: torch.Tensor
    vehicle: torch.Tensor
    actions: torch.Tensor


def load_episodes(
    directory: Path, pipeline: DrivingVisionFeaturePipeline, contract: dict[str, Any]
) -> list[DrivingEpisode]:
    episodes = []
    seen: set[str] = set()
    if pipeline.config.control_history != "measured":
        raise ValueError("human demonstrations require measured control history")
    for path in sorted(directory.glob("*.npz")):
        data = load_recording(path, contract)
        frames, telemetry, actions = data["frames"], data["telemetry"], data["actions"]
        identity = hashlib.sha256(np.ascontiguousarray(frames))
        identity.update(np.ascontiguousarray(actions, dtype=np.int64))
        if identity.hexdigest() in seen:
            raise ValueError(f"{path}: duplicate episode would contaminate validation")
        seen.add(identity.hexdigest())
        pipeline.reset_episode()
        try:
            observations = [
                pipeline.transform_observation({"images": frame, "telemetry": state})
                for frame, state in zip(frames, telemetry, strict=True)
            ]
        finally:
            pipeline.reset_episode()
        images = torch.stack([item["images"] for item in observations])
        vehicle = torch.stack([item["vehicle"] for item in observations])
        episodes.append(
            DrivingEpisode(path, images, vehicle, torch.from_numpy(actions.astype(np.int64)))
        )
    if len(episodes) < 2:
        raise ValueError("record at least two distinct complete laps for an episode-level split")
    return episodes


def load_recording(path: Path, contract: dict[str, Any]) -> dict[str, Any]:
    """Read each compressed column once and validate it for both BC and replay."""
    required = {"frames", "telemetry", "actions", "timestamps_ms", "finish_time_s"}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != required | {"metadata"}:
            raise ValueError(f"{path}: expected a driving demonstration archive")
        if json.loads(str(archive["metadata"].item())) != contract:
            raise ValueError(f"{path}: recording contract differs from configured map/capture")
        data = {key: archive[key] for key in required}

    frames, telemetry = data["frames"], data["telemetry"]
    actions, times = data["actions"], data["timestamps_ms"]
    if actions.ndim != 1 or actions.dtype.kind not in "iu":
        raise ValueError("demo action IDs must be a one-dimensional integer array")
    count = len(actions)
    if frames.dtype != np.uint8 or frames.shape != (count, 90, 160, 3):
        raise ValueError("demo frames must be uint8 RGB (steps, 90, 160, 3)")
    if (
        telemetry.shape != (count, 33)
        or telemetry.dtype.kind not in "fiu"
        or not np.isfinite(telemetry).all()
    ):
        raise ValueError("demo telemetry must contain 33 finite fields per frame")
    if np.any(telemetry[:, 2]):
        raise ValueError("demo observations must precede the finish screen")
    if count < 2 or (actions < 0).any() or (actions >= 78).any():
        raise ValueError("demo has too few frames or invalid action IDs")
    if times.shape != (count,) or times.dtype.kind not in "fiu" or not np.isfinite(times).all():
        raise ValueError("demo timestamps must be finite and strictly increasing")
    gaps = np.diff(times.astype(np.float64))
    if (gaps <= 0).any():
        raise ValueError("demo timestamps must be finite and strictly increasing")
    interval = float(contract["interval_ms"])
    if (gaps < interval).any() or (gaps > interval * 2).any():
        raise ValueError("demo timestamps do not match the decision cadence")
    if (times < 0).any() or not np.array_equal(times, telemetry[:, 3]):
        raise ValueError("demo telemetry and image timestamps must agree")
    finish = float(data["finish_time_s"].item())
    validate_lap(times, finish, interval)
    return data


def validate_lap(times: np.ndarray, finish_s: float, interval_ms: float) -> None:
    if len(times) < 64 or not 0 < times[0] <= 500:
        raise ValueError(
            "a complete lap must start within 500 ms and include at least 64 decisions"
        )
    # The recorder drops the unfinished control window at the finish line.
    if not 0 < finish_s * 1000 - float(times[-1]) <= 4 * interval_ms:
        raise ValueError("demo must finish shortly after its last observation")


def sequence_batch(
    episodes: list[DrivingEpisode], endpoints: list[tuple[int, int]], length: int
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    images, vehicles, labels, previous, masks = [], [], [], [], []
    for episode_id, end in endpoints:
        episode = episodes[episode_id]
        positions = torch.arange(end - length + 1, end + 1)
        masks.append(positions >= 0)
        indices = positions.clamp_min(0)
        images.append(episode.images[indices])
        vehicles.append(episode.vehicle[indices])
        labels.append(episode.actions[end])
        previous.append(episode.actions[end - 1] if end else torch.tensor(78))
    return {
        "images": torch.stack(images),
        "vehicle": torch.stack(vehicles),
        "history_mask": torch.stack(masks),
        # Training diagnostics only; neither camera model feeds this label into its encoder.
        "expert_previous_action": torch.stack(previous),
    }, torch.stack(labels)


def sample_endpoints(
    episodes: list[DrivingEpisode], count: int, generator: np.random.Generator
) -> list[tuple[int, int]]:
    return [
        (index, int(generator.integers(len(episodes[index].actions))))
        for index in generator.integers(len(episodes), size=count)
    ]
