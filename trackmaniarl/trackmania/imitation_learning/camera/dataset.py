"""Keep each lap separate and slice training windows on demand."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from trackmaniarl.trackmania.actions import BRAKE_TAP_ACTION_COUNT
from trackmaniarl.trackmania.imitation_learning.camera.labels import LABEL_VERSION, check_windows
from trackmaniarl.trackmania.openplanet_client.telemetry import DEFAULT_TELEMETRY_FIELD_COUNT
from trackmaniarl.trackmania.vision.driving import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    DrivingVisionFeaturePipeline,
)


@dataclass(frozen=True)
class DrivingEpisode:
    path: Path
    images: torch.Tensor
    vehicle: torch.Tensor
    actions: torch.Tensor
    source_lap: str
    estimator: str
    max_gap_ms: float = 0.0


def require_deployable_labels(episode: DrivingEpisode, allowed: torch.Tensor) -> None:
    excluded = torch.unique(episode.actions[~torch.isin(episode.actions, allowed)])
    if len(excluded):
        raise ValueError(
            f"{episode.path}: actions excluded by deployment mask: {excluded.tolist()}"
        )


def load_episodes(
    directory: Path, pipeline: DrivingVisionFeaturePipeline, contract: dict[str, Any]
) -> list[DrivingEpisode]:
    episodes = list(iter_episodes(sorted(directory.glob("*.npz")), pipeline, contract))
    if len(episodes) < 2:
        raise ValueError("record at least two distinct complete laps for an episode-level split")
    return episodes


def iter_episodes(
    paths: Iterable[Path], pipeline: DrivingVisionFeaturePipeline, contract: dict[str, Any]
) -> Iterator[DrivingEpisode]:
    """Apply identical label, source and effective-input checks for BC and replay."""
    estimator_kind: str | None = None
    seen_sources: set[str] = set()
    seen_inputs: set[str] = set()
    if pipeline.config.control_history != "measured":
        raise ValueError("human demonstrations require measured control history")
    for path in paths:
        data = load_recording(path, contract)
        frames, telemetry, actions = data["frames"], data["telemetry"], data["actions"]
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
        labels = torch.from_numpy(actions.astype(np.int64))
        digest = hashlib.sha256()
        # Relabeling the same lap must not let model inputs cross the split.
        # Archive digests in the dataset manifest still cover the labels.
        for tensor in (images, vehicle):
            digest.update(tensor.contiguous().numpy())
        effective = digest.hexdigest()
        source = str(data.get("source_lap_id", effective))
        estimator = str(data.get("label_estimator", "legacy-packet-mean-v1"))
        if source in seen_sources or effective in seen_inputs:
            raise ValueError(
                f"{path}: duplicate source lap or effective episode after preprocessing"
            )
        seen_sources.add(source)
        seen_inputs.add(effective)
        if estimator_kind is not None and estimator != estimator_kind:
            raise ValueError("separate recordings with different camera label estimators")
        estimator_kind = estimator
        yield DrivingEpisode(
            path,
            images,
            vehicle,
            labels,
            source,
            estimator,
            float(np.max(np.diff(data["timestamps_ms"].astype(np.float64)))),
        )


def load_recording(path: Path, contract: dict[str, Any]) -> dict[str, Any]:
    """Read each compressed column once and validate it for both BC and replay."""
    required = {"frames", "telemetry", "actions", "timestamps_ms", "finish_time_s"}
    with np.load(path, allow_pickle=False) as archive:
        timing = {
            "source_lap_id",
            "label_estimator",
            "control_packets",
            "packet_offsets",
            "coverage",
        }
        if "label_estimator" in archive.files:
            required.update(timing)
        if set(archive.files) != required | {"metadata"}:
            raise ValueError(f"{path}: expected a driving demonstration archive")
        if json.loads(str(archive["metadata"].item())) != contract:
            raise ValueError(f"{path}: recording contract differs from configured map/capture")
        data = {key: archive[key] for key in required}

    interval = float(contract["interval_ms"])
    _validate_recorded_frames(data)
    _validate_recording_clock(data, interval)
    if "label_estimator" in data:
        if data["label_estimator"].item() != LABEL_VERSION or not str(data["source_lap_id"].item()):
            raise ValueError("unknown label estimator or missing source lap")
        check_windows(data, interval)
    return data


def _validate_recorded_frames(data: dict[str, Any]) -> None:
    frames, telemetry = data["frames"], data["telemetry"]
    actions = data["actions"]
    if actions.ndim != 1 or actions.dtype.kind not in "iu":
        raise ValueError("demo action IDs must be a one-dimensional integer array")
    count = len(actions)
    if frames.dtype != np.uint8 or frames.shape != (count, FRAME_HEIGHT, FRAME_WIDTH, 3):
        raise ValueError("demo frames must be uint8 RGB (steps, 90, 160, 3)")
    if (
        telemetry.shape != (count, DEFAULT_TELEMETRY_FIELD_COUNT)
        or telemetry.dtype.kind not in "fiu"
        or not np.isfinite(telemetry).all()
    ):
        raise ValueError("demo telemetry must contain 33 finite fields per frame")
    if np.any(telemetry[:, 2]):
        raise ValueError("demo observations must precede the finish screen")
    if count < 2 or (actions < 0).any() or (actions >= BRAKE_TAP_ACTION_COUNT).any():
        raise ValueError("demo has too few frames or invalid action IDs")


def _validate_recording_clock(data: dict[str, Any], interval: float) -> None:
    times = data["timestamps_ms"]
    count = len(data["actions"])
    if times.shape != (count,) or times.dtype.kind not in "fiu" or not np.isfinite(times).all():
        raise ValueError("demo timestamps must be finite and strictly increasing")
    gaps = np.diff(times.astype(np.float64))
    if (gaps <= 0).any():
        raise ValueError("demo timestamps must be finite and strictly increasing")
    if (gaps < interval).any() or (gaps > interval * 2).any():
        raise ValueError("demo timestamps do not match the decision cadence")
    if (times < 0).any() or not np.array_equal(times, data["telemetry"][:, 3]):
        raise ValueError("demo telemetry and image timestamps must agree")
    if data["finish_time_s"].ndim or data["finish_time_s"].dtype.kind not in "fiu":
        raise ValueError("invalid camera finish time")
    finish = float(data["finish_time_s"].item())
    validate_lap(times, finish, interval)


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
        previous.append(episode.actions[end - 1] if end else torch.tensor(BRAKE_TAP_ACTION_COUNT))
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
