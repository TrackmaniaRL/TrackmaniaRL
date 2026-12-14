"""Record RGB frames and human controls at the configured decision interval."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from time import monotonic, time_ns
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.trackmania.environment.config import TrackmaniaEnvironmentConfig
from trackmaniarl.trackmania.imitation_learning.camera.config import require_canonical_actions
from trackmaniarl.trackmania.imitation_learning.camera.dataset import validate_lap
from trackmaniarl.trackmania.imitation_learning.camera.labels import LABEL_VERSION, window_label
from trackmaniarl.trackmania.openplanet_client.session import OpenPlanetSessionClient
from trackmaniarl.trackmania.openplanet_client.telemetry import (
    OpenPlanetClient,
    OpenPlanetClientConfig,
)
from trackmaniarl.trackmania.reward.points import RewardPoints
from trackmaniarl.trackmania.vision.driving import FRAME_HEIGHT, FRAME_WIDTH, resized_rgb_frame
from trackmaniarl.trackmania.vision.environment import (
    CaptureRegion,
    ScreenFrameSource,
    VisionEnvironmentFactory,
)


def recording_contract(config_path: Path) -> dict[str, Any]:
    contract, _ = _recording_setup(config_path)
    return contract


def _recording_setup(config_path: Path) -> tuple[dict[str, Any], TrackmaniaEnvironmentConfig]:
    spec = RunSpec.from_yaml(config_path)
    component = spec.components.environment
    if component is None:
        raise ValueError("driving recordings require a vision environment")
    factory = VisionEnvironmentFactory(**{"base_dir": config_path.parent, **component.kwargs})
    if factory.window_capture is not None or not factory.include_telemetry:
        raise ValueError("camera demonstrations require fixed capture with telemetry")
    if factory.include_command_history:
        raise ValueError("human demonstrations do not include issued commands")
    contract, _ = build_recording_contract(factory.config, factory.capture.model_dump())
    return contract, factory.config


def build_recording_contract(
    config: TrackmaniaEnvironmentConfig, capture: dict[str, Any]
) -> tuple[dict[str, Any], RewardPoints]:
    require_canonical_actions(config.compact_action_ids)
    if config.reward_points_path is None:
        raise ValueError("camera demonstrations require reward points")
    if config.decision_interval_ms is None:
        raise ValueError("driving demonstrations require decision_interval_ms")
    points = RewardPoints(config.reward_points_path, expected_map_uid=config.expected_map_uid)
    return {
        "format": "trackmaniarl-driving-demo-v2",
        "map_uid": points.map_uid,
        "reward_sha256": points.sha256,
        "interval_ms": config.decision_interval_ms,
        "capture": capture,
        "image_size": [FRAME_WIDTH, FRAME_HEIGHT],
        "alignment": "image_before_control_window",
    }, points


def record_demonstrations(config_path: Path, output: Path, count: int) -> None:
    """Capture complete human laps on the configured map and save one archive per lap."""
    if count < 1:
        raise ValueError("count must be positive")
    config_path = config_path.resolve()
    contract, config = _recording_setup(config_path)
    session = OpenPlanetSessionClient(config.host, config.session_port, timeout_s=config.timeout_s)
    session.verify_loaded_map(contract["map_uid"])
    output.mkdir(parents=True, exist_ok=True)
    client = OpenPlanetClient(OpenPlanetClientConfig(config.host, config.port, config.timeout_s))
    with (
        closing(client),
        closing(ScreenFrameSource(CaptureRegion.model_validate(contract["capture"]))) as source,
    ):
        index = 0
        while index < count:
            print(
                f"Lap {index + 1}/{count}: restart, then drive to the finish without respawns.",
                flush=True,
            )
            try:
                episode = _record_episode(client, source, float(contract["interval_ms"]))
            except ValueError as error:
                print(f"Discarded attempt: {error}. Restart for another attempt.", flush=True)
                continue
            session.verify_loaded_map(contract["map_uid"])
            path = output / f"lap-{time_ns()}.npz"
            stream = path.open("xb")
            try:
                with stream:
                    np.savez_compressed(
                        stream, **episode, metadata=json.dumps(contract, sort_keys=True)
                    )
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            print(f"Saved {path}: {len(episode['actions'])} decisions", flush=True)
            index += 1


def _record_episode(client: OpenPlanetClient, source: Any, interval_ms: float) -> dict[str, Any]:
    deadline = monotonic() + 600
    frame = client.read().values
    while bool(frame[2]) or not 0 < float(frame[3]) <= 500:
        if monotonic() > deadline:
            raise TimeoutError("restart the map within ten minutes")
        frame = client.read().values
    print("Recording active; drive to the finish.", flush=True)
    start_clock = monotonic()
    start_race_ms = float(frame[3])
    images, telemetry, actions, timestamps = [], [], [], []
    packets, coverage, offsets = [], [], [0]
    while monotonic() < deadline:
        state = frame.copy()
        started = float(state[3])
        rgb = _resize_rgb(source.capture())
        # Reject a growing capture backlog. This checks elapsed host time against
        # the race clock, without assuming that we can timestamp rendered pixels.
        elapsed_ms = (monotonic() - start_clock) * 1000
        if elapsed_ms >= started - start_race_ms + interval_ms:
            raise ValueError("capture fell behind the race clock; reduce capture size")
        # read() drains the socket, losing any controls queued during capture.
        # Keep every packet inside the label window, including short reversals.
        frame = client.read_next().values
        controls = [state[[3, 31, 32, 30]]]
        while float(frame[3]) < started + interval_ms and not bool(frame[2]):
            if monotonic() >= deadline:
                raise TimeoutError("telemetry race clock stopped during capture")
            if float(frame[3]) < started:
                raise ValueError("lap restarted; no partial demo was saved")
            controls.append(frame[[3, 31, 32, 30]])
            frame = client.read_next().values
        if bool(frame[2]):
            if float(frame[3]) <= started:
                raise ValueError("lap ended without a valid finish time")
            break
        if float(frame[3]) - started > interval_ms * 2:
            raise ValueError("capture/telemetry missed the decision cadence; reduce capture size")
        action, fraction = window_label(np.asarray(controls), interval_ms)
        packets.extend(controls)
        offsets.append(len(packets))
        coverage.append(fraction)
        # Keep the decision packet intact. Only the label uses later controls.
        images.append(rgb)
        telemetry.append(state)
        actions.append(action)
        timestamps.append(started)
    if not bool(frame[2]):
        raise ValueError("lap did not finish")
    validate_lap(np.asarray(timestamps), float(frame[3]) / 1000, interval_ms)
    return {
        "frames": np.stack(images),
        "label_estimator": LABEL_VERSION,
        "source_lap_id": uuid4().hex,
        "control_packets": np.stack(packets),
        "packet_offsets": np.asarray(offsets, dtype=np.int64),
        "coverage": np.asarray(coverage),
        "telemetry": np.stack(telemetry),
        "actions": np.asarray(actions, dtype=np.int64),
        "timestamps_ms": np.asarray(timestamps, dtype=np.float64),
        "finish_time_s": float(frame[3]) / 1000,
    }


def _resize_rgb(image: np.ndarray) -> np.ndarray:
    return resized_rgb_frame(image).to(torch.uint8).permute(1, 2, 0).numpy()
