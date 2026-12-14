"""Time-weighted labels for measured human control packets."""

import numpy as np

from trackmaniarl.trackmania.actions import select_brake_tap_actions

LABEL_VERSION = "race-clock-zoh-v1"
_TABLE = np.asarray(select_brake_tap_actions(None)[1])
_ALLOWED = np.flatnonzero(_TABLE[:, 1] >= 0)


def window_label(packets: np.ndarray, interval_ms: float) -> tuple[int, float]:
    """Integrate [time, gas, brake, steer] over one half-open decision window."""
    if packets.ndim != 2 or packets.shape[1] != 4 or len(packets) == 0:
        raise ValueError("missing camera control packets")
    if (
        packets.dtype.kind not in "iuf"
        or not np.isfinite(interval_ms)
        or interval_ms <= 0
        or np.any(packets[:, 1:3] < 0)
        or np.any(np.abs(packets[:, 1:].astype(np.float64)) > 1)
    ):
        raise ValueError("invalid measured camera controls or decision interval")
    times = packets[:, 0].astype(np.float64)
    durations = np.diff(times, append=times[0] + interval_ms)
    if not np.isfinite(packets).all() or (durations < 0).any() or durations[-1] <= 0:
        raise ValueError("control timestamps must be ordered within the window")
    # A missing stream must not silently become a full window of constant input.
    # Limit support from any one packet to 80% of a decision for this diagnostic.
    coverage = float(np.minimum(durations, interval_ms * 0.8).sum() / interval_ms)
    if coverage < 0.95:
        raise ValueError("insufficient control time coverage for a camera label")
    controls = durations @ packets[:, 1:] / interval_ms
    distances = np.square(_TABLE[_ALLOWED] - controls).sum(axis=1)
    return int(_ALLOWED[np.argmin(distances)]), coverage


def check_windows(data: dict[str, np.ndarray], interval_ms: float) -> None:
    packets = data["control_packets"]
    offsets = data["packet_offsets"]
    coverage = data["coverage"]
    actions = data["actions"]
    if (
        offsets.shape != (len(actions) + 1,)
        or offsets.dtype.kind not in "iu"
        or offsets[0] != 0
        or offsets[-1] != len(packets)
        or np.any(offsets[1:] <= offsets[:-1])
        or coverage.shape != actions.shape
        or packets.shape != (len(packets), 4)
    ):
        raise ValueError("invalid camera control windows")
    for i, action in enumerate(actions):
        samples = packets[offsets[i] : offsets[i + 1]]
        if not np.array_equal(samples[0], data["telemetry"][i, [3, 31, 32, 30]]):
            raise ValueError("camera control window must start at the decision packet")
        expected, fraction = window_label(samples, interval_ms)
        if expected != action or not np.isclose(coverage[i], fraction):
            raise ValueError("camera label or coverage disagrees with control packets")
