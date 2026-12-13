"""Compare how often a faster completed lap earns more undiscounted reward."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import fmean
from typing import Any


@dataclass(frozen=True)
class Lap:
    seconds: float
    total: float
    term: float


def _number(row: Mapping[str, Any], key: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Expected a finite {key} in every timed finish")
    return float(value)


def _compare(laps: list[Lap], factor: float) -> dict[str, float | int | None]:
    if not math.isfinite(factor) or factor < 0:
        raise ValueError("Reward factors must be finite and nonnegative")
    scores = [lap.total + (factor - 1) * lap.term for lap in laps]
    if not all(map(math.isfinite, scores)):
        raise ValueError("Rescaled rewards overflowed")
    pairs = higher = tied = 0
    for i, j in combinations(range(len(laps)), 2):
        if laps[i].seconds == laps[j].seconds:
            continue
        pairs += 1
        higher += scores[i] > scores[j]
        tied += scores[i] == scores[j]
    return {
        "factor": factor,
        "mean_return": fmean(scores),
        "min_return": min(scores),
        "max_return": max(scores),
        "pairs": pairs,
        "faster_higher": higher,
        "score_ties": tied,
        "agreement": higher / pairs if pairs else None,
    }


def audit(
    episodes: Iterable[Mapping[str, Any]],
    term: str = "reward/projected_velocity",
    factors: Iterable[float] = (0.5, 0.0),
) -> dict[str, Any]:
    """Reweight one additive component on the same set of race-clock finishes."""
    if not term.startswith("reward/"):
        raise ValueError("Choose a logged reward/ component")
    laps = []
    dnf = excluded_clock = 0
    for episode in episodes:
        if episode.get("finished") not in (0, 1):
            raise ValueError("Expected distributed episode summaries with a finished flag")
        if not episode["finished"]:
            dnf += 1
            continue
        if episode.get("finish_time_source") != "race_clock":
            excluded_clock += 1
            continue
        seconds = _number(episode, "finish_time_s")
        if seconds <= 0:
            raise ValueError("Expected a positive race-clock finish time")
        laps.append(Lap(seconds, _number(episode, "return"), _number(episode, term)))
    if not laps:
        raise ValueError("No completed laps with race-clock times in the selected episodes")
    laps.sort(key=lambda lap: lap.seconds)
    return {
        "term": term,
        "timed_finishes": len(laps),
        "dnf": dnf,
        "excluded_clock": excluded_clock,
        "variants": [_compare(laps, factor) for factor in dict.fromkeys((1.0, *factors))],
    }


def read_episodes(path: Path, event: str) -> Iterator[Mapping[str, Any]]:
    """Read one phase of a distributed run from the local JSONL logger."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["event"] == event:
                yield record["payload"]


def synthetic_episodes() -> Iterator[Mapping[str, Any]]:
    """Three finishes and one failed attempt with made-up rewards."""
    for seconds, velocity in ((35, 10), (36, 15), (37, 12)):
        yield {
            "finished": 1,
            "finish_time_source": "race_clock",
            "finish_time_s": seconds,
            "reward/terminal": 195,
            "reward/time": -3 * seconds,
            "reward/projected_velocity": velocity,
            "return": 195 - 3 * seconds + velocity,
        }
    yield {"finished": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path, nargs="?", help="Distributed events.jsonl")
    parser.add_argument(
        "--event", choices=("eval/episode", "train/episode"), default="eval/episode"
    )
    parser.add_argument("--term", default="reward/projected_velocity")
    parser.add_argument("--factors", type=float, nargs="+", default=[0.5, 0.0])
    args = parser.parse_args()
    episodes = read_episodes(args.events, args.event) if args.events else synthetic_episodes()
    try:
        report = audit(episodes, args.term, args.factors)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    report["source"] = args.event if args.events else "synthetic"
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
