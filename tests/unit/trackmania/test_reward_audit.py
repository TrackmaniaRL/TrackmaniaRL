"""Re-score the same completed laps without a game or learner."""

import json
import math
import sys
from pathlib import Path

import pytest

from examples.reward_audit import audit, main, synthetic_episodes
from trackmaniarl.core.runtime.logging import JsonlRunLogger
from trackmaniarl.distributed.actor.metrics import summarize_episode


def test_synthetic_audit_preserves_pair_denominator_and_exposes_scale(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["reward_audit.py"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == "synthetic"
    assert report["timed_finishes"] == 3
    assert report["dnf"] == 1
    baseline, half, removed = report["variants"]
    assert [row["pairs"] for row in report["variants"]] == [3, 3, 3]
    assert baseline["agreement"] == pytest.approx(2 / 3)
    assert half["agreement"] == removed["agreement"] == 1.0
    assert removed["mean_return"] == 87
    assert removed["max_return"] == 90
    assert removed["min_return"] == 84


def test_logged_episodes_keep_phases_separate_and_require_a_race_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    logger = JsonlRunLogger(tmp_path)
    try:
        for seconds, bonus in ((39, 3), (37, 1)):
            info = {
                "termination_reason": "finished",
                "race_time_ms": seconds * 1000,
                "reward_projected_speed": bonus,
                "policy_version": 1,
            }
            summary = summarize_episode(float(bonus), info, 1)
            logger.log("eval/episode", summary)
            logger.log("train/episode", summary)
            logger.log("eval/episode", {**summary, "finish_time_source": "wall_clock"})
        logger.log("train/update", {"loss": 1.0})
    finally:
        logger.close()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reward_audit.py",
            str(tmp_path / "events.jsonl"),
            "--term",
            "reward/projected_speed",
            "--factors",
            "0",
        ],
    )
    main()
    report = json.loads(capsys.readouterr().out)
    assert (report["timed_finishes"], report["excluded_clock"]) == (2, 2)
    baseline, removed = report["variants"]
    assert baseline["agreement"] == removed["agreement"] == 0
    assert removed["score_ties"] == 1


def test_equal_times_do_not_generate_pairs_or_fabricate_an_agreement() -> None:
    episode = next(synthetic_episodes())
    report = audit([episode, {**episode, "return": -2}])
    assert all(row["pairs"] == 0 and row["agreement"] is None for row in report["variants"])


def test_invalid_measurements_and_factors_cannot_bias_the_comparison(
    subtests: pytest.Subtests,
) -> None:
    episode = next(synthetic_episodes())
    for field, value in (
        ("return", math.nan),
        ("finish_time_s", 0),
        ("reward/projected_velocity", None),
        ("reward/projected_velocity", math.inf),
    ):
        with subtests.test(field=field, value=value), pytest.raises(ValueError, match="Expected"):
            audit([episode, {**episode, field: value}])
    for factor in (math.nan, math.inf, -1):
        with subtests.test(factor=factor), pytest.raises(ValueError, match="factors"):
            audit([episode], factors=[factor])
    with (
        subtests.test(measurements="unknown clock and failed attempts"),
        pytest.raises(ValueError, match="No completed laps"),
    ):
        audit([{"finished": 1, "finish_time_s": 33}, {"finished": 0}])
