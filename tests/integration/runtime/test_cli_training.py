import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from trackmaniarl.cli import entrypoint
from trackmaniarl.commands.common import _resumed_attempt_spec
from trackmaniarl.commands.smoke import _smoke_training
from trackmaniarl.core.config.spec import RunSpec, TrainingSpec
from trackmaniarl.core.runtime.attempts import reserve_attempt


def _components(learner: str) -> dict[str, dict[str, str]]:
    return {
        "learner": {"class_path": learner},
        "replay_store": {"class_path": "trackmaniarl.core.replay:InMemoryReplayStore"},
        "sampler": {"class_path": "trackmaniarl.core.replay:UniformSampler"},
        "feature_pipeline": {
            "class_path": "trackmaniarl.core.runtime.components:IdentityFeaturePipeline"
        },
    }


def _run_spec(run_id: str, learner: str, artifacts_dir: str = "artifacts") -> RunSpec:
    return RunSpec.model_validate(
        {
            "api_version": "2.0",
            "run_id": run_id,
            "artifacts_dir": artifacts_dir,
            "components": _components(learner),
        }
    )


def test_smoke_training_reserves_transitions_for_a_learner_update() -> None:
    training = _smoke_training(TrainingSpec(batch_size=256, n_step=3), 100)

    assert training.batch_size == 49
    assert training.warmup_transitions == 51
    assert training.total_transitions > training.warmup_transitions
    assert training.checkpoint_interval_updates == 100


def test_resume_recovers_numbered_sibling_for_a_descriptive_run_id(tmp_path: Path) -> None:
    config = tmp_path / "project" / "run.yaml"
    spec = _run_spec(
        "trackmania-v102d-completion", "trackmaniarl.core.runtime.components:SmokeLearner"
    )
    run_dir = config.parent / "artifacts" / "trackmania-v102d-completion-1"
    checkpoint = _write_checkpoint(run_dir)
    _write_manifest(run_dir)

    resumed = _resumed_attempt_spec(
        config,
        spec,
        SimpleNamespace(checkpoint=checkpoint, resume=None, reset_replay=False),
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = list(pool.map(lambda _: reserve_attempt(spec, config.parent), range(2)))
    assert {attempt.run_id for attempt in attempts} == {spec.run_id, f"{spec.run_id}-2"}
    assert resumed.run_id == "trackmania-v102d-completion-1"
    assert resumed.components.learner.kwargs["model_initialization_checkpoint"] == "historic.pt"


def _write_checkpoint(run_dir: Path) -> Path:
    checkpoint = run_dir / "checkpoints" / "checkpoint.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    return checkpoint


def _write_manifest(run_dir: Path) -> None:
    manifest = {
        "config": {
            "components": {
                "learner": {"kwargs": {"model_initialization_checkpoint": "historic.pt"}}
            }
        }
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_offline_pretrain_accepts_repeatable_demos_and_model_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def capture(args: object) -> None:
        captured.update(vars(args))

    monkeypatch.setattr("trackmaniarl.commands.parser_training._offline_pretrain", capture)

    entrypoint(_offline_pretrain_args())

    assert captured["demo"] == [Path("elite"), Path("recovery.npz")]
    assert captured["model_initialization_checkpoint"] == Path("bc-best.pt")


def _offline_pretrain_args() -> list[str]:
    return [
        "offline-pretrain",
        "run.yaml",
        "--demo",
        "elite",
        "--demo",
        "recovery.npz",
        "--model-initialization-checkpoint",
        "bc-best.pt",
    ]
