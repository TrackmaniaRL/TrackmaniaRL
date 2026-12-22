"""Independent plugin, evaluation and checkpoint contracts for the public API."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import trackmaniarl as tm
from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.config.fingerprint import run_fingerprint
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.core.training.trainer import Trainer
from trackmaniarl.recipes.cpu import CueEnvironment


class ContextLearner:
    """A portable custom learner whose setup depends on the training horizon."""

    def setup(self, context: Mapping[str, Any]) -> None:
        self.limit = context["total_transitions"]
        self.updates = 0

    def update(self, batch: object) -> dict[str, float]:
        self.updates += 1
        return {"updates": float(self.updates)}

    def act(self, observation: Any, mode: PolicyMode = PolicyMode.ONLINE) -> int:
        return int((self.limit + self.updates) % 3)

    def policy(self) -> ContextLearner:
        return self

    def state_dict(self) -> dict[str, int]:
        return {"updates": self.updates}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.updates = state["updates"]

    export_state = state_dict
    load_state = load_state_dict


class DirectoryLearner(ContextLearner):
    def setup(self, context: Mapping[str, Any]) -> None:
        super().setup(context)
        self.directory = context["run_dir"]


def _plugin(name: str) -> tm.RunSpec:
    settings = tm.cpu_dqn().model_dump()
    settings["components"]["learner"] = {"class_path": f"{__name__}:{name}"}
    settings["components"]["model_factory"] = None
    settings["training"].update(total_transitions=14, batch_size=2)
    return tm.RunSpec.model_validate(settings)


def test_plugin_export_requires_portable_setup_context(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    with subtests.test(context="training horizon"):
        _assert_portable_plugin(tmp_path / "portable")
    with subtests.test(context="training directory"):
        _assert_nonportable_plugin(tmp_path / "nonportable")


def _assert_portable_plugin(tmp_path: Path) -> None:
    spec = _plugin("ContextLearner")
    observation = np.eye(3)[0]
    assert tm.initial_policy(spec).predict(observation) == 2
    result = tm.fit(spec, directory=tmp_path)
    assert result.updates == 2
    assert result.policy_path
    assert result.last_checkpoint
    exported = tm.export_policy(
        spec, result.last_checkpoint, tmp_path / "plugin.pt", directory=tmp_path
    )
    for path in (result.policy_path, exported):
        config = TorchCheckpointCodec().load(path)["config"]
        assert config["learner_context"] == {"version": 1, "total_transitions": 14}
        assert "run_dir" not in config
        assert tm.load_policy(path).predict(observation) == 1


def _assert_nonportable_plugin(tmp_path: Path) -> None:
    with pytest.warns(RuntimeWarning, match="Skipping optional policy export.*run_dir"):
        other = tm.fit(_plugin("DirectoryLearner"), directory=tmp_path)
    assert other.last_checkpoint
    assert other.policy_path is None
    assert not list(other.run_dir.glob("policy-*.pt"))


@pytest.fixture(scope="module")
def cpu_run(tmp_path_factory: pytest.TempPathFactory) -> tm.FitResult:
    return tm.fit(tm.cpu_dqn(), directory=tmp_path_factory.mktemp("progress"))


class _TruncatedCue(CueEnvironment):
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, _, info = super().step(action)
        return obs, reward, False, terminated, info


def test_evaluation_distinguishes_endings(cpu_run: tm.FitResult, subtests: pytest.Subtests) -> None:
    assert cpu_run.policy_path
    for environment_type, limit, ending in (
        (CueEnvironment, 11, "capped"),
        (CueEnvironment, 12, "terminated"),
        (_TruncatedCue, 12, "truncated"),
    ):
        with subtests.test(ending=ending):
            actor = tm.load_policy(cpu_run.policy_path)
            result = tm.evaluate(actor, environment_type(), trials=2, max_steps=limit, details=True)
            for key in ("terminated", "truncated", "capped"):
                assert result[key] == (2 if key == ending else 0)
            assert result["trial/0/steps"] == result["trial/1/steps"] == limit
            assert result["trial/0/return"] == result["trial/1/return"] == 2 * limit
            assert result["score"] == 2 * limit
    with subtests.test(ending="terminated and truncated"):
        _assert_simultaneous_end_flags()


def _assert_simultaneous_end_flags() -> None:
    class BothEndings(CueEnvironment):
        def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
            observation, reward, _, _, info = super().step(action)
            return observation, reward, True, True, info

    actor = tm.initial_policy(_plugin("ContextLearner"))
    result = tm.evaluate(actor, BothEndings(), trials=1, max_steps=1, details=True)
    assert (result["terminated"], result["truncated"], result["capped"]) == (1, 1, 0)


def test_evaluation_rejects_invalid_arguments_before_opening_environment(
    subtests: pytest.Subtests,
) -> None:
    class Unavailable(CueEnvironment):
        def create(self, *, seed: int) -> CueEnvironment:
            pytest.fail("invalid arguments reached the environment factory")

    actor = tm.initial_policy(_plugin("ContextLearner"))
    with subtests.test(seed=1.5), pytest.raises(TypeError, match="integer"):
        tm.evaluate(actor, Unavailable(), seed=1.5)
    for trials, steps in ((True, 1), (1, False), (0, 1), (1, 0), (1.5, 1)):
        with (
            subtests.test(trials=trials, max_steps=steps),
            pytest.raises(ValueError, match="positive integers"),
        ):
            tm.evaluate(actor, Unavailable(), trials=trials, max_steps=steps)


def test_evaluation_releases_controls_and_closes_after_failure() -> None:
    events: list[str] = []

    class BrokenCue(CueEnvironment):
        def step(self, action: int) -> Any:
            raise RuntimeError("step failed")

        def release_controls(self) -> None:
            events.append("release")

        def close(self) -> None:
            events.append("close")

    with pytest.raises(RuntimeError, match="step failed"):
        tm.evaluate(tm.initial_policy(tm.cpu_dqn()), BrokenCue())
    assert events == ["release", "close"]


def test_resolution_validates_and_snapshots_mutable_inputs(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    with subtests.test(mutation="before resolution"):
        spec = tm.cpu_dqn()
        spec.components.learner.kwargs["learning_rate"] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            resolve_run(spec, base_dir=tmp_path / "before")
    with subtests.test(mutation="after resolution"):
        _assert_immutable_snapshot(tmp_path / "after")


def _assert_immutable_snapshot(tmp_path: Path) -> None:
    spec = tm.cpu_dqn()
    spec.components.learner.kwargs["seed"] = 17
    spec.metadata["nested"] = [{"name": "original"}]
    run = resolve_run(spec, base_dir=tmp_path)
    with closing(run.logger):
        before = run_fingerprint(run.spec, tmp_path)
        spec.components.learner.kwargs["learning_rate"] = 0.028
        spec.metadata["nested"][0]["name"] = "changed"
        assert run.spec.metadata["nested"] == [{"name": "original"}]
        assert run.learner_context()["seed"] == 17
        with pytest.raises(TypeError, match="read-only"):
            run.spec.components.learner.kwargs["learning_rate"] = 0.028
        with pytest.raises(TypeError, match="read-only"):
            run.spec.components.learner.kwargs["execution"].update(device="cuda")
        with pytest.raises(TypeError, match="read-only"):
            run.spec.metadata["nested"].append({"name": "changed"})
        assert run_fingerprint(run.spec, tmp_path) == before
        clone = run.spec.model_copy(deep=True)
        clone.components.learner.kwargs["learning_rate"] = 0.028
        assert run.spec.components.learner.kwargs["learning_rate"] == 0.01
        assert (
            run.spec.model_dump_json()
            == tm.RunSpec.model_validate_json(run.spec.model_dump_json()).model_dump_json()
        )


@pytest.fixture(scope="module")
def saved_progress(cpu_run: tm.FitResult) -> Mapping[str, Any]:
    assert cpu_run.last_checkpoint
    return TorchCheckpointCodec().load(cpu_run.last_checkpoint)


def test_rejected_counters_leave_training_untouched(
    tmp_path: Path, saved_progress: Mapping[str, Any], subtests: pytest.Subtests
) -> None:
    run = resolve_run(tm.cpu_dqn(), base_dir=tmp_path)
    with closing(run.logger):
        trainer = Trainer(run)
        before = trainer.training_run_id
        for key, bad in (
            ("transitions", 193),
            ("transitions", 1.0),
            ("updates", 900),
            ("updates", True),
            ("episodes", 193),
            ("episodes", -1),
            ("next_episode_index", 0),
            ("fractional_updates", float("inf")),
            ("fractional_updates", float("nan")),
            ("fractional_updates", -4),
            ("fractional_updates", True),
            ("fractional_updates", "1"),
        ):
            with subtests.test(counter=key, value=bad):
                counters = {**saved_progress["counters"], key: bad}
                with pytest.raises(ValueError, match="Training checkpoint"):
                    trainer._restore_checkpoint({**saved_progress, "counters": counters})
                assert (trainer.training_run_id, len(run.replay_store)) == (before, 0)


@pytest.fixture
def stale_progress(saved_progress: Mapping[str, Any]) -> dict[str, Any]:
    learner = saved_progress["learner"]
    previous = saved_progress["counters"]["updates"] - 1
    stale = {**learner, "training": {**learner["training"], "update_count": previous}}
    return {**saved_progress, "learner": stale}


def test_stale_learner_is_rejected_before_resume_export_or_benchmark(
    tmp_path: Path, stale_progress: dict[str, Any], subtests: pytest.Subtests
) -> None:
    error = r"learner training\.update_count"
    bad_path = tmp_path / "stale.pt"
    TorchCheckpointCodec().save(stale_progress, bad_path)
    with subtests.test(operation="resume"):
        run = resolve_run(tm.cpu_dqn(), base_dir=tmp_path / "resume")
        with closing(run.logger):
            trainer = Trainer(run)
            before = trainer.training_run_id
            with pytest.raises(ValueError, match=error):
                trainer._restore_checkpoint(stale_progress)
            assert (trainer.training_run_id, len(run.replay_store)) == (before, 0)

    with subtests.test(operation="export"):
        output = tmp_path / "invalid.pt"
        with pytest.raises(ValueError, match=error):
            tm.export_policy(tm.cpu_dqn(), bad_path, output, directory=tmp_path)
        assert not output.exists()

    with subtests.test(operation="benchmark"):
        from trackmaniarl.commands.evaluation import _load_checkpoint

        run = resolve_run(tm.cpu_dqn(), base_dir=tmp_path / "benchmark")
        with closing(run.logger), pytest.raises(ValueError, match=error):
            _load_checkpoint(run, bad_path)
