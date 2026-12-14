"""Independent plugin, evaluation and checkpoint contracts for the public API."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import trackmaniarl as tm
from trackmaniarl.core.builtins import TorchCheckpointCodec
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.fingerprint import run_fingerprint
from trackmaniarl.core.runtime import resolve_run
from trackmaniarl.core.training import Trainer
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


def test_plugin_policy_retains_training_horizon(tmp_path: Path) -> None:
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


def test_nonportable_plugin_warns_and_skips_export(tmp_path: Path) -> None:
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


@pytest.mark.parametrize(
    ("environment_type", "limit", "ending"),
    [
        (CueEnvironment, 11, "capped"),
        (CueEnvironment, 12, "terminated"),
        (_TruncatedCue, 12, "truncated"),
    ],
)
def test_evaluation_distinguishes_endings(  # noqa: PLR0913 - fixture and three case parameters
    cpu_run: tm.FitResult, environment_type: type[CueEnvironment], limit: int, ending: str
) -> None:
    assert cpu_run.policy_path
    actor = tm.load_policy(cpu_run.policy_path)
    result = tm.evaluate(actor, environment_type(), trials=2, max_steps=limit, details=True)
    for key in ("terminated", "truncated", "capped"):
        assert result[key] == (2 if key == ending else 0)
    assert result["trial/0/steps"] == result["trial/1/steps"] == limit
    assert result["trial/0/return"] == result["trial/1/return"] == 2 * limit
    assert result["score"] == 2 * limit


def test_evaluation_counts_simultaneous_end_flags_without_a_cap() -> None:
    class BothEndings(CueEnvironment):
        def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
            observation, reward, _, _, info = super().step(action)
            return observation, reward, True, True, info

    actor = tm.initial_policy(_plugin("ContextLearner"))
    result = tm.evaluate(actor, BothEndings(), trials=1, max_steps=1, details=True)
    assert (result["terminated"], result["truncated"], result["capped"]) == (1, 1, 0)


def test_invalid_seed_is_rejected_before_opening_environment() -> None:
    class Unavailable(CueEnvironment):
        def create(self, *, seed: int) -> CueEnvironment:
            pytest.fail("invalid seed reached the environment factory")

    actor = tm.initial_policy(_plugin("ContextLearner"))
    with pytest.raises(TypeError, match="integer"):
        tm.evaluate(actor, Unavailable(), seed=1.5)


def test_invalid_learner_seed_cannot_reserve_a_run(tmp_path: Path) -> None:
    spec = tm.cpu_dqn()
    spec.components.learner.kwargs["seed"] = True
    with pytest.raises(ValueError, match="learner seed"):
        tm.fit(spec, directory=tmp_path)
    assert not (tmp_path / spec.artifacts_dir).exists()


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


@pytest.mark.parametrize(("trials", "steps"), [(True, 1), (1, False), (0, 1), (1, 0), (1.5, 1)])
def test_evaluation_requires_integer_budgets(trials: Any, steps: Any) -> None:
    actor = tm.initial_policy(_plugin("ContextLearner"))
    with pytest.raises(ValueError, match="positive integers"):
        tm.evaluate(actor, CueEnvironment(), trials=trials, max_steps=steps)


def test_resolved_spec_is_an_immutable_snapshot(tmp_path: Path) -> None:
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


def test_resolution_rechecks_mutated_parameters(tmp_path: Path) -> None:
    spec = tm.cpu_dqn()
    spec.components.learner.kwargs["learning_rate"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        resolve_run(spec, base_dir=tmp_path)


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


def test_resume_rejects_stale_learner_before_mutation(
    tmp_path: Path, stale_progress: dict[str, Any]
) -> None:
    run = resolve_run(tm.cpu_dqn(), base_dir=tmp_path)
    with closing(run.logger):
        trainer = Trainer(run)
        before = trainer.training_run_id
        with pytest.raises(ValueError, match=r"learner training\.update_count"):
            trainer._restore_checkpoint(stale_progress)
        assert (trainer.training_run_id, len(run.replay_store)) == (before, 0)


def test_export_rejects_stale_learner_before_writing(
    tmp_path: Path, stale_progress: dict[str, Any]
) -> None:
    bad_path = tmp_path / "stale.pt"
    TorchCheckpointCodec().save(stale_progress, bad_path)
    output = tmp_path / "invalid.pt"
    with pytest.raises(ValueError, match=r"learner training\.update_count"):
        tm.export_policy(tm.cpu_dqn(), bad_path, output, directory=tmp_path)
    assert not output.exists()
