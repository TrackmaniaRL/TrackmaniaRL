"""Plugin, evaluation and checkpoint cases shared by the public API tests."""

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


def assert_plugin_policy_roundtrip(directory: Path) -> None:
    spec = _plugin("ContextLearner")
    observation = np.eye(3)[0]
    assert tm.initial_policy(spec).predict(observation) == 2
    result = tm.fit(spec, directory=directory)
    assert result.updates == 2
    assert result.policy_path
    assert result.last_checkpoint
    exported = tm.export_policy(
        spec, result.last_checkpoint, directory / "plugin.pt", directory=directory
    )
    for path in (result.policy_path, exported):
        config = TorchCheckpointCodec().load(path)["config"]
        assert config["learner_context"] == {"version": 1, "total_transitions": 14}
        assert "run_dir" not in config
        assert tm.load_policy(path).predict(observation) == 1
    with pytest.warns(RuntimeWarning, match="Skipping optional policy export.*run_dir"):
        other = tm.fit(_plugin("DirectoryLearner"), directory=directory)
    assert other.last_checkpoint
    assert other.policy_path is None
    assert not list(other.run_dir.glob("policy-*.pt"))


class _TruncatedCue(CueEnvironment):
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, _, info = super().step(action)
        return obs, reward, False, terminated, info


def assert_score_endings(actor: tm.InferencePolicy) -> None:
    for environment, limit, ending in (
        (CueEnvironment(), 11, "capped"),
        (CueEnvironment(), 12, "terminated"),
        (_TruncatedCue(), 12, "truncated"),
    ):
        result = tm.evaluate(actor, environment, trials=2, max_steps=limit, details=True)
        for key in ("terminated", "truncated", "capped"):
            assert result[key] == (2 if key == ending else 0)
        assert result["trial/0/steps"] == result["trial/1/steps"] == limit
        assert result["trial/0/return"] == result["trial/1/return"] == 2 * limit
        assert result["score"] == 2 * limit


def assert_immutable_spec(directory: Path) -> None:
    spec = tm.cpu_dqn()
    spec.components.learner.kwargs["seed"] = 17
    spec.metadata["nested"] = [{"name": "original"}]
    run = resolve_run(spec, base_dir=directory)
    with closing(run.logger):
        before = run_fingerprint(run.spec, directory)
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
        assert run_fingerprint(run.spec, directory) == before
        clone = run.spec.model_copy(deep=True)
        clone.components.learner.kwargs["learning_rate"] = 0.028
        assert run.spec.components.learner.kwargs["learning_rate"] == 0.01
        assert (
            run.spec.model_dump_json()
            == tm.RunSpec.model_validate_json(run.spec.model_dump_json()).model_dump_json()
        )
    spec.components.learner.kwargs["learning_rate"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        resolve_run(spec, base_dir=directory)


def assert_counter_validation(directory: Path, checkpoint: Path) -> None:
    spec = tm.cpu_dqn()
    run = resolve_run(spec, base_dir=directory)
    codec = TorchCheckpointCodec()
    original = codec.load(checkpoint)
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
            counters = {**original["counters"], key: bad}
            with pytest.raises(ValueError, match="Training checkpoint"):
                trainer._restore_checkpoint({**original, "counters": counters})
            assert trainer.training_run_id == before
            assert len(run.replay_store) == 0
        learner = original["learner"]
        stale = {**learner, "training": {**learner["training"], "update_count": 179}}
        rejected = {**original, "learner": stale}
        with pytest.raises(ValueError, match=r"learner training\.update_count"):
            trainer._restore_checkpoint(rejected)
        assert trainer.training_run_id == before
        assert len(run.replay_store) == 0
        bad_path = directory / "stale.pt"
        codec.save(rejected, bad_path)
        output = directory / "invalid.pt"
        with pytest.raises(ValueError, match=r"learner training\.update_count"):
            tm.export_policy(spec, bad_path, output, directory=directory)
        assert not output.exists()
