"""Offline checks for runnable documentation and generated projects."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.docs.test_documentation_examples import ROOT
from trackmaniarl.project.scaffold import create_project


def _python_block(markdown: str, symbol: str) -> str:
    blocks = re.findall(r"^```python\s*\n(.*?)^```\s*$", markdown, re.MULTILINE | re.DOTALL)
    selected = [block for block in blocks if symbol in block]
    assert len(selected) == 1, (
        f"expected one Python block containing {symbol!r}, got {len(selected)}"
    )
    return selected[0]


def _run_python(code: str, cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT), str(cwd / "src"), environment.get("PYTHONPATH")))
    )
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=cwd,
        env=environment,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )


def test_python_quickstart_trains_generated_starter_project(tmp_path: Path) -> None:
    project = create_project(tmp_path / "agent", "agent", template="starter")
    markdown = (ROOT / "readme/python-quickstart.md").read_text(encoding="utf-8")
    result = _run_python(_python_block(markdown, 'fit("run.yaml")'), project)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Training finished: transitions=192" in result.stdout
    assert list((project / "artifacts" / "starter").rglob("*.pt"))


def test_documented_feature_pipeline_handles_synthetic_transition(tmp_path: Path) -> None:
    markdown = (ROOT / "readme/sdk.md").read_text(encoding="utf-8")
    code = (
        _python_block(markdown, "class SpeedFeaturePipeline:")
        + """
pipeline = SpeedFeaturePipeline()
transition = Transition(
    pipeline.transform_observation({'speed': 3.0}), 2, 1.0,
    pipeline.transform_observation({'speed': 4.0}), False, True,
)
batch = pipeline.collate([transition])
np.testing.assert_array_equal(batch['observations'], [[3.0]])
np.testing.assert_array_equal(batch['next_observations'], [[4.0]])
assert batch['actions'].tolist() == [2]
assert batch['rewards'].tolist() == [1.0]
assert batch['terminated'].tolist() == [False]
assert batch['truncated'].tolist() == [True]
assert batch['_trackmaniarl_batch_collated'] is True

from trackmaniarl.core.data import BatchRequest
from trackmaniarl.core.replay import InMemoryReplayStore, SequenceSampler
store = InMemoryReplayStore(capacity=8)
for step in range(4):
    current = pipeline.transform_observation({'speed': float(step)})
    next_obs = pipeline.transform_observation({'speed': float(step + 1)})
    store.append(Transition(current, 2, 1.0, next_obs, step == 3, False,
                            episode_id='episode', step=step))
sample = SequenceSampler(pipeline, sequence_length=2, seed=2).sample(
    store, BatchRequest(batch_size=1, sequence_length=2)
)
np.testing.assert_array_equal(sample.next_observations, sample.observations + 1)
"""
    )
    result = _run_python(code, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_documented_standalone_examples_run_without_game(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    code = (
        "import runpy, sys; sys.argv = sys.argv[1:]; "
        "runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    with subtests.test(example="game_free.py"):
        artifacts = tmp_path / "artifacts"
        script = ROOT / "examples" / "game_free.py"
        result = _run_python(code, tmp_path, str(script), "--output", str(artifacts))
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Training finished: transitions=192, updates=180, episodes=16" in result.stdout
        assert list((artifacts / "artifacts" / "cpu-dqn-v1").rglob("*.pt"))

    with subtests.test(example="custom_model.py"):
        workdir = tmp_path / "custom"
        workdir.mkdir()
        result = _run_python(code, workdir, str(ROOT / "examples" / "custom_model.py"))
        assert result.returncode == 0, result.stdout + result.stderr
        assert "(2, 3)" in result.stdout
