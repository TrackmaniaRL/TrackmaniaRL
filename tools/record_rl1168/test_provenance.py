"""Regression tests for backend source and qualification bindings."""

import hashlib
import json
import sys

import pytest

from tools.record_rl1168.provenance import (
    _REQUIRED_SOURCES,
    load_verified_backend,
    verify_backend,
    verify_source_pins,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def manifest_context(tmp_path):
    source = (tmp_path / "backend").resolve()
    source.mkdir()
    contents = {
        "orientation": b"value = 7\n",
        "multi_goal": b"value = 8\n",
        "environment": b"from orientation import value\nclass FallEnvironment: pass\n",
    }
    entries = []
    for name, data in contents.items():
        path = source / (name + ".py")
        path.write_bytes(data)
        entries.append({"path": str(path), "sha256": digest(data)})
    manifest = (tmp_path / "manifest.json").resolve()
    manifest.write_text(json.dumps(entries), encoding="utf-8")
    plan = {
        "backend_config": {"source": str(source)},
        "backend_source_manifest": str(manifest),
        "backend_source_manifest_sha256": digest(manifest.read_bytes()),
    }
    return source, manifest, entries, plan


def test_backend_executes_verified_bytes_without_adding_source_to_path(
    manifest_context, monkeypatch
):
    source, _, _, plan = manifest_context
    verified = verify_backend(plan)
    (source / "orientation.py").write_text("raise AssertionError('changed')", encoding="utf-8")
    for name in ("orientation", "multi_goal", "environment"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    old_path = list(sys.path)
    try:
        cls = load_verified_backend(verified)
        assert cls.__name__ == "FallEnvironment"
        assert sys.modules["environment"].value == 7
        assert sys.path == old_path
    finally:
        for name in ("orientation", "multi_goal", "environment"):
            sys.modules.pop(name, None)


def test_backend_refuses_symlinked_module(manifest_context, tmp_path):
    source, _, _, plan = manifest_context
    original = source / "orientation.py"
    target = tmp_path / "replacement.py"
    target.write_bytes(original.read_bytes())
    original.unlink()
    try:
        original.symlink_to(target)
    except NotImplementedError:
        pytest.skip("this filesystem cannot create symbolic links")
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows symbolic links require Developer Mode or an elevated test account")
        raise
    with pytest.raises(ValueError, match="canonical regular file"):
        verify_backend(plan)


def test_all_prepared_sources_are_rechecked_after_qualification(tmp_path):
    for name in _REQUIRED_SOURCES:
        (tmp_path / name).write_text(f"# prepared {name}\n", encoding="utf-8")
    pins = {path.name: digest(path.read_bytes()) for path in tmp_path.glob("*.py")}
    verify_source_pins(pins, tmp_path)
    learner = tmp_path / "learner.py"
    original = learner.read_bytes()
    learner.write_bytes(b"# altered after qualification\n")
    with pytest.raises(ValueError, match=r"prepared source changed: learner\.py"):
        verify_source_pins(pins, tmp_path)
    learner.write_bytes(original)
    package = tmp_path / "injected"
    package.mkdir()
    (package / "__init__.py").write_text("pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="executable source set changed"):
        verify_source_pins(pins, tmp_path)
    with pytest.raises(ValueError, match="source pins are incomplete"):
        verify_source_pins({"model.py": pins["model.py"]}, tmp_path)
