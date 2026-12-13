"""Check test parity with a verified release archive in a clean Python process."""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path


def _pytest(root: Path, temp: Path, *args: str) -> str:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--color=no",
            "-o",
            f"cache_dir={temp.with_suffix('.cache')}",
            f"--basetemp={temp}",
            *args,
        ],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    if result.returncode:
        print(result.stdout)
        result.check_returncode()
    return result.stdout


def _collect(root: Path, temp: Path) -> Counter[str]:
    output = _pytest(root, temp, "--collect-only")
    nodes = Counter(line for line in output.splitlines() if "::" in line)
    if not nodes:
        raise RuntimeError(f"No test IDs collected from {root}")
    return nodes


def main(archive: Path) -> None:
    checkout = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        source = temp / "source"
        with tarfile.open(archive, "r:gz") as package:
            package.extractall(source, filter="data")
        (unpacked,) = source.iterdir()
        expected = _collect(checkout, temp / "checkout-tests")
        actual = _collect(unpacked, temp / "archive-tests")
        if expected != actual:
            raise RuntimeError(
                f"sdist test mismatch: missing {expected - actual}, extra {actual - expected}"
            )
        print(f"Checkout and sdist collected the same {actual.total()} tests")
        print(
            _pytest(
                unpacked,
                temp / "smoke-tests",
                "tests/docs/test_documentation_examples.py",
                "tests/unit/test_dependency_bounds.py",
                "tests/unit/test_release_distribution.py",
            )
        )


if __name__ == "__main__":
    (path,) = sys.argv[1:]
    main(Path(path))
