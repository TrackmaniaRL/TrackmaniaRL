"""Command-line entrypoint for the current TrackmaniaRL project workflow."""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import re
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.attempts import checkpoint_attempt, reserve_attempt
from trackmaniarl.project.scaffold import create_project


def _configure_process_logging() -> None:
    """Send library INFO logs (progress, episodes, demos) to the console."""

    root = logging.getLogger()
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    logging.getLogger("trackmaniarl").setLevel(logging.INFO)


def _package_name(value: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_]", "_", value).strip("_").lower()
    if not name or name[0].isdigit():
        raise ValueError("Project package name must start with a letter or underscore")
    return name


def _init(args: argparse.Namespace) -> None:
    package = _package_name(args.package or Path(args.directory).name)
    control = getattr(args, "control", "gamepad")
    target = create_project(
        args.directory,
        package,
        template=args.template,
        device=getattr(args, "device", None),
        control=control,
    )
    print(f"Created {target}")
    if args.template == "trackmania" and control == "gamepad":
        print("On Windows, syncing dependencies may install or repair the ViGEmBus driver.")
        print("For driver-free keyboard control, generate a new project with --control keyboard.")
    print(f'Next: cd "{target}"')
    print("      uv sync")
    print("      uv run trackmaniarl validate run.yaml")


def _validate(args: argparse.Namespace) -> None:
    from trackmaniarl.core.runtime.validation import validate_run

    spec = RunSpec.from_yaml(args.config)
    metrics = validate_run(spec, base_dir=Path(args.config).parent)
    print(f"Validated {spec.run_id}: {metrics}")


def _iter_class_paths(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, Mapping):
        for key in sorted(value, key=str):
            child_path = f"{path}.{key}" if path else str(key)
            child = value[key]
            if key == "class_path":
                yield child_path, str(child)
            yield from _iter_class_paths(child, child_path)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _iter_class_paths(child, f"{path}[{index}]")


def _inspect_config(args: argparse.Namespace) -> None:
    spec = RunSpec.from_yaml(args.config)
    from trackmaniarl._version import __version__
    from trackmaniarl.core.checkpoints.schema import CHECKPOINT_SCHEMA_VERSION
    from trackmaniarl.trackmania.openplanet_client.session import PLUGIN_PROTOCOL_VERSION

    print(
        f"TrackmaniaRL {__version__}, RunSpec {spec.api_version}, "
        f"checkpoint {CHECKPOINT_SCHEMA_VERSION}, Connect protocol {PLUGIN_PROTOCOL_VERSION}"
    )
    components = sorted(_iter_class_paths(spec.model_dump(mode="python")))
    print(
        "run.yaml is trusted executable configuration: inspect-config is not a sandbox "
        "and does not import components."
    )
    for path, class_path in components:
        module = class_path.partition(":")[0]
        origin = (
            "first_party"
            if module == "trackmaniarl" or module.startswith("trackmaniarl.")
            else "external"
        )
        print(f"{path}\t{origin}\t{class_path}")
    print(f"Validated {spec.run_id}: {len(components)} component path(s)")


def _load_env_value(config: Path, name: str) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    dotenv = config.resolve().parent / ".env"
    if not dotenv.exists():
        return None
    for raw_line in dotenv.read_text(encoding="utf-8").splitlines():
        key, separator, raw_value = raw_line.partition("=")
        if separator and key.strip() == name:
            return raw_value.strip().strip("'\"") or None
    return None


def _required_token(config: Path) -> str:
    from trackmaniarl.distributed.protocol import require_distributed_token

    spec = RunSpec.from_yaml(config)
    token = _load_env_value(config, spec.distributed.token_env)
    if not token:
        raise ValueError(
            f"Set {spec.distributed.token_env} in the environment or {config.parent / '.env'}"
        )
    try:
        return require_distributed_token(token, name=spec.distributed.token_env)
    except ValueError as exc:
        raise ValueError(
            f"{exc}; "
            'generate a random token with `python -c "import secrets; '
            'print(secrets.token_urlsafe(32))"`'
        ) from exc


def _spawn_executable() -> str:
    virtual_env = os.environ.get("VIRTUAL_ENV")
    if not virtual_env:
        return sys.executable
    scripts_dir = "Scripts" if os.name == "nt" else "bin"
    executable_name = "python.exe" if os.name == "nt" else "python"
    candidate = Path(virtual_env) / scripts_dir / executable_name
    return str(candidate) if candidate.is_file() else sys.executable


def _spawn_context() -> multiprocessing.context.SpawnContext:
    """Start Windows children with the active virtual environment's interpreter."""

    multiprocessing.set_executable(_spawn_executable())
    return multiprocessing.get_context("spawn")


def _new_attempt_spec(config: Path, spec: RunSpec, args: argparse.Namespace) -> RunSpec:
    checkpoint = getattr(args, "checkpoint", None) or getattr(args, "resume", None)
    if checkpoint is not None and not getattr(args, "reset_replay", False):
        return spec
    attempt = reserve_attempt(spec, config.parent)
    if attempt.run_id != spec.run_id:
        print(
            f"Run ID {spec.run_id!r} already exists. Using {attempt.run_id!r} for this new attempt."
        )
    return attempt


def _resumed_attempt_spec(config: Path, spec: RunSpec, args: argparse.Namespace) -> RunSpec:
    checkpoint = getattr(args, "checkpoint", None) or getattr(args, "resume", None)
    if checkpoint is None or getattr(args, "reset_replay", False):
        return spec
    attempt = checkpoint_attempt(spec, config.parent, checkpoint)
    if attempt.run_id != spec.run_id:
        print(f"Resuming checkpoint run ID {attempt.run_id!r}.")
    return attempt
