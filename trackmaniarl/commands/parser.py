from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import Any

from trackmaniarl._version import __version__
from trackmaniarl.commands.camera import register_camera_commands
from trackmaniarl.commands.parser_assets import register_asset_commands
from trackmaniarl.commands.parser_trackmania import register_trackmania_commands
from trackmaniarl.commands.parser_training import register_training_commands
from trackmaniarl.recipes import GRAPH_RECIPES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trackmaniarl", description="TrackmaniaRL project tooling"
    )
    parser.add_argument("--version", action="version", version=f"TrackmaniaRL {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    register_training_commands(commands)
    register_trackmania_commands(commands)
    register_asset_commands(commands)
    register_camera_commands(commands)
    recipe = commands.add_parser("recipe", help="copy a versioned reference configuration")
    recipe.add_argument("name", choices=("cpu-dqn-v1", *GRAPH_RECIPES))
    recipe.add_argument("output", type=Path)
    recipe.set_defaults(handler=_recipe)
    export = commands.add_parser("export-policy", help="export a trusted checkpoint for inference")
    export.add_argument("config", type=Path)
    export.add_argument("checkpoint", type=Path)
    export.add_argument("output", type=Path)
    export.set_defaults(handler=_export)
    inspect = commands.add_parser("checkpoints", help="list promoted and full snapshots separately")
    inspect.add_argument("directory", type=Path)
    inspect.set_defaults(handler=_checkpoints)
    return parser


def _recipe(args: argparse.Namespace) -> None:
    from trackmaniarl import cpu_dqn

    content = (
        cpu_dqn().to_yaml()
        if args.name == "cpu-dqn-v1"
        else files("trackmaniarl.recipes")
        .joinpath(GRAPH_RECIPES[args.name])
        .read_text(encoding="utf-8")
    )
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(content)


def _export(args: argparse.Namespace) -> None:
    from trackmaniarl import export_policy

    print(export_policy(args.config, args.checkpoint, args.output))


def _checkpoints(args: argparse.Namespace) -> None:
    from trackmaniarl import checkpoint_paths

    print(json.dumps(checkpoint_paths(args.directory), default=str, indent=2))


def entrypoint(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    handler = args.handler
    if not callable(handler):
        raise TypeError("parsed CLI handler must be callable")
    callable_handler = handler
    typed_handler: Callable[[argparse.Namespace], Any] = callable_handler
    typed_handler(args)
