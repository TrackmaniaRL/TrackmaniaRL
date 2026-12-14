"""Train a camera policy from recorded laps and export it to IQN."""

from __future__ import annotations

import argparse
from importlib.resources import files
from pathlib import Path

import yaml

from trackmaniarl.algorithms.common.execution import TorchExecutionConfig, resolve_torch_execution
from trackmaniarl.commands.parser_types import CommandParsers
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.trackmania.imitation_learning.camera.config import behavior_cloning_config
from trackmaniarl.trackmania.imitation_learning.camera.export import export_iqn_checkpoint
from trackmaniarl.trackmania.imitation_learning.camera.recording import (
    record_demonstrations,
    recording_contract,
)
from trackmaniarl.trackmania.imitation_learning.camera.training import train_camera_policy


def prepare(config: Path) -> Path:
    """Keep the original RL file and its relative paths intact."""
    recording_contract(config)
    settings = behavior_cloning_config(yaml.safe_load(config.read_text(encoding="utf-8")))
    spec = RunSpec.model_validate(settings)
    execution = spec.components.learner.kwargs["execution"]
    resolved = resolve_torch_execution(TorchExecutionConfig(**execution))
    print(f"BC device: {resolved.torch_device} ({resolved.precision})")
    content = spec.to_yaml()
    destination = config.with_stem(config.stem + "-bc")
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return destination


def register_camera_commands(parent: CommandParsers) -> None:
    parser = parent.add_parser("camera", help="experimental camera recording and BC")
    parser.set_defaults(handler=_camera)
    commands = parser.add_subparsers(dest="camera_command", required=True)
    init = commands.add_parser("init", help="copy an installed IQN recipe")
    init.add_argument("model", choices=("gru", "stack"))
    init.add_argument("config", type=Path)
    setup = commands.add_parser(
        "prepare", help="write a behavior cloning config beside the IQN file"
    )
    setup.add_argument("config", type=Path)
    record = commands.add_parser("record", help="record human demonstrations in the running game")
    record.add_argument("config", type=Path)
    record.add_argument("directory", type=Path)
    record.add_argument("--count", type=int, default=15)
    train = commands.add_parser("train", help="train the policy on recorded laps")
    train.add_argument("config", type=Path)
    train.add_argument("directory", type=Path)
    train.add_argument("--steps", type=int)
    export = commands.add_parser("export", help="initialize IQN from a trained policy")
    export.add_argument("config", type=Path)
    export.add_argument("checkpoint", type=Path)
    export.add_argument("--preserve-exploration", action="store_true")


def _camera(args: argparse.Namespace) -> None:
    print("Experimental camera workflow. Check capture alignment before driving.")
    if args.camera_command == "init":
        source = files("trackmaniarl.recipes").joinpath(f"camera-{args.model}-iqn.yaml")
        with args.config.open("x", encoding="utf-8") as destination:
            destination.write(source.read_text(encoding="utf-8"))
    elif args.camera_command == "prepare":
        print(prepare(args.config))
    elif args.camera_command == "record":
        record_demonstrations(args.config, args.directory, args.count)
    elif args.camera_command == "train":
        train_camera_policy(args.config, args.directory, steps=args.steps)
    else:
        export_iqn_checkpoint(
            args.config, args.checkpoint, preserve_exploration=args.preserve_exploration
        )
