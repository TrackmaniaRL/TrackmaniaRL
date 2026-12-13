"""Train a camera policy from recorded laps and export it to IQN."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from trackmaniarl.core.spec import RunSpec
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
    content = RunSpec.model_validate(settings).to_yaml()
    destination = config.with_stem(config.stem + "-bc")
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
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
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "prepare":
        print(prepare(args.config))
    elif args.command == "record":
        record_demonstrations(args.config, args.directory, args.count)
    elif args.command == "train":
        train_camera_policy(args.config, args.directory, steps=args.steps)
    else:
        export_iqn_checkpoint(
            args.config, args.checkpoint, preserve_exploration=args.preserve_exploration
        )


if __name__ == "__main__":
    main()
