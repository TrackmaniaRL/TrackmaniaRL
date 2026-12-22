from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path

from trackmaniarl.commands.common import _init, _inspect_config, _validate
from trackmaniarl.commands.distributed import _actor, _learner
from trackmaniarl.commands.parser_types import CommandParsers
from trackmaniarl.commands.recovery_finetune import _recovery_finetune
from trackmaniarl.commands.smoke import _smoke
from trackmaniarl.commands.training import _offline_pretrain, _train


class _DemonstrationRequirement(Enum):
    OPTIONAL = "optional"
    REQUIRED = "required"


def register_training_commands(commands: CommandParsers) -> None:
    _register_project_commands(commands)
    _register_train(commands)
    _register_offline_pretrain(commands)
    _register_recovery_finetune(commands)
    _register_resume(commands)
    _register_learner(commands)
    _register_actor(commands)
    _register_smoke(commands)


def _register_project_commands(commands: CommandParsers) -> None:
    init = commands.add_parser("init", help="create an installable local extension project")
    init.add_argument("directory")
    init.add_argument("--package", help="Python package name (defaults to directory name)")
    init.add_argument("--template", choices=("starter", "trackmania"), default="starter")
    init.add_argument("--device", choices=("cpu", "cuda"))
    init.add_argument(
        "--control",
        choices=("gamepad", "keyboard"),
        default="gamepad",
        help=(
            "Trackmania only. Default gamepad may install a driver. "
            "Keyboard is digital and Windows-only."
        ),
    )
    init.set_defaults(handler=_init)
    validate = commands.add_parser(
        "validate", help="resolve components and run a synthetic smoke update"
    )
    validate.add_argument("config", type=Path)
    validate.set_defaults(handler=_validate)
    inspect_config = commands.add_parser(
        "inspect-config", help="list configured component paths without importing them"
    )
    inspect_config.add_argument("config", type=Path)
    inspect_config.set_defaults(handler=_inspect_config)


def _add_demonstrations(
    parser: argparse.ArgumentParser, requirement: _DemonstrationRequirement
) -> None:
    required = requirement is _DemonstrationRequirement.REQUIRED
    parser.add_argument(
        "--demo",
        action="append",
        type=Path,
        required=required,
        default=None if required else [],
        help="demonstration .npz file or directory of .npz files (repeatable)",
    )


def _register_train(commands: CommandParsers) -> None:
    parser = commands.add_parser("train", help="train locally or with an actor and learner")
    parser.add_argument("config", type=Path)
    _add_stop_file(parser)
    _add_demonstrations(parser, _DemonstrationRequirement.OPTIONAL)
    parser.add_argument(
        "--model-initialization-checkpoint",
        type=Path,
        help="warm-start the configured learner model from this checkpoint",
    )
    parser.set_defaults(handler=_train)


def _register_offline_pretrain(commands: CommandParsers) -> None:
    parser = commands.add_parser(
        "offline-pretrain",
        help="run configured learner updates from demonstrations without starting TrackMania",
    )
    parser.add_argument("config", type=Path)
    _add_demonstrations(parser, _DemonstrationRequirement.REQUIRED)
    parser.add_argument(
        "--model-initialization-checkpoint",
        type=Path,
        help="warm-start the configured learner model from this checkpoint",
    )
    parser.set_defaults(handler=_offline_pretrain)


def _register_recovery_finetune(commands: CommandParsers) -> None:
    parser = commands.add_parser(
        "recovery-finetune",
        help="fine-tune only an incident-gated adapter from human recovery episodes",
    )
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "checkpoint", type=Path, help="source incident-gated graph policy checkpoint"
    )
    _add_recovery_finetune_options(parser)
    parser.set_defaults(handler=_recovery_finetune)


def _add_recovery_finetune_options(parser: argparse.ArgumentParser) -> None:
    _add_recovery_data_source(parser)
    _add_recovery_optimization_options(parser)
    _add_recovery_data_gate_options(parser)
    _add_recovery_selection_options(parser)
    parser.add_argument("--output", type=Path)


def _add_recovery_data_source(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--recovery",
        action="append",
        type=Path,
        required=True,
        help="human recovery .npz file or directory (repeatable)",
    )


def _add_recovery_optimization_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument("--minimum-gate", type=float, default=0.01)
    parser.add_argument("--log-interval", type=int, default=25)


def _add_recovery_data_gate_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--minimum-usable-episodes", type=int, default=24)
    parser.add_argument("--minimum-validation-episodes", type=int, default=6)
    parser.add_argument("--minimum-gated-samples", type=int, default=500)
    parser.add_argument("--minimum-samples-per-episode", type=int, default=15)
    parser.add_argument("--maximum-normalized-recovery-time", type=float, default=80.0)


def _add_recovery_selection_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--minimum-source-disagreement", type=float, default=0.05)
    parser.add_argument("--maximum-source-disagreement", type=float, default=0.20)


def _register_resume(commands: CommandParsers) -> None:
    parser = commands.add_parser("resume", help="resume training in the original runtime")
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    _add_stop_file(parser)
    parser.add_argument(
        "--reset-replay",
        action="store_true",
        help="restore learner state while starting with an empty replay and sampler",
    )
    _add_demonstrations(parser, _DemonstrationRequirement.OPTIONAL)
    parser.set_defaults(handler=_train)


def _add_stop_file(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--local",
        action="store_true",
        help="use the single-process Python trainer without gRPC",
    )
    parser.add_argument(
        "--stop-file",
        type=Path,
        help="stop training gracefully when this file is created (no Ctrl+C)",
    )


def _register_learner(commands: CommandParsers) -> None:
    parser = commands.add_parser("learner", help="run a distributed coordinator/learner")
    parser.add_argument("config", type=Path)
    parser.add_argument("--bind")
    parser.add_argument("--checkpoint", type=Path)
    _add_demonstrations(parser, _DemonstrationRequirement.OPTIONAL)
    parser.set_defaults(handler=_learner)


def _register_actor(commands: CommandParsers) -> None:
    parser = commands.add_parser("actor", help="run a remote continuous rollout actor")
    parser.add_argument("config", type=Path)
    parser.add_argument("--connect", required=True)
    parser.add_argument("--actor-id")
    parser.set_defaults(handler=_actor)


def _register_smoke(commands: CommandParsers) -> None:
    parser = commands.add_parser(
        "smoke", help="run a bounded local async TrackMania actor/learner release gate"
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--transitions", type=int, default=100)
    parser.set_defaults(handler=_smoke)
