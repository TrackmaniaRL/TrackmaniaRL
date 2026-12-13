from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

_PYPROJECT_TEMPLATE = (
    '[build-system]\nrequires = ["setuptools==84.1.0"]\n'
    'build-backend = "setuptools.build_meta"\n\n'
    '[project]\nname = "{name}"\nversion = "0.1.0"\n'
    'requires-python = ">=3.12,<3.13"\ndependencies = [{dependencies}]\n\n'
    '[dependency-groups]\ndev = ["mypy>=1.8", "poethepoet>=0.36", '
    '"pytest>=7.0", "ruff>=0.4"]\n\n'
    '[tool.setuptools.packages.find]\nwhere = ["src"]\n\n'
    '[tool.ruff]\ntarget-version = "py312"\nline-length = 100\n'
    'src = ["src", "tests"]\n\n'
    '[tool.ruff.lint]\nselect = ["E", "F", "I", "N", "W", "UP", "B", '
    '"ANN", "SIM", "RUF", "C4", "PT", "TID", "FBT001", "FBT002", "PLR0913"]\n'
    'ignore = ["ANN401", "N999", "N812"]\n'
    'extend-safe-fixes = ["RUF022"]\n\n'
    "[tool.ruff.lint.pylint]\nmax-args = 3\n\n[tool.poe.tasks]\n"
    'fmt = [{{ cmd = "ruff format ." }}, {{ cmd = "ruff check --fix ." }}]\n'
    'types = "mypy --strict src tests"\ntest = "pytest"\n'
)


def _trackmaniarl_requirement(extras: str) -> str:
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "pyproject.toml").is_file():
        return f"trackmaniarl{extras}"
    installed_version = version("trackmaniarl")
    release = installed_version.split(".", maxsplit=2)
    major = int(release[0])
    minor = int(release[1])
    return f"trackmaniarl{extras}>={installed_version},<{major}.{minor + 1}"


def _pyproject(  # noqa: PLR0913 - mirrors create_project
    name: str,
    *,
    template: str = "starter",
    device: str = "cpu",
    control: str = "gamepad",
) -> str:
    extras = "[trackmania,distributed]" if template == "trackmania" else ""
    requirement = _trackmaniarl_requirement(extras)
    dependencies = [f'"{requirement}"', '"torch>=2.13,!=2.14.*"']
    sources = _local_source()
    if template == "trackmania" and control == "gamepad":
        dependencies.append(
            "\"vgamepad>=0.1.0; sys_platform == 'win32' or sys_platform == 'linux'\""
        )
        sources += (
            'vgamepad = { git = "https://github.com/Palamabron/vgamepad", '
            'rev = "5f3435df3f8a0e658feb58b207d9137cdb5183cd" }\n'
        )
    sources += _torch_source(device)
    project = _PYPROJECT_TEMPLATE.format(name=name, dependencies=", ".join(dependencies))
    if template == "trackmania":
        project += _trackmania_poe_tasks()
    return project + f"\n[tool.uv.sources]\n{sources}{_torch_indexes()}"


def _trackmania_poe_tasks() -> str:
    command = "trackmaniarl track"
    return (
        f'record-left = "{command} record-boundary left assets/my-map-left.npy"\n'
        f'record-right = "{command} record-boundary right assets/my-map-right.npy"\n'
        f'build-geometry = "{command} build-geometry assets/my-map.geometry.npz '
        "--left assets/my-map-left.npy "
        "--right assets/my-map-right.npy "
        "--map-uid REPLACE_WITH_YOUR_MAP_UID --map-path maps/my-map.Map.Gbx" + '"\n'
    )


def _local_source() -> str:
    source_root = Path(__file__).resolve().parents[2]
    return (
        f'trackmaniarl = {{ path = "{source_root.as_posix()}", editable = true }}\n'
        if (source_root / "pyproject.toml").is_file()
        else ""
    )


def _torch_source(device: str) -> str:
    if device == "cpu":
        return 'torch = { index = "pytorch-cpu" }\n'
    if device != "cuda":
        raise ValueError("device must be cpu or cuda")
    return (
        'torch = [\n  { index = "pytorch-cuda", marker = "sys_platform == \'win32\' or '
        "sys_platform == 'linux'\" },\n"
        '  { index = "pytorch-cpu", marker = "sys_platform != \'win32\' and '
        "sys_platform != 'linux'\" },\n]\n"
    )


def _torch_indexes() -> str:
    return (
        "\n[[tool.uv.index]]\n"
        'name = "pytorch-cpu"\n'
        'url = "https://download.pytorch.org/whl/cpu"\n'
        "explicit = true\n"
        "\n[[tool.uv.index]]\n"
        'name = "pytorch-cuda"\n'
        'url = "https://download.pytorch.org/whl/cu132"\n'
        "explicit = true\n"
    )


_PROJECT_README = (
    "# TrackmaniaRL project\n\n{controls}```powershell\nuv sync\n"
    "uv run trackmaniarl validate run.yaml\nuv run pytest\n```\n"
)

_GAMEPAD_NOTICE = """## Virtual gamepad

**Before syncing on Windows**, review the pinned `vgamepad` dependency in
`pyproject.toml`. Its installer may install or repair the system-wide ViGEmBus
driver. For a driver-free Windows project, generate a fresh directory with
`trackmaniarl init my-keyboard-agent --template trackmania --control keyboard`.
Changing only the YAML leaves installer dependencies in place.

"""

_KEYBOARD_NOTICE = """## Windows keyboard

This project omits the virtual gamepad dependency and driver. Live keyboard
control requires Windows. Keep Trackmania focused and bind W/S/A/D for driving
and Delete for restart. Gas and brake are digital. Steering maps analog outputs
to left, neutral or right, so distinct actions can produce identical keystrokes.
Keyboard input has no rumble collision signal. Treat collision rates as unavailable.

The default gamepad project may install or repair the system-wide ViGEmBus
driver on Windows during dependency installation. Review its dependencies
before switching.

"""

_TRACKMANIA_README = """
## Live Trackmania setup

1. In Openplanet's Plugin Manager, install the signed
   [**TrackmaniaRL Connect**](https://openplanet.dev/plugin/sac_getdata) plugin
   version **2.4.0** on Openplanet 1.26.0 or newer.
   Enable **School Mode** for local play. This blocks online play and official times.
2. Replace every `REPLACE_WITH_YOUR_MAP_UID` value in `run.yaml`, record both
   boundaries, and rebuild geometry with the configured local `.Map.Gbx`.
3. Enter that map with a visible vehicle, then run:

```powershell
uv run trackmaniarl track check --config run.yaml
uv run trackmaniarl smoke run.yaml --transitions 100
```

## Reference graph profiles

After preparing geometry, start with `run-graph-qr-v1.yaml` or `run-graph-iqn-v1.yaml`.
Each uses uniform one-step replay. The general LiDAR example in `run.yaml` is separate.

## Telemetry and BC initialization

Use `run-q.yaml`, `run-qr.yaml`, `run-iqn.yaml` or `run-fqf.yaml` for a
33-field telemetry MLP with the corresponding value head. The four
off-policy actor-critic profiles and PPO also have telemetry versions.

All nine algorithms accept `train CONFIG --model-initialization-checkpoint
BC_POLICY` for compatible encoders. Match `run-bc-lidar.yaml` to `-lidar`,
`run-bc-vision.yaml` to `-vision` and `run-bc-lidar-vision.yaml` to
`-lidar-vision`. Use `bc-best-validation.pt` and a fresh run. The LiDAR
profiles mask current controls. Inspect `warm-start.json` before comparing
training results. Resume later from the RL checkpoint.

## Actor-critic configurations

`run-sac.yaml`, `run-redq.yaml` and `run-tqc.yaml` provide continuous telemetry
actor-critic models. REDQ remains under verification. `run-sd-sac.yaml` uses a
categorical actor with 78 actions. Configure your map and use that filename
for validation, training, resume and benchmarking. No custom model code is required.

The optional `run-sd-sac-comparison-v1.yaml` profile uses uniform replay,
a 0.8 nat target and a 0.01 backup entropy coefficient. It reconstructs
three experimental choices without claiming a historical score.

## Camera vision and PPO

Camera observations work with every RL family. Complete image configurations are
`run-q-vision.yaml`, `run-qr-vision.yaml`, `run-iqn-vision.yaml`,
`run-fqf-vision.yaml`, `run-sac-vision.yaml`, `run-redq-vision.yaml`,
`run-tqc-vision.yaml`, `run-sd-sac-vision.yaml` and `run-ppo-vision.yaml`.

Every RL algorithm also has `run-ALGORITHM-lidar.yaml` and
`run-ALGORITHM-lidar-vision.yaml`. The latter combines boundary lookahead and
telemetry with a camera CNN. Configure the geometry path and capture rectangle.
Both encoders receive gradients during training. `run-bc-lidar-vision.yaml` trains
paired BC from RGB/action archives with aligned 33-field telemetry rows.
Select one for validation, training, resume and benchmarking. Off-policy camera
templates use a 2048-transition replay buffer and batch size 32 to bound memory.

`run-bc-vision.yaml` uses supervised camera behavior cloning. Supply at least three
complete RGB/action archives from the `imitation_learning.vision_data` API, then
run `bc-train run-bc-vision.yaml --demo demonstrations/vision`. Resume with
`--resume artifacts/RUN/checkpoints/bc-latest.pt` and evaluate the selected
`bc-best-validation.pt` with `bc-benchmark`. Telemetry-only recordings lack RGB
frames and cannot train this model.

`run-ppo.yaml` selects supported local on-policy PPO with telemetry.
`run-ppo-vision.yaml` selects PPO with a CNN and four grayscale 84x84 camera frames.
Set map UIDs and paths in the configuration you use. For camera training, install
`uv add "trackmaniarl[trackmania,distributed,vision]"`, set the `capture` rectangle
to the visible game viewport, and keep that viewport unobstructed.

```powershell
uv run trackmaniarl validate run-ppo-vision.yaml
uv run trackmaniarl train run-ppo-vision.yaml
```

PPO runs locally and uses fresh fixed-length rollouts. Its total transition budget
must be divisible by `sequence_length`. Telemetry and geometry still supply rewards
and race termination when the policy uses vision. Camera capture and telemetry
are sampled sequentially, not from an atomic game-engine snapshot.

## Optional Weights & Biases logging

The generated run writes local JSONL logs only. To opt in to W&B, add the extra
and configure an additional logger explicitly:

```powershell
uv add "trackmaniarl[trackmania,distributed,wandb]"
```

```yaml
components:
  additional_loggers:
    - class_path: trackmaniarl.observability.trackers:WandbTracker
      kwargs: {project: my-trackmania-agent}
```

Set `WANDB_API_KEY` in your private environment. Never commit it.
"""


def _project_readme(template: str, control: str) -> str:
    if template == "starter":
        return _PROJECT_README.format(controls="")
    notice = _KEYBOARD_NOTICE if control == "keyboard" else _GAMEPAD_NOTICE
    return _PROJECT_README.format(controls=notice) + _TRACKMANIA_README


COMPONENTS = '''"""Replace the encoder without changing the learner or replay."""

import torch
from torch import nn


class StarterEncoder(nn.Module):
    output_dim = 16

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(3, self.output_dim)

    def forward(self, cues: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.layer(cues))
'''
