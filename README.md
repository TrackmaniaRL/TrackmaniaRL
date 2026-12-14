[![Latest release](https://img.shields.io/github/v/release/TrackmaniaRL/TrackmaniaRL)](https://github.com/TrackmaniaRL/TrackmaniaRL/releases/latest)
[![PyPI version](https://img.shields.io/pypi/v/trackmaniarl)](https://pypi.org/project/TrackmaniaRL/)

![TrackmaniaRL logo](https://raw.githubusercontent.com/TrackmaniaRL/TrackmaniaRL/v1.5.0/docs/assets/trackmaniarl-logo.png)

TrackmaniaRL is a Python library for training reinforcement learning agents in
Trackmania 2020. You can start with recorded demonstrations or train online
using telemetry, map geometry and camera frames. Python and the CLI share
the same configuration.

Choose an encoder, temporal core and value head or actor-critic model. You
can replace the feature pipeline, replay sampler or learner independently.
Save a checkpoint to resume training, or evaluate a policy and inspect
individual attempts, finish rates and race times.

The Python package and game integration support Windows and desktop Linux. On Linux,
Trackmania runs through Proton and is not officially supported by Ubisoft Nadeo, so
the game setup is experimental. WSL is not a supported game host.
TrackmaniaRL 1.5.0 requires Python 3.12 and uses RunSpec 2.0 and checkpoint schema 2.0.
If you have a run in progress, read the [upgrade guide](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/upgrading-1.5.md)
before changing environments.

## Learn a task on CPU

With Python 3.12 and CPU PyTorch, install the draft wheel with
`pip install ./trackmaniarl-1.5.0-py3-none-any.whl`. After publication use
`pip install trackmaniarl==1.5.0`.

```python
from trackmaniarl import cpu_dqn, evaluate, fit, initial_policy, load_policy
from trackmaniarl.recipes.cpu import CueEnvironment

spec = cpu_dqn()
print(evaluate(initial_policy(spec), CueEnvironment()))
result = fit(spec, directory="first-run")
actor = load_policy(result.policy_path)
print(evaluate(actor, CueEnvironment()))
print(result.last_checkpoint)
```

The DQN learns to select the lit cue. With the default seed it scores 24 out
of 24 after 192 transitions. The [Python quickstart](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/python-quickstart.md)
shows how to change the reward, replace an encoder, resume and predict. No game,
map assets, GPU or tracking account are required.

For multiple computers, [connect actors to an asynchronous learner](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/distributed-setup.md).
PPO runs locally. Optional extras include `vision`, `wandb` and `distributed`.
See [PyTorch installation](https://pytorch.org/get-started/locally/) and
[performance guidance](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/performance.md).

| Example | What it demonstrates |
| --- | --- |
| [Game-free training](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/examples/game_free.py) | Custom environment and reward, replay, updates and checkpoints |
| [Train a configuration](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/examples/train.py) | Python API, resource cleanup and checkpoint resume |
| [Custom model](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/examples/custom_model.py) | Your own encoder in a bundled value model |
| [Own-map configuration](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/examples/own-map.yaml) | Connect the components to Trackmania |

## Train in Trackmania

Install [uv](https://docs.astral.sh/uv/), then create a separate project for
your maps, models, configurations and training data. On Windows, `uv sync` may
install or repair the system-wide ViGEmBus driver. Read the
[game setup guide](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/quickstart.md)
before running it. On Windows add `--control keyboard` to `init` to omit the
gamepad dependency. Use `--device cpu` for a CPU-only project.

```bash
trackmaniarl init my-agent --template trackmania
cd my-agent
uv sync
```

Follow the [game quickstart](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/quickstart.md)
to install Openplanet, connect the game, build map geometry and run training and
evaluation. For the [graph QR-DQN and IQN profiles](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/graph-recipes.md),
start with `run-graph-qr-v1.yaml`. The [support matrix](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/docs/support-status.md)
covers eight supported learners, including base SD-SAC. The campaign operator
reports REDQ finishes. REDQ remains experimental pending independent evaluation.

For the separately qualified Linux native backend, see the
[native headless environment and QR reference profile](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/headless-full-qr.md).
It requires caller-supplied native assets and source references and runs without
the Windows game client. See the guide for its strict clock and map limits.

## Neural inference in motion

![Full drive alongside road, car and context branches, residual blocks, action values and changing steering and pedal controls](https://raw.githubusercontent.com/TrackmaniaRL/TrackmaniaRL/v1.5.0/docs/assets/trackmaniarl-neural-flow.gif)

This animation shows one evaluation lap from the contributor's strongest checkpoint
for this map. The contributor reports approximately 12 wall-clock hours of
training; capturing and rendering the film did not update its weights. The panel follows map-relative
road geometry, a 60-value car/physics vector and 29 engineered driving-context
values through the model to its action scores and controls. The colours show real
tensor values, not feature attribution; individual cells do not explain the
model's decisions. The lap uses a map-specific `neighbors` action
filter, so it is not an unassisted-policy benchmark or evidence of generalization.
See [the model and recording explanation](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/docs/activation-film.md)
for provenance and the five-attempt film series, or the [GIF reproduction guide](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/docs/neural-flow-media.md).

## Documentation

The [documentation index](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/README.md) includes the full list of guides.

| Goal | Starting points |
| --- | --- |
| Learn by doing | [Python quickstart](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/python-quickstart.md) · [Game quickstart](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/quickstart.md) · [Examples](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/examples/README.md) |
| Complete a task | [Vision and PPO](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/vision.md) · [Imitation learning](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/imitation-learning.md) · [Troubleshooting](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/docs/troubleshooting.md) |
| Look up details | [Configuration](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/configuration.md) · [Algorithms](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/algorithms.md) · [Public API](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/public-api.md) · [SDK guide](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/sdk.md) · [Observability](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/observability.md) |
| Understand how it works | [Library architecture](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/docs/library-architecture.md) · [Runtime architecture](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/architecture.md) |

## Development and research

```powershell
uv sync --group dev
uv run ruff format --check .
uv run ruff check .
uv run mypy --strict trackmaniarl
uv run pytest
uv build
uv run python scripts/check_distribution.py
```

See [contributing](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/CONTRIBUTING.md)
and the [development guide](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/development.md)
for the full checks. The [repository layout](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/docs/repository-layout.md)
separates the published package, examples, tests and local experiment data.

TrackmaniaRL is released under the [MIT license](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/LICENSE). It originated from TMRL.
Attribution is in [NOTICE](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/NOTICE). It is not affiliated with Ubisoft or Nadeo.
