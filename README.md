[![TrackmaniaRL. Reinforcement learning for Trackmania 2020.](https://raw.githubusercontent.com/TrackmaniaRL/TrackmaniaRL/v1.5.2/docs/assets/trackmaniarl-cover.jpg)](https://trackmaniarl.github.io/TrackmaniaRL/)

[Watch the replay](https://trackmaniarl.github.io/TrackmaniaRL/#demo) · [Python quickstart](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/python-quickstart.md) · [Game setup](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/quickstart.md) · [Documentation](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/README.md) · [PyPI](https://pypi.org/project/TrackmaniaRL/)

**TrackmaniaRL** is a Python library for training and evaluating reinforcement learning agents in Trackmania 2020. Train a PyTorch model from recorded laps, let it learn by driving in the game or run a headless simulation with a separate native runtime.

**[Teaching an AI to race in Trackmania](https://trackmaniarl.github.io/TrackmaniaRL/)** is an interactive article about building the library. Watch the first complete lap, inspect the agent’s decisions during a replay and compare its racing line with mine.

## Nine agents, one circuit

I trained nine agents on TMRL-TEST. Together they collected **64.5 million transitions** in simulation. I then gave each agent 30 attempts in Trackmania 2020.

IQN set the fastest in-game lap at **33.87 s**, beating my personal best of **35.20 s** by **1.33 s**. IQN, QR-DQN, FQF* and Q each beat my time on all 30 attempts.

[Compare the 270 attempts](https://trackmaniarl.github.io/TrackmaniaRL/#results) · [Explore training curves](https://trackmaniarl.github.io/TrackmaniaRL/#training) · [Rescore 200 laps](https://trackmaniarl.github.io/TrackmaniaRL/#reward) · [Compare my line with QR-DQN’s](https://trackmaniarl.github.io/TrackmaniaRL/#paired)

I trained each agent with one seed on one map using earlier versions of the library. The results describe those nine saved drivers.

## Train your first agent on CPU

Start in a fresh **Python 3.12** environment with [CPU PyTorch](https://pytorch.org/get-started/locally/). This example runs without the game, map files or a GPU.

```bash
python -m pip install trackmaniarl==1.5.2
```

The agent learns to pick the lit position out of three. Run this example in a fresh directory to compare the untrained model with the saved policy.

```python
from trackmaniarl import cpu_dqn, evaluate, fit, initial_policy, load_policy
from trackmaniarl.recipes.cpu import CueEnvironment

spec = cpu_dqn()
print(evaluate(initial_policy(spec), CueEnvironment()))

run = fit(spec, directory="first-run")
agent = load_policy(run.policy_path)
print(evaluate(agent, CueEnvironment()))
```

With the default seed, the agent scores **24/24 after 192 transitions** and 180 updates. [Change the reward](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/python-quickstart.md), [replace the encoder](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/examples/custom_model.py) or [resume from a checkpoint](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/examples/game_free.py).

## From road geometry to steering

[![QR-DQN lap with road geometry and a virtual gamepad showing steering, braking and throttle.](https://raw.githubusercontent.com/TrackmaniaRL/TrackmaniaRL/v1.5.2/docs/assets/trackmaniarl-corner.gif)](https://trackmaniarl.github.io/TrackmaniaRL/#driver)

In this 34.228-second lap, QR-DQN scores 78 moves every 50 ms. At 3.50 s in the video, it steers fully left and presses both pedals. It keeps both pedals down for half a second. The virtual gamepad shows the recorded commands.

[Inspect the 78 action scores](https://trackmaniarl.github.io/TrackmaniaRL/#driver) · [Model architecture](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/architecture.md#composed-value-model)

## Drive in Trackmania 2020

Install [uv](https://docs.astral.sh/uv/) and follow the [game setup guide](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/quickstart.md) for Openplanet, map boundaries and your first run.

On Windows, `uv sync` may install or repair the system-wide ViGEmBus driver. Add `--control keyboard` to the first command to skip that dependency. For CPU training, add `--device cpu`.

```bash
trackmaniarl init my-agent --template trackmania
cd my-agent
uv sync
```

Desktop Linux game support through Proton is experimental. WSL cannot host the game. The [Linux headless backend](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/headless-full-qr.md) requires separate native assets.

## Choose a workflow

| Goal | Guides |
| --- | --- |
| Train on your map | [Map configuration](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/examples/own-map.yaml) · [QR-DQN and IQN](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/graph-recipes.md) |
| Learn from recordings | [Imitation learning](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/imitation-learning.md) · [Camera observations](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/vision.md) |
| Change the learner | [Algorithms](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/algorithms.md) · [Public API](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/public-api.md) · [Configuration](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/configuration.md) |
| Scale a run | [Distributed actors](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/distributed-setup.md) · [Performance](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/performance.md) |
| Check compatibility | [Support matrix](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/docs/support-status.md) · [Troubleshooting](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/docs/troubleshooting.md) |

[Examples](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/examples/README.md) · [Development](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/readme/development.md) · [Contributing](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/CONTRIBUTING.md) · [Releases](https://github.com/TrackmaniaRL/TrackmaniaRL/releases/latest)

TrackmaniaRL grew out of TMRL and is distributed under the [MIT license](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/LICENSE). See [NOTICE](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/NOTICE) for attribution. This project is independent of Ubisoft and Nadeo.
