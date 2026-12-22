[![TrackmaniaRL. Reinforcement learning for Trackmania 2020.](https://cdn.jsdelivr.net/gh/TrackmaniaRL/TrackmaniaRL@54102db46c1fa022f447a2e2da87acf7d327f26c/docs/assets/trackmaniarl-cover.jpg)](https://trackmaniarl-portfolio-v7.kubston20004.chatgpt.site/)

[Watch the replay](https://trackmaniarl-portfolio-v7.kubston20004.chatgpt.site/#demo) · [Python quickstart](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/python-quickstart.md) · [Game setup](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/quickstart.md) · [Documentation](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/README.md) · [PyPI](https://pypi.org/project/TrackmaniaRL/)

**TrackmaniaRL** is a Python library for training and evaluating reinforcement learning agents in Trackmania 2020. Train from recorded laps or let an agent learn by driving. Swap the learner, keep the same map and compare every attempt.

## Nine drivers on one track

On TMRL-TEST, the fastest IQN lap took **33.87 s**, beating the author's personal best of **35.20 s** by **1.33 s**. Four drivers beat the human time on all 30 attempts.

[Compare the 270 attempts](https://trackmaniarl-portfolio-v7.kubston20004.chatgpt.site/#results) · [Explore training curves](https://trackmaniarl-portfolio-v7.kubston20004.chatgpt.site/#training)

These results cover one training seed per algorithm on one map, using earlier revisions of the library.

## Train your first agent on CPU

Start in a fresh **Python 3.12** environment with [CPU PyTorch](https://pytorch.org/get-started/locally/). This example runs without the game, map files or a GPU.

```bash
python -m pip install trackmaniarl==1.5.0
```

The agent learns to pick the lit position out of three. Compare the same network before training and after loading the saved policy.

```python
from trackmaniarl import cpu_dqn, evaluate, fit, initial_policy, load_policy
from trackmaniarl.recipes.cpu import CueEnvironment

spec = cpu_dqn()
print(evaluate(initial_policy(spec), CueEnvironment()))

run = fit(spec, directory="first-run")
agent = load_policy(run.policy_path)
print(evaluate(agent, CueEnvironment()))
```

With the default seed the trained agent scores **24/24 after 192 transitions**. [Change the reward](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/python-quickstart.md), [replace the encoder](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/examples/custom_model.py) or [resume from a checkpoint](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/examples/game_free.py).

## From road geometry to steering

[![QR-DQN turns left while the road points, steering, throttle and brake update alongside the replay.](https://cdn.jsdelivr.net/gh/TrackmaniaRL/TrackmaniaRL@54102db46c1fa022f447a2e2da87acf7d327f26c/docs/assets/trackmaniarl-corner.gif)](https://trackmaniarl-portfolio-v7.kubston20004.chatgpt.site/#driver)

Watch the first left turn at **⅔ speed**. QR-DQN reads 44 points on each of three road lines and scores 78 moves every 50 ms. At full left lock, it briefly applies throttle and brake together.

[Inspect the 78 action scores](https://trackmaniarl-portfolio-v7.kubston20004.chatgpt.site/#driver) · [Model architecture](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/architecture.md#composed-value-model)

## Drive in Trackmania 2020

Install [uv](https://docs.astral.sh/uv/) and follow the [game setup guide](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/quickstart.md) for Openplanet, map boundaries and your first run.

On Windows, `uv sync` may install or repair the system-wide ViGEmBus driver. Add `--control keyboard` to the first command to skip that dependency. For CPU training, add `--device cpu`.

```bash
trackmaniarl init my-agent --template trackmania
cd my-agent
uv sync
```

Desktop Linux game support through Proton is experimental. WSL cannot host the game. The [Linux headless backend](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/headless-full-qr.md) requires separate native assets.

## Choose a workflow

| Goal | Guides |
| --- | --- |
| Train on your map | [Map configuration](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/examples/own-map.yaml) · [QR-DQN and IQN](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/graph-recipes.md) |
| Learn from recordings | [Imitation learning](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/imitation-learning.md) · [Camera observations](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/vision.md) |
| Change the learner | [Algorithms](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/algorithms.md) · [Public API](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/public-api.md) · [Configuration](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/configuration.md) |
| Scale a run | [Distributed actors](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/distributed-setup.md) · [Performance](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/performance.md) |
| Check compatibility | [Support matrix](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/docs/support-status.md) · [Troubleshooting](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/docs/troubleshooting.md) |

[Examples](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/examples/README.md) · [Development](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/readme/development.md) · [Contributing](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/CONTRIBUTING.md) · [Releases](https://github.com/TrackmaniaRL/TrackmaniaRL/releases/latest)

TrackmaniaRL grew out of TMRL and is distributed under the [MIT license](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/LICENSE). See [NOTICE](https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.0/NOTICE) for attribution. This project is independent of Ubisoft and Nadeo.
