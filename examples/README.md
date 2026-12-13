# Python examples

Install TrackmaniaRL into a Python 3.12 environment, then download the desired
script and run it from your own project. From a development checkout, use
`uv run python examples/SCRIPT.py` instead.

| Example | Run | Purpose |
| --- | --- | --- |
| [game_free.py](game_free.py) | `python game_free.py --output artifacts/example` | Train a DQN on 192 transitions, evaluate, reload and resume |
| [train.py](train.py) | `python train.py path/to/run.yaml` | Train using the public API; optional `--resume` for full checkpoints |
| [custom_model.py](custom_model.py) | `python custom_model.py` | Custom encoder composed with bundled model parts; CPU inference |
| [reward_audit.py](reward_audit.py) | `python reward_audit.py` | Compare reward terms on synthetic laps or a distributed event log |
| [nearest_neighbor_filter.py](nearest_neighbor_filter.py) | `python nearest_neighbor_filter.py` | Compare the same synthetic decision with and without reference filtering |
| [camera_behavior_cloning.py](camera_behavior_cloning.py) | `python camera_behavior_cloning.py --help` | Prepare, record, train and export a [camera policy](../readme/driving-workflows.md) |
| [camera-gru-iqn.yaml](camera-gru-iqn.yaml) | [Camera setup](../readme/driving-workflows.md) | Pair camera frames with telemetry and a recurrent IQN model |
| [camera-stack-iqn.yaml](camera-stack-iqn.yaml) | [Camera setup](../readme/driving-workflows.md) | Pair four consecutive frames with telemetry for IQN |
| [own-map.yaml](own-map.yaml) | Follow the game quickstart | Trackmania configuration requiring your map and geometry |

The first and third examples require no game, GPU or private assets.
The training wrapper requires the components named in its configuration to be
installed and any game/data prerequisites to be met.

Start with the [Python quickstart](../readme/python-quickstart.md), then read the
[SDK reference](../readme/sdk.md) or [game quickstart](../readme/quickstart.md).
Keep experimental configurations and generated outputs in your application
project; these examples are portable library usage, not historical benchmarks.
