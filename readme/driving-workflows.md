# Camera policies and policy evaluation

Use recorded laps to train a camera policy, then export its weights to start
a new IQN run. The examples below use synthetic data for testing. We haven't
measured lap times or capture performance in the game.

## Compare a policy with and without a nearest-neighbor filter

From the repository root, run `python -m examples.nearest_neighbor_filter`.
The example scores the same three actions twice. Without the filter the policy
chooses action 2. Its two nearest references contain only actions 0 and 1, so
the filter picks action 1. The log shows both choices, the difference in Q
values and the reason for the decision.

`trackmaniarl.policies.NearestNeighborActionFilter` copies the reference
features and actions when you create it. Set `neighbors` and
`max_squared_distance` for the scale of your features. Only the closest
neighbor has to pass the distance check. If it does, all k neighbors vote.
The filter leaves scores unchanged if the closest neighbor is too far away
or the policy mask rules out every action the neighbors support.

Use the filter only during evaluation. It rejects training requests. Before
you start, fix the reference data, feature scales, map and rules for when the
filter applies. The [TMRL test track benchmark](../benchmarks/tmrl_test_track/neighbors.py) uses
complete laps from one map.

## Train a camera policy from recorded laps

Install the `vision` extra and follow the [vision setup](vision.md) to make
the game window visible. Copy one of the example configurations to `run.yaml`.
Both models pair a 160 × 90 image with 23 vehicle features and reconstruct
history when sampling.

- The [GRU](../examples/camera-gru-iqn.yaml) processes frames in order and
  skips padding at the start of a lap.
- The [four-frame model](../examples/camera-stack-iqn.yaml) repeats the first
  frame until it has four observations.

<p align="center">
  <img src="../docs/diagrams/camera-policy-preview.svg" alt="How the GRU and four-frame camera models learn from laps and initialize IQN" width="900">
</p>

[Editable diagram](../docs/diagrams/camera-policy.excalidraw) ·
[local preview](../docs/diagrams/camera-policy-preview.html)

Replace the synthetic map UID and reward path in both the environment and the
evaluation map. If the reward points specify a map checksum, also supply the
map file. Set a run ID and memory budget. Check the capture rectangle before
recording. The recorder saves everything inside it.

For human demonstrations, use a fixed crop, telemetry, measured controls
and the full set of 78 actions. During RL you can use the commands the agent
issued by setting `control_history: issued` and enabling both
`include_command_history` and `include_telemetry`.

Run the [camera example](../examples/camera_behavior_cloning.py) from the
repository root. Only `record` needs the game. Drive at least two distinct
complete laps so that training and validation use separate laps. For
`export`, use the checkpoint path that `train` prints.

```bash
python -m examples.camera_behavior_cloning prepare run.yaml
python -m examples.camera_behavior_cloning record run-bc.yaml demos --count 5
python -m examples.camera_behavior_cloning train run-bc.yaml demos
python -m examples.camera_behavior_cloning export run.yaml path/to/bc-best-validation.pt
```

Record new laps if you have v1 camera archives. The v2 recorder keeps the
measured controls from the decision packet. It averages subsequent inputs
only to label the action. Each lap must start within 500 ms of the start
and contain at least 64 decisions.

Export transfers weights only. Both examples can train on online replay
alone. To reserve batch slots for expert laps, import demonstrations before
training and set the sampler's `expert_fraction` and `expert_demo_time_s`.

The example uses `trackmaniarl.trackmania.imitation_learning.camera`.
The exporter writes `iqn-bc-initialized.pt` beside the selected checkpoint
and `run-warm.yaml` beside your configuration. It copies the encoder and
any recurrent weights. To preserve the preferred action, it initializes the
IQN advantage head with 10% of the classifier weights and biases. The value
head starts at zero.

Review `run-warm.yaml` before starting the new run. The warmup lasts 1,000
transitions. Pass `--preserve-exploration` to keep your exploration settings.

If you also load camera demonstrations into replay, the last measured transition
is truncated because the recording has no image of the finish.

## Evaluate your own policy

Run `trackmaniarl benchmark --help` for the installed checkpoint evaluator.
For custom evaluators, import `EvaluationResult` and `aggregate_results` from
`trackmaniarl.evaluation`.

To check a saved benchmark for one map, create `run.json` with the fields in
[`BenchmarkRun`](../trackmaniarl/evaluation/artifacts.py). Record the expected
run ID, map ID and UID, seed, timeout and trial count. For each file, supply
its path and the SHA-256 digest you recorded when you collected it. The
[integration test](../tests/integration/trackmania/test_benchmark_artifacts.py)
shows how to build this record.

```python
from pathlib import Path

from trackmaniarl.evaluation.artifacts import BenchmarkRun, load_benchmark_trials

directory = Path("my-benchmark")
run = BenchmarkRun.model_validate_json((directory / "run.json").read_bytes())
trials, gaps = load_benchmark_trials(run, directory)
if gaps:
    raise ValueError(f"Missing evidence {gaps}")
print(sum(trial.finished for trial in trials), "finishes out of", len(trials))
```

The evaluator writes `evaluation.json` and a run manifest. The loader compares
the saved files with your `run.json` and rejects mismatched hashes, mixed maps
and incomplete evaluations, including missing trials. If older files lack
information about their origin, the loader lists the missing fields in
`gaps`. The example above stops if any are missing.

For planning multiple runs and exporting tables, see the
[repository benchmarks](../benchmarks/README.md).
