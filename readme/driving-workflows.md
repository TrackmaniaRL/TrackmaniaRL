# Camera policies and policy evaluation

These experimental components are opt-in. The tests use synthetic observations
and local files. They establish no lap-time or live capture performance.

## Compare a policy with and without a nearest-neighbor filter

Run `python -m examples.nearest_neighbor_filter` in a checkout with the package
installed. Both decisions use the same features and Q values. The first retains
the proposed action. The second selects the best finite action supported by the
nearest references. Both records include the proposal, selection, Q gap and
reason.

`trackmaniarl.policies.NearestNeighborActionFilter` copies the feature and action
tensors at construction. Set `neighbors` and `max_squared_distance` explicitly
for your feature scaling. The distance threshold applies to the closest neighbor.
If it passes, all k nearest neighbors vote. A distant query or an empty
intersection with the policy mask keeps the original scores. The filter rejects
training mode. Freeze the bank, scaling, map identity and activation rule before
evaluation. The [Sub-37 benchmark](../benchmarks/sub37/neighbors.py) selects data
from complete online laps for one map.

## Train a camera policy from recorded laps

Use the [vision setup](vision.md) for a visible game window and install the
`vision` extra for capture. Copy the [GRU](../examples/camera-gru-iqn.yaml)
or [four-frame](../examples/camera-stack-iqn.yaml) example configuration to
`run.yaml` in your project. Replace the synthetic UID and reward path in **both**
the environment and the single evaluation map. Supply the map file when the
reward points are bound to its checksum. Choose your own run ID, memory budget
and fixed capture rectangle. The recorder saves that rectangle, so keep private
content out of it.

The driving pipeline combines one 160 × 90 image with 23 vehicle features.
It reconstructs history during sampling. The GRU skips padded frames and the
stack repeats the first frame until four observations are available. For v1
human demonstrations use measured control history, telemetry, the full
78-action table and a fixed crop. Issued command history is available for RL
when both `include_command_history` and `include_telemetry` are true and the
pipeline uses `control_history: issued`.

The [camera behavior cloning example](../examples/camera_behavior_cloning.py)
uses the recording, training and export functions in
`trackmaniarl.trackmania.imitation_learning.camera`. Run each step from the
repository root. Only `record` needs the running
game. Drive at least two distinct complete laps so validation can hold out
whole episodes. Choose the validation checkpoint printed by `train`.

```bash
python -m examples.camera_behavior_cloning prepare run.yaml
python -m examples.camera_behavior_cloning record run-bc.yaml demos --count 5
python -m examples.camera_behavior_cloning train run-bc.yaml demos
python -m examples.camera_behavior_cloning export run.yaml path/to/bc-best-validation.pt
```

The export writes `run-warm.yaml` and an IQN initialization checkpoint.
It initializes action preferences and starts a new training run. It sets
warmup to 1,000 transitions and adjusts exploration unless you pass
`--preserve-exploration`. Review the generated file before training. When v1
demonstrations are loaded into replay, the last measured pair is truncated
because the archive has no finish image.


## Evaluate your own policy

Run `trackmaniarl benchmark --help` for the installed checkpoint evaluator.
For custom evaluators, import `EvaluationResult` and `aggregate_results` from
`trackmaniarl.evaluation`. The previous `trackmaniarl.experiments.evaluation`
import remains supported.

To check one saved single-map benchmark, describe the expected run with
[`BenchmarkRun`](../trackmaniarl/evaluation/artifacts.py). Record the map ID
and UID, timeout, seed, trial budget, run ID and the path and SHA-256 digest
of each artifact. Keep these expectations separate from the files under review.
The [integration test](../tests/integration/trackmania/test_benchmark_artifacts.py)
builds a complete example.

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

The loader rejects inconsistent hashes, mixed maps, incomplete evaluations
and missing trials. It reports gaps when older artifacts lack provenance.
`run.json` is your own description of the expected run. The evaluator writes
`evaluation.json` and the run manifest separately.

For planning multiple runs and exporting tables, see the
[repository benchmarks](../benchmarks/README.md).
