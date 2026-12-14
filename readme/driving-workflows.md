# Camera policies and policy evaluation

Use recorded laps to train a camera policy, then export its weights to start
a new IQN run. The examples use synthetic data. Measuring lap times and
capture latency requires a separate run in the game.

## Compare a policy with and without a nearest-neighbor filter

From the repository root, run `python -m examples.nearest_neighbor_filter`.
The example scores the same three actions twice. Without the filter the policy
chooses action 2. Its two nearest references contain only actions 0 and 1, so
the filter picks action 1. The log shows both choices, the difference in Q
values and the reason for the decision. Compare `filter_version` and
`reference_sha256` to verify the ordered reference bank and read the settings
alongside both the bypassed and filtered decisions.

`trackmaniarl.policies.NearestNeighborActionFilter` copies the reference
features and actions when you create it. Set `neighbors` and
`max_squared_distance` for the scale of your features. Only the closest
neighbor has to pass the distance check. If it does, all k neighbors vote.
The filter leaves scores unchanged if the closest neighbor is too far away
or the policy mask rules out every action the neighbors support.

Use the filter only during evaluation. It rejects training requests. Before
you start, fix the reference data, feature scales, map and rules for when the
filter applies. Use the same laps and weights for both conditions.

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
  <img src="../docs/diagrams/previews/camera-policy.svg" alt="How the GRU and four-frame camera models learn from laps and initialize IQN" width="900">
</p>

Replace the synthetic map UID and reward path in both the environment and the
evaluation map. If the reward points specify a map checksum, also supply the
map file. Set a run ID and memory budget. Check the capture rectangle before
recording. The recorder saves everything inside it.

For human demonstrations, use a fixed crop, telemetry, measured controls
and the full set of 78 actions. During RL you can use the commands the agent
issued by setting `control_history: issued` and enabling both
`include_command_history` and `include_telemetry`.

Use the installed `camera` commands. The [example script](../examples/camera_behavior_cloning.py)
calls the same implementation. Start with `trackmaniarl camera init stack run.yaml`
or substitute `gru`, then configure the map and capture settings described
above. Choose `components.learner.kwargs.execution.device: cpu` and
`precision: float32` for CPU BC. Preparation prints the resolved device.
Only recording needs a running game. Save at least two distinct complete laps.
Supply the selected validation checkpoint printed by training.

```bash
trackmaniarl camera prepare run.yaml
trackmaniarl camera record run-bc.yaml demos --count 5
trackmaniarl camera train run-bc.yaml demos
trackmaniarl camera export run.yaml path/to/bc-best-validation.pt
```

### What a label means

Record new laps for v1 files. A v2 lap begins within 500 ms and has at least
64 decisions. The decision packet supplies measured control history. The
`race-clock-zoh-v1` estimator holds each control until the next sample and
integrates gas, brake and steer over `[t, t + interval)` in race milliseconds.
The closest allowed non-tap action labels the window. An input exactly at
the right boundary belongs to the next decision. Coverage credits each
packet with at most 80% of the interval and must reach 95%. This is a
missing-data check. Durations in the actual average remain uncapped.
The archive keeps packet times and values, offsets and coverage for rechecking.

Recordings must include the source lap ID, current label estimator and
packet windows. Re-record demonstrations missing these fields. Do not mix
derivatives of one lap across splits. The loader rejects repeated source IDs and repeated processed
image and vehicle sequences even if filenames or unused telemetry
differ. Choose held-out sessions to guard against similar laps.

Capture starts after telemetry arrives. Host pairing delays cannot date the
rendered pixels or prove when the game applied a command. Keep the viewport
and cadence fixed. The camera features omit absolute race time, so an
intrinsic race deadline is partially observable. A task deadline terminates
the episode. An external step limit truncates it and permits bootstrapping.

### Memory and transfer

One uncompressed RGB frame is 43,200 bytes. One copy at the stack recipe's
50,000 rows costs about 2.01 GiB and at the GRU's 100,000 rows about 4.02 GiB.
Next observations, batches, decoded tensors, queues and checkpoint copies
raise peak use. Start with smaller capacity if necessary and measure host
memory. A valid sequence still has to fit in replay.

Validation logs raw and masked accuracy, including masked accuracy per lap.
The lowest validation loss selects `bc-best-validation.pt`. The 78-way
classifier can rank a brake tap first. The example policy allows only 52
actions, so the executed choice can differ from the raw argmax.

Export writes `iqn-bc-initialized.pt` beside the checkpoint and `run-warm.yaml`
beside the configuration. It transfers the encoder and recurrent weights,
copies 10% of the classifier weights and biases into the IQN advantage
branch and zeros the value branch. This preserves the initial raw ranking.
Keep the same map, capture, preprocessing and action mapping at export and
warm start. Shape equality alone is insufficient.

Review `run-warm.yaml` before starting a new RL run. The warmup lasts 1,000
transitions. Exploration defaults to 0.15 decaying to 0.03 over 200,000
transitions. Pass `--preserve-exploration` at export to retain the original
schedule. No replay or optimizer state transfers from BC. For online-only
learning use `trackmaniarl train run-warm.yaml`. To import the demonstrations,
add `--demo demos`. Set `expert_fraction` and `expert_demo_time_s` under sampler
kwargs to reserve slots for qualifying laps. The final measured transition
is truncated because there is no image of the finish.

## Evaluate your own policy

Run `trackmaniarl benchmark --help` for the installed checkpoint evaluator.
For custom evaluators, import `EvaluationResult` and `aggregate_results` from
`trackmaniarl.evaluation`.

To check a saved benchmark for one map, create `run.json` with the fields in
[`BenchmarkRun`](../trackmaniarl/evaluation/artifacts.py). Record the expected
evaluation run ID, map ID and UID, training seed and training run ID from the
checkpoint evidence, timeout and trial count. For each file, supply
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

To plan multiple runs and export tables, follow the
[study guide](../scripts/study/README.md).

## Record a benchmark

On Windows, install FFmpeg separately and keep the game visible. The recorder
captures the game window without audio for the entire evaluation, including
resets and failures.

```powershell
trackmaniarl benchmark run.yaml artifacts/YOUR_RUN/checkpoints/YOUR_CHECKPOINT.pt --trials 30 --min-finish-rate 1 --record recordings/benchmark.mkv
```

Use `--ffmpeg PATH` if FFmpeg is outside your search path or `--window-title TITLE`
if the window has another title. Choose a new output file for each run.
The `.recording.json` sidecar stores launch time and encoding arguments,
`.ffmpeg.log` records capture errors and `evaluation-timeline.jsonl` lists trial
boundaries and completed results. Allow for capture latency when aligning
video frames with the timeline.

Recording consumes CPU and storage and can change telemetry quality. Keep
capture settings consistent and report skipped frames and failed attempts.
Use an external recorder for other display setups.
