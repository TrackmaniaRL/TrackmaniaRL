# Reproducing benchmarks

Run the benchmark scripts from the root of a checkout or unpacked source
archive after installing TrackmaniaRL. The scripts need no benchmark extra.
The wheel includes the [general evaluation API](../readme/driving-workflows.md#evaluate-your-own-policy).

For an example with five seeds per learner, see the proposed
[single-map study](../docs/benchmarks/1.5.0-study.md).

| Directory | Use |
| --- | --- |
| [single_map](single_map/) | Plan independent training runs and compare their results on one map at a time |
| [tmrl_test_track](tmrl_test_track/README.md) | Reproduce the historical TMRL test track policy with matching replay and checkpoint files |
| [headless_diagnostics](headless_diagnostics/README.md) | Compare timing, telemetry and input handling between the headless runtime and the Windows game |

Keep private campaign files and generated results under the ignored
`experiments/` directory or in a separate project. The scripts for rendering
activation videos live in [tools/activation_film](../tools/activation_film/).

## Plan and audit a single-map study

`benchmarks.single_map` reads local files. It leaves training and map changes
to you. Use a fresh output directory for each plan and report.

```bash
python -m benchmarks.single_map preflight maps.json
python -m benchmarks.single_map plan maps.json protocol.json --output plan
python -m benchmarks.single_map aggregate registry.json --output report
```

1. List each map once in [the map manifest](single_map/manifest.py). Assign
   one ID per UID and keep each family in one split. Paths are relative to the
   manifest. Preflight checks hashes and map bindings without contacting the game.
2. In [the protocol](single_map/planning.py), choose the configuration template
   for each variant, independent seeds, required splits, budget, timeout and
   checkpoint rule. The planner writes separate configurations for each
   training or development map. It marks multi-map, zero-shot and fine-tuning
   plans as blocked. Review the commands and validate each configuration
   before training.
3. Register each run in [the results registry](single_map/results.py) with
   its condition, seed, split, map, timeout and trial count. Record each file's
   path and SHA-256 digest. The [workflow tests](../tests/unit/benchmarks/test_single_map.py)
   include examples of all three inputs.

## Choose the evidence for a report

For a confirmatory report, use a fresh local `benchmark` run. The evaluator
records hashes of the checkpoint, manifest and attempt log. Register
`evaluation.json`, the checkpoint and the following files.

| Registry field | File |
| --- | --- |
| `map_asset` | Reward points or geometry NPZ |
| `config` | `manifest.json` |
| `attempts` | `manifest-attempts.jsonl` with one record |
| `source_snapshot` | Source snapshot manifest with its archive |

Register `training_run_id` and `training_seed` from the `training` object
in `evaluation.json`. The evaluator reads them from the trusted checkpoint
along with the update count, transition count, run fingerprint and evaluated
policy version when applicable. `run_id` identifies the evaluation attempt.
Changing an evaluation seed cannot create a new training run. Resumes keep
their training identity. Older files without this evidence are exploratory.

Use one preselected checkpoint per seed in each comparison group. Match the
map asset, timeout and trial budget. To check a planned study, provide a
registry `plan` containing the path and SHA-256 of `plan.json`, copy its
`checkpoint_rule` and include `planned_run_id` on every row. Use the planned
variant ID as `condition`. Aggregation checks the complete roster, scenarios,
splits, seeds, assets and evaluation budgets. The `final` rule also requires
the latest policy, at least the planned transition count and an explicit
`training_completed` marker after draining learner credit. A checkpoint
saved on starvation, interruption or before a complete drain cannot qualify.
The training fingerprint must match the generated plan. The recorded
benchmark manifest must also match the plan's `evaluation_protocol_sha256`.
This covers the learner (including action masks), model, preprocessing,
environment, decision cadence, evaluator, checkpoint codec, training
settings and suite. Evaluation seeds, run IDs and logging destinations can
change independently. Plans without this digest cannot be validated.
Generate the plan before collecting evidence for a new study. Reusing the same
training identity or checkpoint digest across planned conditions fails.
A completed actor batch may cross this threshold. Version zero counts as
untrained even when saved by a later trainer. Verify the selection history
for other rules separately. A matched registry cannot prove when
the plan was made or how training was conducted.

Both modes reject cancelled suites, missing trials and mixed maps. Failures
stay in the denominator. The Wilson interval describes attempts on one
checkpoint. Only a confirmatory group with distinct training IDs and seeds
can report an independent seed count. Its bootstrap interval requires at
least two runs. Exploratory groups suppress both fields. Record the median
and 90th percentile of peak progress separately from final progress while
finishes remain rare. Time-based gates require the race clock. Elapsed host
times are diagnostic. Install Matplotlib to use `--plot`.

## Interpret missing times

Finish rate includes all scheduled attempts. Inspect technical errors and
trial status separately. The local summary omits a best, median or mean time
when there are no finishes or a finish lacks a valid race clock. Time gates
and their bootstrap use measured game time. The elapsed fallback is diagnostic.
The same gates apply to policy, BC and demonstration benchmarks. Finish-rate
thresholds use decimal arithmetic, so 14 of 25 meets 0.56 exactly.
