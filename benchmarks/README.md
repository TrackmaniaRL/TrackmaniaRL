# Reproducing benchmarks

Install TrackmaniaRL and run the commands below from the repository root.
You can also use the source archive. The wheel includes the
[general evaluation API](../readme/driving-workflows.md#evaluate-your-own-policy).
Run the scripts directly from source. You don't need an extra for benchmarks.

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

These checks can detect mismatched files. They cannot establish that two
training runs were independent. Use exploratory reports for older results
with missing evidence.

Both modes reject cancelled suites, missing trials and results that mix maps.
Failed attempts count toward the finish rate. The report shows variation
across training seeds separately from the finish rate for each checkpoint.
Install Matplotlib to use `--plot`.
