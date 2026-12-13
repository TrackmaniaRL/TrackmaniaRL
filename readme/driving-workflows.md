# Camera policies and offline experiments

These experimental components are opt-in. The tests use synthetic observations
and local files. They establish no lap-time or live capture performance.

## Compare a policy with and without a reference filter

Run `python -m examples.reference_support` in a checkout with the package
installed. Both decisions use the same features and Q values. The first retains
the proposed action. The second selects the best finite action supported by the
nearest references. Both records include the proposal, selection, Q gap and
reason.

`trackmaniarl.policies.ReferenceActionSupport` copies the feature and action
tensors at construction. Set `neighbors` and `max_squared_distance` explicitly
for your feature scaling. The distance threshold applies to the closest neighbor.
If it passes, all k nearest neighbors vote. A distant query or an empty
intersection with the policy mask keeps the original scores. The filter rejects
training mode. Freeze the bank, scaling, map identity and activation rule before
evaluation. The [sub37 example](../experiments/sub37/neighbors.py) selects data
from complete online laps for one map.

## Train a camera policy from recorded laps

Use the [vision setup](vision.md) for a visible game window and install the
`vision` extra for capture. Copy the [GRU](../tests/fixtures/driving-vision.yaml)
or [four-frame](../tests/fixtures/driving-stack.yaml) test configuration to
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

Run these commands separately from a checkout. Only `record` needs the running
game. Drive at least two distinct complete laps so validation can hold out
whole episodes. Choose the validation checkpoint printed by `train`.

```bash
python -m examples.driving_bc prepare run.yaml
python -m examples.driving_bc record run-bc.yaml demos --count 5
python -m examples.driving_bc train run-bc.yaml demos
python -m examples.driving_bc export run.yaml path/to/bc-best-validation.pt
```

The export writes `run-warm.yaml` and an IQN initialization checkpoint.
It initializes action preferences and starts a new training run. It sets
warmup to 1,000 transitions and adjusts exploration unless you pass
`--preserve-exploration`. Review the generated file before training. When v1
demonstrations are loaded into replay, the last measured pair is truncated
because the archive has no finish image.

## Plan and audit a single-map study

Use a fresh output directory for each command. The tools in
`trackmaniarl.experiments.benchmarks` read local artifacts and never launch a
training job or change maps.

```bash
python -m trackmaniarl.experiments.benchmarks preflight maps.json
python -m trackmaniarl.experiments.benchmarks plan maps.json protocol.json --output plan
python -m trackmaniarl.experiments.benchmarks aggregate registry.json --output report
```

- In [the map manifest](../trackmaniarl/experiments/benchmarks/manifest.py), give each UID
  one ID and each family one split. Relative asset paths start at the manifest
  directory. Preflight checks hashes and bindings without querying the game.
- In [the protocol](../trackmaniarl/experiments/benchmarks/planning.py), specify the template
  for each variant, independent seeds, required splits, budget, timeout and
  checkpoint rule. Plans cover each selected development or training map
  separately. Multi-map, zero-shot and fine-tuning scenarios return a blocked
  plan. Inspect generated commands and validate every config before use.
- In [the registry](../trackmaniarl/experiments/benchmarks/results.py), declare each run's
  condition, seed, split, map, timeout and trial count. Register each artifact
  by path and SHA-256. The [workflow tests](../tests/unit/experiments/test_benchmark_workflow.py)
  build small examples of all three inputs.

For confirmatory reports use a fresh local `benchmark` run. Its evaluation file
records the SHA-256 hashes of the checkpoint, manifest and attempt log. Register
the benchmark's `evaluation.json`, checkpoint,
reward or geometry NPZ (`map_asset`), `manifest.json` (`config`), single-record
`manifest-attempts.jsonl` (`attempts`) and source snapshot manifest
(`source_snapshot`) with its archive. These checks establish consistency of
the supplied records. They cannot reconstruct independent training history.
Use exploratory reports for historical runs with missing evidence. Cancelled
suites, missing trials and mixed-map artifacts are rejected. The report retains
failed attempts and separates variation across seeds from the within-checkpoint
finish rate. The optional `--plot` flag requires Matplotlib.
