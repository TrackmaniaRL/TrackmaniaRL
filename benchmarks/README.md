# Reproducing benchmarks

Run these workflows from the repository root in an environment with TrackmaniaRL
installed. The repository and source archive contain the benchmark code. The wheel
contains the [general evaluation API](../readme/driving-workflows.md#evaluate-your-own-policy).
There is no benchmark extra to install.

| Directory | Use |
| --- | --- |
| [single_map](single_map/) | Plan independent training runs and compare their results on one map at a time |
| [sub37](sub37/README.md) | Reproduce the historical TMRL test track policy with matching replay and checkpoint files |
| [full_qr](full_qr/README.md) | Inspect timing, telemetry and native tools for the Full QR profile |

Keep private campaign files and generated results under the ignored
`experiments/` directory or in a separate project. The scripts for rendering
activation videos live in [tools/activation_film](../tools/activation_film/).

## Plan and audit a single-map study

Use a fresh output directory for each command. The tools in
`benchmarks.single_map` read local artifacts and never launch a
training job or change maps.

```bash
python -m benchmarks.single_map preflight maps.json
python -m benchmarks.single_map plan maps.json protocol.json --output plan
python -m benchmarks.single_map aggregate registry.json --output report
```

- In [the map manifest](single_map/manifest.py), give each UID
  one ID and each family one split. Relative asset paths start at the manifest
  directory. Preflight checks hashes and bindings without querying the game.
- In [the protocol](single_map/planning.py), specify the template
  for each variant, independent seeds, required splits, budget, timeout and
  checkpoint rule. Plans cover each selected development or training map
  separately. Multi-map, zero-shot and fine-tuning scenarios return a blocked
  plan. Inspect generated commands and validate every config before use.
- In [the registry](single_map/results.py), declare each run's
  condition, seed, split, map, timeout and trial count. Register each artifact
  by path and SHA-256. The [workflow tests](../tests/unit/benchmarks/test_single_map.py)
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
