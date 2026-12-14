# Compare training runs on your own maps

Use this offline helper from the root of a source checkout with TrackmaniaRL
installed. To evaluate one checkpoint, use the
[installed evaluator](../../readme/driving-workflows.md#evaluate-your-own-policy).

## Prepare the runs

1. Create `maps.json` using the [map schema](manifest.py). Assign each map an ID and
   UID. Keep related maps in one split. Resolve asset paths relative to this
   file and record the SHA-256 of each reward or geometry file.
2. In `protocol.json`, use the [protocol schema](planning.py) and the
   `per-map` scenario. Choose development or training splits and supply templates,
   independent training seeds, a transition budget, timeout and trial count.
   Choose how you will select checkpoints before training.

```bash
python -m scripts.study preflight maps.json
python -m scripts.study plan maps.json protocol.json --output plan
```

Preflight checks local assets. Review the generated YAML and commands in
`plan/plan.json` before running them. You load each map, start training and
evaluate each checkpoint separately. Use fresh output directories.

## Compare the results

Create a [registry](results.py) with one row per evaluation. Record the paths
and SHA-256 digests of the checkpoint, `evaluation.json`, `manifest.json`,
`manifest-attempts.jsonl`, source snapshot and map asset. To compare against
your plan, include the plan path and digest, its `checkpoint_rule`, and the
`planned_run_id` for each row. The [workflow tests](../../tests/unit/test_study.py)
show the input formats.

```bash
python -m scripts.study aggregate registry.json --output report
```

The report includes JSON, CSV and LaTeX tables. Add `--plot` with Matplotlib
installed for finish-rate plots. Failed trials count toward the finish rate.
Use `exploratory` for incomplete provenance. For `confirmatory` comparisons,
use one checkpoint per independent training seed and the same map asset,
timeout and trial count. Repeated evaluations of a checkpoint share its
training identity.
