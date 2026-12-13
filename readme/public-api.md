# Public API and compatibility

[Documentation index](README.md) · [Python quickstart](python-quickstart.md)

Use the documented entry points when integrating TrackmaniaRL into another project.
An importable implementation module is not automatically a supported extension point.

| Surface | Intended use |
| --- | --- |
| `trackmaniarl.RunSpec` | Parse and validate run configuration |
| `trackmaniarl.resolve_run` | Construct configured components |
| `trackmaniarl.Trainer` | Local training and full-checkpoint resume |
| `trackmaniarl.evaluation` | Aggregate episode metrics and verify benchmark artifacts |
| `trackmaniarl.__version__` | Inspect the installed package version |
| Exports in `trackmaniarl.core` | Runtime protocols, data, replay and training results |
| `trackmaniarl.project.scaffold.create_project` | Generate a separate application project |
| Component paths documented in the [SDK](sdk.md) | Select or replace models, learners and other components |

The [configuration reference](configuration.md) defines accepted configuration
fields. The [support matrix](../docs/support-status.md) describes supported
combinations. Package versions, RunSpec versions and checkpoint schema versions
are separate contracts.
Exact resume additionally checks run and architecture fingerprints.

## Inference and recovery

`fit(spec_or_yaml, directory=..., resume=...)` runs synchronous training. Its
`FitResult` adds `run_dir`, `last_checkpoint`, `policy_path` and `training_run_id` to the
training counters and evaluation. Fresh runs use the first unused directory
with a numbered suffix when needed. Resume reuses the saved attempt. Use `initial_policy(spec)` for a fresh
baseline. `evaluate(actor, environment_factory, trials=4, seed=1000000)`
reports mean reward and trial count, with a default cap of 2,000 steps per
episode. Set `details=True` for counts of `terminated`, `truncated` and `capped`
trials plus zero-based `trial/0/steps` and `trial/0/return` entries for each
trial. Capped trials contribute their partial return. An environment ending
on the final allowed step counts as an environment ending. Both environment
flags can be true on the same step. Use the benchmark commands for lap times,
failures and race clocks.

`checkpoint_paths(directory)` and `trackmaniarl checkpoints DIRECTORY` inspect
one run's `checkpoints/` folder. A missing family gives `None` (JSON `null`).
If promotions tie at the same update and filesystem timestamp, automatic
selection raises `ValueError`. Choose the path using the recorded promotion
events. Full training resume is independent of such a tie.

New Torch checkpoints include a zstd frame checksum. Loading rejects
incomplete frames, checksum mismatches and trailing data. Legacy frames
without a checksum remain readable. Verify their bytes against an independent
digest before relying on them. A checksum cannot authenticate the writer.

| Family | What to use it for |
| --- | --- |
| `local` or `distributed` | Resume the corresponding training runtime with full replay and optimizer state |
| `best-eval` | Export the distributed policy that qualified under the reliability and timing gates |
| `fastest-eval` | Export the distributed policy with the best valid single finish, even if reliability was low |

The actor can evaluate an older version while training continues. Promotion
keeps the exact evaluated parameters. A full promoted checkpoint also retains
the learner state at save time for recovery. Resuming that file restores the
training state from that later point. Exporting it extracts the evaluated
weights. A standalone inference bundle cannot resume training.
The automatic export from `fit` is the final local policy. Custom policies
without state export and import yield `policy_path=None`. Before writing a
bundle the exporter reconstructs a CPU session and loads its policy state.
If this fails during `fit`, the optional export is skipped with a warning.
Explicit `export_policy` reports the error to the caller.

```python
from trackmaniarl import checkpoint_paths, export_policy, load_policy

paths = checkpoint_paths("artifacts/my-run/checkpoints")
if paths["best-eval"] is not None:
    bundle = export_policy("run.yaml", paths["best-eval"], "reliable.pt")
    actor = load_policy(bundle, directory=".")
    actor.reset()
```

The corresponding command is `trackmaniarl export-policy run.yaml CHECKPOINT reliable.pt`.
Use the original training spec and assets. `load_policy` restores the feature
pipeline and actor for prediction on CPU, including the model, action selection
and normalization state where applicable. Keep the same package version,
importable custom components and referenced geometry or other assets. Pass the
original project root as `directory` when moving the bundle. Provide each
raw observation to `actor.predict(observation)` in order. Reset once per episode
and keep separate sessions for concurrent streams. The application owns the
game, capture and application of actions. Only load trusted checkpoints,
bundles and configurations. Component imports and deserialization can run code.

## Extension boundaries

Implement the protocols documented in the SDK and place custom code in your own
installed package. Select it using `package.module:ClassName` and component
`kwargs`. See the [examples](../examples/README.md) for a custom environment,
reward and encoder. For `cpu_dqn(encoder=...)` use a top-level class from an
importable module. A script or notebook class in `__main__` cannot be
reconstructed by another interpreter.

At inference, learner setup receives `seed`, `total_transitions`, `model_factory`,
`feature_pipeline` and `restoring_checkpoint=True`. Training alone supplies
`run_dir`. Older policy bundles can omit `total_transitions`. A custom learner
can declare `checkpoint_progress = ("updates", "training", "update_count")`
to check the local update counter against its nested state during resume
and export. Use `"transitions"` as the first entry for a transition clock.

`resolve_run` validates the input again and protects the resolved configuration
including nested dictionaries and lists. For checkpoint metadata use
`run.spec.model_dump(mode="json")` to get ordinary Python containers.
To change the configuration, start from
`run.spec.model_copy(deep=True)`, edit the copy and resolve a new run.

`trackmaniarl.commands`, underscore-prefixed helpers and runtime implementation
modules are internal. Import public names through the facades above when available.
Experiment runners under `trackmaniarl.experiments` can change between
releases. Use `trackmaniarl.evaluation` for metrics.

## Resource ownership

A successfully resolved run belongs to the caller. Always close `run.logger` in
a `finally` block. Resolution cleans up loggers if construction fails. The trainer
owns environment resources it creates during training. The runnable examples
demonstrate this lifecycle.
