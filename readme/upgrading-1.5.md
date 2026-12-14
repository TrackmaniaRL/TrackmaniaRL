# Upgrading from 1.4.1 to 1.5.0

Keep the original environment for runs you plan to resume. Install 1.5.0
in a separate environment and start with the [CPU example](python-quickstart.md).
Before moving a completed run, keep a copy of its configuration, code, lockfile,
map assets and run directory, including the journal for a distributed run.

## Can I resume an existing run?

Both versions use schema 2.0. The schema tells the loader how to read the
file. To continue training, the trainer also checks the code, configuration
and assets against the fingerprint in the checkpoint.

In [nine CPU migration tests](../docs/reviews/1.5.0-verification.md), 1.5.0
read all nine files from 1.4.1 and rejected every attempt to resume them.
Changing the run ID leaves the fingerprint check in place. If you see a
mismatch, restore the original environment and configuration before retrying.

| Goal | What to use |
| --- | --- |
| Continue training | Pass a matching full checkpoint to `fit(..., resume=...)` or use the same CLI runtime that created it. |
| Evaluate a saved policy | Use `export_policy` with the matching training configuration and checkpoint, then open the resulting inference bundle with `load_policy` in the same package version. |
| Reuse weights in a compatible model | Export the policy state in the original environment. Load it into a fresh matching policy and compare its actions on known inputs. Keep the new training history separate. |

For a manual transfer, check the feature order, normalization, model settings
and action IDs or continuous bounds. Matching tensor shapes alone cannot tell
you whether two action IDs mean the same thing. A policy state omits replay,
optimizer history and pending updates. For behavior cloning, follow the
[BC transfer guide](bc-transfer.md).

## Branch from an earlier checkpoint

If the original run has advanced, choose an unused run ID. The trainer
checks both the update count and the number of transitions. During warmup,
several collection steps can share the same update count.

This example runs entirely on CPU. It trains to update 180, returns to
update 60 in a separate directory and checks the training identity.
The temporary directory disappears when the example exits.

```python
from tempfile import TemporaryDirectory
import trackmaniarl as tm
from trackmaniarl.recipes.cpu import CueEnvironment

with TemporaryDirectory() as root:
    spec = tm.cpu_dqn()
    original = tm.fit(spec, directory=root)
    earlier = original.run_dir / "checkpoints" / "update-00000060.pt"
    branch = spec.model_copy(update={"run_id": "cpu-dqn-fork"})
    result = tm.fit(branch, directory=root, resume=earlier)
    assert result.run_dir != original.run_dir
    assert result.training_run_id == original.training_run_id
    actor = tm.load_policy(result.policy_path)
    print(tm.evaluate(actor, CueEnvironment(), trials=4))
```

With the default seed the resumed model averaged 24 points across four
evaluation episodes. Count both branches as one training run
when estimating variation across seeds.

## Before collecting more data

- If the built-in replay protects demonstrations during asynchronous online
  collection, reserve more than twice as many slots as protected transitions.
  For 100 protected transitions, the minimum is 201 slots.
  Your batch or sequence settings may require more.
- If an optimizer fails partway through an update, some weights may already
  have changed. Restore the last complete checkpoint before training or
  exporting again.
- New compressed checkpoints include a frame checksum. For older files
  without one, compare the file with a trusted digest saved at write time.
- If an old benchmark plan lacks an evaluation protocol digest, prepare a
  [new plan](../benchmarks/README.md) before collecting confirmatory results.
  Keep the original results with their original protocol.
