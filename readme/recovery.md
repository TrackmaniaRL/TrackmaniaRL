# Migration and recovery

Use this guide for full training checkpoints and distributed actor rollouts.
It does not guarantee recovery of data that was never saved. A checkpoint does
not restore an in-progress game session.

## Before updating or moving a run

1. Stop the learner and all actors, and confirm they have exited. Keep the
   original library version, configuration and assets available for recovery.
2. Back up the run directory, including `checkpoints/`, the distributed journal
   `distributed/rollouts.sqlite3` and any SQLite `-wal` and `-shm` companions,
   plus every actor's local spool. Take the backup with all processes stopped;
   an actor on another machine has its own local files.
3. Test recovery on a copy before using the updated installation for an
   important run. Do not run old and new actors against the same spool at the
   same time.

## Updating an existing project

- Import `EvaluationResult`, `STANDARD_METRICS` and `aggregate_results` from
  `trackmaniarl.evaluation`. Remove imports from `trackmaniarl.experiments.evaluation`.
- Replace `DiscreteSACConfig` and `DiscreteSACOptions` with `SDSACConfig` and
  `SDSACOptions` in `trackmaniarl.algorithms.sac_config`. Remove `priority_td_error`
  from learner settings. SD-SAC uses the mean absolute error across the two critics.
- In Full QR scripts, replace `for_four_hour_budget` with `for_wall_clock_budget`.
  Set `requested_wall_time_seconds` explicitly in the run metadata.
- In progress-bin dashboards, use `action_histogram_entropy_normalized`.
  Learner metrics keep their existing names.
- Source snapshots use manifest schema 2. Keep `manifest.json` and `source.zip`
  together. Verify older snapshots with the version that created them.

### Continuing a run

For exact resume, keep the original code and configuration. Distributed runs
require a schema 2 journal with its original identity and progress. To finish
a run that still uses a schema 1 journal or JSON evaluation assignments, use
the original release. Replacing the journal with an empty file loses pending
work and breaks the checkpoint binding.

PPO requires observation paths in format 2. SD-SAC checks the saved learner
options, including the replay priority rule. Duration-based update budgets
require the exact elapsed fraction. Full distributed checkpoints must include
both evaluation rankings and the stop counters. If any required fields are missing,
keep it with the original installation. For a new run with compatible model
weights, see [warm starts](quickstart.md).

## Stop and resume

Local `train` and `resume` accept `--stop-file PATH`; the path must not exist
when the process starts. Creating it requests a controlled stop. The launcher
stops the actor and drains accepted journal work and earned learner updates.
It saves a final checkpoint only when `training.save_final_checkpoint` is
enabled. On this stop-file shutdown path, actor shutdown has a 60-second grace
period, followed by a 120-second bound for the learner to drain and exit.
When the actor instead exits naturally, the initial wait for learner drain has
no fixed timeout; a stop file can request the bounded shutdown path. Check the
process exit status and checkpoint-completed log before relying on a final
checkpoint. A timeout or actor failure may leave it incomplete. Remove the stop
file before resuming.

```powershell
uv run trackmaniarl resume run.yaml artifacts/RUN/checkpoints/CHECKPOINT.pt
```

Use a full training checkpoint for exact resume. Fingerprint mismatches are
rejected, including changes to tracked library sources, effective configuration
or assets. New checkpoints can report changed hashed sections and relative
source paths; older ones may only report a mismatch. Restore the original code,
configuration and assets and use the matching journal. Do not rewrite the
fingerprint to force a resume. For an intentionally different run, use a
compatible model-initialization checkpoint as described in the
[quickstart](quickstart.md#train-and-resume); it does not restore optimizer or
replay state.

Full resume rejects older checkpoints without recorded consecutive evaluation
progress when evaluation-based early stopping is enabled; those checkpoints
cannot reconstruct the missing progress exactly. Older evaluated-policy leader
checkpoints also cannot provide the distinct online learner and pending
promotion state needed for exact resume. Use a matching full training checkpoint
instead. A compatible evaluated-policy checkpoint can still initialize a new
run's model, subject to the model-initialization rules.

For a configured distributed evaluation suite, recovery rejects journal rows
or pending promotions containing evaluation results without a coordinator
assignment ID, without a recorded admission decision, with a trial count
different from the configured suite, or produced while scheduled evaluation
was disabled. An assignment ID by itself is not evidence that the coordinator
accepted the result.
These records cannot establish the policy and map binding required for safe
promotion. Recovery stops with an error and retains the records; it does not
silently discard them. Preserve the checkpoint, journal and actor spools, and
investigate using the matching previous library version and a copy of the
original files. Do not edit or delete journal rows to force recovery.

If an actor is stopped before its scheduled evaluation suite completes, the
partial suite is not submitted. The coordinator retains the assignment and
its policy snapshot. Restart an actor with the same actor ID to receive and
retry that assignment; a different actor ID does not take it over.

## Actor spool recovery

An actor stores pending rollouts under
`ARTIFACTS_DIR/RUN_ID/actors/actor-<sha256-of-actor-id>/spool/`, resolved from
the config directory. Reuse the same explicit actor ID and compatible run
configuration when restarting a separately launched actor. On startup, valid
numbered `.tmp` files are recovered into `.rollout` files; invalid temporary
files are retained as `.invalid` for inspection. The sender retries retained
rollouts after restart. A file remaining on disk is durable evidence, not proof
that the learner accepted it: inspect the actor and learner logs.

The actor reads only its hashed spool directory. If pending rollouts still live
under `actors/<sanitized-actor-id>/spool/`, drain them with the original actor
and learner before switching versions. Leave the backup intact.

## Telemetry quality

With `--reject-telemetry-skips`, a benchmark requires valid skipped-frame
measurements for every step of every trial as well as zero reported skips.
Missing or invalid measurements fail this gate; older results lacking coverage
information do not establish zero skips. Inspect the per-trial result and
coverage fields. Without the strict gate, incomplete telemetry can still be
reported, so use the coverage fields when interpreting aggregates. The gate
does not remove slow or unsuccessful trials from the benchmark.
