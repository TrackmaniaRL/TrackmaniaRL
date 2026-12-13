# Episode metric provenance

Distributed `train/episode` and `eval/episode` records include `phase`,
`metric_segment_id`, `actor_session_id`, `actor_chunk_sequence`, and
`accepted_transitions_at_ingest`. The existing `policy_version` belongs to the
episode summary; it is not inferred from the coordinator's current version.

`metric_segment_id` is new for each coordinator instance, including resumes.
The actor session and chunk sequence identify the producing stream. The
transition count is the coordinator's exact accepted count **after the whole
submitted chunk is applied**. It is not the count when that episode ended:
chunks can contain multiple episodes, and different actors may be ingested in
a different order from their collection times. Evaluation does not itself add
training transitions. Do not use these values as exact episode-end positions.

## Recovery and completion

A full checkpoint stores the applied write-ahead log (WAL) frontier. In strict
mode recovery spends any ready update credit before applying the next row.
A restart can therefore take time before actors connect. Actors wait for
collection permission before warmup and release idle native sessions during
a budget wait. They refresh the complete policy when the coordinator generation
changes, even if the numeric version repeats. An already acknowledged retry
keeps its receipt. A new rollout tagged with an older generation or a future
version is rejected. Legacy spool files without a generation retain numeric
version checks.

Before actors connect to a new run, the coordinator writes a recovery checkpoint
even when `save_final_checkpoint` is false. Recovery checks the payload against
its stored receipt and rejects missing or altered data.

The coordinator closes admission, waits for in-flight submissions, and drains
the remaining acknowledged work before a normal final save. A late new
submission receives `admission_closed` and stays on the actor's spool.
`training_completed` is true on a full final checkpoint only after the target
is reached and no whole update or pending WAL row remains. Interrupts, milestones,
periodic saves and evaluation leaders carry false. Older checkpoints can lack
the flag. Resuming an earlier update in a directory with a newer full checkpoint
is rejected. Use the latest full checkpoint or a matching backup of the run
directory and journal.

Each successful restore emits `train/resumed`, including for an empty tail.
It links the prior and current metric segments and journal IDs, checkpoint
SHA-256, restore mode, WAL frontiers, and `counters_before` and `counters_after`.
The digest covers the stored file. A custom in-memory checkpoint codec can
leave it null. `distributed/wal_recovery.recovered_transitions` counts newly
applied rows' transitions. The legacy `transitions` field has the same delta.
Use `total_transitions` for the post-recovery global axis. The optional W&B
projection uses the chunk's ingest count for episode progress.

The local JSONL history identifies each episode and evaluation summary by
`journal_id`, `journal_row_id`, event name and zero-based `journal_position`.
During replay the coordinator scans the local history and fills only missing
records for those rows, marking them `recovered_from_wal`. For older records it
uses the cumulative episode index and the last evaluation index preceding a
summary. Reconstructed records stay local. Keep earlier segments because
pruned WAL rows cannot recreate missing historical data. Before appending,
the logger adds a newline to a complete final JSON object or saves an incomplete
tail as `events.<id>.partial` before truncating those bytes.

## Interpreting outcomes

Training `finish_rate` remains cumulative. `finish_rate_last_100` uses up to
100 recent training episodes, with the denominator in `finish_rate_window_episodes`.
Full checkpoints retain this window. A legacy checkpoint starts an empty
window and fresh classification counters. Training `trial_status` distinguishes
ordinary driving outcomes (`completed`, including a driving DNF), technical
interruptions (`interrupted`) and operator shutdown (`cancelled`).
`train/update.window_updates` gives the number of updates in the aggregation
window, including a partial window at clean shutdown or safe interruption.

Scheduled evaluations retain every planned slot. A warmup failure or an
earlier telemetry failure can leave later slots `not_started`. Their
`blocked_by` field describes the cause. An operator stop leaves the assignment
pending for a retry. The full-plan finish rate counts all slots, while
`finish_rate_valid` uses completed driving trials and `environment_availability`
reports their share of the plan. `telemetry_error_rate_started` uses only
started trials. A technically incomplete plan cannot promote a leader or
satisfy early stopping. Compare finish times only for measured finishes.
Report training and evaluation separately.

## Isolating a damaged legacy rollout

A failed recovery names its journal and row. Keep the original run intact.
For a stopped run, the optional offline
`trackmaniarl.distributed.journal_recovery.recovery_copy` helper accepts the
source SQLite path, a full distributed Torch checkpoint, a new destination
run directory, and an explicit `quarantine={row_id: payload_sha256_hex}`.
The digest must match both the chunk bytes and the original receipt.
Use the digest of the complete payload from `RolloutJournal.rows_after` in
a trusted backup. Only rows after the checkpoint are eligible. The helper
rejects pending evaluation work and identified evaluation rows.

The function returns the new checkpoint path. Keep the original configuration
and point the run's output directory at the copy. The new journal has a
separate identity. The branch also receives a fresh training identity when
the source has seed metadata. `recovery.json` records parent identities, the
checkpoint digest and every excluded row. Retrying an excluded receipt
fails explicitly. The source retains the original payloads and history.
Treat this branch as a separate experiment because quarantined transitions
and their associated update credit are absent.
