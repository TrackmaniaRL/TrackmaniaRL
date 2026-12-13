# Train with actors on multiple computers

One learner can train an off-policy model while multiple Trackmania actors collect
rollouts asynchronously on separate computers. This workflow supports the
distributed algorithms in the [algorithm matrix](algorithms.md), including IQN
and SAC. PPO uses [local on-policy training](vision.md).

## Choose how to start a run

On one computer, `trackmaniarl train run.yaml` starts the off-policy learner
and actor together. When `distributed.port` is omitted, the operating system
assigns an available loopback port. The actor waits for the learner to bind
before connecting. To use a fixed port, set it explicitly in the YAML.

For a single-process training loop, set `runtime: local` or use
`trackmaniarl train run.yaml --local`. This calls the Python `fit` API and
requires no actor endpoint. Use the same runtime for resume. Demonstration
import and `--reset-replay` require the asynchronous runtime.

The following instructions start each process separately on different machines.

## Prepare every machine

1. Use Python 3.12 and the same TrackmaniaRL version on the learner and actors.
   The generated Trackmania project includes the `distributed` extra; other
   projects must install `trackmaniarl[distributed]`.
2. Copy the same `run.yaml`, custom model/feature code, map, geometry and any
   configured pace-reference assets to every machine. Asset directories may be
   in different locations, but their contents and the resolved run fingerprint
   must match. Run `uv run trackmaniarl validate run.yaml` on each machine.
3. On each actor machine, complete the [game and map setup](quickstart.md), open
   the configured map and run `uv run trackmaniarl track check --config run.yaml`.
   The learner needs the matching configuration and assets but does not need a
   running game.
4. Generate one token and save the same value in an ignored `.env` file next to
   `run.yaml` on every machine. Keep it private and use at least 32 characters:

   ```powershell
   uv run python -c "print(__import__('secrets').token_urlsafe(32))"
   ```

   Each `.env` file needs `TRACKMANIARL_DISTRIBUTED_TOKEN=YOUR_TOKEN` unless
   `distributed.token_env` in the RunSpec names a different variable.

## Start the learner

On the training computer, run:

```powershell
uv run trackmaniarl learner run.yaml --bind 127.0.0.1:8787
```

The learner owns replay, model updates, policy snapshots and checkpoints. It
accepts only a loopback bind. Port `8787` is the default; choose another port
consistently if it is occupied.

## Connect and start each actor

From **each actor computer**, open a separate terminal and forward its local
port 8787 to the learner through SSH:

```powershell
ssh -N -L 8787:127.0.0.1:8787 USER@LEARNER_HOST
```

The learner host must run an SSH server reachable from the actor. Keep this
terminal open. A WireGuard or equivalent encrypted tunnel is also suitable;
the gRPC bearer token authenticates requests but does not encrypt traffic.

In another terminal on each actor computer, run the actor with a unique, stable
ID (for example `desktop-a` and `desktop-b`):

```powershell
uv run trackmaniarl actor run.yaml --connect 127.0.0.1:8787 --actor-id desktop-a
```

Each actor drives its own local game, persists rollout chunks before sending
them, and periodically pulls the learner's latest policy. Run the same commands
with a different actor ID on each additional computer.

## Update budget and policy lag

For off-policy training, the first `training.warmup_transitions` accepted
transitions earn no credit. Each later transition earns
`training.updates_per_transition` updates, including fractions. Both local
and asynchronous trainers spend whole credits when replay can supply the
requested batch, sequence lengths and bootstrap horizons. By default, pending
credit is capped at `distributed.max_update_credit`. With
`distributed.strict_update_budget: true`, credit accumulates without a cap.
Actors may pause between episodes so the learner can catch up. They can still
collect while replay needs more eligible transitions.

Each actor keeps the policy version and exploration setting it selected at
episode start for all chunks of that episode. The learner publishes changes
on its refresh timer, including when it has spent all credit. Reaching the
hard lag threshold triggers publication immediately. A newer policy becomes
active at the next episode boundary. Check rejected chunks and policy lag
when choosing an update rate for long episodes.

## Recover an asynchronous run

1. Keep the latest completed `checkpoints/distributed-update-*.pt` together
   with the same run's `distributed/rollouts.sqlite3`. Back up the entire run
   directory with the processes stopped, including any SQLite `-wal` and
   `-shm` files. Keep each actor's spool with its original actor ID.
2. Restart the learner with `trackmaniarl learner run.yaml --checkpoint PATH`
   and reconnect actors. For the two-process launcher use
   `trackmaniarl resume run.yaml PATH`. Use the original configuration, assets
   and code. Pending actor `.rollout` files and numeric `.tmp` files belong
   to that run. Let the original version recover and drain them before
   upgrading. Renaming or discarding them can lose accepted training data.
3. Check restore and checkpoint completion events. A full restore checks the
   journal identity and applied row number, then replays later durable rows.
   The journal can retire rows after a successful full checkpoint. Older
   checkpoints, including milestone copies, can become too old for the current
   journal. Use a matching backup in that case.

A fresh online learner and a `learner_only` restore write a recovery
baseline after any offline pretraining and before accepting rollouts. Allow
time and disk space for this snapshot at startup. An interruption during
ingest or a partial optimizer step preserves the last completed checkpoint.
An oversized checkpoint fails before replacing that file or pruning journal
rows. The baseline is written even when `training.save_final_checkpoint` is false.

Full resume checks receipt continuity against SQLite's last assigned row,
then compares the saved session sequences with the applied WAL prefix.
Quarantined payloads retain their receipts. New checkpoints also bind the
journal position to the training counters with a digest. If these checks
fail, preserve the original files and restore a matching backup. A complete
rollback of both files to an earlier consistent backup cannot be detected
without an independent record of later acknowledgements.

Use the `best-eval-*` family for the reliable evaluated policy and
`fastest-eval-*` for the fastest evaluated policy. A leader's evaluated weights
can predate its separate training state. Prefer the latest full
`distributed-update-*` checkpoint to continue optimization.

New runs record a unique `training_run_id` and the effective learner
`training_seed`. A full resume preserves that identity, optimizer state,
replay, pending update credit and saved random streams, including REDQ target
selection. Live game state, actor scheduling and in-flight episodes cannot be
reconstructed bit for bit.

## If an actor cannot connect

- `UNAVAILABLE`: check the SSH tunnel, learner process and matching ports.
- `UNAUTHENTICATED`: check that every machine reads the same token from its
  environment or `.env` beside `run.yaml`.
- `FAILED_PRECONDITION` with a fingerprint mismatch: compare TrackmaniaRL and
  custom code versions, the RunSpec, geometry and pace-reference contents.

See [runtime architecture](architecture.md) for rollout durability and policy
publication, and [configuration](configuration.md#distributed) for refresh,
heartbeat, chunk and actor execution settings.
