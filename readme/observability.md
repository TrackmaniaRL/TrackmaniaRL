# Observability and W&B

After resume, global transition/update counters retain their original meaning.
`segment_transitions` and `segment_elapsed_s` describe only the current process
segment; `cumulative_transitions_per_s` is their ratio, not global transitions
divided by the new process uptime. The first metric window uses the actual number
of updates since resume rather than assuming a full reporting interval.

Discrete value learners report `gradients/norm` before clipping. Without adaptive
clipping, `debug/gradient_clipped_fraction` is a per-update indicator and
`debug/gradient_clip_coefficient` is the applied hard-clip scale. Averaging the
indicators gives a clipping fraction; thresholding an average norm does not.
Adaptive clipping retains its separate `gradients/adaptive_*` diagnostics.

Distributed actor episode summaries include `timing/actor_{phase}_ms_mean` and
`timing/actor_{phase}_ms_max` for `environment`, `preprocessing`, `diagnostics` and
`bookkeeping`. Environment time includes controller/telemetry waits; preprocessing
times the observation pipeline; diagnostics times policy/control statistics;
bookkeeping includes transition snapshots, reward accounting and any spool flush.
These CPU wall times require no GPU synchronization or extra telemetry connection.
They are separate from policy inference and do not add up to all episode overhead.
The reported `timing/step_race_over_100ms_fraction` uses valid race-time samples;
`timing/step_race_invalid_measurements` counts missing, zero, negative or non-finite
samples separately. These diagnostics do not impose an evaluation threshold.

Every run writes `artifacts/<run-id>/events.jsonl`. This local stream is the
complete audit record and remains available when W&B is disabled or unavailable.
W&B is an optional, bounded projection of that stream: it keeps metrics that
answer a training or operations question and omits high-cardinality detail.

Configuration passed to remote trackers is recursively redacted for keys whose
names contain `key`, `token`, `secret` or `password`. Do not place secrets under
misleading names. The asynchronous adapter has a bounded queue. Remote failure
does not stop training and `health/tracker_dropped_events` plus
`health/tracker_worker_errors` expose incomplete remote telemetry.

Configure it under `components.additional_loggers` with these kwargs:

| Field | Default | Effect |
| --- | --- | --- |
| `project` | required | W&B project name. |
| `entity` | null | Optional W&B account or team. |
| `queue_size` | `10000` | Positive bounded asynchronous event queue. A full queue drops remote projections and increments health counters, local JSONL remains complete. |
| `attempt_id` | generated UUID | Optional explicit process-segment identity. |
| `resumed_from` | null | Optional checkpoint or prior-attempt attribution. |
| `run_dir`, `run_id`, `config` | runtime supplied | Artifact location, stable run group and recursively redacted RunSpec. Do not duplicate these in YAML. |

Set `WANDB_API_KEY` in the environment before starting TrackmaniaRL. It is never
a component kwarg and must not be committed. The W&B tracker does not load a
project `.env` file automatically.

## Semantic axes

W&B's internal `_step` is transport bookkeeping, not a training clock.
TrackmaniaRL defines these custom axes with `define_metric` and includes the
matching axis value in every projected event:

| Axis | Advances when | Use it for |
| --- | --- | --- |
| `trainer/update` | an optimizer update is completed | loss, gradients, replay and learner timing |
| `env/transitions` | accepted transitions enter the run | collection, lag, queues and effective UTD |
| `env/episode` | a training episode summary is accepted | return, progress, safety and exploration |
| `eval/batch` | a deterministic evaluation batch completes | policy quality and release gates |
| `runtime/elapsed_s` | wall time since this process segment started | health and resource incidents |

A resumed run starts a new W&B attempt in the stable `group=<run_id>`. The
attempt ID and optional source checkpoint are stored in configuration. This
keeps segments comparable without pretending that two process lifetimes form
one uninterrupted time series.

## Default workspace

Build one saved view with six sections. Keep W&B's native CPU, RAM, disk,
network, GPU utilization and device-memory panels in the System section. Do not
duplicate them as application metrics.

1. **Evaluation outcome** — `evaluation/finish_rate`,
   `evaluation/finish_time_median_s`, `evaluation/failure_progress_median_pct`
   and `evaluation/collision_detected_rate`, all on `eval/batch`.
2. **Training episodes** — `episode/return`, `episode/progress_pct`,
   `episode/finish_time_s`, termination indicators and
   `episode/exploration_epsilon`, all on `env/episode`.
3. **Learning stability** — total/objective losses, gradient norm and clipping,
   TD-error scale, Q/target scale and action entropy on `trainer/update`.
4. **Data pipeline** — transitions/s, updates/s, throughput ratio, update
   backlog, replay fill, policy lag and queue delay.
5. **Timing** — replay sample/wait, host-to-device, forward, backward,
   optimizer, policy publication and checkpoint snapshot durations.
6. **Health** — active actors, spool bytes, actor timeouts, rejected rollouts,
   WAL recovery/errors, checkpoint completion/failure and tracker drops.

Use raw points or a short moving median for incident diagnosis. Add a longer
moving average only as a second series. Smoothing must not replace the raw
signal because it can hide stalls and non-finite spikes.

## Metric catalogue

The frequency below describes remote W&B projection. The complete neutral
payload, including per-progress-bin diagnostics, remains in local JSONL.

### Starts and unfinished runs

Compare training and frozen-policy evaluation separately. In the first 50
decisions of each episode, `start/gas_only_fraction`, `start/brake_only_fraction`,
`start/both_fraction` and `start/coast_fraction` partition commands with both
pedals recorded. An intensity of at least 0.5 counts as pressed. A brake tap
counts as braking and also appears in `start/brake_tap_fraction`. Check
`start/pedal_samples` before interpreting a short or interrupted start.

The discrete value policy reports `start/greedy_fraction`,
`start/neighbor_fraction`, `start/global_fraction` and `start/held_fraction`
over `start/selection_samples`. These count the selected branch before action
stabilization. A neighbor changes the steering bin by at most one while keeping
the pedal mode. A global draw can still choose the greedy action. Missing
selector evidence stays null, including for continuous policies.

`start/first_progress_step` counts decisions through the first positive
`progress_pct` in the episode. `start/first_progress_s` is the race-clock
reading at that decision, if available. `start/reached_one_pct` records whether
the car reached 1% progress within the first 50 decisions. This is a diagnostic
threshold, independent of the reward and termination rules.

Track `peak_progress_pct` alongside final `progress_pct` and termination.
Frozen-policy batches summarize the distribution of per-trial peaks with
`peak_progress_median_pct` and `peak_progress_p90_pct` (linear interpolation),
plus departure rate and median time to first progress. Check the corresponding
`*_trials` counts. A legacy trial with only final progress supplies no peak.
W&B prefixes these episode metrics with `episode/` and replaces inner slashes
with underscores.

DNFs have no logged finish time. A batch with no finishes or incomplete race
clock evidence reports null finish times. Check `race_clock_finishes` against
`finished_trials`. Time-based early stopping and both evaluated policy leader
files require a positive matching race clock for every finish. Legacy records
without `finish_time_source` can still describe completion rates.

### Evaluation and episodes

| Metric | Unit and frequency | Interpretation and decision |
| --- | --- | --- |
| `evaluation/trials`, `evaluation/finished_trials` | count per evaluation batch | Establish sample size before acting on a rate. |
| `evaluation/finish_rate` | fraction per evaluation batch | Primary reliability outcome, compare only identical maps, seeds and trial counts. |
| `evaluation/finish_time_median_s` | seconds per batch, finishes only | Primary pace outcome, never treat zero as a fast finish. |
| `evaluation/finish_time_mean_s`, `evaluation/finish_time_best_s` | seconds per batch, finishes only | Detect heavy tails and preserve the best observed deterministic run. |
| `evaluation/failure_progress_mean_pct`, `evaluation/failure_progress_median_pct`, `evaluation/failure_progress_best_pct` | percent per batch | Only completed trials without a finish and with measured progress contribute. No eligible trials gives null. |
| `evaluation/failure_progress_trials` | count per distributed batch | Denominator for failure progress after excluding technical interruptions, cancellations and missing measurements. |
| `evaluation/collision_rate`, `evaluation/collision_detected_rate` | fraction of distributed trials | The historical `collision_rate` counts trials with at least one collision penalty after cooldown. The detected rate counts trials with any raw detection, including those during cooldown. Each rate is null unless every step of every trial supplied the corresponding measurement. |
| `evaluation/collision_signal_observed_steps`, `evaluation/collision_signal_coverage_complete` | steps and flag | Check raw sensor coverage before comparing collision rates. Keyboard controllers have no rumble sensor. Older summaries without coverage data cannot establish a zero rate. |
| `evaluation/off_track_rate`, `evaluation/telemetry_error_rate` | fraction per batch | Separate unsafe policy behavior from integration failure. Any telemetry error requires investigation before comparing policy quality. |
| `evaluation/projected_velocity_ratio_mean` | ratio per batch | Detect systematic under-speed or an invalid pace reference. |
| `evaluation/q_margin_start_mean` | value units per batch | Track confidence at the common start state, a scale jump without outcome gain can indicate value drift. |
| `evaluation/policy_version` | update index per batch | Binds results to the exact evaluated snapshot. |
| `evaluation/action_latency_ms` | milliseconds per policy step | Measures only `policy.act`, it is not physical controller-to-engine latency. |
| `evaluation/controller_apply_ms`, `evaluation/telemetry_wait_ms` | milliseconds per step | Splits the local controller backend call from the subsequent wait for an accepted telemetry frame. Neither is an engine acknowledgement. |
| `evaluation/control_brake_tap_fraction` | fraction per batch | Fraction of evaluated actions that used the synchronous 10 ms brake pulse, interpret it with controller timing and recovery outcomes. |
| `evaluation/step_race_time_ms_p99`, `evaluation/step_race_time_ms_max` | milliseconds per batch | Conservative physical race-clock cadence across trials. The optional runtime gate bounds the maximum, this, rather than discarded render packets, detects missed decision ticks. |
| `evaluation/step_race_time_measurement_count`, `evaluation/step_race_time_measurements_valid` | count and 0/1 per batch | Timing-evidence coverage. When the runtime gate is configured, it fails closed unless every evaluated control step supplied a finite, positive race-clock measurement and `measurements_valid=1`. |
| `evaluation/telemetry_skipped_frames_total`, `evaluation/telemetry_skipped_frames_mean`, `evaluation/telemetry_skipped_frames_max`, `evaluation/telemetry_steps_with_skipped_frames_fraction` | frames and fraction per batch | Quantifies complete OpenPlanet frames discarded by latest-frame draining, trailing packet fragments are not counted. |
| `episode/return` | reward per episode | Training signal only, compare with evaluation rather than optimizing the chart in isolation. |
| `episode/progress_pct`, `episode/progress_m` | percent and metres per episode | Shows whether failures move farther along the track. |
| `episode/duration_s`, `episode/race_time_s`, `episode/finish_time_s` | seconds per episode | Diagnose stalls and pace. `finish_time_s` is meaningful only when `episode/finished=1`. |
| `episode/best_finish_time_s` | seconds per episode, after the first finish | Cumulative minimum completed training lap, retained across failed episodes. This is a training record, not the final checkpoint's evaluation score. |
| `episode/finished` | 0/1 per episode | Training finish rate input. Use deterministic evaluation for release decisions. |
| `episode/termination_no_progress`, `episode/termination_slow_progress`, `episode/termination_off_track`, `episode/termination_max_steps`, `episode/termination_telemetry_error` | 0/1 per episode | Reason-coded failure distribution. Telemetry errors are system incidents, not policy failures. |
| `episode/collision_count` | count per episode | Safety proxy, inspect together with pace and finish rate. |
| `episode/exploration_epsilon`, `episode/policy_version` | fraction and update index per episode | Explains behavior changes and detects stale actor policies. |
| `episode/q_margin_mean`, `episode/q_margin_min`, `episode/q_margin_start_mean` | value units per episode | Detect ambiguous action choice and collapsing value separation. |
| `episode/velocity_ratio_mean` | ratio per episode | Compares projected velocity with the configured reference. |
| `episode/timing_policy_inference_ms_mean`, `episode/timing_policy_inference_ms_max` | milliseconds per episode | Actor latency, sustained maxima near the environment tick budget make collection actor-bound. |
| `episode/timing_step_race_ms_p99`, `episode/timing_step_race_ms_max` | milliseconds per episode | Physical race-clock cadence, use this to distinguish a real actor/game stall from render packets intentionally superseded by a newer frame. |
| `episode/controller_apply_ms_mean`, `episode/controller_apply_ms_max`, `episode/telemetry_wait_ms_mean`, `episode/telemetry_wait_ms_max` | milliseconds per episode | Separates time inside the controller backend from time waiting for the accepted telemetry frame. |
| `episode/telemetry_skipped_frames_total`, `episode/telemetry_skipped_frames_mean`, `episode/telemetry_skipped_frames_max`, `episode/telemetry_steps_with_skipped_frames_fraction` | frames and fraction per episode | Detects producer/consumer cadence mismatch without treating a partial network packet as a dropped frame. |
| `episode/telemetry_error` | count/fraction per episode | Non-zero means integration health must be fixed before evaluating policy quality. |

A true apply-to-engine measurement would require a new signed OpenPlanet
protocol carrying command sequence IDs, timestamps and an acknowledgement.
Current timing metrics deliberately make no such claim.

### Learner and replay

| Metric | Unit and frequency | Interpretation and decision |
| --- | --- | --- |
| `learner/actor_updates`, `learner/critic_updates` | completed optimizer steps per REDQ reporting window | Sum each series over the same transition range. One joint critic ensemble step counts once. |
| `learner/loss_actor_per_update` | mean over actual REDQ actor steps | Missing when the actor did not step. Compare it with the actor count and policy lag. |
| `learner/loss_<objective>` | objective units per metrics window | Algorithm-specific optimization loss. Check finiteness and trends, absolute scales are not comparable across objectives. |
| `learner/gradients_norm`, `learner/gradient_norm`, `learner/gradient_norm_max` | L2 norm per window | Detect explosions or vanishing gradients relative to the run's own baseline. |
| `learner/gradients_fraction_norm` | L2 norm per FQF window | Confirms the fraction proposal network receives an isolated gradient. |
| `learner/gradients_adaptive_ema_norm`, `learner/gradients_adaptive_coefficient`, `learner/gradients_adaptive_clipped` | norm, multiplier and 0/1 per window | Shows AdaptiveGradientClipper state, persistent clipping near 1 needs learning-rate or objective inspection. |
| `learner/gradient_clipped_fraction`, `learner/gradient_clip_coefficient` | fraction and multiplier per window | Quantifies fixed clipping rather than merely reporting a threshold. |
| `learner/td_abs_mean`, `learner/td_abs_max` | value units per window | Drives PER and exposes isolated extreme targets. |
| `learner/q_selected_mean`, `learner/q_selected_max`, `learner/q_selected_abs_max`, `learner/q_selected_std_mean` | value units per window | Detects value-scale drift and loss of distributional spread. |
| `learner/target_mean`, `learner/target_abs_max`, `learner/target_std_mean` | value units per window | Separates target instability from online-network instability. |
| `learner/reward_mean`, `learner/reward_abs_max` | reward units per window | Detects reward-pipeline changes or outliers. |
| `learner/action_entropy`, `learner/action_unique_fraction` | nats and fraction per window | Detects action collapse, interpret against the configured action mask and exploration schedule. |
| `learner/importance_weight_mean`, `learner/importance_weight_min` | fraction per PER window | Shows how strongly importance correction changes effective samples. |
| `learner/demonstration_action_accuracy` | fraction per demo window | Monitors supervised compatibility of demo samples without replacing closed-loop evaluation. |
| `replay/size`, `replay/fill_fraction` | transitions and fraction per window | Determines warm-up/fill state and whether eviction pressure is expected. |
| `replay/per_beta` | fraction per window | Confirms the configured importance-sampling schedule. |

### Pipeline, timing and system health

| Metric | Unit and frequency | Interpretation and decision |
| --- | --- | --- |
| `performance/transitions_per_s`, `performance/cumulative_transitions_per_s` | transitions/s per window | Current and lifetime actor throughput. A drop with stable learner speed is actor/integration-bound. |
| `performance/updates_per_s`, `performance/target_updates_per_s`, `performance/update_throughput_ratio` | updates/s and ratio per window | A ratio below 1 with growing backlog means the learner cannot meet configured UTD. |
| `pipeline/update_credit`, `pipeline/update_backlog_s` | owed updates and seconds per window | Measures training debt. Sustained growth is actionable even when GPU utilization looks high. |
| `pipeline/rollout_queue_depth`, `pipeline/queue_delay_s` | chunks and seconds per window | Detects ingestion backpressure and stale experience. |
| `pipeline/policy_lag_updates`, `pipeline/policy_version` | updates per window/event | Detects actors running stale snapshots, compare with configured soft/hard limits. |
| `pipeline/utd` | updates/transition per window | Effective update-to-data ratio, compare with the requested ratio after warm-up. |
| `performance/replay_sample_s`, `performance/replay_wait_s`, `performance/learner_update_s` | seconds per window | Splits input preparation from GPU work. `replay_wait_s > learner_update_s` is input-bound. |
| `performance/host_to_device_s`, `performance/forward_s`, `performance/backward_s`, `performance/gradient_clip_s`, `performance/optimizer_s` | seconds per window | Locates learner-side stalls and host/device synchronization. |
| `performance/policy_publish_s`, `performance/checkpoint_snapshot_s`, `performance/logging_s` | seconds per event/window | Finds periodic pauses caused by snapshots, persistence or telemetry. |
| `system/torch_cuda_memory_bytes` | bytes per window | PyTorch-allocated memory, use W&B native metrics for total device memory and utilization. |
| `health/active_actors`, `health/spool_bytes` | count and bytes per window | No active actor or monotonically growing spool is a collection/transport incident. |
| `health/actor_timeouts`, `health/max_heartbeat_age_s` | cumulative count and seconds per incident | Compare age with `heartbeat_s` and `actor_timeout_s`. |
| `health/rollouts_rejected`, `health/wal_errors`, `health/wal_recoveries` | cumulative counts per incident | Any increase requires reason-coded local-event inspection before trusting the run. |
| `health/wal_pending_rows`, `health/wal_pending_payload_bytes`, `health/wal_receipt_rows`, `health/wal_database_bytes`, `health/wal_bytes` | rows and bytes per metrics window | Shows unconsumed rollout pressure, durable idempotency receipts, the SQLite database size and its separate `-wal` file size. Size is observed rather than capped. |
| `health/checkpoints_queued`, `health/checkpoints_completed`, `health/checkpoint_failures` | cumulative counts per event | A queued checkpoint without completion is not a durable recovery point. |
| `health/tracker_dropped_events`, `health/tracker_worker_errors` | cumulative counts per window | Non-zero means W&B is incomplete, local JSONL remains authoritative. |
| `health/run_failures` | cumulative count per incident | Marks the W&B attempt failed and closes it with non-zero exit status. |

### Behavior cloning

`imitation_train/{loss,accuracy,balanced_accuracy,learning_rate}` and
`imitation_validation/{loss,accuracy,balanced_accuracy,weighted_accuracy,transition_accuracy,steering_accuracy,steering_transition_accuracy,intervention_accuracy,student_disagreement_accuracy,control_score,learning_rate,best}`
are logged on `trainer/update`. Counts and per-action recall remain in local
JSONL because they create high-cardinality W&B series. For camera BC,
`imitation_validation/masked_accuracy` measures predictions under the
deployment mask. Per-lap values remain local. Promotion still depends
on the closed-loop `bc-benchmark`, not supervised accuracy alone.

## Incident signals

A completed off-policy run with no optimizer steps and less than one unit
of update credit emits a warning and `train/no_updates`. The W&B projection
counts these events under `health/zero_update_runs`. Check the recorded
transition count, warmup, update ratio and pending credit. If at least one
whole update is owed but replay cannot supply a valid batch, training fails
with eligibility and episode-length diagnostics. A high reward during
collection alone does not demonstrate learning.

Configure alerts or external monitors from these explicit conditions:

- no new `env/transitions` for longer than the environment reset budget.
- `health/max_heartbeat_age_s > 2 × heartbeat_s`, critical at
  `actor_timeout_s`.
- any telemetry error, WAL error, checkpoint failure, non-finite learner value
  or rejected rollout.
- policy lag beyond the configured soft limit, critical beyond the hard limit.
- update credit growing for five consecutive metric windows.
- queued checkpoint without a matching completion event.
- tracker drops or worker errors greater than zero.
- a finish-rate regression only after the configured evaluation trial count,
  never from a single training episode.

There is no universal gradient-norm or loss threshold across algorithms and
reward scales. Establish a seeded healthy baseline, alert on non-finite values
immediately and treat sustained deviations together with outcome metrics.

References: [W&B custom axes](https://docs.wandb.ai/models/track/log/customize-logging-axes),
[system metrics](https://docs.wandb.ai/models/ref/python/experiments/system-metrics),
and [alerts](https://docs.wandb.ai/models/runs/alert).
