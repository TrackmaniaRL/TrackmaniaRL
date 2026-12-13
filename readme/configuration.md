# Configuration reference

Torch learners accept `components.learner.kwargs.execution.torch_threads`
(optional positive integer). It limits process-wide CPU intra-op parallelism,
including CPU work in a CUDA learner, before model setup. Omission preserves
the Torch default. Actor threads remain controlled separately by
`distributed.actor_execution.torch_threads`.

Local `train` and `resume` accept `--stop-file PATH`. Creating that file requests
normal shutdown without sending a console interrupt. Local asynchronous runs
stop the actor first, then drain accepted journal rows and earned learner
updates. A final checkpoint is saved only if `training.save_final_checkpoint`
is enabled. A stop file or Ctrl+C allows 60 seconds for the actor to exit,
then up to 1,200 seconds (20 minutes) to drain learner credit and save.
A natural end to collection has no fixed drain timeout. A stop file can
switch that wait to the bounded path. An actor failure or timeout requests
an immediate emergency stop with a 120-second learner grace period.
An unclean shutdown returns an error. Remove an existing stop file
before resuming. Check checkpoint completion before relying on it.

A RunSpec YAML file is the public runtime configuration boundary in 1.5.0.
Generated choices include `run.yaml`, `run-sac.yaml`, `run-redq.yaml`,
`run-tqc.yaml`, `run-sd-sac.yaml`, `run-ppo.yaml`, `run-ppo-vision.yaml`
and [two graph profiles](graph-recipes.md).
Each is parsed by
Pydantic as RunSpec 2.0, rejects unknown fields and NaN/Inf, then resolves each
`module:attribute` component from the local environment. It is executable
configuration: use only files and extension packages you trust.

Start with the [generated Trackmania project](quickstart.md#installation)
for a real run. The complete, game-free
[`builtin-smoke.yaml`](examples/builtin-smoke.yaml) is kept under test and can
be checked without Trackmania:

```bash
uv run trackmaniarl inspect-config readme/examples/builtin-smoke.yaml
uv run trackmaniarl validate readme/examples/builtin-smoke.yaml
```

`inspect-config` performs only safe YAML loading and RunSpec validation. It
prints every nested `class_path`, its YAML location and whether its module is
first-party or external, without importing any component. The command never
blocks a namespace and is not a sandbox. Review the output before using the
trusted `validate`, `train`, `learner` or `actor` paths.

Algorithm blocks belong under `components.*.kwargs`. See the
[algorithm support matrix](algorithms.md). Replay and recurrent constraints
have one canonical explanation in [Replay and sequences](replay-and-sequences.md),
and reward fields are derived in [Rewards](rewards.md).

## RunSpec root and components

| YAML path | Type, default | Contract |
| --- | --- | --- |
| `api_version` | literal `"2.0"`, required | Other API versions are rejected. |
| `run_id` | non-empty safe identifier, required | Names the immutable artifact directory. Start a new ID after a contract-changing edit. |
| `runtime` | `local`, `async` or null, null | Selects the single-process trainer or asynchronous learner and actor for `train` and `resume`. By default PPO runs locally and off-policy learners run asynchronously. Use `--local` for single-process training when the field is omitted. |
| `seed` | unsigned 32-bit integer, `0` | Seeds model construction, samplers and actors. An explicit `components.learner.kwargs.seed` overrides the learner seed only. |
| `artifacts_dir` | path, `artifacts` | Root for manifests, events, replay/WAL state and checkpoints. |
| `metadata` | mapping, `{}` | User attribution only, it does not alter training. Never put secrets here. |
| `components.learner` | `ComponentSpec`, required | Learner selected by `class_path`, its model contract must match `model_factory`. |
| `components.environment` | optional component | Required by `train`, Trackmania smoke and live evaluation, not required by offline validation. |
| `components.model_factory` | optional component | Required by built-in Torch learners unless the learner receives a model directly in Python. |
| `components.replay_store` | component, required | `InMemoryReplayStore(capacity=100000)` is the built-in bounded store. |
| `components.sampler` | component, required | Must support the requested `sequence_length` and learner lifecycle. |
| `components.feature_pipeline` | component, required | Owns observation transformation and batch collation. |
| `components.logger` | component, JSONL logger | Local events are authoritative. |
| `components.additional_loggers` | tuple, empty | Optional projections such as W&B, failures must not replace the local stream. |
| `components.checkpoint_codec` | component, `TorchCheckpointCodec` | Bounded Zstandard + `torch.load(weights_only=True)` checkpoint format. |
| `components.evaluator` | optional component | Mandatory when scheduled evaluation is enabled. |
| `training` | `TrainingSpec`, defaults below | Budgets, replay request shape, update ratio, checkpoints and evaluation stopping. |
| `distributed` | `DistributedSpec`, defaults below | Local/remote actor transport, durability, exploration and actor execution. |
| `evaluation` | suite or null, null | Versioned local maps and release acceptance thresholds. |

A component has exactly `class_path` and optional `kwargs`:

```yaml
components:
  replay_store:
    class_path: trackmaniarl.core.replay:InMemoryReplayStore
    kwargs: {capacity: 1000000}
```

Relative asset paths are resolved against the directory containing
`run.yaml`, not the caller's current working directory.

## `training`

| Field | Type, default | Unit/range and effect |
| --- | --- | --- |
| `total_transitions` | positive int, `10000` | PPO uses an exact divisible budget. Asynchronous off-policy training stops after reaching this target but accepts already durable whole chunks, so the final count can be higher, use the recorded count as the actual budget. |
| `max_episode_steps` | positive int, `2000` | Decision steps. Too small creates artificial truncations, too large delays episode-level diagnostics. |
| `batch_size` | positive int, `256` | Transitions or sequences per update. Memory grows roughly linearly. |
| `sequence_length` | positive int, `1` | Replay timesteps per sampled sequence. Values above one require sequence-capable replay and temporal learner support. |
| `n_step` | positive int, `1` | Bellman horizon. It must be smaller than `sequence_length` for recurrent replay, terminal stops bootstrap, truncation does not. |
| `gamma` | float, `0.99` | Discount in `[0,1]`. For first-party Trackmania rewards it must equal `components.environment.kwargs.config.reward_gamma`. |
| `beta` | float or null, null | Request-time PER importance exponent. When set, it overrides the sampler's constructor `beta`. |
| `reset_after_on_policy_rollout` | `false` | Reset the environment between completed on-policy rollouts when explicitly enabled; never carry stale collection state across an update. |
| `warmup_transitions` | int, `1000` | Initial transitions that earn no update credit. Later transitions earn credit even while replay waits for enough eligible samples. |
| `offline_pretrain_updates` | int, `0` | Updates performed from loaded demonstration replay before actors start. |
| `updates_per_transition` | finite float `>0`, `1.0` | Off-policy update-to-data ratio. High values improve reuse but amplify stale-policy and overfitting risk. |
| `checkpoint_interval_updates` | positive int or null, `1000` | Periodic exact-state checkpoint cadence, null disables periodic saves. |
| `checkpoint_keep_last` | positive int or null, null | Retains only the newest count within each checkpoint family after a successful save. Regular and evaluation-leader checkpoints are pruned independently, null disables pruning. |
| `evaluation_snapshot_keep_last` | positive int or null, 2 | Limit local evaluation snapshots separately; if `checkpoint_keep_last` is also set, the lower limit applies. Null disables this limit, but an existing checkpoint limit still applies. Existing snapshots present before bounded evaluation retention is first enabled are preserved. |
| `checkpoint_milestones` | increasing positive-int list, empty | Request immutable checkpoint copies at transition thresholds, each no larger than `total_transitions`. Saves occur at the first safe learner update after a threshold; filenames and JSON sidecars record the actual counters. Copies survive recovery retention. Resume never fabricates thresholds at or before its restored baseline. |
| `save_final_checkpoint` | bool, `true` | Atomically writes the latest complete state. A fresh asynchronous run also writes an initial recovery checkpoint before accepting rollouts. |
| `metrics_interval_updates` | positive int, `50` | Learner diagnostic cadence, it does not change optimization. |
| `per_beta_final` | `[0,1]` or null, null | Linear final PER beta, requires `training.beta`. |
| `per_beta_anneal_transitions` | positive int or null | Anneal duration, defaults to `total_transitions`. |
| `evaluate_every_episodes` | positive int or null | Schedules evaluation and therefore requires `components.evaluator`. |
| `evaluation_stop_min_finish_rate` | float `[0,1]` or null, null | Minimum finish rate for early stopping. Requires the next two stop fields, scheduled evaluation and an `evaluation` suite. |
| `evaluation_stop_median_s` | positive float or null, null | Maximum qualifying median finish time in seconds. It is evaluated only from finished trials. |
| `evaluation_stop_consecutive_batches` | positive int or null, null | Number of consecutive evaluation batches that must satisfy both thresholds before training stops. |
| `max_episode_artifacts` | positive int, `100` | Retention bound for compressed local episode artifacts. |

Scheduled distributed evaluation maintains two leaders. `best-eval-*` requires
the suite's `min_finish_rate` and any configured mean-time and step-time gates.
Without a `target_mean_s`, it ranks policies by finish rate, then lower median
finish time, then lower best finish time. When `target_mean_s` is configured,
it ranks by finish rate, then lower mean, then lower median. `fastest-eval-*`
ranks policies by lower best finish time first, then finish rate, then lower median finish time,
so it preserves the best individual completed lap even when its batch does not
pass the reliability threshold. When one batch improves both leaders, each
family writes its own exact-policy checkpoint. Promotion durability and
checkpoint retention are independent for the two families.

Scheduled **distributed** evaluation currently uses the actor's training
environment; it cannot switch maps. When an `evaluation` suite is configured,
it must contain exactly one map, and the environment factory must attest that
the training environment and feature pipeline use that map. The built-in
OpenPlanet and full QR factories check the configured UID, reward/geometry
assets and map checksum where available. OpenPlanet still requires the user to
load the map; its session verifies the UID on reset. A multi-map suite remains
available to the local `benchmark` evaluator, which evaluates each map separately.
Scheduled evaluation without an `evaluation` suite is unchanged.

Custom environment factories used with a scheduled suite must implement
`validate_scheduled_evaluation_map(map_spec, pipeline)`. The map paths are
resolved relative to the project; the method must raise if it cannot establish
that the environment and pipeline use the declared map. Returning without an
error is an assertion by the custom factory, not verification by the library.
Custom full QR native observation pipelines must also implement
`validate_scheduled_evaluation_map(map_spec)` and reject maps they cannot
attest. The factory checks the native pipeline both before the run and when it
creates an environment. The built-in graph and schematic vision pipelines are
checked against the pinned geometry. Custom pipeline hooks are assertions by
their implementations.

## `distributed`

All participants use the same resolved RunSpec fingerprint and a bearer token
of at least 32 characters from `token_env`. The token authenticates but does
not encrypt. Bind to loopback and use an encrypted tunnel.

| Field | Default | Unit/range and effect |
| --- | --- | --- |
| `port` | `8787` for `learner` | TCP port `1..65535`. The two-process local launcher uses an available loopback port if this field is omitted. Remote `--bind` overrides the learner address. |
| `rollout_chunk_transitions` | `128` | Maximum transitions per durable actor chunk. |
| `rollout_flush_s` | `2.0` | Seconds before a partial chunk is spooled. Lower values reduce latency but increase I/O/RPC overhead. |
| `policy_refresh_s` | `5.0` | Minimum seconds between ordinary actor snapshot pulls. |
| `heartbeat_s` / `actor_timeout_s` | `5.0` / `20.0` s | Liveness cadence and learner timeout, timeout should comfortably exceed heartbeat plus network jitter. |
| `actor_stall_timeout_s` | `null` or positive seconds | Optional actor-side collection watchdog. When no environment step completes within the limit, the actor stops and hard-exits after a 60 s grace period so an external launcher can restart it. |
| `max_inflight_chunks` | `4` | Parallel sender workers. Receipts make retries idempotent. |
| `spool_max_bytes` | `2147483648` | Per-actor durable backpressure cap. One encoded chunk must fit this cap. |
| `max_message_bytes` | `16777216` | Compressed and decompressed wire bound. |
| `soft_policy_lag_updates` / `hard_policy_lag_updates` | `1000` / `5000` | Refresh warning and rejection thresholds measured in learner updates. |
| `max_update_credit` | `512` | Caps accumulated learner update debt after bursts. |
| `strict_update_budget` | `false` | Preserve all earned credit and pause actors between episodes when the backlog reaches `max_update_credit` and sampling is possible. By default both runtimes cap credit at that limit. |
| `epsilon_profiles` | `[1,.4,.1,.02]` | Multipliers assigned by stable actor ID. Each value is in `[0,1]`. |
| `epsilon_start` / `epsilon_final` | `.5` / `.05` | Base epsilon schedule in `[0,1]`. |
| `epsilon_decay_transitions`, `epsilon_decay_updates` | `1500000`, null | Transition decay is the default, a positive update count switches the epsilon schedule axis to learner updates. |
| `actor_execution` | null | Optional actor replica `device`, `precision` and `torch_threads`, defaults remain CPU/float32 at this boundary. |
| `token_env` | `TRACKMANIARL_DISTRIBUTED_TOKEN` | Environment-variable name only. Values are never written into manifests. |

### Actor execution override

| Field | Default | Effect |
| --- | --- | --- |
| `device` | `cpu` | Actor replica backend: `auto`, `cuda`, `rocm`, `mps` or `cpu`. Keep remote actors on CPU unless policy inference is measured as the bottleneck. |
| `precision` | `float32` | Actor inference precision: `auto`, `bfloat16`, `float16` or `float32`, unsupported backend/precision pairs fail validation. |
| `torch_threads` | null | Optional positive intra-op thread count for the actor process. Null preserves Torch's process default. |

## `evaluation`

`evaluation` is a versioned local asset suite, not a random-seed benchmark.
`maps[]` contains `id`, `expected_map_uid` and a geometry or reward-points asset.
Map IDs are unique and every path is bound into evaluation provenance.

| Field | Default | Effect |
| --- | --- | --- |
| `name`, `version` | required strings | Human- and machine-readable suite identity. |
| `maps` | required, non-empty tuple | Immutable evaluation maps. Omit the entire `evaluation` section when no suite is configured. |
| `trials_per_map` | `1` | Closed-loop attempts per map. |
| `time_buckets_s` | `[40,38,36]` s | Positive strict finish-time thresholds used for rates. |
| `target_median_s` | null | Positive release target, BC's mandatory gate fails when absent unless `--report-only` is explicit. |
| `target_mean_s` | null | Optional positive mean-time target. When configured, reliable checkpoint promotion and the benchmark gate require the completed-lap mean to be strictly below it. |
| `max_step_race_time_ms` | null | Optional positive runtime-health target. Reliable promotion, the benchmark and soak verification require a finite, positive race-clock measurement for every evaluated control step and the largest observed step to be at most this value. It does not gate on render-rate packets discarded by latest-frame draining. |
| `min_finish_rate` | `.9` | Required fraction in `[0,1]`. |
| `reject_telemetry_skips` | `false` | Fail the entire benchmark if any trial skips producer frames or lacks complete valid skipped-frame measurements; keep every trial in the report. |

Each `maps[]` item has an immutable local asset identity:

| Field | Default | Effect |
| --- | --- | --- |
| `id` | required | Unique safe identifier used in evaluation results and artifact names. |
| `map_path` | null | Local `.Map.Gbx`; required with boundary geometry or checksum-bound reward points. Official campaign reward points may use live UID identity only. |
| `geometry_path` | null | Matching versioned boundary geometry. Configure exactly one of this and `reward_points_path`. |
| `reward_points_path` | null | Recorded 3D reward path without road boundaries. Its UID must match the live session; a local map checksum is optional when recording official campaign maps. |
| `expected_map_uid` | required | UID that the live session must report, a mismatch fails before driving. |

When a local benchmark uses `LidarFeaturePipeline` or `LidarVisionFeaturePipeline`
with reward points, LiDAR uses the geometry currently loaded by the pipeline.
The reward points and geometry must have the same map UID and nonempty matching
map checksums, and `map_path` must identify that map file. UID-only reward points
cannot establish this binding. In a multi-map suite, a `geometry_path` entry
switches the current geometry; a later reward-points entry can only reuse it for
the same map. For example, after switching from map A to geometry B, reward
points for A fail until geometry A is loaded again. Each suite entry is evaluated
in order and must have a unique ID.

## Trackmania environment

The paths below are under `components.environment.kwargs.config`.
Configure exactly one of `geometry_path` and `reward_points_path`. The latter
supports camera agents without recording track boundaries; it cannot supply
LiDAR observations, racing-line optimization or a reference pace profile.

The reward defaults use `max_projected_speed_mps: 278.0` and
`velocity_to_mps_scale: 1.0`; see the [reward reference](../docs/reward-function.md)
for their effects. Pace-reference projection also allows up to 278 m/s.

### Connection, controls and termination

| Field | Default | Unit/range and effect |
| --- | --- | --- |
| `host`, `port`, `session_port` | `127.0.0.1`, `9000`, `9001` | OpenPlanet telemetry/control and session endpoints. |
| `timeout_s`, `start_timeout_s`, `start_poll_s`, `reset_settle_s` | `10`, `15`, `.01`, `0` s | I/O timeout, start deadline, polling cadence and optional post-reset wait. |
| `start_race_time_ms` | `0` ms | Optional lower bound on the first observation after a detected restart. Timing alignment was not used in the V108 confirmation. |
| `countdown_throttle` | `true` | Hold full throttle, no brake and centered steering immediately after requesting a restart, throughout the countdown and initial policy inference. The first policy action replaces this command without an override. Release controls on reset failure and before recovery-menu confirmation. Set `false` to preserve historical neutral countdowns when reproducing an old run. |
| `confirm_finish_before_reset` | `true` | Send Enter before reset for normal play result screens, set `false` when School Mode requires editor validation. |
| `restart_input` | `gamepad` | With gamepad driving, use its Give Up binding, `keyboard` Delete, or the `editor_validation` Delete/Improve sequence. |
| `action_repeat_frames` | `4` | Native telemetry frames per decision, `1..20`. Must be `1` when `decision_interval_ms` is set. |
| `decision_interval_ms` | null | Physical decision grid `(0,250]` ms. The generated Trackmania template uses 50 ms and repeat 1. |
| `control_backend` | `gamepad` | `gamepad` preserves analog controls, `keyboard` digitizes them. |
| `steering_curve_path` | null | Measured stick-to-steer curve from `track check-steering`; the gamepad sends the stick that produces each requested steer. |
| `compact_action_ids` | null | Explicit subset of the 78-action brake-tap table, model and BC IDs must match exactly. |
| `position_indices`, `velocity_indices` | protocol defaults | Three unique telemetry indices each. |
| `expected_map_uid` | null | Optional active-map UID assertion for training/smoke. Configure it for every release run. |
| `crash_distance` | `25` m | Distance threshold for off-track failure. |
| `finish_progress` | `0.995`, range `(0,1]` | Required accepted lap fraction before finish UI can end the episode successfully. |
| `no_progress_steps` | `200` decisions | Consecutive stall limit. Cadence changes alter elapsed time, so retune intentionally. |
| `slow_progress_window_steps` | `80` decisions | Rolling progress window, at least two. |
| `minimum_progress_per_window_m` | `2` m | Required arc progress in the rolling window. |
| `minimum_finish_steps` | `50` decisions | Prevents start/finish false positives. |
| `nearest_forward_points`, `nearest_backward_points` | `500`, `10` | Local projection search window. Too small loses fast motion, too large increases folded-track ambiguity. |
| `limit_progress_by_kinematics` | `true` | Caps reward progress by measured displacement and elapsed-time speed bounds. Disable only for an adapter with intentional teleport/reset semantics, this is independent of the feature-pipeline switch below. |
| `maximum_race_time_s` | null | Optional physical timeout. `TrajectoryReward` treats it as the natural `time_limit` terminal and applies `terminal_failure_penalty`, transport/game interruption is a truncation instead. |

Reward fields in this same mapping are listed with equations and ranges in
[Rewards](rewards.md).

### Demonstration timing

| Field | Default | Contract |
| --- | --- | --- |
| `demonstration_action_lead_ms` | `0`, range `[0,250]` ms | Chooses a future expert label on race time, it is manual and constant, not an estimator. |
| `demonstration_control_aggregation` | `false` | Integrates controls over each `decision_interval_ms` window, then quantizes. Requires gamepad and an explicit decision interval. |

See the [imitation timing procedure](imitation-learning.md#timing-and-latency-calibration)
before changing either field.

## Lidar feature pipeline

These paths are under `components.feature_pipeline.kwargs.config` for
`LidarFeaturePipeline`.

| Field | Default | Unit/range and effect |
| --- | --- | --- |
| `geometry_path` | required | Versioned boundary asset, `expected_map_uid` fails closed on the wrong map. |
| `samples_per_side` | `60` | At least 2 lookahead samples per boundary. |
| `max_distance_m` | `300` m | Normalization/clipping distance. Too small saturates, too large compresses useful variation. |
| `history_length` | `1` | Left-padded online frame history. Keep it `1` when replay sequences already provide temporal context. |
| `include_track_relative` | `false` | Adds progress/lateral/heading/projected-velocity fields. |
| `include_control_inputs` | `true` | Adds current steer/gas/brake. BC normally sets false, otherwise it must mask current controls to prevent target leakage. |
| `mask_current_control_inputs` | `false` | Zeros current controls and requires them to be present. |
| `local_velocity_features` | `false` | Rotates velocity into car coordinates, required by horizontal BC reflection. |
| `use_racing_line` | `false` | Uses the asset racing line instead of reward center where supported. |
| `max_speed_mps`, `velocity_to_mps_scale` | `80`, `1` | Physical speed normalization and native velocity-unit conversion. |
| `max_time_delta_s` | `1` s | Rejects stale finite-difference dynamics. |
| `limit_progress_by_kinematics` | `false` | Opt-in physical bound for feature progress projection. Reward projection has the independent environment setting above. |
| `nearest_forward_points`, `nearest_backward_points` | `128`, `10` | Feature projection search window. |
| `pace_reference_path`, `pace_debt_clip_s` | null, `10` s | Optional compatible human reference and clipped debt features. |
| `reference_speed_offsets_m` | `[0,20,40,80]` m | Future reference-speed lookaheads, ignored without a pace profile. |
| `include_racing_line_channels` | `false` | Adds two racing-line lidar channels. |
| `include_finish_channels` | `false` | Adds two finish-relative lidar channels. |
| `include_dynamics` | `false` | Adds elapsed time, yaw rate and local acceleration. |
| `include_goal_features` | `false` | Adds 14 finish-gate geometry features. |

Model `telemetry_dim`, `lidar_channels`, history layout and feature output must
match exactly. `validate` executes a synthetic update to catch these contracts.

## Built-in learner `kwargs`

The tables below name every stable learner option accepted below
`components.learner.kwargs`. The runtime supplies `model_factory` from
`components.model_factory` and `seed` from the RunSpec root unless they are
explicitly overridden. `base_dir` is also supplied to the discrete learner for
relative warm-start paths. Prefer the RunSpec fields so one value remains
authoritative.

### `DiscreteValueLearner`

| Field | Default | Effect and constraint |
| --- | --- | --- |
| `learning_rate` | `1e-4` | Main optimizer rate, positive. |
| `fraction_learning_rate` | `1e-7` | Separate FQF proposal optimizer rate, positive and ignored by non-FQF strategies. |
| `target_update_interval` | `1000` | Hard-copy cadence when `target_tau` is zero, positive. |
| `target_tau` | `0.0` | Polyak coefficient in `[0,1]`, a positive value updates every learner step. |
| `gradient_clip_norm` / `fraction_gradient_clip_norm` | `10` / `10` | Positive main and FQF gradient-norm caps. |
| `burn_in` | `0` | Recurrent prefix positions used only to reconstruct state, non-negative and below `training.sequence_length`. |
| `exploration_epsilon` | `0.1` | Standalone policy epsilon in `[0,1]`, distributed actors apply their assigned profile to the runtime schedule. |
| `policy_action_ids` | null | Unique non-negative global action IDs allowed by the policy, model output and environment mapping must agree. |
| `online_quantile_distortion` / `evaluation_quantile_distortion` | `neutral` / `neutral` | `neutral` or `upper_cvar`, controls action selection, not the TD target distribution. |
| `upper_cvar_alpha` | `0.25` | Upper-tail mass in `(0,1]` used by either `upper_cvar` distortion. |
| `value_rescaling` | `false` | Applies the signed-square-root transform and its inverse around value targets. |
| `adaptive_gradient_clipper` | null | Optional `ComponentSpec` for `AdaptiveGradientClipper`, replaces the fixed main clip and is checkpointed. |
| `diagnostics_interval_updates` | `100` | Positive cadence for detailed Q, TD, return and action-distribution metrics. |
| `objectives` | empty | Ordered `ComponentSpec` sequence of auxiliary value objectives, their weighted losses add to TD loss. |
| `action_selector` | null | Optional custom action-selection component, it must preserve the configured action mask and value contract. |
| `model_initialization_checkpoint` | null | Warm-start checkpoint path, resolved relative to `run.yaml`, this is not resume. |
| `warm_start_submodules` | `[encoder, temporal]` | Named model prefixes eligible for transfer. |
| `warm_start_required_tensors` | empty | Exact tensor names that must be present and shape-compatible. |
| `freeze_warm_start_during_offline_pretraining` | `false` | Freezes transferred parameters only during the configured demonstration pretraining phase. |
| `execution` | null | Torch device, precision and determinism policy described below. |

Built-in auxiliary objectives accept: `DemonstrationMarginObjective(margin=0.8,
weight=1.0, steering_switch_weight=1.0)`,
`DemonstrationCrossEntropyObjective(weight=1.0, steering_switch_weight=1.0)` and
`PolicyAnchorObjective(weight=1.0)`. All values are non-negative. A switch
weight above one emphasizes demonstration positions where the steering bin
changes, while one preserves uniform weighting. The policy anchor requires a
custom batch producer for `policy_anchor_q_values`.

#### FQF regression rules

The generated FQF configuration uses `LearnedFractionStrategy` and averages
quantile-Huber losses over all pairs (`uniform-pairs-v1`). To run the experimental
`weighted-target-v1` variant, change the strategy class path to
`trackmaniarl.models.strategies:TargetWeightedFractionStrategy` and keep its existing
arguments. Each predicted quantile integrates losses using the detached target
interval masses. The prediction axis retains an arithmetic mean. Replay priorities
and the fraction proposal objective keep their existing definitions.

Use separate runs for the two strategies. The execution manifest records the rule
and checkpoint fingerprints distinguish the classes. Neither rule establishes
equivalence to a historical experiment labeled FQF*.

### SAC, REDQ, TQC and stable discrete SAC

Use `training.n_step: 1` and `training.sequence_length: 1` for all four.
Base SD-SAC is supported. REDQ has reported map finishes and remains a research
implementation pending independent benchmark verification. Its actor interval
counts critic updates. Divide actual `actor_updates` and `critic_updates`
separately by accepted transitions to measure achieved update rates.
See the [learner matrix](algorithms.md) before choosing a variant.

| Learner/field | Default | Effect and constraint |
| --- | --- | --- |
| all: `learning_rate` | `3e-4` | Actor, critic and learned-temperature optimizer rate, positive. |
| all: `target_tau` | `0.005` | Polyak coefficient in `(0,1]`. |
| all: `entropy_coefficient` | `0.2` | Positive fixed value or initial learned alpha. |
| SAC/TQC/SD-SAC: `target_entropy` | null | Desired policy entropy, null derives the continuous target from action width and uses the learner default for discrete SAC. |
| SAC/TQC/SD-SAC: `learn_entropy_coefficient` | `true` | Enables checkpointed log-alpha optimization, false keeps alpha fixed. |
| REDQ: `target_subset_size` | `2` | Positive number of target critics sampled, cannot exceed ensemble size. |
| REDQ: `policy_update_interval` | `20` | Positive critic updates between actor updates. |
| TQC: `top_quantiles_to_drop_per_critic` | `2` | Non-negative global upper-quantile truncation per critic, cannot remove every target quantile. |
| SD-SAC: `q_clip_epsilon` | `0.5` | Finite positive critic-target clipping width. Zero freezes the clipped target branch; it does not disable clipping and is rejected. |
| SD-SAC: `entropy_penalty_coefficient` | `0.5` | Non-negative entropy-change penalty weight. |
| SD-SAC: `actor_learning_rate` | null | Actor optimizer rate; null inherits `learning_rate`. Preserved in evaluated-policy checkpoints. |
| SD-SAC: `entropy_learning_rate` | null | Independent log-alpha optimizer rate; null inherits `learning_rate`. |
| SD-SAC: `entropy_coefficient_min`, `entropy_coefficient_max` | null | Optional positive alpha bounds; initial alpha must be inside them. Temperatures must remain finite and positive in float32, including learned log/exp round trips. Learned log-alpha is projected after each update. No bounds are imposed by default. |
| SD-SAC: `actor_objective` | `sac` | Canonical objective, or explicit experimental `soft_q_forward_kl` (detached soft-Q cross-entropy). The variant requires `actor.log_probabilities`. It does not establish critic accuracy or useful driving. |
| SD-SAC: `actor_temperature` | `learned` | `learned` builds the actor target with the scalar alpha. Explicit experimental `entropy_matched` solves a per-state temperature so the detached soft-Q target has exactly `target_entropy`; the target is then invariant to the scale and offset of Q. States whose exact ties at the maximum already exceed the target are reported, not solved. Requires `actor_objective: soft_q_forward_kl`, a `target_entropy` below `log(action_count)`, `learn_entropy_coefficient: false` and an explicit `backup_entropy_coefficient`. The actor's own entropy can differ from the target's. This changes the original SD-SAC objective; it does not establish critic accuracy or useful driving. |
| SD-SAC: `backup_entropy_coefficient` | null | Fixed non-negative entropy coefficient in the critic's soft backup; null uses the update alpha. `0` backs up the expected Q under the current policy. Independent of `actor_temperature`; evaluate the two separately. |
| SD-SAC: `entropy_penalty_reference` | `target_policy` | Entropy anchor uses target actor, or `behavior` for stored replay entropies. Historical behavior entropy may differ greatly from the current target. |
| SD-SAC: `terminal_value_loss_coefficient` | `0` | Explicit experimental regression to known true-terminal rewards, normalized over terminal samples. This reweights sparse terminals; coefficient 1 adds about 256 times the ordinary per-row gradient when one terminal occurs in a batch of 256. It is not a proven driving correction. Truncations are excluded. |
| all: `execution` | null | Torch device, precision and determinism policy described below. |

For a controlled SD-SAC comparison, start with the generated telemetry RunSpec.
Its default target is `0.98 * ln(action_count)`, about 4.269575 nats for 78 actions.
The entropy bonus in the backup uses the current alpha and replay uses PER.
The generated `run-sd-sac-comparison-v1.yaml` experiment sets `components.learner.kwargs.target_entropy`
to `0.8` nats and `components.learner.kwargs.backup_entropy_coefficient` to `0.01`.
It uses `trackmaniarl.core.replay:UniformSampler` without the PER beta schedule
and has its own run ID.
These three settings describe a comparison only. Historical runs require their
original resolved configuration, checkpoints and evaluation records.

SAC-family feature pipelines may collate observations and next observations as
one tensor or as a homogeneous tensor PyTree (for example, a mapping of image
and telemetry tensors). The supplied actor and critics must accept that same
structure. Scalar critics may return `[B]` or `[B,1]`. Other shapes fail before
loss computation. TQC critics must return a non-empty `[B,Q]` matrix.

### `ProximalPolicyOptimization`

The factories in `trackmaniarl.trackmania.actor_critic` are also exported from
`trackmaniarl.trackmania`. `TelemetrySacModelFactory`, `TelemetryRedqModelFactory`
and `TelemetryDiscreteSacModelFactory` accept `input_dim=33` and `hidden_dim=256`,
both positive. REDQ also accepts `critic_count=10`, at least two and not less than
the learner's target subset. Discrete SAC accepts `action_count=78`, at least two.
Changing this count requires exactly the same compact action table in the environment.
Each actor and critic owns independent encoder parameters. SAC and REDQ actors
bound gas and brake to `[0, 1]` and steering to `[-1, 1]`. These factories consume
`TelemetryFeaturePipeline` output, not lidar mappings or camera stacks.

PPO uses local on-policy collection with `OnPolicySequenceSampler`. Set `n_step: 1`,
choose a fixed rollout `sequence_length` and make `total_transitions` divisible by
that length. The replay store capacity must hold a full rollout. `batch_size: 1`
describes the rollout batch, while `minibatch_size` below controls optimizer steps.
The on-policy trainer updates once per fresh rollout, so `warmup_transitions`, PER
and `updates_per_transition` do not schedule PPO updates.

| Field | Default | Effect and constraint |
| --- | --- | --- |
| `learning_rate` | `3e-4` | Initial optimizer rate before linear annealing, positive. |
| `clip_epsilon` / `value_clip_epsilon` | `0.2` / `0.2` | Policy-ratio and value-change clips, each strictly between zero and one. |
| `gae_lambda` | `0.95` | GAE coefficient in `[0,1]`. |
| `entropy_coefficient` / `value_coefficient` | `0.01` / `0.5` | Non-negative entropy bonus and value-loss weights. |
| `max_gradient_norm` | `0.5` | Positive gradient-norm cap. |
| `update_epochs` | `10` | Positive passes over each on-policy rollout. |
| `minibatch_size` | `256` | Positive optimization minibatch size. |
| `target_kl` | `0.02` | Positive early-stop threshold, null disables KL stopping. |
| `normalize_observations` / `normalize_rewards` | `true` / `true` | Enables checkpointed running normalization. |
| `observation_clip` / `reward_clip` | `10` / `10` | Positive post-normalization absolute clips. |
| `execution` | null | Torch device, precision and determinism policy described below. |

## Camera component configuration

The [vision guide](vision.md) explains the complete frame and PPO update flow.
These component options configure the image path. Defaults are library defaults.

| Component and option | Default | Meaning |
| --- | --- | --- |
| `VisionFeaturePipeline.kwargs.config.width` / `height` | `84` / `84` | Resized image dimensions, each at least 8 pixels |
| `VisionFeaturePipeline.kwargs.config.grayscale` | `true` | Convert RGB to one luminance channel before stacking |
| `VisionFeaturePipeline.kwargs.config.frame_stack` | `4` | Consecutive images concatenated into channels, at least one |
| `VisionPpoModelFactory.kwargs.channels` | `4` | Must equal frame count times channels per frame |
| `VisionPpoModelFactory.kwargs.hidden_dim` | `256` | CNN embedding width for actor and value branches |
| `VisionEnvironmentFactory.kwargs.config` | required | Standard Trackmania environment and reward options |
| `VisionEnvironmentFactory.kwargs.capture.left` / `top` | `0` / `0` | Desktop rectangle origin in pixels, negative coordinates are allowed |
| `VisionEnvironmentFactory.kwargs.capture.width` / `height` | `1280` / `720` | Positive capture dimensions before resizing |

The bundled vision PPO configuration sets `normalize_observations: false` because
the feature pipeline already scales pixels to `[0,1]`. Set model channels together
with grayscale and frame-stack settings. Offline validation catches model/input
shape mismatches without opening a screen capture session.

## Torch execution and stability

Built-in learner `kwargs.execution` accepts `device` (`auto`, `cuda`, `rocm`,
`mps`, `cpu`), `precision` (`auto`, `bfloat16`, `float16`, `float32`),
and `deterministic`. Defaults are auto/auto with deterministic execution. Each
initialized process segment appends its resolved backend, precision and scaler
to `manifest-attempts.jsonl`. `manifest.json` remains the config identity.

With gradient scaling enabled, a non-finite gradient triggers a retry of the
same backward pass at a lower scale. The learner checks both FQF parameter
groups before stepping either optimizer. After eight failed attempts it raises
`FloatingPointError`. No update is counted for a rejected first step. Later
phases such as a SAC actor step can fail after an earlier optimizer has already
advanced. Discard that in-memory learner and resume a complete checkpoint
after diagnosing a persistent overflow. Retries retain the current forward
graph and can increase peak memory.

Optional `AdaptiveGradientClipper` is applied after AMP unscaling and
before `optimizer.step`. Its EMA/warmup state is checkpointed. Its constructor
is `decay=0.995` (`[0,1)`), `warmup_steps=100` (non-negative) and
`clip_factor=2.0` (positive). Optional
[SimBaV2](https://arxiv.org/abs/2502.15280) and
[Mamba](https://arxiv.org/abs/2312.00752) blocks remain opt-in reusable model
components. Their presence does not reproduce the papers' full experiment
setups. Change one configuration variable at a time and compare against an
identical seeded baseline.

`SimbaV2Backbone` requires `input_dim` and `hidden_dim` and accepts
`block_count=2`, `expansion=4` and `input_shift=1.0`. Dimensions and expansion
must be positive. Block count is non-negative. A custom learner using it must
call `project_hyperspherical_weights(model)` after each optimizer step. The
built-in discrete learner performs that projection automatically.

## CLI boundary

```text
trackmaniarl init DIRECTORY [--template starter|trackmania]
trackmaniarl inspect-config RUN.yaml
trackmaniarl validate RUN.yaml
trackmaniarl train RUN.yaml [--local] [--model-initialization-checkpoint CHECKPOINT]
trackmaniarl resume RUN.yaml CHECKPOINT [--local | --reset-replay]
trackmaniarl learner RUN.yaml --bind 127.0.0.1:8787
trackmaniarl actor RUN.yaml --connect 127.0.0.1:8787 [--actor-id ID]
trackmaniarl smoke RUN.yaml --transitions 100
trackmaniarl benchmark RUN.yaml CHECKPOINT [--target-mean SECONDS] [--max-step-race-time-ms MILLIS]
trackmaniarl recovery-finetune RUN.yaml CHECKPOINT --recovery FILE_OR_DIRECTORY
trackmaniarl track record-recovery OUTPUT --config RUN.yaml --checkpoint CHECKPOINT
```

Use `trackmaniarl COMMAND --help` as the syntax authority. The
[Trackmania guide](trackmania.md), [imitation guide](imitation-learning.md)
and [algorithm matrix](algorithms.md) list specialized commands.
