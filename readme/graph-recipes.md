# Graph QR-DQN and IQN

Start with graph-qr-v1 for one-step QR-DQN with uniform replay.
Switching to graph-iqn-v1 changes the quantile head and strategy while keeping the
graph, action table, reward profile and training budget fixed. Both recipes
start from random weights without demonstrations or a reference trajectory.
For a first CPU run without the game, use `trackmaniarl recipe cpu-dqn-v1 run.yaml`.

## Prepare one map

`trackmaniarl init my-agent --template trackmania` includes both graph files.
To copy them into an existing project with TrackmaniaRL installed, run

```bash
trackmaniarl recipe graph-qr-v1 run-graph-qr-v1.yaml
trackmaniarl recipe graph-iqn-v1 run-graph-iqn-v1.yaml
```

Follow the [map setup guide](quickstart.md#configure-a-map) to save the map
and both boundary recordings. Replace `YOUR_MAP_UID` with the UID from
`trackmaniarl track check` when you build the geometry.

```bash
trackmaniarl track build-geometry assets/my-map.geometry.npz --left assets/my-map-left.npy --right assets/my-map-right.npy --map-uid YOUR_MAP_UID --map-path maps/my-map.Map.Gbx
```

Replace all three occurrences of `REPLACE_WITH_YOUR_MAP_UID` in the YAML you
will use. The environment, graph features and evaluation suite must agree.
Paths are relative to the project configuration. Validate before opening a
training session. Validation uses synthetic telemetry and a temporary run.

```bash
trackmaniarl validate run-graph-qr-v1.yaml
```

The actor uses CPU. Copied recipes use automatic learner selection and
float32. Generated projects set the learner device at `init` time. Set `components.learner.kwargs.execution.device` to `cpu` for a CPU-only
check. A V5 frame contains 361 float32 values, or 1,444 bytes. Budget memory for
a million observations plus replay indices, next observations, metadata and
checkpointing. Reduce `components.replay_store.kwargs.capacity` before starting
if needed and record the changed capacity when comparing results.

## Train, resume and benchmark

The following commands control the game. Follow [Trackmania setup](trackmania.md)
and open your map in validation mode. The recipes use gamepad controls and
50 ms decisions.

```bash
trackmaniarl track check --config run-graph-qr-v1.yaml
trackmaniarl train run-graph-qr-v1.yaml
```

To resume, use a full checkpoint that exists in your run directory. Keep the
original configuration and code. Use the actual filename in place of
`CHECKPOINT.pt`.

```bash
trackmaniarl resume run-graph-qr-v1.yaml artifacts/graph-qr-v1/checkpoints/CHECKPOINT.pt
```

The default evaluation is manual. Benchmark a frozen checkpoint on the same
map. To evaluate during training, set `training.evaluate_every_episodes` to a
positive cadence before starting. The scheduled evaluator checks the map and
the loaded boundary geometry against the pinned assets.

```bash
trackmaniarl benchmark run-graph-qr-v1.yaml artifacts/graph-qr-v1/checkpoints/CHECKPOINT.pt --trials 30 --min-finish-rate 1
```

Report finish count over all attempts, finish-time statistics, telemetry skips,
maximum decision gap and checkpoint identity. Repeated trials of one policy
measure that policy. To compare learning across seeds, train independent runs
with distinct `seed` and `run_id` values.

## What to inspect

- **Start.** In the first 50 decisions, compare `start/gas_only_fraction`,
  `start/brake_only_fraction`, `start/both_fraction`, `start/coast_fraction`
  and `start/brake_tap_fraction` with `start/pedal_samples` and
  `start/first_progress_s`. A brake tap counts as braking.
- **Exploration.** Compare `start/global_fraction` and `start/greedy_fraction`
  with `start/selection_samples`. The async actor uses global random actions
  with epsilon decaying from 0.30 to 0.01 over 500,000 transitions.
- **Reward.** Inspect `reward/progress`, `reward/projected_velocity`,
  `reward/time`, `reward/collision` and `reward/terminal` separately.
  Compare reward with actual map progress and finishes.

## Versioned contracts

Both YAML files use the supported `trackmaniarl.recipes.graph` imports.
`BoundaryGraphFeaturePipelineV5` turns 33 telemetry fields and the track
boundaries into physics (60), track (3 × 88), context (29) and recovery (8)
tensors. Reset the pipeline at each episode boundary when using it directly.
`BatchedIncidentEncoder` applies the V6 encoder to frames or batches with
matching leading dimensions. Its learned recovery correction starts at zero
and is gated by both retained speed deficit and decaying incident memory.

The identity temporal core passes through 192 features. Each dueling head
evaluates 64 quantiles for each of the 78 brake-tap actions. QR-DQN uses fixed
midpoints. IQN samples fractions for training and targets, then uses deterministic
midpoints for evaluation. Both train on batches of 256 with discount 0.995,
learning rate 0.0001 and a hard target copy every 1,000 updates. The budget is
8,192,000 transitions with 10,000 warm-up transitions and 0.25 updates per
transition.

The [historical TrackmaniaRL 1.2.12 configuration](https://trackmaniarl.github.io/TrackmaniaRL/assets/tmrl-test-qr-s17.yaml)
used a campaign-local encoder import, CUDA learning, a local steering curve,
editor-validation restarts and a map-specific 35-second reward target.
The v1 recipes use package imports, device selection, standard gamepad
steering and restarts, and no time-target bonus. The historical lap times
belong to separately trained weights. The generated `run.yaml` remains a
distinct lidar IQN profile with prioritized replay and a three-step target.

## Progress on adjacent sections

Both packaged recipes enable `limit_progress_by_kinematics`. The nearest-point
search can see a later section of a folded track within its forward window.
When the nearest point lies beyond the motion budget, the reward searches the
reachable part of the track again. Crossing into the return lane at a hairpin
can otherwise earn progress for lateral movement alone. A displacement above
the configured speed limit times the bounded elapsed time earns no progress
on that step and clears fractional motion credit. Check the speed units and
sample interval when configuring custom telemetry. Without race timestamps
the bound uses the configured maximum time delta. The bound cannot detect
every shortcut, especially if two sections are close along the route too.
Record the configuration in comparisons with earlier runs.
