# Replay, n-step returns and recurrent sequences

Configure replay in RunSpec. `InMemoryReplayStore` stores transitions and
links steps within an episode. The sampler selects eligible IDs for a
`TrainingBatch`, and the learner can return priority updates. You can switch
between uniform, prioritized, recurrent and demonstration-aware sampling
without changing the environment.

See [algorithms](algorithms.md) for learner compatibility and
[configuration](configuration.md) for the complete field reference.

<p align="center">
  <img src="../docs/diagrams/replay-sequence-preview.svg" alt="Replay sequence window with burn-in, learning positions, n-step targets and sequence priority" width="900">
</p>

[Editable diagram](../docs/diagrams/replay-sequence.excalidraw) ·
[local preview](../docs/diagrams/replay-sequence-preview.html)

## Replay choices

| Sampler | Selection | Sequences | Priority feedback | Typical use |
| --- | --- | --- | --- | --- |
| `UniformSampler` | Uniform without replacement from complete n-step starts | `sequence_length=1` only | Ignored | Feed-forward baseline and smoke tests |
| `PrioritizedSampler` | Proportional PER with replacement, optional uniform mixture and expert strata | Yes, with `InMemoryReplayStore` | Applied | Recommended value-learning replay |
| `SequenceSampler` | Uniform complete contiguous windows without replacement | Required, length at least 2 | Ignored | Recurrent ablation without PER |
| `DemoMixSampler` | Explicit bounded demo/online counts without replacement | `sequence_length=1` only | Ignored | Simple demonstration mixing |
| `OnPolicySequenceSampler` | Latest complete contiguous rollout | Yes, batch size 1, n-step 1 | Ignored | PPO only |

`InMemoryReplayStore` is a fixed-capacity ring with stable transition IDs,
episode and step links, an incremental eligibility index and an append revision.
Demonstration transitions are protected from ordinary online eviction. A store
whose capacity cannot keep them safely raises instead of silently deleting
them.

### When learning can start

After `warmup_transitions` accepted online transitions, the learner earns
`updates_per_transition` for each additional one. Replay readiness controls
when the learner can spend that credit. The built-in samplers check actual
usable starts, histories and demonstration quotas without advancing the RNG.
Overlapping windows count separately. For example, seven linked rows ending in
a terminal step can supply four length-four windows. Six unfinished rows from
three actors can supply zero three-step targets.

Offline pretraining checks the same eligibility rules without online warmup.
Strict actor backpressure waits for a drawable batch before pausing collection.
If a complete run ends with at least one earned update still pending, training
raises a replay starvation error with eligible counts, the longest resident
episode fragment and outstanding credit. A budget entirely within warmup
collects data only. An explicit stop may leave credit for the next resume.

Both CLI validation and `validate_resolved_run` create disposable components
with local logging. Synthetic rows, demonstration flags, learner updates and
the test checkpoint stay separate from the training run.

## N-step targets and boundaries

For a start transition `t`, the materialized return is

```text
G_t^(n) = r_t + gamma * r_(t+1) + ... + gamma^(k-1) * r_(t+k-1)
target  = G_t^(n) + bootstrap_discount * V(s_(t+k))
```

where `k <= n`. A true terminal sets the bootstrap discount to zero. A
truncation ends the stored episode but retains the bootstrap convention carried
by the transition batch. A horizon may end early at either boundary and never
continues into the next episode. A non-terminal start is eligible only when its
required continuation exists. This prevents a still-arriving rollout tail from
being trained as if it were terminal.

`training.n_step` is a positive integer and `training.gamma` is in `[0, 1]`.
For sequence learning, runtime validation requires
`n_step < sequence_length`. N-step return construction and the learner use the
same gamma from the `BatchRequest`.

### Store and sampler constructor reference

| Component | `kwargs` | Effect |
| --- | --- | --- |
| `InMemoryReplayStore` | `capacity=100000` | Positive number of resident transitions. FIFO eviction preserves protected demonstrations only while they occupy less than half the store. |
| `UniformSampler` | `seed=RunSpec.seed` | Uniform eligible transition sampling. The runtime injects the feature pipeline and seed. |
| `SequenceSampler` | `sequence_length` required, `seed=RunSpec.seed` | Uniform full-history windows. Its length must equal `training.sequence_length`. |
| `OnPolicySequenceSampler` | `seed=RunSpec.seed` | Consumes each complete PPO rollout once and rejects ordinary off-policy batches. |
| `DemoMixSampler` | `min_demo_fraction=0`, `max_demo_fraction=1`, `seed=RunSpec.seed` | Bounds the per-batch demonstration fraction, requires `0 <= min <= max <= 1` and supports only single-step replay. |
| `PrioritizedSampler` | fields below, `seed=RunSpec.seed` | Proportional PER, optional uniform mixing, elite boost and expert stratification, supports single steps and full recurrent histories. |

Do not put `pipeline` in YAML. The runtime injects the configured feature
pipeline into every sampler that declares that constructor parameter.

## Proportional prioritized replay

TrackmaniaRL implements proportional [Prioritized Experience
Replay](https://arxiv.org/abs/1511.05952). After priority feedback `delta_i`,

```text
p_i = abs(delta_i) + priority_epsilon
q_i = p_i ** alpha
P_PER(i) = q_i / sum_j(q_j)
P(i) = (1 - uniform_mix) * P_PER(i) + uniform_mix / N
w_i = (N * P(i)) ** (-beta)
w_i_normalized = w_i / max_batch(w)
```

| Parameter | Type/default | Meaning and failure mode |
| --- | --- | --- |
| `components.sampler.kwargs.alpha` | float, `0.6` | Priority exponent. `0` is uniform, a large value concentrates training on few samples. Must be non-negative. |
| `components.sampler.kwargs.beta` | float, `0.4` | Importance exponent in `[0, 1]`. Zero gives unit weights and one uses inverse draw probabilities before normalization. |
| `components.sampler.kwargs.priority_epsilon` | float, `1e-6` | Positive floor added after absolute value, keeping every active item sampleable. |
| `components.sampler.kwargs.uniform_mix` | float, `0.0` | Probability-mixture weight in `[0, 1]`, prevents complete priority concentration but weakens prioritization. |
| `training.beta` | float or null, `null` | Per-run override. When set, it takes precedence over sampler `beta` in every batch. |
| `training.per_beta_final` | float or null, `null` | Final beta in `[0, 1]`, requires `training.beta`. |
| `training.per_beta_anneal_transitions` | positive int or null | Linear annealing duration. If omitted, `total_transitions` is used. |

The value regression and critic losses divide the weighted sum by the sampled
weight sum. This self-normalized estimate can be biased at finite batch size
even at `beta=1`. A one-item batch always has weight one. SAC, TQC and REDQ actor
losses, the value learner's demonstration loss and the fraction proposal loss
do not use these weights. `batch.metadata["sampling_probabilities"]` contains
the actual per-draw probabilities, including the mixture and stratum factors.
An experiment targeting an unbiased uniform loss can average
`loss_i / (N * P(i))` across draws when every eligible ID has positive support.

New eligible transitions receive the largest accepted priority seen so far.
Feedback for an evicted ID leaves that maximum unchanged. The sampler saves
its RNG and priorities. The built-in replay index rebuilds from resident IDs
using a fixed-order float64 sum tree, so tree mass is independent of the order
of prior feedback. Version 1.5 also injects the run seed into both PER and
DemoMix unless explicitly overridden. These changes can alter earlier traces.

For a sequence, `DiscreteValueLearner` aggregates valid absolute TD errors as

```text
sequence_priority = 0.9 * max(abs(TD)) + 0.1 * mean(abs(TD))
```

and assigns that value to the transition ID at the final position of the
sampled history window. The max term keeps rare large errors visible while the
mean term represents the rest of the window. Masks exclude non-learning
positions from both statistics.

### Elite and expert controls

These parameters affect sampling. Rewards stay unchanged.

The built-in store retains a finished episode's pace while any of its rows
remain in replay. A label that arrives before the first row waits in a
separate cache with at most `capacity` episode IDs. A new label evicts the
least recently labeled pending ID when the cache is full. Checkpoints
preserve the remaining labels and their order.

| Parameter | Default | Exact effect |
| --- | --- | --- |
| `elite_time_s` | `null` | A transition whose `sampling/projected_lap_time_s` is at most this threshold is elite. Positive seconds. |
| `elite_priority_boost` | `1.0` | Multiplies elite proportional weight after `p ** alpha`, must be at least 1. |
| `expert_demo_time_s` | `null` | A demo transition at or below this projected-lap threshold enters the expert stratum. Positive seconds. |
| `expert_fraction` | `0.0` | The expert count is `round(batch_size * expert_fraction)`. A positive quota requires an eligible expert before training. PER samples with replacement and allows an all-expert pool during pretraining. |
| `expert_fraction_final` | `null` | Optional final forced expert fraction. Configure it together with `expert_fraction_anneal_transitions`. |
| `expert_fraction_anneal_transitions` | `null` | Number of collected online transitions over which the forced fraction changes linearly from `expert_fraction` to `expert_fraction_final`. |

Elite boosting composes with `uniform_mix`. When expert stratification is
active, each stratum mixes its own proportional and uniform draws. The reported
sampling probability includes the selected stratum fraction on both incremental
and fallback stores.
As soon as the rounded quota reaches zero, ordinary PER resumes across all
eligible rows, including protected demonstrations. A quota equal to the full
batch excludes non-experts from the sampling support.

`DemoMixSampler` uses only `info["is_demo"]` to identify demonstrations.
It selects as many eligible demonstrations as possible up to
`floor(max_demo_fraction * batch_size)` and requires at least
`ceil(min_demo_fraction * batch_size)`. Missing required demonstrations fail
startup. An incomplete online pool keeps collection active. With the built-in
store, eligibility is cached by store, revision and horizon. A restore rebuilds
the pools in FIFO ID order so the RNG sees the same sequence of candidates.
For asynchronous online collection, replay capacity must exceed twice the
number of imported demonstrations. Actors can submit a complete episode or
chunk beyond the nominal target. The learner checks this bound before opening
the actor server and reserves space for pending writes before acknowledging
each chunk. Offline-only pretraining does not need this extra space.

Custom feature pipelines must implement any optional `replay_info` hook as
a deterministic, side-effect-free projection. The built-in replay checks the
projected metadata before acknowledging a chunk and regenerates it during
ingest or recovery.

Use PER's expert stratum when priority learning and a fixed expert proportion
are both required.

## Recurrent sequence contract

`training.sequence_length` is the replay time dimension. Off-policy sequence
samplers reconstruct contiguous histories within each episode.

- Linked IDs can interleave across actors and arrive out of order.
- `episode_id` is present and unchanged.
- Use either numbered or unnumbered steps throughout each named episode.
  Numbered steps increment by one along a link. The actor protocol accepts
  earlier steps arriving after the endpoint, but rejects steps beyond it.
  The endpoint stays known until the episode leaves replay, including when
  its final step was evicted before the earlier steps arrived. New checkpoints
  preserve that boundary. Older checkpoints can only restore recorded boundaries.
  The local store also supports disconnected fragments with distinct step
  numbers after an endpoint. History and returns never cross that boundary.
  Existing steps remain protected against duplicates, including on restore.
- The preceding transition is neither terminal nor truncated.
- Every learning position has its complete n-step horizon.

By default both samplers require a full history. The camera GRU example sets
`PrioritizedSampler.allow_padded_history=true`. With this option the sampler
can repeat the first observation on the left only when the earliest linked
row is step zero. Eviction never creates a new episode start. The
`(batch, time)` masks mark padded positions false. Bootstrap histories have
their own `next_observation_masks` after shifting by the actual horizon.

For sequence PER, `metadata["demo_flags"]` and the optional
`metadata["expert_demo_flags"]` follow the flattened batch-major transition
order (batch size × sequence length). Apply the learning mask and burn-in
before computing a demonstration loss. For one flag per sampled sequence use
`anchor_demo_flags` and `anchor_expert_demo_flags` instead. Each anchor refers
to the final position, which determines the sampling quota and receives
priority feedback.

For capacity planning, 100,000 grayscale 160 × 90 frames plus 23 float32
vehicle fields require about 1.35 GiB for observation columns alone. Leave room
for indices, next-state overrides and checkpoint snapshots. Recurrent PER
gathers the input histories and bootstrap suffixes in one owned read, then
executes user collation outside the replay lock.

`components.learner.kwargs.burn_in` reconstructs temporal context on the prefix
without training through it. It must satisfy

```text
0 <= burn_in < training.sequence_length
training.n_step < training.sequence_length
```

The final window position remains a learning anchor with its own materialized
n-step target. Intermediate learning positions stop before the unavailable
right edge. GRU and Mamba temporal cores reconstruct state from the sampled
observations. Recurrent state is not stored in replay.

`components.feature_pipeline.kwargs.config.history_length` and replay sequences are
two different ways to supply history. Runtime validation rejects both values
above one because that would stack a history of histories. For GRU/Mamba replay
set feature `history_length: 1`. For a feed-forward model using a fixed feature
stack keep `training.sequence_length: 1`.

## R2D2-style scope

The project provides **R2D2-style recurrent replay**, not a complete
implementation of [Recurrent Experience Replay in Distributed Reinforcement
Learning](https://willdabney.com/publication/r2d2/).

Implemented similarities include distributed actors, complete recurrent replay
windows, burn-in, n-step targets, sequence-level max/mean priorities, policy
version metadata and soft/hard policy-lag controls. Important differences are:

- recurrent states are reconstructed from observations rather than stored.
- overlap arises from sampled windows rather than a fixed actor unroll schedule.
- the priority mixture is `0.9 max + 0.1 mean`, not claimed paper equivalence.
- signed-square-root value rescaling is available as an opt-in learner setting,
  but the package does not claim the paper's complete rescaling setup.
- actor and learner scheduling, network architecture and optimizer defaults are
  TrackmaniaRL contracts rather than the paper's exact configuration.

Use that narrower name in experiment reports and record the full RunSpec.

## Configuration recipes

The following are RunSpec fragments. Start from the validated
`readme/examples/builtin-smoke.yaml` or generated Trackmania RunSpec and replace
the shown sections.

### Feed-forward IQN or FQF with PER

```yaml
components:
  replay_store:
    class_path: trackmaniarl.core.replay:InMemoryReplayStore
    kwargs: {capacity: 1000000}
  sampler:
    class_path: trackmaniarl.core.replay:PrioritizedSampler
    kwargs:
      alpha: 0.6
      beta: 0.4
      priority_epsilon: 1.0e-6
      uniform_mix: 0.01

training:
  batch_size: 512
  sequence_length: 1
  n_step: 3
  gamma: 0.995
  beta: 0.4
  per_beta_final: 1.0
  per_beta_anneal_transitions: 2000000
```

Select `ImplicitQuantileHead` plus `RandomQuantileStrategy` for IQN, or
`ImplicitQuantileHead` plus `LearnedFractionStrategy` for FQF as shown in the
[algorithm recipes](algorithms.md). The replay contract is the same.

### GRU or Mamba with sequence PER

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.value_based:DiscreteValueLearner
    kwargs:
      burn_in: 16
  sampler:
    class_path: trackmaniarl.core.replay:PrioritizedSampler
    kwargs: {alpha: 0.6, beta: 0.4, uniform_mix: 0.01}
  feature_pipeline:
    class_path: trackmaniarl.trackmania.features:LidarFeaturePipeline
    kwargs:
      config:
        geometry_path: assets/my-map.geometry.npz
        expected_map_uid: my-map-uid
        history_length: 1

training:
  batch_size: 32
  sequence_length: 80
  n_step: 5
  gamma: 0.995
  beta: 0.4
```

Use `trackmaniarl.models.temporal:GruTemporalCore`, or the optional
`trackmaniarl.models.temporal:MambaTemporalCore`. Mamba's technique originates
in [Mamba: Linear-Time Sequence Modeling with Selective State
Spaces](https://arxiv.org/abs/2312.00752). The TrackmaniaRL block is a reusable
temporal component, not a reproduction of that paper's language-model setup.

### Demo-mixed single-step replay

```yaml
components:
  sampler:
    class_path: trackmaniarl.core.replay:DemoMixSampler
    kwargs:
      min_demo_fraction: 0.25
      max_demo_fraction: 0.25
      seed: 0

training:
  sequence_length: 1
  n_step: 3
```

Validate every complete RunSpec and run a bounded gate before training:

```bash
uv run trackmaniarl validate run.yaml
uv run trackmaniarl smoke run.yaml --transitions 100
uv run trackmaniarl train run.yaml
```

The smoke command is a live Trackmania gate for a Trackmania environment. A
game-free RunSpec can use `validate` and its deterministic unit/integration
tests without presenting those as a live game result.
