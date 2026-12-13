# Algorithms

TrackmaniaRL 1.5.0 supports eight RL families with RunSpec 2.0. DQN, QR-DQN,
IQN, FQF, PPO, SAC, TQC and base SD-SAC have reported map finishes. REDQ
remains available for research while track verification continues. The
[support guide](../docs/support-status.md) describes the evidence and its
limits. A finish with a particular checkpoint establishes neither performance
across training seeds nor compatibility with every sensor or backend.
The paper links identify the closest primary reference for each implementation.

For new discrete-value work, use
`trackmaniarl.algorithms.value_based:DiscreteValueLearner`. Scalar Q, QR-DQN,
IQN and FQF are model compositions trained by that one learner.

The YAML blocks below are deliberately labelled **fragments**. Merge the shown
keys into a complete RunSpec 2.0 file. Keep the environment, evaluator, map,
geometry, logging and distributed sections from the generated project unless
the fragment replaces them. See the [configuration guide](configuration.md),
[replay guide](replay-and-sequences.md), [reward guide](rewards.md) and
[imitation-learning guide](imitation-learning.md) for those shared contracts.

## Generated Trackmania configurations

`trackmaniarl init my-agent --template trackmania` writes `run.yaml` (IQN),
`run-sac.yaml`, `run-redq.yaml`, `run-tqc.yaml`, `run-sd-sac.yaml`,
`run-ppo.yaml` and `run-ppo-vision.yaml`. The two [graph recipes](graph-recipes.md)
are `run-graph-qr-v1.yaml` and `run-graph-iqn-v1.yaml`. Each is a complete RunSpec.
Configure your own map and geometry in the file you use. Validate that file,
then pass the same filename to `train`, `resume` and `benchmark`.

SAC, REDQ and TQC use continuous gas, brake and steering. Stable discrete SAC
uses the environment's 78-action table. Their generated feature pipeline is
33-field telemetry. All RL families also have generated camera configurations
named `run-ALGORITHM-vision.yaml`, with `q`, `qr`, `iqn`, `fqf`, `sac`, `redq`,
`tqc`, `sd-sac` and `ppo` as algorithm names. See the
[camera vision guide](vision.md) for model factories and memory requirements.
The default IQN project continues to use lidar features.

## Support matrix

| Algorithm | Current status and public entry point | Action and training contract | Replay and sequences | Execution | Checkpoint and warm start |
| --- | --- | --- | --- | --- | --- |
| Standard Q / DQN | Supported scalar composition of `DiscreteValueLearner`, built-in key `discrete_value` | Discrete indices, off-policy online RL, the learner still uses a Double-DQN target | Uniform or prioritized replay, single-step or contiguous sequences | Local and distributed | Exact v2 learner/replay/sampler resume, named composite submodule warm start |
| Double + Dueling | Supported DQN option via `ScalarQHead(mode="dueling")` | Discrete indices, online network selects and target network evaluates | Same as scalar Q | Local and distributed | Same as unified scalar Q |
| QR-DQN | Supported composition of `DiscreteValueLearner` | Discrete distributional value learning with fixed quantile locations | Uniform or prioritized replay, single-step or sequences | Local and distributed | Exact v2 resume and composite warm start |
| IQN | Supported composition of `DiscreteValueLearner`, generated Trackmania default | Discrete implicit quantile value learning, optional upper-CVaR action evaluation | Uniform or prioritized replay, single-step or sequences | Local and distributed | Exact v2 resume and composite warm start |
| FQF | Supported composition of `DiscreteValueLearner` with uniform pair regression | Discrete learned-fraction distributional value learning | Uniform or prioritized replay, single-step or sequences | Local and distributed | Exact v2 resume, fraction optimizer state and composite warm start |
| SAC | Supported `SoftActorCritic`, built-in key `soft_actor_critic` | Continuous off-policy actor-critic | Uniform or PER, `sequence_length: 1`, `n_step: 1` | Local and distributed | Resume with optimizers, [BC encoder initialization](bc-transfer.md) |
| REDQ / randomized-ensemble SAC | **Research, map finishes reported.** `RandomizedEnsembleSAC`, built-in key `randomized_ensemble_sac` | Continuous off-policy ensemble actor-critic | Uniform or PER, `sequence_length: 1`, `n_step: 1` | Local and distributed | Resume including target RNG/update count, [BC encoder initialization](bc-transfer.md) |
| TQC | Supported `TruncatedQuantileCritic`, built-in key `truncated_quantile_critic` | Continuous off-policy distributional actor-critic | Uniform or PER, `sequence_length: 1`, `n_step: 1` | Local and distributed | Resume including alpha, [BC encoder initialization](bc-transfer.md) |
| PPO | Supported learner `ProximalPolicyOptimization`, built-in key `proximal_policy_optimization`, first-party telemetry and vision factories | Continuous on-policy GAE/PPO | Latest contiguous rollout through `OnPolicySequenceSampler` | Local `trackmaniarl train` only, distributed learner/actor rejects it | Exact local resume at restart-safe episode boundaries, [BC encoder initialization](bc-transfer.md) |
| Stable discrete SAC (SD-SAC) | Supported `StableDiscreteSoftActorCritic`, built-in key `stable_discrete_soft_actor_critic`. Experimental forward-KL and entropy-matched variants | Discrete off-policy categorical actor with twin all-action critics | Uniform or PER, `sequence_length: 1`, `n_step: 1` | Local and distributed | Resume including alpha, [BC encoder initialization](bc-transfer.md) |
| Behavior cloning (BC) | Public Trackmania offline-supervised lifecycle, `BehaviorCloningLearner` | Compact discrete categorical policy, offline demonstrations/recovery data | No RL replay or WAL, deterministic lap/episode split and contiguous feature histories | Local `bc-train`, closed-loop `bc-benchmark` | `bc-latest.pt` exact resume, `bc-best-validation.pt` promotion candidate, compatible encoder/temporal tensors can warm-start unified RL |
| DAgger | Public `dagger-collect` data-collection workflow, not a learner | Student compact discrete BC policy plus trajectory-tracking teacher | Writes weighted recovery `.npz`, feed it back to BC with `--recovery` | Local live Trackmania only | Starts from a BC checkpoint, output is a dataset, not a resumable optimizer checkpoint |
| DQfD-style objectives | Opt-in `DemonstrationMarginObjective` and `DemonstrationCrossEntropyObjective` inside `DiscreteValueLearner`, **not full DQfD** | Discrete off-policy TD plus demo-only auxiliary losses, offline pretraining is available | Demo-aware replay flags, PER supports sequences, `DemoMixSampler` is single-step | Offline pretrain, then local or distributed off-policy RL | Unified v2 exact resume, objectives are part of the checkpoint contract |

“Distributed” in the table means the off-policy learner exposes a replicable
policy and can use `trackmaniarl learner`/`trackmaniarl actor`. Every machine
must also be able to import the same custom model factory and must share the
same RunSpec fingerprint and action/feature contracts.

## Shared target, replay and action semantics

- `TrainingBatch.bootstrap_discounts` already contains the n-step discount and
  terminal mask. Learners must not infer termination from rewards. Truncation
  behavior is therefore owned by replay construction.
- `training.gamma`, `training.n_step`, `training.sequence_length` and
  `training.beta` are replay request settings. They are not learner constructor
  arguments.
- `UniformSampler` and `DemoMixSampler` return single transitions. For discrete
  value learners these can contain multi-step returns. `SequenceSampler` and
  `PrioritizedSampler` can also return contiguous sequences.
- SAC, TQC, REDQ and SD-SAC require `training.n_step: 1` and
  `training.sequence_length: 1`. Generic multi-step returns omit intermediate
  entropy terms. Update old profiles before starting a new run.
- Execution manifests record the PER priority rule. SAC, SD-SAC and REDQ use
  `mean-absolute-td-v1`, the mean absolute TD error across critics. TQC uses
  `mean-quantile-huber-v1`, the mean of the per-critic quantile Huber losses.
  Opposite errors can cancel if averaged before measuring their magnitudes.
  Importance weights are self-normalized within the minibatch. Even at
  `beta: 1`, a finite minibatch can yield a biased estimate.
- The unified value learner masks invalid sequence positions, applies burn-in
  through the temporal core and gives PER one priority per sampled sequence.
  For sequences, `training.n_step` must be smaller than
  `training.sequence_length`. GRU, residual GRU and Mamba need at least two
  frames for recurrent learning. Use an identity core for single frames.
  For Mamba, inspect `initial_scan` and `stateful_scan` in the execution
  manifest. A native initial scan still uses PyTorch to carry state, and
  scans with existing state use PyTorch.
- The unified discrete policy returns a model action index. With the standard
  78-action Trackmania head, `policy_action_ids` masks a subset of those global
  indices. It does not remap a compact head. Each policy snapshot has its
  own action selector. Evaluation clears held exploration actions.
- Continuous action bounds belong to the actor. The first-party TQC and PPO
  telemetry factories use `[accelerator, brake, steer]` bounds
  `[0, 0, -1]` to `[1, 1, 1]`. The SAC and REDQ learners do not clamp an
  incorrectly configured custom actor. Checkpoint and policy loads compare
  the action scale and bias of built-in Gaussian actors with the configured
  bounds before replacing weights.
- An actor or temperature update can fail after a critic has stepped. A
  fraction update in FQF can also fail after the main step. If an update
  fails after an optimizer starts, restore a complete checkpoint before
  updating, exporting learner state or constructing a new policy. The same
  restriction applies to PPO after an interrupted minibatch cycle.
- A complete local or distributed resume restores replay and sampler state for
  off-policy runs. `--model-initialization-checkpoint` is a warm start, not a
  resume and is implemented by the unified value learner.

## Unified discrete value family

All five configurations in this section use quantile/scalar regression on the
chosen action, n-step bootstrap discounts, online-network action selection,
target-network evaluation, importance weights and PER priority feedback.
`target_tau > 0` performs a Polyak update every learner update. `target_tau: 0`
uses a hard copy every `target_update_interval` updates. Both update intervals
and `burn_in` must be integers. Rates, gradient limits and positive `target_tau`
must stay positive and finite in float32.

With `value_rescaling: true`, targets and regression stay in the transformed
space. For policy decisions and Double DQN selection, each prediction is
decoded before computing the expectation. This preserves the ordering by
expected return when distributions have different spreads. Upper-CVaR uses
the same decoded returns and accepts a positive normal float32
`upper_cvar_alpha` up to one. Replay priorities retain the regression scale.

New learner checkpoints record `value_rescaling` and reject a different
setting. Older checkpoints remain readable. Check the original configuration
when loading one directly. Earlier builds averaged transformed quantiles, so
resuming a rescaled distributional run can change greedy actions. Record the
change of code revision when comparing those experiments.

Common metrics are `loss/value`, `loss/total`, `loss/objectives`,
`gradients/norm`, `debug/trained_positions`,
`debug/target_synced_fraction` and `timing/update_s`. Periodic diagnostics add
selected/target Q statistics, absolute TD error, n-step return, bootstrap-zero
fraction and action entropy.

### Standard Q / DQN

**Status and intuition.** The supported scalar-Q baseline predicts one value
per action, trains with Smooth L1 TD regression and uses a Double-DQN bootstrap.

**Contract.** `ModelContract.DISCRETE_VALUE`. Discrete global action indices.
online off-policy training. Uniform replay and PER are valid. Identity, GRU,
or Mamba temporal cores can be used with the corresponding sampler and sequence
settings. Local and distributed training are supported.

**State, parameters and failures.** Important knobs are `learning_rate`,
`target_update_interval`, `target_tau`, `gradient_clip_norm`, `burn_in`,
`exploration_epsilon`, `policy_action_ids` and `value_rescaling`. Resume checks
the composite architecture fingerprint and restores online/target models,
optimizer, scaler, RNG, objective state and adaptive-clipper schedule. A head
dimension mismatch, an excluded/out-of-range action, an invalid sequence/burn-in
combination, or a different architecture fingerprint fails explicitly.

**YAML fragment — scalar Q baseline:**

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.value_based:DiscreteValueLearner
    kwargs:
      learning_rate: 1.0e-4
      target_tau: 0.0
      target_update_interval: 1000
      exploration_epsilon: 0.1
  model_factory:
    class_path: trackmaniarl.models.factory:CompositeValueModelFactory
    kwargs:
      encoder:
        class_path: trackmaniarl.trackmania.encoders:LidarSensorEncoder
        kwargs:
          config: {output_dim: 256}
      temporal:
        class_path: trackmaniarl.models.temporal:IdentityTemporalCore
        kwargs: {input_dim: 256}
      head:
        class_path: trackmaniarl.models.heads:ScalarQHead
        kwargs: {feature_dim: 256, action_count: 78, mode: standard}
      strategy:
        class_path: trackmaniarl.models.strategies:ScalarValueStrategy
  replay_store:
    class_path: trackmaniarl.core.replay:InMemoryReplayStore
  sampler:
    class_path: trackmaniarl.core.replay:PrioritizedSampler
training:
  batch_size: 512
  sequence_length: 1
  n_step: 3
  gamma: 0.995
  beta: 0.4
```

**Command:** `uv run trackmaniarl validate run.yaml`, then
`uv run trackmaniarl train run.yaml`.

**Primary paper:** [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602).

### Double DQN with a dueling head

**Status and intuition.** The unified learner always uses Double action
selection. The online model chooses `argmax_a Q(s', a)` and the target model
evaluates that action. Dueling is an independent head option that decomposes
value and advantage and subtracts mean advantage. It is supported for scalar,
fixed-quantile and implicit-quantile heads. Scalar heads accept `standard`
or `dueling`. Older YAML runs that silently used a standard head for
`mode: dueling` need the matching architecture to read their weights.

**Contract, replay, execution and state.** These are identical to the selected
unified scalar/quantile composition: discrete off-policy, uniform/PER,
single-step or sequences, local/distributed, exact v2 resume and named
encoder/temporal warm start. There is no dueling-specific metric. Monitor the
common Q, TD-error, action-entropy and gradient metrics. Invalid head/action
dimensions and incompatible checkpoints fail at setup/load.

**YAML fragment — replace the scalar head above:**

```yaml
components:
  model_factory:
    kwargs:
      head:
        class_path: trackmaniarl.models.heads:ScalarQHead
        kwargs: {feature_dim: 256, action_count: 78, mode: dueling}
      strategy:
        class_path: trackmaniarl.models.strategies:ScalarValueStrategy
```

**Command:** `uv run trackmaniarl validate run.yaml`, then
`uv run trackmaniarl train run.yaml`.

**Primary papers:** [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461)
and [Dueling Network Architectures for Deep Reinforcement Learning](https://arxiv.org/abs/1511.06581).

### QR-DQN

**Status and intuition.** Supported unified composition. A fixed set of
uniform quantile midpoints represents the return distribution and is trained
with pairwise quantile Huber loss. Action selection uses the weighted expected
return, with the same Double target as the other unified variants.

**Contract, replay, execution and state.** Discrete off-policy
`DISCRETE_VALUE`. Uniform/PER. Single-step or sequences. Local/distributed.
exact v2 resume and named composite warm start. `quantile_count` must be at
least two and must match between `FixedQuantileHead` and
`FixedQuantileStrategy`. More quantiles increase the pairwise loss tensor and
memory cost. Use common value/TD/gradient metrics. There are no separate QR
metrics.

**YAML fragment — QR-DQN head and strategy:**

```yaml
components:
  model_factory:
    kwargs:
      head:
        class_path: trackmaniarl.models.heads:FixedQuantileHead
        kwargs:
          config:
            feature_dim: 256
            action_count: 78
            quantile_count: 32
            dueling: true
      strategy:
        class_path: trackmaniarl.models.strategies:FixedQuantileStrategy
        kwargs: {quantile_count: 32}
```

**Command:** `uv run trackmaniarl validate run.yaml`, then
`uv run trackmaniarl train run.yaml`.

**Primary paper:** [Distributional Reinforcement Learning with Quantile Regression](https://arxiv.org/abs/1710.10044).

The QR-DQN regression objective sums over learned prediction quantiles and averages
over target samples, as in Algorithm 1. It preserves batch/sequence positions for
the learner's mask and importance weighting. Increasing the fixed quantile count
therefore changes the loss and gradient scale.

### IQN

**Status and intuition.** Supported unified composition and the generated
Trackmania default. IQN samples quantile fractions during training/target
construction and evaluates deterministic uniform midpoints for policy action
selection. The implicit head embeds fractions with cosine features.

**Contract, replay, execution and state.** Discrete off-policy
`DISCRETE_VALUE`. Uniform/PER. Single-step or contiguous recurrent sequences.
local/distributed. Exact v2 resume and named composite warm start. Key knobs are
the train/target/evaluation quantile counts, `cosine_count`, optional `dueling`,
and `online_quantile_distortion`/`evaluation_quantile_distortion` with
`upper_cvar_alpha`. Counts below two, incompatible dimensions, bad masks, or
non-matching fingerprints fail. Quantile count directly controls compute and
memory. Upper-CVaR is a deliberate risk-seeking upper-tail distortion, not a
neutral paper baseline.

**YAML fragment — IQN head and strategy:**

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.value_based:DiscreteValueLearner
    kwargs:
      exploration_epsilon: 0.1
      online_quantile_distortion: neutral
      evaluation_quantile_distortion: neutral
  model_factory:
    kwargs:
      head:
        class_path: trackmaniarl.models.heads:ImplicitQuantileHead
        kwargs:
          config: {feature_dim: 256, action_count: 78, cosine_count: 64, dueling: true}
      strategy:
        class_path: trackmaniarl.models.strategies:RandomQuantileStrategy
        kwargs:
          train_quantile_count: 32
          target_quantile_count: 32
          evaluation_quantile_count: 32
```

**Command:** `uv run trackmaniarl validate run.yaml`, then
`uv run trackmaniarl train run.yaml`.

**Primary paper:** [Implicit Quantile Networks for Distributional Reinforcement Learning](https://arxiv.org/abs/1806.06923).

### FQF

**Status and intuition.** Supported unified composition. FQF uses the same
implicit quantile head as IQN, but a proposal network learns fraction masses.
Quantile regression receives detached fraction points. A separate analytical
fraction loss receives detached quantile values. This prevents either optimizer
from updating the other path through an unintended gradient.

The shipped strategy records `uniform-pairs-v1`. Learned masses weight the
expected action values, while pairwise regression gives target samples equal
weight. The historical FQF* track result used modified target weighting.
Keep that variant separate when reporting results with this strategy.

**Contract, replay, execution and state.** Discrete off-policy
`DISCRETE_VALUE`. Uniform/PER. Single-step or sequences. Local/distributed.
Exact v2 checkpoints include both main and fraction optimizer states. Key knobs
are `fraction_count`, `fraction_learning_rate`, `entropy_coefficient` and
`fraction_gradient_clip_norm`. Monitor `loss/fraction`, `fraction/entropy`,
`fraction/effective_count`, min/max mass and Wasserstein-gradient diagnostics
in addition to common metrics. Fraction collapse, an overly large fraction
learning rate, mismatched feature dimensions, or a checkpoint missing the
strategy optimizer fails or destabilizes training.

**YAML fragment — FQF learner, head and strategy:**

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.value_based:DiscreteValueLearner
    kwargs:
      learning_rate: 1.0e-4
      fraction_learning_rate: 1.0e-7
      fraction_gradient_clip_norm: 10.0
  model_factory:
    kwargs:
      head:
        class_path: trackmaniarl.models.heads:ImplicitQuantileHead
        kwargs:
          config: {feature_dim: 256, action_count: 78, cosine_count: 64, dueling: true}
      strategy:
        class_path: trackmaniarl.models.strategies:LearnedFractionStrategy
        kwargs: {feature_dim: 256, fraction_count: 32, entropy_coefficient: 1.0e-3}
```

**Command:** `uv run trackmaniarl validate run.yaml`, then
`uv run trackmaniarl train run.yaml`.

**Primary paper:** [Fully Parameterized Quantile Function for Distributional Reinforcement Learning](https://arxiv.org/abs/1911.02140).

## Continuous actor-critic learners

### Soft Actor-Critic (SAC)

**Status and intuition.** `SoftActorCritic` is a public SAC-v2-style twin-critic
learner with a squashed stochastic actor, minimum target Q, Polyak targets,
optional learned temperature and PER feedback. `TelemetrySacModelFactory`
provides the `CONTINUOUS_ACTOR_CRITIC` contract with independent actor and critic
encoders. The complete Trackmania baseline is generated as `run-sac.yaml`.

**Contract.** The custom model must expose `actor`, `q1` and `q2`. The actor
returns `(action, log_probability)` and each critic returns one scalar per
observation/action pair. Actions are continuous and their bounds live in the
actor. Training is online off-policy with `sequence_length: 1`. Uniform replay
or PER works. The replicable actor policy supports local and distributed runs
when the factory is installed everywhere.

**State, parameters, metrics and failures.** Exact resume stores online/target
models, actor/critic/alpha optimizers, log-alpha, scaler and RNG. Compatible BC encoders support [initialization](bc-transfer.md). Key parameters are `learning_rate`, `target_tau`,
`entropy_coefficient`, `target_entropy` and
`learn_entropy_coefficient`. Metrics are `loss/actor`, `loss/critic`,
`loss/entropy` and `state/alpha`. Missing model members, a sequence length above
one, incorrect action bounds/shapes, or incompatible model state fails. Bad
reward scale/target entropy commonly drives alpha or Q values out of range.

**YAML fragment — first-party telemetry SAC:**

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.soft_actor_critic:SoftActorCritic
    kwargs:
      learning_rate: 3.0e-4
      target_tau: 0.005
      entropy_coefficient: 0.2
      learn_entropy_coefficient: true
  model_factory:
    class_path: trackmaniarl.trackmania.actor_critic:TelemetrySacModelFactory
  replay_store:
    class_path: trackmaniarl.core.replay:InMemoryReplayStore
  sampler:
    class_path: trackmaniarl.core.replay:PrioritizedSampler
  feature_pipeline:
    class_path: trackmaniarl.trackmania.features:TelemetryFeaturePipeline
training:
  sequence_length: 1
  n_step: 1
  gamma: 0.995
  beta: 0.4
```

**Command:** after applying the fragment to a complete configuration, run
`uv run trackmaniarl validate run.yaml`, then
`uv run trackmaniarl train run.yaml`.

**Primary paper:** [Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905).

### REDQ / RandomizedEnsembleSAC

**Status and intuition.** `RandomizedEnsembleSAC` is an experimental
REDQ-style SAC learner. The campaign operator reports map finishes.
No independently verified time or success rate is asserted here.
The learner trains every critic against the minimum of a randomly selected
target subset and updates the actor on the ensemble mean at a configurable
interval. It uses a fixed scalar or one temperature per action. `TelemetryRedqModelFactory`
provides the `ENSEMBLE_ACTOR_CRITIC` contract with ten independent critics by
default. Use the generated `run-redq.yaml` for the complete configuration.

**Contract.** A custom model exposes `actor` and an `nn.ModuleList`-like
`critics`. Every critic accepts continuous observation/action batches. It is
online off-policy, single-step only, uniform/PER and local/distributed.
`training.updates_per_transition` controls the runtime budget. The separate
`policy_update_interval` schedules actor steps on the learner update clock.
For example, the generated profile budgets 0.25 updates per transition and
schedules an actor update every 20 updates. After warm-up, fully spending the
budget gives about one actor step per 80 transitions. This estimate describes
the template. Check actual run settings and update counts before comparing
training progress.

**State, parameters, metrics and failures.** Resume includes models,
optimizers, `update_count`, target-subset RNG, scaler and learner RNG. Compatible BC encoders support [initialization](bc-transfer.md). Key knobs are ensemble size in the custom factory,
`target_subset_size`, `policy_update_interval`, `target_tau`, fixed
`entropy_coefficient`, learning rate and runtime update ratio. Setup rejects
a subset larger than the ensemble.

For the optional [pedal experiment](redq-diagnostics.md), set
`components.learner.kwargs.entropy_coefficient` to `[0.002, 0.002, 0.2]`
in a new run. Order is gas, brake, steering. Keep the same learner class,
critic count, strict budget and update interval. The scalar default is 0.2.
Each entry must be finite and positive in float32. Vectors require a
`GaussianActor` with one weight per output. The two objectives use the
same weighted sum of per-axis log densities, including the tanh Jacobian
and action scale. Equal entries follow the scalar reduction order.

The checkpoint records the ordered temperatures. Scalar and vector runs
have distinct identities even for equal entries. Direct learner loads of
legacy states without an entropy marker are limited to scalar settings.
Full resume still requires the original training fingerprint.

Monitor `actor_updates` and `critic_updates` for completed optimizer steps.
One joint ensemble step counts once. The distributed logger sums both counters
over its reporting window. It averages `loss/actor` and
`loss/actor_per_update` over completed actor updates only. A window with no
actor update omits both measurements. Use `loss/actor_per_update` to separate
the new series from older logs that included zeros on skipped updates.
Compare `loss/critic`, progress and finish rate against the actual budget.
A higher update ratio also increases compute demands on a live actor.

**YAML fragment — first-party telemetry REDQ:**

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.randomized_ensemble_sac:RandomizedEnsembleSAC
    kwargs:
      learning_rate: 3.0e-4
      target_tau: 0.005
      entropy_coefficient: 0.2
      target_subset_size: 2
      policy_update_interval: 20
  model_factory:
    class_path: trackmaniarl.trackmania.actor_critic:TelemetryRedqModelFactory
  feature_pipeline:
    class_path: trackmaniarl.trackmania.features:TelemetryFeaturePipeline
  sampler:
    class_path: trackmaniarl.core.replay:PrioritizedSampler
training:
  sequence_length: 1
  n_step: 1
  gamma: 0.995
  updates_per_transition: 0.25
  beta: 0.4
```

**Command:** after applying the fragment to a complete configuration, run
`uv run trackmaniarl validate run.yaml`, then
`uv run trackmaniarl train run.yaml`.

**Primary paper:** [Randomized Ensembled Double Q-Learning](https://arxiv.org/abs/2101.05982).

### Truncated Quantile Critic (TQC)

**Status and intuition.** `TruncatedQuantileCritic` is public and has a
first-party `TelemetryTqcModelFactory`. It concatenates and sorts target
quantiles from all target critics, removes the configured number of upper
quantiles per critic globally and applies quantile Huber regression. The actor
uses the mean of current critic quantiles. Temperature learning is optional.

**Contract.** `CONTINUOUS_QUANTILE_ACTOR_CRITIC`. Continuous actions. The
first-party model uses five critics, 25 quantiles each and Trackmania's native
three control bounds. Training is online off-policy, `sequence_length: 1`,
uniform/PER, local/distributed.

**State, parameters, metrics and failures.** Resume includes models, actor,
critic and alpha optimizers, log-alpha, scaler and RNG. Compatible BC encoders support [initialization](bc-transfer.md).
Key knobs are factory `critics`/`quantiles`, learner
`top_quantiles_to_drop_per_critic`, `target_tau`, learning rate, entropy
coefficient and target entropy. Metrics are `loss/actor`, `loss/critic`,
`loss/alpha` and `state/alpha`. At least two critics and two quantiles are
required and truncation that removes every target quantile fails explicitly.
Large truncation can create severe underestimation.

**YAML fragment — first-party telemetry TQC:**

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.truncated_quantile_critic:TruncatedQuantileCritic
    kwargs:
      learning_rate: 3.0e-4
      target_tau: 0.005
      top_quantiles_to_drop_per_critic: 2
      learn_entropy_coefficient: true
  model_factory:
    class_path: trackmaniarl.trackmania.baseline:TelemetryTqcModelFactory
    kwargs:
      config: {input_dim: 33, action_dim: 3, hidden_dim: 256, quantiles: 25, critics: 5}
  feature_pipeline:
    class_path: trackmaniarl.trackmania.features:TelemetryFeaturePipeline
  sampler:
    class_path: trackmaniarl.core.replay:PrioritizedSampler
training:
  sequence_length: 1
  n_step: 1
  gamma: 0.995
  beta: 0.4
```

**Command:** `uv run trackmaniarl validate run.yaml`, then
`uv run trackmaniarl train run.yaml`.

**Primary paper:** [Controlling Overestimation Bias with Truncated Mixture of Continuous Distributional Quantile Critics](https://arxiv.org/abs/2005.04269).

## On-policy learner

### Proximal Policy Optimization (PPO)

The Trackmania scaffold includes complete `run-ppo.yaml` and `run-ppo-vision.yaml`
configurations. See [camera vision and PPO](vision.md) for the RGB capture pipeline,
CNN model, frame stacking and commands.

**Status and intuition.** `ProximalPolicyOptimization` is supported and has
first-party telemetry and vision actor/value factories. It uses behavior-time latent actions,
log probabilities and values, GAE, normalized advantages, clipped policy and
value objectives, observation/reward normalization, linear learning-rate
annealing, minibatch epochs and optional KL early stopping.

**Contract.** `CONTINUOUS_ACTOR_VALUE`. Bounded continuous actions. The actor
must expose `sample_with_latent` and `evaluate_latent_actions`. PPO is routed by
`trackmaniarl train` to the in-process `Trainer`. Use
`OnPolicySequenceSampler`, `n_step: 1` and a fixed rollout
`sequence_length`. `total_transitions` must be divisible by it. Distributed
learner/actor commands reject on-policy learners.

**Live rollout boundaries.** The generated Trackmania PPO profiles set
`training.reset_after_on_policy_rollout: true`. Enable this option in older
live configurations too. The collector truncates an unfinished episode at
the rollout boundary, bootstraps from its final frame, releases controls
before optimization and starts with a fresh observation after reset. This
avoids attributing time spent optimizing to the next action. Frequent resets
can overrepresent early sections of the track. A simulator that pauses
between steps can keep the default `false` for continuous rollouts.

**Custom batches.** A flat `[batch]` contains independent transitions.
Use `[batch, time]` for GAE over time and `[1, time]` for one trajectory.
Reward normalization requires the explicit discount in
`batch.metadata["gamma"]`, including for all-terminal batches. KL and other
minibatch means account for the actual sample count in a short last minibatch.

**State, parameters, metrics and failures.** Resume stores model, optimizer,
observation and reward normalizers, processed-transition count, scaler, RNG,
and trainer counters. On-policy replay/sampler state is intentionally absent.
Resume restarts at a recorded episode boundary. It checks normalizer counts,
finite moments, non-negative variances and observation paths and shapes.
Compatible BC encoders support [initialization](bc-transfer.md).
Key knobs are clip epsilons, `gae_lambda`, entropy/value coefficients, update
epochs, minibatch size, `target_kl`, normalization clips and gradient norm.
Monitor `loss/policy`, `loss/value`, `state/entropy`, `state/approx_kl`,
`state/clip_fraction`, `state/early_stop` and `state/learning_rate`. Replay
without behavior metadata, a non-on-policy sampler, partial/invalid
rollouts, or non-divisible transition budgets fail explicitly.

**YAML fragment — local telemetry PPO:**

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.proximal_policy_optimization:ProximalPolicyOptimization
    kwargs:
      learning_rate: 3.0e-4
      clip_epsilon: 0.2
      gae_lambda: 0.95
      update_epochs: 10
      minibatch_size: 256
      target_kl: 0.02
  model_factory:
    class_path: trackmaniarl.trackmania.baseline:TelemetryPpoModelFactory
    kwargs: {input_dim: 33, hidden_dim: 256}
  replay_store:
    class_path: trackmaniarl.core.replay:InMemoryReplayStore
  sampler:
    class_path: trackmaniarl.core.replay:OnPolicySequenceSampler
  feature_pipeline:
    class_path: trackmaniarl.trackmania.features:TelemetryFeaturePipeline
training:
  total_transitions: 8192
  batch_size: 1
  sequence_length: 2048
  reset_after_on_policy_rollout: true
  n_step: 1
  gamma: 0.995
  warmup_transitions: 0
```

**Command:** `uv run trackmaniarl validate run.yaml`, then run locally with
`uv run trackmaniarl train run.yaml`.

**Primary paper:** [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).

## Discrete actor-critic

### StableDiscreteSoftActorCritic

**Status and intuition.** The base SD-SAC learner is **supported** with
`actor_objective: sac` and `entropy_penalty_reference: target_policy`.
It uses a categorical actor, two all-action critics, double-average target Q,
Q-clipped critic losses,
an entropy-change penalty against the target actor, optional temperature
learning and Polyak targets. It is publicly exported and registered under
`stable_discrete_soft_actor_critic`. `TelemetryDiscreteSacModelFactory` provides
the `DISCRETE_ACTOR_CRITIC` contract. `run-sd-sac.yaml` supplies the complete
Trackmania baseline with the full 78-action environment table.

The historical headless result covers a specific discrete policy on one map
and seed. It gives no separate estimate for camera observations or other
actor objectives. Some older charts label this method `DSAC`.

For target `y`, prioritized replay uses `(|Q1-y| + |Q2-y|)/2`. Taking the
absolute values first prevents opposite critic errors from cancelling. SD-SAC
rejects checkpoints that lack this priority rule or use a different one.
Uniform sampling ignores replay priorities.
`critic/twin_td_mae`, `critic/twin_td_rmse` and
`critic/priority_cancellation_fraction` expose residuals hidden by a mean critic.
Existing `critic/td_rmse` remains the mean-value residual for continuity.

`critic/centered_action_disagreement` removes each critic's shared action-value
baseline before comparing action preferences. `critic/mean_greedy_twin_agreement`
reports how often both critics select the mean critic's best action. High actor
agreement with the mean critic alone does not establish correct action values.
See [the October 21 follow-up](../docs/reviews/2026-10-21-sd-sac-followup.md) for
the held-episode diagnostic and its limitations.

**Contract.** The custom model exposes `actor`, `q1` and `q2`. The actor must
provide `probabilities(observation)` and categorical sampling, while each critic
returns `[batch, action_count]`. The policy returns the sampled/argmax index
directly and has no `policy_action_ids` mask, so a custom compact-action model
must align its output with the environment contract. Training is online
off-policy, single-step only, uniform/PER and local/distributed.

**State, parameters, metrics and failures.** Resume stores online/target
models, three optimizers when alpha is learned, alpha, scaler and RNG. Compatible BC encoders support [initialization](bc-transfer.md). Key knobs are `q_clip_epsilon`,
`entropy_penalty_coefficient`, `target_entropy`, `entropy_coefficient`,
`target_tau` and learning rate. Metrics are `loss/actor`, `loss/critic`,
`loss/entropy` and `state/alpha`. Missing probability/all-action interfaces,
bad action mapping, sequence replay, or incompatible state fails. Paper-level
claims require a separate baseline-controlled experiment.

SD-SAC requires disjoint actor/critic parameters, integer action indices and
finite, non-negative importance weights with positive total mass. Terminal
transitions with zero discount do not bootstrap. Truncations do. Only
`training.n_step: 1` is supported because reward-only multi-step replay omits
intermediate entropy terms.

Optional `actor_learning_rate` and `entropy_learning_rate` inherit the critic's
`learning_rate`. Checkpoints bind these options and reject mismatches before
loading weights.

**Experimental variants.** Temperature bounds and the forward-KL objective
`actor_objective: soft_q_forward_kl` are research options.

`actor_temperature: entropy_matched` is a further research option for the
forward-KL objective. It solves each state's temperature so that the detached
`softmax((Q - max(Q))/alpha_s)` target has exactly `target_entropy`, which makes
the target invariant to Q scale and offset and removes the learned alpha from the
actor target. The learned actor's entropy can still differ from the target's.
Exact ties at the maximum keep at least `log(ties)` nats at any temperature.
States with an unreachable entropy target contribute to
`policy/matched_unreachable_fraction` and receive the tie-uniform target.
`policy/matched_alpha_mean` and `policy/matched_entropy_error_max` report
the solved temperatures and the solver residual. The mode requires
`learn_entropy_coefficient: false` and an explicit `backup_entropy_coefficient`,
the fixed entropy coefficient of the critic backup (`0` backs up the expected Q
under the policy). The two options are independent interventions and should be
evaluated separately. Matched temperatures change the actor objective of the
original [SD-SAC](https://arxiv.org/abs/2209.10081). Report results as a variant.

Diagnostics separate missing Q measurements from measured zero through nulls
and sample counts. Categorical behavior entropy is reported in nats; action
histogram entropy is a different metric. Numerical and delayed-return tests
cover these contracts but do not establish driving quality.

**YAML fragment — first-party telemetry stable discrete SAC:**

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.stable_discrete_soft_actor_critic:StableDiscreteSoftActorCritic
    kwargs:
      learning_rate: 3.0e-4
      target_tau: 0.005
      q_clip_epsilon: 0.5
      entropy_penalty_coefficient: 0.5
      actor_objective: sac
      entropy_penalty_reference: target_policy
      learn_entropy_coefficient: true
  model_factory:
    class_path: trackmaniarl.trackmania.actor_critic:TelemetryDiscreteSacModelFactory
  feature_pipeline:
    class_path: trackmaniarl.trackmania.features:TelemetryFeaturePipeline
  sampler:
    class_path: trackmaniarl.core.replay:PrioritizedSampler
training:
  sequence_length: 1
  n_step: 1
  gamma: 0.995
  beta: 0.4
```

**Command:** after applying the fragment to a complete configuration, run
`uv run trackmaniarl validate run.yaml`, then
`uv run trackmaniarl train run.yaml`.

**Primary paper:** [Revisiting Discrete Soft Actor-Critic](https://arxiv.org/abs/2209.10081).

## Imitation and demonstration-guided learning

### Behavior cloning

**Status and intuition.** `BehaviorCloningLearner` is the public Trackmania
offline-supervised lifecycle. It learns compact categorical actions from
complete human laps and optional recovery episodes. It shares lidar encoders
and temporal cores with RL models, but `bc-train` does not use the RL replay,
WAL, rollout actor, or distributed coordinator.

**Contract.** `CATEGORICAL_POLICY`. Compact discrete actions. The model's
`action_ids` must exactly match `environment.config.compact_action_ids` and
model feature/history dimensions must match `LidarFeaturePipeline`. Dataset
splitting is deterministic by complete lap/episode. History and optional GRU
burn-in are built by the offline collator, not a replay sampler. Training and
benchmarking are local.

**State, parameters, metrics and failures.** `bc-latest.pt` stores exact
learner, optimizer, scheduler, scaler, RNG, dataset fingerprint, batch RNG and
selection state. Use it for `--resume`. `bc-best-validation.pt` is the selected
open-loop candidate. Key knobs include learning rate/weight decay, label
smoothing, class weighting, transition weighting, focal gamma, steering loss,
history/burn-in, augmentation, validation interval, scheduler and early
stopping. Monitor loss, exact/balanced/weighted accuracy, action-transition and
steering-transition accuracy, intervention/recovery metrics, gradient norm,
and the closed-loop finish/time/progress benchmark. Data contract mismatch,
fewer than three complete laps, incompatible augmentation schema, dataset
fingerprint mismatch, or action mismatch fails. High open-loop accuracy does
not remove covariate shift.

**YAML fragment — BC lifecycle:**

```yaml
components:
  learner:
    class_path: trackmaniarl.trackmania.imitation_learning:BehaviorCloningLearner
    kwargs:
      learning_rate: 3.0e-4
      validation_interval: 100
      early_stopping_patience: 30
  model_factory:
    class_path: trackmaniarl.trackmania.imitation_learning:LidarBehaviorCloningModelFactory
    kwargs:
      action_ids: [0, 1, 3, 39, 72, 73, 75]
      telemetry_dim: 17
      spatial_bins: 12
      history_length: 8
      previous_action_conditioning: false
  feature_pipeline:
    class_path: trackmaniarl.trackmania.features:LidarFeaturePipeline
    kwargs:
      config:
        geometry_path: assets/trackmaniarl-test.geometry.npz
        expected_map_uid: REPLACE_WITH_TEST_3_UID
        history_length: 8
        include_control_inputs: false
  replay_store:
    class_path: trackmaniarl.core.replay:InMemoryReplayStore
  sampler:
    class_path: trackmaniarl.core.replay:UniformSampler
training:
  batch_size: 256
  metrics_interval_updates: 50
```

The complete RunSpec must also configure the same compact IDs in the
environment.

**Command:**
`uv run trackmaniarl bc-train run.yaml --demo demonstrations`, then
`uv run trackmaniarl bc-benchmark run.yaml artifacts/<run-id>/checkpoints/bc-best-validation.pt --trials 30`.

**Primary paper:** [ALVINN: An Autonomous Land Vehicle in a Neural Network](https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html).

### DAgger collection

**Status and intuition.** `dagger-collect` is a public data workflow, not a
standalone optimizer. It runs a deterministic BC student in Trackmania, labels
visited states with a trajectory-tracking demonstration policy, probabilistically
or error-threshold-selects teacher intervention and records expert labels,
student actions, intervention flags, state error and bounded sample weights.
The current workflow is DAgger-inspired: it performs one collection invocation.
the user explicitly retrains BC and repeats. The teacher is the configured
trajectory tracker rather than an arbitrary interactive human oracle.

**Contract, data, execution and state.** It requires
`OpenPlanetEnvironmentFactory`, `LidarFeaturePipeline`, an evaluation map, a
valid teacher demonstration, compact actions and a BC model with
`previous_action_conditioning: false`. It is local live collection. The output
recovery archive is split by episode when passed to `bc-train --recovery`. No RL
replay or DAgger optimizer checkpoint exists. Collection starts from a BC
checkpoint.

**Parameters, metrics and failures.** Key CLI knobs are `--episodes`,
`--teacher-probability`, `--intervention-error` and `--action-lead-ms`.
Collection reports per-episode finish and sample counts. The archive carries
weights/interventions/errors for BC recovery metrics. Invalid map/geometry/time
contracts, previous-action conditioning, missing evaluation map, or a teacher
outside its recorded trajectory contract fails. A trajectory teacher can
itself be wrong off-distribution, so interventions are not safety guarantees.

**YAML fragment — DAgger-required BC settings:**

```yaml
components:
  learner:
    class_path: trackmaniarl.trackmania.imitation_learning:BehaviorCloningLearner
  model_factory:
    class_path: trackmaniarl.trackmania.imitation_learning:LidarBehaviorCloningModelFactory
    kwargs:
      action_ids: [0, 1, 3, 39, 72, 73, 75]
      previous_action_conditioning: false
  evaluator:
    class_path: trackmaniarl.trackmania.evaluation:TrackmaniaEvaluator
evaluation:
  maps:
    - id: trackmaniarl-test
      map_path: maps/trackmaniarl-test.Map.Gbx
      geometry_path: assets/trackmaniarl-test.geometry.npz
      expected_map_uid: REPLACE_WITH_TEST_3_UID
```

**Command:**
`uv run trackmaniarl dagger-collect run.yaml artifacts/<run-id>/checkpoints/bc-best-validation.pt demonstrations/expert.npz recovery/dagger.npz --episodes 10 --teacher-probability 0.15 --intervention-error 0.8`,
then `uv run trackmaniarl bc-train run.yaml --demo demonstrations --recovery recovery/dagger.npz`.

**Primary paper:** [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html).

### DQfD-style objectives

**Status and intuition.** The unified learner exposes
`DemonstrationMarginObjective` and `DemonstrationCrossEntropyObjective`. Replay
marks demonstration sequences and the objectives apply only to marked valid
positions. This supports TD plus large-margin and/or classification guidance,
but it is **DQfD-style, not a full DQfD implementation**: the exact paper loss,
regularization, priority constants, schedule and benchmark recipe are not
packaged as one named learner. `PolicyAnchorObjective` is also public, but no
built-in sampler produces its required `policy_anchor_q_values`. It needs a
custom batch producer.

**Contract, replay, execution and state.** Use any unified discrete-value
composition. Imported demonstrations are protected from ring eviction while
they occupy less than half the store. `PrioritizedSampler` supports demo flags
for single-step or sequence batches. `DemoMixSampler` enforces explicit demo
fractions but only with `sequence_length: 1`. `offline-pretrain` performs the
configured number of demo-only updates, after which the same learner can train
locally or through the distributed coordinator.

**Parameters, metrics and failures.** Margin/CE weights and margin size are
objective parameters. `offline_pretrain_updates`, n-step/gamma, replay alpha/beta
and demo sampling control the data path. The unified learner reports their sum
as `loss/objectives`. Replay reports demo sample fractions. There are not yet
separate per-objective metrics. Demonstration actions excluded by
`policy_action_ids`, insufficient batch footprint, missing demo flags, an
over-half-full protected demo set, or an impossible `DemoMixSampler` fraction
fails explicitly. Demonstrations do not validate reward correctness.

**YAML fragment — demo-guided unified IQN:**

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.value_based:DiscreteValueLearner
    kwargs:
      objectives:
        - class_path: trackmaniarl.algorithms.value_based:DemonstrationMarginObjective
          kwargs: {margin: 0.8, weight: 1.0, steering_switch_weight: 1.0}
        - class_path: trackmaniarl.algorithms.value_based:DemonstrationCrossEntropyObjective
          kwargs: {weight: 0.1, steering_switch_weight: 1.0}
  sampler:
    class_path: trackmaniarl.core.replay:PrioritizedSampler
    kwargs: {alpha: 0.6, beta: 0.4}
training:
  sequence_length: 1
  n_step: 3
  gamma: 0.995
  offline_pretrain_updates: 10000
  beta: 0.4
```

**Command:**
`uv run trackmaniarl offline-pretrain run.yaml --demo demonstrations`, then
continue from the checkpoint path printed by that command with
`uv run trackmaniarl resume run.yaml artifacts/<offline-run-id>/checkpoints/distributed-update-00010000.pt`.

**Primary paper:** [Deep Q-learning from Demonstrations](https://arxiv.org/abs/1704.03732).

## Choosing a starting point

- Start with [graph QR-DQN](graph-recipes.md) for a one-step discrete
  Trackmania reference. Compare the paired IQN recipe under the same seed,
  replay, update budget and evaluation suite.
- Use SAC or TQC for continuous three-control telemetry baselines.
  Keep REDQ results separate until independent benchmark verification.
- Use PPO only when synchronous local on-policy collection and its lower data
  reuse are acceptable. Do not route it to distributed actor/learner commands.
- Use `run-sd-sac.yaml` for the supported discrete actor-critic baseline.
  Record forward-KL and entropy-matched runs as experimental variants.
- Use BC as an initialization/data-quality tool, then require closed-loop
  benchmarking. Add DAgger recovery or DQfD-style objectives only for a measured
  distribution-shift problem.
