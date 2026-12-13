# TrackmaniaRL SDK Guide

This guide describes the public SDK in package version 1.5.0.

Start with the runnable [Python quickstart](python-quickstart.md).
The [public API guide](public-api.md) distinguishes supported imports and
extension contracts from internal implementation and research tooling.

For image observations, use `trackmaniarl.trackmania.vision:VisionFeaturePipeline`
and `trackmaniarl.trackmania.vision_models:VisionSensorEncoder`. The encoder fits
`CompositeValueModelFactory`, and `VisionPpoModelFactory` supplies the bounded
actor/value contract for PPO. `VisionEnvironment` accepts a custom `FrameSource`
with `capture()` returning uint8 HWC RGB and `close()` releasing its resources.
The [vision guide](vision.md) covers shapes, episode resets and live source setup.

TrackmaniaRL has one RunSpec 2.0 component runtime. An explicit `run.yaml` is
parsed into `RunSpec`, its components are imported, then the selected online RL
or offline-supervised lifecycle is executed. The same commands work in
PowerShell, bash, WSL and CI.

```bash
uv tool install --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with "torch==2.13.0+cpu" trackmaniarl
trackmaniarl init my-trackmania-agent --template trackmania
cd my-trackmania-agent
uv sync
uv run trackmaniarl validate run.yaml
```

For library development from a clone, follow
[development.md](development.md#repository-setup) instead. Do not mix changes to
the reusable package with one experiment: the generated project is the intended
place for custom components and run configurations.

The public `create_project(directory, package)` API validates the package name
before creating files. Use an ASCII Python identifier starting with a letter,
not a Python keyword or `trackmaniarl`. The latter would shadow the library.
The CLI normalizes directory names such as `my-agent` to `my_agent` first.
Project creation refuses to overwrite a non-empty directory.

Run resolution closes every logger it has already opened if component construction
or contract validation fails. A successfully resolved run transfers ownership to
the caller, which must call `run.logger.close()` in a `finally` block.

## Start with bundled components

Learners and composable models are selected through stable descriptive class
paths:

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.value_based:DiscreteValueLearner
  model_factory:
    class_path: trackmaniarl.models.factory:CompositeValueModelFactory
    kwargs:
      encoder: {class_path: my_agent.models:MySensorEncoder}
      temporal:
        class_path: trackmaniarl.models.temporal:IdentityTemporalCore
        kwargs: {input_dim: 256}
      head:
        class_path: trackmaniarl.models.heads:ImplicitQuantileHead
        kwargs:
          config: {feature_dim: 256, action_count: 78, cosine_count: 64, dueling: true}
      strategy:
        class_path: trackmaniarl.models.strategies:RandomQuantileStrategy
        kwargs: {train_quantile_count: 32, target_quantile_count: 32}
  feature_pipeline:
    class_path: trackmaniarl.builtins.features:TransitionFeaturePipeline
  replay_store:
    class_path: trackmaniarl.core.replay:InMemoryReplayStore
  sampler:
    class_path: trackmaniarl.core.replay:PrioritizedSampler
```

Each learner consumes a `TrainingBatch` with explicit n-step bootstrap discounts,
termination/truncation flags, PER weights and monotonic transition IDs. This lets
a user replace one component at a time without extra runtime adapters.

Set `training.n_step`, `training.gamma`, `training.sequence_length` and optional
`training.beta` in `run.yaml`. The local trainer forwards these values in every
`BatchRequest`. Discounting is intentionally owned by this replay request rather
than by individual learner constructors.

`UniformSampler`, `PrioritizedSampler`, `SequenceSampler` and `DemoMixSampler`
are separate from `InMemoryReplayStore`. PER receives `PriorityUpdate` from a
learner, sequence sampling accepts only contiguous episode windows and demo
mixing enforces explicit min/max fractions.
Linked external replay stores may interleave transition IDs across episodes;
sequence sampling validates episode identity, step continuity when known, and
terminal boundaries instead of assuming numerically adjacent IDs.
For n-step targets with interleaved IDs, a linked store must also provide
`n_step_ids`; without it the sampler accepts only complete numeric horizons.

Bundled model factories declare a `ModelContract` and bundled learners declare
the contracts they accept. This keeps an encoder choice independent from runtime
or controller selection while preventing invalid objective/head combinations.
For example, scalar Q, QR-DQN, IQN and FQF compositions implement
`discrete_value` and are all trained by `DiscreteValueLearner`.
TQC requires `continuous_quantile_actor_critic` and behavior cloning requires
`categorical_policy`. Custom components without declarations retain structural
protocol validation, while declared incompatible pairs fail during resolution.

### Value-model composition

`CompositeValueModelFactory` validates dimensions and representation contracts
before training:

<p align="center">
  <img src="../docs/diagrams/model-composition-preview.svg" alt="Composable value model, FQF target path and optimizer separation" width="900">
</p>

[Editable diagram](../docs/diagrams/model-composition.excalidraw) ·
[local preview](../docs/diagrams/model-composition-preview.html)

| Algorithm | Head | Strategy | Optimizers |
| --- | --- | --- | --- |
| Standard Q | `ScalarQHead` | `ScalarValueStrategy` | main |
| QR-DQN | `FixedQuantileHead` | `FixedQuantileStrategy` | main |
| IQN | `ImplicitQuantileHead` | `RandomQuantileStrategy` | main |
| FQF | `ImplicitQuantileHead` | `LearnedFractionStrategy` | main + fractions |

The encoder maps independent `[N,...]` frames to `[N,D]`.
`FrameBatchAdapter` owns `[B,T]` flatten/restore and `IdentityTemporalCore`,
`GruTemporalCore` or `MambaTemporalCore` consumes `[B,T,D]`. History, burn-in
and recurrent state do not belong in a `SensorEncoder`.

The learner creates a fraction optimizer whenever
`strategy.auxiliary_parameters()` is non-empty. FQF quantile regression does
not update fraction boundaries and its analytical fraction objective does not
update the encoder or quantile head.

`evaluate_actions` is the selected-action hot path. Double-DQN first obtains
online expected values for action selection, then asks the target model only
for the distribution of `a*`. Objectives must explicitly request all-action
tensors.

### Composite model constructor reference

`CompositeValueModelFactory` requires four nested `ComponentSpec` values:
`encoder`, `temporal`, `head` and `strategy`. Config-wrapper components place
their fields below `kwargs.config`. Direct-signature components place fields
directly below `kwargs`.

| Component | Accepted configuration |
| --- | --- |
| `LidarSensorEncoder` | `kwargs.config` requires no field but must match the pipeline: `telemetry_dim=20`, `spatial_bins=0`, `lidar_channels=4`, `telemetry_group_dims=null`, `telemetry_layer_norm=true`, `base_telemetry_dim=null`, `auxiliary_remaining_distance_index=null`, `auxiliary_progress_index=null`, `auxiliary_start_progress=0`, `auxiliary_residual_scale=null`, `hidden_dim=192`, `output_dim=256`, `masked_telemetry_indices=[]`. |
| `MlpSensorEncoder` | Direct `input_dim`, `output_dim` and `hidden_dim=256`, all dimensions are positive. |
| `ConvolutionalSensorEncoder` | Direct `channels`, `output_dim` and `hidden_dim=128`, all dimensions are positive. |
| `IdentityTemporalCore` | Direct positive `input_dim`, burn-in must be zero. |
| `GruTemporalCore` | Direct positive `input_dim` and `hidden_dim`. |
| `MambaTemporalCore` | Direct positive `input_dim`, `hidden_dim=null` means input width, `d_state=16`, `d_conv=4`, `expand=2` and `backend=auto|native|torch`. |
| `ScalarQHead` | Direct positive `feature_dim`, positive `action_count` and `mode=standard|dueling`. |
| `FixedQuantileHead` | `kwargs.config` requires positive `feature_dim` and `action_count`, `quantile_count=32` (at least two), `dueling=false`. |
| `ImplicitQuantileHead` | `kwargs.config` requires positive `feature_dim` and `action_count`, `cosine_count=64`, `dueling=false`. |
| `ScalarValueStrategy` | No kwargs. |
| `FixedQuantileStrategy` | `quantile_count=32`, at least two and equal to the fixed head count. |
| `RandomQuantileStrategy` | `train_quantile_count=64`, `target_quantile_count=64`, `evaluation_quantile_count=32`, each at least two. |
| `LearnedFractionStrategy` | Positive `feature_dim`, `fraction_count=32` (at least two), `entropy_coefficient=1e-3` (non-negative). |

The lidar encoder's auxiliary fields split additional telemetry from
`base_telemetry_dim`: remaining distance and progress may be routed through a
residual auxiliary branch, with the optional start offset and residual scale.
Masked indices are zeroed before encoding. Leave those fields at their defaults
unless the feature schema intentionally adds compatible auxiliary values.

### Mamba backend selection

```yaml
temporal:
  class_path: trackmaniarl.models.temporal:MambaTemporalCore
  kwargs:
    input_dim: 256
    backend: auto  # auto | native | torch
    d_state: 16
    d_conv: 4
    expand: 2
```

`native` fails validation when its extension/kernel is unavailable. `torch` is
portable Pure PyTorch. `auto` probes native forward/backward and records its
choice and fallback reason. Both backends share parameters and checkpoint
fingerprints. No backend silently substitutes GRU.

## Implement only what changes

An extension project may supply any of these protocols: `Learner`,
`OfflineSupervisedLearner`, `Policy`,
`ModelFactory`, `ReplayStore`, `Sampler`, `FeaturePipeline`, `Evaluator`,
`RunLogger`, `CheckpointCodec` and an environment factory with `create(seed=)`.
Use `module:Symbol` paths in `run.yaml`. Do not modify the TrackmaniaRL package for an
experiment.

The normal extension loop is:

1. generate an installable project with `trackmaniarl init`.
2. implement or subclass one component under `src/<package>/`.
3. point the matching `components` entry at its import path.
4. add a deterministic test under the generated project's `tests/`.
5. run `uv run trackmaniarl validate run.yaml`.
6. run the game connection check and bounded smoke test only when the offline
   contract passes.

For example, a custom feature pipeline implements transformation for actor-time
observations and collation for replay samples:

```python
from collections.abc import Sequence
from typing import Any

import numpy as np

from trackmaniarl.core.data import Transition


class SpeedFeaturePipeline:
    def transform_observation(self, observation: Any) -> np.ndarray:
        return np.asarray([observation["speed"]], dtype=np.float32)

    def collate_observations(self, observations: Sequence[Any]) -> np.ndarray:
        return np.stack(observations)

    def collate(self, transitions: list[Transition]) -> dict[str, Any]:
        return {
            "_trackmaniarl_batch_collated": True,
            "observations": self.collate_observations([item.observation for item in transitions]),
            "actions": np.asarray([item.action for item in transitions]),
            "rewards": np.asarray([item.reward for item in transitions], dtype=np.float32),
            "next_observations": self.collate_observations(
                [item.next_observation for item in transitions]
            ),
            "terminated": np.asarray([item.terminated for item in transitions], dtype=np.bool_),
            "truncated": np.asarray([item.truncated for item in transitions], dtype=np.bool_),
        }
```

Reference it without editing the library:

```yaml
components:
  feature_pipeline:
    class_path: my_trackmania_agent.features:SpeedFeaturePipeline
```

The exact batch structure is a contract between the pipeline/sampler and the
learner. Keep it typed and deterministic and test one synthetic transition
round trip before a live run.

`collate_observations` is an optional `ObservationCollator` extension for
sequence replay. It accepts a nonempty flat sequence and returns the same
observation PyTree, dtype, and leading batch dimension as the `observations`
field of `collate`. These are the already transformed observations stored by
the actor; do not apply `transform_observation` a second time. Replay restores
the batch and sequence dimensions. The
method must depend only on the supplied observations: a final bootstrap state
may not have an associated action, reward, or transition metadata. Pipeline
errors propagate to the caller. Existing pipelines without this method keep
their previous transition-collation behavior; its synthetic final transition
cannot provide metadata for an action that has not happened. When a subclass
overrides `collate`, an inherited `collate_observations` is not used unless the
subclass also overrides it; this preserves existing custom collation behavior.

`validate` does not start TrackMania. It resolves components, writes the
redacted manifest and runs a deterministic synthetic RL or supervised update.
The `trackmaniarl train` command requires `components.environment`. For
off-policy learners it runs the asynchronous actor/learner path, collects
episodes, samples replay, applies updates and saves checkpoints. For on-policy
PPO it uses the local `Trainer` with `OnPolicySequenceSampler`. The distributed
`learner` and `actor` commands do not support PPO.

`validate` is game-free, not code-free: it imports every configured component
and invokes constructors and a learner validation update. Never validate an untrusted
configuration or Python package.

## Component responsibilities

| Contract | Required behavior | State to persist |
| --- | --- | --- |
| `Policy` | deterministic or exploratory inference | model/policy tensors when replicated |
| `Learner` | setup, update, policy access and state round trip | model, optimizer, schedules and algorithm statistics |
| `OfflineSupervisedLearner` | supervised validation without replay semantics | learner, dataset and trainer state required for exact resume |
| `ModelFactory` | construct the configured train-time model | none unless the factory is stateful |
| `EnvironmentFactory` | create one isolated environment per seed | environment state is normally episode-local |
| `FeaturePipeline` | transform one observation and collate transitions | normalization statistics, if learned |
| `ReplayStore` | append and retrieve transitions by monotonic ID | stored transitions and ID watermark |
| `Sampler` | select batches and apply priority updates | RNG, priorities and annealing state |
| `Evaluator` | evaluate a policy against the configured suite | best-result/selection state if it affects training |
| `RunLogger` | receive neutral events and close resources | remote run identity if resume needs it |
| `CheckpointCodec` | atomically save and safely load learner state | format/version metadata |

Policies and custom action selectors must honor `PolicyMode.EVALUATION` by
disabling exploratory action selection. Local and distributed evaluation pass
that mode without changing the configured actor-local exploration epsilon.
Custom policies that previously relied on distributed evaluation setting epsilon
to zero should instead use the mode argument; this also makes their behavior
consistent with local benchmarks.

Built-in collectors and Trackmania evaluators copy observations before calling
`Policy.act` or `act_with_info`, so mutating a properly copied input does not
alter environment, pipeline, or replay state. Custom observation objects must
support Python's `copy.deepcopy` and return independent mutable state from any
custom `__deepcopy__` method. Non-copyable objects can raise an exception, and
the library cannot detect a custom method that incorrectly returns shared
mutable data. Repeated references to the same object remain shared in the copy,
but distinct NumPy or Torch views of the same buffer may be copied separately;
policies must not rely on mutations through one view appearing in another.
Torch snapshots are detached from autograd. Copying observations also has a
per-decision cost, especially for image inputs.

The built-in in-memory replay takes its checkpoint snapshot while holding its
store lock. Column arrays and nested transition metadata and next-observation
overrides belong to that snapshot; subsequent mutations of the replay or the
returned state do not alter each other. Loading also copies these values, so the
caller may retain the input state independently. For object-dtype NumPy columns,
mutable elements are copied on append, owned reads, snapshot and restore;
training pipelines must still support their chosen observation and action dtypes.
Column storage does not promise preservation of cyclic references to an
observation or action array itself.
Custom mutable objects must
honor the same copying contract described above. Snapshot copying has a cost;
measure complete training runs before drawing throughput conclusions.

If resume behavior would change after recreating a component, its relevant state
belongs in the checkpoint. Do not hide configuration in module globals or read
environment variables inside hot-path objects.

## Checkpoint and warm-start rules

Resume and warm-start are different operations. For the asynchronous
off-policy runtime:

- resume requires schema 2.0, the exact architecture fingerprint, all online
  and target components, optimizers, objectives, counters, schedules and RNG.
- warm-start loads only named submodules and always produces a match report.
- only exact name, shape and dtype matches are copied.
- zero matches and missing required tensors are errors.
- BC initialization requires every selected tensor. A batched LiDAR wrapper
  explicitly identifies its frame encoder through `bc_encoder_path`.
  See [BC transfer](bc-transfer.md) for supported targets and action priors.
- pre-2.0 checkpoints are rejected. Warm-start accepts current compressed
  checkpoints only.

Composite module authors must declare non-tensor attributes that affect inference
in a `fingerprint_parameters` tuple, for example `("residual_scale",)`.
The architecture fingerprint includes the current values from all named
submodules. Extend the parent's tuple when subclassing. Graph encoders declare
their residual scales and incident gate thresholds this way.

For discrete value models, exact resume requires the current architecture
fingerprint and a matching run fingerprint. Policy-only loading can still read
weights with a matching tensor-only fingerprint. It emits a `RuntimeWarning`
because it cannot verify non-tensor settings. Use the original model
configuration and evaluate the policy before training.

The local on-policy `Trainer` used by PPO persists a separate schema 2.0 state
containing its semantic run fingerprint, learner and counters. Its replay-store
and sampler entries are empty. Do not pass that checkpoint to distributed
`resume` or `learner --checkpoint`. Exact resume does not reload the original warm-start
artifact. The run fingerprint includes effective component parameters, every
Python source file in both the declared and resolved component packages and
configured geometry and pace-reference file contents. Logging choices,
`run_id`, artifact locations and evaluation map file locations do not define
training identity.

Stable RL component names are `encoder`, `temporal`, `head` and `strategy`
under `online` and `target`. Mamba's resolved kernel backend is runtime metadata
and may change without changing its parameter fingerprint.

Behavior cloning has a separate exact-resume artifact, `bc-latest.pt`, bound to
`bc-dataset-manifest.json`. Its best open-loop policy checkpoint is not a full
trainer resume. See [imitation learning](imitation-learning.md).

## RunSpec layout

The root fields are intentionally small:

- `api_version`: serialized contract version, currently `2.0`.
- `run_id`, `seed`, `artifacts_dir`: identity and local output ownership.
- `components`: import paths and constructor keyword arguments.
- `training`: batch, replay, update, evaluation and checkpoint schedule.
- `distributed`: chunking, timeouts, message limits, exploration profiles and
  the name of the token environment variable.
- `evaluation`: immutable map/geometry suite and acceptance thresholds.
- `metadata`: descriptive, serializable experiment metadata only.

Unknown fields fail validation. Start a new run directory when immutable
configuration, component source or contracts change. Resume only a compatible
run.

## Adding code to the library itself

Promote a component from an extension project only when it is reusable across
runs. Put generic mechanisms in `core`, algorithms in `algorithms`, network
modules in `models` and Trackmania-only behavior in `trackmania`. Expose a
stable built-in entry point only after deterministic contract, checkpoint and
resume coverage. Distributed changes additionally need idempotency, size-limit
and slow-learner tests.

See [architecture.md](architecture.md) for dependency direction and
[development.md](development.md#adding-a-public-component) for the acceptance
checklist.

## Namespaces

| Namespace | Responsibility |
| --- | --- |
| `trackmaniarl.core` | contracts, run spec, trainer, data and replay |
| `trackmaniarl.algorithms` | learners, targets, losses and objectives |
| `trackmaniarl.models` | encoders, temporal cores, heads, strategies and factories |
| `trackmaniarl.distributed` | authenticated actor/learner transport, WAL and spool |
| `trackmaniarl.trackmania` | TrackMania environment collection adapter |
| `trackmaniarl.observability` | manifest, JSONL events, artifacts and optional adapters |
| `trackmaniarl.experiments` | evaluation suites and study strategies |
| `trackmaniarl.project` | generated local extension project |

The package-root exports below are the supported Python import surface for RunSpec 2.0.
Anything prefixed with `_`, or absent from these exports and the documented
component paths, is internal and may change between package releases.

| Import root | Supported exports |
| --- | --- |
| `trackmaniarl.core` | contracts (`Learner`, `OfflineSupervisedLearner`, `Policy`, `BehaviorPolicy`, `ExploratoryPolicy`, `ReplicablePolicy`, `ModelFactory`, `ReplayStore`, `Sampler`, `FeaturePipeline`, `EnvironmentFactory`, `Evaluator`, `RunLogger`, `CheckpointCodec`), data (`Transition`, `Trajectory`, `TrainingBatch`, `BatchRequest`, `PriorityUpdate`, `EpisodeArtifact`), RunSpec/evaluation models, replay implementations, `ResolvedRun`, `resolve_run`, `validate_resolved_run`, `Trainer`, `TrainingResult`. |
| `trackmaniarl.algorithms` | `DiscreteValueLearner`, `SoftActorCritic`, `RandomizedEnsembleSAC`, `TruncatedQuantileCritic`, `ProximalPolicyOptimization`, `StableDiscreteSoftActorCritic`, Torch execution models and adaptive clipping types. |
| `trackmaniarl.models` | composite model/factory and frame adapter, Gaussian/categorical/PPO actors, continuous and quantile critics, general geometry encoders, SimBaV2 blocks and projection helper. Composable value heads, strategies and temporal cores use the documented `trackmaniarl.models.heads`, `.strategies` and `.temporal` paths. |
| `trackmaniarl.trackmania` | environment config/factory, lidar and telemetry pipelines, lidar encoder, telemetry TQC factory/evaluator, collector types, action-table builder and boundary/trajectory recording helpers. Behavior-cloning APIs live under the documented `.imitation_learning` path. |
| `trackmaniarl.experiments` | `EvaluationResult`, `aggregate_results`, `StudySpec`, `StudyRunner` and `FallbackStrategy`, orchestration dependencies are optional. |
| `trackmaniarl.observability` | `AsyncEpisodeWriter`, `write_run_manifest` and optional `WandbTracker`. |
| `trackmaniarl.distributed` | lazy `ActorRuntime` and `Coordinator` exports, importing/using them requires the `distributed` extra. |

`StudySpec` describes a bounded reproducible parameter study. `StudyRunner`
executes its strategy and `FallbackStrategy` provides deterministic local
selection when an optional external orchestrator is not used. Evaluation
results are aggregated independently of training. Collector and asset helpers
are lower-level building blocks for custom Trackmania workflows. The CLI is the
recommended path for ordinary recording and evaluation.

Only the documented module locations are public runtime API.
