# TrackmaniaRL documentation

![TrackmaniaRL logo](../docs/assets/trackmaniarl-logo.png)

The [changelog](../CHANGELOG.md) tracks package versions. The configuration
and checkpoint schemas both remain at 2.0. Historical reviews and benchmarks
refer to the versions used for those runs.

## Start here

If you trained with 1.4.1, [check which files you can reuse](upgrading-1.5.md)
before you upgrade. The [verification report](../docs/reviews/1.5.0-verification.md)
lists the CPU tests and the checks that still need a game or GPU.

## Tutorials: learn by doing

- [Python quickstart](python-quickstart.md): run a game-free example, train from a
  configuration and plug in a model.
- [Game quickstart](quickstart.md): set up Trackmania, train on your own map and
  evaluate a checkpoint. Read the driver warning before installing on Windows.
- [Python examples](../examples/README.md): explore runnable examples after the quickstart.

- [Graph QR-DQN and IQN](graph-recipes.md) for a one-step reference on your map.
- [Reward audit](reward-audit.md) for comparing returns with race times on the same laps.

## How-to guides: complete a task

- [Trackmania integration](trackmania.md): connect Openplanet, set up controls and
  prepare map geometry.
- [Distributed setup](distributed-setup.md): train with actors on multiple computers.
- [Native headless and the full QR profile](headless-full-qr.md): prepare a native
  deployment and choose a model. This mixed guide also describes the runtime contract
  and historical profile; it requires caller-supplied assets and references.
- [Vision](vision.md) and [vision BC](vision-bc.md): use camera observations or
  train with demonstrations.
- [Camera policies and evaluation](driving-workflows.md) cover IQN initialization,
  nearest-neighbor action filtering and checking saved benchmark trials.
- [Benchmark reproductions](../benchmarks/README.md) include map-specific settings,
  run planning and report generation for use from a source checkout.
- [Imitation learning](imitation-learning.md): record demonstrations and use BC,
  DAgger or recovery workflows.
- [Performance](performance.md), [observability](observability.md) and
  [troubleshooting](../docs/troubleshooting.md): investigate training, capture,
  telemetry, controller and device problems.
- [Recording](../docs/recording.md): capture optional video evidence of a benchmark.
- [Development](development.md): add components, run checks and prepare releases.
- [Roadmap](../docs/roadmap.md): proposed multi-map evaluation and maintenance work.

## Extending and maintaining the library

Use the [SDK guide](sdk.md) for component contracts and the [development
guide](development.md) for testing and release workflows.

## Reference: look up details

- [Configuration](configuration.md): components, rollout and replay settings,
  execution device and evaluation rules.
- [Algorithms](algorithms.md): supported algorithms and model combinations. Generated
  `run.yaml` uses IQN/lidar, `run-ppo.yaml` uses PPO/telemetry, and
  `run-ALGORITHM-vision.yaml` selects camera observations for each RL family.
- [Public API](public-api.md) and [SDK guide](sdk.md): extension boundaries,
  component factories, model composition and checkpoint handling.
- [Observability](observability.md): metrics and incident signals.
- [Support matrix](../docs/support-status.md): supported paths and their contracts.
- [Repository layout](../docs/repository-layout.md): where to find the package,
  examples, tests and local experiment data.

## Explanations: understand how it works

- [Library data flow](../docs/library-architecture.md) and
  [runtime architecture](architecture.md): how observations become actions,
  transitions and learning batches.
- [Replay and sequences](replay-and-sequences.md): n-step targets, terminal masks,
  PER, recurrent history and fresh PPO rollouts. It also includes configuration recipes.
- [Reward construction](../docs/reward-function.md): how the Trackmania reward is built.
- [Vision](vision.md): capture, frame stacking, CNNs and PPO behavior.

## From setup to an evaluated policy

For a training run, `validate` performs a synthetic learner update and checkpoint
round trip; `smoke` exercises the game. Resume with a full training checkpoint as
explained in the [SDK guide](sdk.md). Evaluate with `benchmark`, keeping every
attempt, finish rate, finish times and telemetry quality.

Tests establish component and workflow behavior. Racing results require live
experiments. Camera capture uses a visible desktop viewport and does not provide
an atomic image/telemetry snapshot. PPO is supported locally, while distributed
learner/actor execution is an off-policy workflow.
