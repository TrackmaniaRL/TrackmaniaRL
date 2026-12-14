# Python quickstart

[Documentation index](README.md) · [Public API](public-api.md) · [SDK reference](sdk.md)

## Run without the game

Use Python 3.12 and the 1.5.0 wheel. In a fresh environment with CPU PyTorch,
install the wheel with `pip install ./trackmaniarl-1.5.0-py3-none-any.whl`.
After publication, `pip install trackmaniarl==1.5.0` installs the same version.

A DQN learns to select the lit position among three cues. A correct action earns
two points and a miss costs one. Each evaluation episode has 12 decisions, so
the best possible score is 24. The baseline uses the same seed and untrained
model. Evaluation uses four fresh episodes with a separate seed range.

```python
from trackmaniarl import cpu_dqn, evaluate, fit, initial_policy, load_policy
from trackmaniarl.recipes.cpu import CueEnvironment

spec = cpu_dqn()
print(evaluate(initial_policy(spec), CueEnvironment()))
trained = fit(spec, directory="first")
print(trained.last_checkpoint, trained.policy_path)
actor = load_policy(trained.policy_path)
print(evaluate(actor, CueEnvironment()))
actor.reset()
print(actor.predict([0.0, 1.0, 0.0]))
```

With the default seed the [tested example](../examples/game_free.py) reaches
24 after 192 transitions and 180 optimizer updates. Run it with
`python game_free.py --output first` in a fresh directory. It also resumes from
the first periodic checkpoint and checks that the final evaluation matches.
The task tests the learning loop. It provides no evidence of driving ability.

Change the reward with `cpu_dqn(bonus=3.0)` and evaluate against
`CueEnvironment(bonus=3.0)`. To replace just the encoder, save the following
as `my_model.py` in an importable package or module.

```python
from torch import nn

class SmallEncoder(nn.Module):
    output_dim = 7

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, self.output_dim), nn.Tanh())

    def forward(self, cues):
        return self.net(cues)
```

Use `from my_model import SmallEncoder` and
`fit(cpu_dqn(encoder=SmallEncoder), directory="second")`. Keep this module
installed wherever you load the policy. Local classes and lambdas cannot be
resolved by a new process.

## Train from a configuration

The [uv](https://docs.astral.sh/uv/) starter packages a custom encoder,
CPU PyTorch and a complete `run.yaml`. After publication run

```bash
trackmaniarl init my-agent --template starter --device cpu
cd my-agent
uv sync
```

For a draft wheel, add `--find-links /absolute/path/to/dist` to `uv sync`.
Save this as `train.py` in the generated project and run `uv run python train.py`.

```python
from trackmaniarl import fit, load_policy

result = fit("run.yaml")
print(result.last_checkpoint)
print(load_policy(result.policy_path).predict([1.0, 0.0, 0.0]))
```

`fit` resolves relative assets against the YAML directory and closes the logger.
For Python specs set `directory=` explicitly when assets live elsewhere.
The [command-line wrapper](../examples/train.py) accepts `--resume path/to/checkpoint.pt`.
Resume the latest full save with `fit("run.yaml", resume=result.last_checkpoint)`.
Resume keeps the original budget. Use the same code, configuration and assets.
If you changed package versions, check the [upgrade guide](upgrading-1.5.md).
An older save cannot overwrite a newer update or a later collection step at
the same update. To branch from the first checkpoint, continue the Python
session above in the directory containing `run.yaml`.

```python
from trackmaniarl import RunSpec, fit

branch = RunSpec.from_yaml("run.yaml").model_copy(update={"run_id": "continued"})
resumed = fit(branch, resume=result.checkpoints[0])
assert resumed.training_run_id == result.training_run_id
```

External resumes reserve their destination before constructing the run.
Two branches from the same training run share a training identity and
cannot count as independent training seeds.

For more control use `run = resolve_run(spec, base_dir=directory)` and
`Trainer(run).train()` with `run.logger.close()` in a `finally` block.
Use the [distributed workflow](distributed-setup.md) for separate actors and
learners. See [policy export](public-api.md#inference-and-recovery) for
evaluated snapshots, inference files and resumable training state.

For local training, Ctrl+C during collection or a learner update does not save
the partially completed cycle. Resume from a previously completed checkpoint;
work since that checkpoint is lost. If no checkpoint has been saved yet, restart
the run. Periodic checkpoints limit the amount of work that can be lost.
New local checkpoints record whether a periodic evaluation remains due. Resume
finishes outstanding updates and then runs the evaluation before collecting
more data. A small receipt beside the checkpoint records successful completion;
preserve the receipt, `evaluation-checkpoints/` and evaluation artifacts when
moving recovery files. For checkpoint-aware evaluators, the receipt checks the
checkpoint and snapshot hashes; for the built-in evaluator it also checks the
required `evaluation.json` artifact.
If a stop file is already present when a periodic evaluation is due, the trainer
defers it until resume. If the stop arrives during an active Trackmania
evaluation, training stops cleanly and the incomplete evaluation is repeated
after removing the stop file and resuming from the saved checkpoint.
An absent, invalid, moved or outdated receipt or artifact causes the evaluation
to run again. Custom evaluators without `set_checkpoint` do not receive a
snapshot, and are responsible for preserving their own result artifacts.
If a process stops after evaluation completes but before the receipt is saved,
the evaluation may be repeated. This does not guarantee durability across a
power failure.

Local evaluations with checkpoint-aware evaluators use a separate full snapshot
in `evaluation-checkpoints/`, so later recovery saves cannot change its bytes.
These snapshots can be as large as a full training checkpoint. By default,
`evaluation_snapshot_keep_last` retains two recent snapshots. If
`checkpoint_keep_last` is also configured, the lower limit applies. Set both
values to null for unlimited retention. Existing snapshots already present when
bounded evaluation retention is first enabled are preserved and may be removed
manually after archiving. A snapshot referenced by `evaluation.json` and an
in-progress snapshot are protected even when that exceeds the limit. Interrupted
evaluations can temporarily leave additional snapshots. Custom evaluators that
retain historical results must archive the referenced snapshots before they are
pruned. With unlimited retention, these snapshots accumulate until the user
removes them.

## Plug in a model

Download and run [custom_model.py](../examples/custom_model.py):

```bash
python custom_model.py
```

It combines a custom PyTorch encoder with the bundled identity temporal core,
scalar Q head and scalar value strategy. Two observations produce a `(2, 3)`
tensor of action values. The weights are untrained.

The encoder consumes individual frames and declares its `output_dim`; sequence
history belongs to the temporal core. In an installed project, use an importable
path such as `my_agent.models:MyEncoder` instead of the standalone example's
`__main__:MyEncoder`. See [model composition](sdk.md#value-model-composition)
for quantile heads, recurrence and full training configuration.

For live driving, continue with the [game quickstart](quickstart.md).
