# REDQ pedal and finish diagnostics

REDQ remains experimental. Measure pedal overlap and input coverage together.
Keep runs with forced brake overrides separate from normal policy evaluation.

## Check the entire episode

The distributed `train/episode` event includes `control/pedal_overlap_gt_025_fraction`
and `control/pedal_coverage`. W&B maps these to
`episode/control_pedal_overlap_gt_025_fraction` and `episode/control_pedal_coverage`.
Evaluation exports `eval/issued_pedal_overlap_gt_025_fraction`,
`eval/issued_brake_mean` and `eval/issued_pedal_coverage`. Overlap requires
both pedals strictly above 0.25 in the same measured step. A brake tap is
a separate command and contributes zero sustained overlap. Check coverage
before interpreting a low fraction. Missing inputs do not count as coasting.

The first 50 steps still have a separate `start/both_fraction` indicator
with an inclusive 0.5 threshold. OpenPlanet reports the policy request as
`control/policy_command` and the backend command as `control/issued_command`.
Keyboard pedals are pressed only above 0.5. Issued commands establish
neither physical input nor acknowledgement by the game.

## Opt in for a separate experiment

Start from a fresh copy of the complete REDQ configuration with a new run
ID and output directory. In `components.learner.kwargs` replace the scalar
coefficient with this YAML entry and retain the other settings.

```yaml
entropy_coefficient: [0.002, 0.002, 0.2]
```

The [REDQ learner](algorithms.md#redq--randomizedensemblesac) keeps the
original class path and update schedule. The target subtracts the weighted
log density from the minimum sampled target Q. The actor minimizes that
same entropy term minus the ensemble mean Q. Both use a single draw for
the action and its density. Changing the weights affects both objectives.

The experimental configuration also has a compatible Python class path.
Keep the existing model factory, replay and budget settings. This form
requires the Trackmania control bounds and a scalar steering temperature.

```yaml
components:
  learner:
    class_path: trackmaniarl.algorithms.pedal_entropy:PedalEntropyREDQ
    kwargs:
      pedal_alpha: 0.002
      entropy_coefficient: 0.2
```

Both forms use the same optimizer code. The dedicated class retains the
`pedal_entropy_v1` checkpoint marker and has its own training identity.
Keep the original class and configuration when resuming. Loading weights
does not bypass full source and checkpoint fingerprint checks. The
[shutdown grace period](configuration.md) allows a strict learner to
drain credit after the actor stops. Native trace storage must support
hard links in its staging and archive directories.

## Which brake signal to inspect

For continuous actions in this native graph profile, compare the issued
`[gas, brake, steer]` action with the **next** observation. The critic receives
the continuous action separately. Use `action[1]` or `info["control_brake"]`
for pedal magnitude. The [native decoder](../trackmaniarl/trackmania/native_headless/full_qr/native_features.py)
reads an unsigned integer for the brake field. In the V5 graph observation
it appears at `physics[11]` (zero-based).

The brake flag can be zero while the policy requests partial braking.
Use the command magnitude to measure overlap. Compare finish rate, valid
race times, collisions and steering stability with the same reward settings.

## Why a late finish can add zero points

The [reward calculation](../docs/reward-function.md) floors the time adjustment
at the negative of the base finish reward. Consider a profile with `finish_reward=70`,
`time_attack_target_s=35`, `time_attack_linear_scale=2` and
`time_attack_bonus_scale=0`. For a successful finish at time `t` in seconds,
the sum of the two finish terms is `max(0, 70 + 2 * (35 - t))`.

| Race time | Base finish | Time adjustment | Net finish |
|---:|---:|---:|---:|
| 35 s | 70 | 0 | 70 |
| 60 s | 70 | −50 | 20 |
| 69.95 s | 70 | −69.9 | 0.1 |
| 70 s or later | 70 | −70 | 0 |

The finish still counts. Progress, velocity, time cost and collisions can
still change the last step's reward. The project defaults disable the time adjustment.
The 70-second cutoff depends on these settings and cannot explain updates
from episodes that never reached the finish.

## Check the SDK without the game

Run the following from the repository root with the development dependencies.
The tests use synthetic telemetry and a short trajectory. They verify the
separation of actions and flags and the reward arithmetic. The replay statistics
above come from the offline study and require its data to reproduce.

```bash
python -m pytest -q tests/unit/learning/test_redq_entropy.py tests/unit/trackmania/test_native_continuous.py tests/integration/trackmania/test_time_attack_reward.py
```
