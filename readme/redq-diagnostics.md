# REDQ pedal and finish diagnostics

The campaign operator reports that REDQ now finishes maps. REDQ remains
experimental. Exclude runs with forced zero brake from the policy's personal
bests because the intervention changes the controls.

An earlier study used a copy of the seed 17 checkpoint after 245,000 updates.
That run had no recorded finish at the time. The actor often commanded gas
and brake together. Lowering the entropy weight on the pedals reduced the
overlap on saved observations. The study did not test the modified actor
in the game.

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
the action and its density. The historical actor-only experiment below
isolated the second effect. A full training run changes both objectives.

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

Across 12,000 recorded transitions, that field was either 0 or 1. All 1,229
ones matched a brake command above 90%, with zero mismatches across the
sample. The largest command with the flag off was 0.89996 and the smallest
with it on was 0.90013. These data leave the exact boundary unresolved.
The SDK reads the flag from the capture. A zero flag can coexist with a
substantial brake command, and the sample cannot establish when braking
starts affecting vehicle dynamics.

## What changed after 600 actor steps

Both offline branches started with the same actor weights and Adam state.
They reused ten batches in the same order with matching noise and kept
all ten critics frozen. The study measured deterministic actions on 511
held-out transition IDs from the same replay buffer. Entropy weights below
follow the action order.

| Branch | Gas, brake, steer weights | Mean gas | Mean brake | Both pedals above 25% |
|---|---|---:|---:|---:|
| Control | 0.2, 0.2, 0.2 | 0.513 | 0.490 | 511/511 (100%) |
| Lower pedal weights | 0.002, 0.002, 0.2 | 0.848 | 0.098 | 2/511 (0.4%) |

These are paired results after 600 actor-only steps. A policy can exploit
errors in frozen critics, and a faster car may visit different states.
An independent run should change only the pedal weights first and compare
finish rate, valid race times, collisions and steering stability. Keep
discount and reward changes in separate comparisons.

## Why a late finish can add zero points

The [reward calculation](../docs/reward-function.md) floors the time adjustment
at the negative of the base finish reward. This study used `finish_reward=70`,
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
still change the last step's reward. The profile separately penalized a
timeout by 2 points. The project defaults disable the time adjustment.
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
