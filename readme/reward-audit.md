# Does a faster lap earn more reward?

Run the [reward audit](../examples/reward_audit.py) from a source checkout or
unpacked source distribution. It needs only Python and reads no run data
unless you supply an event log.

```console
python examples/reward_audit.py
```

The synthetic example includes three finishes and one failed attempt. Each
variant scores the same three finishes. The middle lap originally scores
highest despite taking one second longer than the fastest lap.

| Lap time | Logged return | Projected velocity contribution | Half contribution | No contribution |
| --- | --- | --- | --- | --- |
| 35 s | 100 | 10 | 95 | 90 |
| 36 s | 102 | 15 | 94.5 | 87 |
| 37 s | 96 | 12 | 90 | 84 |

Two of the three pairs favor the faster lap at the original scale. All three
favor it in both alternatives, but their mean returns differ. These numbers
come from the synthetic example. They carry no performance claim for a trained
policy.

## Audit a recorded run

Use the distributed logger's `events.jsonl` for one map and one reward
configuration. Keep training and evaluation separate. The default phase is
`eval/episode`. To inspect training laps and try different multipliers, run

```console
python examples/reward_audit.py artifacts/my-run/events.jsonl --event train/episode --term reward/projected_velocity --factors 0.75 0.5 0
```

Each selected event needs a `payload` containing the `finished` flag. The
script counts failed attempts under `dnf` and finishes without explicit
`finish_time_source="race_clock"` under `excluded_clock`. For each remaining
lap it needs a positive `finish_time_s`, the undiscounted `return` and the
logged sum for the chosen [reward component](../docs/reward-function.md).
Missing or non-finite measurements fail the audit. Local rollout summaries
without component totals cannot supply these inputs.

The script computes `return + (factor - 1) * component`. Factor 1 always
preserves the original return. Factor 0 removes the term. The signed
`reward/projected_velocity` and positive quadratic `reward/projected_speed`
are separate terms. A disabled component already contributes zero. Changing
its multiplier cannot recover the missing signal.

Each unordered pair with different finish times contributes once to
`pairs`. A strictly larger score for the faster lap contributes to
`faster_higher`. Score ties count separately and remain in the denominator.
`agreement` is the fraction `faster_higher / pairs`, or null when no two
times differ. The comparison takes quadratic time, so use a fixed sample
such as 200 completed laps for a large log.

Compare the return range and mean as well as agreement before choosing a
candidate for resumed training. Reweighting logged totals cannot model
changed trajectories, discounting, clipping rules or the effect on failure
rates. To test policy quality, train separately and evaluate across matched
seeds, reporting all attempts and their finish rate.
