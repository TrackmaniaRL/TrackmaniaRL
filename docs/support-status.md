# Support status for 1.5.0

Use the [algorithm matrix](../readme/algorithms.md) to choose a compatible
learner, replay store and model. The [verification report](reviews/1.5.0-verification.md)
covers failure handling and recovery. Driving performance on unseen maps
requires a separate evaluation.

| Surface | Status and purpose |
| --- | --- |
| RunSpec 2.0, typed contracts, component resolution | Public SDK |
| `init`, `inspect-config`, `validate` | Supported project setup and offline validation |
| `track check`, boundary/trajectory recording, geometry building, `track from-ghost` | Own-map asset workflow; ghost corridors approximate the driven line rather than physical track walls |
| `train`, `resume`, `smoke`, `learner`, `actor` | Supported asynchronous off-policy workflow |
| PPO `train`, `resume`, `smoke`, `benchmark` | Supported local on-policy workflow with telemetry, LiDAR, camera or paired inputs. Distributed PPO is unsupported |
| DQN, QR-DQN, IQN, FQF | Supported discrete value learners. See [graph profiles](../readme/graph-recipes.md) for one-step uniform QR-DQN and IQN |
| SAC, TQC, base stable discrete SAC | Supported one-step off-policy actor-critics. SD-SAC with entropy matching or forward KL remains experimental |
| REDQ | Research implementation. Map finishes reported by the campaign operator. Independent benchmark verification pending |
| `fit`, `evaluate`, `export_policy`, `load_policy` | [Local Python API](../readme/public-api.md) for learning, evaluation and trusted policy bundles |
| RGB vision pipeline, frame stacking, CNN encoder | Supported library components, optional desktop capture via `[vision]`, see [vision setup](../readme/vision.md) |
| `benchmark`, optional window recording | Supported checkpoint evaluation, Windows-only recorder |
| `track record-demo`, `offline-pretrain`, `bc-train`, `bc-benchmark` | Supported demonstration and imitation workflows, subject to documented data contracts |
| [BC initialization](../readme/bc-transfer.md) | Compatible LiDAR, camera and paired encoders for all nine families. Temporal weights require matching value-model cores. Algorithm-specific support levels still apply |
| Unsupported BC combinations | No built-in telemetry-only BC preset, continuous supervised policy head, or recurrent BC adapter for actor-critic learners. Discrete priors require matching action IDs |
| Experimental variants | Width-weighted FQF, SD-SAC comparison profile, per-axis REDQ temperatures and the dedicated driving camera workflow require separate evaluation |
| `track record-recovery` | Guarded, opt-in human intervention collection, requires an attentive human |
| `recovery-finetune` | Supported incident-gated graph adapter training with held-out selection and policy-only checkpoints, not an arbitrary-model trainer |
| `demo-benchmark`, `diagnose expert` | Diagnostic expert replay/policy comparison, distinct from learned-policy benchmarking |
| `dagger-collect` | Supported teacher-labelled student collection, episode archives and subsequent BC training |
| Trajectory tracking/stitching/synthetic recovery/optimisation | Supported map-specific tools. Configure timing and provenance explicitly. Synthetic labels and search results require live evaluation |
| Graph IQN V1–V6, residual GRU, Mamba | Optional model families whose graph layers are required implementation dependencies, not public aliases |
| W&B | Optional projection of authoritative local logs, no account required for default workflow |
| Gemini/Optuna orchestration | Optional experiment scheduling, no speed or reliability guarantee |
| `benchmarks/tmrl_test_track/` | Reproduce the policy comparison on the TMRL test track from a source checkout |
| `benchmarks/headless_diagnostics/` | Compare headless telemetry and timing against the Windows game using local captures |
| [Camera IQN, nearest-neighbor filtering and artifact checks](../readme/driving-workflows.md) | Experimental. Tests use synthetic laps on one map. Live recording and driving still need validation. |
| `scripts/` | Maintainer distribution checks, soak verification and analysis, not public Python API |

## What the evidence covers

The earlier campaign covered DQN, QR-DQN, IQN, FQF, PPO, SAC, TQC and base
SD-SAC. The operator has since reported REDQ finishes as well. The portfolio's
historical headless trials reused one training seed (17) and a 50 ms decision
interval. Thirty deterministic attempts with the same weights measure
repeatability under that setup. They cannot establish a ranking across seeds
or transfer to new maps. The historical FQF* objective used width weighting.
Treat current uniform-pair FQF regression as a different objective. The live
QR-DQN series also used separate weights. No historical time or finish rate
is attributed to the new packaged profiles.

The next driving study needs independent training seeds, a fixed selection
rule and budget, held-out maps, race-clock coverage and a fresh evaluation
of the selected checkpoint. Live camera latency, controller response,
two-actor endurance, GPU throughput and native environment parity need
separate hardware runs. Check [benchmark evidence](../benchmarks/README.md)
before comparing results. Keep REDQ's progress and actor/critic budgets
visible while verification continues.

Benchmark reproductions live in `benchmarks/`. Historical reports stay in
`docs/benchmarks/`. Local checkpoints, recordings, databases and generated logs
remain ignored and are not distributed. Preserve them separately if reproducing
an old result. No local training data was deleted for this release cleanup.

Only the documented RunSpec and checkpoint schemas are accepted. Other versions
and private CLI helper aliases are rejected.
Version numbers belonging to other formats (for example JSONL events or geometry)
are independent contracts, not reasons to remove working data support.
