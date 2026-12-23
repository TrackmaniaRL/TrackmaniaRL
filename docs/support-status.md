# Support status for 1.5.1

Use the [algorithm matrix](../readme/algorithms.md) to choose a compatible
learner, replay store and model. The [release checklist](../readme/development.md#release-checklist)
distinguishes CPU checks from validation on a running game or GPU.

| Surface | Status and purpose |
| --- | --- |
| RunSpec 2.0, typed contracts, component resolution | Public SDK |
| `init`, `inspect-config`, `validate` | Supported project setup and offline validation |
| `track check`, boundary/trajectory recording, geometry building, `track from-ghost` | Own-map asset workflow; ghost corridors approximate the driven line rather than physical track walls |
| `train`, `resume`, `smoke`, `learner`, `actor` | Supported asynchronous off-policy workflow |
| PPO `train`, `resume`, `smoke`, `benchmark` | Supported local on-policy workflow with telemetry, LiDAR, camera or paired inputs. Distributed PPO is unsupported |
| DQN, QR-DQN, IQN, FQF | Supported discrete value learners. See [graph profiles](../readme/graph-recipes.md) for one-step uniform QR-DQN and IQN |
| SAC, TQC, base stable discrete SAC | Supported one-step off-policy actor-critics. SD-SAC with entropy matching or forward KL remains experimental |
| REDQ | Experimental ensemble learner. Validate the update budget and pedal settings for your setup |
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
| [Camera IQN, nearest-neighbor filtering and artifact checks](../readme/driving-workflows.md) | Experimental. Tests use synthetic laps on one map. Live recording and driving still need validation. |
| [Repository scripts](../readme/development.md#repository-scripts) | Source-only utilities for evaluation, analysis, diagnostics and release checks |

## What the tests cover

The CPU suite checks how components interact and how training recovers from
interruptions. GPU precision, native environment parity, live camera timing,
controller response and sustained networked training need separate hardware runs.

To compare policies, fix the map, checkpoint selection rule, trial budget
and time limit. Record finish rates and race-clock coverage. Repeated trials
of one checkpoint measure repeatability. Use independent training seeds to
estimate training variability and held-out maps to evaluate transfer.
See [comparing training runs](../scripts/study/README.md).

Resume requires compatible RunSpec and checkpoint schemas and the original
training fingerprint. Episode logs and map geometry use separate versioned formats.
