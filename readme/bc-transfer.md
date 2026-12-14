# Camera observations and imitation learning / BC to RL

Choose a learner in the first column and follow its row to the input you
want. The Trackmania template includes all 36 combinations. LiDAR uses map
boundaries and telemetry. Fusion adds an image stack. Even a camera-only
policy uses OpenPlanet telemetry for rewards and episode status. The headless
road schematic uses a different observation format.

| Algorithm | Telemetry | LiDAR | Camera | Fusion | Default transfer | Optional action prior |
|---|---|---|---|---|---|---|
| DQN | run-q | run-q-lidar | run-q-vision | run-q-lidar-vision | encoder, temporal | scalar Q |
| QR-DQN | run-qr | run-qr-lidar | run-qr-vision | run-qr-lidar-vision | encoder, temporal | repeat across quantiles |
| IQN | run-iqn | run-iqn-lidar | run-iqn-vision | run-iqn-lidar-vision | encoder, temporal | implicit quantiles |
| FQF | run-fqf | run-fqf-lidar | run-fqf-vision | run-fqf-lidar-vision | encoder, temporal | implicit quantiles |
| SAC | run-sac | run-sac-lidar | run-sac-vision | run-sac-lidar-vision | actor encoder | none |
| REDQ | run-redq | run-redq-lidar | run-redq-vision | run-redq-lidar-vision | actor encoder | none |
| TQC | run-tqc | run-tqc-lidar | run-tqc-vision | run-tqc-lidar-vision | actor encoder | none |
| SD-SAC | run-sd-sac | run-sd-sac-lidar | run-sd-sac-vision | run-sd-sac-lidar-vision | actor encoder | categorical logits |
| PPO | run-ppo | run-ppo-lidar | run-ppo-vision | run-ppo-lidar-vision | actor encoder | none |

Append `.yaml` to each file name. The separate default `run.yaml` uses IQN
with an unwrapped LiDAR encoder. The four value-only telemetry profiles use a
33-field MLP. A camera checkpoint needs a matching camera encoder. There is
no built-in supervised source for the telemetry-only MLP.

## Start a fresh run

Set map identifiers, asset locations, capture settings and device in both files.
Follow [the archive instructions](vision-bc.md) to prepare independent complete
episodes. In a fresh Trackmania project, add the vision extra for screen capture.
Then train BC and initialize one compatible RL
configuration. Use the best checkpoint from the actual attempt directory.

```powershell
uv add "trackmaniarl[trackmania,distributed,vision]"
uv run trackmaniarl bc-train run-bc-vision.yaml --demo demonstrations/vision
uv run trackmaniarl train run-sac-vision.yaml --model-initialization-checkpoint artifacts/trackmania-bc-vision/checkpoints/bc-best-validation.pt
```

Replace `run-sac-vision.yaml` with any camera profile in the table. Use
`run-bc-lidar.yaml` with a LiDAR target or `run-bc-lidar-vision.yaml` with
a fusion target. The generated `-lidar` and `-lidar-vision` profiles mask
current controls like BC. For an older configuration check this setting,
the control interval, image conversion and telemetry layout. The paired
pipeline requires a LiDAR history of one. A custom geometry path may differ.

For Python or YAML, the equivalent option is
`components.learner.kwargs.model_initialization_checkpoint`. YAML paths are
relative to the project. The CLI resolves an explicit path from the current
directory. Keep the existing algorithm settings and add only the desired keys.

```yaml
# Optional actor and critic initialization in components.learner.kwargs
model_initialization_checkpoint: artifacts/trackmania-bc-vision/checkpoints/bc-best-validation.pt
warm_start_submodules: [actor, critics]
```

The default selection for all five actor-critic learners is `[actor]`.
`critics` selects both Q branches, every ensemble member or PPO's value
encoder. Each branch owns its parameters. Initializing every ensemble member
with the same representation can reduce diversity. Compare it with the
actor-only baseline. Targets are built from the initialized online model.
BC optimizer state, counters, RNG, replay and normalizers are excluded.
PPO uses local on-policy training and collects new rollouts.

For Q, QR, IQN and FQF the default is `[encoder, temporal]`. Use `[encoder]`
to keep a new temporal core. GRU transfer requires matching recurrent modules,
sequence settings and a compatible history contract. Standard image stacks
are part of preprocessing. The stateful driving camera recipes have a separate
160×90 input with vehicle state. They cannot substitute for the ordinary
stacked 84×84 CNN, and the five actor-critic learners have no recurrent BC
state adapter. Use [the driving workflow](driving-workflows.md) for its
specialized export and exploration settings.

## Recurrent LiDAR windows

For the [eight-frame BC example](imitation-learning.md#configuration), set
`training.sequence_length: 8` and LiDAR `history_length: 1` in the value-based
RL run. Select both `encoder` and `temporal`. Build the matching GRU, use the
same 17 telemetry fields, 12 spatial bins and decision interval, and keep
`include_control_inputs: false` on both sides. A BC window that masks only
its newest controls exposes older controls that independently masked replay
frames cannot supply. That conversion is unsupported.

The saved BC window length must equal the replay sequence length. The
warm start copies the encoder and GRU weights. BC repeats its first frame
to fill a window. An RL policy starts from zero hidden state and
carries it across decisions. Compare features on a full window starting
from a reset. Burn-in detaches a prefix during training and must be shorter
than the sequence.

## Optional action preferences

Set `warm_start_action_prior: true` only for a matching discrete policy and
an unconditional linear BC classifier. The ordered action IDs must match.
SD-SAC copies logits into the categorical actor. Value heads start with
0.1 times the logits, centered for dueling heads. QR repeats the preference
for all quantiles. IQN and FQF initialize the quantile embedding to one.
The FQF fraction proposal remains freshly initialized. The scores express an
initial preference and have no return calibration. Continuous actors retain
fresh Gaussian heads. Supervised training currently uses discrete labels.

## Validation and resume

The loader validates the complete selected BC components, names, shapes,
dtypes and finite values before applying any weights. The batched LiDAR
wrapper explicitly delegates transfer to its frame encoder. The generated
LiDAR BC profile uses 20 telemetry fields and zero spatial bins. A legacy BC
factory's 26 fields and 12 bins are incompatible with this configuration.
A partial match fails. Each selected LiDAR encoder must mask the same set of
telemetry indices as its source. Its configured index order is preserved.
Newly selected SDK policies also record a sensor contract. Older generic v2
policies without this field receive tensor checks only. Check preprocessing
manually for those policies. Driving camera policies require matching camera
metadata. Inspect `warm-start.json` and the run manifest.

Before driving, `bc-benchmark` checks the ordered actions and any saved sensor
contract against the active pipeline. BC and demonstration benchmark artifacts
must refer to the selected source and contain exactly one entry per planned
map and trial index, even with `--report-only`.

Use `bc-latest.pt` only for continuing BC. After starting RL, resume from an RL
checkpoint in its original attempt. Resume restores that training state and
skips BC initialization even if the original BC file is gone.

The CPU integration matrix exercises local updates and resume for each
combination, including nine transfers after a supervised image update.
Separate tests cover complete LiDAR and fusion tensor copies, independent
critic storage, failure atomicity and action preferences. These checks use
synthetic observations and do not establish driving performance.
