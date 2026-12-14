# TrackmaniaRL diagrams

Open a figure to zoom in, or follow its guide for configuration and examples.

| Figure | Guide | Source |
| --- | --- | --- |
| [01 · Off-policy training](previews/runtime-architecture.svg) | [Runtime data flow](../../readme/architecture.md#off-policy-runtime-data-flow) | [JSON](specs/runtime-architecture.spec.json) |
| [02 · Checkpoints and resume](previews/checkpoint-resume.svg) | [Persistence](../../readme/architecture.md#persistence-and-compatibility) | [JSON](specs/checkpoint-resume.spec.json) |
| [03 · Imitation learning](previews/imitation-learning.svg) | [From demonstrations to RL](../../readme/imitation-learning.md) | [JSON](specs/imitation-learning.spec.json) |
| [04 · Value models](previews/model-composition.svg) | [Model composition](../../readme/architecture.md#composed-value-model) | [JSON](specs/model-composition.spec.json) |
| [05 · Demonstration timing](previews/demonstration-timing.svg) | [Latency calibration](../../readme/imitation-learning.md#timing-and-latency-calibration) | [JSON](specs/demonstration-timing.spec.json) |
| [06 · Recurrent replay](previews/replay-sequence.svg) | [Sequence contract](../../readme/replay-and-sequences.md#recurrent-sequence-contract) | [JSON](specs/replay-sequence.spec.json) |
| [07 · Reward components](previews/reward-decomposition.svg) | [Reward equation](../reward-function.md#reward-equation) | [JSON](specs/reward-decomposition.spec.json) |
| [08 · Local and remote actors](previews/distributed-security.svg) | [Security and durability](../../readme/architecture.md#distributed-security-and-durability) | [JSON](specs/distributed-security.spec.json) |
| [09 · Game integration](previews/trackmania-integration.svg) | [Openplanet and control](../../readme/architecture.md#trackmania-integration-boundary) | [JSON](specs/trackmania-integration.spec.json) |
| [10 · Camera policies](previews/camera-policy.svg) | [Training from recorded laps](../../readme/driving-workflows.md#train-a-camera-policy-from-recorded-laps) | [JSON](specs/camera-policy.spec.json) |

## Update a diagram

Edit the corresponding file under `specs/`. Each spec defines the labels, boxes,
connections and notes. Run these commands from the repository root.

```bash
uv run python -m docs.diagrams.render
uv run pytest tests/docs/test_diagrams.py
```

Check the updated SVG at the guides' 900 px display width. Commit the spec and
the matching file in `previews/`. The tests check that each preview can be
regenerated and that labels fit their containers.

To edit a copy in Excalidraw, export the scenes to an ignored directory.

```bash
uv run python -m docs.diagrams.render --excalidraw-dir artifacts/diagrams
```

Apply any changes you want to keep to the JSON spec before regenerating the SVG.
