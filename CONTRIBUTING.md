# Contributing to TrackmaniaRL

TrackmaniaRL is an SDK, not a collection of hard-coded training modes. Read the
[architecture](readme/architecture.md) and
[development guide](readme/development.md) before changing a public contract.

## Local quality gate

Install and run the same commands used by CI:

```bash
uv sync --group dev
uv run poe fmt
uv run poe types
uv run poe test
```

This runs the maintained regression suite, including integration and documentation
contracts. For iteration, select the tests relevant to the changed component;
run the complete suite before preparing a release.

Do not use another package manager or formatter. Keep `uv.lock` synchronized
when dependencies change and describe any optional dependency or platform
impact in the pull request.

## Where changes belong

| Change | Location |
| --- | --- |
| Stable interfaces, data and runtime behavior | `trackmaniarl.core` |
| Learners and objectives | `trackmaniarl.algorithms` |
| Encoders, temporal cores, heads and value strategies | `trackmaniarl.models` |
| Trackmania and OpenPlanet integration | `trackmaniarl.trackmania` |
| Actor and learner communication and recovery | `trackmaniarl.distributed` |
| Logs and artifacts | `trackmaniarl.observability` |
| Policy filters | `trackmaniarl.policies` |
| Evaluation metrics | `trackmaniarl.evaluation` |
| Reusable experiment orchestration | `trackmaniarl.experiments` |
| Reproducible studies and map-specific settings | `benchmarks/` in this repository |

Keep application code in a generated extension project. Store private campaigns
and outputs in the ignored `experiments/` directory at the repository root.

Keep the public CLI portable: `trackmaniarl init` and `trackmaniarl validate`
must behave the same on Windows and Linux. Avoid local file access, environment
reads and optional imports during `import trackmaniarl`. Validate configuration
at the boundary; keep Pydantic models out of rollout and sampling hot paths.

Every bundled component needs deterministic contract coverage. A distributed
change also needs fake actor/slow learner coverage; a Trackmania change needs an
offline test and should pass the bounded Windows smoke test before release.

When a public flow or ownership boundary changes, update `README.md`, the
relevant guide under `readme/`, the diagram spec and all `.excalidraw`, SVG, PNG
and HTML derivatives. Diagram validation and visual inspection are part of the
documentation gate.

Security reports follow [SECURITY.md](SECURITY.md), not the public issue tracker.

## Before sharing a change or release

- Inspect staged files and reachable history for secrets, home paths, private
  URLs, account/session identifiers and machine/network details. Report categories
  and relative paths, never copy sensitive values into issues or review output.
- Keep credentials in environment variables; copy `.env-example` locally and
  never commit real values. Keep recordings, checkpoints and datasets outside
  distribution inputs.
- Review screenshots and every selected video segment for visible private data;
  remove nonessential container/EXIF/XMP metadata before publishing media.
- Build the wheel and source distribution and run `scripts/check_distribution.py`
  on that exact pair. Git ignore rules alone do not control setuptools archives.
  With the development dependencies installed, run
  `python scripts/check_sdist.py dist/<archive>.tar.gz` on the verified archive.
  This compares collected pytest IDs with the checkout and runs documentation
  and packaging tests from the unpacked sources. The suite uses pytest 9
  subtests to report variants of a shared contract independently.
- Read [the release review](docs/reviews/1.2.0-release-review.md) and resolve its
  publication blockers. Preserve license and upstream attribution.
