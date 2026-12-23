# TrackmaniaRL portfolio

This branch holds the static site at https://trackmaniarl.github.io/TrackmaniaRL/.
GitHub Pages publishes the root of `gh-pages` on push. Use this branch as the
source of truth for the website. The Python package and its PyPI description
live on `main`. Publishing here does not update the package or ChatGPT Sites.

## Start on a new computer

Clone the website into its own folder, then open that folder in Codex.

```sh
git clone --branch gh-pages --single-branch https://github.com/TrackmaniaRL/TrackmaniaRL.git TrackmaniaRL-website
cd TrackmaniaRL-website
git status -sb
```

On later visits, check the branch, working tree and remote first. With a clean
`gh-pages` checkout, run `git pull --ff-only origin gh-pages`. Preserve local
changes. If the branch diverges, review both sets of edits before integrating.
Avoid hard resets and force pushes.

## Find the right file

- `index.html` holds the article, navigation, captions and most expandable notes.
- `system.js` covers the training loop and the nine algorithm tabs.
- `replay.js`, `journey.js`, `gamepad.js` and `network.js` drive the replay and action inspector.
- `learning.js` and `diagnostics.js` render training records and losses.
- `article.js` provides settings and evaluation tables. `story.js` compares lap telemetry.
- `study.js` handles rewards, checkpoints, mirroring and the Python examples.
- `mobile.js` moves content into expandable panels on narrow screens. Check both layouts.
- Keep media, datasets and licences in `assets/`. The library documentation still links to `assets/tmrl-test-qr-s17.yaml`.

Keep the English first-person voice. Preserve the distinction between training,
headless evaluation, in-game tests and recorded replays. Check numbers against
the data before changing claims. Keep the CPU snippet in sync with
`assets/first_run.py` when editing the example.

## Preview and check

Run this from the site root. On Windows, `py -3` also works in place of `python`.

```sh
python -m http.server 8765 --bind 127.0.0.1
```

Open http://127.0.0.1:8765/ in a browser. The charts fetch data over HTTP.
There is no build step. Check the edited controls on desktop and mobile.
For changes to JavaScript, run `node --check` on each changed script when Node
is available. Keep asset paths relative so they work under `/TrackmaniaRL/`.
Preserve `.nojekyll` and the public anchors `#demo`, `#driver`, `#reward`,
`#training`, `#results` and `#paired`. Keep the canonical and social URLs on GitHub Pages.

## Publish when requested

Check `git diff --check` and review the diff. Stage only the intended files.
For example, after a text edit to the article on `gh-pages`:

```sh
git add -- index.html
git diff --cached
git commit -m "Update the portfolio article"
git push origin HEAD:gh-pages
```

The push publishes to the public site. Verify the matching commit in
[GitHub Actions](https://github.com/TrackmaniaRL/TrackmaniaRL/actions)
and check the live page, including any changed links and interactions.
Do not create a library release for a website edit.
