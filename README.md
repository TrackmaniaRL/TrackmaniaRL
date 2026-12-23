# TrackmaniaRL portfolio

GitHub Pages serves [the portfolio](https://trackmaniarl.github.io/TrackmaniaRL/) from the root of this branch.

This site started from the [v8 publication](https://trackmaniarl-portfolio-v8.kubston20004.chatgpt.site/) at source revision `5964323d599fdc88dda2d5aa66fc4a22409b25e9`. The canonical URL, Open Graph URL and preview image point to GitHub Pages.

## Edit from another computer

```sh
git clone --branch gh-pages --single-branch https://github.com/TrackmaniaRL/TrackmaniaRL.git TrackmaniaRL-website
cd TrackmaniaRL-website
```

Open this folder in Codex. The [editing guide](AGENTS.md) covers the files, preview and publication workflow. Edits to this branch are independent of the original ChatGPT Site.

Run `python -m http.server 8765 --bind 127.0.0.1` from the root of this branch to preview the site. Keep `.nojekyll` and the relative paths under `assets/`.

The [historical QR-DQN configuration](assets/tmrl-test-qr-s17.yaml) remains available for the library documentation. The [previous article and evidence](https://github.com/TrackmaniaRL/TrackmaniaRL/tree/d435eef9e817084a0c8ec21ec69f9f00770ab5dd) are archived in Git.
