# TrackmaniaRL Connect

For a normal installation, open Openplanet's **Plugin Manager**, install the signed
[**TrackmaniaRL Connect**](https://openplanet.dev/plugin/sac_getdata) plugin
(identifier `SAC_GetData`) and verify that it reports version **2.4.0** on
Openplanet **1.26.0 or newer**. Enable Openplanet **School
Mode**, then enter the configured local map with a visible vehicle. School Mode
deliberately prevents online play and official leaderboard submissions while the
plugin is active.

Run the complete local handshake before training:

```powershell
uv run trackmaniarl track check --config run.yaml
```

The command validates three 33-float telemetry frames, session protocol 2, the
active map UID and local-player readiness. The protocol cannot report the installed
package's signature or release number, so those two properties must be checked in
Plugin Manager. The plugin does not load maps or build geometry assets.
Its telemetry endpoint serves one client at a time, so let `track check` finish
before starting smoke or training.

This folder contains the source and manifest for Connect 2.4.0. Install the
signed plugin through Plugin Manager. Running a second copy would make the
two plugins compete for the same ports.

Official references:

- [TrackmaniaRL Connect](https://openplanet.dev/plugin/sac_getdata)
- <https://openplanet.dev/docs/school-mode>
- <https://openplanet.dev/docs/tutorials/installing-plugins>
