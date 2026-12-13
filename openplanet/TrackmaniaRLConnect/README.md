# TrackmaniaRL Connect

For live training, install [TrackmaniaRL Connect](https://openplanet.dev/plugin/sac_getdata)
2.4.0 from Openplanet's Plugin Manager. Select [School Mode](https://openplanet.dev/docs/school-mode)
in Openplanet 1.26.0 or later. School Mode blocks online play and official
leaderboard submissions. Load the local map from your configuration and wait
until the car is visible.

```powershell
uv run trackmaniarl track check --config run.yaml
```

This checks three telemetry frames, session protocol 2, the map UID and player
readiness. Check the signature and installed version in Plugin Manager. Let
the check finish before starting training because the stream accepts one
client at a time.

## Plugin source

This directory contains the development version. Publish updates under the existing
**TrackmaniaRL Connect** entry (Openplanet site ID `421`). Running two copies will cause a
port conflict.

| Local port | Purpose | Availability |
| --- | --- | --- |
| 9000 | Continuous stream of 33 float32 fields | Signed 2.4.0 and development builds |
| 9001 | Verify the loaded map and check readiness | Signed 2.4.0 and development builds |
| 19179 | [Sample telemetry on demand](OnDemandTelemetry.md) | Development builds only, off by default |

`Main.as` handles the stream and session commands. `OnDemandTelemetry.as`
handles timing requests. Both use the same packet writer in `Telemetry.as`.
The development build closes all three listeners when you disable the plugin.
If another process owns a port, Connect retries it every two seconds while
the other ports keep working.

The [vehicle and input diagnostics](../../benchmarks/headless_diagnostics/openplanet/README.md) are
separate tools for benchmark developers.
