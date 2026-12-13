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

## Build Connect from source

Run `python scripts/build_openplanet.py` from the repository root. It writes
two unsigned source archives under `artifacts/openplanet/`. Load only one
copy of Connect at a time. Both builds use the same local ports and depend
on VehicleState and PlayerState.

- **TrackmaniaRLConnect.zip** contains the public code and the manifest for
  Openplanet entry 421. This source adds on-demand telemetry to the features
  of the signed 2.4.0 release. The archive itself has no Openplanet signature.
- **TrackmaniaRLConnect-dev.zip** adds two optional modules for Windows
  timing experiments. It has a distinct display name and no Openplanet site ID.
  Keep this archive local.

## Choose a channel

All listeners bind to `127.0.0.1`. The two standard channels start automatically.
Turn on additional channels in Connect's settings only for the measurements
that need them.

| Channel | Port | Included in | Starts |
| --- | --- | --- | --- |
| Continuous telemetry, 33 float32 fields | 9000 | Both | Automatically |
| Map UID and player readiness | 9001 | Both | Automatically |
| [On-demand telemetry](OnDemandTelemetry.md) | 19179 | Both | Off by default |
| [Input Lag Control](../diagnostics/InputLagControl.md) | 19177 | Development | Off by default |
| [Vehicle Diagnostics](../diagnostics/VehicleDiagnostics/README.md) | 19178 and 19180 | Development | Off by default |

Disabling a module closes its connections. Input Lag Control also restores
the original settings. Vehicle Diagnostics ends an active capture and checks
that the game code has been restored. Reloading Connect resets both capture
limits and disconnects the training client.

## Source layout

`Connect.as` handles local connections and session requests. `Telemetry.as`
writes the same packet for the stream and `OnDemandTelemetry.as`. Each build
has its own `Main.as` to start and stop its modules. The public build takes
only the files listed in [the packaging script](../../scripts/build_openplanet.py).
See [Input Lag Control](../diagnostics/InputLagControl.md) and
[Vehicle Diagnostics](../diagnostics/VehicleDiagnostics/README.md) for the developer modules.
