# TrackmaniaRL Connect

For live training, install [TrackmaniaRL Connect](https://openplanet.dev/plugin/sac_getdata)
2.4.0 from Openplanet's Plugin Manager. Select [School Mode](https://openplanet.dev/docs/school-mode)
in Openplanet 1.26.0 or later. Load the local map from your configuration
and wait until the car is visible.

```powershell
uv run trackmaniarl track check --config run.yaml
```

This checks three telemetry frames, the session protocol, the map UID and
player readiness. Let the check finish before starting training. The stream
accepts one client at a time.

## Settings in this source revision

Connect starts the two channels needed for training. In the plugin settings,
enable only the extra measurements you need. All six ports listen on
`127.0.0.1`. The signed 2.4.0 release has the first two channels only.

| Setting | Port | Default | Purpose |
| --- | --- | --- | --- |
| Stream telemetry | 9000 | On | Read 33 float32 fields on each frame |
| Check map and session | 9001 | On | Check the map UID and player readiness |
| [Enable on-demand telemetry](OnDemandTelemetry.md) | 19179 | Off | Request a fresh telemetry packet |
| [Enable Input Lag Control](InputLagControl.md) | 19177 | Off | Temporarily remove artificial input lag during a test |
| [Capture vehicle state](VehicleDiagnostics/StateCopy.md) | 19178 | Off | Sample pose and velocity just before the player cache update |
| [Capture vehicle inputs](VehicleDiagnostics/VehicleInputs.md) | 19180 | Off | Sample throttle, brake and steering during the steering update |

Turning off a channel closes its connection. Input Lag Control also restores
the original settings. The two [vehicle measurements](VehicleDiagnostics/README.md)
require a supported Windows build. Enabling either listener leaves game code
untouched until a client explicitly requests a capture. A capture temporarily
modifies game code, so check the restoration result in the report.

## Build one source archive

Run `python scripts/build_openplanet.py` from the repository root.
It writes `artifacts/openplanet/TrackmaniaRLConnect.zip` with one manifest,
one entry point and all modules. Connect depends on VehicleState and PlayerState.

The ZIP is unsigned. It uses the same manifest version as the published
plugin, so check the signature before assuming which features are available.
Load only one copy of Connect at a time.

## Where to edit

- `Main.as` defines the settings and starts and stops the channels.
- `Connect.as` handles local connections and session commands.
- `Telemetry.as` writes packets for streaming and `OnDemandTelemetry.as`.
- `InputLagControl.as` manages the temporary settings and restoration journal.
- `VehicleDiagnostics/` contains the two capture modes, their sample buffers
  and reports.
