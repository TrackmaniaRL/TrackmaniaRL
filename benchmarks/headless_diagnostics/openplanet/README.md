# Compare vehicle state and input timing on Windows

For live training, install [TrackmaniaRL Connect](https://openplanet.dev/plugin/sac_getdata)
through Plugin Manager and select [School Mode](https://openplanet.dev/docs/school-mode).
Native headless training runs without Openplanet.

For timing experiments, use the [Connect source archive](../../../openplanet/TrackmaniaRLConnect/README.md).
Choose the measurements in Connect settings. The signed 2.4.0 release only
provides the standard telemetry and session channels.

| Module | Purpose |
| --- | --- |
| [Input Lag Control](../../../openplanet/TrackmaniaRLConnect/InputLagControl.md) | Temporarily set artificial input lag to zero and restore the original values. |
| [Vehicle Diagnostics](../../../openplanet/TrackmaniaRLConnect/VehicleDiagnostics/README.md) | Compare pose and velocity before the cache update, or sample controls when the game writes filtered steering. |

Vehicle Diagnostics temporarily changes game code during a capture. Each
mode accepts one attempt per plugin load. A sample cannot tell you which
command from Python the game applied.

## Reading telemetry

The [Connect source](../../../openplanet/TrackmaniaRLConnect/README.md) includes
[on-demand sampling](../../../openplanet/TrackmaniaRLConnect/OnDemandTelemetry.md)
for timing comparisons. For a continuous feed, use the standard stream on
port 9000. The V5 encoder reads 23 fields from each 33-field packet. The finish
flag comes from the same packet.

```python
from trackmaniarl.trackmania.native_headless.full_qr.native_features import GRAPH_FIELDS
from trackmaniarl.trackmania.telemetry import OpenPlanetClient

client = OpenPlanetClient()
try:
    frame = client.read_next()
    channels = frame.values[list(GRAPH_FIELDS)]
    finished = bool(frame.values[2])
finally:
    client.close()
```

Check the map UID through the session channel on port 9001. That check and
the telemetry read happen separately. The stream carries no per-frame map ID.
