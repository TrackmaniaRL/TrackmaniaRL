# Compare vehicle state and input timing on Windows

For live training, install [TrackmaniaRL Connect](https://openplanet.dev/plugin/sac_getdata)
through Plugin Manager and select [School Mode](https://openplanet.dev/docs/school-mode).
Native headless training runs without Openplanet.

These tools are for local input timing experiments. Each has a separate
manifest so that loading Connect alone leaves input settings and game code
untouched.

| Plugin | Purpose |
| --- | --- |
| [Input Lag Control](InputLagControl/README.md) | Temporarily sets artificial input lag to zero and restores the original values. |
| [Vehicle State Copy Monitor](VehicleStateCopyMonitor/README.md) | Samples position, orientation and velocity just before the game copies them to the player cache. |
| [Vehicle Input Monitor](VehicleInputMonitor/README.md) | Samples throttle, brake and steering values as the game updates filtered steering. |

The two monitors modify code in a specific game build during a measurement.
Each accepts one measurement attempt per plugin load. Reload the monitor
before the next run. Report IDs identify the measurement protocol.
A sample cannot tell you which command from Python the game applied.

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
