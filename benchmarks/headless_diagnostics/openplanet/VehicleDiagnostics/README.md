# TrackmaniaRL Vehicle Diagnostics

Use this Windows plugin to compare two points in the game's vehicle update.
For live training, use [Connect](../../../../openplanet/TrackmaniaRLConnect/README.md).

| Mode | Loopback port | What each sample contains |
| --- | --- | --- |
| [State copy](StateCopy.md) | 19178 | Pose and velocity just before the game copies them into the player cache |
| [Vehicle inputs](VehicleInputs.md) | 19180 | Throttle, brake and steering when the game writes filtered steering |

Loading the plugin opens both ports. If one port is busy, the other still
works. Each mode keeps its own client, nonce, sample buffer and report.
You can try each mode once per load. Reload the plugin to repeat a measurement,
even if the first attempt failed a build check.

Starting a capture requires explicit consent from the client because it
temporarily changes game code. Check the build and restoration fields in
the report before using the samples. The collector IDs and versions identify
the original report formats. The measurements in the linked notes come
from the earlier standalone plugins.
