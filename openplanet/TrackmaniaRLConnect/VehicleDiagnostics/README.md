# Vehicle Diagnostics

Open [Connect settings](../README.md) and choose **Capture vehicle state**
or **Capture vehicle inputs**. Each setting opens only its own loopback port.

| Mode | Loopback port | What each sample contains |
| --- | --- | --- |
| State copy | 19178 | Pose and velocity just before the game copies them into the player cache |
| Vehicle inputs | 19180 | Throttle, brake and steering when the game writes filtered steering |

If one port is busy, the other still works. Each mode keeps its own client,
nonce, sample buffer and report.
You can try each mode once per load. Reload Connect to repeat a measurement,
even if the first attempt failed a build check.

Starting a capture requires explicit consent from the client because it
temporarily changes game code. Check the build and restoration fields in
the report before using the samples. The plugin stops capture after five seconds or
when it reaches its sample limit. Cleanup runs on the next game update, so
a stalled game can delay restoration. Treat incomplete cleanup or a failed
build check as an invalid measurement. The plugin reports observations only.
A sample cannot confirm which command the game applied.
