# On-demand telemetry

Use this mode to measure the time between a request and a fresh sample.
[Connect](README.md) includes this channel in the source archive. The signed 2.4.0 release
only provides the standard telemetry and session channels.

In Connect's settings, turn on **Enable on-demand telemetry (localhost port 19179)**.
The listener binds to `127.0.0.1`. Each connection lasts up to 120 seconds,
with a five-second idle timeout and a limit of 4,096 requests. Turn the setting
off to close the listener and any connected client. Ports 9000 and 9001 work
independently.

## Protocol

The protocol is `tmrl.fresh-telemetry/v6`, collector version `0.0.6`, field
schema `tmrl.connect33-float32/v2`. On connection the server sends a single
JSON-line `status="hello"` header, with zero payload. It never pushes an
observation without a request. Here is the first request in a session.

```json
{"protocol":"tmrl.fresh-telemetry/v6","op":"sample","nonce":"0123456789abcdef0123456789abcdef","sequence":1}
```

The client chooses a new 32-character lowercase hexadecimal nonce for each
connection. Keep it fixed and increment the sequence by one on every request.
The server accepts exactly the four keys above and up to 1,024 bytes per
request. A malformed request closes the connection. The server tries to send
an error header first.

Each response starts with a JSON line. On success, 132 bytes follow immediately.
[Telemetry.as](Telemetry.as) writes the same 33 little-endian float32 values for
both transports. The collector version identifies the measurement protocol.
Check Plugin Manager for the plugin version.

The success header includes nonce, sequence, exact byte/field counts,
`producer_begin_Time_Now_raw`, `producer_end_Time_Now_raw`, actual map UID and
loaded game/Openplanet versions. The begin/end interval covers prerequisite
checks, metadata access and field construction. It ends before socket writes.
Missing playground/player/vehicle/race-data/map or a failed getter returns
`status="unavailable"`, zero fields and zero payload bytes. It never sends a
zero observation or silently substitutes a previous sample. Connect's defined
pre-start zero race time/checkpoint/lap representation is retained only when
the complete actual observation sources are present.

| Indices | Connect fields |
| --- | --- |
| 0–3 | checkpoints, lap, finished, race time |
| 4–9 | actual API position XYZ, velocity XYZ |
| 10–15 | visual direction XYZ, up XYZ |
| 16–18 | speed, RPM, gear |
| 19–22 | FL/FR/RL/RR slip coefficients |
| 23–26 | FL/FR/RL/RR contact materials |
| 27–29 | wheels skidding, flying duration, adherence |
| 30–32 | observed API steer, gas, braking |

## Python integration

`scripts/openplanet/on_demand_telemetry.py` exposes `OnDemandTelemetryConfig` and
`OnDemandTelemetryClient`. Each call to `read`, `read_next` or `read_latest`
requests one observation. The returned `TelemetryFrame` contains a read-only
float32 array. There is no queue, so `skipped_frames` is always zero.

```python
from scripts.openplanet.on_demand_telemetry import OnDemandTelemetryClient, OnDemandTelemetryConfig

client = OnDemandTelemetryClient(OnDemandTelemetryConfig(timeout_s=2))
try:
    frame = client.read_next()
    packet_metadata = client.last_metadata
    exact_raw33_bytes = client.last_packet
finally:
    client.close()
```

`last_metadata` records the header, host timestamps and payload SHA-256.
`last_packet` contains the raw bytes. Save both before the next read.

If the game has no complete sample, the client raises
`OnDemandTelemetryUnavailableError`. You can inspect the response in
`last_metadata`. The client clears `last_packet` so you cannot accidentally
reuse an earlier sample. A timeout, protocol error or closed socket ends
the connection. The next explicit read opens a new connection.

## What the timestamps mean

The producer reads the game state after receiving the request. Individual
getters can still reflect different physics ticks. The input fields show
what the game reports and cannot confirm when the game applied a command.
Use the producer timestamps to time collection and the Python timestamps to
time the round trip. The two clocks have different origins.
