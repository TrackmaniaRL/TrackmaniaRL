# Input Lag Control

This module sets `FakeInputLagAvg` and `FakeInputLagVar` to zero during a timing
experiment. It restores both values when the test ends or you disable the
module. A lease lasts at most 120 seconds.

## Run a measurement

In [Connect settings](README.md),
turn on **Enable Input Lag Control**. This opens `127.0.0.1:19177`.
Settings stay unchanged until a client acquires a lease.
Set `TRACKMANIARL_CONTROLLER_LEASE` to the canonical absolute path of your
trusted Python module providing the `controller_lease()` context manager.
Open the local map, focus the game and use
`NoArtificialLagLease` from `scripts/openplanet/input_lag.py`.

```python
from scripts.openplanet.input_lag import InputProfileConfig, NoArtificialLagLease

with NoArtificialLagLease(InputProfileConfig(expected_map_uid=known_uid)) as profile:
    profile.check()        # actual remote confirmation at a case boundary
    profile.check_local()  # no network exchange before the controller's action
```

`check()` asks the plugin to confirm the map and settings. Use it between
measurements. `check_local()` checks focus and the local deadline without
adding a network round trip to a timing measurement.

The Python client holds `Global\TrackmaniaRL.ComparisonController` until
it verifies restoration. If it loses the reply, it closes the connection
and reads the baseline on a new connection. It raises an error if it
cannot verify the original values. Each lease object can be used once.

## What happens on disconnect

The plugin checks the deadline, focus, input port, map and settings each
frame. During editor resets, it can read `RootMap` if the playground is
missing. If both maps are present, their UIDs must match.

The plugin restores both fields on release, timeout, disconnect, a failed
check, a protocol error or shutdown. It retries an incomplete restore before
accepting another client. The plugin saves the baseline and applied values
in its storage folder. If the first restore fails, it writes a
`restore-pending` entry. It writes a separate `restored` entry only after
reading back both original values. The client can save its own transcript.
Check `restored_verified` before relying on a measurement.

The plugin leaves `MaxSampleRate`, `PollingEnabled`, `IgnoreFocusForGamePads`,
driving controls and physics alone. Removing artificial lag leaves delays
from polling and queued inputs.

## Protocol

`tmrl.input-profile/v1` accepts JSON lines up to 8,192 bytes. To acquire
`no-artificial-lag/v1`, send sequence 1, the expected map UID, the baseline
from the greeting, a lifetime in milliseconds and a fresh 32-character
lowercase hex nonce. The plugin relies on the client's statement that it
holds the controller mutex.

Use the same nonce for `status` and `release` and increment the sequence
by one for each request. The plugin rejects extra keys, invalid values and
reused nonces. Reload it after 32 acquisitions to start a new nonce list.
