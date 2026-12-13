# Openplanet diagnostics for Full QR

For training with the game, install the signed
[TrackmaniaRL Connect](https://openplanet.dev/plugin/sac_getdata) plugin
through Plugin Manager and select [School Mode](https://openplanet.dev/docs/school-mode).
[Connect source](../../../openplanet/SAC_GetData/README.md) lives in the repository.
The native headless deployment runs without Openplanet.

These five tools belong to specific measurements. You can run the standard
training workflow without installing any of them.

| Folder | What it measures or changes |
| --- | --- |
| [PassiveProbe](PassiveProbe/Main.as) | Streams the 23 fields used by the V5 encoder and the finish flag. |
| [Telemetry](Telemetry/README.md) | Samples the 33 Connect fields on request and records timing information. |
| [InputProfile](InputProfile/README.md) | Temporarily changes the game's input lag settings for a comparison. |
| [PhysicalProbe](PhysicalProbe/README.md) | Observes how a specific game build copies physical input. |
| [InputConsumer](InputConsumer/README.md) | Checks when that build consumes input. |

Each folder has its own manifest. Keep the original version and protocol
identifiers when comparing measurements against archived results. The last
two probes depend on a specific game build and modify running code during
a measurement. Keep them out of the signed telemetry plugin.
