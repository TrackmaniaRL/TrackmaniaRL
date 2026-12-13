"""Assemble the public and development source archives for TrackmaniaRL Connect."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
CONNECT = ROOT / "openplanet/TrackmaniaRLConnect"
DIAGNOSTICS = ROOT / "openplanet/diagnostics"
SHARED = ("Connect.as", "Telemetry.as", "OnDemandTelemetry.as")


def build_connect(output: Path, *, development: bool = False) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    name = "TrackmaniaRLConnect-dev" if development else "TrackmaniaRLConnect"
    path = output / f"{name}.zip"
    files = [CONNECT / filename for filename in SHARED]
    manifest = (CONNECT / "info.toml").read_text(encoding="utf-8")
    if development:
        files.extend(sorted(DIAGNOSTICS.rglob("*.as")))
        # Keep local builds out of the signed release's update channel.
        manifest = (
            "\n".join(line for line in manifest.splitlines() if not line.startswith("siteid"))
            + "\n"
        )
        manifest = manifest.replace(
            'name = "TrackmaniaRL Connect"', 'name = "TrackmaniaRL Connect (Development)"'
        )
    else:
        files.append(CONNECT / "Main.as")

    entries = {"info.toml": manifest}
    for source in files:
        if source.name in entries:
            raise ValueError(f"Duplicate Connect source: {source.name}")
        entries[source.name] = source.read_text(encoding="utf-8")

    with ZipFile(path, "w") as archive:
        for filename, text in entries.items():
            archive.writestr(ZipInfo(filename), text, compress_type=ZIP_DEFLATED)
    return path


if __name__ == "__main__":
    destination = ROOT / "artifacts/openplanet"
    print(build_connect(destination))
    print(build_connect(destination, development=True))
