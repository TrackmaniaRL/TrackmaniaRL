"""Package TrackmaniaRL Connect as one unsigned Openplanet source archive."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
CONNECT = ROOT / "openplanet/TrackmaniaRLConnect"


def build_connect(output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "TrackmaniaRLConnect.zip"
    sources = [CONNECT / "info.toml", *sorted(CONNECT.rglob("*.as"))]
    with ZipFile(path, "w") as archive:
        for source in sources:
            entry = ZipInfo(source.relative_to(CONNECT).as_posix())
            archive.writestr(entry, source.read_text(encoding="utf-8"), compress_type=ZIP_DEFLATED)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/openplanet")
    print(build_connect(parser.parse_args().output))
