"""Run a local training configuration through the public Python API."""

from __future__ import annotations

import argparse
from pathlib import Path

from trackmaniarl import fit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", type=Path, help="Full training checkpoint")
    args = parser.parse_args()
    print(fit(args.config, resume=args.resume))


if __name__ == "__main__":
    main()
