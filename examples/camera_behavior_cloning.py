"""Run the installed experimental camera workflow."""

import sys

from trackmaniarl.commands.parser import entrypoint

if __name__ == "__main__":
    entrypoint(["camera", *sys.argv[1:]])
