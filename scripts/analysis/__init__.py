"""Fetch and summarize Weights & Biases run histories in the local checkout."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = REPO_ROOT / "experiments" / "analysis"
SCHEMA_VERSION = "2.0"
