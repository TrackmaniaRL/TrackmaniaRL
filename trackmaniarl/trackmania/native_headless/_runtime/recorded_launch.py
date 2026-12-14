"""Verify the recorded-input runtime and preserve its prelaunch evidence."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trackmaniarl.trackmania.native_headless._runtime import env, host
from trackmaniarl.trackmania.native_headless._runtime.artifacts import ROLE_PATHS, dependencies
from trackmaniarl.trackmania.native_headless._runtime.capture import json_exclusive
from trackmaniarl.trackmania.native_headless.assets import VerifiedAssets
from trackmaniarl.trackmania.native_headless.config import NativeRuntimeConfig


@dataclass(frozen=True, slots=True)
class RecordedLaunch:
    assets: host.RuntimeAssets
    identity: dict[str, Any]
    cold_states: dict[int, bytes]


def prepare_recorded_launch(
    settings: NativeRuntimeConfig, verified: VerifiedAssets
) -> RecordedLaunch:
    """Check all pins before acquiring the session's process and socket resources."""
    root = Path(settings.runtime_root)
    output = Path(settings.trace_dir)
    workspace = Path(settings.work_dir)
    timeout = settings.timeout_s
    env.require(settings.allow_native is True, "explicit native execution required")
    env.require(
        sys.platform == "linux" and root.is_absolute() and root.resolve(strict=True) == root,
        "experimental fixed-layout Linux/WSL runtime required",
    )
    env.require(type(timeout) in (int, float) and 0 < timeout <= 240, "session deadline1..240s")
    manifest_bytes = settings.asset_manifest.read_bytes()
    env.require(
        env.sha(manifest_bytes) == verified.manifest_sha256,
        "asset manifest changed after verification",
    )
    declared = json.loads(manifest_bytes)["assets"]
    role_hashes = {role: declared[path]["sha256"] for role, path in ROLE_PATHS.items()}
    active_pins = {ROLE_PATHS[role]: value for role, value in role_hashes.items()}
    for name, expected in active_pins.items():
        env.require(
            env.sha((root / name).read_bytes()) == expected,
            "external runtime asset hash: " + name,
        )
    identity = {
        "schema": "tmrl.native-headless.runtime/v2",
        "terminalContract": env.TERMINAL_CONTRACT,
        "assetManifestSha256": verified.manifest_sha256,
        "deploymentManifestSha256": settings.deployment_manifest_sha256,
        "portableRuntimeRoot": str(root),
        "portablePreviewProfile": "tmre.preview200/root-configured/v1",
        "originalRXSourceManifestSha256": (
            "5dd254403171e82a48f971033b3ae763add75740937a289263e1b12afd384bae"
        ),
        "wireABI": "unchanged V6 request192/response448",
        "knownFactoryPopenSIGINTGap": False,
        "processLifecycle": "private-lease-subreaper-pidfd/v1",
    }
    env.require(not output.exists() and (not workspace.exists()), "fresh evidence/work required")
    receipt = output.with_name(output.name + ".native-headless-prelaunch.json")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    json_exclusive(
        receipt, {"assetPins": active_pins, "activeRuntime": identity, "seedIgnored": True}
    )
    assets = host.RuntimeAssets(root, role_hashes["driver"])
    return RecordedLaunch(assets, identity, _cold_states(root))


def _cold_states(root: Path) -> dict[int, bytes]:
    _, _, reference_data = dependencies(root)
    cold_raw = (root / reference_data["source"]["file"]).read_bytes()
    env.require(env.sha(cold_raw) == reference_data["source"]["sha256"], "cold reference source")
    return {
        env.u(e, 112): host.state76(e)
        for i in range(0, len(cold_raw), 256)
        for e in [cold_raw[i : i + 256]]
        if e[:8] == b"TMPOST03" and env.u(e, 148) == 75
    }
