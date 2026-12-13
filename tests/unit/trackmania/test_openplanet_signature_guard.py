"""Static safety contracts for probes; no native code bytes are included."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3] / "benchmarks/headless_diagnostics/openplanet"


@pytest.mark.parametrize(
    ("folder", "stolen"),
    [("VehicleStateCopyMonitor", 7), ("VehicleInputMonitor", 8)],
)
def test_probe_fails_closed_before_hook_and_restores_verified_snapshot(
    folder: str, stolen: int
) -> None:
    source = (ROOT / folder / "Main.as").read_text(encoding="utf-8")
    assert re.search(r'const string HEX_SHA256 = "[0-9a-f]{64}";', source)
    assert not re.search(r"\b(?:HEX|PATTERN)\b", source)
    assert not re.search(r'"[0-9a-fA-F]{128}"', source)
    start = source.index("void ReadSignature(")
    end = source.index("\n}", start)
    helper = source[start:end]
    assert "i < 64" in helper
    assert 'Text::Format("%02x", value)' in helper
    assert 'Text::Format("%02X", value)' in helper
    assert helper.index("Crypto::Sha256(observed)") < helper.index("g_OriginalVerified = true")
    arm = source[source.index("void ArmMonitor()") :]
    first = arm.index("ReadSignature(g_TargetAddress)")
    pattern = arm.index("Dev::FindPattern(g_VerifiedPattern)")
    recheck = arm.index("ReadHex(g_TargetAddress, 64) != g_BeforeHex")
    hook = arm.index("Dev::Hook(g_TargetAddress")
    assert first < pattern < recheck < hook
    callback = re.search(r'Dev::Hook\(g_TargetAddress, \d+, "(\w+)"', arm)
    assert callback is not None
    assert f"void {callback[1]}(" in source
    assert f"g_BeforeHex.SubStr(0, {stolen * 2})" in arm
    assert "g_AfterHex == g_BeforeHex" in source
    assert "Crypto::Sha256(g_BeforeHex) == HEX_SHA256" in source
