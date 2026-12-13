"""Static safety contracts for probes. Native code bytes stay out of the repo."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[3] / "openplanet/TrackmaniaRLConnect/VehicleDiagnostics"


def test_capture_verifies_the_same_snapshot_before_and_after_installation() -> None:
    source = (ROOT / "CaptureSession.as").read_text(encoding="utf-8")
    hashes = re.findall(r'expectedHash = "([0-9a-f]{64})";', source)
    assert len(set(hashes)) == 2
    assert not re.search(r"\b(?:HEX|PATTERN)\b", source)
    assert not re.search(r'"[0-9a-fA-F]{128}"', source)
    helper = source.split("void ReadSignature(", 1)[1].split("\n    }", 1)[0]
    assert "i < 64" in helper
    assert 'Text::Format("%02x", value)' in helper
    assert 'Text::Format("%02X", value)' in helper
    assert helper.index("Crypto::Sha256(observed)") < helper.index("originalVerified = true")
    arm = source.split("void Arm(", 1)[1]
    assert (
        arm.index("CheckRuntime(app)") < arm.index("CheckPlayer(app)") < arm.index("InstallHook()")
    )
    assert source.index("ReadSignature(targetAddress)") < source.index(
        "Dev::FindPattern(verifiedPattern)"
    )
    assert source.index("ReadHex(targetAddress, 64) != beforeHex") < source.index(
        "Dev::Hook(targetAddress"
    )
    assert "afterHex == beforeHex" in source
    assert "Crypto::Sha256(beforeHex) == expectedHash" in source


def test_each_mode_has_its_own_callback_and_instruction_length() -> None:
    source = (ROOT / "CaptureSession.as").read_text(encoding="utf-8")
    entry = (ROOT / "VehicleDiagnostics.as").read_text(encoding="utf-8")
    callbacks = re.findall(r'Dev::Hook\(targetAddress, (\d+), "(\w+)"', source)
    assert callbacks == [("2", "CaptureStateCopy"), ("3", "CaptureVehicleInputs")]
    for _, name in callbacks:
        assert f"void {name}(" in entry
    assert "instructionBytes = mode == CaptureMode::StateCopy ? 7 : 8" in source
    assert "beforeHex.SubStr(0, instructionBytes * 2)" in source
