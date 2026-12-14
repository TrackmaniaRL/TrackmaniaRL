from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts.openplanet.build import build_connect
from scripts.release import check_distribution

REPOSITORY = Path(__file__).resolve().parents[2]


def test_distribution_retains_attribution() -> None:
    license_text = (REPOSITORY / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2021 Edouard Geze and Yann Bouteiller" in license_text
    assert "Copyright (c) 2026 Jakub Szulc" in license_text
    assert "This repository originated from TMRL" in (REPOSITORY / "NOTICE").read_text()


def test_connect_packages_one_plugin_with_opt_in_diagnostics(tmp_path: Path) -> None:
    with zipfile.ZipFile(build_connect(tmp_path)) as plugin:
        files = plugin.namelist()
        assert [name for name in files if name.endswith("info.toml")] == ["info.toml"]
        assert [name for name in files if name.endswith("Main.as")] == ["Main.as"]
        assert b"siteid = 421" in plugin.read("info.toml")
        assert {
            "Connect.as",
            "Telemetry.as",
            "OnDemandTelemetry.as",
            "InputLagControl.as",
            "VehicleDiagnostics/VehicleDiagnostics.as",
            "VehicleDiagnostics/CaptureSession.as",
            "VehicleDiagnostics/CaptureBuffer.as",
            "VehicleDiagnostics/MonitorServer.as",
        } <= set(files)
        main = plugin.read("Main.as").decode()
        for setting in ("TelemetryStream", "SessionChecks"):
            assert f"bool Enable{setting} = true;" in main
        for setting in ("OnDemandTelemetry", "InputLagControl", "StateCopy", "VehicleInputs"):
            assert f"bool Enable{setting} = false;" in main


def test_distribution_rejects_repository_only_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    monkeypatch.setattr(check_distribution, "validate_archive_privacy", lambda _: None)
    root = "trackmaniarl/trackmania/native_headless/_runtime/immediate_source/"
    private = ("original-source-manifest.json", "build-receipt.json")
    evidence = "private V7 source/build evidence"
    members = check_distribution._wheel_required_members("2.0.0")
    for path, error in (
        ("openplanet/TrackmaniaRLConnect/Main.as", "repository-only Openplanet plugins"),
        *((root + name, evidence) for name in private),
    ):
        with subtests.test(wheel=path):
            wheel = tmp_path / "package.whl"
            with zipfile.ZipFile(wheel, "w") as package:
                for member in members:
                    package.writestr(member, "placeholder")
                package.writestr(path, "")
            with pytest.raises(RuntimeError, match=error):
                check_distribution._validate_wheel(wheel, "2.0.0")
    for name in private:
        with subtests.test(sdist=name):
            archive = tmp_path / "package.tar.gz"
            with tarfile.open(archive, "w:gz") as package:
                package.addfile(tarfile.TarInfo(f"trackmaniarl-2.0.0/{root}{name}"))
            with pytest.raises(RuntimeError, match=evidence):
                check_distribution._validate_sdist(archive, "2.0.0")
