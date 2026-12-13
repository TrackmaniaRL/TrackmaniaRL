"""Validate track identity and size limits before loading a route."""

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from trackmaniarl.trackmania.native_headless.full_qr.reward_reference import load_reward_reference


def test_reference_rejects_forged_npy_shape_before_numpy_load(tmp_path: Path) -> None:
    data = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        data, {"descr": "<f8", "fortran_order": False, "shape": (10**12,)}
    )
    path = tmp_path / "forged.npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("position_m.npy", data.getvalue())
    binding = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="array exceeds size limit"):
        load_reward_reference(binding, map_uid="map", map_sha256="a" * 64)


def test_reference_requires_hash_and_exact_map_identity(tmp_path: Path) -> None:
    path = tmp_path / "reference.npz"
    np.savez(
        path,
        schema="tmrl.recorded-reward-reference/v1",
        map_uid="map",
        map_sha256="a" * 64,
        position_m=np.asarray([[0, 0, 0], [1, 0, 0]]),
    )
    binding = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    points = load_reward_reference(binding, map_uid="map", map_sha256="a" * 64)
    assert not points.flags.writeable
    for uid, digest in (("other", "a" * 64), ("map", "b" * 64)):
        with pytest.raises(ValueError, match="map binding"):
            load_reward_reference(binding, map_uid=uid, map_sha256=digest)
    with pytest.raises(ValueError, match="SHA-256"):
        load_reward_reference({**binding, "sha256": "0" * 64}, map_uid="map", map_sha256="a" * 64)
