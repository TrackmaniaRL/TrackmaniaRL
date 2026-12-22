"""Atomic checkpoint I/O with bounded zstd decompression."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO, cast
from uuid import uuid4

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion

_CHECKPOINT_COPY_CHUNK_BYTES = 4 * 1024**2
_DEFAULT_MAX_DECOMPRESSED_CHECKPOINT_BYTES = 8 * 1024**3
_SAFE_TORCH_VERSIONS = SpecifierSet(">=2.13,!=2.14.*")


def _checkpoint_safe_globals() -> list[Any]:
    """Non-executable values required by checkpoint payloads."""

    import numpy
    import numpy.dtypes

    reconstruct = cast(Any, numpy)._core.multiarray._reconstruct
    dtype_classes = [value for value in vars(numpy.dtypes).values() if isinstance(value, type)]
    from trackmaniarl.core.checkpoints.serialization import (
        restore_numpy_array,
        restore_numpy_scalar,
    )

    return [
        bytes,
        reconstruct,
        numpy.ndarray,
        numpy.dtype,
        restore_numpy_array,
        restore_numpy_scalar,
        *dtype_classes,
    ]


def _load_torch_checkpoint(path: Path) -> Mapping[str, Any]:
    """Load a checkpoint with a supported weights-only implementation."""

    import torch

    try:
        supported = _SAFE_TORCH_VERSIONS.contains(str(torch.__version__), prereleases=False)
    except InvalidVersion:
        supported = False
    if not supported:
        raise RuntimeError(
            "Cannot load a checkpoint with this PyTorch version; install a stable "
            "PyTorch release matching >=2.13,!=2.14.* and use trusted checkpoints."
        )
    with torch.serialization.safe_globals(_checkpoint_safe_globals()):
        return cast(
            Mapping[str, Any],
            torch.load(path, map_location="cpu", weights_only=True),
        )


def _write_zstd_checkpoint(state: Mapping[str, Any], temporary: Path) -> int:
    import torch
    import zstandard

    from trackmaniarl.core.checkpoints import serialization as checkpoint_pickle

    compressor = zstandard.ZstdCompressor(level=3, write_checksum=True)
    with temporary.open("wb") as destination:
        with compressor.stream_writer(destination, closefd=False) as compressed:
            # The weights-only unpickler cannot parse pickle protocol >= 4;
            # torch's default protocol keeps checkpoints loadable safely.
            torch.save(dict(state), compressed, pickle_module=checkpoint_pickle)
            # The compressor counts all input, including Torch's ZIP framing.
            # A compressed file's size cannot predict its decompressed size.
            uncompressed, _, _ = compressor.frame_progression()
        destination.flush()
        os.fsync(destination.fileno())
    return int(uncompressed)


class TorchCheckpointCodec:
    """Atomically replace zstd-streamed Torch checkpoints on successful saves."""

    def __init__(
        self,
        max_decompressed_bytes: int = _DEFAULT_MAX_DECOMPRESSED_CHECKPOINT_BYTES,
    ) -> None:
        if max_decompressed_bytes < 1:
            raise ValueError("max_decompressed_bytes must be positive")
        self.max_decompressed_bytes = max_decompressed_bytes

    def save(self, state: Mapping[str, Any], path: Path, *, overwrite: bool = True) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            size = _write_zstd_checkpoint(state, temporary)
            if size > self.max_decompressed_bytes:
                raise ValueError(
                    f"decompressed checkpoint ({size} bytes) exceeds configured limit of "
                    f"{self.max_decompressed_bytes} bytes. Previous checkpoint retained. "
                    "Reduce replay capacity or increase max_decompressed_bytes for a new run."
                )
            if overwrite:
                os.replace(temporary, path)
            elif os.name == "nt":
                # Windows rename is exclusive, including on volumes without hard links.
                os.rename(temporary, path)
            else:
                # A concurrent export may win while the temporary file is being written.
                os.link(temporary, path)
                temporary.unlink()
        except BaseException:
            # Clean up failures reported inside Python. Abrupt process exit or
            # power loss can still leave this temporary behind.
            temporary.unlink(missing_ok=True)
            raise
        sync_checkpoint_path(path)

    def load(self, path: Path) -> Mapping[str, Any]:
        import zstandard

        with path.open("rb") as source:
            compressed = source.read(4) == b"\x28\xb5\x2f\xfd"
        if not compressed:
            raise ValueError(f"checkpoint is not a zstd stream: {path}")
        # Loading must fit the same path-length budget as saving, particularly
        # in nested Windows run directories. The UUID still isolates readers.
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            with path.open("rb") as source, temporary.open("wb") as destination:
                _copy_checkpoint_limited(source, destination, self.max_decompressed_bytes)
            return _load_torch_checkpoint(temporary)
        except zstandard.ZstdError as exc:
            raise ValueError("invalid zstd checkpoint or checksum mismatch") from exc
        finally:
            temporary.unlink(missing_ok=True)


class _CheckpointFrame:
    """Expose the final byte separately so unused input cannot hide a second frame."""

    def __init__(self, source: BinaryIO) -> None:
        self.source = source
        self.remaining = source.seek(0, os.SEEK_END)
        source.seek(0)

    def read(self, size: int = -1) -> bytes:
        # read_to_iter stops at the first frame boundary. An EOF request
        # means the decoder still needs frame data, possibly the checksum.
        available = max(1, self.remaining - 1)
        data = self.source.read(available if size < 0 else min(available, size))
        if not data:
            raise ValueError("truncated zstd checkpoint")
        self.remaining -= len(data)
        return data


def _copy_checkpoint_limited(source: BinaryIO, destination: BinaryIO, limit: int) -> None:
    import zstandard

    # A zstd frame header occupies at most 18 bytes.
    if not zstandard.get_frame_parameters(source.read(18)).has_checksum:
        raise ValueError("zstd checkpoint requires a checksum")
    frame = _CheckpointFrame(source)
    copied = 0
    # zstandard 0.25 types readers as IO[bytes] but only calls read(size).
    # Its 0.26 stubs accept this protocol directly.
    for chunk in zstandard.ZstdDecompressor().read_to_iter(
        cast(BinaryIO, frame),
        read_size=_CHECKPOINT_COPY_CHUNK_BYTES,
        write_size=min(_CHECKPOINT_COPY_CHUNK_BYTES, limit + 1),
    ):
        copied += len(chunk)
        if copied > limit:
            raise ValueError(f"decompressed checkpoint exceeds configured limit of {limit} bytes")
        destination.write(chunk)
    if frame.remaining or source.read(1):
        raise ValueError("trailing data after zstd checkpoint")


def sync_checkpoint_path(path: Path) -> None:
    """Flush a replaced checkpoint before any durability-dependent callback."""

    with path.open("rb+") as checkpoint:
        os.fsync(checkpoint.fileno())
    try:
        directory = os.open(path.parent, os.O_RDONLY)
    except OSError:
        if os.name == "nt":
            return
        raise
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


# JSON is retained as an explicit opt-in codec for non-tensor toy learners.
class JsonCheckpointCodec:
    """Portable JSON checkpoint codec for scalar-only learner state."""

    def save(self, state: Mapping[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as destination:
                json.dump(dict(state), destination, sort_keys=True)
                destination.flush()
                os.fsync(destination.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        sync_checkpoint_path(path)

    def load(self, path: Path) -> Mapping[str, Any]:
        return cast(Mapping[str, Any], json.loads(path.read_text(encoding="utf-8")))
