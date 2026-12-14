"""Fixtures shared by the test modules."""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest

from flopsmaxx import engine as engine_files
from flopsmaxx import models

TEST_DOCKERFILE = (
    "FROM scratch\n"
    "COPY flopsmaxx-engine /opt/flopsmaxx/flopsmaxx-engine\n"
)


def elf_bytes(payload: bytes = b"", *, sections=(".text", ".rodata"), machine: int = 62) -> bytes:
    """A small little-endian ELF64 executable image with the named sections and `payload`."""
    names = b"\0"
    offsets = []
    for name in (*sections, ".shstrtab"):
        offsets.append(len(names))
        names += name.encode() + b"\0"
    body_offset = 64
    strtab_offset = body_offset + len(payload)
    shoff = strtab_offset + len(names)
    shoff += -shoff % 8
    headers = [struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    for offset in offsets[:-1]:
        headers.append(struct.pack("<IIQQQQIIQQ", offset, 1, 0, 0, body_offset, len(payload), 0, 0, 1, 0))
    headers.append(struct.pack("<IIQQQQIIQQ", offsets[-1], 3, 0, 0, strtab_offset, len(names), 0, 0, 1, 0))
    header = struct.pack(
        "<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01" + b"\0" * 9, 3, machine, 1, 0, 0, shoff, 0, 64, 56, 0,
        64, len(headers), len(headers) - 1,
    )
    image = header + payload + names
    return image + b"\0" * (shoff - len(image)) + b"".join(headers)


def install_engine_files(monkeypatch, root: Path) -> Path:
    """Point flopsmaxx at a small test `engine/` directory with matching checksums."""
    root.mkdir()
    (root / engine_files.DOCKERFILE).write_text(TEST_DOCKERFILE)
    for key, pin in list(models.ENGINE_BINARIES.items()):
        data = elf_bytes(b"test engine for " + pin.file.encode())
        (root / pin.file).write_bytes(data)
        monkeypatch.setitem(
            models.ENGINE_BINARIES, key, models.EngineBinary(pin.file, hashlib.sha256(data).hexdigest())
        )
    monkeypatch.setattr(engine_files, "engine_dir", lambda: root)
    return root


@pytest.fixture
def test_engine_files(tmp_path, monkeypatch) -> Path:
    return install_engine_files(monkeypatch, tmp_path / "engine-files")
