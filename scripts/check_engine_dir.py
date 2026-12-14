"""Check that `engine/` holds prebuilt binaries only, and exactly the pinned ones.

    python3 -I scripts/check_engine_dir.py [engine_dir]

Rules (CI runs this on every change):

1. `engine/` contains the executables pinned in `src/flopsmaxx/models.py`, `Dockerfile`
   and `cuda-vendor.json`, and nothing else.
2. Every executable's SHA-256 equals its pin, and it is smaller than GitHub's 100 MB
   file limit.
3. Every executable is a stripped x86-64 ELF file: no symbol table and no debug sections.
4. No executable carries source code, PTX or graph text.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from flopsmaxx.engine import file_sha256
from flopsmaxx.models import ENGINE_BINARIES

ALLOWED_FILES = ("Dockerfile", "cuda-vendor.json")
MAX_BYTES = 100 * 1000 * 1000
ELF_X86_64 = 62
# Text that appears only in source code, PTX or graph files.
SOURCE_MARKERS = (
    b"__global__", b"__device__", b"#include <", b".target sm_", b".address_size", b".visible .entry",
    b"format_version:", b"@cute.", b"import torch", b"def __init__(self", b"template <typename",
)
FORBIDDEN_SECTIONS = (".symtab", ".strtab")


def elf_problems(data: bytes) -> list[str]:
    """Why `data` is not a stripped little-endian x86-64 ELF executable, if it is not."""
    if data[:4] != b"\x7fELF" or len(data) < 64 or data[4] != 2 or data[5] != 1:
        return ["is not a 64-bit little-endian ELF file"]
    e_type, e_machine = struct.unpack_from("<HH", data, 0x10)
    if e_type not in (2, 3) or e_machine != ELF_X86_64:
        return ["is not an x86-64 ELF executable"]
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if shnum == 0:
        return []
    try:
        if shentsize < 64 or shstrndx >= shnum or shoff + shnum * shentsize > len(data):
            raise ValueError
        headers = [struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize) for i in range(shnum)]
        _, _, _, _, str_offset, str_size = headers[shstrndx]
        if str_offset + str_size > len(data):
            raise ValueError
        strings = data[str_offset:str_offset + str_size]
        names = [strings[name:strings.index(b"\0", name)].decode("ascii", "replace") for name, *_ in headers]
    except (ValueError, struct.error):
        return ["has a damaged ELF section table"]
    problems = []
    found = sorted({name for name in names if name in FORBIDDEN_SECTIONS or name.startswith(".debug")})
    if found:
        problems.append(f"is not stripped ({', '.join(found)})")
    return problems


def check_executable(path: Path) -> list[str]:
    data = path.read_bytes()
    problems = [f"{path.name} {problem}" for problem in elf_problems(data)]
    if len(data) >= MAX_BYTES:
        problems.append(f"{path.name} is {len(data)} bytes; GitHub refuses files of 100 MB or more")
    found = [marker.decode() for marker in SOURCE_MARKERS if marker in data]
    if found:
        problems.append(f"{path.name} contains source, PTX or graph text ({', '.join(found)})")
    return problems


def check(engine_dir: Path, pins: dict[str, str]) -> list[str]:
    """Return every broken rule; an empty list means `engine_dir` is acceptable."""
    if not engine_dir.is_dir():
        return [f"{engine_dir} is not a directory"]
    problems = []
    expected = set(pins) | set(ALLOWED_FILES)
    present = {entry.name for entry in engine_dir.iterdir()}
    for name in sorted(present - expected):
        entry = engine_dir / name
        kind = "directory" if entry.is_dir() else "file"
        problems.append(f"{name}: unexpected {kind}; only pinned executables, {' and '.join(ALLOWED_FILES)} belong here")
    for name in sorted(expected - present):
        problems.append(f"{name}: missing")
    for name in sorted(present & expected):
        entry = engine_dir / name
        if entry.is_symlink() or not entry.is_file():
            problems.append(f"{name}: must be a regular file")
        elif name in pins:
            actual = file_sha256(entry)
            if actual != pins[name]:
                problems.append(f"{name}: SHA-256 is {actual}, but models.py pins {pins[name]}")
            else:
                problems.extend(check_executable(entry))
    return problems


def pinned_executables() -> dict[str, str]:
    return {binary.file: binary.sha256 for binary in ENGINE_BINARIES.values()}


def main(argv: list[str]) -> int:
    engine_dir = Path(argv[0]) if argv else REPO / "engine"
    pins = pinned_executables()
    problems = check(engine_dir, pins)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"{engine_dir}: {len(pins)} pinned executables, {' and '.join(ALLOWED_FILES)}; no source files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
