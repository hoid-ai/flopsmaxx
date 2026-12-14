"""The local flopsmaxx folder (~/.flopsmaxx): saved token and licence checks."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

def home_dir() -> Path:
    return Path.home() / ".flopsmaxx"


def display_home() -> str:
    return "~/.flopsmaxx"


def read_json(name: str) -> dict[str, Any] | None:
    """Read one JSON record from the folder; a missing or damaged file reads as None."""
    try:
        data = json.loads((home_dir() / name).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_private_json(name: str, data: dict[str, Any]) -> Path:
    """Write one JSON record readable only by the user, atomically."""
    folder = home_dir()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(folder, 0o700)
    except OSError:
        pass
    target = folder / name
    fd, tmp = tempfile.mkstemp(prefix=f".{name}.", dir=folder)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target


def remove(name: str) -> None:
    try:
        (home_dir() / name).unlink()
    except FileNotFoundError:
        pass
