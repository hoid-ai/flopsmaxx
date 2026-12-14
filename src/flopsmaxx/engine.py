"""The prebuilt engine shipped with flopsmaxx.

`engine/` holds one self-contained executable per configuration (the engine with the
compiled model for that image size and GPU count built in), the Dockerfile that turns it
into the container image, and the pins of the NVIDIA libraries that Dockerfile copies.
Nothing in it is built on the user's machine: flopsmaxx checks the executable against
the SHA-256 pinned in `models.py` and hands it to Modal to build the image in the user's
own workspace.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from flopsmaxx.models import ModelSpec

DOCKERFILE = "Dockerfile"
VENDOR_MANIFEST = "cuda-vendor.json"
# The name the Dockerfile copies the executable from.
CONTEXT_EXECUTABLE = "flopsmaxx-engine"


class EngineFileError(RuntimeError):
    """The engine files of this installation are missing or are not the pinned ones."""


def engine_dir() -> Path:
    """Where the engine files are: inside the installed package, or in a source checkout."""
    package = Path(__file__).resolve().parent
    installed = package / "engine"
    return installed if installed.is_dir() else package.parents[1] / "engine"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_context(model: ModelSpec, dest: Path) -> Path:
    """Fill `dest` with what the image build reads and return the Dockerfile's path.

    The executable is copied first and its copy is checked against the pin, so the
    bytes Modal receives are the bytes that were checked.
    """
    recipe = engine_dir() / DOCKERFILE
    if not recipe.is_file():
        raise EngineFileError(f"the engine file {DOCKERFILE} is missing")
    executable = dest / CONTEXT_EXECUTABLE
    try:
        shutil.copyfile(engine_dir() / model.engine.file, executable)
    except OSError:
        raise EngineFileError(f"the engine file {model.engine.file} is missing") from None
    if file_sha256(executable) != model.engine.sha256:
        raise EngineFileError(f"the engine file {model.engine.file} does not match its checksum")
    executable.chmod(0o755)
    shutil.copyfile(recipe, dest / DOCKERFILE)
    return dest / DOCKERFILE
