"""The FLUX 3 Klein configurations flopsmaxx serves: 1k or 4k images, on 1 or 2 B300s."""
from __future__ import annotations

from dataclasses import dataclass

# The values `--resolution` accepts, with the image size each one makes.
RESOLUTIONS: dict[str, tuple[int, int]] = {"1k": (1024, 1024), "4k": (3840, 2160)}
# The values `--ngpus` accepts.
NGPUS_CHOICES: tuple[int, ...] = (1, 2)
DEFAULT_RESOLUTION = "1k"
DEFAULT_NGPUS = 2


@dataclass(frozen=True)
class EngineBinary:
    """One prebuilt engine executable in `engine/`: its file name and the SHA-256 it must have."""

    file: str
    sha256: str


# One engine per configuration. After checking the Modal login, flopsmaxx verifies
# the SHA-256 before uploading the engine, building the image, or requesting GPUs.
ENGINE_BINARIES: dict[tuple[str, int], EngineBinary] = {
    ("1k", 1): EngineBinary("flux3-klein-1k-1xb300", "0769ab91c3f1deecaff3a0fc9790f5cc47e3e2bd9631a3cae1be3b5361c2a2f8"),
    ("1k", 2): EngineBinary("flux3-klein-1k-2xb300", "b978fbcd3ce45acdb79e20ae7721a4b66fa57a844c8d9a8661ba17b427a8e6ef"),
    ("4k", 1): EngineBinary("flux3-klein-4k-1xb300", "1a9c695e75d76e0520ec9601cee3669ba795aaa2cad5adad905a13ffa01f19b9"),
    ("4k", 2): EngineBinary("flux3-klein-4k-2xb300", "c81408bcc14f4fcc5fb042697e6745f2bc8e1a59ea4a9423fbd299826449530a"),
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display_name: str
    resolution: str
    width: int
    height: int
    gpu_type: str
    ngpus: int
    cost_per_second_per_gpu: float
    hf_repo_id: str
    hf_revision: str
    volume_name: str
    engine: EngineBinary
    # What the engine's container gets besides the GPUs.
    cpus: int
    memory_mib: int

    @property
    def size_str(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def gpu_str(self) -> str:
        return f"{self.ngpus}x {self.gpu_type}"

    @property
    def license_url(self) -> str:
        return f"https://huggingface.co/{self.hf_repo_id}"


def model_for(resolution: str, ngpus: int) -> ModelSpec:
    """FLUX 3 Klein, FP8 (the checkpoint's fp8r variant), for one resolution and GPU count.

    Every configuration reads the same checkpoint, so they share one licence and one
    weights Volume. Each has its own engine.
    """
    if resolution not in RESOLUTIONS:
        raise ValueError(f"unsupported resolution {resolution!r}")
    if ngpus not in NGPUS_CHOICES:
        raise ValueError(f"unsupported GPU count {ngpus!r}")
    width, height = RESOLUTIONS[resolution]
    return ModelSpec(
        name="flux3-klein",
        display_name="FLUX 3 Klein",
        resolution=resolution,
        width=width,
        height=height,
        gpu_type="B300",
        ngpus=ngpus,
        cost_per_second_per_gpu=0.002497,
        hf_repo_id="black-forest-labs/flux-3-image-klein",
        hf_revision="3b767ff9b5261d71645e2ec49d87d298d955238d",
        volume_name="flopsmaxx-flux3-klein",
        engine=ENGINE_BINARIES[(resolution, ngpus)],
        cpus=16 if ngpus == 1 else 24,
        memory_mib=32768,
    )


# What `flopsmaxx` starts when neither flag is given: 1024x1024 on 2x B300.
FLUX3_KLEIN = model_for(DEFAULT_RESOLUTION, DEFAULT_NGPUS)
