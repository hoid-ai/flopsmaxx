"""`engine/` ships prebuilt binaries only: the directory rule CI enforces, and the image context."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shlex
from pathlib import Path

import pytest

from conftest import TEST_DOCKERFILE, elf_bytes
from flopsmaxx import engine as engine_files
from flopsmaxx import models
from flopsmaxx.models import model_for

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rule():
    spec = importlib.util.spec_from_file_location("check_engine_dir", ROOT / "scripts" / "check_engine_dir.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _engine_dir(tmp_path, data=None):
    root = tmp_path / "engine"
    root.mkdir()
    data = elf_bytes(b"compiled engine") if data is None else data
    (root / "one").write_bytes(data)
    (root / "Dockerfile").write_text(TEST_DOCKERFILE)
    (root / "cuda-vendor.json").write_text("{}")
    return root, {"one": hashlib.sha256(data).hexdigest()}


def test_the_shipped_engine_directory_holds_only_the_pinned_binaries(rule):
    pins = rule.pinned_executables()
    assert sorted(pins) == [
        "flux3-klein-1k-1xb300", "flux3-klein-1k-2xb300", "flux3-klein-4k-1xb300", "flux3-klein-4k-2xb300",
    ]
    assert rule.check(ROOT / "engine", pins) == []


def test_every_configuration_has_its_own_engine():
    engines = {
        (resolution, ngpus): model_for(resolution, ngpus).engine
        for resolution in models.RESOLUTIONS for ngpus in models.NGPUS_CHOICES
    }
    assert len({engine.file for engine in engines.values()}) == 4
    assert len({engine.sha256 for engine in engines.values()}) == 4
    for (resolution, ngpus), engine in engines.items():
        assert engine.file == f"flux3-klein-{resolution}-{ngpus}xb300"
        assert len(engine.sha256) == 64 and set(engine.sha256) <= set("0123456789abcdef")


def test_the_dockerfile_copies_only_the_executable(tmp_path):
    recipe = engine_files.build_context(model_for("1k", 2), tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["Dockerfile", "flopsmaxx-engine"]
    target = Path("/opt/flopsmaxx/flopsmaxx-engine")
    stage = 0
    local = []
    installed = False
    for line in recipe.read_text().replace("\\\n", " ").splitlines():
        fields = line.split(maxsplit=1)
        if not fields or fields[0].startswith("#"):
            continue
        instruction, args = fields
        if instruction.upper() == "FROM":
            stage += 1
            installed = False
            workdir = Path("/")
        elif instruction.upper() == "WORKDIR":
            workdir /= args.strip()
        elif instruction.upper() in {"COPY", "ADD"}:
            flags = []
            while args.startswith("--"):
                flag, args = args.split(maxsplit=1)
                flags.append(flag.partition("=")[0])
            *sources, destination = json.loads(args) if args.startswith("[") else shlex.split(args)
            for source in sources:
                output = workdir / destination
                if destination.endswith("/"):
                    output /= Path(source).name
                if "--from" not in flags:
                    local.append((stage, Path(source), output))
                if output == target:
                    installed = "--from" not in flags
    assert local == [(stage, Path("flopsmaxx-engine"), target)]
    assert installed


def test_rule_accepts_a_stripped_executable(rule, tmp_path):
    root, pins = _engine_dir(tmp_path)
    assert rule.check(root, pins) == []
    assert rule.main([str(root)]) == 1  # the real pins do not match this directory


@pytest.mark.parametrize("marker", [
    b"__global__ void k() {}", b"#include <cuda.h>", b".version 8.5\n.target sm_100\n.address_size 64",
    b".visible .entry k(", b"format_version: 7\nnodes:", b"@cute.kernel", b"import torch",
    b"def __init__(self, x):", b"template <typename T>", b"__device__ float f()",
])
def test_rule_refuses_source_ptx_or_graph_text_inside_an_executable(rule, tmp_path, marker):
    root, pins = _engine_dir(tmp_path, elf_bytes(b"\0\1" + marker + b"\0"))
    (problem,) = rule.check(root, pins)
    assert problem.startswith("one contains source, PTX or graph text (")


@pytest.mark.parametrize(("data", "expected"), [
    (b"#!/bin/sh\nexec python3 engine.py\n", "one is not a 64-bit little-endian ELF file"),
    (b"\x7fELF\x01\x01\x01" + b"\0" * 60, "one is not a 64-bit little-endian ELF file"),
    (elf_bytes(machine=183), "one is not an x86-64 ELF executable"),
    (elf_bytes(sections=(".text", ".symtab", ".strtab")), "one is not stripped (.strtab, .symtab)"),
    (elf_bytes(sections=(".text", ".debug_info", ".debug_line")), "one is not stripped (.debug_info, .debug_line)"),
    (elf_bytes()[:-8], "one has a damaged ELF section table"),
])
def test_rule_refuses_anything_but_a_stripped_x86_64_executable(rule, tmp_path, data, expected):
    root, pins = _engine_dir(tmp_path, data)
    assert rule.check(root, pins) == [expected]


def test_rule_refuses_files_github_would_refuse(rule, tmp_path, monkeypatch):
    root, pins = _engine_dir(tmp_path)
    monkeypatch.setattr(rule, "MAX_BYTES", 64)
    (problem,) = rule.check(root, pins)
    assert problem.endswith("GitHub refuses files of 100 MB or more")


@pytest.mark.parametrize("extra", ["build.rs", "graphs", "README.md", "flopsmaxx-engine", "one.tar.xz"])
def test_rule_refuses_anything_else_in_the_directory(rule, tmp_path, extra):
    root, pins = _engine_dir(tmp_path)
    if extra == "graphs":
        (root / extra).mkdir()
        (root / extra / "dl_80.yaml").write_text("format_version: 7\n")
    else:
        (root / extra).write_bytes(elf_bytes())
    (problem,) = rule.check(root, pins)
    assert problem.startswith(f"{extra}: unexpected ")


@pytest.mark.parametrize("missing", ["one", "Dockerfile", "cuda-vendor.json"])
def test_rule_requires_each_file(rule, tmp_path, missing):
    root, pins = _engine_dir(tmp_path)
    (root / missing).unlink()
    assert rule.check(root, pins) == [f"{missing}: missing"]


def test_rule_refuses_an_executable_that_is_not_the_pinned_one(rule, tmp_path):
    root, pins = _engine_dir(tmp_path)
    (root / "one").write_bytes((root / "one").read_bytes() + b"\0")
    (problem,) = rule.check(root, pins)
    assert problem.startswith("one: SHA-256 is ") and pins["one"] in problem


def test_rule_refuses_a_link_in_place_of_an_executable(rule, tmp_path):
    root, pins = _engine_dir(tmp_path)
    (root / "one").rename(root / "real")
    (root / "one").symlink_to(root / "real")
    problems = rule.check(root, pins)
    assert "one: must be a regular file" in problems


def test_build_context_holds_the_checked_executable_and_the_dockerfile(test_engine_files, tmp_path):
    model = model_for("4k", 1)
    out = tmp_path / "context"
    out.mkdir()
    assert engine_files.build_context(model, out) == out / "Dockerfile"
    assert sorted(path.name for path in out.iterdir()) == ["Dockerfile", "flopsmaxx-engine"]
    assert (out / "flopsmaxx-engine").read_bytes() == (test_engine_files / model.engine.file).read_bytes()
    assert (out / "flopsmaxx-engine").stat().st_mode & 0o777 == 0o755
    assert (out / "Dockerfile").read_text() == TEST_DOCKERFILE


def test_engine_files_are_found_in_a_checkout_and_in_an_installed_package(tmp_path, monkeypatch):
    shipped = engine_files.engine_dir()
    assert (shipped / "Dockerfile").read_bytes() == (ROOT / "engine" / "Dockerfile").read_bytes()

    checkout = tmp_path / "checkout"
    (checkout / "src" / "flopsmaxx").mkdir(parents=True)
    (checkout / "engine").mkdir()
    monkeypatch.setattr(engine_files, "__file__", str(checkout / "src" / "flopsmaxx" / "engine.py"))
    assert engine_files.engine_dir() == checkout / "engine"

    package = tmp_path / "site-packages" / "flopsmaxx"
    (package / "engine").mkdir(parents=True)
    monkeypatch.setattr(engine_files, "__file__", str(package / "engine.py"))
    assert engine_files.engine_dir() == package / "engine"
