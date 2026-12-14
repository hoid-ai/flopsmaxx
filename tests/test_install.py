"""install.sh with fixture downloads at the curl boundary."""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALLER = REPO / "install.sh"

pytestmark = pytest.mark.skipif(
    os.uname().sysname != "Linux" or os.uname().machine not in ("x86_64", "amd64"),
    reason="the fake release holds linux-x64 bundles",
)


def _bundle(version: str, *, runs: bool = True) -> bytes:
    """A bundle whose launcher prints its version (or fails, like a wrong-platform build)."""
    launcher = (
        "#!/bin/sh\n"
        'if [ -n "${TEST_LAUNCH_LOG:-}" ]; then\n'
        '  printf "%s\\000" "$#" "$@" >> "$TEST_LAUNCH_LOG"\n'
        'fi\n'
        + (f"echo flopsmaxx {version}\n" if runs else "exit 126\n")
    )
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data, mode in (
            (f"flopsmaxx-{version}-linux-x64/bin/flopsmaxx", launcher.encode(), 0o755),
            (f"flopsmaxx-{version}-linux-x64/share/install.sh", INSTALLER.read_bytes(), 0o644),
        ):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            tar.addfile(info, io.BytesIO(data))
        interpreter = tarfile.TarInfo(f"flopsmaxx-{version}-linux-x64/python/bin/python3")
        interpreter.type = tarfile.SYMTYPE
        interpreter.linkname = sys.executable
        tar.addfile(interpreter)
    return buf.getvalue()


@pytest.fixture
def release(tmp_path):
    folder = tmp_path / "release"
    folder.mkdir()

    def publish(version: str, *, runs: bool = True, corrupt: bool = False) -> None:
        name = f"flopsmaxx-{version}-linux-x64.tar.gz"
        data = _bundle(version, runs=runs)
        tagged = folder / f"v{version}"
        tagged.mkdir(exist_ok=True)
        (tagged / name).write_bytes(data + (b"x" if corrupt else b""))
        (tagged / "SHA256SUMS").write_text(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        (tagged / "VERSION").write_text(version + "\n")
        (folder / "VERSION").write_text(version + "\n")

    publish.folder = folder
    return publish


def _installer_env(tmp_path, release, home, options=None):
    shims = tmp_path / "downloads"
    shims.mkdir(exist_ok=True)
    curl = shims / "curl"
    shutil.copyfile(REPO / "tests" / "fixtures" / "release-curl", curl)
    curl.chmod(0o755)
    options = dict(options or {})
    path = options.pop("PATH", "/usr/bin:/bin")
    return {"HOME": str(home), "PATH": f"{shims}:{path}",
            "TEST_RELEASE_DIR": str(release.folder),
            "TEST_LAUNCH_LOG": str(tmp_path / "launches"), **options}


def _install(tmp_path, release, *args, env=None):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    base = _installer_env(tmp_path, release, home, env)
    return subprocess.run(
        ["bash", "-s", *args], input=INSTALLER.read_text(), text=True, capture_output=True,
        env=base, timeout=60,
    ), home


def test_fresh_install_screen_and_link(tmp_path, release):
    release("0.2.0")
    result, home = _install(tmp_path, release)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "launches").read_bytes() == b"1\0--help\0"
    lines = result.stdout.splitlines()
    assert lines[:7] == [
        "flopsmaxx installer",
        "  platform   linux-x64",
        "  version    0.2.0",
        "  download   0 MB ... done",
        "  checksum   ok",
        "  unpacked   ~/.flopsmaxx/versions/0.2.0",
        "Installed: ~/.local/bin/flopsmaxx",
    ]
    path_hint = "~/.local/bin is not on your PATH. Use the full path, or add it with:"
    assert lines[7:lines.index(path_hint)] == [
        "",
        "Prompts and images go only between your machine and your own Modal workspace.",
        "Large payloads may pass through Modal-managed transfer storage.",
        "No Hoid server handles prompts or images.",
        "",
    ]
    link = home / ".local" / "bin" / "flopsmaxx"
    assert os.readlink(link) == str(home / ".flopsmaxx" / "versions" / "0.2.0" / "bin" / "flopsmaxx")
    assert subprocess.run([link], capture_output=True, text=True).stdout == "flopsmaxx 0.2.0\n"


def test_pinned_version_and_update(tmp_path, release):
    release("0.2.0")
    release("0.3.0")
    result, home = _install(tmp_path, release, "0.2.0")
    assert result.returncode == 0, result.stderr
    versions = home / ".flopsmaxx" / "versions"
    assert sorted(p.name for p in versions.iterdir() if p.is_dir()) == ["0.2.0"]

    bundled = versions / "0.2.0" / "share" / "install.sh"
    update = subprocess.run(
        ["bash", str(bundled)], text=True, capture_output=True, timeout=60,
        env=_installer_env(tmp_path, release, home, {"FLOPSMAXX_UPDATE_FROM": "0.2.0"}),
    )
    assert update.returncode == 0, update.stderr
    assert (tmp_path / "launches").read_bytes() == b"1\0--help\0" * 2
    assert update.stdout == "flopsmaxx 0.2.0 -> 0.3.0 ... done (checksum ok)\n"
    assert sorted(p.name for p in versions.iterdir() if p.is_dir()) == ["0.2.0", "0.3.0"]
    assert subprocess.check_output([home / ".local/bin/flopsmaxx"], text=True) == "flopsmaxx 0.3.0\n"
    assert subprocess.check_output([versions / "0.2.0/bin/flopsmaxx"], text=True) == "flopsmaxx 0.2.0\n"
    again = subprocess.run(
        ["bash", str(versions / "0.3.0" / "share" / "install.sh")], text=True,
        capture_output=True, timeout=60,
        env=_installer_env(tmp_path, release, home, {"FLOPSMAXX_UPDATE_FROM": "0.3.0"}),
    )
    assert again.stdout == "flopsmaxx 0.3.0 is the newest version.\n"
    assert (tmp_path / "launches").read_bytes() == b"1\0--help\0" * 2


def test_checksum_mismatch_installs_nothing(tmp_path, release):
    release("0.2.0", corrupt=True)
    result, home = _install(tmp_path, release)
    assert result.returncode == 1
    assert "error: checksum mismatch for flopsmaxx-0.2.0-linux-x64.tar.gz" in result.stderr
    assert "Nothing was installed." in result.stderr
    assert not (home / ".local").exists()
    assert not (home / ".flopsmaxx" / "versions" / "0.2.0").exists()


def test_failed_update_keeps_the_working_version(tmp_path, release):
    release("0.2.0")
    _install(tmp_path, release)
    release("0.3.0", runs=False)
    result, home = _install(tmp_path, release, env={"FLOPSMAXX_UPDATE_FROM": "0.2.0"})
    assert result.returncode == 1
    assert "does not run on this machine" in result.stderr
    assert "uv tool install git+https://github.com/hoid-ai/flopsmaxx@v0.3.0" in result.stderr
    link = home / ".local" / "bin" / "flopsmaxx"
    assert subprocess.run([link], capture_output=True, text=True).stdout == "flopsmaxx 0.2.0\n"


def test_refuses_sudo(tmp_path, release):
    release("0.2.0")
    result, home = _install(tmp_path, release, env={"SUDO_USER": "alice"})
    assert result.returncode == 1
    assert result.stderr.startswith("error: do not run the flopsmaxx installer with sudo")
    assert not (home / ".flopsmaxx").exists()


@pytest.mark.parametrize("requested, tag", [((), "vX.Y.Z"), (("v0.2.0",), "v0.2.0")])
def test_unsupported_platform_prints_tagged_uv_instructions_without_downloads(tmp_path, release, requested, tag):
    shims = tmp_path / "shims"
    shims.mkdir()
    uname = shims / "uname"
    uname.write_text('#!/bin/sh\ncase "$1" in -s) echo FreeBSD ;; -m) echo amd64 ;; esac\n')
    uname.chmod(0o755)
    result, home = _install(tmp_path, release, *requested, env={"PATH": f"{shims}:/usr/bin:/bin"})
    assert result.returncode == 1
    assert result.stderr.startswith("error: flopsmaxx has no ready-made build for this machine (FreeBSD amd64)\n")
    assert result.stderr.endswith(f"  uv tool install git+https://github.com/hoid-ai/flopsmaxx@{tag}\n")
    assert "could not download" not in result.stderr
    assert not (home / ".flopsmaxx").exists()



def test_rejects_a_bad_version_argument(tmp_path, release):
    release("0.2.0")
    result, _ = _install(tmp_path, release, "0.2.0; rm -rf ~")
    assert result.returncode == 1
    assert result.stderr.startswith("error: not a flopsmaxx version")


def test_directory_at_link_destination_blocks_update_without_pruning(tmp_path, release):
    release("0.2.0")
    result, home = _install(tmp_path, release)
    assert result.returncode == 0, result.stderr
    link = home / ".local" / "bin" / "flopsmaxx"
    old = link.resolve()
    link.unlink()
    link.mkdir()

    release("0.3.0")
    result, _ = _install(tmp_path, release, env={"FLOPSMAXX_UPDATE_FROM": "0.2.0"})
    assert result.returncode != 0
    assert list(link.iterdir()) == []
    assert subprocess.run([old], capture_output=True, text=True, check=True).stdout == "flopsmaxx 0.2.0\n"


def test_update_does_not_replace_a_newer_pinned_install(tmp_path, release):
    release("0.10.0")
    release("0.9.0")
    installed, home = _install(tmp_path, release, "0.10.0")
    assert installed.returncode == 0, installed.stderr
    result, _ = _install(tmp_path, release, env={"FLOPSMAXX_UPDATE_FROM": "0.10.0"})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "flopsmaxx 0.10.0 is newer than the latest published release (0.9.0).\n"
    assert subprocess.check_output([home / ".local/bin/flopsmaxx"], text=True) == "flopsmaxx 0.10.0\n"


def test_an_update_from_an_older_running_bundle_keeps_the_newer_active_link(tmp_path, release):
    release("0.4.0")
    installed, home = _install(tmp_path, release, "0.4.0")
    assert installed.returncode == 0, installed.stderr
    release("0.3.0")
    result, _ = _install(tmp_path, release, env={"FLOPSMAXX_UPDATE_FROM": "0.2.0"})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "flopsmaxx 0.4.0 is newer than the latest published release (0.3.0).\n"
    assert subprocess.check_output([home / ".local/bin/flopsmaxx"], text=True) == "flopsmaxx 0.4.0\n"


def test_update_from_a_stale_newer_launcher_upgrades_the_active_bundle(tmp_path, release):
    release("0.10.0")
    installed, home = _install(tmp_path, release)
    assert installed.returncode == 0, installed.stderr
    release("0.2.0")
    installed, _ = _install(tmp_path, release, "0.2.0")
    assert installed.returncode == 0, installed.stderr
    release("0.9.0")
    result, _ = _install(tmp_path, release, env={"FLOPSMAXX_UPDATE_FROM": "0.10.0"})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "flopsmaxx 0.2.0 -> 0.9.0 ... done (checksum ok)\n"
    assert subprocess.check_output([home / ".local/bin/flopsmaxx"], text=True) == "flopsmaxx 0.9.0\n"


def test_bundle_update_does_not_reinstall_after_uninstall_during_download(tmp_path, release):
    release("0.2.0")
    installed, home = _install(tmp_path, release)
    assert installed.returncode == 0, installed.stderr
    link = home / ".local/bin/flopsmaxx"
    root = link.resolve().parents[1]
    release("0.3.0")
    env = _installer_env(tmp_path, release, home, {
        "FLOPSMAXX_UPDATE_FROM": "0.2.0",
        "FLOPSMAXX_BUNDLE": str(root),
        "TEST_PYTHON": sys.executable,
    })
    curl = tmp_path / "downloads/curl"
    curl.rename(curl.with_name("release-curl"))
    curl.write_text("""#!/bin/sh
set -eu
case "$*" in
  *flopsmaxx-0.3.0-linux-x64.tar.gz)
    "$TEST_PYTHON" -c 'from flopsmaxx.cli import run_cli; raise SystemExit(run_cli(["uninstall"]))' >/dev/null
    ;;
esac
exec "$(dirname "$0")/release-curl" "$@"
""")
    curl.chmod(0o755)
    result = subprocess.run(
        ["bash", str(root / "share/install.sh")], env=env, text=True, capture_output=True, timeout=30,
    )
    assert result.returncode == 1
    assert "bundle is no longer installed" in result.stderr
    assert not link.is_symlink()
    assert not (home / ".flopsmaxx").exists()


@pytest.mark.parametrize("runs", [True, False])
def test_bundle_management_update_switches_only_to_a_runnable_launcher(tmp_path, release, monkeypatch, runs):
    from flopsmaxx.cli import run_cli

    release("0.2.0")
    installed, home = _install(tmp_path, release)
    assert installed.returncode == 0, installed.stderr
    link = home / ".local/bin/flopsmaxx"
    assert subprocess.check_output([link], text=True) == "flopsmaxx 0.2.0\n"
    release("0.3.0", runs=runs)
    for name, value in _installer_env(tmp_path, release, home).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("FLOPSMAXX_BUNDLE", str(link.resolve().parents[1]))

    assert run_cli(["update"], stdout=io.StringIO(), stderr=io.StringIO()) == (0 if runs else 1)
    assert (tmp_path / "launches").read_bytes() == b"1\0--help\0" * 2
    assert subprocess.check_output([link], text=True) == (
        "flopsmaxx 0.3.0\n" if runs else "flopsmaxx 0.2.0\n"
    )
