"""flopsmaxx login, update and uninstall (screens L, L2, U)."""
from __future__ import annotations

import fcntl
import io
import os
import shutil
import stat
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from flopsmaxx import home, license, manage
from flopsmaxx.cli import run_cli
from flopsmaxx.remote import ModalAuthError


class Modal:
    def __init__(self, logged_in=True):
        self.logged_in = logged_in
        self.setup_runs = 0

    def backend(self):
        modal = self

        class Backend:
            def check_auth(self):
                if not modal.logged_in:
                    raise ModalAuthError("no login")
                return "alice"

        return Backend()

    def runner(self, args):
        if args == ["setup"]:
            self.setup_runs += 1
            self.logged_in = True
        return 0


REAL_NEXT_STEP = manage.next_step


@pytest.fixture(autouse=True)
def fresh_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv(manage.BUNDLE_ENV, raising=False)
    # Where flopsmaxx is on PATH is tested on its own, below.
    monkeypatch.setattr(manage, "next_step", lambda: "Next: flopsmaxx")


def _ok_license(model, token):
    if token == "hf_bad":
        raise license.TokenRejectedError(license.token_rejected_screen())
    return license.LicenseOk("alice-hf")


def _login(args=(), *, interactive, answers="", secret="hf_alice", modal=None):
    modal = modal or Modal()
    out, err = io.StringIO(), io.StringIO()
    code = manage.run_subcommand(
        ["login", *args], stdout=out, stderr=err, stdin=io.StringIO(answers),
        backend_factory=modal.backend, check_license=_ok_license, interactive=interactive,
        read_secret=lambda prompt: (out.write(prompt), secret)[1], modal_runner=modal.runner,
        check_modal_after_setup=lambda stderr: manage._modal_workspace(modal.backend(), stderr),
    )
    return code, out.getvalue(), err.getvalue(), modal


def test_screen_l_login_at_a_terminal():
    code, out, err, modal = _login(interactive=True, modal=Modal(logged_in=False))
    assert code == 0, err
    assert out == (
        "1/2 Modal\n"
        "    (Modal's own login runs here and opens the browser)\n"
        "    ok (workspace: alice)\n"
        "2/2 Hugging Face\n"
        "    Paste a token from https://huggingface.co/settings/tokens\n"
        "    Token:     ok (account: alice-hf, FLUX 3 Klein license accepted)\n"
        "Saved in "
        + home.display_home()
        + " (readable only by you).\n"
        "Nothing was sent to Hoid.\n"
        "Next: flopsmaxx\n"
    )
    assert modal.setup_runs == 1
    assert license.find_token() == ("hf_alice", "saved")
    saved = home.home_dir() / license.CREDENTIALS_FILE
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600


def test_screen_l2_environment_is_the_whole_headless_setup(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_alice")
    code, out, err, _ = _login(interactive=False)
    assert code == 0, err
    assert out == (
        "1/2 Modal          ok, already set (workspace: alice)\n"
        "2/2 Hugging Face   ok, already set (account: alice-hf, license accepted)\n"
        "Nothing was sent to Hoid.\n"
        "Next: flopsmaxx\n"
    )
    # A token from the environment is not copied to disk.
    assert not (home.home_dir() / license.CREDENTIALS_FILE).exists()


def test_login_again_skips_steps_already_in_place(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_alice")
    code, out, _, _ = _login(interactive=True)
    assert code == 0
    assert out.splitlines()[:2] == [
        "1/2 Modal          ok, already set (workspace: alice)",
        "2/2 Hugging Face   ok, already set (account: alice-hf, license accepted)",
    ]


def test_login_no_terminal_without_modal_says_what_to_do():
    code, out, err, modal = _login(interactive=False, modal=Modal(False))
    assert code == 3
    assert "error: no Modal login found on this machine" in err
    assert "Headless? Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET." in err
    assert modal.setup_runs == 0


def test_login_no_terminal_without_token_exits_6():
    code, out, err, _ = _login(interactive=False)
    assert code == 6
    assert err.startswith("error: no Hugging Face token found\n")
    assert "Fix: export HF_TOKEN=hf_..." in err


def test_login_rejected_env_token_exits_6(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_bad")
    code, _, err, _ = _login(interactive=True)
    assert code == 6
    assert err.startswith("error: Hugging Face rejected the token")


def test_login_replaces_a_rejected_saved_token_at_a_terminal():
    license.save_token("hf_bad")
    code, out, err, _ = _login(interactive=True, secret="hf_alice")
    assert code == 0, err
    assert "Hugging Face rejected the token" in err
    assert license.find_token() == ("hf_alice", "saved")


def test_bad_subcommand_arguments_exit_2():
    for argv in (["login", "--yes"], ["login", "--accept-terms"], ["uninstall", "--force"], ["update", "latest"]):
        err = io.StringIO()
        assert run_cli(argv, stdout=io.StringIO(), stderr=err) == 2, argv
        assert err.getvalue().startswith("error: unexpected argument")


@pytest.fixture
def uv_install(tmp_path, monkeypatch, request):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required for installed-tool management tests")

    repo = tmp_path / "source"
    repo.mkdir()
    shutil.copyfile(Path(__file__).parent / "fixtures" / "uv_tool_backend.py", repo / "backend.py")

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.test", *args],
            cwd=repo, check=True, capture_output=True, text=True,
        ).stdout

    git("init")
    for version in ("0.2.0", "0.9.0", "0.10.0"):
        (repo / "VERSION").write_text(version)
        (repo / "pyproject.toml").write_text(
            '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
            f'[project]\nname = "flopsmaxx"\nversion = "{version}"\n'
        )
        git("add", ".")
        git("commit", "-m", version)
        git("tag", f"v{version}")

    bin_dir = tmp_path / "uv-bin"
    monkeypatch.setenv("UV_TOOL_DIR", str(tmp_path / "tools"))
    monkeypatch.setenv("UV_TOOL_BIN_DIR", str(bin_dir))
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{repo.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "https://github.com/hoid-ai/flopsmaxx")
    installed = getattr(request, "param", "0.2.0")
    result = subprocess.run(
        [uv, "tool", "install", f"git+{repo.as_uri()}@v{installed}"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return bin_dir / "flopsmaxx"


def test_uninstall_uv_path_removes_the_tool_and_local_folder(uv_install):
    license.save_token("hf_alice")
    out = io.StringIO()
    assert uv_install.is_file()
    assert run_cli(["uninstall"], stdout=out, stderr=io.StringIO()) == 0
    assert not uv_install.exists()
    assert not home.home_dir().exists()
    assert out.getvalue() == (
        f"Removed flopsmaxx and {home.display_home()}\n"
        "Left alone: your Modal login (~/.modal.toml)\n"
        "Left in your Modal workspace: the weights cache\n"
        "  (Volume flopsmaxx-flux3-klein). Remove it too with:\n"
        "  flopsmaxx uninstall --purge\n"
    )


def _fake_bundle(monkeypatch, tmp_path) -> Path:
    state = home.home_dir()
    root = state / "versions" / "0.2.0"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "flopsmaxx").write_text("#!/bin/sh\n")
    bin_dir = tmp_path / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "flopsmaxx").symlink_to(root / "bin" / "flopsmaxx")
    monkeypatch.setenv(manage.BUNDLE_ENV, str(root))
    return root


def test_screen_u_uninstall_bundle(monkeypatch, tmp_path):
    _fake_bundle(monkeypatch, tmp_path)
    out = io.StringIO()
    code = manage.run_subcommand(["uninstall"], stdout=out, stderr=io.StringIO(),
                                 stdin=io.StringIO(), backend_factory=Modal().backend)
    assert code == 0
    assert out.getvalue() == (
        "Removed ~/.local/bin/flopsmaxx and ~/.flopsmaxx\n"
        "Left alone: your Modal login (~/.modal.toml)\n"
        "Left in your Modal workspace: the weights cache\n"
        "  (Volume flopsmaxx-flux3-klein). Remove it too with:\n"
        "  flopsmaxx uninstall --purge\n"
    )
    assert not (tmp_path / ".flopsmaxx").exists()
    assert not (tmp_path / ".local" / "bin" / "flopsmaxx").exists()


@pytest.mark.parametrize("bundled", [False, True])
def test_modal_launcher_ignores_project_module(monkeypatch, tmp_path, capfd, bundled):
    project = tmp_path / "project"
    project.mkdir()
    (project / "modal.py").write_text("print('project module selected')\n")
    monkeypatch.chdir(project)
    monkeypatch.setenv("PYTHONPATH", str(project))
    if bundled:
        root = _fake_bundle(monkeypatch, tmp_path)
        (root / "lib").mkdir()
        (root / "lib/modal.py").write_text("import sys\nprint('bundled CLI', *sys.argv[1:])\n")
    assert manage.run_modal(["--help"]) == 0
    output = capfd.readouterr().out
    assert "project module selected" not in output
    if bundled:
        assert output == "bundled CLI --help\n"
    else:
        assert "volume" in output and "setup" in output


@pytest.mark.parametrize("installed_with", ["bundle", "uv"])
@pytest.mark.parametrize("delete_status", [0, 1])
def test_uninstall_purge_deletes_the_volume_before_local_state(monkeypatch, tmp_path, request,
                                                           installed_with, delete_status):
    if installed_with == "bundle":
        root = _fake_bundle(monkeypatch, tmp_path)
        (root / "bin/flopsmaxx").chmod(0o755)
        launcher = tmp_path / ".local/bin/flopsmaxx"
    else:
        launcher = request.getfixturevalue("uv_install")
    license.save_token("hf_alice")
    out, err = io.StringIO(), io.StringIO()
    calls = []

    def delete_volume(args):
        calls.append(args)
        subprocess.run([launcher], check=True, capture_output=True)
        assert license.find_token() == ("hf_alice", "saved")
        return delete_status

    code = manage.run_subcommand(
        ["uninstall", "--purge"], stdout=out, stderr=err, stdin=io.StringIO(),
        backend_factory=Modal().backend, modal_runner=delete_volume,
    )
    assert calls == [["volume", "delete", "flopsmaxx-flux3-klein", "--yes", "--allow-missing"]]
    if delete_status:
        assert code == 5
        assert "Nothing was removed" in err.getvalue()
        subprocess.run([launcher], check=True, capture_output=True)
        assert license.find_token() == ("hf_alice", "saved")
    else:
        assert code == 0
        assert "Deleted from your Modal workspace: the weights cache" in out.getvalue()
        assert not launcher.exists()
        assert not home.home_dir().exists()



def test_update_on_the_uv_path_installs_the_published_tag(uv_install, monkeypatch):
    def published_version_asset(url, *, timeout):
        assert url == "https://github.com/hoid-ai/flopsmaxx/releases/latest/download/VERSION"
        return io.BytesIO(b"0.9.0\n")

    monkeypatch.setattr(manage.urllib.request, "urlopen", published_version_asset)
    assert subprocess.check_output([uv_install], text=True) == "0.2.0\n"
    out, err = io.StringIO(), io.StringIO()
    assert run_cli(["update"], stdout=out, stderr=err) == 0, err.getvalue()
    assert subprocess.check_output([uv_install], text=True) == "0.9.0\n"
    assert out.getvalue().endswith("flopsmaxx 0.2.0 -> 0.9.0 ... done\n")


def test_uv_update_does_not_reinstall_after_uninstall(uv_install, monkeypatch):
    def published_version_asset(url, *, timeout):
        assert run_cli(["uninstall"], stdout=io.StringIO(), stderr=io.StringIO()) == 0
        assert not uv_install.exists()
        return io.BytesIO(b"0.9.0\n")

    monkeypatch.setattr(manage.urllib.request, "urlopen", published_version_asset)
    err = io.StringIO()
    assert run_cli(["update"], stdout=io.StringIO(), stderr=err) == 5
    assert "uv tool is no longer installed" in err.getvalue()
    assert not uv_install.exists()


@pytest.mark.parametrize("uv_install", ["0.10.0"], indirect=True)
def test_uv_update_does_not_replace_a_newer_installed_tool(uv_install, monkeypatch):
    monkeypatch.setattr(manage.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"0.9.0\n"))
    out, err = io.StringIO(), io.StringIO()
    assert run_cli(["update"], stdout=out, stderr=err) == 0, err.getvalue()
    assert subprocess.check_output([uv_install], text=True) == "0.10.0\n"
    assert out.getvalue() == "flopsmaxx 0.10.0 is newer than the latest published release (0.9.0).\n"


def test_concurrent_uv_updates_keep_the_newer_install(uv_install, monkeypatch):
    newer_switching = threading.Event()
    older_checking = threading.Event()
    newer_installed = threading.Event()
    target = threading.local()
    run_management = manage._run_management
    flock = fcntl.flock

    def observe_lock(fd, op):
        if getattr(target, "version", None) == "0.9.0":
            older_checking.set()
        return flock(fd, op)

    def coordinate_switch(args, *streams, **kwargs):
        if target.version == "0.10.0" and args[:3] == ["uv", "tool", "install"]:
            newer_switching.set()
            assert older_checking.wait(5)
            try:
                return run_management(args, *streams, **kwargs)
            finally:
                newer_installed.set()
        if target.version == "0.9.0":
            if args == ["uv", "tool", "list"]:
                result = run_management(args, *streams, **kwargs)
                older_checking.set()
                return result
            if args[:3] == ["uv", "tool", "install"]:
                assert newer_installed.wait(5)
        return run_management(args, *streams, **kwargs)

    monkeypatch.setattr(manage.fcntl, "flock", observe_lock)
    monkeypatch.setattr(manage, "_run_management", coordinate_switch)
    monkeypatch.setattr(manage.urllib.request, "urlopen",
                        lambda *args, **kwargs: io.BytesIO(target.version.encode() + b"\n"))

    def update_to(version):
        target.version = version
        out, err = io.StringIO(), io.StringIO()
        assert run_cli(["update"], stdout=out, stderr=err) == 0, err.getvalue()
        return out.getvalue()

    with ThreadPoolExecutor(max_workers=2) as pool:
        newer = pool.submit(update_to, "0.10.0")
        assert newer_switching.wait(5)
        older = pool.submit(update_to, "0.9.0")
        assert newer.result(timeout=10).endswith("0.2.0 -> 0.10.0 ... done\n")
        assert older.result(timeout=10) == "flopsmaxx 0.10.0 is newer than the latest published release (0.9.0).\n"
    assert subprocess.check_output([uv_install], text=True) == "0.10.0\n"


def test_update_rejects_a_version_argument():
    err = io.StringIO()
    assert run_cli(["update", "0.3.0"], stderr=err) == 2
    assert "Usage: flopsmaxx update" in err.getvalue()


def test_uninstall_does_not_claim_success_when_state_remains(monkeypatch, uv_install):
    license.save_token("hf_alice")
    def denied(path):
        raise PermissionError("test state directory is busy")

    out, err = io.StringIO(), io.StringIO()
    with monkeypatch.context() as patch:
        patch.setattr(manage.shutil, "rmtree", denied)
        assert run_cli(["uninstall"], stdout=out, stderr=err) == 5
    assert out.getvalue() == ""
    assert "could not remove flopsmaxx files" in err.getvalue()
    assert not uv_install.exists()
    assert (home.home_dir() / "credentials").is_file()
    assert run_cli(["uninstall"], stdout=io.StringIO(), stderr=io.StringIO()) == 0
    assert not home.home_dir().exists()


def test_failed_uv_uninstall_preserves_credentials(uv_install, monkeypatch, tmp_path):
    license.save_token("hf_alice")
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    err = io.StringIO()
    assert run_cli(["uninstall"], stderr=err) == 5
    assert "could not run uv" in err.getvalue()
    assert uv_install.is_file()
    assert license.find_token() == ("hf_alice", "saved")


def test_bundle_uninstall_waits_for_publication_lock(monkeypatch, tmp_path):
    _fake_bundle(monkeypatch, tmp_path)
    link = tmp_path / ".local/bin/flopsmaxx"
    fd = os.open(link.parent, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_EX)
    script = "from flopsmaxx.cli import run_cli; print('started', flush=True); raise SystemExit(run_cli(['uninstall']))"
    with subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True) as child:
        try:
            assert child.stdout.readline().strip() == "started"
            with pytest.raises(subprocess.TimeoutExpired):
                child.wait(timeout=0.25)
            assert link.is_symlink()
        finally:
            os.close(fd)
        _, err = child.communicate(timeout=5)
        assert child.returncode == 0, err
    assert not link.is_symlink()
    assert not home.home_dir().exists()
