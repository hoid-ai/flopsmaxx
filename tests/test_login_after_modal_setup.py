"""flopsmaxx login on a machine without a Modal login, and where flopsmaxx is on PATH.

Modal 1.6.4 reads ~/.modal.toml once, when modal.config is first imported, and keeps
one client per process. The first login on a machine runs `modal setup` in a
subprocess, which writes the token after this process read Modal's config, so the
check after setup has to run in a new process.
"""
from __future__ import annotations

import io
import os
import sys
import sysconfig
import textwrap
from pathlib import Path

import modal.client
import modal.config
import pytest

from flopsmaxx import license, manage
from flopsmaxx.remote import ModalAuthError, ModalBackend

TOKEN_FILE = '[fresh]\ntoken_id = "ak-test"\ntoken_secret = "as-test"\nactive = true\n'

# The new process reads Modal's real configuration. Only Modal's network call is
# replaced: a token found there is answered as a login to "fresh-workspace".
NEW_PROCESS_CHECK = textwrap.dedent('''
    import sys
    import modal.config
    from flopsmaxx import modal_auth, remote

    def check_auth(self):
        if not modal.config.config.get("token_id"):
            raise remote.ModalAuthError("Token missing")
        return "fresh-workspace"

    remote.ModalBackend.check_auth = check_auth
    sys.exit(modal_auth.main())
''')

REAL_NEXT_STEP = manage.next_step


@pytest.fixture
def machine_without_modal_login(tmp_path, monkeypatch):
    """HOME without ~/.modal.toml, and this process's Modal imported before setup ran."""
    config_path = tmp_path / ".modal.toml"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(config_path))
    for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_PROFILE", "HF_TOKEN", manage.BUNDLE_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(modal.config, "_user_config", {})
    monkeypatch.setattr(modal.client._Client, "_client_from_env", None)
    monkeypatch.setattr(manage, "next_step", lambda: "Next: flopsmaxx")
    return config_path


def _login(modal_setup):
    out, err = io.StringIO(), io.StringIO()
    code = manage.run_subcommand(
        ["login"], stdout=out, stderr=err, stdin=io.StringIO(),
        backend_factory=ModalBackend,
        check_license=lambda model, token: license.LicenseOk("alice-hf"),
        interactive=True, read_secret=lambda prompt: "hf_alice", modal_runner=modal_setup,
    )
    return code, out.getvalue(), err.getvalue()


def _new_process_runs(monkeypatch, tmp_path, script: str) -> None:
    path = tmp_path / "new_process_check.py"
    path.write_text(script)
    monkeypatch.setattr(manage, "_modal_auth_command", lambda: [sys.executable, "-I", str(path)])


def test_first_login_sees_the_token_modal_setup_just_wrote(machine_without_modal_login, tmp_path, monkeypatch):
    config_path = machine_without_modal_login
    _new_process_runs(monkeypatch, tmp_path, NEW_PROCESS_CHECK)

    def modal_setup(args):
        # `modal setup` runs in its own process and writes the token file there.
        assert args == ["setup"]
        config_path.write_text(TOKEN_FILE)
        return 0

    code, out, err = _login(modal_setup)

    assert "Modal login did not finish" not in err
    assert code == 0, err
    assert "    ok (workspace: fresh-workspace)\n2/2 Hugging Face\n" in out
    # This process still sees no token: the view the check after setup must not use.
    with pytest.raises(ModalAuthError):
        ModalBackend().check_auth()


def test_setup_that_writes_no_token_still_says_login_did_not_finish(machine_without_modal_login):
    # The real check module, in a real new process, with Modal's real configuration.
    code, _, err = _login(lambda args: 0)
    assert code == 3
    assert err.startswith("error: Modal login did not finish\n")


def test_check_after_setup_that_cannot_reach_modal_exits_5(machine_without_modal_login, tmp_path, monkeypatch):
    _new_process_runs(monkeypatch, tmp_path, 'import sys\nprint("Could not connect to the Modal server.", file=sys.stderr)\nsys.exit(5)\n')
    code, _, err = _login(lambda args: 0)
    assert code == 5
    assert err == "error: could not contact Modal (Could not connect to the Modal server.)\n"


# ---------------------------------------------------------------- the last line of login

def _executable(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "flopsmaxx"
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)


@pytest.fixture
def shell_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(manage.BUNDLE_ENV, raising=False)
    for name in ("UV_TOOL_BIN_DIR", "XDG_BIN_HOME", "XDG_DATA_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SHELL", "/bin/bash")
    empty = tmp_path / "empty"
    empty.mkdir()
    return empty


def test_next_step_when_flopsmaxx_is_on_path(shell_env, tmp_path, monkeypatch):
    monkeypatch.setattr(manage, "_source_checkout", lambda: None)
    _executable(tmp_path / "bin")
    monkeypatch.setenv("PATH", os.pathsep.join([str(shell_env), str(tmp_path / "bin")]))
    assert REAL_NEXT_STEP() == "Next: flopsmaxx"


def _clone(tmp_path, monkeypatch) -> Path:
    clone = tmp_path / "flopsmaxx"
    venv_bin = clone / ".venv" / "bin"
    _executable(venv_bin)
    monkeypatch.setattr(manage, "_source_checkout", lambda: clone)
    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(venv_bin))
    return venv_bin


def test_next_step_from_a_clone_ignores_the_venv_uv_run_puts_on_path(shell_env, tmp_path, monkeypatch):
    venv_bin = _clone(tmp_path, monkeypatch)
    monkeypatch.setenv("PATH", os.pathsep.join([str(venv_bin), str(shell_env)]))
    monkeypatch.setenv("SHELL", "/usr/bin/zsh")
    assert REAL_NEXT_STEP() == (
        "Next, from this folder: uv run --no-dev flopsmaxx\n"
        "Or put flopsmaxx on your PATH:\n"
        "  mkdir -p ~/.local/bin\n"
        "  ln -sf ~/flopsmaxx/.venv/bin/flopsmaxx ~/.local/bin/flopsmaxx\n"
        '  export PATH="$HOME/.local/bin:$PATH"\n'
        "  echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.zshrc\n"
        "Then: flopsmaxx"
    )


def test_next_step_from_a_clone_when_local_bin_is_on_path(shell_env, tmp_path, monkeypatch):
    _clone(tmp_path, monkeypatch)
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents=True)
    monkeypatch.setenv("PATH", os.pathsep.join([str(local_bin), str(shell_env)]))
    assert REAL_NEXT_STEP() == (
        "Next, from this folder: uv run --no-dev flopsmaxx\n"
        "Or put flopsmaxx on your PATH:\n"
        "  ln -sf ~/flopsmaxx/.venv/bin/flopsmaxx ~/.local/bin/flopsmaxx\n"
        "Then: flopsmaxx"
    )


def test_the_suggested_link_works_and_uninstall_removes_it(shell_env, tmp_path, monkeypatch):
    venv_bin = _clone(tmp_path, monkeypatch)
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents=True)
    monkeypatch.setenv("PATH", os.pathsep.join([str(local_bin), str(shell_env)]))
    (local_bin / "flopsmaxx").symlink_to(venv_bin / "flopsmaxx")
    assert REAL_NEXT_STEP() == "Next: flopsmaxx"

    monkeypatch.setattr(manage, "_run_management", lambda command, out, err: 0)
    out, err = io.StringIO(), io.StringIO()
    assert manage.uninstall(False, stdout=out, stderr=err, modal_runner=lambda args: 0) == 0, err.getvalue()
    assert not (local_bin / "flopsmaxx").is_symlink()
    assert out.getvalue().startswith("Removed ~/.local/bin/flopsmaxx and ")


@pytest.mark.parametrize(("shell", "lines"), [
    ("/bin/bash", ['  export PATH="$HOME/.local/bin:$PATH"',
                   "  echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.bashrc"]),
    ("/bin/zsh", ['  export PATH="$HOME/.local/bin:$PATH"',
                  "  echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.zshrc"]),
    ("/bin/sh", ['  export PATH="$HOME/.local/bin:$PATH"',
                 "  echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.profile"]),
    ("/usr/bin/fish", ['  fish_add_path "$HOME/.local/bin"']),
])
def test_next_step_when_installed_but_not_on_path(shell_env, tmp_path, monkeypatch, shell, lines):
    monkeypatch.setattr(manage, "_source_checkout", lambda: None)
    _executable(tmp_path / ".local" / "bin")
    monkeypatch.setenv("PATH", str(shell_env))
    monkeypatch.setenv("SHELL", shell)
    assert REAL_NEXT_STEP().splitlines() == [
        "Next: flopsmaxx is in ~/.local/bin, which is not on your PATH. Add it:",
        *lines,
        "Then: flopsmaxx",
    ]
