"""flopsmaxx login, update and uninstall.

`flopsmaxx login` is the only command that asks questions, and only at a
terminal. With no terminal it never waits: each step passes or says exactly
what the user must do.
"""
from __future__ import annotations

import fcntl
import getpass
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import urllib.error
import urllib.request
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from typing import Callable, TextIO

from flopsmaxx import home, license
from flopsmaxx.models import FLUX3_KLEIN, ModelSpec
from flopsmaxx.remote import Backend, ModalAuthError

EXIT_OK = 0
EXIT_BAD_ARGS = 2
EXIT_SETUP_MISSING = 3
EXIT_MODAL_FAILED = 5
EXIT_HUGGING_FACE = 6

BUNDLE_ENV = "FLOPSMAXX_BUNDLE"
REPO = "hoid-ai/flopsmaxx"


def _emit(stream: TextIO, text: str) -> None:
    stream.write(text + "\n")
    stream.flush()


def _is_terminal(stdin: TextIO, stdout: TextIO) -> bool:
    try:
        return stdin.isatty() and stdout.isatty()
    except (AttributeError, ValueError):
        return False


def _module_command(module: str) -> list[str]:
    """A new Python process running module, with the bundle's packages when installed by install.sh."""
    root = bundle_root()
    command = [sys.executable, "-I"]
    if root is None:
        return [*command, "-m", module]
    return [
        *command,
        "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
        f"runpy.run_module({module!r}, run_name='__main__', alter_sys=True)",
        str(root / "lib"),
    ]


def run_modal(args: list[str]) -> int:
    return subprocess.run([*_module_command("modal"), *args]).returncode


def _modal_auth_command() -> list[str]:
    return _module_command("flopsmaxx.modal_auth")


def modal_workspace_in_new_process(stderr: TextIO) -> str | None | int:
    """The workspace name after `modal setup`, checked by a new process.

    Modal reads ~/.modal.toml once, when it is first imported, and keeps one client per
    process, so only a process started after setup sees the token setup wrote.
    Returns None without a login, or an exit code on another failure.
    """
    try:
        result = subprocess.run(_modal_auth_command(), capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        _emit(stderr, f"error: could not contact Modal ({exc})")
        return EXIT_MODAL_FAILED
    lines = result.stdout.strip().splitlines()
    if result.returncode == EXIT_OK and lines:
        return lines[-1].strip()
    if result.returncode == EXIT_SETUP_MISSING:
        return None
    detail = (result.stderr.strip().splitlines() or [f"exit code {result.returncode}"])[-1]
    _emit(stderr, f"error: could not contact Modal ({detail})")
    return EXIT_MODAL_FAILED


def run_subcommand(
    argv: list[str],
    *,
    stdout: TextIO,
    stderr: TextIO,
    stdin: TextIO,
    backend_factory: Callable[[], Backend],
    check_license: Callable[[ModelSpec, str | None], license.LicenseOk] = license.check_license,
    interactive: bool | None = None,
    read_secret: Callable[[str], str] | None = None,
    modal_runner: Callable[[list[str]], int] = run_modal,
    check_modal_after_setup: Callable[[TextIO], str | None | int] = modal_workspace_in_new_process,
) -> int:
    command, *args = argv
    if command == "login":
        if args:
            _emit(stderr, f"error: unexpected argument {args[0]}\nUsage: flopsmaxx login")
            return EXIT_BAD_ARGS
        at_terminal = _is_terminal(stdin, stdout) if interactive is None else interactive
        return login(
            interactive=at_terminal,
            stdout=stdout,
            stderr=stderr,
            stdin=stdin,
            backend_factory=backend_factory,
            check_license=check_license,
            read_secret=read_secret or getpass.getpass,
            modal_runner=modal_runner,
            check_modal_after_setup=check_modal_after_setup,
        )
    if command == "update":
        if args:
            _emit(stderr, f"error: unexpected argument {args[0]}\nUsage: flopsmaxx update")
            return EXIT_BAD_ARGS
        return update(stdout=stdout, stderr=stderr)
    if command == "uninstall":
        purge = False
        for arg in args:
            if arg == "--purge" and not purge:
                purge = True
            else:
                _emit(stderr, f"error: unexpected argument {arg}\nUsage: flopsmaxx uninstall [--purge]")
                return EXIT_BAD_ARGS
        return uninstall(purge, stdout=stdout, stderr=stderr, modal_runner=modal_runner)
    raise AssertionError(command)


def login(
    *,
    interactive: bool,
    stdout: TextIO,
    stderr: TextIO,
    stdin: TextIO,
    backend_factory: Callable[[], Backend],
    check_license: Callable[[ModelSpec, str | None], license.LicenseOk],
    read_secret: Callable[[str], str],
    modal_runner: Callable[[list[str]], int],
    check_modal_after_setup: Callable[[TextIO], str | None | int] = modal_workspace_in_new_process,
) -> int:
    model = FLUX3_KLEIN
    # Step 1: Modal.
    backend = backend_factory()
    workspace = _modal_workspace(backend, stderr)
    if isinstance(workspace, int):
        return workspace
    if workspace is not None:
        _emit(stdout, f"1/2 Modal          ok, already set (workspace: {workspace})")
    elif not interactive:
        _emit(
            stderr,
            "1/2 Modal\n"
            "error: no Modal login found on this machine\n"
            "Fix: run flopsmaxx login in a terminal (it opens Modal's login in your browser)\n"
            "No account yet? Create one free at https://modal.com\n"
            "Headless? Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET.",
        )
        return EXIT_SETUP_MISSING
    else:
        _emit(stdout, "1/2 Modal\n    (Modal's own login runs here and opens the browser)")
        modal_runner(["setup"])
        # Not backend_factory(): this process read Modal's config before setup wrote the token.
        workspace = check_modal_after_setup(stderr)
        if isinstance(workspace, int):
            return workspace
        if workspace is None:
            _emit(
                stderr,
                "error: Modal login did not finish\n"
                "Fix: run flopsmaxx login again\n"
                "Headless? Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET.",
            )
            return EXIT_SETUP_MISSING
        _emit(stdout, f"    ok (workspace: {workspace})")

    # Step 2: Hugging Face token and model licence.
    token, source = license.find_token()
    if token is not None:
        try:
            result = check_license(model, token)
        except license.LicenseCheckError as exc:
            if not interactive or source == "env" or isinstance(exc, license.HuggingFaceUnreachableError):
                _emit(stdout, "2/2 Hugging Face")
                _emit(stderr, str(exc))
                return EXIT_HUGGING_FACE
            _emit(stdout, "2/2 Hugging Face")
            _emit(stderr, str(exc))
            token = None
        else:
            _emit(stdout, f"2/2 Hugging Face   ok, already set ({_hf_ok(result)})")
    if token is None:
        if not interactive:
            _emit(stdout, "2/2 Hugging Face")
            _emit(stderr, license.no_token_screen(model).replace(
                "Fix: flopsmaxx login\n or: export HF_TOKEN=hf_...",
                "Fix: export HF_TOKEN=hf_...  (a token from https://huggingface.co/settings/tokens)\n"
                "     then run flopsmaxx login again",
            ))
            return EXIT_HUGGING_FACE
        _emit(stdout, f"2/2 Hugging Face\n    Paste a token from {license.TOKENS_URL}")
        token = read_secret("    Token: ").strip()
        try:
            result = check_license(model, token or None)
        except license.LicenseCheckError as exc:
            _emit(stderr, str(exc))
            return EXIT_HUGGING_FACE
        license.save_token(token)
        _emit(stdout, f"    ok (account: {result.account}, {model.display_name} license accepted)")
        _emit(stdout, f"Saved in {home.display_home()} (readable only by you).")

    _emit(stdout, f"Nothing was sent to Hoid.\n{next_step()}")
    return EXIT_OK


def _hf_ok(result: license.LicenseOk) -> str:
    if result.offline_age_s is None:
        return f"account: {result.account}, license accepted"
    return (
        f"account: {result.account}, license accepted when checked "
        f"{license.format_age(result.offline_age_s)} ago; Hugging Face unreachable now"
    )


def _source_checkout() -> Path | None:
    """The clone flopsmaxx runs from (as with uv run in a checkout), or None when installed."""
    if bundle_root() is not None:
        return None
    package = Path(__file__).resolve().parent
    if package.parent.name == "src" and (package.parent.parent / "pyproject.toml").is_file():
        return package.parent.parent
    return None


def _uv_tool_bin_dir() -> Path:
    """Where `uv tool install` puts executables, in uv's own order of settings."""
    for name in ("UV_TOOL_BIN_DIR", "XDG_BIN_HOME"):
        if os.environ.get(name):
            return Path(os.environ[name]).expanduser()
    if os.environ.get("XDG_DATA_HOME"):
        return Path(os.environ["XDG_DATA_HOME"]).expanduser().parent / "bin"
    return Path.home() / ".local" / "bin"


def _same_dir(a: str | Path, b: Path) -> bool:
    try:
        return Path(a).expanduser().resolve() == b.resolve()
    except (OSError, RuntimeError):
        return False


def _user_path(checkout: Path | None) -> list[str]:
    """PATH as the user's shell has it. uv run puts the clone's own .venv/bin first."""
    entries = [entry for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    if checkout is not None:
        scripts = Path(sysconfig.get_path("scripts"))
        entries = [entry for entry in entries if not _same_dir(entry, scripts)]
    return entries


def _home_relative(directory: Path, home_form: str) -> str | None:
    try:
        relative = directory.resolve().relative_to(Path.home().resolve())
    except ValueError:
        return None
    return home_form + ("/" + relative.as_posix() if relative.parts else "")


def _path_lines(directory: Path) -> list[str]:
    """How to put directory on PATH now and in every new shell, for the user's shell."""
    shown = _home_relative(directory, "$HOME") or str(directory)
    shell = Path(os.environ.get("SHELL", "")).name
    if shell == "fish":
        return [f'  fish_add_path "{shown}"']
    startup = {"zsh": "~/.zshrc", "bash": "~/.bashrc"}.get(shell, "~/.profile")
    export = f'export PATH="{shown}:$PATH"'
    return [f"  {export}", f"  echo '{export}' >> {startup}"]


def _shell_path(path: Path) -> str:
    """path for a shell command line: ~/... under the home folder, quoted when needed."""
    shown = _home_relative(path, "~")
    if shown is not None and shlex.quote(shown[2:] or "x") == (shown[2:] or "x"):
        return shown
    return shlex.quote(str(path))


def _checkout_executable() -> Path:
    """The flopsmaxx that uv run starts in a clone: .venv/bin/flopsmaxx."""
    return Path(sysconfig.get_path("scripts")) / "flopsmaxx"


def next_step() -> str:
    """The last line of login: run flopsmaxx, or first make it reachable from the shell."""
    checkout = _source_checkout()
    path = _user_path(checkout)
    if shutil.which("flopsmaxx", path=os.pathsep.join(path)):
        return "Next: flopsmaxx"
    if checkout is not None:
        link = _bin_link()
        lines = [
            "Next, from this folder: uv run --no-dev flopsmaxx",
            "Or put flopsmaxx on your PATH:",
        ]
        if not link.parent.is_dir():
            lines.append(f"  mkdir -p {_shell_path(link.parent)}")
        lines.append(f"  ln -sf {_shell_path(_checkout_executable())} {_shell_path(link)}")
        if not any(_same_dir(entry, link.parent) for entry in path):
            lines += _path_lines(link.parent)
        lines.append("Then: flopsmaxx")
        return "\n".join(lines)
    scripts = Path(sysconfig.get_path("scripts"))
    candidates = [_bin_link().parent, _uv_tool_bin_dir(), scripts]
    bin_dir = next((d for d in candidates if (d / "flopsmaxx").exists()), _bin_link().parent)
    return "\n".join([
        f"Next: flopsmaxx is in {_home_relative(bin_dir, '~') or bin_dir}, which is not on your PATH. Add it:",
        *_path_lines(bin_dir),
        "Then: flopsmaxx",
    ])


def _modal_workspace(backend: Backend, stderr: TextIO) -> str | None | int:
    """The workspace name, None without a login, or an exit code on another failure."""
    try:
        return backend.check_auth()
    except ModalAuthError:
        return None
    except Exception as exc:
        _emit(stderr, f"error: could not contact Modal ({exc})")
        return EXIT_MODAL_FAILED


# ---------------------------------------------------------------- update / uninstall

def bundle_root() -> Path | None:
    """The installed bundle this process runs from, when installed by install.sh."""
    root = os.environ.get(BUNDLE_ENV)
    if not root:
        return None
    path = Path(root)
    return path if (path / "bin" / "flopsmaxx").exists() else None


def _bin_link() -> Path:
    return Path.home() / ".local" / "bin" / "flopsmaxx"


@contextmanager
def _publication_lock():
    directory = _bin_link().parent
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _display(path: Path) -> str:
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        return str(path)


def _run_management(
    args: list[str], stdout: TextIO, stderr: TextIO, *, env: dict[str, str] | None = None,
) -> int:
    try:
        try:
            stdout.fileno(), stderr.fileno()
        except (AttributeError, OSError, ValueError):
            result = subprocess.run(args, env=env, capture_output=True, text=True)
            stdout.write(result.stdout)
            stderr.write(result.stderr)
            return result.returncode
        stdout.flush()
        stderr.flush()
        return subprocess.run(args, env=env, stdout=stdout, stderr=stderr).returncode
    except OSError as exc:
        _emit(stderr, f"error: could not run {args[0]} ({exc})")
        return EXIT_MODAL_FAILED


def update(*, stdout: TextIO, stderr: TextIO) -> int:
    from flopsmaxx.cli import _version_tuple, flopsmaxx_version

    root = bundle_root()
    if root is not None:
        env = dict(os.environ, FLOPSMAXX_UPDATE_FROM=flopsmaxx_version())
        return _run_management(["bash", str(root / "share" / "install.sh")], stdout, stderr, env=env)

    repo = f"https://github.com/{REPO}"
    try:
        try:
            with urllib.request.urlopen(f"{repo}/releases/latest/download/VERSION", timeout=30) as response:
                marker = response.read().decode("ascii")
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code not in (401, 403, 404):
                raise
            marker = subprocess.run(
                ["gh", "release", "download", "-R", REPO, "-p", "VERSION", "-O", "-"],
                check=True, capture_output=True, text=True, timeout=30,
            ).stdout
        latest = marker.strip().removeprefix("v")
        if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", latest) is None:
            raise ValueError("the published release VERSION is invalid")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        _emit(stderr, f"error: could not check for a flopsmaxx update ({exc})")
        return EXIT_MODAL_FAILED
    try:
        with _publication_lock():
            installed = StringIO()
            result = _run_management(["uv", "tool", "list"], installed, stderr)
            if result != EXIT_OK:
                return result
            for line in installed.getvalue().splitlines():
                name, _, version = line.partition(" ")
                if name == "flopsmaxx":
                    current = version.strip().removeprefix("v")
                    if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", current) is None:
                        _emit(stderr, "error: could not compare the installed flopsmaxx version")
                        return EXIT_MODAL_FAILED
                    break
            else:
                _emit(stderr, "error: the flopsmaxx uv tool is no longer installed")
                return EXIT_MODAL_FAILED
            target_version, installed_version = _version_tuple(latest), _version_tuple(current)
            if target_version <= installed_version:
                if target_version < installed_version:
                    _emit(stdout, f"flopsmaxx {current} is newer than the latest published release ({latest}).")
                else:
                    _emit(stdout, f"flopsmaxx {current} is the newest version.")
                return EXIT_OK
            result = _run_management(["uv", "tool", "install", f"git+{repo}@v{latest}"], stdout, stderr)
            if result == EXIT_OK:
                _emit(stdout, f"flopsmaxx {current} -> {latest} ... done")
            return result
    except OSError as exc:
        _emit(stderr, f"error: could not lock the flopsmaxx installation ({exc})")
        return EXIT_MODAL_FAILED


def uninstall(
    purge: bool,
    *,
    stdout: TextIO,
    stderr: TextIO,
    modal_runner: Callable[[list[str]], int],
) -> int:
    volume = FLUX3_KLEIN.volume_name
    if purge and modal_runner(["volume", "delete", volume, "--yes", "--allow-missing"]) != 0:
        _emit(
            stderr,
            f"error: could not delete the Volume {volume} from your Modal workspace\n"
            "Nothing was removed. Check your Modal login (flopsmaxx login), then try again.",
        )
        return EXIT_MODAL_FAILED

    state_dir = home.home_dir()
    shown_state = home.display_home()
    root = bundle_root()
    removed: list[str] = []
    link = _bin_link()
    try:
        with _publication_lock():
            if root is None:
                installed = StringIO()
                result = _run_management(["uv", "tool", "list"], installed, stderr)
                if result != EXIT_OK:
                    return result
                if any(line.startswith("flopsmaxx ") for line in installed.getvalue().splitlines()):
                    result = _run_management(["uv", "tool", "uninstall", "flopsmaxx"], stdout, stderr)
                    if result != EXIT_OK:
                        return result
                    removed.append("flopsmaxx")
            if link.is_symlink() and (
                state_dir.resolve() in link.resolve().parents
                or (_source_checkout() is not None and _same_dir(link.resolve(), _checkout_executable()))
            ):
                link.unlink(missing_ok=True)
                removed.append(_display(link))
            if state_dir.exists() or state_dir.is_symlink():
                shutil.rmtree(state_dir)
    except OSError as exc:
        _emit(stderr, f"error: could not remove flopsmaxx files ({exc})")
        return EXIT_MODAL_FAILED
    removed.append(shown_state)

    lines = [f"Removed {' and '.join(removed)}"]
    lines.append("Left alone: your Modal login (~/.modal.toml)")
    if purge:
        lines.append(
            "Deleted from your Modal workspace: the weights cache\n"
            f"  (Volume {volume})"
        )
    else:
        lines += [
            "Left in your Modal workspace: the weights cache",
            f"  (Volume {volume}). Remove it too with:",
            "  flopsmaxx uninstall --purge",
        ]
    _emit(stdout, "\n".join(lines))
    return EXIT_OK
