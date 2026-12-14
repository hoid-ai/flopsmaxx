"""Tests for flopsmaxx CLI screens, status lines, failure cases, and exit codes."""
from __future__ import annotations

import io
import os
import socket
import threading
import time
from importlib.metadata import version
from typing import Callable

import pytest

from flopsmaxx import cli, license
from flopsmaxx.cli import run_cli as _run_cli
from flopsmaxx.models import ModelSpec
from flopsmaxx.remote import EngineStartError, GpuTimeoutError, ModalAuthError
from flopsmaxx.server import EngineStoppedError

FAKE_PNG = b"\x89PNG\r\n\x1a\nfake-png-bytes"


@pytest.fixture(autouse=True)
def configured_machine(tmp_path, monkeypatch):
    """A machine where a Hugging Face token is set."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_tester")


def run_cli(argv, **kwargs):
    """run_cli with the Hugging Face check faked unless a test overrides it."""
    kwargs.setdefault("check_license", lambda model, token: license.LicenseOk("alice-hf"))
    return _run_cli(argv, **kwargs)


class FakeBackend:
    def __init__(
        self,
        *,
        workspace: str = "alice",
        auth_error: bool = False,
        gpu_timeout: bool = False,
        start_error: str | None = None,
        crash_on_generate: str | None = None,
        phases: tuple[str, ...] = ("loading weights", "warming up"),
        wait_before_ready_s: float = 0.0,
        emit_gpu_wait: bool = False,
        stop_error: str | None = None,
        lost_worker: bool = False,
    ) -> None:
        self.workspace = workspace
        self.auth_error = auth_error
        self.gpu_timeout = gpu_timeout
        self.start_error = start_error
        self.crash_on_generate = crash_on_generate
        self.phases = phases
        self.wait_before_ready_s = wait_before_ready_s
        self.emit_gpu_wait = emit_gpu_wait
        self.auth_checked = False
        self.started = False
        self.stopped = False
        self.stop_error = stop_error
        self.lost_worker = lost_worker
        self.stop_calls = 0
        self.status_checks = 0
        self.generated: list[tuple[str, int | None]] = []
        self.license_expires_at: float | None = None
        self.hf_token: str | None = None
        self.model: ModelSpec | None = None
        self.on_engine_stopped: Callable[[str], None] | None = None

    def check_auth(self) -> str:
        self.auth_checked = True
        if self.auth_error:
            raise ModalAuthError("no Modal login found on this machine")
        return self.workspace

    def start(
        self,
        model: ModelSpec,
        idle_minutes: int,
        on_phase: Callable[[str], None],
        on_gpu_wait: Callable[[float], None],
        stop_event: threading.Event,
        license_expires_at: float,
        hf_token: str,
        on_engine_stopped: Callable[[str], None],
        gpu_timeout_s: float = 600.0,
        gpu_progress_interval_s: float = 30.0,
    ) -> None:
        self.started = True
        self.model = model
        self.license_expires_at = license_expires_at
        self.hf_token = hf_token
        self.on_engine_stopped = on_engine_stopped
        on_gpu_wait(0.0)
        if self.emit_gpu_wait:
            on_gpu_wait(30.0)
        if self.gpu_timeout:
            raise GpuTimeoutError("fixture allocation timed out")
        if self.start_error is not None:
            raise EngineStartError(self.start_error)
        for phase in self.phases:
            if stop_event.is_set():
                return
            on_phase(phase)
            if self.wait_before_ready_s > 0:
                time.sleep(self.wait_before_ready_s)

    def generate(self, prompt: str, seed: int | None = None) -> bytes:
        if self.crash_on_generate is not None:
            # The container died: Modal ends the startup call and the request with it.
            self.on_engine_stopped(self.crash_on_generate)
            raise EngineStoppedError(self.crash_on_generate)
        self.generated.append((prompt, seed))
        return FAKE_PNG

    def check_running(self) -> bool:
        self.status_checks += 1
        if self.lost_worker:
            raise EngineStoppedError("container stopped: out of credits")
        return True

    def stop(self) -> None:
        self.stop_calls += 1
        if self.stop_error is not None:
            raise RuntimeError(self.stop_error)
        self.stopped = True


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


HELP_SCREEN = (
    "Usage: flopsmaxx [--resolution 1k|4k] [--ngpus 1|2] [--port 8000] [--idle-minutes 15]\n"
    "\n"
    "Starts FLUX 3 Klein on B300 GPUs in your own Modal workspace and\n"
    "serves it at http://127.0.0.1:8000.\n"
    "\n"
    "  --resolution 1k|4k   image size: 1k is 1024x1024 (default), 4k is 3840x2160\n"
    "  --ngpus 1|2          number of B300 GPUs (default 2)\n"
    "\n"
    "Other commands:\n"
    "  flopsmaxx login       set up Modal and Hugging Face\n"
    "  flopsmaxx update      install the newest flopsmaxx\n"
    "  flopsmaxx uninstall   remove flopsmaxx from this machine\n"
)


def test_help_screen() -> None:
    for args in (["--help"], ["-h"]):
        out, err = io.StringIO(), io.StringIO()
        backend = FakeBackend()
        code = run_cli(args, backend_factory=lambda: backend, stdout=out, stderr=err)
        assert code == 0
        assert err.getvalue() == ""
        assert out.getvalue() == HELP_SCREEN
        assert not backend.auth_checked
        assert not backend.started


def test_positional_argument_is_rejected() -> None:
    out, err = io.StringIO(), io.StringIO()
    backend = FakeBackend()
    code = run_cli(["flux"], backend_factory=lambda: backend, stdout=out, stderr=err)
    assert code == 2
    assert out.getvalue() == ""
    assert err.getvalue() == "error: unexpected argument flux\nRun: flopsmaxx --help\n"
    assert not backend.auth_checked
    assert not backend.started


def test_screen_d_no_modal_login() -> None:
    out, err = io.StringIO(), io.StringIO()
    backend = FakeBackend(auth_error=True)
    port = _free_port()
    code = run_cli(
        ["--port", str(port)],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
        install_signal_handlers=False,
    )
    assert code == 3
    assert out.getvalue() == ""
    assert err.getvalue() == (
        "error: no Modal login found on this machine\n"
        "Fix (one time, opens your browser): flopsmaxx login\n"
        "No account yet? Create one free at https://modal.com\n"
        "Headless? Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET.\n"
    )
    assert not backend.started


def test_port_in_use_exits_2_before_starting_gpu() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = blocker.getsockname()[1]

        out, err = io.StringIO(), io.StringIO()
        backend = FakeBackend()
        code = run_cli(
            ["--port", str(busy_port)],
            backend_factory=lambda: backend,
            stdout=out,
            stderr=err,
            install_signal_handlers=False,
        )
        assert code == 2
        assert not backend.auth_checked
        assert not backend.started
        assert f"error: port {busy_port} is already in use" in err.getvalue()
        assert "--port" in err.getvalue()


def test_permission_denied_binding_port_exits_2_before_modal(monkeypatch) -> None:
    import errno

    def deny_bind(_socket, address):
        assert address == ("127.0.0.1", 80)
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(socket.socket, "bind", deny_bind)
    out, err = io.StringIO(), io.StringIO()
    backend = FakeBackend()
    assert run_cli(
        ["--port", "80"],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
    ) == 2
    assert out.getvalue() == ""
    assert "could not bind to port 80" in err.getvalue()
    assert "flopsmaxx --port 8000" in err.getvalue()
    assert not backend.auth_checked
    assert not backend.started


def test_screen_a_and_e_happy_path_and_stop(monkeypatch) -> None:
    now = 0.0
    monkeypatch.setattr(cli, "monotonic", lambda: now)
    out, err = io.StringIO(), io.StringIO()
    backend = FakeBackend(workspace="alice")
    port = _free_port()
    stop_event = threading.Event()

    def _trigger_stop() -> None:
        nonlocal now
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if "status: READY" in out.getvalue():
                now = 702.0
                stop_event.set()
                return
            time.sleep(0.02)
        stop_event.set()

    stopper = threading.Thread(target=_trigger_stop, daemon=True)
    stopper.start()

    code = run_cli(
        ["--port", str(port)],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
        stop_event=stop_event,
        idle_check_interval_s=0.05,
        install_signal_handlers=False,
    )
    stopper.join(timeout=2)

    assert code == 0
    assert err.getvalue() == ""
    assert backend.started
    assert backend.stopped

    assert out.getvalue().splitlines() == [
        f"flopsmaxx {version('flopsmaxx')} · FLUX 3 Klein · 2x B300 · 1024x1024",
        "Modal login: ok (workspace: alice)",
        "FLUX 3 Klein license: ok (Hugging Face account: alice-hf)",
        "Cost while running: $17.98/hour. Stops on Ctrl-C or after 15 min idle.",
        "",
        "status: not ready (preparing the engine)",
        "status: not ready (requesting GPU)",
        "status: not ready (loading weights)",
        "status: not ready (warming up)",
        f"status: READY http://127.0.0.1:{port}",
        "",
        "Try it:",
        f"  curl -sS -D - -o out.png http://127.0.0.1:{port}/generate " + chr(92),
        f"""       -d '{{"prompt":"{cli.EXAMPLE_PROMPT}"}}'""",
        "status: stopping",
        "status: stopped (ran 11m 42s, about $3.51)",
    ]


def test_idle_timeout_stops_cleanly() -> None:
    out, err = io.StringIO(), io.StringIO()
    backend = FakeBackend(workspace="alice")
    port = _free_port()

    code = run_cli(
        ["--port", str(port)],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
        idle_check_interval_s=0.02,
        idle_seconds_override=0.05,
        install_signal_handlers=False,
    )
    assert code == 0
    assert backend.stopped
    assert "status: stopping\n" in out.getvalue()
    assert "status: stopped (" in out.getvalue()


def test_gpu_timeout_exits_4_with_elapsed_progress() -> None:
    out, err = io.StringIO(), io.StringIO()
    backend = FakeBackend(gpu_timeout=True, emit_gpu_wait=True)
    port = _free_port()

    code = run_cli(
        ["--port", str(port)],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
        install_signal_handlers=False,
    )
    assert code == 4
    assert backend.stopped
    assert "status: not ready (requesting GPU, 30s elapsed)" in out.getvalue()
    assert "error: could not allocate 2x B300 GPUs" in err.getvalue()


def test_engine_start_failure_exits_5() -> None:
    out, err = io.StringIO(), io.StringIO()
    backend = FakeBackend(start_error="CUDA OOM")
    port = _free_port()

    code = run_cli(
        ["--port", str(port)],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
        install_signal_handlers=False,
    )
    assert code == 5
    assert backend.stopped
    assert "error: the engine failed to start" in err.getvalue()
    assert "CUDA OOM" not in err.getvalue()
    assert "https://modal.com/settings/billing" in err.getvalue()


def test_mid_session_engine_stop_exits_5() -> None:
    import urllib.error
    import urllib.request

    out, err = io.StringIO(), io.StringIO()
    backend = FakeBackend(crash_on_generate="container stopped: out of credits")
    port = _free_port()
    stop_event = threading.Event()
    http_status: list[int] = []

    def _caller() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if "status: READY" in out.getvalue():
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/generate",
                    data=b'{"prompt":"test"}',
                    headers={"Content-Type": "application/json"},
                )
                try:
                    urllib.request.urlopen(req, timeout=5)
                except urllib.error.HTTPError as exc:
                    http_status.append(exc.code)
                return
            time.sleep(0.02)
        stop_event.set()

    t = threading.Thread(target=_caller, daemon=True)
    t.start()

    code = run_cli(
        ["--port", str(port)],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
        stop_event=stop_event,
        idle_check_interval_s=0.05,
        install_signal_handlers=False,
    )
    t.join(timeout=2)

    assert http_status == [503]
    assert code == 5
    assert backend.stopped
    assert "error: engine stopped unexpectedly" in err.getvalue()
    assert "https://modal.com/settings/billing" in err.getvalue()

def test_invalid_cli_options_never_check_modal() -> None:
    for args in (
        ["flux"],
        ["--port"],
        ["--port=8000"],
        ["--port", "0"],
        ["--port", "65536"],
        ["--port", "\uff18\uff10\uff10\uff10"],
        ["--help", "--port", "8000"],
        ["--port", "8000", "--port", "8001"],
        ["--idle-minutes", "1", "--idle-minutes", "60"],
        ["--idle-minutes", "56"],
        ["--idle-minutes", "60"],
        ["--idle-minutes", "61"],
        ["--resolution"],
        ["--resolution=4k"],
        ["--resolution", "2k"],
        ["--resolution", "8k"],
        ["--resolution", "4K"],
        ["--resolution", "3840x2160"],
        ["--resolution", "1k", "--resolution", "4k"],
        ["--ngpus"],
        ["--ngpus=2"],
        ["--ngpus", "0"],
        ["--ngpus", "3"],
        ["--ngpus", "4"],
        ["--ngpus", "02"],
        ["--ngpus", "two"],
        ["--ngpus", "\uff12"],
        ["--ngpus", "1", "--ngpus", "2"],
        ["--help", "--resolution", "4k"],
    ):
        backend = FakeBackend()
        assert run_cli(args, backend_factory=lambda: backend, stderr=io.StringIO()) == 2
        assert not backend.auth_checked
        assert not backend.started


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--resolution", "2k"], "error: --resolution must be 1k or 4k"),
        (["--resolution"], "error: --resolution must be 1k or 4k"),
        (["--ngpus", "4"], "error: --ngpus must be 1 or 2"),
        (["--ngpus"], "error: --ngpus must be 1 or 2"),
        (["--ngpus", "2", "--ngpus", "2"], "error: --ngpus can only be specified once"),
    ],
)
def test_unsupported_resolution_or_gpu_count_names_the_allowed_values(args, message) -> None:
    out, err = io.StringIO(), io.StringIO()
    backend = FakeBackend()
    code = run_cli(args, backend_factory=lambda: backend, stdout=out, stderr=err)
    assert code == 2
    assert out.getvalue() == ""
    assert err.getvalue() == f"{message}\nRun: flopsmaxx --help\n"
    assert not backend.auth_checked
    assert not backend.started


@pytest.mark.parametrize(
    ("flags", "resolution", "ngpus", "size", "hourly"),
    [
        ([], "1k", 2, "1024x1024", "17.98"),
        (["--resolution", "1k"], "1k", 2, "1024x1024", "17.98"),
        (["--ngpus", "2"], "1k", 2, "1024x1024", "17.98"),
        (["--ngpus", "1"], "1k", 1, "1024x1024", "8.99"),
        (["--resolution", "4k"], "4k", 2, "3840x2160", "17.98"),
        (["--ngpus", "1", "--resolution", "4k"], "4k", 1, "3840x2160", "8.99"),
    ],
)
def test_resolution_and_gpu_count_select_the_configuration(flags, resolution, ngpus, size, hourly) -> None:
    out, err = io.StringIO(), io.StringIO()
    backend = FakeBackend()
    port = _free_port()
    code = run_cli(
        [*flags, "--port", str(port)],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
        idle_seconds_override=0.05,
        idle_check_interval_s=0.01,
        install_signal_handlers=False,
    )
    assert code == 0, err.getvalue()
    assert backend.model is not None
    assert (backend.model.resolution, backend.model.ngpus) == (resolution, ngpus)
    assert backend.model.size_str == size
    assert f"· FLUX 3 Klein · {ngpus}x B300 · {size}\n" in out.getvalue()
    assert f"Cost while running: ${hourly}/hour." in out.getvalue()


def test_busy_port_hint_keeps_the_chosen_configuration() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        err = io.StringIO()
        backend = FakeBackend()
        code = run_cli(
            ["--resolution", "4k", "--ngpus", "1", "--port", str(port)],
            backend_factory=lambda: backend,
            stdout=io.StringIO(),
            stderr=err,
        )
    assert code == 2
    assert f"  flopsmaxx --resolution 4k --ngpus 1 --port {port + 1}" in err.getvalue()
    assert not backend.auth_checked


def test_gpu_cost_excludes_allocation_wait(monkeypatch) -> None:
    now = 0.0
    monkeypatch.setattr(cli, "monotonic", lambda: now)

    class TimedBackend(FakeBackend):
        def start(self, *args, **kwargs):
            nonlocal now
            now = 540.0
            super().start(*args, **kwargs)

        def stop(self):
            nonlocal now
            super().stop()
            now = 550.0

    out = io.StringIO()
    assert run_cli(
        ["--port", str(_free_port())],
        backend_factory=TimedBackend,
        stdout=out,
        idle_seconds_override=0,
        idle_check_interval_s=0,
        install_signal_handlers=False,
    ) == 0
    assert out.getvalue().splitlines()[-1] == "status: stopped (ran 9m 10s, about $0.05)"


def test_idle_shutdown_skips_worker_probe_even_if_worker_is_gone() -> None:
    backend = FakeBackend(lost_worker=True)
    out, err = io.StringIO(), io.StringIO()
    assert run_cli(
        ["--port", str(_free_port())],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
        idle_seconds_override=0,
        idle_check_interval_s=0,
        install_signal_handlers=False,
    ) == 0
    assert backend.status_checks == 0
    assert backend.stop_calls == 1
    assert "status: stopped" in out.getvalue()
    assert err.getvalue() == ""


def test_unconfirmed_shutdown_exits_5() -> None:
    backend = FakeBackend(stop_error="RPC failed")
    out, err = io.StringIO(), io.StringIO()
    assert run_cli(
        ["--port", str(_free_port())],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
        idle_seconds_override=0,
        idle_check_interval_s=0,
        install_signal_handlers=False,
    ) == 5
    assert backend.stop_calls == 1
    assert "status: stopped" not in out.getvalue()
    assert "shutdown could not be confirmed" in err.getvalue()
    assert "https://modal.com/apps" in err.getvalue()


def test_health_never_probes_but_ready_interrupt_checks_worker_once() -> None:
    import json
    from urllib.request import urlopen

    for lost_worker, expected_code in ((True, 5), (False, 0)):
        port = _free_port()
        stop_event = threading.Event()
        err = io.StringIO()

        class SlowBackend(FakeBackend):
            def check_running(self) -> bool:
                stop_event.wait(timeout=2)
                super().check_running()
                return False

        class StopAfterHealth(io.StringIO):
            def write(self, text: str) -> int:
                if text.startswith("status: READY"):
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                        assert json.load(response)["status"] == "ready"
                    stop_event.set()
                return super().write(text)

        backend = SlowBackend(lost_worker=lost_worker)
        out = StopAfterHealth()
        assert run_cli(
            ["--port", str(port)],
            backend_factory=lambda: backend,
            stdout=out,
            stderr=err,
            stop_event=stop_event,
            install_signal_handlers=False,
        ) == expected_code
        assert backend.status_checks == 1
        assert backend.stop_calls == 1
        assert ("status: stopped" in out.getvalue()) == (expected_code == 0)
        if lost_worker:
            assert "engine stopped unexpectedly" in err.getvalue()
            assert "https://modal.com/settings/billing" in err.getvalue()
        else:
            assert err.getvalue() == ""



@pytest.mark.parametrize("fail_on_flush", [False, True])
def test_broken_stopping_output_still_releases_resources(fail_on_flush):
    import signal

    class BrokenOutput(io.StringIO):
        def write(self, text):
            if text == "status: stopping\n" and not fail_on_flush:
                raise BrokenPipeError
            return super().write(text)

        def flush(self):
            if fail_on_flush and self.getvalue().endswith("status: stopping\n"):
                raise BrokenPipeError
            return super().flush()

    port = _free_port()
    original_handlers = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    backend = FakeBackend()
    with pytest.raises(BrokenPipeError):
        run_cli(
            ["--port", str(port)],
            backend_factory=lambda: backend,
            stdout=BrokenOutput(),
            idle_seconds_override=0,
            idle_check_interval_s=0,
        )
    assert backend.started
    assert backend.stop_calls == 1
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == original_handlers
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", port))


def test_http_serves_during_auth_and_ctrl_c_stops_before_gpu_start() -> None:
    import json
    import signal
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)
    out, err = io.StringIO(), io.StringIO()

    class InterruptDuringAuth(FakeBackend):
        def check_auth(self) -> str:
            self.auth_checked = True
            with urlopen(f"{base_url}/health", timeout=1) as response:
                assert json.load(response) == {
                    "status": "starting", "phase": "authenticating with Modal"
                }
            for path in ("/generate", "/v1/images/generations"):
                request = Request(f"{base_url}{path}", data=b'{"prompt":"test"}')
                with pytest.raises(HTTPError) as raised:
                    urlopen(request, timeout=1)
                with raised.value as response:
                    assert response.code == 503
                    assert response.headers["Retry-After"] == "5"
                    assert json.load(response) == {
                        "error": "not ready", "phase": "authenticating with Modal"
                    }
            signal.raise_signal(signal.SIGINT)
            pytest.fail("Ctrl-C did not interrupt authentication")

    backend = InterruptDuringAuth()
    assert run_cli(
        ["--port", str(port)],
        backend_factory=lambda: backend,
        stdout=out,
        stderr=err,
    ) == 0
    assert backend.auth_checked
    assert not backend.started
    assert backend.stop_calls == 1
    assert err.getvalue() == ""
    stopping, stopped = out.getvalue().splitlines()
    assert stopping == "status: stopping"
    assert stopped.startswith("status: stopped (ran ")
    assert stopped.endswith("about $0.00)")
    assert signal.getsignal(signal.SIGINT) == old_sigint
    assert signal.getsignal(signal.SIGTERM) == old_sigterm



def test_http_phase_switches_to_engine_preparation_after_auth() -> None:
    import json
    from urllib.request import urlopen

    port = _free_port()

    class InspectStartup(FakeBackend):
        def start(self, *args, **kwargs):
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                assert json.load(response) == {"status": "starting", "phase": "preparing the engine"}
            super().start(*args, **kwargs)

    backend = InspectStartup()
    assert run_cli(
        ["--port", str(port)],
        backend_factory=lambda: backend,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        idle_seconds_override=0,
        idle_check_interval_s=0,
        install_signal_handlers=False,
    ) == 0
    assert backend.auth_checked
    assert backend.started



def test_local_cli_screens_work_with_malformed_modal_config(tmp_path):
    import os
    import subprocess
    import sys

    config = tmp_path / "modal.toml"
    config.write_text("[unclosed")
    env = {**os.environ, "MODAL_CONFIG_PATH": str(config)}
    env.pop("MODAL_IS_REMOTE", None)
    for args, rc, message in (
        (["--help"], 0, "Usage: flopsmaxx"),
        (["unknown"], 2, "error: unexpected argument unknown"),
        (["--port", "0"], 2, "must be an integer between 1 and 65535"),
        (["--port", str(_free_port())], 5, "error: could not contact Modal"),
    ):
        result = subprocess.run(
            [sys.executable, "-m", "flopsmaxx.cli", *args],
            env=env, capture_output=True, text=True, timeout=5,
        )
        assert result.returncode == rc, result.stderr
        assert message in (result.stdout + result.stderr)
        assert "Traceback" not in result.stderr


@pytest.mark.parametrize(("timing", "line"), [
    ("gen;dur=2106.984, png;dur=22.177, engine;dur=4575.1", "image: gen 2107 ms, png 22 ms, engine 4575 ms"),
    ("gen;dur=12.5, png;dur=3.0, engine;dur=40.2", "image: gen 13 ms, png 3 ms, engine 40 ms"),
    ("engine;dur=812.4", "image: engine 812 ms"),
    ("gen;desc=x, other;dur=5, png;dur=oops", None),
    ("", None),
])
def test_image_line_from_server_timing(timing, line) -> None:
    assert cli.format_image_line(timing) == line


def test_example_prompt_is_long_and_fits_a_single_quoted_shell_argument() -> None:
    import json
    words = cli.EXAMPLE_PROMPT.split()
    assert 60 <= len(words) <= 120
    assert not set(cli.EXAMPLE_PROMPT) & set("'\"\\$`!")
    assert json.loads(json.dumps({"prompt": cli.EXAMPLE_PROMPT}))["prompt"] == cli.EXAMPLE_PROMPT
