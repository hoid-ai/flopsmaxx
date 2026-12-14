"""Checks before any GPU (Modal, Hugging Face) and the direct engine path during a run."""
from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from flopsmaxx import cli, license
from flopsmaxx.server import EngineStoppedError, EngineUnavailableError
from test_cli import (  # noqa: F401 - configured_machine is an autouse fixture
    FakeBackend,
    _free_port,
    configured_machine,
    run_cli,
)

@pytest.fixture(autouse=True)
def screen_version(monkeypatch):
    monkeypatch.setattr(cli, "flopsmaxx_version", lambda: "0.2.0")


class Calls:
    def __init__(self):
        self.order: list[str] = []


def _tracking(calls: Calls, backend: FakeBackend, *, license_error=None, expires_at=0.0):
    def check_auth():
        calls.order.append("modal")
        return FakeBackend.check_auth(backend)

    backend.check_auth = check_auth

    def check_license(model, token):
        calls.order.append(f"license:{token}")
        if license_error is not None:
            raise license_error
        return license.LicenseOk("alice-hf", expires_at=expires_at)

    return dict(backend_factory=lambda: backend, check_license=check_license)


def _run(args=None, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    kwargs.setdefault("install_signal_handlers", False)
    code = run_cli(args or ["--port", str(_free_port())], stdout=out, stderr=err,
                   **kwargs)
    return code, out.getvalue(), err.getvalue()


def test_checks_run_in_order_and_pass_only_the_users_own_credentials():
    calls, backend = Calls(), FakeBackend()
    code, out, err = _run(idle_seconds_override=0, idle_check_interval_s=0,
                          **_tracking(calls, backend, expires_at=2_090_000_000.0))
    assert code == 0, err
    assert calls.order == ["modal", "license:hf_tester"]
    assert backend.license_expires_at == 2_090_000_000.0
    assert backend.hf_token == "hf_tester"
    assert "Hoid" not in out and "relay" not in out


@pytest.mark.parametrize("error", [
    license.NoTokenError("error: no Hugging Face token found"),
    license.TokenRejectedError("error: Hugging Face rejected the token (not valid or expired)"),
    license.LicenseNotAcceptedError('error: FLUX 3 Klein license not accepted by Hugging Face account "a"'),
    license.HuggingFaceUnreachableError("error: could not reach Hugging Face to check the license"),
])
def test_h_screens_exit_6_before_gpu(error):
    calls, backend = Calls(), FakeBackend()
    code, out, err = _run(**_tracking(calls, backend, license_error=error))
    assert code == 6
    assert out == ""
    assert err == f"{error}\n"
    assert calls.order == ["modal", "license:hf_tester"]
    assert not backend.started


def test_missing_token_reaches_the_check_as_none(monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    calls = Calls()
    code, _, err = _run(**_tracking(calls, FakeBackend(), license_error=license.NoTokenError("x")))
    assert code == 6
    assert calls.order == ["modal", "license:None"]


def test_saved_login_token_is_used(monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    license.save_token("hf_saved")
    calls, backend = Calls(), FakeBackend()
    code, _, _ = _run(idle_seconds_override=0, idle_check_interval_s=0,
                      **_tracking(calls, backend))
    assert code == 0
    assert calls.order[1] == "license:hf_saved"
    assert backend.hf_token == "hf_saved"


def test_offline_license_line_in_banner():
    backend = FakeBackend()
    code, out, _ = _run(
        backend_factory=lambda: backend, idle_seconds_override=0, idle_check_interval_s=0,
        check_license=lambda m, t: license.LicenseOk("alice-hf", offline_age_s=3 * 3600),
    )
    assert code == 0
    assert (
        "FLUX 3 Klein license: ok (checked 3h ago; Hugging Face\n  unreachable now)\n" in out
    )


def _run_until_ready_then(action, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    stop = threading.Event()
    port = _free_port()

    def driver():
        deadline = time.monotonic() + 5
        while "status: READY" not in out.getvalue() and time.monotonic() < deadline:
            time.sleep(0.01)
        try:
            action(stop, port)
        finally:
            stop.set()

    thread = threading.Thread(target=driver, daemon=True)
    thread.start()
    code = run_cli(["--port", str(port)], stdout=out, stderr=err,
                   stop_event=stop, idle_check_interval_s=0.01, install_signal_handlers=False,
                   **kwargs)
    thread.join(timeout=2)
    return code, out.getvalue(), err.getvalue()


def _post(port, route, body):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{route}", data=body)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, dict(response.headers.items()), response.read()
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, dict(exc.headers.items()), exc.read()


def test_requests_go_straight_to_the_engine():
    backend = FakeBackend()
    results = []

    def action(stop, port):
        results.append(_post(port, "/generate", b'{"prompt":"a red fox","seed":7}'))

    code, _, err = _run_until_ready_then(action, backend_factory=lambda: backend)
    assert code == 0, err
    assert results[0][0] == 200
    assert backend.generated == [("a red fox", 7)]


@pytest.mark.parametrize("route", ["/generate", "/v1/images/generations"])
def test_engine_out_of_reach_answers_503_and_the_run_continues(route):
    class Unreachable(FakeBackend):
        def generate(self, prompt, seed=None):
            raise EngineUnavailableError("could not reach the engine through Modal (timed out)")

    backend = Unreachable()
    results = []

    def action(stop, port):
        results.append(_post(port, route, b'{"prompt":"x"}'))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
            results.append(json.load(response))

    code, _, err = _run_until_ready_then(action, backend_factory=lambda: backend)
    assert code == 0, err
    status, headers, body = results[0]
    assert status == 503
    assert headers["Retry-After"] == "5"
    assert json.loads(body) == {"error": "engine unavailable",
                                "detail": "could not reach the engine through Modal (timed out)"}
    assert results[1]["status"] == "ready"
    assert backend.stop_calls == 1


def test_a_prompt_that_is_not_valid_unicode_never_reaches_the_engine():
    backend = FakeBackend()
    results = []

    def action(stop, port):
        results.append(_post(port, "/generate", b'{"prompt":"\\ud800"}'))

    code, _, err = _run_until_ready_then(action, backend_factory=lambda: backend)
    assert code == 0, err
    assert results[0][0] == 400
    assert json.loads(results[0][2]) == {"error": "prompt must be valid Unicode"}
    assert backend.generated == []


def test_engine_stopping_on_its_own_after_ready_exits_5():
    class StopsLater(FakeBackend):
        def start(self, *args, **kwargs):
            super().start(*args, **kwargs)
            self.report_stopped = kwargs["on_engine_stopped"]

    backend = StopsLater()

    def action(stop, port):
        backend.report_stopped("engine stopped: idle")  # before the driver sets stop

    code, out, err = _run_until_ready_then(action, backend_factory=lambda: backend)
    assert code == 5
    assert "error: engine stopped unexpectedly (engine stopped: idle)" in err
    assert "status: stopped" not in out
    assert backend.stop_calls == 1


def test_engine_gone_at_ctrl_c_exits_5():
    class Gone(FakeBackend):
        def check_running(self):
            self.status_checks += 1
            raise EngineStoppedError("container stopped: preempted")

    backend = Gone()
    code, _, err = _run_until_ready_then(lambda stop, port: None, backend_factory=lambda: backend)
    assert code == 5
    assert backend.status_checks == 1
    assert "container stopped: preempted" in err


def test_worker_failure_before_ready_survives_queued_startup_events():
    port = _free_port()
    reason = "worker exited after queuing readiness"

    class StoppedDuringStartup(FakeBackend):
        def start(self, *args, **kwargs):
            super().start(*args, **kwargs)
            kwargs["on_engine_stopped"](reason)
            kwargs["on_gpu_wait"](30.0)
            kwargs["on_phase"]("late progress")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                self.health_after_progress = json.load(response)

    backend = StoppedDuringStartup()
    code, out, err = _run(
        ["--port", str(port)], backend_factory=lambda: backend,
    )
    assert backend.health_after_progress == {"status": "error", "error": reason}
    assert code == 5
    assert reason in err
    assert "late progress" not in out
    assert "status: READY" not in out
    assert backend.stop_calls == 1


def test_pass_expiring_before_the_gpu_request_does_not_request_a_gpu(monkeypatch):
    backend = FakeBackend()
    now = [1000.0]

    def check_license(*_):
        now[0] = 1001.1
        return license.LicenseOk("test-account", 86_399, 1001)

    monkeypatch.setattr(cli.time, "time", lambda: now[0])
    code, out, err = _run(backend_factory=lambda: backend, check_license=check_license)
    assert code == 6
    assert "error: could not reach Hugging Face to check the license" in err
    assert "requesting GPU" not in out
    assert not backend.started
