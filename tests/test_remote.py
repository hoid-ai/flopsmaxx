"""Modal lifecycle tests with the SDK's app, image and Sandbox boundaries substituted.

The engine's HTTP server is a CPU stand-in on a loopback port (fake_engine.py).
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import modal
import pytest
from grpclib.exceptions import StreamTerminatedError
from modal import runner
from modal.exception import ConflictError, ImageBuildError, PermissionDeniedError
from modal.sandbox._common import task_id_from_response
from modal_proto import api_pb2

from conftest import TEST_DOCKERFILE, elf_bytes
from fake_engine import EngineServer, png, png_size
from flopsmaxx import engine as engine_files
from flopsmaxx import license, remote, server
from flopsmaxx.models import model_for
from flopsmaxx.server import EngineStoppedError, EngineUnavailableError, InvalidGenerationRequest

LICENSE_EXPIRES_AT = 2090000000.0
TRANSFER_URL = "https://transfer.invalid/blob?signature=secret"
STARTUP_LINES = ("phase: loading weights", "phase: warming up", "ready")


def _start(backend, stop_event=None, idle=15, on_phase=None, engine_stopped=None,
           license_expires_at=LICENSE_EXPIRES_AT, model=None, on_gpu_wait=None, **kwargs):
    backend.start(
        model or model_for("1k", 2), idle,
        on_phase or (lambda _: None),
        on_gpu_wait or (lambda _: None),
        stop_event if stop_event is not None else threading.Event(),
        license_expires_at=license_expires_at,
        hf_token="hf_tester",
        on_engine_stopped=(engine_stopped.append if engine_stopped is not None else lambda _: None),
        **kwargs,
    )


def build_sdk(monkeypatch):
    """Replace the Modal SDK calls the backend makes; return the switches and records."""
    events = []
    worker = SimpleNamespace(
        lines=list(STARTUP_LINES), create_error=None, hold_create=False, scheduling=None,
        stream_error=None, after_ready=None, after_ready_error=None, release=threading.Event(),
        hold_entry=False, entry_error=None, build_seconds=0, build_error=None, image_error=None,
        stop_error=None, disconnect_delay=0, hold_disconnect=False, retry_disconnect=False,
        fail_first_disconnect=False, cleanup_delay=0,
        terminate_error=None, hold_terminate=False, terminate_seconds=0, tunnel_url=None,
    )
    entering = threading.Event()  # the Modal app is starting
    entered = threading.Event()  # the Sandbox was requested
    created = threading.Event()  # the Sandbox exists
    disconnect_started = threading.Event()
    cleanup_done = threading.Event()
    sandbox_args: list = []
    sandbox_options: dict = {}
    secret_values: dict = {}
    image_context: dict = {}
    stdin_writes: list = []
    volume_request: list = []
    volume = SimpleNamespace(object_id="vo-fixture")
    secret = object()
    engine = EngineServer(token="not set yet")

    async def stdout():
        if worker.stream_error is not None:
            raise worker.stream_error
        for line in worker.lines:
            if line is None:
                await asyncio.sleep(5)
                return
            yield line + "\n"
        if "ready" not in worker.lines:
            return
        if worker.after_ready is None:
            # The engine's output stays open while it serves.
            await asyncio.Future()
        while not worker.release.is_set():
            await asyncio.sleep(0.01)
        for line in worker.after_ready:
            yield line + "\n"
        if worker.after_ready_error is not None:
            raise worker.after_ready_error

    async def stderr():
        yield "a line the client ignores\n"
        await asyncio.Future()

    async def drain():
        pass

    async def tunnels(*, timeout):
        return {8080: SimpleNamespace(url=worker.tunnel_url or engine.url)}

    async def terminate(*, wait=False):
        assert wait is True
        events.append("terminate")
        while worker.hold_terminate:
            await asyncio.sleep(0.01)
        await asyncio.sleep(worker.terminate_seconds)
        if worker.terminate_error is not None:
            raise worker.terminate_error
        events.append("terminated")
        return 0

    async def allocate(_request):
        if worker.create_error is not None:
            raise worker.create_error
        created.set()
        return SimpleNamespace(sandbox_id="sb-fixture")

    async def get_task_id(request):
        if worker.scheduling == "conflict":
            raise ConflictError("scheduling conflict")
        if worker.scheduling == "finished":
            return api_pb2.SandboxGetTaskIdResponse(task_result=api_pb2.GenericResult(exception="early exit"))
        return api_pb2.SandboxGetTaskIdResponse(task_id="ta-fixture")

    async def terminate_pending(request):
        assert request.sandbox_id == "sb-fixture"
        events.append("terminate pending")
        if worker.terminate_error is not None:
            raise worker.terminate_error

    async def create(*args, **options):
        sandbox_args[:] = args
        sandbox_options.update(options)
        entered.set()
        allocation = await client._stub.SandboxCreate(SimpleNamespace())
        if worker.hold_create:
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                try:
                    await asyncio.shield(client._stub.SandboxTerminate(allocation))
                except Exception:
                    pass
                raise
        response = await client._stub.SandboxGetTaskId(allocation)
        task_id_from_response(response, raise_if_task_complete=True, deadline=None)
        return SimpleNamespace(
            stdin=SimpleNamespace(write=stdin_writes.append, drain=SimpleNamespace(aio=drain)),
            stdout=stdout(), stderr=stderr(),
            tunnels=SimpleNamespace(aio=tunnels), terminate=SimpleNamespace(aio=terminate),
        )

    async def disconnect(_request, *, retry=None, timeout=None):
        events.append("disconnect")
        disconnect_started.set()
        if worker.fail_first_disconnect and events.count("disconnect") == 1:
            raise RuntimeError("first disconnect failed")
        if worker.hold_disconnect:
            await asyncio.Future()
        if worker.disconnect_delay:
            await asyncio.sleep(worker.disconnect_delay)
        if worker.stop_error is not None:
            raise worker.stop_error

    client = SimpleNamespace(_stub=SimpleNamespace(
        AppClientDisconnect=disconnect, SandboxCreate=allocate, SandboxGetTaskId=get_task_id,
        SandboxTerminate=terminate_pending,
    ))

    @asynccontextmanager
    async def run(*, client):
        events.append(("run", client))
        try:
            entering.set()
            if worker.hold_entry:
                await asyncio.Future()
            if worker.entry_error is not None:
                raise worker.entry_error
            yield
        finally:
            try:
                await runner._status_based_disconnect(client, "ap-fixture")
            except (asyncio.CancelledError, Exception) as exc:
                if worker.retry_disconnect:
                    await runner._status_based_disconnect(client, "ap-fixture", exc)
                raise
            if worker.cleanup_delay:
                await asyncio.sleep(worker.cleanup_delay)
            cleanup_done.set()

    app = SimpleNamespace(run=SimpleNamespace(aio=run))

    async def build(target):
        assert target is app
        events.append("build")
        await asyncio.sleep(worker.build_seconds)
        if worker.build_error is not None:
            raise worker.build_error

    image = SimpleNamespace(build=SimpleNamespace(aio=build))

    def from_dockerfile(path, *, context_dir):
        if worker.image_error is not None:
            raise worker.image_error
        root = Path(context_dir)
        assert Path(path) == root / "Dockerfile"
        image_context["dir"] = root
        image_context["files"] = {
            str(entry.relative_to(root)): entry.read_bytes() for entry in root.rglob("*") if entry.is_file()
        }
        image_context["engine_mode"] = (root / "flopsmaxx-engine").stat().st_mode & 0o777
        return image

    def workspace(*, client):
        events.append(("workspace", client))
        handle = SimpleNamespace(name=None)

        def hydrate():
            handle.name = "actual-workspace"
            events.append("workspace hydrated")

        handle.hydrate = hydrate
        return handle

    def from_name(name, **options):
        volume_request[:] = [name, options]
        return volume

    def from_dict(values):
        secret_values.update(values)
        engine.token = values["FLOPSMAXX_TOKEN"]
        return secret

    monkeypatch.setattr(modal.Client, "from_env", lambda: client)
    monkeypatch.setattr(modal.Workspace, "from_context", workspace)
    monkeypatch.setattr(modal, "App", lambda _: app)
    monkeypatch.setattr(modal.Volume, "from_name", from_name)
    monkeypatch.setattr(modal.Secret, "from_dict", from_dict)
    monkeypatch.setattr(modal.Image, "from_dockerfile", from_dockerfile)
    monkeypatch.setattr(modal.Sandbox, "create", SimpleNamespace(aio=create))
    monkeypatch.setenv("HF_TOKEN", "hf_tester")
    return SimpleNamespace(
        client=client, events=events, worker=worker, engine=engine, app=app, image=image,
        entering=entering, entered=entered, created=created,
        sandbox_args=sandbox_args, sandbox_options=sandbox_options, secret_values=secret_values,
        secret=secret, image_context=image_context, stdin_writes=stdin_writes,
        volume=volume, volume_request=volume_request,
        disconnect_started=disconnect_started, cleanup_done=cleanup_done,
    )


@pytest.fixture
def sdk(monkeypatch, test_engine_files):
    fixture = build_sdk(monkeypatch)
    yield fixture
    fixture.engine.close()


def _wait_for(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


@pytest.mark.parametrize(("resolution", "ngpus", "size", "cpus"), [
    ("1k", 1, "1024x1024", 16),
    ("1k", 2, "1024x1024", 24),
    ("4k", 1, "3840x2160", 16),
    ("4k", 2, "3840x2160", 24),
])
def test_each_configuration_starts_its_own_engine_and_stops_it_once(sdk, resolution, ngpus, size, cpus):
    model = model_for(resolution, ngpus)
    backend = remote.ModalBackend()
    assert backend.check_auth() == "actual-workspace"
    phases, waits = [], []
    try:
        _start(backend, on_phase=phases.append, on_gpu_wait=waits.append, model=model)
        assert phases == ["loading weights", "warming up"]
        assert waits == [0.0]
        assert backend.check_running() is True
        assert sdk.image_context["dir"].is_dir()
    finally:
        backend.stop()
    assert sdk.events == [
        ("workspace", sdk.client), "workspace hydrated", ("run", sdk.client), "build",
        "terminate", "terminated", "disconnect",
    ]
    # The image is built from this configuration's executable and nothing else.
    assert sdk.image_context["files"] == {
        "Dockerfile": TEST_DOCKERFILE.encode(),
        "flopsmaxx-engine": elf_bytes(b"test engine for " + model.engine.file.encode()),
    }
    assert sdk.image_context["engine_mode"] == 0o755
    assert not sdk.image_context["dir"].exists()
    assert sdk.sandbox_args == [
        "/opt/flopsmaxx/flopsmaxx-engine", "--ngpus", str(ngpus), "--size", size,
        "--idle-seconds", str(20 * 60), "--port", "8080",
    ]
    assert sdk.sandbox_options == {
        "app": sdk.app, "image": sdk.image, "gpu": f"B300:{ngpus}", "cpu": cpus, "memory": 32768,
        "volumes": {"/weights": sdk.volume}, "secrets": [sdk.secret], "encrypted_ports": [8080],
        "timeout": 24 * 3600, "idle_timeout": 120, "client": sdk.client,
    }
    assert sdk.volume_request == ["flopsmaxx-flux3-klein", {"create_if_missing": True, "version": 2}]
    token = sdk.secret_values.pop("FLOPSMAXX_TOKEN")
    assert len(token) == 64 and int(token, 16) >= 0
    assert sdk.secret_values == {"HF_TOKEN": "hf_tester", "FLOPSMAXX_LICENSE_EXPIRES_AT": "2090000000.0"}


def test_every_run_makes_a_new_token(sdk):
    tokens = []
    for _ in range(2):
        backend = remote.ModalBackend()
        backend.check_auth()
        _start(backend)
        backend.stop()
        tokens.append(sdk.secret_values["FLOPSMAXX_TOKEN"])
    assert tokens[0] != tokens[1]


@pytest.mark.parametrize("damage", ["changed", "missing", "no_dockerfile"])
def test_engine_file_that_is_not_the_pinned_one_never_reaches_modal(sdk, test_engine_files, damage):
    model = model_for("1k", 2)
    executable = test_engine_files / model.engine.file
    if damage == "changed":
        executable.write_bytes(executable.read_bytes() + b"\0")
        expected = "does not match its checksum"
    elif damage == "missing":
        executable.unlink()
        expected = "is missing"
    else:
        (test_engine_files / "Dockerfile").unlink()
        expected = "Dockerfile is missing"
    backend = remote.ModalBackend()
    backend.check_auth()
    with pytest.raises(engine_files.EngineFileError, match=expected):
        _start(backend, model=model)
    backend.stop()
    assert sdk.image_context == {}
    assert sdk.events == [("workspace", sdk.client), "workspace hydrated"]


@pytest.mark.parametrize(
    ("lines", "error", "reason"),
    [
        (["stopped: idle"], None, "engine stopped: idle"),
        (["stopped: client gone"], None, "engine stopped: client gone"),
        (["error: the GPU reported a fault"], None, "the GPU reported a fault"),
        ([], None, "the engine ended the session"),
        ([], RuntimeError("container stopped: out of credits"), "container stopped: out of credits"),
    ],
)
def test_engine_stopping_after_ready_is_reported_once(sdk, lines, error, reason):
    sdk.worker.after_ready = lines
    sdk.worker.after_ready_error = error
    stopped = []
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend, engine_stopped=stopped)
        assert backend.check_running() is True
        sdk.worker.release.set()
        assert _wait_for(lambda: stopped)
        assert stopped == [reason]
        with pytest.raises(EngineStoppedError, match=reason):
            backend.check_running()
        with pytest.raises(EngineStoppedError, match=reason):
            backend.generate("a lighthouse at dusk", 1)
        assert sdk.engine.calls == []
        # The Sandbox is stopped as soon as the engine ends, not only at exit.
        assert _wait_for(lambda: "terminate" in sdk.events)
        assert "disconnect" not in sdk.events
    finally:
        backend.stop()
    assert sdk.events.count("terminate") == 1
    assert sdk.events.count("disconnect") == 1


@pytest.mark.parametrize("remaining", [-1, 60])
def test_license_is_usable_until_its_actual_expiry_at_submission(sdk, monkeypatch, remaining):
    start = 1_765_000_000
    expires = start + 16 * 60
    clock = SimpleNamespace(time=lambda: expires - remaining if sdk.entering.is_set() else start,
                            monotonic=time.monotonic)
    monkeypatch.setattr(remote, "time", clock)
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        if remaining < 0:
            with pytest.raises(license.HuggingFaceUnreachableError):
                _start(backend, license_expires_at=expires)
            assert not sdk.entered.is_set()
            assert "build" not in sdk.events
        else:
            _start(backend, license_expires_at=expires)
            assert sdk.entered.is_set()
            assert backend.check_running()
    finally:
        backend.stop()


def test_license_expiring_during_build_prevents_gpu_request(sdk, monkeypatch):
    clock = SimpleNamespace(time=lambda: 101 if "build" in sdk.events else 99, monotonic=time.monotonic)
    monkeypatch.setattr(remote, "time", clock)
    backend = remote.ModalBackend()
    backend.check_auth()
    waits = []
    try:
        with pytest.raises(license.HuggingFaceUnreachableError):
            _start(backend, license_expires_at=100, on_gpu_wait=waits.append)
        assert "build" in sdk.events
        assert not waits and not sdk.entered.is_set()
    finally:
        backend.stop()


def test_generate_is_one_request_to_the_users_own_engine_with_this_runs_token(sdk):
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend)
        image = backend.generate("a red fox", 7)
        assert png_size(image) == (1024, 1024)
        assert sdk.engine.calls == [("a red fox", 7)]
        assert sdk.engine.unauthorized == 0
        engine_part, _, round_trip = image.server_timing.rpartition(", ")
        assert engine_part == "gen;dur=12.5, png;dur=3.0"
        assert round_trip.startswith("engine;dur=") and float(round_trip[11:]) > 0
        # Seeds reach the engine as unsigned 64-bit numbers; none means a random one.
        backend.generate("a red fox", -1)
        backend.generate("a red fox", None)
        assert sdk.engine.calls[1:] == [("a red fox", 2**64 - 1), ("a red fox", None)]
    finally:
        backend.stop()


def test_engine_timing_header_cannot_inject_response_headers(sdk):
    sdk.engine.server_timing = "gen;dur=1.5\r\nSet-Cookie: x=1"
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend)
        timing = backend.generate("x", 1).server_timing
        assert "\r" not in timing and "\n" not in timing and ":" not in timing
        assert timing.startswith("gen;dur=1.5")
    finally:
        backend.stop()


def test_a_request_without_this_runs_token_is_refused_by_the_engine(sdk):
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend)
        sdk.engine.token = "0" * 64  # as if another run's client asked
        with pytest.raises(RuntimeError, match=r"image generation failed \(unauthorized\)"):
            backend.generate("x", None)
        assert sdk.engine.calls == [] and sdk.engine.unauthorized == 1
    finally:
        backend.stop()


def test_engine_address_must_be_https_unless_it_is_this_machine(sdk):
    sdk.worker.tunnel_url = "http://engine.modal.host.invalid"
    stopped = []
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        with pytest.raises(remote.EngineStartError):
            _start(backend, engine_stopped=stopped)
        assert stopped == ["the engine failed to start"]
    finally:
        backend.stop()
    assert sdk.events.count("terminate") == 1
    remote._EngineClient("https://engine.modal.host.invalid", "t")  # accepted, not contacted


@pytest.mark.parametrize("failure", ["drop", "short_body"])
def test_generate_reports_an_unreachable_engine_without_asking_twice(sdk, failure):
    sdk.engine.answers = [failure]
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend)
        with pytest.raises(EngineUnavailableError) as caught:
            backend.generate("x", None)
        assert str(caught.value) == "could not reach the engine through Modal"
        assert sdk.engine.calls == [("x", None)]
        assert png_size(backend.generate("next", 5)) == (1024, 1024)
    finally:
        backend.stop()


def test_generate_asks_again_when_an_idle_connection_was_closed(sdk):
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend)
        backend.generate("first", 1)
        sdk.engine.answers = ["drop"]  # the kept connection ends without an answer
        assert png_size(backend.generate("second", 2)) == (1024, 1024)
        assert sdk.engine.calls == [("first", 1), ("second", 2), ("second", 2)]
    finally:
        backend.stop()


@pytest.mark.parametrize(("answer", "error", "message"), [
    ((503, b"<html>"), EngineUnavailableError, r"the engine did not answer \(HTTP 503\)"),
    ((413, {"error": "request too large"}), InvalidGenerationRequest, "the prompt is too long"),
    ((500, {"error": "the GPU reported a fault"}), RuntimeError,
     r"image generation failed \(the GPU reported a fault\)"),
    ((500, b"<html>"), RuntimeError, "image generation failed$"),
    ((400, {"error": "prompt too long", "detail": "812 tokens; the limit is 640"}),
     InvalidGenerationRequest, "prompt too long: 812 tokens; the limit is 640"),
    ((200, png(1024, 1024, 0)[:-12]), RuntimeError, "not the expected image"),
    ((200, b"not a PNG"), RuntimeError, "not the expected image"),
])
def test_generate_passes_engine_answers_on_without_retrying(sdk, answer, error, message):
    sdk.engine.answers = [answer]
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend)
        with pytest.raises(error, match=message):
            backend.generate("x", None)
        assert len(sdk.engine.calls) == 1
        assert backend.check_running() is True
    finally:
        backend.stop()


def test_image_of_another_size_is_not_passed_on(sdk):
    sdk.engine.answers = [(200, png(3840, 2160, 1))]
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend)
        with pytest.raises(RuntimeError, match="not the expected image"):
            backend.generate("x", None)
    finally:
        backend.stop()


def test_prompt_over_the_engines_limit_is_refused_by_the_engine_not_cut(sdk):
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend)
        with pytest.raises(InvalidGenerationRequest, match="prompt too long: 641 tokens; the limit is 640"):
            backend.generate(" ".join(["word"] * 641), None)
        assert png_size(backend.generate(" ".join(["word"] * 640), None)) == (1024, 1024)
    finally:
        backend.stop()


@pytest.mark.parametrize("route", ["/generate", "/v1/images/generations"])
@pytest.mark.parametrize(
    ("answer", "expected_status", "expected_body"),
    [
        ("drop", 503, {"error": "engine unavailable", "detail": "could not reach the engine through Modal"}),
        ((503, b"<html>"), 503,
         {"error": "engine unavailable", "detail": "the engine did not answer (HTTP 503)"}),
        ((500, {"error": f"failed at {TRANSFER_URL}\r\nX-Injected: 1"}), 500, None),
        ((400, {"error": "prompt too long", "detail": "812 tokens; the limit is 640"}), 400, None),
    ],
)
def test_engine_answers_reach_http_with_safe_details(
    sdk, tmp_path, monkeypatch, route, answer, expected_status, expected_body,
):
    from test_cli_checks import _post, _run_until_ready_then

    monkeypatch.setenv("HOME", str(tmp_path))
    sdk.engine.answers = [answer]
    results = []

    def request(_stop, port):
        results.append(_post(port, route, b'{"prompt":"x"}'))

    code, _, err = _run_until_ready_then(
        request, check_license=lambda *_: license.LicenseOk("alice-hf", expires_at=LICENSE_EXPIRES_AT),
    )
    assert code == 0, err
    ((status, headers, body),) = results
    assert status == expected_status
    assert ("Retry-After" in headers) == (expected_status == 503)
    payload = json.loads(body)
    if expected_body is not None:
        assert payload == expected_body
    elif expected_status == 400:
        message = payload["error"]["message"] if route.startswith("/v1") else payload["error"]
        assert message == "prompt too long: 812 tokens; the limit is 640"
    else:
        assert payload == {"error": f"image generation failed (failed at {TRANSFER_URL}X-Injected: 1)"}
        assert "X-Injected" not in headers


@pytest.mark.parametrize("route", ["/generate", "/v1/images/generations"])
def test_engine_timing_reaches_the_caller(sdk, tmp_path, monkeypatch, route):
    from test_cli_checks import _post, _run_until_ready_then

    monkeypatch.setenv("HOME", str(tmp_path))
    results = []

    def request(_stop, port):
        results.append(_post(port, route, b'{"prompt":"x","seed":3}'))

    code, _, err = _run_until_ready_then(
        request, check_license=lambda *_: license.LicenseOk("alice-hf", expires_at=LICENSE_EXPIRES_AT),
    )
    assert code == 0, err
    ((status, headers, _body),) = results
    assert status == 200
    assert headers["Server-Timing"].startswith("gen;dur=12.5, png;dur=3.0, engine;dur=")


@pytest.mark.parametrize("route", ["/generate", "/v1/images/generations"])
@pytest.mark.parametrize("fatal_source", ["deadline", "engine_exit"])
def test_cli_sends_fatal_response_before_disconnecting(sdk, tmp_path, monkeypatch, route, fatal_source):
    from test_cli_checks import _post, _run_until_ready_then

    monkeypatch.setenv("HOME", str(tmp_path))
    sdk.engine.hold.set()
    if fatal_source == "deadline":
        monkeypatch.setattr(remote, "GENERATION_TIMEOUT_S", 0.05)
        reason = "image generation timed out"
    else:
        reason = "the GPU reported a fault"
        sdk.worker.after_ready = [f"error: {reason}"]

        def engine_fails_during_the_request():
            sdk.engine.holding.wait(timeout=5)
            sdk.worker.release.set()

        threading.Thread(target=engine_fails_during_the_request, daemon=True).start()
    sent_after_disconnect = []
    send_json = server._FlopsmaxxRequestHandler._send_json

    def delayed_send(handler, status, body, headers=None):
        if body.get("error") == "engine stopped":
            assert handler.server.state.fatal_event.is_set()
            sent_after_disconnect.append(sdk.disconnect_started.wait(timeout=0.1))
        return send_json(handler, status, body, headers)

    monkeypatch.setattr(server._FlopsmaxxRequestHandler, "_send_json", delayed_send)
    results = []

    def request(_stop, port):
        results.append(_post(port, route, b'{"prompt":"x"}'))

    code, _, err = _run_until_ready_then(
        request, check_license=lambda *_: license.LicenseOk("alice-hf", expires_at=LICENSE_EXPIRES_AT),
    )
    assert code == 5
    assert reason in err
    assert sent_after_disconnect == [False]
    assert sdk.events.count("disconnect") == 1
    assert sdk.events.count("terminate") == 1
    assert sdk.engine.calls == [("x", None)]
    ((status, headers, body),) = results
    assert status == 503
    assert "Retry-After" not in headers
    assert json.loads(body) == {"error": "engine stopped", "detail": reason}


@pytest.mark.parametrize("slow_body", [False, True])
def test_generation_deadline_stops_waiting_and_rejects_later_work(sdk, monkeypatch, slow_body):
    monkeypatch.setattr(remote, "GENERATION_TIMEOUT_S", 0.2)
    if slow_body:
        sdk.engine.answers = ["slow_body"]
    else:
        sdk.engine.hold.set()
    stopped = []
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend, engine_stopped=stopped)
        with pytest.raises(EngineStoppedError, match="image generation timed out"):
            backend.generate("x", None)
        with pytest.raises(EngineStoppedError, match="image generation timed out"):
            backend.generate("queued", None)
        assert sdk.engine.calls == [("x", None)]
        assert stopped == ["image generation timed out"]
    finally:
        backend.stop()


def test_generate_after_stop_reports_a_stopped_engine(sdk):
    backend = remote.ModalBackend()
    backend.check_auth()
    _start(backend)
    backend.stop()
    with pytest.raises(EngineStoppedError, match="not running"):
        backend.generate("x", None)
    assert sdk.engine.calls == []


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        ("create", remote.GpuTimeoutError),
        ("build", remote.EngineStartError),
    ],
)
def test_startup_error_preserves_teardown_owner(sdk, failure, expected):
    if failure == "create":
        sdk.worker.create_error = PermissionDeniedError("workspace is not allowed to use GPU B300")
    else:
        sdk.worker.build_error = ImageBuildError("GPU image build capacity exhausted", "im-fixture")
    backend = remote.ModalBackend()
    backend.check_auth()
    stopped = []
    try:
        with pytest.raises(expected):
            _start(backend, engine_stopped=stopped)
        assert stopped == ["the engine failed to start"]
        assert "disconnect" not in sdk.events
    finally:
        backend.stop()
    assert sdk.events.count("disconnect") == 1
    assert "terminate" not in sdk.events  # no Sandbox ever existed


def test_client_reports_startup_failure_before_the_sandbox_is_stopped(sdk):
    sdk.worker.lines = ["phase: loading weights", "phase: warming up", "stopped: out of memory"]
    sdk.worker.hold_terminate = True
    backend = remote.ModalBackend()
    backend.check_auth()
    phases = []
    try:
        with pytest.raises(remote.EngineStartError) as error:
            _start(backend, on_phase=phases.append)
        assert str(error.value) == "the engine failed to start"
        assert phases == ["loading weights", "warming up"]
        assert "terminated" not in sdk.events
    finally:
        sdk.worker.hold_terminate = False
        backend.stop()
    assert sdk.events[-2:] == ["terminated", "disconnect"]


@pytest.mark.parametrize("line", [
    "phase: loading \x1b[31mweights\x1b[0m\r",
    "phase: " + "loading weights " * 20,
])
def test_engine_phase_text_is_shown_as_plain_short_text(sdk, line):
    sdk.worker.lines = [line, "ready"]
    backend = remote.ModalBackend()
    backend.check_auth()
    phases = []
    try:
        _start(backend, on_phase=phases.append)
    finally:
        backend.stop()
    (phase,) = phases
    assert phase.isprintable() and len(phase) <= 80 and phase.startswith("loading")


@pytest.mark.parametrize(("failure", "exit_code"), [
    ("before_ready", 5),
    ("after_ready", 5),
    ("stream", 5),
    ("engine_error", 5),
    ("license_403", 6),
    ("license_401", 6),
    ("license_expired", 6),
    ("license_allowance", 5),
    ("allocation", 4),
    ("allocation_cleanup_failed", 5),
    ("finished", 5),
    ("conflict", 5),
    ("startup_timeout", 5),
    ("setup", 5),
    ("engine_file", 5),
])
def test_cli_exposes_startup_stop_before_teardown(sdk, test_engine_files, monkeypatch, tmp_path, failure, exit_code):
    from flopsmaxx.cli import run_cli
    from test_cli import _free_port
    from test_cli_checks import _post

    monkeypatch.setenv("HOME", str(tmp_path))
    port = _free_port()
    reason = "the scheduler exited"
    expected = f"engine stopped: {reason}" if failure == "after_ready" else "the engine failed to start"
    loading = ["phase: loading weights", "phase: warming up"]
    if failure == "before_ready":
        sdk.worker.lines = [*loading, f"stopped: 429 fetching {TRANSFER_URL}"]
    elif failure == "after_ready":
        sdk.worker.after_ready = [f"stopped: {reason}"]
        sdk.worker.release.set()
    elif failure == "stream":
        sdk.worker.stream_error = StreamTerminatedError(TRANSFER_URL)
    elif failure == "engine_error":
        sdk.worker.lines = [*loading, f"error: could not read {TRANSFER_URL}"]
    elif failure == "license_403":
        sdk.worker.lines = [loading[0], "error: license: Hugging Face licence check failed (HTTP 403)"]
    elif failure == "license_401":
        sdk.worker.lines = [loading[0], "error: license: Hugging Face licence check failed (HTTP 401)"]
    elif failure == "license_expired":
        sdk.worker.lines = [loading[0], "error: license: Hugging Face licence check expired"]
    elif failure == "license_allowance":
        sdk.worker.lines = [loading[0], "error: license: invalid Hugging Face licence allowance"]
    elif failure == "startup_timeout":
        expected = "engine startup timed out after 900 seconds"
        elapsed = 0

        def delayed_start():
            nonlocal elapsed
            yield "phase: preparing weights"
            elapsed = 899
            yield "phase: warming up"
            elapsed = 900
            yield None

        sdk.worker.lines = delayed_start()
        monkeypatch.setattr(remote, "time", SimpleNamespace(time=time.time, monotonic=lambda: elapsed))
    elif failure in ("allocation", "allocation_cleanup_failed"):
        sdk.worker.hold_create = True
        if failure == "allocation_cleanup_failed":
            sdk.worker.terminate_error = RuntimeError("termination refused")
        ticks = iter((0.0, 600.0))
        monkeypatch.setattr(remote, "time", SimpleNamespace(
            time=time.time, monotonic=lambda: next(ticks),
        ))
    elif failure in ("finished", "conflict"):
        sdk.worker.scheduling = failure
    elif failure == "setup":
        sdk.worker.image_error = RuntimeError(f"could not configure the image with {TRANSFER_URL}")
    else:
        executable = test_engine_files / model_for("1k", 2).engine.file
        executable.write_bytes(executable.read_bytes()[:-1])
    backend = remote.ModalBackend()
    stop = backend.stop
    observed = {}

    def check_http_then_stop():
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                observed["health"] = json.load(response)
            for path in ("/generate", "/v1/images/generations"):
                status, headers, body = _post(port, path, b'{"prompt":"x"}')
                observed[path] = (status, headers.get("Retry-After"), json.loads(body))
        finally:
            stop()

    monkeypatch.setattr(backend, "stop", check_http_then_stop)
    out, err = io.StringIO(), io.StringIO()
    code = run_cli(
        ["--port", str(port)], backend_factory=lambda: backend, stdout=out, stderr=err,
        check_license=lambda *_: license.LicenseOk("alice-hf", expires_at=LICENSE_EXPIRES_AT),
        install_signal_handlers=False,
    )
    assert code == exit_code
    errors = err.getvalue()
    if failure == "license_403":
        assert errors.startswith("error: Hugging Face refused this token access to FLUX 3 Klein\n")
        assert "https://huggingface.co/black-forest-labs/flux-3-image-klein" in errors
    elif failure == "license_401":
        assert errors.startswith("error: Hugging Face rejected the token")
    elif failure == "license_expired":
        assert errors.startswith("error: could not reach Hugging Face to check the license\n")
    elif failure in ("allocation", "allocation_cleanup_failed"):
        assert "could not allocate 2x B300 GPUs" in errors
        assert ("GPU shutdown could not be confirmed" in errors) == (failure == "allocation_cleanup_failed")
    elif failure == "engine_file":
        assert errors == (
            "error: the engine file flux3-klein-1k-2xb300 does not match its checksum\n"
            "This installation is damaged. Install flopsmaxx again.\n"
        )
    else:
        assert expected in errors
    assert TRANSFER_URL not in out.getvalue() + errors
    # An engine that stops right after it became ready is never announced as ready.
    assert "status: READY" not in out.getvalue()
    assert observed == {
        "health": {"status": "error", "error": expected},
        "/generate": (503, None, {"error": "engine stopped", "detail": expected}),
        "/v1/images/generations": (503, None, {"error": "engine stopped", "detail": expected}),
    }
    if failure in ("setup", "engine_file"):
        assert "terminate" not in sdk.events
    elif failure in ("finished", "conflict"):
        assert sdk.created.is_set()
        assert "terminate" not in sdk.events and "terminate pending" not in sdk.events
        assert ("GPU shutdown could not be confirmed" in errors) == (failure == "conflict")
    elif failure in ("allocation", "allocation_cleanup_failed"):
        assert sdk.events[-2:] == ["terminate pending", "disconnect"]
        assert sdk.created.is_set()
    else:
        assert sdk.events.count("terminate") == 1


@pytest.mark.parametrize("stage", ["entry", "build", "creation", "cleanup_failure", "startup"])
def test_interrupt_during_startup_surfaces_disconnect_failure(sdk, stage):
    sdk.worker.hold_entry = stage == "entry"
    sdk.worker.build_seconds = 30 if stage == "build" else 0
    sdk.worker.hold_create = stage in ("creation", "cleanup_failure")
    if stage == "cleanup_failure":
        sdk.worker.terminate_error = RuntimeError("termination refused")
    if stage == "startup":
        sdk.worker.lines = [None]
    sdk.worker.stop_error = RuntimeError("disconnect rejected")
    backend = remote.ModalBackend()
    backend.check_auth()
    stop_event = threading.Event()

    def interrupt():
        if stage == "entry":
            sdk.entering.wait(timeout=2)
        elif stage == "build":
            assert _wait_for(lambda: "build" in sdk.events)
        else:
            sdk.created.wait(timeout=2)
        stop_event.set()

    stopper = threading.Thread(target=interrupt)
    stopper.start()
    try:
        _start(backend, stop_event)
    finally:
        stopper.join()
        expected = "did not confirm termination" if stage == "cleanup_failure" else "disconnect rejected"
        with pytest.raises(RuntimeError, match=expected):
            backend.stop()
    assert sdk.events.count("disconnect") == 1
    if sdk.worker.hold_create:
        assert sdk.events[-2:] == ["terminate pending", "disconnect"]
        assert sdk.created.is_set()
    assert sdk.events.count("terminate") == (1 if stage == "startup" else 0)


@pytest.mark.parametrize("problem", ["refused", "no_answer"])
def test_unconfirmed_sandbox_stop_is_reported(sdk, monkeypatch, problem):
    monkeypatch.setattr(remote, "TERMINATE_TIMEOUT_S", 0.1)
    if problem == "refused":
        sdk.worker.terminate_error = RuntimeError("Modal could not stop the Sandbox")
        expected = "Modal could not stop the Sandbox"
    else:
        sdk.worker.hold_terminate = True
        expected = "timed out waiting for Modal to stop the engine"
    backend = remote.ModalBackend()
    backend.check_auth()
    _start(backend)
    with pytest.raises((RuntimeError, TimeoutError), match=expected):
        backend.stop()
    # The app is still left, so nothing else of the session stays behind.
    assert sdk.events.count("disconnect") == 1


@pytest.mark.parametrize("ended_by", ["engine", "user"])
def test_stop_waits_for_a_sandbox_stop_already_in_flight(sdk, ended_by):
    sdk.worker.terminate_seconds = 0.3
    sdk.worker.after_ready = ["stopped: idle"]
    stopped = []
    backend = remote.ModalBackend()
    backend.check_auth()
    _start(backend, engine_stopped=stopped)
    if ended_by == "engine":
        sdk.worker.release.set()
        assert _wait_for(lambda: "terminate" in sdk.events)
    backend.stop()
    assert sdk.events[-3:] == ["terminate", "terminated", "disconnect"]


def test_client_keeps_telling_the_engine_it_is_alive(sdk, monkeypatch):
    monkeypatch.setattr(remote, "KEEPALIVE_INTERVAL_S", 0.02)
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend)
        assert _wait_for(lambda: len(sdk.stdin_writes) >= 3)
        assert set(sdk.stdin_writes) == {b"keepalive\n"}
    finally:
        backend.stop()
    count = len(sdk.stdin_writes)
    time.sleep(0.1)
    assert len(sdk.stdin_writes) == count


def test_gpu_allocation_timeout_names_the_requested_gpus(sdk, monkeypatch):
    sdk.worker.lines = [None]
    ticks = iter((0.0, 600.0))
    monkeypatch.setattr(remote, "time", SimpleNamespace(
        time=time.time, monotonic=lambda: next(ticks),
    ))
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        with pytest.raises(remote.GpuTimeoutError) as error:
            _start(backend, gpu_timeout_s=600.0)
        assert str(error.value) == "timed out waiting for 2x B300 GPUs after 10 minutes"
        assert sdk.sandbox_options["gpu"] == "B300:2"
        assert sdk.entered.is_set()
    finally:
        backend.stop()
    assert sdk.events.count("terminate") == 1


def test_image_build_does_not_consume_gpu_allocation_deadline(sdk):
    sdk.worker.build_seconds = 0.35
    waits = []
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend, idle=55, gpu_timeout_s=0.1, on_gpu_wait=waits.append)
        assert sdk.entered.is_set()
        assert sdk.sandbox_args[5:7] == ["--idle-seconds", "3600"]
        assert waits == [0.0]
    finally:
        backend.stop()


def test_image_build_failure_remains_startup_failure(sdk):
    sdk.worker.build_seconds = 0.35
    sdk.worker.build_error = ImageBuildError("image build failed", "im-fixture")
    backend = remote.ModalBackend()
    backend.check_auth()
    stopped, waits = [], []
    try:
        with pytest.raises(remote.EngineStartError, match="the engine failed to start"):
            _start(backend, gpu_timeout_s=0.1, engine_stopped=stopped, on_gpu_wait=waits.append)
        assert stopped == ["the engine failed to start"]
        assert waits == []  # no GPU was requested
    finally:
        backend.stop()
    assert not sdk.entered.is_set()
    assert sdk.events.count("disconnect") == 1


def test_disconnect_failure_survives_ordinary_build_failure(sdk):
    sdk.worker.build_error = ImageBuildError("image build failed", "im-fixture")
    sdk.worker.stop_error = RuntimeError("disconnect rejected")
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        with pytest.raises(remote.EngineStartError):
            _start(backend)
    finally:
        with pytest.raises(RuntimeError, match="disconnect rejected"):
            backend.stop()
    assert sdk.events.count("disconnect") == 1


def test_chained_entry_entitlement_failure_keeps_exit_4(sdk):
    from grpclib import GRPCError, Status

    try:
        try:
            raise GRPCError(Status.PERMISSION_DENIED, "workspace is not allowed to use GPU B300")
        except GRPCError as exc:
            raise PermissionDeniedError(exc.message) from exc
    except PermissionDeniedError as exc:
        sdk.worker.entry_error = exc

    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        with pytest.raises(remote.GpuTimeoutError, match="could not allocate 2x B300 GPUs"):
            _start(backend)
    finally:
        backend.stop()
    assert sdk.events.count("disconnect") == 1


def test_stalled_disconnect_has_a_shutdown_deadline(sdk, monkeypatch):
    monkeypatch.setattr(remote, "SHUTDOWN_TIMEOUT_S", 0.02)
    monkeypatch.setattr(remote, "TERMINATE_TIMEOUT_S", 0.02)
    sdk.worker.disconnect_delay = 0.2
    backend = remote.ModalBackend()
    backend.check_auth()
    _start(backend)
    with pytest.raises(TimeoutError, match="waiting for Modal to disconnect"):
        backend.stop()


def test_interrupt_while_entry_disconnect_is_in_flight(sdk):
    sdk.worker.entry_error = ImageBuildError("image build failed", "im-fixture")
    sdk.worker.hold_disconnect = True
    backend = remote.ModalBackend()
    backend.check_auth()
    stop_event = threading.Event()

    def interrupt():
        sdk.disconnect_started.wait(timeout=2)
        stop_event.set()

    stopper = threading.Thread(target=interrupt)
    stopper.start()
    try:
        _start(backend, stop_event)
    finally:
        stopper.join()
        with pytest.raises(RuntimeError, match="Modal disconnect was cancelled"):
            backend.stop()
    assert not sdk.entered.is_set()
    assert sdk.events.count("disconnect") == 1


def test_stalled_disconnect_does_not_hold_cli_at_interpreter_exit(tmp_path):
    script = """
import runpy
import socket
import sys
from pathlib import Path

import pytest

import conftest
from flopsmaxx import license, remote
from flopsmaxx.cli import run_cli

patch = pytest.MonkeyPatch()
conftest.install_engine_files(patch, Path(sys.argv[2]) / "engine-files")
sandbox = runpy.run_path(sys.argv[1])["build_sdk"](patch)
sandbox.worker.hold_disconnect = True
sandbox.worker.retry_disconnect = True
remote.SHUTDOWN_TIMEOUT_S = 0.2
remote.TERMINATE_TIMEOUT_S = 0.2
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
raise SystemExit(run_cli(
    ["--port", str(port)],
    idle_seconds_override=0,
    idle_check_interval_s=0,
    check_license=lambda model, token: license.LicenseOk("alice-hf", expires_at=2090000000),
))
"""
    tests = os.path.dirname(__file__)
    result = subprocess.run(
        [sys.executable, "-c", script, __file__, str(tmp_path)], capture_output=True, text=True, timeout=10,
        env={**os.environ, "HOME": str(tmp_path), "HF_TOKEN": "hf_tester",
             "PYTHONPATH": os.pathsep.join(filter(None, [tests, os.environ.get("PYTHONPATH")]))},
    )
    assert result.returncode == 5, result.stderr
    assert "status: READY" in result.stdout
    assert "status: stopped" not in result.stdout
    assert "GPU shutdown could not be confirmed" in result.stderr
    assert "https://modal.com/apps" in result.stderr


def test_transient_disconnect_uses_bounded_sdk_retry(sdk, monkeypatch):
    from grpclib import GRPCError, Status
    from modal._grpc_client import UnaryUnaryWrapper

    attempts = []

    async def direct(_request, *, timeout, metadata):
        attempts.append(timeout)
        if len(attempts) == 1:
            raise GRPCError(Status.UNAVAILABLE, "try again")

    rpc = UnaryUnaryWrapper(SimpleNamespace(name="/modal.client.ModalClient/AppClientDisconnect"), sdk.client, "")
    monkeypatch.setattr(rpc, "direct", direct)
    sdk.client._stub.AppClientDisconnect = rpc
    backend = remote.ModalBackend()
    backend.check_auth()
    _start(backend)
    backend.stop()
    assert len(attempts) == 2
    assert all(0 < timeout <= remote.SHUTDOWN_TIMEOUT_S for timeout in attempts)


def test_second_disconnect_acknowledgment_wins_over_first_error(sdk):
    sdk.worker.fail_first_disconnect = True
    sdk.worker.retry_disconnect = True
    backend = remote.ModalBackend()
    backend.check_auth()
    _start(backend)
    backend.stop()
    assert sdk.events.count("disconnect") == 2


def test_entry_interrupt_acknowledgment_wins_over_slow_sdk_cleanup(sdk, monkeypatch):
    monkeypatch.setattr(remote, "SHUTDOWN_TIMEOUT_S", 0.1)
    monkeypatch.setattr(remote, "TERMINATE_TIMEOUT_S", 0.1)
    sdk.worker.hold_entry = True
    sdk.worker.cleanup_delay = 0.5
    stop_event = threading.Event()

    def interrupt():
        sdk.entering.wait(timeout=2)
        stop_event.set()

    stopper = threading.Thread(target=interrupt)
    stopper.start()
    backend = remote.ModalBackend()
    backend.check_auth()
    try:
        _start(backend, stop_event)
        backend.stop()
        assert sdk.disconnect_started.is_set()
        assert not sdk.cleanup_done.is_set()
    finally:
        stopper.join()
        assert sdk.cleanup_done.wait(timeout=2)
