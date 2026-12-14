"""Run the production CLI and Modal backend under a loopback-only socket guard.

In place of the Modal Sandbox, a CPU stand-in for the engine (fake_engine.py) runs as
a local process with the same command line, environment, output lines and HTTP routes.
A loopback Hugging Face server supplies license responses.
"""
from __future__ import annotations

import asyncio
import base64
import io
import ipaddress
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import modal
import pytest
from modal import runner

import fake_engine
from flopsmaxx import cli, license
from flopsmaxx.models import model_for
from test_license import FakeHub


def _is_loopback(host) -> bool:
    if isinstance(host, (bytes, bytearray)):
        host = host.decode()
    if host in (None, "localhost"):
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture
def loopback_only(monkeypatch):
    """Refuse, and record, every socket connection or name lookup off this machine."""
    attempts: list[object] = []
    connect, connect_ex, getaddrinfo = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo

    def allowed(sock, address) -> bool:
        return sock.family == getattr(socket, "AF_UNIX", None) or _is_loopback(address[0])

    def guarded_connect(sock, address):
        if not allowed(sock, address):
            attempts.append(address)
            raise OSError(f"test blocked a connection to {address!r}")
        return connect(sock, address)

    def guarded_connect_ex(sock, address):
        if not allowed(sock, address):
            attempts.append(address)
            raise OSError(f"test blocked a connection to {address!r}")
        return connect_ex(sock, address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if not _is_loopback(host):
            attempts.append(host)
            raise socket.gaierror(f"test blocked a name lookup of {host!r}")
        return getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    yield attempts
    assert attempts == [], f"the client tried to reach a host off this machine: {attempts}"


class LocalSandbox:
    """The stand-in engine as a local process, behind the calls the client makes on a Sandbox."""

    def __init__(self, args, env, observed):
        self._observed = observed
        self.port = _free_port()
        assert args[0] == "/opt/flopsmaxx/flopsmaxx-engine" and args[-2:] == ("--port", "8080")
        self.process = subprocess.Popen(
            [sys.executable, "-u", fake_engine.__file__, *args[1:-1], str(self.port)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        )
        self.stdin = SimpleNamespace(write=self._write, drain=SimpleNamespace(aio=self._drain))
        self.stdout = self._lines(self.process.stdout)
        self.stderr = self._lines(self.process.stderr)
        self.tunnels = SimpleNamespace(aio=self._tunnels)
        self.terminate = SimpleNamespace(aio=self._terminate)

    def _write(self, data):
        self._observed.keepalives.append(data)
        self.process.stdin.write(data.decode())

    async def _drain(self):
        self.process.stdin.flush()

    async def _lines(self, stream):
        while line := await asyncio.to_thread(stream.readline):
            yield line

    async def _tunnels(self, *, timeout):
        return {8080: SimpleNamespace(url=f"http://127.0.0.1:{self.port}")}

    async def _terminate(self, *, wait=False):
        assert wait is True
        self.process.terminate()
        code = await asyncio.to_thread(self.process.wait)
        self._observed.terminated += 1
        return code


@pytest.fixture
def local_modal(monkeypatch, loopback_only, test_engine_files):
    observed = SimpleNamespace(
        keepalives=[], disconnects=0, terminated=0, sandbox_args=None, sandbox_options=None,
        secret=None, context_files=None, engine_env={}, sandboxes=[],
    )

    async def disconnect(request, **_):
        assert request.app_id == "ap-local"
        observed.disconnects += 1

    modal_client = SimpleNamespace(_stub=SimpleNamespace(
        AppClientDisconnect=disconnect, SandboxCreate=None, SandboxGetTaskId=None, SandboxTerminate=None,
    ))

    @asynccontextmanager
    async def run(*, client):
        assert client is modal_client
        try:
            yield
        finally:
            await runner._status_based_disconnect(client, "ap-local")

    async def build(_app):
        pass

    def from_dockerfile(path, *, context_dir):
        root = Path(context_dir)
        assert Path(path) == root / "Dockerfile"
        observed.context_files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
        return SimpleNamespace(build=SimpleNamespace(aio=build))

    def from_dict(values):
        observed.secret = dict(values)
        return observed.secret

    async def create(*args, **options):
        observed.sandbox_args, observed.sandbox_options = args, options
        (secret,) = options["secrets"]
        env = {"PATH": os.environ["PATH"], **secret, **observed.engine_env}
        sandbox = LocalSandbox(args, env, observed)
        observed.sandboxes.append(sandbox)
        return sandbox

    monkeypatch.setattr(modal, "App", lambda name: SimpleNamespace(run=SimpleNamespace(aio=run)))
    monkeypatch.setattr(modal.Client, "from_env", lambda: modal_client)

    def workspace(*, client):
        assert client is modal_client
        return SimpleNamespace(name="local-cpu", hydrate=lambda: None)

    monkeypatch.setattr(modal.Workspace, "from_context", workspace)
    monkeypatch.setattr(modal.Volume, "from_name", lambda *_, **__: SimpleNamespace(object_id="vo-local"))
    monkeypatch.setattr(modal.Secret, "from_dict", from_dict)
    monkeypatch.setattr(modal.Image, "from_dockerfile", from_dockerfile)
    monkeypatch.setattr(modal.Sandbox, "create", SimpleNamespace(aio=create))
    yield observed
    for sandbox in observed.sandboxes:
        if sandbox.process.poll() is None:
            sandbox.process.kill()
        sandbox.process.wait()
        for stream in (sandbox.process.stdin, sandbox.process.stdout, sandbox.process.stderr):
            try:
                stream.close()
            except OSError:
                pass


@pytest.fixture
def world(tmp_path, monkeypatch, local_modal):
    hf = FakeHub()
    monkeypatch.setattr(license, "HF_ENDPOINT", hf.url)
    monkeypatch.setenv("HF_TOKEN", "hf_alice")
    monkeypatch.setenv("HOME", str(tmp_path))
    try:
        yield local_modal
    finally:
        hf.close()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_guard_refuses_hosts_off_this_machine(loopback_only):
    for host in ("api.runhoid.com", "203.0.113.7"):
        with pytest.raises(OSError):
            socket.create_connection((host, 443), timeout=1)
    with socket.socket() as sock, pytest.raises(OSError):
        sock.connect(("203.0.113.7", 443))
    with socket.socket(socket.AF_INET6) as sock:
        with pytest.raises(OSError):
            sock.connect_ex(("2001:db8::1", 443, 0, 0))
    assert loopback_only == ["api.runhoid.com", "203.0.113.7", ("203.0.113.7", 443),
                             ("2001:db8::1", 443, 0, 0)]
    loopback_only.clear()


def _post(url, body):
    request = urllib.request.Request(url, data=body)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, dict(response.headers.items()), response.read()
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, dict(exc.headers.items()), exc.read()


@pytest.mark.parametrize(("flags", "ngpus", "width", "height", "cost"), [
    ([], 2, 1024, 1024, "$17.98"),
    (["--resolution", "4k", "--ngpus", "1"], 1, 3840, 2160, "$8.99"),
])
def test_clone_to_image_with_no_outside_host(world, capsys, flags, ngpus, width, height, cost):
    port = _free_port()
    out, err = io.StringIO(), io.StringIO()
    stop = threading.Event()
    results = {}

    def client():
        deadline = time.monotonic() + 30
        while "status: READY" not in out.getvalue() and time.monotonic() < deadline:
            time.sleep(0.02)
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                results["health"] = json.load(resp)
            results["direct"] = _post(f"{base}/generate", b'{"prompt":"a lighthouse at dusk","seed":42}')
            results["openai"] = _post(
                f"{base}/v1/images/generations",
                json.dumps({"prompt": "a red fox", "size": f"{width}x{height}"}).encode(),
            )
            results["too_long"] = _post(
                f"{base}/generate", json.dumps({"prompt": " ".join(["word"] * 641)}).encode(),
            )
        finally:
            stop.set()

    thread = threading.Thread(target=client, daemon=True)
    thread.start()
    code = cli.run_cli([*flags, "--port", str(port)],
                       stdout=out, stderr=err, stop_event=stop, idle_check_interval_s=0.02,
                       install_signal_handlers=False)
    thread.join(timeout=5)

    with capsys.disabled():
        print("\n--- flopsmaxx output (local end to end) ---\n" + out.getvalue() + err.getvalue())
    assert code == 0, err.getvalue()
    lines = out.getvalue().splitlines()
    assert lines[:12] == [
        f"flopsmaxx {version('flopsmaxx')} · FLUX 3 Klein · {ngpus}x B300 · {width}x{height}",
        "Modal login: ok (workspace: local-cpu)",
        "FLUX 3 Klein license: ok (Hugging Face account: alice-hf)",
        f"Cost while running: {cost}/hour. Stops on Ctrl-C or after 15 min idle.",
        "",
        "status: not ready (preparing the engine)",
        "status: not ready (requesting GPU)",
        "status: not ready (verifying model)",
        "status: not ready (preparing weights)",
        "status: not ready (loading kernels)",
        "status: not ready (loading weights)",
        "status: not ready (warming up)",
    ]
    assert lines[-2] == "status: stopping"
    assert lines[-1].startswith("status: stopped (ran ")
    assert "Hoid" not in out.getvalue() + err.getvalue()
    assert results["health"] == {"status": "ready", "model": "flux3-klein", "ngpus": ngpus}

    status, headers, direct = results["direct"]
    assert status == 200 and headers["Content-Type"] == "image/png"
    assert headers["Server-Timing"].startswith("gen;dur=12.5, png;dur=3.0, engine;dur=")
    # The server's own terminal shows the same timing for each image, both routes.
    engine_ms = float(headers["Server-Timing"].rpartition("engine;dur=")[2])
    image_lines = [line for line in lines if line.startswith("image: ")]
    assert len(image_lines) == 2
    assert all(line.startswith("image: gen 13 ms, png 3 ms, engine ") and line.endswith(" ms") for line in image_lines)
    assert f"image: gen 13 ms, png 3 ms, engine {int(engine_ms + 0.5)} ms" in image_lines
    status, _, openai = results["openai"]
    assert status == 200
    for image, pixel in ((direct, bytes((42, 64, 213))),
                         (base64.b64decode(json.loads(openai)["data"][0]["b64_json"]), bytes((0, 64, 255)))):
        assert image[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">II", image[16:24]) == (width, height)
        idat_size, idat_kind = struct.unpack_from(">I4s", image, offset=33)
        assert idat_kind == b"IDAT"
        assert zlib.decompressobj().decompress(image[41:41 + idat_size], 4) == b"\0" + pixel
    status, _, refusal = results["too_long"]
    assert status == 400
    assert json.loads(refusal) == {"error": "prompt too long: 641 tokens; the limit is 640"}

    # The engine process got this configuration, the user's token and this run's own token.
    assert world.sandbox_args == (
        "/opt/flopsmaxx/flopsmaxx-engine", "--ngpus", str(ngpus), "--size", f"{width}x{height}",
        "--idle-seconds", "1200", "--port", "8080",
    )
    assert world.sandbox_options["gpu"] == f"B300:{ngpus}"
    assert world.sandbox_options["encrypted_ports"] == [8080]
    assert sorted(world.secret) == ["FLOPSMAXX_LICENSE_EXPIRES_AT", "FLOPSMAXX_TOKEN", "HF_TOKEN"]
    assert world.secret["HF_TOKEN"] == "hf_alice" and len(world.secret["FLOPSMAXX_TOKEN"]) == 64
    assert world.context_files == ["Dockerfile", "flopsmaxx-engine"]
    assert world.keepalives and set(world.keepalives) == {b"keepalive\n"}
    assert world.terminated == 1
    assert world.disconnects == 1


def test_engine_failing_during_a_session_ends_the_run(world):
    world.engine_env["FAKE_ENGINE_FAULT"] = "generation-fails"
    port = _free_port()
    out, err = io.StringIO(), io.StringIO()
    results = []

    def client():
        deadline = time.monotonic() + 30
        while "status: READY" not in out.getvalue() and time.monotonic() < deadline:
            time.sleep(0.02)
        results.append(_post(f"http://127.0.0.1:{port}/generate", b'{"prompt":"x"}')[0])

    thread = threading.Thread(target=client, daemon=True)
    thread.start()
    code = cli.run_cli(["--port", str(port)], stdout=out, stderr=err, idle_check_interval_s=0.02,
                       install_signal_handlers=False)
    thread.join(timeout=5)
    assert code == 5
    assert results == [500]
    assert "error: engine stopped unexpectedly (generation failed: the GPU reported a fault)" in err.getvalue()
    assert world.terminated == 1
    assert world.disconnects == 1


def test_engine_stops_itself_when_the_client_goes_quiet(world, monkeypatch):
    from flopsmaxx import remote

    # A client that was killed sends nothing more; here it only sends too rarely.
    monkeypatch.setattr(remote, "KEEPALIVE_INTERVAL_S", 60)
    world.engine_env["FAKE_ENGINE_KEEPALIVE_S"] = "0.3"
    out, err = io.StringIO(), io.StringIO()
    code = cli.run_cli(["--port", str(_free_port())], stdout=out, stderr=err, idle_check_interval_s=0.02,
                       install_signal_handlers=False)
    assert code == 5
    assert "status: READY" in out.getvalue()
    assert "error: engine stopped unexpectedly (engine stopped: client gone)" in err.getvalue()
    assert world.terminated == 1


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("interrupt", [False, True])
def test_definitive_container_refusal_revokes_the_workstation_pass(world, monkeypatch, status, interrupt):
    world.engine_env["FAKE_ENGINE_FAULT"] = f"license-{status}"
    stop = threading.Event()
    backend = cli.ModalBackend()
    report = backend._report_failure

    def interrupt_before_delivery(exc, events, ready):
        stop.set()
        report(exc, events, ready)

    if interrupt:
        monkeypatch.setattr(backend, "_report_failure", interrupt_before_delivery)
    out, err = io.StringIO(), io.StringIO()
    code = cli.run_cli(["--port", str(_free_port())], backend_factory=lambda: backend,
                       stdout=out, stderr=err, stop_event=stop, install_signal_handlers=False)
    if interrupt:
        assert stop.is_set() and code == 0
    else:
        assert code == 6
        if status == 401:
            assert "error: Hugging Face rejected the token" in err.getvalue()
        else:
            assert "error: Hugging Face refused this token access to FLUX 3 Klein" in err.getvalue()
    assert world.terminated == 1
    assert world.disconnects == 1
    monkeypatch.setattr(license, "HF_ENDPOINT", "http://127.0.0.1:9")
    with pytest.raises(license.HuggingFaceUnreachableError):
        license.check_license(model_for("1k", 2), "hf_alice")
