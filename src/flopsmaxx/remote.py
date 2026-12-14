"""Modal remote backend for flopsmaxx.

The engine is the prebuilt program in `engine/`. flopsmaxx builds its container image
in the user's own Modal workspace, starts it in a Modal Sandbox with the GPUs, and
talks to its HTTP server through the Sandbox's encrypted tunnel. Every request carries
a random token made for this run, so only this client can use the engine.
"""

import asyncio
import concurrent.futures
import http.client
import ipaddress
import json
import queue
import secrets
import socket
import ssl
import struct
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from traceback import walk_tb
from typing import Any, Callable, Protocol
from urllib.parse import urlsplit

from flopsmaxx import engine as engine_files
from flopsmaxx import license
from flopsmaxx.models import ModelSpec
from flopsmaxx.server import (
    STARTUP_FAILURE_REASON,
    EngineStoppedError,
    EngineUnavailableError,
    GeneratedImage,
    InvalidGenerationRequest,
)

SCALEDOWN_MARGIN_MINUTES = 5
MAX_IDLE_MINUTES = 60 - SCALEDOWN_MARGIN_MINUTES
SHUTDOWN_TIMEOUT_S = 10.0
# How long Modal gets to confirm that the Sandbox, and with it the GPUs, is gone.
TERMINATE_TIMEOUT_S = 20.0
# 24 hours is the longest a Modal Sandbox can run.
SESSION_TIMEOUT_S = 24 * 3600
STARTUP_TIMEOUT_S = 15 * 60
GENERATION_TIMEOUT_S = 15 * 60
CONNECT_TIMEOUT_S = 30.0
TUNNEL_TIMEOUT_S = 50
ENGINE_PATH = "/opt/flopsmaxx/flopsmaxx-engine"
ENGINE_PORT = 8080
# flopsmaxx writes to the engine's stdin this often. Modal stops a Sandbox that hears
# nothing for SANDBOX_IDLE_TIMEOUT_S, so a killed client cannot leave GPUs running.
KEEPALIVE_INTERVAL_S = 30.0
SANDBOX_IDLE_TIMEOUT_S = 120
MAX_RESPONSE_BYTES = 512 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ModalAuthError(RuntimeError):
    """Raised when no valid Modal login is available on this machine."""


class GpuTimeoutError(RuntimeError):
    """Raised when Modal does not allocate the requested GPU in time."""


class EngineStartError(RuntimeError):
    """Raised when the remote engine fails during startup."""


class EngineStartupTimeout(EngineStartError):
    pass


class Backend(Protocol):
    def check_auth(self) -> str:
        """Verify Modal credentials and return the workspace name."""
        ...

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
        """Start the remote GPU container and block until it is ready.

        `on_gpu_wait(0)` is called when the GPUs are requested, then with the seconds
        waited so far. `on_phase` reports what the engine does once it runs.
        `on_engine_stopped` is called if the engine stops on its own after readiness.
        """
        ...

    def generate(self, prompt: str, seed: int | None) -> bytes:
        """Make one image on the running engine.

        Raises EngineStoppedError once the engine stopped, and EngineUnavailableError
        when it cannot be reached right now.
        """
        ...

    def check_running(self) -> bool:
        """Return true while the engine runs, or raise EngineStoppedError once it stopped."""
        ...

    def stop(self) -> None:
        """Stop the remote app and release all GPUs."""
        ...


def _is_gpu_rejection(exc: Exception, gpu_type: str) -> bool:
    from modal.exception import ImageBuildError

    if isinstance(exc, ImageBuildError):
        return False
    message = str(exc).lower()
    return ("gpu" in message or gpu_type.lower() in message) and any(
        reason in message
        for reason in (
            "capacity", "quota", "not available", "unavailable", "not allow",
            "not permitted", "not enabled", "not supported", "not authorized",
            "not have access", "no access", "permission", "entitlement",
        )
    )


@asynccontextmanager
async def _limit_disconnect(client: Any, acknowledged: threading.Event):
    from modal._utils.grpc_utils import Retry

    stub = client._stub
    disconnect = stub.AppClientDisconnect
    loop = asyncio.get_running_loop()
    deadline: float | None = None

    async def bounded_disconnect(request):
        nonlocal deadline
        now = loop.time()
        if deadline is None:
            deadline = now + SHUTDOWN_TIMEOUT_S / 2
        remaining = deadline - now
        if remaining <= 0:
            raise TimeoutError("timed out waiting for Modal to disconnect")
        try:
            response = await asyncio.wait_for(
                disconnect(request, retry=Retry(total_timeout=remaining)), timeout=remaining
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError("timed out waiting for Modal to disconnect") from exc
        acknowledged.set()
        return response

    stub.AppClientDisconnect = bounded_disconnect
    try:
        yield
    finally:
        stub.AppClientDisconnect = disconnect


async def _uninterrupted(work: Any) -> None:
    """Await `work` to its end even if this task is cancelled meanwhile; then honour the cancel."""
    task = asyncio.ensure_future(work)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


def _plain(text: str, limit: int = 160) -> str:
    """Engine text shown to the user: one line of printable ASCII, cut to `limit`."""
    return "".join(ch for ch in text if " " <= ch <= "~")[:limit].strip()


def _engine_failure(model: ModelSpec, text: str) -> Exception:
    """The exception for an `error:` line the engine printed."""
    if not text.startswith("license:"):
        return EngineStartError(_plain(text) or STARTUP_FAILURE_REASON)
    detail = text.rstrip()
    if detail.endswith("(HTTP 401)"):
        return license.TokenRejectedError(license.token_rejected_screen())
    if detail.endswith("(HTTP 403)"):
        return license.LicenseNotAcceptedError(
            f"error: Hugging Face refused this token access to {model.display_name}\n"
            "Fix: open\n"
            f"     {model.license_url}\n"
            "     accept the license, then run this command again.\n"
            "Fine-grained token? It must be allowed to read gated repos."
        )
    if detail.endswith("licence check expired"):
        # The 24-hour allowance from the last successful check ran out before the engine
        # could use it, as when this machine could not reach Hugging Face.
        return license.HuggingFaceUnreachableError(license.unreachable_screen(True))
    return EngineStartError(_plain(text) or STARTUP_FAILURE_REASON)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _EngineClient:
    """One keep-alive HTTP connection to the engine, carrying this run's token."""

    def __init__(self, url: str, token: str) -> None:
        parts = urlsplit(url)
        host = parts.hostname or ""
        # Modal's tunnel is HTTPS. Plain HTTP would expose the token, so it is only
        # accepted for an engine on this machine.
        if parts.scheme != "https" and not (parts.scheme == "http" and _is_loopback(host)):
            raise EngineStartError("Modal did not return an HTTPS address for the engine")
        self._tls = parts.scheme == "https"
        self._host = host
        self._port = parts.port or (443 if self._tls else 80)
        self._headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self._socket: socket.socket | None = None
        self._closed = False

    def _connect(self) -> http.client.HTTPConnection:
        if self._tls:
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                self._host, self._port, timeout=CONNECT_TIMEOUT_S, context=ssl.create_default_context()
            )
        else:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=CONNECT_TIMEOUT_S)
        try:
            conn.connect()
        except TimeoutError:
            raise ConnectionError("timed out connecting to the engine") from None
        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.sock.settimeout(None)
        return conn

    def _drop(self) -> None:
        self._socket = None
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    def generate(self, prompt: str, seed: int | None, model: ModelSpec) -> tuple[int, str, bytes]:
        """POST one request; return the status, the Server-Timing header and the body."""
        deadline = time.monotonic() + GENERATION_TIMEOUT_S
        result = concurrent.futures.Future()

        def run() -> None:
            try:
                result.set_result(self._post(prompt, seed, model, deadline))
            except Exception as exc:
                result.set_exception(exc)

        threading.Thread(target=run, daemon=True).start()
        try:
            return result.result(timeout=deadline - time.monotonic())
        except concurrent.futures.TimeoutError:
            self.close()
            raise TimeoutError from None

    def _post(
        self, prompt: str, seed: int | None, model: ModelSpec, deadline: float,
    ) -> tuple[int, str, bytes]:
        body = json.dumps({"prompt": prompt, "seed": seed}).encode("utf-8")
        with self._lock:
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                if self._closed:
                    raise ConnectionError("the engine connection is closed")
                reused = self._conn is not None
                try:
                    if self._conn is None:
                        self._conn = self._connect()
                        self._socket = self._conn.sock
                    if self._closed or time.monotonic() >= deadline:
                        raise TimeoutError
                    self._conn.request("POST", "/generate", body=body, headers=self._headers)
                    with self._conn.getresponse() as response:
                        expected = response.length
                        data = response.read(MAX_RESPONSE_BYTES + 1)
                        if len(data) > MAX_RESPONSE_BYTES:
                            raise http.client.HTTPException("the engine's answer is too large")
                        if expected is not None and len(data) != expected:
                            raise http.client.IncompleteRead(data, expected - len(data))
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    if response.status == 200 and not _checked_png(data, model):
                        self._drop()
                        raise RuntimeError("the engine returned something that is not the expected image")
                    if response.will_close:
                        self._drop()
                    return response.status, response.getheader("Server-Timing") or "", data
                except TimeoutError:
                    self._drop()
                    raise
                except (OSError, http.client.HTTPException):
                    self._drop()
                    # An idle keep-alive connection can be closed under us; ask once more
                    # on a fresh one. A fresh connection that fails is reported.
                    if not reused:
                        raise

    def close(self) -> None:
        """Stop using the engine; wakes a request that is waiting for its answer."""
        self._closed = True
        sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def _checked_png(data: bytes, model: ModelSpec) -> bool:
    return (
        len(data) >= 45
        and data.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82")
        and data[:8] == PNG_SIGNATURE
        and data[12:16] == b"IHDR"
        and struct.unpack(">II", data[16:24]) == (model.width, model.height)
    )


def _error_text(body: bytes) -> str:
    """The short reason from an engine error body, or an empty string."""
    try:
        payload = json.loads(body[:4096])
    except ValueError:
        return ""
    if not isinstance(payload, dict):
        return ""
    parts = [payload.get(key) for key in ("error", "detail")]
    return _plain(": ".join(part for part in parts if isinstance(part, str) and part))


def _server_timing(engine_value: str, round_trip_s: float) -> str:
    """The engine's own timing, plus the time its answer took to reach this machine."""
    kept = "".join(ch for ch in engine_value if ch.isalnum() or ch in " ;=,._-")[:200].strip(" ,")
    entries = [kept] if kept else []
    entries.append(f"engine;dur={round_trip_s * 1000:.1f}")
    return ", ".join(entries)


class ModalBackend:
    """Runs the flopsmaxx engine in a Modal Sandbox on the user's account."""

    def __init__(self) -> None:
        self._client: Any | None = None
        self._engine: _EngineClient | None = None
        self._model: ModelSpec | None = None
        self._driver: threading.Thread | None = None
        self._cancel_driver: Callable[[], None] | None = None
        self._stop_error: Exception | None = None
        self._disconnect_acknowledged = threading.Event()
        # Set while a Sandbox may exist that Modal has not confirmed as stopped.
        self._sandbox_unconfirmed = threading.Event()
        self._terminate_error: Exception | None = None
        self._end_lock = threading.Lock()
        self._stopped_reason: str | None = None
        self._on_engine_stopped: Callable[[str], None] = lambda _reason: None

    def _end_engine(self, reason: str) -> str:
        """Record, once, why the engine is no longer usable; return the recorded reason."""
        with self._end_lock:
            first = self._stopped_reason is None
            if first:
                self._stopped_reason = reason
            recorded = self._stopped_reason
        if first:
            self._on_engine_stopped(reason)
            engine = self._engine
            if engine is not None:
                engine.close()
        assert recorded is not None
        return recorded

    def check_auth(self) -> str:
        import modal
        from modal.exception import AuthError, PermissionDeniedError

        try:
            client = modal.Client.from_env()
            workspace = modal.Workspace.from_context(client=client)
            workspace.hydrate()
        except (AuthError, PermissionDeniedError) as exc:
            raise ModalAuthError(str(exc)) from exc

        if not workspace.name:
            raise ModalAuthError("Modal could not identify the authenticated workspace")
        self._client = client
        return workspace.name

    def _report_failure(
        self, exc: Exception, events: "queue.Queue[tuple[str, Any]]", ready: threading.Event,
    ) -> None:
        if ready.is_set():
            self._end_engine(_plain(str(exc)) or type(exc).__name__)
        else:
            self._end_engine(STARTUP_FAILURE_REASON)
            events.put(("error", exc))

    async def _create_sandbox(self, create: Callable[[], Any]) -> Any:
        stub = self._client._stub
        allocate, terminate = stub.SandboxCreate, stub.SandboxTerminate
        get_task_id = stub.SandboxGetTaskId
        sandbox_id = None

        async def track_allocation(request):
            nonlocal sandbox_id
            try:
                response = await allocate(request)
            except asyncio.CancelledError:
                self._sandbox_unconfirmed.set()
                raise
            sandbox_id = response.sandbox_id
            self._sandbox_unconfirmed.set()
            return response

        async def track_scheduling(request):
            response = await get_task_id(request)
            if request.sandbox_id == sandbox_id and not response.task_id and response.HasField("task_result"):
                self._sandbox_unconfirmed.clear()
            return response

        async def track_termination(request):
            response = await terminate(request)
            if request.sandbox_id == sandbox_id:
                self._sandbox_unconfirmed.clear()
            return response

        stub.SandboxCreate, stub.SandboxTerminate = track_allocation, track_termination
        stub.SandboxGetTaskId = track_scheduling
        try:
            return await create()
        finally:
            stub.SandboxGetTaskId = get_task_id
            stub.SandboxCreate, stub.SandboxTerminate = allocate, terminate

    async def _session(
        self, create: Callable[[], Any], model: ModelSpec, token: str, hf_token: str,
        events: "queue.Queue[tuple[str, Any]]", ready: threading.Event,
    ) -> None:
        """Run the engine's Sandbox until it ends, report why, then stop the Sandbox."""
        sandbox = None
        helpers: list[asyncio.Future] = []

        async def keep_alive() -> None:
            while True:
                try:
                    sandbox.stdin.write(b"keepalive\n")
                    await sandbox.stdin.drain.aio()
                except Exception:
                    pass  # One lost write is not the end; the next one follows soon.
                await asyncio.sleep(KEEPALIVE_INTERVAL_S)

        async def drain_stderr() -> None:
            async for _line in sandbox.stderr:
                pass  # The engine reports through its stdout lines.

        async def follow() -> str:
            async for raw in sandbox.stdout:
                line = raw.rstrip("\r\n")
                if line == "ready":
                    if not ready.is_set():
                        tunnels = await sandbox.tunnels.aio(timeout=TUNNEL_TIMEOUT_S)
                        self._engine = _EngineClient(tunnels[ENGINE_PORT].url, token)
                        ready.set()
                        events.put(("ready", None))
                elif line.startswith("phase: "):
                    if not ready.is_set() and (phase := _plain(line[7:], 80)):
                        events.put(("phase", (time.monotonic(), phase)))
                elif line.startswith("stopped: "):
                    if not ready.is_set():
                        raise EngineStartError(STARTUP_FAILURE_REASON)
                    return f"engine stopped: {_plain(line[9:])}"
                elif line.startswith("error: "):
                    failure = _engine_failure(model, line[7:])
                    if isinstance(failure, (license.TokenRejectedError, license.LicenseNotAcceptedError)):
                        license.invalidate_pass(model, hf_token)
                    raise failure
            if not ready.is_set():
                raise EngineStartError("the engine exited before it was ready")
            return "the engine ended the session"

        async def stop_sandbox() -> None:
            for helper in helpers:
                helper.cancel()
            await asyncio.gather(*helpers, return_exceptions=True)
            if sandbox is None:
                return
            # Leaving the Modal app does not stop a Sandbox: stop it and wait for Modal
            # to confirm, so the GPUs are known to be released.
            try:
                await asyncio.wait_for(sandbox.terminate.aio(wait=True), timeout=TERMINATE_TIMEOUT_S)
                self._sandbox_unconfirmed.clear()
            except asyncio.TimeoutError:
                self._terminate_error = TimeoutError("timed out waiting for Modal to stop the engine")
            except Exception as exc:
                self._terminate_error = exc

        try:
            try:
                sandbox = await self._create_sandbox(create)
                self._sandbox_unconfirmed.set()
                helpers = [asyncio.ensure_future(keep_alive()), asyncio.ensure_future(drain_stderr())]
                self._end_engine(await follow())
            except Exception as exc:
                # Reported before the Sandbox is stopped, so the user is not kept waiting.
                self._report_failure(exc, events, ready)
        finally:
            # Not interruptible: an interrupt that arrives while the Sandbox is being
            # stopped must not leave the stop unconfirmed.
            await _uninterrupted(stop_sandbox())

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
        import modal
        from modal._utils.async_utils import synchronizer

        if stop_event.is_set():
            return
        if not hf_token:
            raise license.NoTokenError(license.no_token_screen(model))

        context = tempfile.TemporaryDirectory(prefix="flopsmaxx-engine-")
        try:
            # The engine is checked against its pinned SHA-256 before Modal sees it.
            dockerfile = engine_files.build_context(model, Path(context.name))
            image = modal.Image.from_dockerfile(dockerfile, context_dir=Path(context.name))
        except BaseException:
            context.cleanup()
            raise

        app = modal.App(f"flopsmaxx-{model.name}")
        volume = modal.Volume.from_name(model.volume_name, create_if_missing=True, version=2)
        token = secrets.token_hex(32)
        secret = modal.Secret.from_dict({
            "HF_TOKEN": hf_token,
            "FLOPSMAXX_LICENSE_EXPIRES_AT": str(license_expires_at),
            "FLOPSMAXX_TOKEN": token,
        })

        def check_allowance() -> None:
            if time.time() > license_expires_at:
                raise license.HuggingFaceUnreachableError(license.unreachable_screen(True))

        def create_sandbox():
            return modal.Sandbox.create.aio(
                ENGINE_PATH,
                "--ngpus", str(model.ngpus),
                "--size", model.size_str,
                "--idle-seconds", str((idle_minutes + SCALEDOWN_MARGIN_MINUTES) * 60),
                "--port", str(ENGINE_PORT),
                app=app,
                image=image,
                gpu=f"{model.gpu_type}:{model.ngpus}",
                cpu=model.cpus,
                memory=model.memory_mib,
                volumes={"/weights": volume},
                secrets=[secret],
                encrypted_ports=[ENGINE_PORT],
                timeout=SESSION_TIMEOUT_S,
                idle_timeout=SANDBOX_IDLE_TIMEOUT_S,
                client=self._client,
            )

        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        driver_started = threading.Event()
        ready = threading.Event()
        self._disconnect_acknowledged.clear()
        self._sandbox_unconfirmed.clear()
        self._stop_error = None
        self._terminate_error = None
        self._stopped_reason = None
        self._engine = None
        self._model = model
        self._on_engine_stopped = on_engine_stopped

        async def _run_app() -> None:
            loop = asyncio.get_running_loop()
            task = asyncio.current_task()
            assert task is not None
            cancel = task.cancel
            self._cancel_driver = lambda: loop.call_soon_threadsafe(cancel)
            driver_started.set()
            entered = False
            try:
                async with (
                    _limit_disconnect(self._client, self._disconnect_acknowledged),
                    app.run.aio(client=self._client),
                ):
                    entered = True
                    try:
                        check_allowance()
                        # Builds the image in the user's workspace; later starts reuse it.
                        await image.build.aio(app)
                        check_allowance()
                        events.put(("allocating", time.monotonic()))
                        await self._session(create_sandbox, model, token, hf_token, events, ready)
                    except asyncio.CancelledError:
                        return
                    except Exception as exc:
                        self._report_failure(exc, events, ready)
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        pass
            except (asyncio.CancelledError, Exception) as exc:
                if entered or any(
                    frame.f_globals.get("__name__") == "modal.runner"
                    and frame.f_code.co_name == "_disconnect"
                    for frame, _ in walk_tb(exc.__traceback__)
                ):
                    self._stop_error = (
                        RuntimeError("Modal disconnect was cancelled")
                        if isinstance(exc, asyncio.CancelledError)
                        else exc
                    )
                if not entered and not isinstance(exc, asyncio.CancelledError):
                    if not stop_event.is_set():
                        self._end_engine(STARTUP_FAILURE_REASON)
                    events.put(("entry_error", exc))
            finally:
                context.cleanup()

        driver = threading.Thread(
            target=synchronizer.wrap(_run_app), name="flopsmaxx-startup", daemon=True
        )
        driver.start()
        self._driver = driver
        driver_started.wait()

        startup_deadline: float | None = None
        wait_start: float | None = None
        next_progress = 0.0

        while True:
            try:
                kind, value = events.get(timeout=0.25)
            except queue.Empty:
                kind = None
            if stop_event.is_set():
                return
            if startup_deadline is not None and time.monotonic() >= startup_deadline:
                raise EngineStartupTimeout(f"engine startup timed out after {STARTUP_TIMEOUT_S} seconds")
            if kind is None:
                if wait_start is not None and startup_deadline is None:
                    now = time.monotonic()
                    elapsed = now - wait_start
                    if elapsed >= gpu_timeout_s:
                        raise GpuTimeoutError(
                            f"timed out waiting for {model.gpu_str} GPUs after "
                            f"{int(gpu_timeout_s // 60)} minutes"
                        )
                    if now >= next_progress:
                        on_gpu_wait(elapsed)
                        next_progress = now + gpu_progress_interval_s
                continue

            if kind == "allocating":
                wait_start = value
                next_progress = wait_start + gpu_progress_interval_s
                on_gpu_wait(0.0)
            elif kind == "phase":
                received_at, phase = value
                if startup_deadline is None:
                    startup_deadline = received_at + STARTUP_TIMEOUT_S
                on_phase(phase)
            elif kind == "ready":
                return
            elif kind in ("entry_error", "error"):
                if startup_deadline is None and _is_gpu_rejection(value, model.gpu_type):
                    raise GpuTimeoutError(f"could not allocate {model.gpu_str} GPUs") from None
                if isinstance(value, license.LicenseCheckError):
                    raise value
                raise EngineStartError(STARTUP_FAILURE_REASON) from None

    def check_running(self) -> bool:
        """Return True for an active session or raise EngineStoppedError."""
        if self._stopped_reason is not None:
            raise EngineStoppedError(self._stopped_reason)
        if self._engine is None:
            raise EngineStoppedError("remote engine is not running")
        return True

    def generate(self, prompt: str, seed: int | None) -> bytes:
        """Ask the engine in the user's own Modal Sandbox for one image."""
        self.check_running()
        engine, model = self._engine, self._model
        assert engine is not None and model is not None
        if seed is not None and seed < 0:
            seed += 2**64  # The engine takes seeds as unsigned 64-bit integers.
        began = time.monotonic()
        try:
            status, timing, body = engine.generate(prompt, seed, model)
        except TimeoutError:
            raise EngineStoppedError(self._end_engine("image generation timed out")) from None
        except (OSError, http.client.HTTPException):
            self.check_running()
            raise EngineUnavailableError("could not reach the engine through Modal") from None
        if status == 200:
            return GeneratedImage(body, _server_timing(timing, time.monotonic() - began))
        reason = _error_text(body)
        if status == 400:
            raise InvalidGenerationRequest(reason or "the engine refused the prompt")
        if status == 413:
            raise InvalidGenerationRequest("the prompt is too long")
        if status == 503:
            # The engine queues requests and never answers 503; Modal's tunnel can.
            raise EngineUnavailableError("the engine did not answer (HTTP 503)")
        raise RuntimeError(f"image generation failed ({reason})" if reason else "image generation failed")

    def stop(self) -> None:
        driver = self._driver
        if driver is not None:
            cancel = self._cancel_driver
            if driver.is_alive() and cancel is not None:
                try:
                    cancel()
                except RuntimeError:
                    pass
            driver.join(timeout=TERMINATE_TIMEOUT_S + SHUTDOWN_TIMEOUT_S)
            if driver.is_alive() and (
                self._sandbox_unconfirmed.is_set() or not self._disconnect_acknowledged.is_set()
            ):
                raise TimeoutError("timed out waiting for Modal to disconnect")
            self._driver = None
            engine, self._engine = self._engine, None
            if engine is not None:
                engine.close()
        # The GPUs are in the Sandbox, so an unconfirmed stop is always reported.
        if self._terminate_error is not None:
            raise self._terminate_error
        if self._sandbox_unconfirmed.is_set():
            raise RuntimeError("Modal did not confirm termination of the pending Sandbox")
        if self._stop_error is not None and not self._disconnect_acknowledged.is_set():
            raise self._stop_error
