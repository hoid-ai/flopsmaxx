"""Local HTTP server for flopsmaxx (standard library only)."""
from __future__ import annotations

import base64
import errno
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from flopsmaxx.models import ModelSpec

LOOPBACK_HOSTS = ("localhost", "127.0.0.1")


class PortInUseError(RuntimeError):
    """Raised when the requested local TCP port is already bound."""

    def __init__(self, port: int) -> None:
        super().__init__(f"port {port} is already in use")
        self.port = port


class EngineStoppedError(RuntimeError):
    """Raised when the remote engine stops unexpectedly mid-session."""


class EngineUnavailableError(RuntimeError):
    """Raised when the engine cannot take a request right now; the client may retry."""


MAX_GENERATE_BODY = 10 * 1024 * 1024
STARTUP_FAILURE_REASON = "the engine failed to start"


class GeneratedImage(bytes):
    """PNG bytes, with the timing the response reports in its Server-Timing header."""

    server_timing: str

    def __new__(cls, data: bytes, server_timing: str = "") -> "GeneratedImage":
        image = super().__new__(cls, data)
        image.server_timing = server_timing
        return image


class InvalidGenerationRequest(RuntimeError):
    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class ServerState:
    """Thread-safe lifecycle state shared between CLI and HTTP handlers."""

    def __init__(self, model: ModelSpec) -> None:
        self.model = model
        self._lock = threading.Condition(threading.Lock())
        self._publication_lock = threading.Lock()
        self._status = "starting"
        self._phase = "authenticating with Modal"
        self._last_activity = time.monotonic()
        self._in_flight = 0
        self._fatal_error: str | None = None
        self.fatal_event = threading.Event()
        self.generate_lock = threading.Lock()

    def set_phase(self, phase: str) -> bool:
        with self._lock:
            if self._fatal_error is not None:
                return False
            self._status = "starting"
            self._phase = phase
            return True

    def set_ready(self, announce: Callable[[], None] | None = None) -> bool:
        with self._publication_lock:
            with self._lock:
                if self._fatal_error is not None:
                    return False
                self._status = "ready"
                self._phase = ""
                self._last_activity = time.monotonic()
            if announce is not None:
                announce()
            return True

    def set_stopping(self) -> None:
        with self._lock:
            self._status = "stopping"
            self._phase = ""

    def set_fatal_error(self, message: str) -> str:
        with self._publication_lock, self._lock:
            if self._fatal_error is None:
                self._status = "error"
                self._fatal_error = message
                self.fatal_event.set()
            return self._fatal_error

    def _snapshot(self) -> tuple[str, str, str | None]:
        return self._status, self._phase, self._fatal_error

    def snapshot(self) -> tuple[str, str, str | None]:
        with self._lock:
            return self._snapshot()

    def begin_request(self) -> tuple[str, str, str | None] | None:
        with self._lock:
            snapshot = self._snapshot()
            if snapshot[0] != "ready":
                return snapshot
            self._in_flight += 1
            return None

    def end_request(self) -> None:
        with self._lock:
            self._in_flight -= 1
            self._last_activity = time.monotonic()
            if not self._in_flight:
                self._lock.notify_all()

    def wait_for_fatal_responses(self) -> None:
        with self._lock:
            if self._fatal_error is not None:
                self._lock.wait_for(lambda: not self._in_flight, timeout=5.0)

    def _is_idle(self, idle_limit_s: float) -> bool:
        return (self._status == "ready" and not self._in_flight
                and time.monotonic() - self._last_activity >= idle_limit_s)

    def is_idle(self, idle_limit_s: float) -> bool:
        with self._lock:
            return self._is_idle(idle_limit_s)

    def stop_if_idle(self, idle_limit_s: float) -> bool:
        with self._lock:
            if not self._is_idle(idle_limit_s):
                return False
            self._status = "stopping"
            self._phase = ""
            return True


def _validate_seed(payload: dict[str, Any]) -> tuple[int | None, str | None]:
    if "seed" not in payload or payload["seed"] is None:
        return None, None
    seed = payload["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        return None, "seed must be an integer"
    if not -(2**63) <= seed < 2**64:
        return None, "seed must be between -9223372036854775808 and 18446744073709551615"
    return seed, None


def _timing_headers(image: bytes) -> dict[str, str]:
    timing = getattr(image, "server_timing", "")
    return {"Server-Timing": timing} if timing else {}


class _FlopsmaxxHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        state: ServerState,
        generate_fn: Callable[[str, int | None], bytes],
    ) -> None:
        self.state = state
        self.generate_fn = generate_fn
        super().__init__(server_address, _FlopsmaxxRequestHandler)


class _FlopsmaxxRequestHandler(BaseHTTPRequestHandler):
    server: _FlopsmaxxHTTPServer

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress default stderr access logs so CLI output matches the spec.
        return

    def _send_json(
        self,
        status_code: int,
        body: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if headers:
            for k, v in headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _send_png(self, png_bytes: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(png_bytes)))
        for name, value in _timing_headers(png_bytes).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(png_bytes)

    def _body_length(self) -> tuple[int | None, str | None]:
        length_str = self.headers.get("Content-Length")
        if not length_str:
            return None, "request body is required"
        try:
            length = int(length_str)
        except ValueError:
            return None, "invalid Content-Length header"
        if length < 0 or length > MAX_GENERATE_BODY:
            return None, "invalid request body size"
        return length, None

    def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
        length, error = self._body_length()
        if length is None:
            return None, error
        raw = self.rfile.read(length)
        if len(raw) != length:
            return None, "incomplete request body"
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            return None, "invalid JSON body"
        if not isinstance(data, dict):
            return None, "JSON body must be an object"
        return data, None

    def _drain_rejected_upload(self) -> None:
        if self.headers.get("Expect", "").strip().lower() == "100-continue":
            return
        length, _ = self._body_length()
        if not length:
            return
        deadline = time.monotonic() + 2.0
        original_timeout = self.connection.gettimeout()
        try:
            while length:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self.connection.settimeout(remaining)
                chunk = self.rfile.read1(min(length, 64 * 1024))
                if not chunk:
                    return
                length -= len(chunk)
        except TimeoutError:
            return
        finally:
            self.connection.settimeout(original_timeout)

    def _check_ready(self, *, drain_body: bool = False) -> bool:
        snapshot = self.server.state.snapshot()
        if snapshot[0] == "ready":
            return True
        if drain_body:
            self._drain_rejected_upload()
        self._send_not_ready(snapshot)
        return False

    def _send_not_ready(self, snapshot: tuple[str, str, str | None]) -> None:
        status, phase, fatal = snapshot
        if status in ("starting", "stopping"):
            self._send_json(
                503,
                {"error": "not ready", "phase": phase if status == "starting" else status},
                headers={"Retry-After": "5", "Connection": "close"},
            )
            return
        self.connection.settimeout(2.0)
        self._send_json(
            503,
            {"error": "engine stopped", "detail": fatal or "engine stopped"},
            headers={"Connection": "close"},
        )

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/health":
            self._send_json(404, {"error": "not found"})
            return

        status, phase, fatal = self.server.state.snapshot()
        if status == "ready":
            self._send_json(
                200,
                {
                    "status": "ready",
                    "model": self.server.state.model.name,
                    "ngpus": self.server.state.model.ngpus,
                },
            )
        elif status == "starting":
            self._send_json(200, {"status": "starting", "phase": phase})
        elif status == "stopping":
            self._send_json(200, {"status": "stopping"})
        else:
            self._send_json(
                200,
                {"status": "error", "error": fatal or "engine stopped"},
            )

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/generate", "/v1/images/generations"):
            self._send_json(404, {"error": "not found"})
            return
        openai = path == "/v1/images/generations"

        def bad_request(message: str, param: str | None = None, status: int = 400) -> None:
            if openai:
                self._send_json(status, {"error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": param,
                    "code": None,
                }})
            else:
                self._send_json(status, {"error": message})

        port = self.server.server_address[1]
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        allowed_hosts = {f"{host}:{port}" for host in LOOPBACK_HOSTS}
        if port == 80:
            allowed_hosts.update(LOOPBACK_HOSTS)
        host = hosts[0].lower() if len(hosts) == 1 else ""
        api_origin = f"http://{host.removesuffix(':80') if port == 80 else host}"
        if host not in allowed_hosts or (origins and origins != [api_origin]):
            self._send_json(403, {"error": "generation is restricted to loopback"})
            return
        if not self._check_ready(drain_body=True):
            return

        payload, err = self._read_json_body()
        if err is not None or payload is None:
            bad_request(err or "invalid JSON body")
            return
        model = self.server.state.model
        size = model.size_str
        if "width" in payload or "height" in payload or payload.get("size") not in (None, size):
            bad_request(f"size is fixed at {size}", "size")
            return

        if openai:
            ignored_fields = ("model", "user", "safety_identifier")
            options = {
                "n": 1,
                "output_format": "png",
                "response_format": "b64_json",
                "stream": False,
                "partial_images": 0,
                "background": "auto",
                "quality": "auto",
                "moderation": "auto",
                "output_compression": 100,
            }
            for field, value in payload.items():
                if field in ("prompt", "size", "seed"):
                    continue
                if field in ignored_fields:
                    if value is not None and not isinstance(value, str):
                        bad_request(f"{field} must be a string or null", field)
                        return
                    continue
                if field not in options:
                    bad_request(f"unsupported field: {field}", field)
                    return
                expected = options[field]
                if value is not None and (type(value) is not type(expected) or value != expected):
                    bad_request(f"only {field}={json.dumps(expected)} is supported", field)
                    return
        else:
            for field in payload:
                if field not in ("prompt", "seed", "size"):
                    bad_request(f"unsupported field: {field}", field)
                    return

        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            bad_request("prompt is required", "prompt")
            return

        seed, seed_err = _validate_seed(payload)
        if seed_err is not None:
            bad_request(seed_err, "seed")
            return

        try:
            png_bytes = self._run_generate(prompt, seed)
        except InvalidGenerationRequest as exc:
            bad_request(str(exc), "prompt", exc.status)
            return
        if png_bytes is None:
            return
        if openai:
            self._send_json(200, {
                "created": int(time.time()),
                "data": [{"b64_json": base64.b64encode(png_bytes).decode("ascii")}],
            }, headers=_timing_headers(png_bytes))
        else:
            self._send_png(png_bytes)

    def _run_generate(self, prompt: str, seed: int | None) -> bytes | None:
        state = self.server.state
        rejected = state.begin_request()
        if rejected is not None:
            self._send_not_ready(rejected)
            return None
        try:
            with state.generate_lock:
                if not self._check_ready():
                    return None
                try:
                    return self.server.generate_fn(prompt, seed)
                except EngineStoppedError as exc:
                    reason = state.set_fatal_error(str(exc))
                    self._send_not_ready(("error", "", reason))
                except InvalidGenerationRequest:
                    raise
                except EngineUnavailableError as exc:
                    self._send_json(
                        503,
                        {"error": "engine unavailable", "detail": str(exc)},
                        headers={"Retry-After": "5"},
                    )
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
        finally:
            state.end_request()
        return None


class LocalServer:
    """Manages the background local HTTP server bound to 127.0.0.1."""

    def __init__(
        self,
        port: int,
        state: ServerState,
        generate_fn: Callable[[str, int | None], bytes],
    ) -> None:
        self.host = "127.0.0.1"
        self.port = port
        self.state = state
        try:
            self._httpd = _FlopsmaxxHTTPServer((self.host, port), state, generate_fn)
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                raise PortInUseError(port) from exc
            raise
        self.port = self._httpd.server_address[1]
        self._started = False
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="flopsmaxx-http",
            daemon=True,
        )

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        self._thread.start()
        self._started = True

    def stop(self) -> None:
        if self._started:
            self._httpd.shutdown()
            self._thread.join(timeout=5)
            self._started = False
        self._httpd.server_close()
