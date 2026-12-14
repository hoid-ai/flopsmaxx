"""A CPU stand-in for the engine executable, for tests only.

It follows the engine's contract with the client: the same command line, environment,
output lines, keep-alive on stdin and HTTP routes. Instead of running the model it
draws a flat-colour PNG of the requested size. Tests use it two ways:

- `EngineServer` runs the HTTP part in a thread, with switches for failures.
- `python fake_engine.py --ngpus 2 --size 1024x1024 --idle-seconds 1200 --port N` is a
  whole engine process, started by a test in place of the Modal Sandbox.
"""
from __future__ import annotations

import hmac
import json
import os
import struct
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_TOKENS = 640
MAX_BODY_BYTES = 1024 * 1024
SERVER_TIMING = "gen;dur=12.5, png;dur=3.0"


def png(width: int, height: int, shade: int) -> bytes:
    row = b"\x00" + bytes((shade, 64, 255 - shade)) * width
    raw = zlib.compress(row * height, 1)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args) -> None:
        pass

    def _send(self, status: int, body: bytes, content_type: str, headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def _authorized(self) -> bool:
        engine: EngineServer = self.server.engine
        given = self.headers.get("Authorization", "")
        if hmac.compare_digest(given, f"Bearer {engine.token}"):
            return True
        engine.unauthorized += 1
        self._json(401, {"error": "unauthorized"})
        return False

    def do_GET(self) -> None:
        engine: EngineServer = self.server.engine
        if not self._authorized():
            return
        if self.path != "/health":
            self._json(404, {"error": "not found"})
            return
        self._json(200, {"status": "ready", "width": engine.width, "height": engine.height,
                         "ngpus": engine.ngpus})

    def do_POST(self) -> None:
        engine: EngineServer = self.server.engine
        if self.headers.get("Content-Length") is None:
            self._json(411, {"error": "length required"})
            return
        length = int(self.headers["Content-Length"])
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            self._json(413, {"error": "request too large"})
            return
        body = self.rfile.read(length)
        if not self._authorized():
            return
        if self.path != "/generate":
            self._json(404, {"error": "not found"})
            return
        try:
            payload = json.loads(body)
            prompt, seed = payload["prompt"], payload["seed"]
            if set(payload) != {"prompt", "seed"} or not isinstance(prompt, str):
                raise ValueError
            if seed is not None and not (isinstance(seed, int) and 0 <= seed < 2**64):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self._json(400, {"error": "bad request", "detail": "expected {prompt, seed}"})
            return
        engine.calls.append((prompt, seed))
        engine.last_work = time.monotonic()
        if engine.hold.is_set():
            engine.holding.set()
            engine.release.wait(timeout=30)
        answer = engine.answers.pop(0) if engine.answers else None
        if answer in ("short_body", "slow_body"):
            image = png(engine.width, engine.height, 0)
            self.close_connection = True
            self.send_response(200)
            self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(image) + int(answer == "short_body")))
            self.end_headers()
            if answer == "short_body":
                self.wfile.write(image)
            else:
                try:
                    for offset in range(0, len(image), 1024):
                        self.wfile.write(image[offset:offset + 1024])
                        time.sleep(0.04)
                except OSError:
                    pass
            return
        if answer == "drop":
            self.close_connection = True
            self.connection.shutdown(2)
            return
        if answer is not None:
            status, payload = answer
            if isinstance(payload, bytes):
                self._send(status, payload, "image/png", {"Server-Timing": SERVER_TIMING})
            else:
                self._json(status, payload)
            return
        if engine.fail_generation:
            self._json(500, {"error": "generation failed"})
            engine.failed.set()
            return
        # The real engine counts tokens of the templated prompt; words stand in for them here.
        count = len(prompt.split())
        if count > MAX_TOKENS:
            self._json(400, {"error": "prompt too long",
                             "detail": f"{count} tokens; the limit is {MAX_TOKENS}"})
            return
        image = png(engine.width, engine.height, (seed or 0) % 256)
        self._send(200, image, "image/png", {"Server-Timing": engine.server_timing})
        engine.last_work = time.monotonic()


class EngineServer:
    """The engine's HTTP server on a loopback port."""

    def __init__(self, token: str, width: int = 1024, height: int = 1024, ngpus: int = 2, port: int = 0):
        self.token, self.width, self.height, self.ngpus = token, width, height, ngpus
        self.calls: list[tuple[str, int | None]] = []
        # Scripted answers, used before the normal one: "drop", or (status, bytes or dict).
        self.answers: list = []
        self.unauthorized = 0
        self.server_timing = SERVER_TIMING
        self.hold, self.holding, self.release = threading.Event(), threading.Event(), threading.Event()
        # Set by FAKE_ENGINE_FAULT=generation-fails once a request has failed inside the engine.
        self.fail_generation = os.environ.get("FAKE_ENGINE_FAULT") == "generation-fails"
        self.failed = threading.Event()
        self.last_work = time.monotonic()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self._httpd.daemon_threads = True
        self._httpd.engine = self
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.release.set()
        self._httpd.shutdown()
        self._httpd.server_close()


def main(argv: list[str]) -> int:
    def say(line: str) -> None:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    options = dict(zip(argv[::2], argv[1::2]))
    if len(argv) != 8 or set(options) != {"--ngpus", "--size", "--idle-seconds", "--port"}:
        say("error: unknown arguments")
        return 1
    ngpus, idle_seconds = int(options["--ngpus"]), float(options["--idle-seconds"])
    width, height = (int(side) for side in options["--size"].split("x"))
    token = os.environ.get("FLOPSMAXX_TOKEN", "")
    if len(token) != 64 or not os.environ.get("HF_TOKEN"):
        say("error: missing token")
        return 1
    if time.time() > float(os.environ["FLOPSMAXX_LICENSE_EXPIRES_AT"]):
        say("error: license: Hugging Face licence check expired")
        return 1
    fault = os.environ.get("FAKE_ENGINE_FAULT", "")
    keepalive_s = float(os.environ.get("FAKE_ENGINE_KEEPALIVE_S", "120"))

    last_beat = [time.monotonic()]

    def read_keepalives() -> None:
        for _line in sys.stdin:  # any line counts; a closed stdin sends nothing more
            last_beat[0] = time.monotonic()

    threading.Thread(target=read_keepalives, daemon=True).start()

    say("phase: verifying model")
    say("phase: preparing weights")
    if fault in ("license-401", "license-403"):
        say(f"error: license: Hugging Face licence check failed (HTTP {fault[-3:]})")
        return 1
    say("progress: 1/3 files")
    say("phase: loading kernels")
    if fault == "start":
        say("error: the GPU reported a fault")
        return 1
    say("phase: loading weights")
    say("phase: warming up")
    engine = EngineServer(token, width, height, ngpus, port=int(options["--port"]))
    say("ready")
    try:
        while True:
            time.sleep(0.02)
            now = time.monotonic()
            if now - last_beat[0] > keepalive_s:
                say("stopped: client gone")
                return 0
            if idle_seconds and now - engine.last_work > idle_seconds:
                say("stopped: idle")
                return 0
            if engine.failed.is_set():
                say("error: generation failed: the GPU reported a fault")
                return 1
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
