"""Tests for flopsmaxx local HTTP API contract (no GPU required)."""
from __future__ import annotations

import base64
import http.client
import json
import select
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from flopsmaxx.models import FLUX3_KLEIN
from flopsmaxx.server import EngineStoppedError, EngineUnavailableError, LocalServer, ServerState

FAKE_PNG = b"\x89PNG\r\n\x1a\n0123456789"


def _request(
    url: str,
    method: str = "GET",
    body: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    headers.update(extra_headers or {})
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


def test_health_and_503_before_ready() -> None:
    state = ServerState(FLUX3_KLEIN)
    server = LocalServer(0, state, lambda prompt, seed: FAKE_PNG)
    server.start()
    try:
        status, _, raw = _request(f"{server.url}/health")
        assert status == 200
        assert json.loads(raw) == {"status": "starting", "phase": "authenticating with Modal"}

        state.set_phase("loading weights")
        status, _, raw = _request(f"{server.url}/health")
        assert status == 200
        assert json.loads(raw) == {"status": "starting", "phase": "loading weights"}

        for path in ("/generate", "/v1/images/generations"):
            status, headers, raw = _request(
                f"{server.url}{path}",
                method="POST",
                body=b'{"prompt":"a lighthouse at dusk"}',
            )
            assert status == 503
            assert headers.get("Retry-After") == "5"
            assert json.loads(raw) == {
                "error": "not ready",
                "phase": "loading weights",
            }

        state.set_ready()
        status, _, raw = _request(f"{server.url}/health")
        assert status == 200
        assert json.loads(raw) == {
            "status": "ready",
            "model": "flux3-klein",
            "ngpus": 2,
        }
    finally:
        server.stop()


def test_generate_and_openai_routes_and_size_validation() -> None:
    calls: list[tuple[str, int | None]] = []

    def _fake_gen(prompt: str, seed: int | None) -> bytes:
        calls.append((prompt, seed))
        return FAKE_PNG

    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, _fake_gen)
    server.start()
    try:
        # POST /generate returns raw PNG bytes
        status, headers, raw = _request(
            f"{server.url}/generate",
            method="POST",
            body=json.dumps({"prompt": "a lighthouse at dusk", "seed": 42}).encode(),
        )
        assert status == 200
        assert headers.get("Content-Type") == "image/png"
        assert raw == FAKE_PNG
        assert calls[-1] == ("a lighthouse at dusk", 42)

        # POST /v1/images/generations returns OpenAI b64_json shape
        status, headers, raw = _request(
            f"{server.url}/v1/images/generations",
            method="POST",
            body=json.dumps(
                {"prompt": "mountain dawn", "size": "1024x1024"}
            ).encode(),
        )
        assert status == 200
        assert headers.get("Content-Type") == "application/json"
        data = json.loads(raw)
        assert isinstance(data["created"], int)
        assert len(data["data"]) == 1
        assert base64.b64decode(data["data"][0]["b64_json"]) == FAKE_PNG

        for path in ("/generate", "/v1/images/generations"):
            url = server.url + path
            for size_fields in (
                {"size": "2048x2048"}, {"size": None},
                {"width": 1024}, {"height": 1024.0}, {"height": None},
                {"size": "1024x1024", "width": 1024, "height": 1024},
            ):
                body = json.dumps({"prompt": "x", **size_fields}).encode()
                status, _, raw = _request(url, "POST", body)
                if size_fields == {"size": None}:
                    assert status == 200
                    continue
                assert status == 400
                error = json.loads(raw)["error"]
                if path == "/v1/images/generations":
                    assert error["param"] == "size"
                    error = error["message"]
                assert error == "size is fixed at 1024x1024"
        assert len(calls) == 4

        # Missing prompt is refused
        status, _, raw = _request(
            f"{server.url}/generate",
            method="POST",
            body=b"{}",
        )
        assert status == 400
        assert "prompt" in json.loads(raw)["error"]
    finally:
        server.stop()


def test_concurrent_requests_are_queued_one_at_a_time() -> None:
    active = 0
    max_active = 0
    lock = threading.Lock()

    def _slow_gen(prompt: str, seed: int | None) -> bytes:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        return FAKE_PNG

    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, _slow_gen)
    server.start()
    try:
        results: list[int] = []

        def _worker() -> None:
            status, _, raw = _request(
                f"{server.url}/generate",
                method="POST",
                body=b'{"prompt":"concurrent test"}',
            )
            assert raw == FAKE_PNG
            results.append(status)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        assert results == [200, 200]
        assert max_active == 1
    finally:
        server.stop()

def test_both_routes_validate_access_and_seed_before_gpu_work() -> None:
    calls: list[int | None] = []

    def generate(_prompt, seed):
        calls.append(seed)
        return FAKE_PNG

    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, generate)
    server.start()
    try:
        other_port = 8000 if server.port != 8000 else 8001
        for path in ("/generate", "/v1/images/generations"):
            url = server.url + path
            for headers, expected in (
                ({"Host": "example.org"}, 403),
                ({"Host": "localhost:1"}, 403),
                ({"Host": f"[::1]:{server.port}"}, 403),
                ({"Host": f"[::1]:{server.port}", "Origin": f"http://[::1]:{server.port}"}, 403),
                ({"Origin": "https://example.org"}, 403),
                ({"Origin": "http://localhost@evil.example"}, 403),
                ({"Host": f"localhost:{server.port}", "Origin": f"http://[::1]:{other_port}"}, 403),
                ({"Origin": f"http://127.0.0.1:{other_port}"}, 403),
                ({"Origin": f"http://localhost:{server.port}"}, 403),
                ({"Origin": f"https://127.0.0.1:{server.port}"}, 403),
                ({"Origin": "null", "Content-Type": "application/x-www-form-urlencoded"}, 403),
            ):
                assert _request(url, "POST", b'{"prompt":"test"}', headers)[0] == expected
            for seed in (-9223372036854775809, 18446744073709551616):
                body = json.dumps({"prompt": "test", "seed": seed}).encode()
                assert _request(url, "POST", body)[0] == 400
            for seed in (-9223372036854775808, 18446744073709551615):
                body = json.dumps({"prompt": "test", "seed": seed}).encode()
                assert _request(
                    url, "POST", body, {"Origin": f"http://localhost:{server.port}",
                                        "Host": f"localhost:{server.port}",
                                        "Content-Type": "application/x-www-form-urlencoded"}
                )[0] == 200
        assert calls == [-9223372036854775808, 18446744073709551615] * 2
    finally:
        server.stop()


def test_openai_contract_rejects_incompatible_fields() -> None:
    calls = []

    def generate(prompt, seed):
        calls.append((prompt, seed))
        return FAKE_PNG

    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, generate)
    server.start()
    url = f"{server.url}/v1/images/generations"
    try:
        for field, value in (
            ("n", 2), ("n", True),
            ("model", {}), ("model", []), ("model", 1), ("model", 1.5), ("model", True),
            ("user", {}), ("user", []), ("user", 1), ("user", False),
            ("safety_identifier", {}), ("safety_identifier", []),
            ("safety_identifier", 1), ("safety_identifier", True),
            ("output_format", "jpeg"), ("response_format", "url"),
            ("stream", True), ("stream", 0), ("partial_images", 1),
            ("partial_images", False), ("background", "transparent"), ("quality", "high"),
            ("moderation", "low"), ("output_compression", 75),
            ("style", "vivid"), ("complexity", "high"), ("frame_count", 3),
            ("frame_duration_ms", 100), ("svg", {}), ("unknown_field", None),
        ):
            body = json.dumps({"prompt": "test", field: value}).encode()
            status, _, raw = _request(url, "POST", body)
            assert status == 400
            error = json.loads(raw)["error"]
            assert error["type"] == "invalid_request_error"
            assert error["param"] == field
        assert calls == []
        defaults = {
            "model": "gpt-image-1", "n": 1, "output_format": "png", "response_format": "b64_json",
            "stream": False, "partial_images": 0, "background": "auto", "quality": "auto",
            "moderation": "auto", "output_compression": 100,
        }
        for options in (
            {},
            {"model": "gpt-image-1", "user": "sdk-user", "safety_identifier": "sdk-safety"},
            dict.fromkeys((
                "n", "stream", "size", "quality", "background", "moderation",
                "output_compression", "output_format", "response_format", "partial_images",
                "seed", "model", "user", "safety_identifier",
            )),
            defaults,
        ):
            body = json.dumps({"prompt": "test", **options}).encode()
            status, _, raw = _request(url, "POST", body)
            assert status == 200
            assert [
                base64.b64decode(item["b64_json"]) for item in json.loads(raw)["data"]
            ] == [FAKE_PNG]
        assert calls == [("test", None)] * 4
    finally:
        server.stop()


def test_health_reports_cached_generation_failure() -> None:
    def generate(_prompt, _seed):
        raise EngineStoppedError("worker lost")

    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, generate)
    server.start()
    try:
        assert _request(f"{server.url}/generate", "POST", b'{"prompt":"test"}')[0] == 503
        status, _, raw = _request(f"{server.url}/health")
        assert status == 200
        assert json.loads(raw) == {"status": "error", "error": "worker lost"}
        assert state.fatal_event.is_set()
    finally:
        server.stop()


def test_admitted_request_blocks_idle_shutdown():
    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    assert state.begin_request() is None
    assert not state.stop_if_idle(0)
    state.end_request()
    assert state.stop_if_idle(0)
    assert state.begin_request() == ("stopping", "", None)


@pytest.mark.parametrize("route", ["/generate", "/v1/images/generations"])
def test_unreachable_engine_answers_503_and_a_later_request_succeeds(route):
    outage = [True]

    def generate(_prompt, _seed):
        if outage[0]:
            outage[0] = False
            raise EngineUnavailableError("could not reach the engine through Modal")
        return FAKE_PNG

    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, generate)
    server.start()
    try:
        status, headers, raw = _request(f"{server.url}{route}", "POST", b'{"prompt":"test"}')
        assert status == 503
        assert headers["Retry-After"] == "5"
        assert json.loads(raw) == {"error": "engine unavailable",
                                   "detail": "could not reach the engine through Modal"}
        assert state.snapshot() == ("ready", "", None)
        assert _request(f"{server.url}{route}", "POST", b'{"prompt":"test"}')[0] == 200
    finally:
        server.stop()


@pytest.mark.parametrize("route", ["/generate", "/v1/images/generations"])
def test_engine_error_is_a_500_without_retry_advice(route):
    def generate(_prompt, _seed):
        raise RuntimeError("CUDA error: out of memory")

    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, generate)
    server.start()
    try:
        status, headers, raw = _request(f"{server.url}{route}", "POST", b'{"prompt":"test"}')
        assert status == 500
        assert "Retry-After" not in headers
        assert json.loads(raw) == {"error": "CUDA error: out of memory"}
        assert state.snapshot() == ("ready", "", None)
    finally:
        server.stop()


def test_both_routes_return_400_on_decoder_limits() -> None:
    calls = []

    def generate(prompt, seed):
        calls.append((prompt, seed))
        return FAKE_PNG

    bodies = (
        b'{"prompt":"test","seed":' + b"9" * 5000 + b"}",
        b'{"prompt":"test","seed":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}",
        b'{"prompt":"\xff"}',
    )
    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, generate)
    server.start()
    try:
        for path in ("/generate", "/v1/images/generations"):
            for body in bodies:
                status, _, raw = _request(server.url + path, "POST", body)
                assert status == 400
                assert "error" in json.loads(raw)
        assert calls == []
    finally:
        server.stop()



@pytest.mark.parametrize(
    ("path", "fail"),
    [("/generate", False), ("/v1/images/generations", False), ("/generate", True)],
)
def test_disconnected_client_does_not_log_a_traceback(path, fail, capsys, monkeypatch):
    generating = threading.Event()
    release = threading.Event()
    connection_closed = threading.Event()
    original_shutdown = ThreadingHTTPServer.shutdown_request

    def shutdown_request(server, request):
        original_shutdown(server, request)
        connection_closed.set()

    def generate(prompt, _seed):
        if prompt == "abandoned":
            generating.set()
            assert release.wait(timeout=5)
            if fail:
                raise RuntimeError("generation failed")
        return FAKE_PNG

    monkeypatch.setattr(ThreadingHTTPServer, "shutdown_request", shutdown_request)
    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, generate)
    server.start()
    try:
        body = b'{"prompt":"abandoned"}'
        with socket.create_connection(("127.0.0.1", server.port), timeout=5) as conn:
            conn.sendall(
                f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{server.port}\r\n"
                f"Content-Length: {len(body)}\r\n\r\n".encode() + body
            )
            assert generating.wait(timeout=5)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))

        release.set()
        assert connection_closed.wait(timeout=5)
        assert capsys.readouterr().err == ""
        assert _request(f"{server.url}/generate", "POST", b'{"prompt":"keep going"}')[2] == FAKE_PNG
    finally:
        release.set()
        server.stop()



@pytest.mark.parametrize("path", ["/generate", "/v1/images/generations"])
def test_truncated_body_rejects_even_complete_json(path):
    calls = []

    def generate(prompt, seed):
        calls.append((prompt, seed))
        return FAKE_PNG

    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, generate)
    server.start()
    try:
        body = b'{"prompt":"test"}'
        with socket.create_connection(("127.0.0.1", server.port), timeout=5) as conn:
            conn.sendall(
                f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{server.port}\r\n"
                f"Content-Length: {len(body) + 1}\r\n\r\n".encode() + body
            )
            conn.shutdown(socket.SHUT_WR)
            with http.client.HTTPResponse(conn) as response:
                response.begin()
                assert response.status == 400
                error = json.load(response)["error"]
                if path == "/v1/images/generations":
                    assert error["type"] == "invalid_request_error"
                    error = error["message"]
                assert error == "incomplete request body"
        assert calls == []
        assert _request(server.url + path, "POST", body + b" ")[0] == 200
        assert calls == [("test", None)]
    finally:
        server.stop()



@pytest.mark.parametrize("path", ["/generate", "/v1/images/generations"])
def test_not_ready_response_waits_for_upload_without_admitting_request(path):
    checked_readiness = threading.Event()
    calls = []

    class StartingState(ServerState):
        def snapshot(self):
            result = super().snapshot()
            checked_readiness.set()
            return result

    def generate(prompt, seed):
        calls.append((prompt, seed))
        return FAKE_PNG

    state = StartingState(FLUX3_KLEIN)
    server = LocalServer(0, state, generate)
    server.start()
    try:
        body = b'{"prompt":"test"}' + b" " * (4 * 1024 * 1024)
        with socket.create_connection(("127.0.0.1", server.port), timeout=5) as conn:
            conn.sendall(
                f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{server.port}\r\n"
                f"Content-Length: {len(body)}\r\n\r\n".encode()
            )
            assert checked_readiness.wait(timeout=5)
            assert not select.select([conn], [], [], 0.1)[0]
            state.set_ready()
            conn.sendall(body)
            with http.client.HTTPResponse(conn) as response:
                response.begin()
                assert response.status == 503
                assert response.headers["Retry-After"] == "5"
                assert response.headers["Connection"] == "close"
                assert json.load(response) == {
                    "error": "not ready", "phase": "authenticating with Modal"
                }
        assert calls == []
        assert _request(server.url + path, "POST", b'{"prompt":"test"}')[0] == 200
        assert calls == [("test", None)]
    finally:
        server.stop()


@pytest.mark.parametrize("path", ["/generate", "/v1/images/generations"])
@pytest.mark.parametrize("expect_continue", [True, False])
def test_not_ready_response_arrives_without_a_complete_upload(path, expect_continue):
    state = ServerState(FLUX3_KLEIN)
    server = LocalServer(0, state, lambda *_: pytest.fail("unexpected generation"))
    server.start()
    try:
        with socket.create_connection(
            ("127.0.0.1", server.port), timeout=1 if expect_continue else 4
        ) as conn:
            expect = "Expect: 100-continue\r\n" if expect_continue else ""
            partial_body = "" if expect_continue else "{"
            conn.sendall(
                f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{server.port}\r\n"
                f"Content-Length: 100\r\n{expect}\r\n{partial_body}".encode()
            )
            with http.client.HTTPResponse(conn) as response:
                response.begin()
                assert response.status == 503
                assert response.headers["Retry-After"] == "5"
                assert response.headers["Connection"] == "close"
                assert json.load(response)["error"] == "not ready"
    finally:
        server.stop()


def test_raw_generation_rejects_extra_fields_before_gpu_work():
    calls = []

    def generate(prompt, seed):
        calls.append((prompt, seed))
        return FAKE_PNG

    state = ServerState(FLUX3_KLEIN)
    state.set_ready()
    server = LocalServer(0, state, generate)
    server.start()
    url = f"{server.url}/generate"
    try:
        for field, value in (("n", 2), ("model", "gpt-image-1"), ("stream", False), ("unknown", None)):
            body = json.dumps({"prompt": "test", field: value}).encode()
            status, _, raw = _request(url, "POST", body)
            assert status == 400
            assert json.loads(raw) == {"error": f"unsupported field: {field}"}
        assert calls == []
        status, _, raw = _request(url, "POST", b'{"prompt":"test","seed":42,"size":null}')
        assert (status, raw) == (200, FAKE_PNG)
        assert calls == [("test", 42)]
    finally:
        server.stop()
