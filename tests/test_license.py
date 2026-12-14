"""The Hugging Face token and licence check (screens H1-H4, exit code 6)."""
from __future__ import annotations

import json
import os
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from flopsmaxx import home, license
from flopsmaxx.models import FLUX3_KLEIN

MODEL_FILE = "/black-forest-labs/flux-3-image-klein/resolve/3b767ff9b5261d71645e2ec49d87d298d955238d/config.json"


class FakeHub:
    """Hugging Face's two answers: whose token, and may it read the model file."""

    def __init__(self) -> None:
        self.accounts = {"hf_alice": "alice-hf", "hf_bob": "bob-hf"}
        self.accepted = {"hf_alice"}
        self.down = False
        self.truncate = False
        self.model_status: int | None = None  # override for the model file
        self.requests: list[tuple[str, str, str]] = []
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def _token(self) -> str:
                return self.headers.get("Authorization", "").removeprefix("Bearer ")

            def _reply(self, status: int, body: bytes = b"", headers: dict | None = None) -> None:
                self.send_response(status)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_GET(self):
                hub.requests.append(("GET", self.path, self._token()))
                if hub.down:
                    return self._reply(503)
                if self.path != "/api/whoami-v2":
                    return self._reply(404)
                name = hub.accounts.get(self._token())
                if name is None:
                    return self._reply(401, b'{"error":"Invalid username or password."}')
                if hub.truncate:
                    self.send_response(200)
                    self.send_header("Content-Length", "100")
                    self.end_headers()
                    self.wfile.write(b'{"name":')
                    return
                self._reply(200, json.dumps({"name": name, "type": "user"}).encode())

            def do_HEAD(self):
                hub.requests.append(("HEAD", self.path, self._token()))
                if hub.down:
                    return self._reply(503)
                if hub.model_status is not None:
                    return self._reply(hub.model_status)
                if self.path != MODEL_FILE:
                    return self._reply(404)
                if self._token() not in hub.accepted:
                    return self._reply(403, headers={"X-Error-Code": "GatedRepo"})
                # The real hub redirects to its CDN; the check must not follow it.
                self._reply(302, headers={"Location": "http://127.0.0.1:9/cdn"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def hub(tmp_path, monkeypatch):
    fake = FakeHub()
    monkeypatch.setattr(license, "HF_ENDPOINT", fake.url)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    yield fake
    fake.close()


def test_h1_no_token(hub):
    token, source = license.find_token()
    assert (token, source) == (None, "none")
    with pytest.raises(license.NoTokenError) as raised:
        license.check_license(FLUX3_KLEIN, token)
    assert str(raised.value) == (
        "error: no Hugging Face token found\n"
        "flopsmaxx needs a token from an account that has accepted\n"
        "the FLUX 3 Klein license.\n"
        "Fix: flopsmaxx login\n"
        " or: export HF_TOKEN=hf_..."
    )
    assert hub.requests == []


def test_h2_token_rejected(hub):
    with pytest.raises(license.TokenRejectedError) as raised:
        license.check_license(FLUX3_KLEIN, "hf_made_up")
    assert str(raised.value) == (
        "error: Hugging Face rejected the token (not valid or expired)\n"
        "Fix: make a new token at\n"
        "     https://huggingface.co/settings/tokens\n"
        "     then run: flopsmaxx login"
    )
    assert [r[0] for r in hub.requests] == ["GET"]


def test_h3_license_not_accepted_names_the_account(hub):
    with pytest.raises(license.LicenseNotAcceptedError) as raised:
        license.check_license(FLUX3_KLEIN, "hf_bob")
    assert str(raised.value) == (
        'error: FLUX 3 Klein license not accepted by Hugging Face account "bob-hf"\n'
        "Fix: open\n"
        "     https://huggingface.co/black-forest-labs/flux-3-image-klein\n"
        "     accept the license, then run this command again.\n"
        "Fine-grained token? It must be allowed to read gated repos."
    )
    # Only the description of one file is asked for, at the pinned revision; nothing is downloaded.
    assert hub.requests == [
        ("GET", "/api/whoami-v2", "hf_bob"),
        ("HEAD", MODEL_FILE, "hf_bob"),
    ]


@pytest.mark.parametrize("status", [401, 404])
def test_other_refusals_of_the_model_file_also_mean_not_accepted(hub, status):
    hub.model_status = status
    with pytest.raises(license.LicenseNotAcceptedError):
        license.check_license(FLUX3_KLEIN, "hf_alice")


def test_pass_is_saved_privately_and_banner_line(hub):
    result = license.check_license(FLUX3_KLEIN, "hf_alice", now=1000.0)
    assert result == license.LicenseOk(account="alice-hf", expires_at=87400)
    assert license.license_line(FLUX3_KLEIN, result) == (
        "FLUX 3 Klein license: ok (Hugging Face account: alice-hf)"
    )
    (saved,) = home.home_dir().iterdir()
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    assert "hf_alice" not in saved.read_text()  # only a hash of the token


def test_h4_unreachable_within_24_hours_starts_with_age(hub):
    license.check_license(FLUX3_KLEIN, "hf_alice", now=1000.0)
    hub.down = True
    result = license.check_license(FLUX3_KLEIN, "hf_alice", now=1000.0 + 3 * 3600 + 120)
    assert result.account == "alice-hf"
    assert license.license_line(FLUX3_KLEIN, result) == (
        "FLUX 3 Klein license: ok (checked 3h ago; Hugging Face\n  unreachable now)"
    )


def test_h4_unreachable_after_24_hours_refuses(hub):
    license.check_license(FLUX3_KLEIN, "hf_alice", now=1000.0)
    hub.down = True
    with pytest.raises(license.HuggingFaceUnreachableError) as raised:
        license.check_license(FLUX3_KLEIN, "hf_alice", now=1000.0 + 24 * 3600 + 1)
    assert str(raised.value) == (
        "error: could not reach Hugging Face to check the license\n"
        "The last successful check is older than 24 hours.\n"
        "Nothing was started. Try again in a minute."
    )


def test_h4_unreachable_without_any_pass_refuses(hub):
    hub.down = True
    with pytest.raises(license.HuggingFaceUnreachableError) as raised:
        license.check_license(FLUX3_KLEIN, "hf_alice")
    assert str(raised.value).splitlines()[:2] == [
        "error: could not reach Hugging Face to check the license",
        "No check has passed on this machine in the last 24 hours.",
    ]


def test_saved_pass_is_tied_to_the_exact_token(hub):
    license.check_license(FLUX3_KLEIN, "hf_alice", now=1000.0)
    hub.down = True
    with pytest.raises(license.HuggingFaceUnreachableError):
        license.check_license(FLUX3_KLEIN, "hf_bob", now=1001.0)


def test_a_no_from_hugging_face_always_wins_and_drops_the_pass(hub):
    license.check_license(FLUX3_KLEIN, "hf_alice", now=1000.0)
    hub.accepted.clear()  # licence withdrawn
    with pytest.raises(license.LicenseNotAcceptedError):
        license.check_license(FLUX3_KLEIN, "hf_alice", now=1001.0)
    hub.down = True
    with pytest.raises(license.HuggingFaceUnreachableError):
        license.check_license(FLUX3_KLEIN, "hf_alice", now=1002.0)


def test_rate_limit_counts_as_unreachable(hub):
    license.check_license(FLUX3_KLEIN, "hf_alice", now=1000.0)
    hub.model_status = 429
    assert license.check_license(FLUX3_KLEIN, "hf_alice", now=1060.0).offline_age_s == 60.0


def test_env_token_wins_over_saved_token(hub, monkeypatch):
    license.save_token("hf_saved")
    credentials = home.home_dir() / license.CREDENTIALS_FILE
    assert stat.S_IMODE(credentials.stat().st_mode) == 0o600
    assert stat.S_IMODE(os.stat(home.home_dir()).st_mode) == 0o700
    assert license.find_token() == ("hf_saved", "saved")
    monkeypatch.setenv("HF_TOKEN", " hf_env \n")
    assert license.find_token() == ("hf_env", "env")


def test_offline_passes_are_independent_across_tokens(hub):
    hub.accepted.add("hf_bob")
    license.check_license(FLUX3_KLEIN, "hf_alice", now=1000)
    license.check_license(FLUX3_KLEIN, "hf_bob", now=1100)
    hub.down = True
    assert license.check_license(FLUX3_KLEIN, "hf_alice", now=1200).offline_age_s == 200
    assert license.check_license(FLUX3_KLEIN, "hf_bob", now=1200).offline_age_s == 100

    hub.down = False
    hub.accepted.remove("hf_bob")
    with pytest.raises(license.LicenseNotAcceptedError):
        license.check_license(FLUX3_KLEIN, "hf_bob", now=1300)
    hub.down = True
    assert license.check_license(FLUX3_KLEIN, "hf_alice", now=1400).offline_age_s == 400
    with pytest.raises(license.HuggingFaceUnreachableError):
        license.check_license(FLUX3_KLEIN, "hf_bob", now=1400)


def test_truncated_whoami_uses_the_recent_exact_token_pass(hub):
    license.check_license(FLUX3_KLEIN, "hf_alice", now=1000)
    hub.truncate = True
    assert license.check_license(FLUX3_KLEIN, "hf_alice", now=1100).offline_age_s == 100
    with pytest.raises(license.HuggingFaceUnreachableError):
        license.check_license(FLUX3_KLEIN, "hf_bob", now=1100)


@pytest.mark.parametrize("token", ["hf_alice\nhf_bob", "hf_\udcff"])
def test_malformed_token_is_rejected_before_hugging_face_request(hub, token):
    with pytest.raises(license.TokenRejectedError, match="not valid or expired"):
        license.check_license(FLUX3_KLEIN, token)
    assert hub.requests == []


def test_exact_token_keeps_its_fractional_expiry_until_full_twenty_four_hours(hub):
    license.check_license(FLUX3_KLEIN, "hf_alice", now=1000.75)
    hub.down = True
    assert license.check_license(FLUX3_KLEIN, "hf_alice", now=87_400.5).expires_at == 87_400.75
    with pytest.raises(license.HuggingFaceUnreachableError):
        license.check_license(FLUX3_KLEIN, "hf_alice", now=87_400.751)


def test_outage_allowance_starts_when_the_model_probe_succeeds(hub, monkeypatch):
    now = 1000.0
    request = license._request

    def request_with_probe_delay(method, url, token):
        nonlocal now
        result = request(method, url, token)
        if method == "HEAD":
            now += 10.0
        return result

    monkeypatch.setattr(license, "_request", request_with_probe_delay)
    monkeypatch.setattr(license.time, "time", lambda: now)
    passed = license.check_license(FLUX3_KLEIN, "hf_alice")
    assert passed.expires_at == 87_410.0
    hub.down = True
    now = 87_405.0
    assert license.check_license(FLUX3_KLEIN, "hf_alice").expires_at == 87_410.0
    now = 87_410.01
    with pytest.raises(license.HuggingFaceUnreachableError):
        license.check_license(FLUX3_KLEIN, "hf_alice")
