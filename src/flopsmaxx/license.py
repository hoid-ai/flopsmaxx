"""The Hugging Face token and model licence check that runs before every start.

Two small requests, nothing downloaded:
1. "whose token is this?"  (GET /api/whoami-v2)        -> 401: token rejected
2. "describe one file"     (HEAD on a file of the model) -> 401/403/404: licence not accepted

A pass is saved with its time and a hash of the token. When Hugging Face cannot be
reached, a pass for the same token from the last 24 hours lets the run start. An
answer of "no" from Hugging Face always wins and removes the saved pass.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.client import IncompleteRead

from flopsmaxx import home
from flopsmaxx.models import ModelSpec

TOKENS_URL = "https://huggingface.co/settings/tokens"
CREDENTIALS_FILE = "credentials"
HF_ENDPOINT = "https://huggingface.co"
ALLOWANCE_S = 24 * 3600
REQUEST_TIMEOUT_S = 10.0
# The file whose description proves access; the engine reads it first, too.
PROBE_FILE = "config.json"


class LicenseCheckError(RuntimeError):
    """A licence check failure. str() is the full screen; exit code 6."""


class NoTokenError(LicenseCheckError):
    pass


class TokenRejectedError(LicenseCheckError):
    pass


class LicenseNotAcceptedError(LicenseCheckError):
    pass


class HuggingFaceUnreachableError(LicenseCheckError):
    pass


@dataclass(frozen=True)
class LicenseOk:
    account: str
    # Seconds since the saved pass, when Hugging Face could not be reached now.
    offline_age_s: float | None = None
    expires_at: float = 0


def no_token_screen(model: ModelSpec) -> str:
    return (
        "error: no Hugging Face token found\n"
        "flopsmaxx needs a token from an account that has accepted\n"
        f"the {model.display_name} license.\n"
        "Fix: flopsmaxx login\n"
        " or: export HF_TOKEN=hf_..."
    )


def token_rejected_screen() -> str:
    return (
        "error: Hugging Face rejected the token (not valid or expired)\n"
        "Fix: make a new token at\n"
        f"     {TOKENS_URL}\n"
        "     then run: flopsmaxx login"
    )


def not_accepted_screen(model: ModelSpec, account: str) -> str:
    return (
        f'error: {model.display_name} license not accepted by Hugging Face account "{account}"\n'
        "Fix: open\n"
        f"     {model.license_url}\n"
        "     accept the license, then run this command again.\n"
        "Fine-grained token? It must be allowed to read gated repos."
    )


def unreachable_screen(had_older_pass: bool) -> str:
    why = (
        "The last successful check is older than 24 hours."
        if had_older_pass
        else "No check has passed on this machine in the last 24 hours."
    )
    return (
        "error: could not reach Hugging Face to check the license\n"
        f"{why}\n"
        "Nothing was started. Try again in a minute."
    )


def format_age(seconds: float) -> str:
    minutes = max(0, int(seconds // 60))
    if minutes < 60:
        return f"{minutes}m"
    return f"{minutes // 60}h"


def license_line(model: ModelSpec, result: LicenseOk) -> str:
    if result.offline_age_s is None:
        return f"{model.display_name} license: ok (Hugging Face account: {result.account})"
    return (
        f"{model.display_name} license: ok (checked {format_age(result.offline_age_s)} ago; "
        "Hugging Face\n  unreachable now)"
    )


def find_token() -> tuple[str | None, str]:
    """Return (token, source). HF_TOKEN wins over the token saved by flopsmaxx login."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token, "env"
    saved = home.read_json(CREDENTIALS_FILE) or {}
    token = str(saved.get("hf_token") or "").strip()
    if token:
        return token, "saved"
    return None, "none"


def save_token(token: str) -> None:
    data = home.read_json(CREDENTIALS_FILE) or {}
    data["hf_token"] = token
    home.write_private_json(CREDENTIALS_FILE, data)


def _valid_token_format(token: str) -> bool:
    return re.fullmatch(r"[a-zA-Z0-9_-]+", token) is not None


def _pass_file(model: ModelSpec, token: str) -> str:
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return f"license-{model.name}-{digest}.json"


def _saved_pass(model: ModelSpec, token: str) -> dict | None:
    entry = home.read_json(_pass_file(model, token))
    if entry is None or not isinstance(entry.get("checked_at"), (int, float)):
        return None
    return entry


def _save_pass(model: ModelSpec, token: str, account: str, now: float) -> None:
    home.write_private_json(_pass_file(model, token), {"account": account, "checked_at": now})


def invalidate_pass(model: ModelSpec, token: str) -> None:
    if _valid_token_format(token):
        home.remove(_pass_file(model, token))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # noqa: D401 - urllib hook
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


class _Unreachable(Exception):
    pass


def _request(method: str, url: str, token: str) -> tuple[int, bytes]:
    """Return (status, body); raise _Unreachable on network failure or a server error."""
    req = urllib.request.Request(
        url,
        method=method,
        headers={"Authorization": f"Bearer {token}", "User-Agent": "flopsmaxx"},
    )
    try:
        with _OPENER.open(req, timeout=REQUEST_TIMEOUT_S) as resp:
            status = resp.status
            body = resp.read() if method == "GET" else b""
    except urllib.error.HTTPError as exc:
        status = exc.code
        body = b""
        exc.close()
    except (OSError, IncompleteRead) as exc:
        raise _Unreachable(str(exc)) from exc
    if status >= 500 or status == 429:
        raise _Unreachable(f"HTTP {status}")
    return status, body


def _whoami(token: str) -> str | None:
    """Return the account name, or None when the token is rejected."""
    status, body = _request("GET", f"{HF_ENDPOINT}/api/whoami-v2", token)
    if status in (401, 403):
        return None
    if status != 200:
        raise _Unreachable(f"HTTP {status} from whoami")
    try:
        data = json.loads(body)
        name = data.get("name")
    except (ValueError, AttributeError):
        name = None
    if not isinstance(name, str) or not name:
        raise _Unreachable("unexpected answer from whoami")
    return name


def _can_read_model(model: ModelSpec, token: str) -> bool:
    url = f"{HF_ENDPOINT}/{model.hf_repo_id}/resolve/{model.hf_revision}/{PROBE_FILE}"
    status, _ = _request("HEAD", url, token)
    if status in (200, 301, 302, 303, 307, 308):
        return True
    if status in (401, 403, 404):
        return False
    raise _Unreachable(f"HTTP {status} for the model file")


def probe_license(model: ModelSpec, token: str | None) -> str:
    if not token:
        raise NoTokenError(no_token_screen(model))
    if not _valid_token_format(token):
        raise TokenRejectedError(token_rejected_screen())
    try:
        account = _whoami(token)
        if account is None:
            raise TokenRejectedError(token_rejected_screen())
        if not _can_read_model(model, token):
            raise LicenseNotAcceptedError(not_accepted_screen(model, account))
        return account
    except _Unreachable:
        raise HuggingFaceUnreachableError(unreachable_screen(False)) from None


def check_license(model: ModelSpec, token: str | None, *, now: float | None = None) -> LicenseOk:
    """Run the check. Raises a LicenseCheckError subclass whose str() is the screen."""
    if not token:
        raise NoTokenError(no_token_screen(model))
    try:
        account = probe_license(model, token)
    except (TokenRejectedError, LicenseNotAcceptedError):
        invalidate_pass(model, token)
        raise
    except HuggingFaceUnreachableError:
        saved = _saved_pass(model, token)
        current = time.time() if now is None else now
        if saved is not None:
            age = current - float(saved["checked_at"])
            expires_at = float(saved["checked_at"]) + ALLOWANCE_S
            if 0 <= age and current <= expires_at:
                return LicenseOk(account=str(saved.get("account") or "?"), offline_age_s=age,
                                 expires_at=expires_at)
        raise HuggingFaceUnreachableError(unreachable_screen(saved is not None)) from None
    current = time.time() if now is None else now
    _save_pass(model, token, account, current)
    return LicenseOk(account=account, expires_at=current + ALLOWANCE_S)
