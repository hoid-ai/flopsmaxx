"""Check the Modal login in a new process: python -m flopsmaxx.modal_auth

Prints the workspace name and exits 0, exits 3 without a login, or prints the reason
on one line and exits 5. `flopsmaxx login` runs it after `modal setup`: Modal reads
~/.modal.toml only when it is first imported and keeps one client per process, so the
process that ran the first check cannot see the token setup has just written.
"""
from __future__ import annotations

import sys

from flopsmaxx.remote import ModalAuthError, ModalBackend

NO_LOGIN = 3
FAILED = 5


def main() -> int:
    try:
        workspace = ModalBackend().check_auth()
    except ModalAuthError:
        return NO_LOGIN
    except Exception as exc:
        print(" ".join(str(exc).split()) or type(exc).__name__, file=sys.stderr)
        return FAILED
    print(workspace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
