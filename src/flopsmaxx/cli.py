"""CLI entrypoint, status lines, and exit codes for flopsmaxx."""
from __future__ import annotations

import signal
import sys
import threading
import time
from dataclasses import dataclass
from importlib.metadata import version
from time import monotonic
from typing import Callable, Sequence, TextIO

from flopsmaxx import license
from flopsmaxx.engine import EngineFileError
from flopsmaxx.models import (
    DEFAULT_NGPUS,
    DEFAULT_RESOLUTION,
    NGPUS_CHOICES,
    RESOLUTIONS,
    ModelSpec,
    model_for,
)
from flopsmaxx.remote import (
    MAX_IDLE_MINUTES,
    Backend,
    EngineStartupTimeout,
    GpuTimeoutError,
    ModalAuthError,
    ModalBackend,
)
from flopsmaxx.server import (
    STARTUP_FAILURE_REASON,
    EngineStoppedError,
    InvalidGenerationRequest,
    LocalServer,
    PortInUseError,
    ServerState,
)

EXIT_OK = 0
EXIT_BAD_ARGS = 2
EXIT_SETUP_MISSING = 3
EXIT_NO_MODAL_LOGIN = EXIT_SETUP_MISSING
EXIT_NO_GPU = 4
EXIT_ENGINE_FAILED = 5
EXIT_HUGGING_FACE = 6
# Exit code 7 is retired and not reused.

DEFAULT_PORT = 8000
DEFAULT_IDLE_MINUTES = 15

# The prompt the READY screen, the README and the examples use. Prompt upsampling is
# not supported yet, so it is long and descriptive. No quote characters, so it fits in a
# single-quoted shell argument.
EXAMPLE_PROMPT = (
    "A lone lighthouse on a rocky headland at dusk, its lamp just switched on and throwing "
    "a warm beam across a restless sea. Waves burst white against black basalt below, and "
    "spray hangs in the cold air. The sky fades from deep violet overhead to burnt orange at "
    "the horizon, with thin clouds lit soft pink. Seabirds circle the tower. Shot on a "
    "full-frame camera with a 35mm lens at f/8, long exposure smoothing the water, crisp "
    "detail on weathered stone and peeling paint. Cinematic, moody, photorealistic, high "
    "dynamic range."
)
DEFAULT_GPU_TIMEOUT_S = 600.0
DEFAULT_GPU_PROGRESS_INTERVAL_S = 30.0
SUBCOMMANDS = ("login", "update", "uninstall")


@dataclass(frozen=True)
class ParsedArgs:
    show_help: bool = False
    resolution: str = DEFAULT_RESOLUTION
    ngpus: int = DEFAULT_NGPUS
    port: int = DEFAULT_PORT
    idle_minutes: int = DEFAULT_IDLE_MINUTES


class CliArgError(ValueError):
    """Raised on invalid CLI arguments."""


def flopsmaxx_version() -> str:
    return version("flopsmaxx")


def format_image_line(server_timing: str) -> str | None:
    """The terminal line for one served image, from its Server-Timing value, in milliseconds."""
    parts = []
    for entry in server_timing.split(","):
        name, _, params = entry.strip().partition(";")
        if name not in ("gen", "png", "engine"):
            continue
        for param in params.split(";"):
            key, _, value = param.strip().partition("=")
            if key == "dur":
                try:
                    parts.append(f"{name} {int(float(value) + 0.5)} ms")
                except (ValueError, OverflowError):
                    pass
    return "image: " + ", ".join(parts) if parts else None


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_help_screen() -> str:
    model = model_for(DEFAULT_RESOLUTION, DEFAULT_NGPUS)
    resolutions = "|".join(RESOLUTIONS)
    ngpus = "|".join(str(count) for count in NGPUS_CHOICES)
    sizes = ", ".join(
        f"{name} is {width}x{height}" + (" (default)" if name == DEFAULT_RESOLUTION else "")
        for name, (width, height) in RESOLUTIONS.items()
    )
    return (
        f"Usage: flopsmaxx [--resolution {resolutions}] [--ngpus {ngpus}] "
        f"[--port {DEFAULT_PORT}] [--idle-minutes {DEFAULT_IDLE_MINUTES}]\n"
        "\n"
        f"Starts {model.display_name} on {model.gpu_type} GPUs in your own Modal workspace and\n"
        f"serves it at http://127.0.0.1:{DEFAULT_PORT}.\n"
        "\n"
        f"  --resolution {resolutions}   image size: {sizes}\n"
        f"  --ngpus {ngpus}          number of {model.gpu_type} GPUs (default {DEFAULT_NGPUS})\n"
        "\n"
        "Other commands:\n"
        "  flopsmaxx login       set up Modal and Hugging Face\n"
        "  flopsmaxx update      install the newest flopsmaxx\n"
        "  flopsmaxx uninstall   remove flopsmaxx from this machine"
    )


def format_no_modal_login_screen() -> str:
    return (
        "error: no Modal login found on this machine\n"
        "Fix (one time, opens your browser): flopsmaxx login\n"
        "No account yet? Create one free at https://modal.com\n"
        "Headless? Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET."
    )


def _version_tuple(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def parse_args(argv: Sequence[str]) -> ParsedArgs:
    """Parse CLI arguments strictly according to the flopsmaxx spec."""
    options = list(argv)
    if options in (["-h"], ["--help"]):
        return ParsedArgs(show_help=True)

    values: dict[str, int | str] = {}
    # A choice flag takes exactly one of the listed spellings.
    choices: dict[str, tuple[dict[str, int | str], str]] = {
        "--resolution": (
            {name: name for name in RESOLUTIONS},
            f"--resolution must be {' or '.join(RESOLUTIONS)}",
        ),
        "--ngpus": (
            {str(count): count for count in NGPUS_CHOICES},
            f"--ngpus must be {' or '.join(str(count) for count in NGPUS_CHOICES)}",
        ),
    }
    ranges = {
        "--port": (range(1, 65536), "--port must be an integer between 1 and 65535"),
        "--idle-minutes": (
            range(1, MAX_IDLE_MINUTES + 1),
            f"--idle-minutes must be an integer between 1 and {MAX_IDLE_MINUTES}",
        ),
    }
    for i in range(0, len(options), 2):
        flag = options[i]
        if flag not in choices and flag not in ranges:
            raise CliArgError(f"unexpected argument {flag}")
        if flag in values:
            raise CliArgError(f"{flag} can only be specified once")
        error = choices[flag][1] if flag in choices else ranges[flag][1]
        if i + 1 >= len(options):
            raise CliArgError(error)
        argument = options[i + 1]
        if flag in choices:
            if argument not in choices[flag][0]:
                raise CliArgError(error)
            values[flag] = choices[flag][0][argument]
            continue
        if not argument.isascii() or not argument.isdecimal():
            raise CliArgError(error)
        try:
            value = int(argument)
        except ValueError as exc:
            raise CliArgError(error) from exc
        if value not in ranges[flag][0]:
            raise CliArgError(error)
        values[flag] = value

    return ParsedArgs(
        resolution=str(values.get("--resolution", DEFAULT_RESOLUTION)),
        ngpus=int(values.get("--ngpus", DEFAULT_NGPUS)),
        port=int(values.get("--port", DEFAULT_PORT)),
        idle_minutes=int(values.get("--idle-minutes", DEFAULT_IDLE_MINUTES)),
    )


def _emit(stream: TextIO, text: str) -> None:
    stream.write(text + "\n")
    stream.flush()


def run_cli(
    argv: Sequence[str],
    *,
    backend_factory: Callable[[], Backend] = ModalBackend,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    stdin: TextIO | None = None,
    stop_event: threading.Event | None = None,
    gpu_timeout_s: float = DEFAULT_GPU_TIMEOUT_S,
    gpu_progress_interval_s: float = DEFAULT_GPU_PROGRESS_INTERVAL_S,
    idle_check_interval_s: float = 0.5,
    idle_seconds_override: float | None = None,
    install_signal_handlers: bool = True,
    check_license: Callable[[ModelSpec, str | None], license.LicenseOk] | None = None,
    interactive: bool | None = None,
) -> int:
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr

    if argv and argv[0] in SUBCOMMANDS:
        from flopsmaxx import manage

        return manage.run_subcommand(
            list(argv),
            stdout=out,
            stderr=err,
            stdin=stdin if stdin is not None else sys.stdin,
            backend_factory=backend_factory,
            check_license=check_license or license.check_license,
            interactive=interactive,
        )

    check_start_license = check_license or license.check_license
    try:
        parsed = parse_args(argv)
    except CliArgError as exc:
        _emit(err, f"error: {exc}\nRun: flopsmaxx --help")
        return EXIT_BAD_ARGS

    if parsed.show_help:
        _emit(out, format_help_screen())
        return EXIT_OK

    model = model_for(parsed.resolution, parsed.ngpus)
    backend = backend_factory()
    state = ServerState(model)

    def _generate(prompt: str, seed: int | None) -> bytes:
        try:
            prompt.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise InvalidGenerationRequest("prompt must be valid Unicode") from exc
        image = backend.generate(prompt, seed)
        line = format_image_line(getattr(image, "server_timing", ""))
        if line is not None:
            _emit(out, line)
        return image

    mode_flags = "".join(
        f"{flag} {value} "
        for flag, value, default in (
            ("--resolution", parsed.resolution, DEFAULT_RESOLUTION),
            ("--ngpus", parsed.ngpus, DEFAULT_NGPUS),
        )
        if value != default
    )

    # Check port availability before touching Modal or starting any GPU.
    try:
        server = LocalServer(parsed.port, state, _generate)
    except (PortInUseError, OSError) as exc:
        if isinstance(exc, PortInUseError):
            message = str(exc)
            alt_port = parsed.port + 1 if parsed.port < 65535 else DEFAULT_PORT + 1
        else:
            message = f"could not bind to port {parsed.port} ({exc})"
            alt_port = DEFAULT_PORT if parsed.port != DEFAULT_PORT else DEFAULT_PORT + 1
        _emit(
            err,
            f"error: {message}\n"
            f"Try a different port:\n"
            f"  flopsmaxx {mode_flags}--port {alt_port}",
        )
        return EXIT_BAD_ARGS

    cost_per_second = model.cost_per_second_per_gpu * model.ngpus
    current_version = flopsmaxx_version()

    active_stop = stop_event if stop_event is not None else threading.Event()
    prev_sigint = None
    prev_sigterm = None
    authenticating = False

    def _handle_signal(_signum: int, _frame: object) -> None:
        active_stop.set()
        if authenticating:
            raise KeyboardInterrupt

    started_at = monotonic()
    allocated_at: float | None = None

    def _on_phase(phase: str) -> None:
        nonlocal allocated_at
        if allocated_at is None:
            allocated_at = monotonic()
        if state.set_phase(phase):
            _emit(out, f"status: not ready ({phase})")

    def _on_gpu_wait(elapsed_s: float) -> None:
        phase = "requesting GPU"
        if elapsed_s > 0:
            phase += f", {format_duration(elapsed_s)} elapsed"
        if state.set_phase(phase):
            _emit(out, f"status: not ready ({phase})")

    def _on_engine_stopped(reason: str) -> None:
        if active_stop.is_set():
            return
        state.set_fatal_error(reason)

    def _serve() -> None:
        def announce_ready() -> None:
            _emit(
                out,
                f"status: READY {server.url}\n"
                "\n"
                "Try it:\n"
                f"  curl -sS -D - -o out.png {server.url}/generate " + "\\\n"
                f"""       -d '{{"prompt":"{EXAMPLE_PROMPT}"}}'""",
            )

        if active_stop.is_set():
            return
        if not state.set_ready(announce_ready):
            _, _, fatal = state.snapshot()
            assert fatal is not None
            raise EngineStoppedError(fatal)

        idle_limit_s = (
            idle_seconds_override
            if idle_seconds_override is not None
            else float(parsed.idle_minutes * 60)
        )
        while not active_stop.is_set():
            if state.fatal_event.wait(timeout=idle_check_interval_s) or active_stop.is_set():
                break
            if not active_stop.is_set() and state.stop_if_idle(idle_limit_s):
                return
        if active_stop.is_set() and not state.fatal_event.is_set():
            state.set_stopping()
            backend.check_running()
        _, _, fatal = state.snapshot()
        if fatal is not None:
            raise EngineStoppedError(fatal)

    code = EXIT_OK
    stopped_at = started_at
    try:
        try:
            if install_signal_handlers and threading.current_thread() is threading.main_thread():
                prev_sigint = signal.getsignal(signal.SIGINT)
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGINT, _handle_signal)
                signal.signal(signal.SIGTERM, _handle_signal)

            server.start()

            authenticating = True
            try:
                workspace = None
                if code == EXIT_OK and not active_stop.is_set():
                    try:
                        workspace = backend.check_auth()
                    except ModalAuthError:
                        _emit(err, format_no_modal_login_screen())
                        code = EXIT_NO_MODAL_LOGIN
                    except Exception:
                        _emit(err, "error: could not contact Modal")
                        code = EXIT_ENGINE_FAILED

                hf_token, _ = license.find_token()
                licensed = None
                if code == EXIT_OK and not active_stop.is_set():
                    state.set_phase("checking the Hugging Face license")
                    try:
                        licensed = check_start_license(model, hf_token)
                    except license.LicenseCheckError as exc:
                        _emit(err, str(exc))
                        code = EXIT_HUGGING_FACE
            finally:
                authenticating = False

            if code == EXIT_OK and not active_stop.is_set():
                assert licensed is not None
                _emit(
                    out,
                    f"flopsmaxx {current_version} · {model.display_name} · {model.gpu_str} · {model.size_str}\n"
                    f"Modal login: ok (workspace: {workspace})\n"
                    f"{license.license_line(model, licensed)}\n"
                    f"Cost while running: ${cost_per_second * 3600:.2f}/hour. Stops on Ctrl-C or after {parsed.idle_minutes} min idle.\n",
                )
                if licensed.expires_at and time.time() > licensed.expires_at:
                    raise license.HuggingFaceUnreachableError(license.unreachable_screen(True))
                state.set_phase("preparing the engine")
                _emit(out, "status: not ready (preparing the engine)")
                backend.start(
                    model=model,
                    idle_minutes=parsed.idle_minutes,
                    on_phase=_on_phase,
                    on_gpu_wait=_on_gpu_wait,
                    stop_event=active_stop,
                    license_expires_at=licensed.expires_at,
                    hf_token=hf_token or "",
                    on_engine_stopped=_on_engine_stopped,
                    gpu_timeout_s=gpu_timeout_s,
                    gpu_progress_interval_s=gpu_progress_interval_s,
                )
        except KeyboardInterrupt:
            active_stop.set()
        except EngineStartupTimeout as exc:
            state.set_fatal_error(str(exc))
            _emit(err, f"error: {exc}")
            code = EXIT_ENGINE_FAILED
        except GpuTimeoutError:
            _emit(
                err,
                f"error: could not allocate {model.gpu_str} GPUs\n"
                "No B300 capacity may be available right now, or your Modal account may not have B300 access.\n"
                "Try again later, or check https://modal.com/apps",
            )
            code = EXIT_NO_GPU
        except license.LicenseCheckError as exc:
            _emit(err, str(exc))
            code = EXIT_HUGGING_FACE
        except EngineFileError as exc:
            _emit(err, f"error: {exc}\nThis installation is damaged. Install flopsmaxx again.")
            code = EXIT_ENGINE_FAILED
        except Exception:
            _emit(
                err,
                f"error: {STARTUP_FAILURE_REASON}\n"
                "Check your Modal workspace and billing at https://modal.com/settings/billing",
            )
            code = EXIT_ENGINE_FAILED
        else:
            try:
                if code == EXIT_OK:
                    _serve()
            except EngineStoppedError as exc:
                _emit(
                    err,
                    f"error: engine stopped unexpectedly ({exc})\n"
                    "Check your Modal workspace and billing at https://modal.com/settings/billing",
                )
                code = EXIT_ENGINE_FAILED
            except Exception as exc:
                _emit(err, f"error: could not check engine status ({exc})")
                code = EXIT_ENGINE_FAILED
    finally:
        try:
            if code == EXIT_OK:
                state.set_stopping()
                _emit(out, "status: stopping")
            else:
                state.set_fatal_error(STARTUP_FAILURE_REASON)
        finally:
            try:
                state.wait_for_fatal_responses()
                backend.stop()
                if code == EXIT_OK:
                    stopped_at = monotonic()
            except Exception:
                _emit(err, "error: GPU shutdown could not be confirmed\n"
                      "Check and stop the app at https://modal.com/apps")
                code = EXIT_ENGINE_FAILED
            finally:
                try:
                    server.stop()
                finally:
                    if prev_sigint is not None:
                        signal.signal(signal.SIGINT, prev_sigint)
                    if prev_sigterm is not None:
                        signal.signal(signal.SIGTERM, prev_sigterm)

    if code == EXIT_OK:
        elapsed = stopped_at - started_at
        gpu_seconds = stopped_at - allocated_at if allocated_at is not None else 0
        _emit(
            out,
            f"status: stopped (ran {format_duration(elapsed)}, about ${gpu_seconds * cost_per_second:.2f})",
        )
    return code


def main(argv: Sequence[str] | None = None) -> None:
    code = run_cli(sys.argv[1:] if argv is None else argv)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
