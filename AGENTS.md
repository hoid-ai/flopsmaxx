# flopsmaxx: instructions for agents

flopsmaxx starts an image-generation server on the user's own Modal GPUs.

## To generate an image
0. If there is no clone yet, make one and log in (see **Set up** in [README.md](README.md)):
       git clone https://github.com/hoid-ai/flopsmaxx && cd flopsmaxx
       uv run --no-dev flopsmaxx login
   In the clone, run every command below as `uv run --no-dev flopsmaxx`, including
   login and help. If `flopsmaxx` is on PATH (login's last line says so), plain
   `flopsmaxx` works too.
1. Start the server in the background and keep it running, with one of the four
   configurations: `uv run --no-dev flopsmaxx [--resolution 1k|4k] [--ngpus 1|2]`.
2. Wait until its output contains `status: READY`, or poll
   `GET http://127.0.0.1:8000/health` until the body contains `"status": "ready"`.
   Starting can take several minutes. Do not restart it while it says
   `status: not ready`; that is normal progress.
3. Request an image:
       curl -sS -D - -o out.png http://127.0.0.1:8000/generate \
            -d '{"prompt":"..."}'
   Note: prompt upsampling is not yet supported, so in order to get good quality please use longer, descriptive prompts
4. When finished, stop the flopsmaxx process. This stops billing.

## Rules
- Before the first run, the user must accept the FLUX 3 Klein model license on Hugging Face: https://huggingface.co/black-forest-labs/flux-3-image-klein
- For exit code 6, see the [Hugging Face licence check](README.md#the-hugging-face-licence-check).
  Only the user can fix token or license problems. If the line says
  Hugging Face could not be reached, wait a minute and try once more.
- Never leave flopsmaxx running after the task. It costs money per second.
- A run never asks questions. If it exits, read the last `error:` line.
- Exit code 3 means a setup step is missing that needs the user:
  the Modal login. Run `flopsmaxx login` and read what it prints.
- Without a person: set MODAL_TOKEN_ID, MODAL_TOKEN_SECRET and
  HF_TOKEN in the environment.
- Do not pass sizes in requests. The start sets the image size: 1024x1024,
  or 3840x2160 with `--resolution 4k`.
- `flopsmaxx` takes no model argument: it always starts FLUX 3 Klein.
  `--resolution 1k|4k` (default `1k`) and `--ngpus 1|2` (default `2`) choose
  the image size and the number of B300s. Any other value exits 2.
  `flopsmaxx --help` shows usage.
- Lines starting with `note:` are information, not errors.
- Lines starting with `image:` report each image served, for example
  `image: gen 2107 ms, png 22 ms, engine 4575 ms`: `gen` is the engine's time from
  prompt to pixels, `png` the PNG encoding, and `engine` the whole round trip from
  flopsmaxx to the engine and back. Responses carry the same values in `Server-Timing`.
- Prompts and images go only between the user's machine and the
  user's own Modal workspace, over an HTTPS address Modal creates for the
  run and a token made for the run. No Hoid server is involved, and Hoid
  collects no usage statistics. Tell the user if they ask.

## Exit codes
See [exit codes](README.md#exit-codes).

## Reference

Moved here from the README, which keeps only what a person needs to get a first image.

### Usage

```
flopsmaxx [--resolution 1k|4k] [--ngpus 1|2] [--port 8000] [--idle-minutes 15]

flopsmaxx             start the server
flopsmaxx --help       show usage
flopsmaxx login        set up Modal and Hugging Face
flopsmaxx update       install the newest flopsmaxx
flopsmaxx uninstall    remove flopsmaxx from this machine (--purge: also the weights Volume)
```

| Start | Images | GPUs | Price while running |
|---|---|---|---|
| `flopsmaxx` | 1024x1024 | 2x B300 | about $17.98 / hour |
| `flopsmaxx --ngpus 1` | 1024x1024 | 1x B300 | about $8.99 / hour |
| `flopsmaxx --resolution 4k` | 3840x2160 | 2x B300 | about $17.98 / hour |
| `flopsmaxx --resolution 4k --ngpus 1` | 3840x2160 | 1x B300 | about $8.99 / hour |

You pay Modal directly, per second, for the time the GPUs are allocated. The displayed
cost is an estimate. flopsmaxx itself is free.

Every start checks, in this order and before any GPU is requested (so nothing is
billed when one fails): arguments, port, Modal login, Hugging Face token and
licence, the engine file's checksum. Then the engine image and the GPU.

The local idle timeout defaults to 15 minutes. It starts when the server is ready
and resets when a generation request finishes. Queued and running generation
requests keep the server active. `--idle-minutes` accepts whole minutes from 1 to
55. As a backstop, the engine stops itself after going five minutes longer than
that without work. A single session lasts at most 24 hours (Modal's limit for a
Sandbox). If the port is taken, flopsmaxx exits `2` before any GPU and suggests `--port`.

### API

```
GET  /health                    {"status":"starting"|"ready"|"stopping"|"error", ...}
POST /generate                  {"prompt": "..."}  -> PNG bytes
POST /v1/images/generations     OpenAI-compatible, returns b64_json
```

The start sets the image size: `1024x1024`, or `3840x2160` with `--resolution 4k`.
For either route, omit `size` or send `null` or the running server's size.
Other sizes and separate `width` or `height` fields return HTTP 400.
The `/generate` route accepts only `prompt`, `seed`, and `size`.
Both generation routes reject requests during startup and shutdown with HTTP
`503` and `Retry-After: 5`. For an upload in progress, the server waits up to
two seconds for the body before attempting to send the rejection and closing the
connection. If startup fails or flopsmaxx loses its session with the engine, both
routes return HTTP `503` with `{"error": "engine stopped", "detail": "..."}` and
omit `Retry-After`.
When the engine cannot be reached or is busy while the session is still open, both
routes return HTTP `503` with `Retry-After: 5` and
`{"error": "engine unavailable", "detail": "..."}`. An error inside the engine returns
HTTP `500` with `{"error": "..."}`.
Concurrent generation requests are queued locally and served one image at a time.
The engine has 15 minutes to return each image, including time spent transferring
the prompt and result. If that time runs out, flopsmaxx returns the engine-stopped
response and shuts down the engine.

A prompt can be up to 640 tokens long, counted after the model's chat template is
applied. A longer prompt is not cut: it returns HTTP `400` with the token count.

Image responses carry a `Server-Timing` header: `gen` is the engine's time from
prompt to pixels, `png` the time to encode the PNG, and `engine` the whole round
trip from flopsmaxx to the engine and back, all in milliseconds.

`/health` answers from local state without contacting the remote engine. It reports
`"status": "error"` on startup failure or when flopsmaxx detects that the session
has ended. A ready response includes `model` and `ngpus`.

Both generation routes require a non-blank Unicode string `prompt`. Omit `seed`
or send `null` to use a random seed, or supply an integer from
`-9223372036854775808` through `18446744073709551615`. The local request body
limit is 10 MiB. An oversized local body returns HTTP `400`.

The OpenAI route returns one PNG in `b64_json`. For optional fields, explicit
JSON `null` has the same effect as omitting the field.
The route accepts string values for `model`, `user`, and
`safety_identifier` and discards them. It always uses the running flopsmaxx model.
Use the following values for options you set:

| Option | Accepted value |
|---|---|
| `size` | See the shared size rule above |
| `n` | `1` |
| `output_format` | `"png"` |
| `response_format` | `"b64_json"` |
| `stream` | `false` |
| `partial_images` | `0` |
| `background`, `quality`, `moderation` | `"auto"` |
| `output_compression` | `100` (SDK default, PNG encoding is fixed) |

The body accepts only `prompt`, `seed`, `model`, `user`, `safety_identifier`,
and the fields in the table. Unknown fields and unsupported values return HTTP 400
before generation.

Runnable examples: [`examples/generate.sh`](examples/generate.sh) and
[`examples/generate.py`](examples/generate.py).

### Status lines

Lines starting with `status:` are stable and machine-readable:

| Line | Meaning |
|---|---|
| `status: not ready (preparing the engine)` | Modal builds the engine's container image in your workspace. The first start of a configuration builds it; later starts reuse it. No GPU is allocated yet. |
| `status: not ready (requesting GPU)` | Waiting for Modal to allocate the container. Periodic elapsed-time updates may follow. |
| `status: not ready (verifying model)` | The engine checks its built-in model. |
| `status: not ready (preparing weights)` | The engine checks the licence and the weights in the Volume. The first start downloads them (about 15.5 GB). |
| `status: not ready (loading kernels)` | The engine loads its compiled kernels onto the GPUs. |
| `status: not ready (loading weights)` | The weights are copied to the GPUs. |
| `status: not ready (warming up)` | Every prompt length is run once, so the first request is as fast as the rest. |
| `status: READY http://127.0.0.1:8000` | Server is ready to accept `/generate` and `/v1/images/generations`. |
| `status: stopping` | Shutting down the local server and stopping the Modal GPUs. |
| `status: stopped (ran 11m 42s, about $3.51)` | GPUs stopped; includes elapsed runtime and estimated Modal cost. |

Exit code `7` is no longer used.

### The Hugging Face licence check in detail

On every start flopsmaxx takes the token from `HF_TOKEN`, or from what `flopsmaxx login`
saved, and asks Hugging Face two things: whose token it is, and whether that account may
read one small file of the model at the pinned revision. The check downloads no
model files.

A successful check covers Hugging Face outages for 24 hours for the same token.
The banner reports when startup uses that allowance, and the CLI checks the expiry
before requesting a GPU. A "no" from Hugging Face always wins. The engine repeats the
check inside your Modal container. During an outage it requires cached weights and a
valid allowance. The token goes from your machine to Hugging Face and into your own
Modal container. It never reaches Hoid.

### More troubleshooting

| Situation | What flopsmaxx does |
|---|---|
| No B300 capacity, or account not allowed B300s | Prints `status: not ready (requesting GPU)` with elapsed time while waiting. Exits `4` if Modal rejects the allocation or the allocation wait reaches 10 minutes after the engine image is built. |
| Terminal closed, machine sleeps, or flopsmaxx is killed | flopsmaxx tells the engine every 30 seconds that it is still there. Modal stops a container that has heard nothing for two minutes, and the GPUs with it. The engine's own idle stop and Modal's 24-hour limit cover anything left. |
| `error: the engine file ... does not match its checksum` | The installation is damaged. flopsmaxx has already checked your Modal login. It exits `5` before uploading the engine, building the image, or requesting any GPUs. Reinstall flopsmaxx. |
| Weights download interrupted on first run | On the next start, flopsmaxx reuses files already committed to the weights Volume and finishes downloading the required files before serving. |
| Free credit runs out mid-session | When Modal ends the engine, flopsmaxx reports the engine stopped and exits `5` with a link to Modal billing. |
| Licence withdrawn while a server runs | The running server is not interrupted; the next start fails with the licence error. |

### What runs where

`flopsmaxx` runs a small local HTTP server on `127.0.0.1:8000`. It is a personal,
single-user loopback tool with no API key, so run it on a machine you do not share or
stop it when you are done. The model runs inside a GPU container (a Modal Sandbox) in
the user's own Modal workspace, started with their existing Modal login, with weights
cached in a Volume. flopsmaxx reaches the engine through the HTTPS address Modal creates
for that container. The address is reachable from the internet, so every start makes a
new random 256-bit token: the engine receives it as a Modal secret and answers only
requests that carry it.

The program that runs the model is prebuilt. `engine/` holds:

- one self-contained executable per configuration (`flux3-klein-<resolution>-<gpus>xb300`):
  the engine with the compiled model for that image size and GPU count built in;
- `Dockerfile`, which turns that executable into the container image;
- `cuda-vendor.json`, the checksums of the NVIDIA CUDA libraries that the Dockerfile
  copies from NVIDIA's public image.

Before every start flopsmaxx checks the executable against the SHA-256 pinned in
`src/flopsmaxx/models.py`. Then Modal builds the image in the user's own workspace from
that executable, with both base images pinned by digest. Nothing is compiled on the
user's machine, and no image or model file comes from a Hoid server.

### Installing, updating and uninstalling

The standard way to run flopsmaxx is from a clone:

```bash
git clone https://github.com/hoid-ai/flopsmaxx && cd flopsmaxx
uv run --no-dev flopsmaxx login
uv run --no-dev flopsmaxx            # or with --resolution and --ngpus
```

When `flopsmaxx` is not on PATH, login's last line gives `uv run --no-dev flopsmaxx` and the
commands that link the clone's `.venv/bin/flopsmaxx` into `~/.local/bin` (plus the PATH
line for the user's shell if that folder is not on it). `uv run --no-dev flopsmaxx
uninstall --purge` removes that link, the saved Hugging Face token and the weights
Volume; the Modal login (`~/.modal.toml`) is left alone.

Release builds, for when a `vX.Y.Z` release is published: the installer
(`curl -fsSL https://runhoid.com/flopsmaxx/install.sh | bash`) uses Bash and system tools
including `curl`, `tar`, and either `sha256sum` or `shasum`. It downloads a bundle
containing CPython 3.12, the locked packages and flopsmaxx, checks it against the
release's SHA-256 manifest, unpacks it to `~/.flopsmaxx/versions/<version>` and links
`~/.local/bin/flopsmaxx`. The manifest and archives come from the same GitHub release. The
archives are unsigned. `… | bash -s 0.3.0` installs a fixed version. For machines the
bundles do not cover (such as Linux with glibc older than 2.28), the installer prints a
`uv tool install git+https://github.com/hoid-ai/flopsmaxx@<tag>` command instead; on that
path `flopsmaxx update` installs the latest published release's Git tag through uv and
`flopsmaxx uninstall` uses uv to remove the tool.

| Platform | `curl` installer | uv |
|---|---|---|
| Linux x64 (glibc 2.28+: Ubuntu 20.04+, Debian 10+), Linux arm64, Alpine x64 | yes | yes |
| macOS Apple Silicon and Intel | yes | yes |
| Older Linux | no: the installer prints the uv command | yes (may need a compiler) |
| Windows | use WSL | not a target |

```bash
flopsmaxx update             # download next to the old one, check, switch
flopsmaxx uninstall          # removes ~/.local/bin/flopsmaxx and ~/.flopsmaxx
flopsmaxx uninstall --purge  # also deletes the weights Volume in the Modal workspace
```

A failed update leaves the working version in place. Earlier bundles stay available
to running processes until uninstall.

### Developing

```bash
uv sync
uv run pytest -q             # client, installer, local end to end (no GPU, no outside host)
python3 scripts/check_engine_dir.py   # engine/ holds only the pinned binaries
scripts/build_bundle.sh linux-x64 dist/bundles
```

flopsmaxx needs Python 3.11 or newer. `.python-version` pins 3.12, the version the
bundle ships, so `uv sync` and `uv run` in a clone use it (uv downloads it if needed).

The tests run the real client against a CPU stand-in for the engine
(`tests/fake_engine.py`); they need no GPU and no Modal account. `engine/` must hold
only the pinned executables, `Dockerfile` and `cuda-vendor.json`: CI refuses any other
file, an executable whose SHA-256 differs from its pin, one that is not a stripped
x86-64 ELF file, and one that carries source, PTX or graph text.

Pushing the `vX.Y.Z` tag triggers the client release.
