<p align="center">
  <img src="assets/hero-spec.svg" width="880" alt="flopsmaxx. Fastest image generation in the world with Flux 3 Klein!">
</p>

flopsmaxx starts FLUX 3 Klein on B300 GPUs in your own Modal account and serves it on
your machine at `http://127.0.0.1:8000`. Prompts and images go only between your machine
and your Modal workspace: no Hoid server is involved, and Hoid collects no usage statistics.

## Before you start

1. Accept the FLUX 3 Klein model license on Hugging Face: https://huggingface.co/black-forest-labs/flux-3-image-klein
2. Create a read token at https://huggingface.co/settings/tokens. A fine-grained token
   must be allowed to read gated repositories.
3. Create a free Modal account at https://modal.com. The Starter plan includes $30 of
   compute each month.
4. Install [uv](https://docs.astral.sh/uv/).

## Set up

```bash
git clone https://github.com/hoid-ai/flopsmaxx && cd flopsmaxx
uv run --no-dev flopsmaxx login         # one time: Modal, Hugging Face
```

`login` runs Modal's own login in your browser and asks for your Hugging Face token. The
token is saved in `~/.flopsmaxx`, readable only by you. No browser? Set
`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` (from https://modal.com/settings/tokens) and
`HF_TOKEN`, then run the same `login`.

`login` ends with your next step: `uv run --no-dev flopsmaxx` from the clone, which works
as it is, or the commands that put `flopsmaxx` on your PATH (a link in `~/.local/bin`, plus
the PATH line for your shell if that folder is not on it). After that you can type
`flopsmaxx` wherever this page says `uv run --no-dev flopsmaxx`.

## Start

Pick one of the four configurations:

```bash
uv run --no-dev flopsmaxx                               # 1024x1024 on 2x B300
uv run --no-dev flopsmaxx --ngpus 1                     # 1024x1024 on 1x B300
uv run --no-dev flopsmaxx --resolution 4k               # 3840x2160 on 2x B300
uv run --no-dev flopsmaxx --resolution 4k --ngpus 1     # 3840x2160 on 1x B300
```

With `flopsmaxx` on your PATH, the same four are `flopsmaxx`, `flopsmaxx --ngpus 1`,
`flopsmaxx --resolution 4k` and `flopsmaxx --resolution 4k --ngpus 1`.

Wait for `status: READY http://127.0.0.1:8000`. The first start of each configuration
takes a few minutes: Modal builds its engine image in your workspace, and the very first
start also downloads the weights (about 15.5 GB). Later starts reuse both and take
under a minute.

## Generate an image

In another terminal:

```bash
curl -sS -D - -o out.png http://127.0.0.1:8000/generate \
     -d '{"prompt":"A lone lighthouse on a rocky headland at dusk, its lamp just switched on and throwing a warm beam across a restless sea. Waves burst white against black basalt below, and spray hangs in the cold air. The sky fades from deep violet overhead to burnt orange at the horizon, with thin clouds lit soft pink. Seabirds circle the tower. Shot on a full-frame camera with a 35mm lens at f/8, long exposure smoothing the water, crisp detail on weathered stone and peeling paint. Cinematic, moody, photorealistic, high dynamic range."}'
```

Note: prompt upsampling is not yet supported, so in order to get good quality please use longer, descriptive prompts

The image goes to `out.png`, and curl prints the response headers. In `Server-Timing`,
`gen` is the engine's time from prompt to pixels on the GPUs, while `engine` is the whole
round trip, which also includes moving the image from Modal to your machine (both in
milliseconds). The server's terminal prints the same numbers for every image, for example
`image: gen 2107 ms, png 22 ms, engine 4575 ms`.

Requests wait in a queue and are served one image at a time. The full API, including an
OpenAI-compatible route, is in [AGENTS.md](AGENTS.md#api).

## Stop

Press Ctrl-C in the server terminal. This stops the server and releases the GPUs. The
server also stops by itself after 15 minutes without a request.

You pay Modal per second while the GPUs are allocated; the start banner shows the hourly
price. If flopsmaxx reports that shutdown could not be confirmed, check
https://modal.com/apps.

Run flopsmaxx only in your own personal Modal workspace and environment. Anyone with
access to that environment can read the gated weights cached in its
`flopsmaxx-flux3-klein` Volume.

## Uninstall

```bash
uv run --no-dev flopsmaxx uninstall --purge
```

This removes the `~/.local/bin/flopsmaxx` link to this clone if you made one, and deletes
the saved Hugging Face token and the weights Volume in your Modal workspace. Then delete
the clone. Your Modal login (`~/.modal.toml`) is left alone.

## Troubleshooting

A run never asks questions. If it exits, the last `error:` line says what to fix.

### Exit codes

| Code | Meaning | What to do |
|---|---|---|
| `0` | Stopped normally (or printed usage with `--help`) | |
| `2` | Bad arguments, or local port already in use | Fix the command, or pick another `--port` |
| `3` | No Modal login | Run `login` again |
| `4` | Modal could not provide the GPUs | Try again later |
| `5` | Modal could not be contacted, the engine failed to start or stopped unexpectedly, or shutdown could not be confirmed | Check https://modal.com/apps and your Modal billing |
| `6` | A Hugging Face problem | See below |

### The Hugging Face licence check

| First line | Fix |
|---|---|
| `error: no Hugging Face token found` | Run `login`, or set `HF_TOKEN` |
| `error: Hugging Face rejected the token (not valid or expired)` | Make a new token |
| `error: FLUX 3 Klein license not accepted by Hugging Face account "<name>"` | Accept the licence with that account (or allow a fine-grained token to read gated repos) |
| `error: could not reach Hugging Face to check the license` | Hugging Face is down; try again later |

## For coding agents and developers

[AGENTS.md](AGENTS.md) has the steps for an agent and the full reference: API, status
lines, limits, how the engine is packaged, and how to develop flopsmaxx.

## Model licence

`flopsmaxx` downloads and runs `black-forest-labs/flux-3-image-klein`, which is governed by the FLUX Kommunity License. You are responsible for reviewing and complying with the model licence terms on Hugging Face.

- You must accept the [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md) on Hugging Face before flopsmaxx can download the model.
- It allows non-commercial use. Commercial use of generated images is allowed only for companies (with their affiliates) under 5 million USD annual revenue; otherwise you need a commercial licence from Black Forest Labs: https://bfl.ai/licensing
- You are responsible for filtering or reviewing generated content, and for disclosing that images are AI-generated where the law requires it.

See [NOTICE](NOTICE) for the attribution required by the licence.
