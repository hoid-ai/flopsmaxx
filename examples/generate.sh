#!/usr/bin/env bash
set -euo pipefail

# Prompt upsampling is not supported yet: long, descriptive prompts give the best images.
# -D - prints the response headers, including Server-Timing (gen = GPU time in ms).
curl --fail --silent --show-error -D - -o out.png http://127.0.0.1:8000/generate \
  -d '{"prompt":"A lone lighthouse on a rocky headland at dusk, its lamp just switched on and throwing a warm beam across a restless sea. Waves burst white against black basalt below, and spray hangs in the cold air. The sky fades from deep violet overhead to burnt orange at the horizon, with thin clouds lit soft pink. Seabirds circle the tower. Shot on a full-frame camera with a 35mm lens at f/8, long exposure smoothing the water, crisp detail on weathered stone and peeling paint. Cinematic, moody, photorealistic, high dynamic range."}'

echo "Saved out.png"
