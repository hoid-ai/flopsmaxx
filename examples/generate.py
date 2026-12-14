"""Generate one PNG image from a running flopsmaxx server."""
import json
from pathlib import Path
from urllib.request import Request, urlopen

# Prompt upsampling is not supported yet: long, descriptive prompts give the best images.
PROMPT = (
    'A lone lighthouse on a rocky headland at dusk, its lamp just switched on and '
    'throwing a warm beam across a restless sea. Waves burst white against black basalt '
    'below, and spray hangs in the cold air. The sky fades from deep violet overhead to '
    'burnt orange at the horizon, with thin clouds lit soft pink. Seabirds circle the '
    'tower. Shot on a full-frame camera with a 35mm lens at f/8, long exposure smoothing '
    'the water, crisp detail on weathered stone and peeling paint. Cinematic, moody, '
    'photorealistic, high dynamic range.'
)

req = Request(
    "http://127.0.0.1:8000/generate",
    data=json.dumps({"prompt": PROMPT}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urlopen(req) as response:
    Path("out.png").write_bytes(response.read())
    # gen = the engine's prompt-to-pixels time, engine = the whole round trip, in ms.
    print("Server-Timing:", response.headers.get("Server-Timing", "(none)"))
print("Saved out.png")
