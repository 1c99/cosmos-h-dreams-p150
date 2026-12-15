"""Write the shipped sample from the official goldens: the conditional frame (288 x 512 PNG, as upstream resized it),
the first AR step's 8 actions, and the official fp32 output of that step for both decoders as 36 x 64 thumbnails
(`episode_001866.reference.json`).

  PYTHONPATH=code python code/scripts/make_sample_refs.py --goldens $DATA/goldens/v1
"""

import argparse
import base64
import json
from pathlib import Path

import torch
from PIL import Image

from tt_cosmos_dreams.api import to_uint8
from tt_cosmos_dreams.samples import THUMB, thumbnails

OUT = Path(__file__).resolve().parents[1] / "tt_cosmos_dreams" / "samples"

ap = argparse.ArgumentParser()
ap.add_argument("--goldens", type=Path, required=True)
a = ap.parse_args()
inputs = torch.load(a.goldens / "inputs.pt", weights_only=False)
manifest = json.loads((a.goldens / "manifest.json").read_text())
Image.fromarray(inputs["frame_uint8"].numpy()).save(OUT / "episode_001866_frame0.png", optimize=True)
actions = inputs["actions"][0][0].numpy()
ref = {"frame": "episode_001866_frame0.png", "seed": manifest["seed"], "actions": actions.round(6).tolist(),
       "thumbnail_hw": list(THUMB), "source": "official Cosmos-H-Dreams code, fp32 CPU, AR step 0",
       "upstream_git": manifest["versions"]["upstream_git"], "frames": {}}
for name in ("lighttae", "vae"):
    t = thumbnails(to_uint8(torch.load(a.goldens / f"ar0_{name}.pt")["pixels"]))
    ref["frames"]["wan" if name == "vae" else name] = {"shape": list(t.shape),
                                                       "uint8_b64": base64.b64encode(t.tobytes()).decode()}
(OUT / "episode_001866.reference.json").write_text(json.dumps(ref, indent=1) + "\n")
print("wrote", OUT)
