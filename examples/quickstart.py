"""Roll the world model forward from the shipped sample frame with its recorded actions and save the frames.

  COSMOS_DREAMS_BACKEND=tt python examples/quickstart.py --steps 3 --out rollout.npy
"""

import argparse
import json

import numpy as np
from PIL import Image

from tt_cosmos_dreams.api import CosmosHDreams
from tt_cosmos_dreams.samples import DIR, load_reference, thumb_psnr

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=1)
ap.add_argument("--actions", help=".npy [N, <=44] actions; default: the sample's 8 actions, then zeros")
ap.add_argument("--out", default="rollout.npy")
a = ap.parse_args()

ref = load_reference()
acts = np.load(a.actions) if a.actions else np.asarray(ref["actions"], np.float32)
m = CosmosHDreams.from_pretrained()
frames = [m.reset(np.asarray(Image.open(DIR / ref["frame"]).convert("RGB")), seed=ref["seed"])]
off = 0
for step in range(a.steps):
    n = m.actions_needed()
    chunk = acts[off:off + n] if off + n <= len(acts) else np.zeros((n, 44), np.float32)
    out = m.step(chunk)
    off += n
    if step == 0:
        want = ref["frames"].get(m.decoder_name)   # absent when the sample ships without its fp32 frames
        print(json.dumps({"backend": m.backend, "profile": m.profile, "decoder": m.decoder_name,
                          "thumb_psnr_db_vs_fp32": thumb_psnr(out, want["array"]) if want else None}))
    frames.append(out[1:] if step == 0 else out)  # step 0 repeats the conditional frame first
np.save(a.out, np.concatenate(frames))
m.close()
print("saved", a.out, np.concatenate(frames).shape)
