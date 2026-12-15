"""Warm speed of the rollout through the Python API: per AR step, the DiT part (5 forwards and the sampler) and the
decode, timed separately; N steps after W warm-up steps, p50 and p90, frames per second.

  COSMOS_DREAMS_WEIGHTS_DIR=... python code/scripts/bench.py --backend tt --profile accurate --decoder lighttae \
      --steps 12 --warmup 2 --out bench.json
"""

import argparse
import json
import time

import numpy as np
import torch
from PIL import Image

from tt_cosmos_dreams.api import CosmosHDreams, to_uint8
from tt_cosmos_dreams.reference.rollout import ar_step
from tt_cosmos_dreams.samples import DIR, load_reference


def pct(v, q):
    return float(np.percentile(np.asarray(v), q))


ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="tt")
ap.add_argument("--profile", default="accurate")
ap.add_argument("--decoder", default="lighttae")
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--warmup", type=int, default=2)
ap.add_argument("--out")
a = ap.parse_args()
ref = load_reference()
m = CosmosHDreams.from_pretrained(backend=a.backend, profile=a.profile, decoder=a.decoder)
m.reset(np.asarray(Image.open(DIR / ref["frame"]).convert("RGB")), seed=ref["seed"])
rng = np.random.default_rng(0)
rows = []
with torch.inference_mode():
    for i in range(a.warmup + a.steps):
        acts = np.asarray(ref["actions"], np.float32) if i == 0 else rng.normal(0, 0.1, (m.actions_needed(), 44))
        t0 = time.perf_counter()
        z = ar_step(m.net, m.state, torch.from_numpy(np.asarray(acts, np.float32))[None], m.sched, m.c)
        t1 = time.perf_counter()
        frames = to_uint8(m.decoder(z))
        t2 = time.perf_counter()
        rows.append({"step": i, "dit_s": t1 - t0, "decode_s": t2 - t1, "frames": int(frames.shape[0])})
warm = rows[a.warmup:]
total = [r["dit_s"] + r["decode_s"] for r in warm]
out = {"backend": a.backend, "profile": a.profile, "decoder": a.decoder, "N": len(warm),
       "step_s_p50": pct(total, 50), "step_s_p90": pct(total, 90),
       "dit_s_p50": pct([r["dit_s"] for r in warm], 50), "decode_s_p50": pct([r["decode_s"] for r in warm], 50),
       "fps": sum(r["frames"] for r in warm) / sum(total), "rows": rows}
print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
if a.out:
    open(a.out, "w").write(json.dumps(out, indent=1) + "\n")
m.close()
