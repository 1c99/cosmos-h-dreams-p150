"""Render a frame strip of a rollout from the shipped sample frame and record it in media/ATTRIBUTION.md.

  python code/scripts/make_demo.py --steps 4 --every 6 --out media/rollout_strip.png
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from tt_cosmos_dreams.api import CosmosHDreams
from tt_cosmos_dreams.samples import DIR, load_reference

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--every", type=int, default=6)
ap.add_argument("--actions", help=".npy actions; default: the sample's 8, then the trajectory file if given")
ap.add_argument("--out", type=Path, default=ROOT / "media" / "rollout_strip.png")
a = ap.parse_args()
ref = load_reference()
acts = np.load(a.actions) if a.actions else np.asarray(ref["actions"], np.float32)
m = CosmosHDreams.from_pretrained()
frames = [m.reset(np.asarray(Image.open(DIR / ref["frame"]).convert("RGB")), seed=ref["seed"])]
off = 0
for s in range(a.steps):
    n = m.actions_needed()
    chunk = acts[off:off + n] if off + n <= len(acts) else np.zeros((n, 44), np.float32)
    frames.append(m.step(chunk)[1 if s == 0 else 0:])
    off += n
video = np.concatenate(frames)[:: a.every]
strip = np.concatenate([f[::2, ::2] for f in video], 1)
a.out.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(strip).save(a.out, optimize=True)
(ROOT / "media" / "ATTRIBUTION.md").write_text(
    "# media/: sources and licences\n\n"
    f"| file | source | licence | rendered with |\n| --- | --- | --- | --- |\n"
    f"| `{a.out.name}` | every {a.every}th frame of a {a.steps}-step rollout from the shipped sample frame "
    "(`code/tt_cosmos_dreams/samples/episode_001866_frame0.png`, from the Cosmos-H-Dreams repository), half size | "
    f"Apache-2.0 (input frame); generated frames | backend {m.backend}, profile {m.profile}, decoder {m.decoder_name} |\n\n"
    "Research use only. Generated frames are not real surgical video.\n")
m.close()
print("wrote", a.out, strip.shape)
