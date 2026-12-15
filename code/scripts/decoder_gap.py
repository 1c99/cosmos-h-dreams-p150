"""How far the two decoders are from each other: the official fp32 Wan2.1 VAE frames against the official fp32
lighttae frames of the same golden rollout latents (ar{a}_vae.pt vs ar{a}_lighttae.pt), per AR step.

  PYTHONPATH=code python code/scripts/decoder_gap.py --goldens $DATA/goldens/v1 --out decoder_gap.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tt_cosmos_dreams.metrics import compare, psnr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    per_step = []
    while (a.goldens / f"ar{len(per_step)}_vae.pt").exists():
        n = len(per_step)
        wan = torch.load(a.goldens / f"ar{n}_vae.pt")["pixels"]
        tae = torch.load(a.goldens / f"ar{n}_lighttae.pt")["pixels"]
        r = compare(tae, wan)
        r.update(psnr_db=psnr(tae, wan), frames=int(wan.shape[1]))
        per_step.append(r)
    a.out.write_text(json.dumps({"goldens": a.goldens.name, "reference": "Wan2.1 VAE (official, fp32)",
                                 "compared": "lighttae (official, fp32)", "per_step": per_step}, indent=1) + "\n")


if __name__ == "__main__":
    main()
