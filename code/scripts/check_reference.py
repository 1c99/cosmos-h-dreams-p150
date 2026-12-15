"""Compare the standalone fp32 reference (tt_cosmos_dreams.reference) with the official-code goldens of
make_goldens.py, call by call. Teacher-forced: every DiT call takes the golden input, and the self-attention K/V
cache is filled from the reference's own finalize forward (call 4) of each AR step.

  PYTHONPATH=code python code/scripts/check_reference.py --ckpt $DATA/ckpt --goldens $DATA/goldens/v1 --out report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tt_cosmos_dreams.metrics import compare
from tt_cosmos_dreams.reference.dit import load_dit
from tt_cosmos_dreams.reference.rollout import HostBackend

DIT = "nvidia--Cosmos-H-Dreams/checkpoints/model_ema_bf16_jhutabletop_288x512_h73.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    model = load_dit(str(a.ckpt / DIT))
    c = model.c
    g_ctx = torch.load(a.goldens / "context.pt")["context"]
    inputs = torch.load(a.goldens / "inputs.pt", weights_only=False)
    report = {}
    with torch.inference_mode():
        be = HostBackend(model, inputs["text_embeddings"])
        report["context"] = compare(model.crossattn_proj(inputs["text_embeddings"]), g_ctx)
        ar = 0
        while (a.goldens / f"ar{ar}_call0.pt").exists():
            be.begin(ar)
            n_calls = len(list(a.goldens.glob(f"ar{ar}_call*.pt")))
            for call in range(n_calls):
                g = torch.load(a.goldens / f"ar{ar}_call{call}.pt", weights_only=False)
                key = f"ar{ar}_call{call}"
                r = {"rope_cos": compare(be.rope[0], g["rope_freqs"][:, 0, 0].cos())}
                emb, lora = model.conditioning(g["timestep"], g["action"], c.len_t)
                r["t_emb_frames"] = compare(emb, g["t_emb_frames"])
                r["adaln_lora_frames"] = compare(lora, g["adaln_lora_frames"])
                r["x_embed"] = compare(model.embed(g["x_in"]), g["x_embed"])
                blocks = []
                flow = be.forward(g["x_in"], g["timestep"], g["action"], commit=call == n_calls - 1,
                                  hook=lambda i, x: blocks.append(x.clone()))
                if "blocks" in g:
                    r["blocks"] = [compare(x, gx) for x, gx in zip(blocks, g["blocks"])]
                r["flow"] = compare(flow, g["flow"])
                report[key] = r
                print(key, json.dumps({k: v for k, v in r.items() if k != "blocks"}), flush=True)
            ar += 1
    a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
