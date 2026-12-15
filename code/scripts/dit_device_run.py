"""Cosmos-H-Dreams DiT on the p150 against the official-code goldens.

Stage "blocks": every block alone on ar0 call 0, input = the golden output of the block before (teacher forced).
Stage "forward": full DiT forwards, every call of every golden AR step with its golden input, the self-attention
K/V cache filled on the device by the finalize forward (call 4) of each step; flow and (where saved) all 28 block
outputs compared with the goldens.

  PYTHONPATH=code:$TT_METAL_HOME python code/scripts/dit_device_run.py --ckpt $DATA/ckpt --goldens $DATA/goldens/v1 \
      --out dit.json --stage blocks|forward [--profile accurate] [--perturb 0.05] [--max-blocks 28]
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from tt_cosmos_dreams.metrics import compare
from tt_cosmos_dreams.reference.dit import load_dit, rope_cos_sin

DIT = "nvidia--Cosmos-H-Dreams/checkpoints/model_ema_bf16_jhutabletop_288x512_h73.pt"


def fp32(m):
    return copy.deepcopy(m).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["blocks", "forward"], required=True)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--perturb", type=float, default=0.0, help="relative Gaussian noise on block weights")
    ap.add_argument("--max-blocks", type=int, default=28)
    ap.add_argument("--max-ar", type=int, default=99)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(8)

    model = load_dit(str(a.ckpt / DIT), dtype=torch.bfloat16)
    c = model.c
    if a.perturb:
        with torch.no_grad():
            for p in model.blocks.parameters():
                p.add_(a.perturb * p.float().std() * torch.randn_like(p, dtype=torch.float32))
    for m in (model.t_embedder, model.t_embedding_norm, model.action_embedder_B_D, model.action_embedder_B_3D):
        m.float()
    ctx = torch.load(a.goldens / "context.pt")["context"]
    blocks = list(range(a.max_blocks)) if a.stage == "blocks" else list(range(c.depth))
    with torch.inference_mode():
        ctx_kv = {i: fp32(model.blocks[i].cross_attn).kv(ctx) for i in blocks}

    def conditioning(t, action):
        return model.conditioning(t, None if action is None else action.float(), c.len_t)

    from tt_cosmos_dreams.tt.device import open_p150
    from tt_cosmos_dreams.tt.dit import TtDiT

    report = {"stage": a.stage, "profile": a.profile, "perturb": a.perturb}
    with open_p150() as device, torch.inference_mode():
        import ttnn

        t0 = time.perf_counter()
        tt = TtDiT(device, model, a.profile, blocks=blocks)
        dev_ctx = tt.upload_ctx_kv(ctx_kv)
        report["load_s"] = time.perf_counter() - t0

        if a.stage == "blocks":
            g = torch.load(a.goldens / "ar0_call0.pt", weights_only=False)
            emb, lora = conditioning(g["timestep"], g["action"])
            report["host_conditioning"] = {"t_emb": compare(emb, g["t_emb_frames"]),
                                           "lora": compare(lora, g["adaln_lora_frames"])}
            rope = tt.upload_rope(*rope_cos_sin(c, 0, c.len_t))
            cond = tt.conditioning(g["t_emb_frames"], g["adaln_lora_frames"])
            res = []
            for i in blocks:
                x_in = g["x_embed"] if i == 0 else g["blocks"][i - 1]
                x = tt.upload_frames(x_in, c.len_t)
                t = time.perf_counter()
                y, _ = tt.block(i, x, tt.modulation(i, cond), rope, None, dev_ctx[i])
                ttnn.synchronize_device(device)
                dt = time.perf_counter() - t
                r = compare(tt.to_host(y).reshape(g["blocks"][i].shape), g["blocks"][i])
                r["s"] = dt
                res.append(r)
                print(i, json.dumps(r), flush=True)
            report["blocks"] = res
        else:
            from tt_cosmos_dreams.tt.rollout import DeviceBackend

            be = DeviceBackend(tt, model, torch.load(a.goldens / "inputs.pt", weights_only=False)["text_embeddings"])
            calls = {}
            ar = 0
            while (a.goldens / f"ar{ar}_call0.pt").exists() and ar < a.max_ar:
                be.begin(ar)
                n_calls = len(list(a.goldens.glob(f"ar{ar}_call*.pt")))
                for call in range(n_calls):
                    g = torch.load(a.goldens / f"ar{ar}_call{call}.pt", weights_only=False)
                    outs = []
                    t = time.perf_counter()
                    flow = be.forward(g["x_in"], g["timestep"], g["action"], commit=call == n_calls - 1,
                                      hook=(lambda i, x: outs.append(tt.to_host(x))) if "blocks" in g else None)
                    dt = time.perf_counter() - t
                    r = {"flow": compare(flow, g["flow"]), "s": dt, "timestep": float(g["timestep"]),
                         "hooked": "blocks" in g}
                    if "blocks" in g:
                        r["blocks"] = [compare(x.reshape(gx.shape), gx) for x, gx in zip(outs, g["blocks"])]
                    calls[f"ar{ar}_call{call}"] = r
                    print(f"ar{ar}_call{call}", json.dumps({k: v for k, v in r.items() if k != "blocks"}), flush=True)
                ar += 1
            report["calls"] = calls
            timed = [v["s"] for k, v in calls.items() if k != "ar0_call0" and not v["hooked"]]
            report["warm_forward_s_median"] = sorted(timed)[len(timed) // 2] if timed else None
    print(json.dumps({k: v for k, v in report.items() if k not in ("blocks", "calls")}))
    a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
