"""Closed rollout on the p150: the sampler drives every DiT forward on the device (DeviceBackend), each AR step's clean
latent is decoded on the device by the Wan2.1 VAE decoder and by lighttae. Against the official fp32 goldens: the
clean latents and the decoded pixels (PSNR) of the AR steps the goldens cover. Same seed, same noise, same actions.

  PYTHONPATH=code:$TT_METAL_HOME python code/scripts/rollout_device_run.py --ckpt $DATA/ckpt --goldens $DATA/goldens/v1 \
      --out rollout.json [--ar-steps 3] [--trajectory $UPSTREAM/assets/example_data/offline/trajectory.npy]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tt_cosmos_dreams.metrics import compare, psnr
from tt_cosmos_dreams.reference.dit import load_dit
from tt_cosmos_dreams.reference.rollout import ar_step, flow_match_schedule, init_state, num_actions
from tt_cosmos_dreams.vae_weights import wan21_decoder_to_diffusers

DIT = "nvidia--Cosmos-H-Dreams/checkpoints/model_ema_bf16_jhutabletop_288x512_h73.pt"
VAE = "lightx2v--Autoencoders/Wan2.1_VAE.pth"
TAE = "lightx2v--Autoencoders/lighttaew2_1.pth"


def action_chunks(inputs: dict, trajectory: Path | None, n: int, len_t: int) -> list[torch.Tensor]:
    chunks = list(inputs["actions"])
    if len(chunks) >= n:
        return chunks[:n]
    assert trajectory is not None, f"goldens hold {len(chunks)} action chunks; pass --trajectory for {n}"
    a = np.load(trajectory).astype(np.float32)
    a = np.concatenate([a, np.zeros((*a.shape[:-1], 44 - a.shape[-1]), np.float32)], -1) if a.shape[-1] < 44 else a
    out, off = [], 0
    for ar in range(n):
        k = num_actions(ar, len_t)
        assert off + k <= len(a), f"trajectory has {len(a)} actions, AR step {ar} needs up to {off + k}"
        out.append(torch.from_numpy(a[off:off + k])[None])
        off += k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ar-steps", type=int, default=3)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--trajectory", type=Path)
    ap.add_argument("--perturb", type=float, default=0.0, help="relative Gaussian noise on DiT block weights")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(8)
    model = load_dit(str(a.ckpt / DIT), dtype=torch.bfloat16)
    c = model.c
    if a.perturb:
        with torch.no_grad():
            for p in model.blocks.parameters():
                p.add_(a.perturb * p.float().std() * torch.randn_like(p, dtype=torch.float32))
    inputs = torch.load(a.goldens / "inputs.pt", weights_only=False)
    chunks = action_chunks(inputs, a.trajectory, a.ar_steps, c.len_t)
    image_latent = torch.load(a.goldens / "vae_encode.pt")["latent"]
    sched = flow_match_schedule()
    vae_sd = wan21_decoder_to_diffusers(torch.load(a.ckpt / VAE, map_location="cpu", weights_only=False))
    tae_sd = torch.load(a.ckpt / TAE, map_location="cpu", weights_only=False)

    from tt_cosmos_dreams.tt.device import open_p150
    from tt_cosmos_dreams.tt.dit import TtDiT
    from tt_cosmos_dreams.tt.rollout import DeviceBackend
    from tt_cosmos_dreams.tt.taehv import TtTAEHVDecoder
    from tt_cosmos_dreams.tt.vae_decoder import TtStreamingWanDecoder

    report = {"profile": a.profile, "perturb": a.perturb, "ar_steps": a.ar_steps, "image_latent": "official Wan2.1 encode (vae_encode.pt)",
              "steps": []}
    with open_p150() as device, torch.inference_mode():
        t0 = time.perf_counter()
        be = DeviceBackend(TtDiT(device, model, a.profile), model, inputs["text_embeddings"])
        wan, tae = TtStreamingWanDecoder(device, vae_sd), TtTAEHVDecoder(device, tae_sd)
        report["load_s"] = time.perf_counter() - t0
        seed = json.loads((a.goldens / "manifest.json").read_text())["seed"]
        report["seed"] = seed
        st = init_state(c, image_latent, seed)
        for ar in range(a.ar_steps):
            r = {"ar": ar}
            t = time.perf_counter()
            z = ar_step(be, st, chunks[ar], sched, c)
            r["dit_s"] = time.perf_counter() - t
            t = time.perf_counter()
            px_wan = wan(z)
            r["wan_decode_s"] = time.perf_counter() - t
            t = time.perf_counter()
            px_tae = tae(z)
            r["lighttae_decode_s"] = time.perf_counter() - t
            r["frames"] = int(px_wan.shape[1])
            if (a.goldens / f"ar{ar}_clean.pt").exists():
                r["clean_latent"] = compare(z, torch.load(a.goldens / f"ar{ar}_clean.pt")["clean"])
                for name, px in (("vae", px_wan), ("lighttae", px_tae)):
                    g = torch.load(a.goldens / f"ar{ar}_{name}.pt")["pixels"]
                    r[f"{name}_pixels"] = {**compare(px, g), "psnr_db": psnr(px, g)}
            report["steps"].append(r)
            print(json.dumps(r), flush=True)
    warm = report["steps"][1:]
    if warm:
        frames = sum(s["frames"] for s in warm)
        for dec in ("wan", "lighttae"):
            secs = sum(s["dit_s"] + s[f"{dec}_decode_s"] for s in warm)
            report[f"warm_fps_{dec}"] = frames / secs
        report["warm_fps_dit_only"] = frames / sum(s["dit_s"] for s in warm)
    print(json.dumps({k: v for k, v in report.items() if k != "steps"}))
    a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
