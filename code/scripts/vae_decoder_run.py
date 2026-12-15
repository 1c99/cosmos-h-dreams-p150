"""Streaming Wan2.1 VAE decode of the golden rollout latents (ar0, ar1, ...) on the p150 or, with --cpu, with diffusers
on the CPU in fp32, compared with the official-code decode goldens (ar{a}_vae.pt).

  PYTHONPATH=code:$TT_METAL_HOME python code/scripts/vae_decoder_run.py --ckpt $DATA/ckpt --goldens $DATA/goldens/v1 \
      --out vae.json [--cpu] [--perturb 0.05] [--repeat 2]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from tt_cosmos_dreams.metrics import compare, psnr
from tt_cosmos_dreams.vae_weights import wan21_decoder_to_diffusers

VAE = "lightx2v--Autoencoders/Wan2.1_VAE.pth"
TAE = "lightx2v--Autoencoders/lighttaew2_1.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--decoder", choices=["wan", "lighttae"], default="wan")
    ap.add_argument("--perturb", type=float, default=0.0, help="relative Gaussian weight noise (negative control)")
    ap.add_argument("--repeat", type=int, default=2, help="full rollouts decoded; the last one is timed warm")
    a = ap.parse_args()
    torch.manual_seed(0)
    raw = torch.load(a.ckpt / (VAE if a.decoder == "wan" else TAE), map_location="cpu", weights_only=False)
    state = wan21_decoder_to_diffusers(raw) if a.decoder == "wan" and not a.cpu else raw
    if a.perturb:
        state = {k: v + a.perturb * v.std() * torch.randn_like(v) if v.numel() > 1 else v for k, v in state.items()}
    steps = []
    while (a.goldens / f"ar{len(steps)}_clean.pt").exists():
        n = len(steps)
        steps.append((torch.load(a.goldens / f"ar{n}_clean.pt")["clean"], torch.load(a.goldens / f"ar{n}_{'vae' if a.decoder == 'wan' else 'lighttae'}.pt")["pixels"]))
    report = {"decoder": a.decoder, "backend": "cpu_fp32" if a.cpu else "tt", "perturb": a.perturb, "ar_steps": len(steps)}

    def rollout(decode, reset):
        reset()
        res, times = [], []
        for z, gold in steps:
            t = time.perf_counter()
            px = decode(z)
            times.append(time.perf_counter() - t)
            r = compare(px, gold)
            r["psnr_db"] = psnr(px, gold)
            r["frames"] = int(px.shape[1])
            res.append(r)
        return res, times

    if a.cpu:
        torch.set_num_threads(12)
        with torch.inference_mode():
            if a.decoder == "wan":
                from tt_cosmos_dreams.reference.vae import StreamingWanDecoderCPU, load_wan21

                dec = StreamingWanDecoderCPU(load_wan21(state))
                reset = dec.reset
            else:
                from tt_cosmos_dreams.reference.taehv import TAEHVDecoder

                dec = TAEHVDecoder(state)
                reset = dec.reset
            res, times = rollout(dec, reset)
        report.update(per_step=res, seconds=times)
    else:
        from tt_cosmos_dreams.tt.device import open_p150
        from tt_cosmos_dreams.tt.taehv import TtTAEHVDecoder
        from tt_cosmos_dreams.tt.vae_decoder import TtStreamingWanDecoder

        with open_p150() as device:
            t = time.perf_counter()
            dec = TtStreamingWanDecoder(device, state) if a.decoder == "wan" else TtTAEHVDecoder(device, state)
            report["load_s"] = time.perf_counter() - t
            runs = [rollout(dec, dec.reset) for _ in range(a.repeat)]
        report.update(per_step=runs[-1][0], seconds_per_run=[r[1] for r in runs],
                      first_run_per_step=runs[0][0])
    print(json.dumps(report, indent=1))
    a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
