"""Run the official Cosmos-H-Dreams code (FlashDreams + cosmosHDreams) on CPU in fp32 for one short rollout and save
per-stage goldens.

Runs in a CPU venv with the upstream repo on PYTHONPATH (see code/scripts/README.md):

  PYTHONPATH=$UPSTREAM/flashdreams:$UPSTREAM/cosmosHDreams python code/scripts/make_goldens.py \
      --ckpt-dir $DATA/ckpt --upstream $UPSTREAM --out $DATA/goldens/v1 --ar-steps 3

Stages saved (all fp32, CPU):
  inputs.pt          conditional frame [1,1,3,288,512] in [-1,1], the action chunks, the CR1 empty-string embedding
  vae_encode.pt      Wan2.1 VAE latent of the conditional frame [1,1,16,36,64] (mean/std normalised)
  context.pt         crossattn_proj(CR1 embedding) [1,L,1024], computed once per rollout
  ar{a}_call{c}.pt   one DiT forward: patchified input, timestep, action chunk, x_embedder output, per-frame t_emb and
                     AdaLN-LoRA streams, RoPE freqs, the flow output; with --blocks-for also all 28 block outputs
  ar{a}_clean.pt     the clean latent of AR step a [1,3,16,36,64]
  ar{a}_vae.pt       streaming Wan2.1 VAE decode of that latent [1,T,3,288,512] in [-1,1]
  ar{a}_lighttae.pt  streaming TAEHV lighttae decode of the same latent
  manifest.json      versions, checkpoint and file sha256, shapes and summary stats
Calls 0..3 of an AR step are the 4 denoising forwards; call 4 is the KV-cache finalize forward at timestep 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

VARIANT = "cosmosHDreams-chunk3-4steps-vae-vae"
CKPT_FILES = {
    "dit": "nvidia--Cosmos-H-Dreams/checkpoints/model_ema_bf16_jhutabletop_288x512_h73.pt",
    "cr1": "nvidia--Cosmos-H-Dreams/checkpoints/cr1_empty_string_text_embeddings.pt",
    "vae": "lightx2v--Autoencoders/Wan2.1_VAE.pth",
    "lighttae": "lightx2v--Autoencoders/lighttaew2_1.pth",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def stats(t: torch.Tensor) -> dict:
    t = t.detach().double()
    return {"shape": list(t.shape), "mean": t.mean().item(), "std": t.std().item(), "absmax": t.abs().max().item()}


def git_head(path: Path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def build_pipeline(ckpt: Path, fp32: bool, seed: int | None = None):
    from cosmosHDreams.config import COSMOSHDREAMS_RUNNERS
    from flashdreams.infra.config import derive_config

    dtype = torch.float32 if fp32 else torch.bfloat16
    vae_over = dict(checkpoint_path=str(ckpt / CKPT_FILES["vae"]), dtype=dtype, use_cuda_graph=False)
    cfg = derive_config(
        COSMOSHDREAMS_RUNNERS[VARIANT].pipeline,
        image_encoder=vae_over,
        decoder=vae_over,
        diffusion_model=dict(
            transformer=dict(
                checkpoint_path=str(ckpt / CKPT_FILES["dit"]), dtype=dtype, compile_network=False,
                use_cuda_graph=False,
            ),
            **({} if seed is None else {"seed": seed}),
        ),
    )
    pipe = cfg.setup().eval()
    sdpa = torch.nn.functional.scaled_dot_product_attention
    for m in pipe.modules():
        if hasattr(m, "attn_op"):
            assert m.attn_op.device_mesh is None
            m.attn_op._impl = lambda query, key, value: sdpa(query, key, value)
    return pipe


def lighttae_decoder(ckpt: Path, fp32: bool):
    from cosmosHDreams.config import _teahv_decoder
    from flashdreams.infra.config import derive_config

    cfg = derive_config(
        _teahv_decoder(), checkpoint_path=str(ckpt / CKPT_FILES["lighttae"]),
        dtype=torch.float32 if fp32 else torch.bfloat16, use_cuda_graph=False,
    )
    return cfg.setup().eval()


class Recorder:
    """Captures every DiT network forward of the rollout through hooks on the upstream modules."""

    def __init__(self, net, out: Path, blocks_for: set[tuple[int, int]]):
        self.net, self.out, self.blocks_for = net, out, blocks_for
        self.ar, self.call, self.rec = -1, 0, None
        orig = net.forward

        def forward(x, timesteps, rope_freqs, cache, condition_video_input_mask, action=None, **kw):
            self.rec = {
                "x_in": x.clone(), "timestep": timesteps.clone(), "rope_freqs": rope_freqs.clone(),
                "cond_mask": condition_video_input_mask.clone(),
                "action": None if action is None else action.clone(), "kw": {k: v for k, v in kw.items()},
            }
            capture = (self.ar, self.call) in self.blocks_for
            hooks = [net.x_embedder.register_forward_hook(lambda m, i, o: self.rec.__setitem__("x_embed", o.clone()))]
            hooks.append(net.t_embedding_norm.register_forward_hook(
                lambda m, i, o: self.rec.__setitem__("t_emb_frames", o.clone())))
            if capture:
                self.rec["blocks"] = []
                for b in net.blocks:
                    hooks.append(b.register_forward_hook(lambda m, i, o: self.rec["blocks"].append(o.clone())))
            per_frame = x.shape[1] // kw["num_temporal_frames"]
            hooks.append(net.final_layer.register_forward_pre_hook(
                lambda m, args: self.rec.__setitem__("adaln_lora_frames", args[2][:, ::per_frame].clone())))
            try:
                y = orig(x, timesteps, rope_freqs, cache, condition_video_input_mask, action=action, **kw)
            finally:
                for h in hooks:
                    h.remove()
            self.rec["flow"] = y.clone()
            torch.save(self.rec, self.out / f"ar{self.ar}_call{self.call}.pt")
            self.call += 1
            return y

        net.forward = forward

    def start(self, ar: int):
        self.ar, self.call = ar, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ar-steps", type=int, default=3)
    ap.add_argument("--blocks-for", default="0:0,1:0", help="ar:call pairs whose 28 block outputs are saved")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--bf16", action="store_true", help="run the upstream production dtype instead of fp32")
    ap.add_argument("--seed", type=int, help="sampler seed (upstream default 1)")
    ap.add_argument("--action-offset", type=int, default=0, help="first action of trajectory.npy the rollout uses")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    a.out.mkdir(parents=True, exist_ok=True)
    fp32 = not a.bf16
    dtype = torch.float32 if fp32 else torch.bfloat16

    from cosmosHDreams.utils import load_conditional_frame, load_cr1_text_embeddings, pad_actions, pixel_frame_to_neg1_pos1

    t0 = time.time()
    pipe = build_pipeline(a.ckpt_dir, fp32, a.seed)
    tae = lighttae_decoder(a.ckpt_dir, fp32)
    tr = pipe.diffusion_model.transformer
    load_s = time.time() - t0

    ex = a.upstream / "assets/example_data/offline"
    frame = load_conditional_frame(str(ex / "episode_001866_frame0.png"), 0)
    import mediapy

    frame = mediapy.resize_image(frame, (288, 512))
    cond = pixel_frame_to_neg1_pos1(frame, device=torch.device("cpu"), dtype=dtype)
    actions_all = torch.from_numpy(pad_actions(np.load(ex / "trajectory.npy"), 44)).to(dtype).unsqueeze(0)
    text = load_cr1_text_embeddings(str(a.ckpt_dir / CKPT_FILES["cr1"])).to(dtype)

    blocks_for = {tuple(int(v) for v in p.split(":")) for p in a.blocks_for.split(",") if p}
    rec = Recorder(tr.network, a.out, blocks_for)

    timings = {}
    with torch.inference_mode():
        t = time.time()
        z_img = pipe.image_encoder(input=cond)
        timings["vae_encode_s"] = time.time() - t
        torch.save({"latent": z_img.clone()}, a.out / "vae_encode.pt")
        context = tr.network.crossattn_proj(text)
        torch.save({"context": context.clone()}, a.out / "context.pt")
        cache = pipe.initialize_cache_from_embeddings(text_embeddings=text, image_embeddings=z_img)
        tae_cache = tae.initialize_autoregressive_cache()
        offset, chunks = a.action_offset, []
        for ar in range(a.ar_steps):
            need = pipe.get_num_actions(ar)
            chunk = actions_all[:, offset: offset + need] if need else None
            chunks.append(chunk)
            rec.start(ar)
            t = time.time()
            pixels = pipe.generate(ar, cache, actions=chunk)
            timings[f"ar{ar}_generate_s"] = time.time() - t
            clean = cache.final_state.clean_latent
            torch.save({"clean_patched": clean.clone(), "clean": tr.unpatchify_and_maybe_gather_cp(clean).clone()},
                       a.out / f"ar{ar}_clean.pt")
            torch.save({"pixels": pixels.clone()}, a.out / f"ar{ar}_vae.pt")
            t = time.time()
            pipe.finalize(ar, cache)
            timings[f"ar{ar}_finalize_s"] = time.time() - t
            t = time.time()
            tae_pixels = tae(input=tr.unpatchify_and_maybe_gather_cp(clean), autoregressive_index=ar, cache=tae_cache)
            timings[f"ar{ar}_lighttae_s"] = time.time() - t
            torch.save({"pixels": tae_pixels.clone()}, a.out / f"ar{ar}_lighttae.pt")
            offset += need
        torch.save({"cond_pixels": cond, "actions": chunks, "text_embeddings": text, "frame_uint8": torch.from_numpy(frame)},
                   a.out / "inputs.pt")

    modules = sorted({type(m).__name__ for m in pipe.modules()})
    files = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(a.out.glob("*.pt"))}
    summary = {}
    for p in sorted(a.out.glob("ar*_*.pt")):
        d = torch.load(p, weights_only=False)
        summary[p.stem] = {k: stats(v) for k, v in d.items() if torch.is_tensor(v) and v.is_floating_point()}
        if "blocks" in d:
            summary[p.stem]["blocks"] = [stats(b) for b in d["blocks"]]
    summary["vae_encode"] = stats(z_img)
    summary["context"] = stats(context)
    import cosmosHDreams  # noqa: F401
    import flashdreams

    manifest = {
        "variant": VARIANT,
        "dtype": "float32 (bf16 checkpoint upcast)" if fp32 else "bfloat16",
        "device": "cpu",
        "attention_backend": "upstream ContextParallelAttention (cudnn/flash kernels only) with its single-rank _impl replaced by torch SDPA on CPU: same call, no mask, default scale",
        "rope": "pure PyTorch fallback (transformer_engine not installed)",
        "seed": pipe.diffusion_model.config.seed,
        "ar_steps": a.ar_steps,
        "actions_per_ar_step": [0 if c is None else int(c.shape[1]) for c in chunks],
        "denoising_timesteps": [float(v) for v in pipe.diffusion_model.scheduler.denoising_step_list],
        "denoising_sigmas": [float(v) for v in pipe.diffusion_model.scheduler.denoising_sigmas],
        "context_noise": pipe.diffusion_model.config.context_noise,
        "text_encoder_at_inference": any("Reason" in m or "UMT5" in m or "T5" in m for m in modules),
        "pipeline_module_types": modules,
        "inputs": {"frame": "assets/example_data/offline/episode_001866_frame0.png resized to 288x512 (mediapy)",
                   "actions": "assets/example_data/offline/trajectory.npy [168, 44]",
                   "action_offset": a.action_offset},
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
                     "flashdreams": getattr(flashdreams, "__version__", "?"),
                     "upstream_git": git_head(a.upstream), "cpu": platform.processor() or platform.machine(),
                     "threads": a.threads},
        "checkpoints": {k: {"path": v, "sha256": sha256(a.ckpt_dir / v)} for k, v in CKPT_FILES.items()},
        "timings": {"load_s": load_s, **timings},
        "files": files,
        "summary": summary,
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("wrote", a.out, json.dumps(manifest["timings"]))


if __name__ == "__main__":
    main()
