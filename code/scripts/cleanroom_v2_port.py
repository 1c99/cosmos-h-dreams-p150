"""Cosmos-H-Dreams adapter of cleanroom_v2.py: the closed rollouts of rollout_device_run.py, with the e2e metrics of
test_e2e_device.gates.json.

The references run the official Cosmos-H-Dreams code (make_goldens.py `build_pipeline` and `lighttae_decoder`,
FlashDreams + cosmosHDreams) on the CPU, so `refs` runs in the upstream venv with the upstream repo on PYTHONPATH and
`device` and `score` in the tt-metal environment. ref_fp32 is the official pipeline in float32 (the bf16 checkpoint
upcast), as the v1 goldens. ref_bf16 is the same pipeline built in bfloat16 (DiT, Wan2.1 VAE and lighttae weights,
conditional frame, actions and text embedding in bfloat16), its outputs cast back to float32. The sampler noise of the
bf16 run is drawn in float32 from the same generator and then rounded, so both references and the device start from
the same noise tensors. The device is the sampler with the DiT and its K/V cache on the p150 and both decoders on the
p150, fed the fp32 reference's Wan2.1 image latent, text embedding and action chunks (saved by `refs` under
eval/cache/v2/inputs/).

Splits, as the v1 gates: gate is seed 1 with actions 0-31 of the example trajectory, heldout is seed 7 with actions
80-111, both from the example frame; AR steps 0-2 (33 frames). A split's metric is its worst AR step."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from tt_cosmos_dreams._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)

PORT = "cosmos-h-dreams-p150"
PROFILES = ("accurate", "fast")
SPLITS = ("gate", "heldout")
METRICS = {s: ("clean_latent_pcc", "wan_psnr_db", "lighttae_psnr_db") for s in SPLITS}
ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("COSMOS_DREAMS_DATA", Path.home() / "data" / "cosmos-h-dreams-p150"))
CKPT, UPSTREAM = DATA / "ckpt", DATA / "upstream"
INPUTS = ROOT / "eval" / "cache" / "v2" / "inputs"
AR_STEPS = 3
SEED_OFFSET = {"gate": (1, 0), "heldout": (7, 80)}

sys.path.insert(0, str(Path(__file__).resolve().parent))


@dataclass(frozen=True)
class Split:
    name: str
    seed: int
    action_offset: int

    @property
    def names(self) -> tuple[str, ...]:
        return (f"seed{self.seed}_offset{self.action_offset}",)

    def describe(self) -> dict:
        ex = UPSTREAM / "assets/example_data/offline"
        files = {p.name: refmanifest.file_sha256(p) for p in (ex / "episode_001866_frame0.png", ex / "trajectory.npy")}
        inputs = INPUTS / f"{self.name}.safetensors"
        return {"seed": self.seed, "action_offset": self.action_offset, "ar_steps": AR_STEPS, "upstream_files": files,
                "device_inputs_sha256": refmanifest.file_sha256(inputs) if inputs.is_file() else None}


def load_split(split: str) -> Split:
    return Split(split, *SEED_OFFSET[split])


@contextmanager
def _fp32_noise():
    """Upstream draws its noise in the pipeline dtype; in a bfloat16 pipeline that is another random sequence, not the
    fp32 noise rounded. Draw it in float32 from the same generator and round it."""
    real_randn, real_normal = torch.randn, torch.Tensor.normal_

    def randn(*size, dtype=None, **kw):
        if dtype == torch.bfloat16:
            return real_randn(*size, dtype=torch.float32, **kw).to(torch.bfloat16)
        return real_randn(*size, dtype=dtype, **kw)

    def normal_(self, mean=0.0, std=1.0, *, generator=None):
        if self.dtype == torch.bfloat16:
            return self.copy_(real_normal(torch.empty_like(self, dtype=torch.float32), mean, std, generator=generator))
        return real_normal(self, mean, std, generator=generator)

    torch.randn, torch.Tensor.normal_ = randn, normal_
    try:
        yield
    finally:
        torch.randn, torch.Tensor.normal_ = real_randn, real_normal


def _rollout(s: Split, fp32: bool) -> dict[str, torch.Tensor]:
    import mediapy
    from cosmosHDreams.utils import load_conditional_frame, load_cr1_text_embeddings, pad_actions, pixel_frame_to_neg1_pos1

    import make_goldens as mg

    dtype = torch.float32 if fp32 else torch.bfloat16
    torch.manual_seed(0)
    pipe = mg.build_pipeline(CKPT, fp32, s.seed)
    tae = mg.lighttae_decoder(CKPT, fp32)
    tr = pipe.diffusion_model.transformer
    ex = UPSTREAM / "assets/example_data/offline"
    frame = mediapy.resize_image(load_conditional_frame(str(ex / "episode_001866_frame0.png"), 0), (288, 512))
    cond = pixel_frame_to_neg1_pos1(frame, device=torch.device("cpu"), dtype=dtype)
    actions_all = torch.from_numpy(pad_actions(np.load(ex / "trajectory.npy"), 44)).to(dtype).unsqueeze(0)
    text = load_cr1_text_embeddings(str(CKPT / mg.CKPT_FILES["cr1"])).to(dtype)
    out, chunks = {}, []
    with torch.inference_mode(), (_fp32_noise() if not fp32 else _nothing()):
        z_img = pipe.image_encoder(input=cond)
        cache = pipe.initialize_cache_from_embeddings(text_embeddings=text, image_embeddings=z_img)
        tae_cache = tae.initialize_autoregressive_cache()
        offset = s.action_offset
        for ar in range(AR_STEPS):
            need = pipe.get_num_actions(ar)
            chunk = actions_all[:, offset: offset + need] if need else None
            chunks.append(chunk)
            pixels = pipe.generate(ar, cache, actions=chunk)
            clean = tr.unpatchify_and_maybe_gather_cp(cache.final_state.clean_latent)
            out[f"ar{ar}.clean"] = clean.float().clone()
            out[f"ar{ar}.vae"] = pixels.float().clone()
            pipe.finalize(ar, cache)
            out[f"ar{ar}.lighttae"] = tae(input=clean, autoregressive_index=ar, cache=tae_cache).float().clone()
            offset += need
    if fp32:
        INPUTS.mkdir(parents=True, exist_ok=True)
        save_file({"image_latent": z_img.float().contiguous(), "text": text.float().contiguous(),
                   **{f"actions.{ar}": c.float().contiguous() for ar, c in enumerate(chunks) if c is not None}},
                  str(INPUTS / f"{s.name}.safetensors"))
    return out


@contextmanager
def _nothing():
    yield


def reference(dtype: torch.dtype):
    return lambda s: _rollout(s, dtype == torch.float32)


@contextmanager
def device(profile: str):
    from tt_cosmos_dreams.reference.dit import load_dit
    from tt_cosmos_dreams.reference.rollout import ar_step, flow_match_schedule, init_state
    from tt_cosmos_dreams.tt.device import open_p150
    from tt_cosmos_dreams.tt.dit import TtDiT
    from tt_cosmos_dreams.tt.rollout import DeviceBackend
    from tt_cosmos_dreams.tt.taehv import TtTAEHVDecoder
    from tt_cosmos_dreams.tt.vae_decoder import TtStreamingWanDecoder
    from tt_cosmos_dreams.vae_weights import wan21_decoder_to_diffusers

    import rollout_device_run as rdr

    torch.manual_seed(0)
    model = load_dit(str(CKPT / rdr.DIT), dtype=torch.bfloat16)
    vae_sd = wan21_decoder_to_diffusers(torch.load(CKPT / rdr.VAE, map_location="cpu", weights_only=False))
    tae_sd = torch.load(CKPT / rdr.TAE, map_location="cpu", weights_only=False)
    sched = flow_match_schedule()
    with open_p150() as dev, torch.inference_mode():
        tt = TtDiT(dev, model, profile)
        wan, tae = TtStreamingWanDecoder(dev, vae_sd), TtTAEHVDecoder(dev, tae_sd)

        def run(s: Split) -> dict[str, torch.Tensor]:
            inp = load_file(str(INPUTS / f"{s.name}.safetensors"))
            be = DeviceBackend(tt, model, inp["text"])
            wan.reset()
            tae.reset()
            st = init_state(model.c, inp["image_latent"], s.seed)
            out = {}
            for ar in range(AR_STEPS):
                z = ar_step(be, st, inp.get(f"actions.{ar}"), sched, model.c)
                out[f"ar{ar}.clean"] = z.float().clone()
                out[f"ar{ar}.vae"] = wan(z).float().clone()
                out[f"ar{ar}.lighttae"] = tae(z).float().clone()
            return out
        yield run


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    """rollout_device_run.py's comparisons with ref_fp32 per AR step, and the split's worst step."""
    from tt_cosmos_dreams.metrics import compare, psnr

    steps = range(AR_STEPS)
    return {"clean_latent_pcc": min(compare(out[f"ar{a}.clean"], ref[f"ar{a}.clean"])["pcc"] for a in steps),
            "wan_psnr_db": min(psnr(out[f"ar{a}.vae"], ref[f"ar{a}.vae"]) for a in steps),
            "lighttae_psnr_db": min(psnr(out[f"ar{a}.lighttae"], ref[f"ar{a}.lighttae"]) for a in steps)}


def synthetic_split(split: str) -> Split:
    return load_split(split)


def synthetic_outputs(split: str) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {f"ar{a}.{k}": torch.randn(1, 2, 3, 4, generator=g) for a in range(AR_STEPS)
            for k in ("clean", "vae", "lighttae")}
