"""Python API: `CosmosHDreams.from_pretrained(...)`, then `reset(frame)` and `step(actions)` per AR step.

Backends (env COSMOS_DREAMS_BACKEND, or the `backend` argument):
  tt        the DiT, the K/V cache and the chosen decoder on the p150; the Wan2.1 encode of the conditional frame and
            the timestep / action conditioning MLPs on the host CPU
  cpu_fp32  the fp32 reference of every stage on the host CPU"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .reference.dit import load_dit
from .reference.rollout import HostBackend, ar_step, flow_match_schedule, init_state, num_actions

DIT_REPO, DIT_REVISION = "nvidia/Cosmos-H-Dreams", "cd02fd05d56edf0470140a21420dffabef415309"
DIT_FILE = "checkpoints/model_ema_bf16_jhutabletop_288x512_h73.pt"
CR1_FILE = "checkpoints/cr1_empty_string_text_embeddings.pt"
VAE_REPO, VAE_REVISION = "lightx2v/Autoencoders", "043793f3b3a2ea8db7d0ed8b5a0e8134436d529b"
VAE_FILE, TAE_FILE = "Wan2.1_VAE.pth", "lighttaew2_1.pth"
HEIGHT, WIDTH, ACTION_DIM = 288, 512, 44
BACKENDS, DECODERS = ("tt", "cpu_fp32"), ("lighttae", "wan")


@dataclass(frozen=True)
class Weights:
    dit: Path
    cr1: Path
    vae: Path
    tae: Path


def fetch_weights(weights_dir: str | None = None) -> Weights:
    """Local files under `weights_dir` (same relative names), else the pinned Hub revisions."""
    if weights_dir:
        d = Path(weights_dir)
        return Weights(d / DIT_FILE, d / CR1_FILE, d / VAE_FILE, d / TAE_FILE)
    from huggingface_hub import hf_hub_download

    def get(repo, rev, f):
        return Path(hf_hub_download(repo, f, revision=rev))

    return Weights(get(DIT_REPO, DIT_REVISION, DIT_FILE), get(DIT_REPO, DIT_REVISION, CR1_FILE),
                   get(VAE_REPO, VAE_REVISION, VAE_FILE), get(VAE_REPO, VAE_REVISION, TAE_FILE))


def to_model_frame(image: np.ndarray) -> torch.Tensor:
    """uint8 [H, W, 3] -> [1, 3, 288, 512], upstream `x / 128 - 1` (a PIL Lanczos resize first when the size
    differs)."""
    image = np.asarray(image)[..., :3].astype(np.uint8)
    if image.shape[:2] != (HEIGHT, WIDTH):
        from PIL import Image

        image = np.asarray(Image.fromarray(image).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float() / 128.0 - 1


def to_uint8(pixels: torch.Tensor) -> np.ndarray:
    """[1, T, 3, H, W] in [-1, 1] -> uint8 [T, H, W, 3]."""
    return ((pixels[0].permute(0, 2, 3, 1).float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).numpy()


def pad_actions(actions: np.ndarray) -> torch.Tensor:
    a = np.asarray(actions, np.float32)
    if a.ndim != 2 or a.shape[1] > ACTION_DIM:
        raise ValueError(f"actions must be [n, <= {ACTION_DIM}], got {a.shape}")
    return torch.from_numpy(np.pad(a, ((0, 0), (0, ACTION_DIM - a.shape[1]))))[None]


def load_cr1(path) -> torch.Tensor:
    """The fixed empty-string Cosmos-Reason1 text embedding, [1, L, D] (upstream `load_cr1_text_embeddings`)."""
    emb = torch.load(path, map_location="cpu", weights_only=False)
    emb = emb[0] if isinstance(emb, (list, tuple)) else emb
    emb = emb[None] if emb.dim() == 2 else emb
    return emb[:1].float()


class CosmosHDreams:
    DEFAULT_REVISION = DIT_REVISION

    def __init__(self, backend: str, profile: str, decoder: str, weights: Weights, device=None):
        if backend not in BACKENDS or decoder not in DECODERS:
            raise ValueError(f"backend {backend!r} (one of {BACKENDS}), decoder {decoder!r} (one of {DECODERS})")
        from .reference.taehv import TAEHVDecoder
        from .reference.vae import StreamingWanDecoderCPU, load_wan21

        self.backend, self.profile, self.decoder_name, self.device = backend, profile, decoder, device
        self.model = load_dit(str(weights.dit), dtype=torch.float32 if backend == "cpu_fp32" else torch.bfloat16)
        self.c = self.model.c
        self.text = load_cr1(weights.cr1)
        vae_sd = torch.load(weights.vae, map_location="cpu", weights_only=False)
        tae_sd = torch.load(weights.tae, map_location="cpu", weights_only=False)
        self.vae = load_wan21(vae_sd)
        if backend == "cpu_fp32":
            self.decoder = StreamingWanDecoderCPU(self.vae) if decoder == "wan" else TAEHVDecoder(tae_sd)
        else:
            from .tt.dit import TtDiT
            from .tt.taehv import TtTAEHVDecoder
            from .tt.vae_decoder import TtStreamingWanDecoder
            from .vae_weights import wan21_decoder_to_diffusers

            self.tt = TtDiT(device, self.model, profile)
            self.decoder = (TtStreamingWanDecoder(device, wan21_decoder_to_diffusers(vae_sd)) if decoder == "wan"
                            else TtTAEHVDecoder(device, tae_sd))
        self.sched = flow_match_schedule()
        self.state = None

    @classmethod
    def from_pretrained(cls, backend: str | None = None, profile: str | None = None, decoder: str | None = None,
                        weights_dir: str | None = None, device=None) -> "CosmosHDreams":
        backend = backend or os.environ.get("COSMOS_DREAMS_BACKEND", "tt")
        profile = profile or os.environ.get("COSMOS_DREAMS_PROFILE", "accurate")
        decoder = decoder or os.environ.get("COSMOS_DREAMS_DECODER", "lighttae")
        weights = fetch_weights(weights_dir or os.environ.get("COSMOS_DREAMS_WEIGHTS_DIR"))
        if backend == "tt" and device is None:
            import ttnn

            device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768)
        return cls(backend, profile, decoder, weights, device)

    def reset(self, image: np.ndarray, seed: int = 1) -> np.ndarray:
        """Start a rollout from one RGB frame (uint8 [H, W, 3]); returns that frame as the model sees it."""
        from .reference.vae import encode_frame

        frame = to_model_frame(image)
        latent = encode_frame(self.vae, frame)
        if self.backend == "tt":
            from .tt.rollout import DeviceBackend

            self.net = DeviceBackend(self.tt, self.model, self.text)
        else:
            self.net = HostBackend(self.model, self.text)
        self.decoder.reset()
        self.state = init_state(self.c, latent, seed)
        return to_uint8(frame[:, None])

    def actions_needed(self) -> int:
        return num_actions(self.state.ar if self.state else 0, self.c.len_t)

    @torch.inference_mode()
    def step(self, actions: np.ndarray) -> np.ndarray:
        """One AR step. actions [n, <=44] with n = actions_needed() (8 on the first step, 12 after); returns uint8
        frames [T, 288, 512, 3] (T = 9 on the first step, the conditional frame first, then 12)."""
        if self.state is None:
            raise RuntimeError("call reset(image) first")
        a = pad_actions(actions)
        if a.shape[1] != self.actions_needed():
            raise ValueError(f"AR step {self.state.ar} takes {self.actions_needed()} actions, got {a.shape[1]}")
        z = ar_step(self.net, self.state, a, self.sched, self.c)
        return to_uint8(self.decoder(z))

    def close(self):
        if self.backend == "tt" and self.device is not None:
            import ttnn

            ttnn.close_mesh_device(self.device)
            self.device = None
