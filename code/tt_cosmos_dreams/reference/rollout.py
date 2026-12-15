"""Streaming rollout: FlowMatch few-step sampler, first-frame injection, the sampler RNG and the per-frame K/V
cache, in the order upstream `DiffusionModel.generate` / `finalize` and `CosmosHTransformer` run them.

The sampler is backend independent. A backend owns the network and its K/V cache:
  begin(ar)                        prepare RoPE and the visible past frames for AR step `ar`
  forward(x, t, action, commit)    one DiT forward -> flow; commit=True stores this chunk's K/V (finalize)
`HostBackend` is the fp32 CPU reference; tt_cosmos_dreams.tt.rollout.DeviceBackend runs the p150."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor

from .dit import CosmosHDreamsDiT, patchify, rope_cos_sin, unpatchify, visible_frames

SEED = 1
DENOISING_4STEP = (1000, 937, 833, 625)
DENOISING_2STEP = (1000, 450)
SHIFT = 5.0


@dataclass(frozen=True)
class Schedule:
    timesteps: tuple[float, ...]
    sigmas: tuple[float, ...]


def flow_match_schedule(steps=DENOISING_4STEP, shift: float = SHIFT, n: int = 1000) -> Schedule:
    s = torch.linspace(1.0, 0.0, n + 1, dtype=torch.float32)[:-1]
    s = shift * s / (1.0 + (shift - 1.0) * s)
    t = s * n
    idx = [n - v for v in steps]
    return Schedule(tuple(t[i].item() for i in idx), tuple(s[i].item() for i in idx))


def num_actions(ar: int, len_t: int, per_frame: int = 4) -> int:
    """AR step 0 leads with the conditional frame, so it drives len_t - 1 frames."""
    return ((len_t - 1) if ar == 0 else len_t) * per_frame


def past_frames(start: int, c) -> list[int]:
    """Cached latent frames visible to the chunk starting at frame `start`."""
    return [f for f in visible_frames(start + c.len_t, c.window_t, c.sink_t) if f < start]


@dataclass
class RolloutState:
    """Image latent of the conditional frame (patchified, padded to a chunk), the sampler RNG (upstream
    DiffusionModel seed=1, one CPU generator for the whole rollout) and the AR step index."""

    image_patched: Tensor
    rng: torch.Generator
    ar: int = 0


def init_state(c, image_latent: Tensor, seed: int = SEED) -> RolloutState:
    image = F.pad(image_latent, (0, 0, 0, 0, 0, 0, 0, c.len_t - 1))
    return RolloutState(image_patched=patchify(image, c.patch), rng=torch.Generator().manual_seed(seed))


@dataclass
class HostBackend:
    model: CosmosHDreamsDiT
    text_embeddings: Tensor
    frame_kv: list = field(default_factory=list)  # frame_kv[f] = per block (k, v) of latent frame f

    def __post_init__(self):
        ctx = self.model.crossattn_proj(self.text_embeddings)
        self.ctx_kv = [blk.cross_attn.kv(ctx) for blk in self.model.blocks]

    def begin(self, ar: int):
        c = self.model.c
        start = ar * c.len_t
        self.rope = rope_cos_sin(c, start, c.len_t)
        frames = past_frames(start, c)
        self.past = None if not frames else [
            (torch.cat([self.frame_kv[f][i][0] for f in frames], 1), torch.cat([self.frame_kv[f][i][1] for f in frames], 1))
            for i in range(c.depth)]

    def forward(self, x, t, action, commit: bool, hook=None) -> Tensor:
        c = self.model.c
        flow, kv = self.model(x, t, action, self.rope, self.ctx_kv, self.past, c.len_t, hook=hook)
        if commit:
            S = c.tokens_per_frame
            for f in range(c.len_t):
                self.frame_kv.append([(k[:, f * S:(f + 1) * S], v[:, f * S:(f + 1) * S]) for k, v in kv])
        return flow


def ar_step(backend, st: RolloutState, action: Tensor | None, sched: Schedule, c, on_call=None) -> Tensor:
    """One AR step: len(sched) denoising forwards and the timestep-0 finalize forward that commits this chunk's
    K/V. Returns the clean latent [1, len_t, 16, H, W] (normalised, as the VAE decoders take it)."""
    S = c.tokens_per_frame
    backend.begin(st.ar)
    mask = torch.zeros(1, c.len_t * S, 1)
    mask[:, :S] = 1.0

    def inject(x):
        return x * (1 - mask) + st.image_patched * mask if st.ar == 0 else x

    noisy = torch.randn((1, c.len_t * S, c.patch_features), generator=st.rng, dtype=torch.float32)
    clean = None
    for i, (t, sigma) in enumerate(zip(sched.timesteps, sched.sigmas)):
        if i > 0:
            noisy = (1.0 - sigma) * clean + sigma * torch.empty_like(noisy).normal_(generator=st.rng)
        x = inject(noisy)
        flow = backend.forward(x, torch.tensor(t), action, commit=False)
        if on_call is not None:
            on_call(i, x, flow)
        clean = noisy - sigma * flow
    clean = inject(clean)
    flow = backend.forward(clean, torch.tensor(0.0), action, commit=True)
    if on_call is not None:
        on_call(len(sched.timesteps), clean, flow)
    st.ar += 1
    return unpatchify(clean, c, c.len_t)
