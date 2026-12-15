"""Rollout backend that runs every DiT forward on the p150 (tt_cosmos_dreams.reference.rollout drives the sampler).

On the device: the 28 blocks, the AdaLN-LoRA modulation, the final layer, the patch embedding and the K/V cache.
On the host (fp32, a few [3, 2048] vectors per call): the timestep sinusoid, the timestep and action MLPs, and the
one-time cross-attention K/V of the fixed CR1 context."""

from __future__ import annotations

import torch

from ..reference.dit import CosmosHDreamsDiT, rope_cos_sin
from ..reference.rollout import past_frames
from .dit import TtDiT


def host_conditioning_fp32(model: CosmosHDreamsDiT) -> None:
    for m in (model.t_embedder, model.t_embedding_norm, model.action_embedder_B_D, model.action_embedder_B_3D,
              model.crossattn_proj):
        m.float()


class DeviceBackend:
    def __init__(self, tt: TtDiT, model: CosmosHDreamsDiT, text_embeddings: torch.Tensor):
        self.tt, self.model, self.c = tt, model, model.c
        host_conditioning_fp32(model)
        with torch.inference_mode():
            ctx = model.crossattn_proj(text_embeddings.float())
            kv = {}
            for i in tt.block_ids:
                ca = model.blocks[i].cross_attn
                dtype = ca.k_proj.weight.dtype
                ca.float()
                kv[i] = ca.kv(ctx)
                ca.to(dtype)
        self.ctx_kv = tt.upload_ctx_kv(kv)
        self.frame_kv: dict[int, list] = {}

    def begin(self, ar: int):
        ttnn, c = self.tt.ttnn, self.c
        self.start = ar * c.len_t
        self.rope = self.tt.upload_rope(*rope_cos_sin(c, self.start, c.len_t))
        frames = past_frames(self.start, c)
        self.past = None if not frames else {
            i: (ttnn.concat([self.frame_kv[f][j][0] for f in frames], 2),
                ttnn.concat([self.frame_kv[f][j][1] for f in frames], 2)) for j, i in enumerate(self.tt.block_ids)}

    def forward(self, x, t, action, commit: bool, hook=None) -> torch.Tensor:
        ttnn, c = self.tt.ttnn, self.c
        with torch.inference_mode():
            emb, lora = self.model.conditioning(t, None if action is None else action.float(), c.len_t)
        flow, kv = self.tt.forward(x, emb, lora, self.rope, self.ctx_kv, self.past, c.len_t, hook=hook)
        if commit:
            for k, v in (self.past or {}).values():
                ttnn.deallocate(k)
                ttnn.deallocate(v)
            self.past = None
            S = c.tokens_per_frame
            for f in range(c.len_t):
                self.frame_kv[self.start + f] = [
                    tuple(ttnn.slice(t_, [0, 0, f * S, 0], [1, c.heads, (f + 1) * S, c.head_dim]) for t_ in kv_)
                    for kv_ in kv]
            keep = set(past_frames(self.start + c.len_t, c))
            for f in [f for f in self.frame_kv if f not in keep]:  # never visible again: the window only slides on
                for k, v in self.frame_kv.pop(f):
                    ttnn.deallocate(k)
                    ttnn.deallocate(v)
        return flow
