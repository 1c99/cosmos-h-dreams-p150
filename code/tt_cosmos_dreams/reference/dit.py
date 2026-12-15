"""Standalone fp32 PyTorch reference of the Cosmos-H-Dreams action-conditioned DiT (2B, 28 blocks).

Mirrors `cosmosHDreams/transformer/impl/{network,modules,rope}.py` from NVIDIA's Cosmos-H-Dreams repo (Apache-2.0) at
the commit recorded in code/tt_cosmos_dreams/tests/goldens/manifest.json, without the CUDA-only pieces (cuDNN SDPA,
CUDA graphs, context parallelism). Module and parameter names match the upstream checkpoint so its state dict loads
1:1. The streaming KV cache is kept per latent frame instead of the upstream rolling buffer; `visible_frames` gives
the same token set (sink frame + rolling window).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class DiTConfig:
    in_channels: int = 16
    patch: int = 2
    dim: int = 2048
    depth: int = 28
    heads: int = 16
    mlp_ratio: float = 4.0
    adaln_lora_dim: int = 256
    ctx_in: int = 100352
    ctx_dim: int = 1024
    action_dim: int = 44
    actions_per_frame: int = 4
    timestep_scale: float = 0.001
    latent_hw: tuple[int, int] = (36, 64)
    len_t: int = 3
    window_t: int = 11
    sink_t: int = 1
    rope_extrapolation: tuple[float, float, float] = (1.0, 3.0, 3.0)  # (t, h, w)

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def tokens_per_frame(self) -> int:
        return (self.latent_hw[0] // self.patch) * (self.latent_hw[1] // self.patch)

    @property
    def patch_features(self) -> int:
        return self.in_channels * self.patch * self.patch


COSMOS_H_DREAMS = DiTConfig()


def visible_frames(end: int, window_t: int, sink_t: int) -> list[int]:
    """Latent frame indices one chunk ending (exclusive) at `end` attends to: the sink frames and the last
    `window_t` frames, matching upstream BlockKVCache with sink_size_t + window_size_t frames."""
    window = list(range(max(sink_t, end - window_t), end))
    return list(range(min(sink_t, end))) + window


class Mlp(nn.Module):
    def __init__(self, i: int, h: int, o: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(i, h), nn.Linear(h, o)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class GPT2FeedForward(nn.Module):
    def __init__(self, d: int, f: int):
        super().__init__()
        self.layer1, self.layer2 = nn.Linear(d, f, bias=False), nn.Linear(f, d, bias=False)

    def forward(self, x):
        return self.layer2(F.gelu(self.layer1(x)))


class TimestepEmbedding(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.linear_1 = nn.Linear(d, d, bias=False)
        self.linear_2 = nn.Linear(d, 3 * d, bias=False)

    def forward(self, x):
        return x, self.linear_2(F.silu(self.linear_1(x)))


class PatchEmbed(nn.Module):
    def __init__(self, in_features: int, d: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Identity(), nn.Linear(in_features, d, bias=False))

    def forward(self, x):
        return self.proj(x)


def adaln(d: int, r: int, n: int) -> nn.Sequential:
    return nn.Sequential(nn.SiLU(), nn.Linear(d, r, bias=False), nn.Linear(r, n * d, bias=False))


def rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x [B, L, H, Dh]; cos/sin [L, Dh]."""
    return x * cos[None, :, None] + rotate_half(x) * sin[None, :, None]


class Attention(nn.Module):
    def __init__(self, d: int, ctx: int, heads: int):
        super().__init__()
        self.heads, self.hd = heads, d // heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(ctx, d, bias=False)
        self.v_proj = nn.Linear(ctx, d, bias=False)
        self.output_proj = nn.Linear(d, d, bias=False)
        self.q_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.hd, eps=1e-6)

    def kv(self, src: Tensor, rope: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
        B, L, _ = src.shape
        k = self.k_norm(self.k_proj(src).reshape(B, L, self.heads, self.hd))
        v = self.v_proj(src).reshape(B, L, self.heads, self.hd)
        if rope is not None:
            k = apply_rope(k, *rope)
        return k, v

    def attend(self, x: Tensor, k: Tensor, v: Tensor, rope: tuple[Tensor, Tensor] | None = None) -> Tensor:
        B, L, D = x.shape
        q = self.q_norm(self.q_proj(x).reshape(B, L, self.heads, self.hd))
        if rope is not None:
            q = apply_rope(q, *rope)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.output_proj(o.transpose(1, 2).reshape(B, L, D))


class Block(nn.Module):
    def __init__(self, c: DiTConfig):
        super().__init__()
        d = c.dim
        self.layer_norm_self_attn = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(d, d, c.heads)
        self.layer_norm_cross_attn = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.cross_attn = Attention(d, c.ctx_dim, c.heads)
        self.layer_norm_mlp = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = GPT2FeedForward(d, int(d * c.mlp_ratio))
        self.adaln_modulation_self_attn = adaln(d, c.adaln_lora_dim, 3)
        self.adaln_modulation_cross_attn = adaln(d, c.adaln_lora_dim, 3)
        self.adaln_modulation_mlp = adaln(d, c.adaln_lora_dim, 3)

    def modulation(self, emb: Tensor, lora: Tensor) -> list[Tensor]:
        """Per-frame (shift, scale, gate) x3 from emb [B, T, D] and the AdaLN-LoRA stream [B, T, 3D]."""
        out = []
        for m in (self.adaln_modulation_self_attn, self.adaln_modulation_cross_attn, self.adaln_modulation_mlp):
            out += list((m(emb) + lora).chunk(3, dim=-1))
        return out

    def forward(self, x, mod, rope, past_kv, ctx_kv, frames: int):
        """x [B, T*S, D]; mod: 9 per-frame tensors [B, T, D]; past_kv: (k, v) of the visible cached frames or None.
        Returns (x, (k, v) of this chunk)."""
        B, L, D = x.shape

        def expand(t):
            return t.repeat_interleave(L // frames, dim=1)

        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = [expand(t) for t in mod]
        h = self.layer_norm_self_attn(x) * (1 + sc1) + sh1
        k, v = self.self_attn.kv(h, rope)
        kk, vv = (k, v) if past_kv is None else (torch.cat([past_kv[0], k], 1), torch.cat([past_kv[1], v], 1))
        x = x + g1 * self.self_attn.attend(h, kk, vv, rope)
        h = self.layer_norm_cross_attn(x) * (1 + sc2) + sh2
        x = x + g2 * self.cross_attn.attend(h, *ctx_kv)
        h = self.layer_norm_mlp(x) * (1 + sc3) + sh3
        return x + g3 * self.mlp(h), (k, v)


class FinalLayer(nn.Module):
    def __init__(self, c: DiTConfig):
        super().__init__()
        self.layer_norm = nn.LayerNorm(c.dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(c.dim, c.patch * c.patch * c.in_channels, bias=False)
        self.adaln_modulation = adaln(c.dim, c.adaln_lora_dim, 2)

    def forward(self, x, emb, lora, frames: int):
        shift, scale = (self.adaln_modulation(emb) + lora[..., : 2 * emb.shape[-1]]).chunk(2, dim=-1)
        rep = x.shape[1] // frames
        return self.linear(self.layer_norm(x) * (1 + scale.repeat_interleave(rep, 1)) + shift.repeat_interleave(rep, 1))


def rope_cos_sin(c: DiTConfig, t_offset: int, frames: int) -> tuple[Tensor, Tensor]:
    """cos/sin [frames*S, head_dim] for latent frames t_offset .. t_offset+frames-1, layout (t, h, w)."""
    hd = c.head_dim
    dh = dw = hd // 6 * 2
    dt = hd - dh - dw

    def base(dim, ratio):
        r = torch.arange(0, dim, 2, dtype=torch.float32)[: dim // 2] / dim
        return 1.0 / ((10000.0 * ratio ** (dim / (dim - 2))) ** r)

    et, eh, ew = c.rope_extrapolation
    ph, pw = c.latent_hw[0] // c.patch, c.latent_hw[1] // c.patch
    ft = torch.outer(torch.arange(frames, dtype=torch.float32), base(dt, et))
    ft = ft + t_offset * base(dt, et)
    fh = torch.outer(torch.arange(ph, dtype=torch.float32), base(dh, eh))
    fw = torch.outer(torch.arange(pw, dtype=torch.float32), base(dw, ew))
    ft = ft[:, None, None].expand(frames, ph, pw, -1)
    fh = fh[None, :, None].expand(frames, ph, pw, -1)
    fw = fw[None, None, :].expand(frames, ph, pw, -1)
    f = torch.cat([ft, fh, fw], -1).reshape(frames * ph * pw, -1)
    f = torch.cat([f, f], -1)
    return f.cos(), f.sin()


def patchify(z: Tensor, p: int) -> Tensor:
    """[B, T, C, H, W] -> [B, T*(H/p)*(W/p), C*p*p] (upstream 'b (t kt) c (h kh) (w kw) -> b (t h w) (c kt kh kw)')."""
    B, T, C, H, W = z.shape
    z = z.reshape(B, T, C, H // p, p, W // p, p).permute(0, 1, 3, 5, 2, 4, 6)
    return z.reshape(B, T * (H // p) * (W // p), C * p * p)


def unpatchify(x: Tensor, c: DiTConfig, frames: int) -> Tensor:
    """Inverse of patchify for the fused final layer layout (c kt kh kw)."""
    p, (H, W) = c.patch, c.latent_hw
    B = x.shape[0]
    x = x.reshape(B, frames, H // p, W // p, c.in_channels, p, p).permute(0, 1, 4, 2, 5, 3, 6)
    return x.reshape(B, frames, c.in_channels, H, W)


class CosmosHDreamsDiT(nn.Module):
    def __init__(self, c: DiTConfig = COSMOS_H_DREAMS):
        super().__init__()
        self.c = c
        d = c.dim
        self.x_embedder = PatchEmbed((c.in_channels + 1) * c.patch * c.patch, d)
        self.t_embedder = nn.Sequential(nn.Identity(), TimestepEmbedding(d))
        self.t_embedding_norm = nn.RMSNorm(d, eps=1e-6)
        a_in = c.action_dim * c.actions_per_frame
        self.action_embedder_B_D = Mlp(a_in, 4 * d, d)
        self.action_embedder_B_3D = Mlp(a_in, 4 * d, 3 * d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.depth))
        self.final_layer = FinalLayer(c)
        self.crossattn_proj = nn.Sequential(nn.Linear(c.ctx_in, c.ctx_dim), nn.GELU())

    def timestep_sinusoid(self, t: Tensor) -> Tensor:
        half = self.c.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
        e = (t * self.c.timestep_scale).float().reshape(1, 1) * freqs
        return torch.cat([e.cos(), e.sin()], -1)

    def conditioning(self, timestep: Tensor, action: Tensor | None, frames: int) -> tuple[Tensor, Tensor]:
        """Per-frame (t_emb [1, T, D] after t_embedding_norm, AdaLN-LoRA [1, T, 3D])."""
        d = self.c.dim
        emb, lora = self.t_embedder(self.timestep_sinusoid(timestep))
        emb, lora = emb.reshape(1, 1, d).expand(1, frames, d), lora.reshape(1, 1, 3 * d).expand(1, frames, 3 * d)
        if action is not None:
            a = action.reshape(1, -1, self.c.actions_per_frame * self.c.action_dim)
            pad = frames - a.shape[1]
            eb, e3 = self.action_embedder_B_D(a), self.action_embedder_B_3D(a)
            emb = emb + F.pad(eb, (0, 0, pad, 0))
            lora = lora + F.pad(e3, (0, 0, pad, 0))
        return self.t_embedding_norm(emb), lora

    def embed(self, x_patched: Tensor) -> Tensor:
        """Patch embedding of the noisy latent with the all-zero condition-mask channel appended."""
        mask = torch.zeros(*x_patched.shape[:-1], self.c.patch * self.c.patch, dtype=x_patched.dtype)
        return self.x_embedder(torch.cat([x_patched, mask], -1))

    def forward(self, x_patched, timestep, action, rope, ctx_kv, past_kv, frames: int, hook=None):
        """One DiT forward over a chunk. past_kv: per block (k, v) of the visible cached frames, or None.
        Returns (flow [B, L, 64], per-block (k, v) of this chunk)."""
        emb, lora = self.conditioning(timestep, action, frames)
        x = self.embed(x_patched)
        new_kv = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, blk.modulation(emb, lora), rope, None if past_kv is None else past_kv[i], ctx_kv[i], frames)
            new_kv.append(kv)
            if hook is not None:
                hook(i, x)
        return self.final_layer(x, emb, lora, frames), new_kv


def unwrap_state_dict(sd: dict) -> dict[str, Tensor]:
    """The upstream `_default_state_dict_transform` plus its key filter and the two load-time weight fusions."""
    for _ in range(4):
        if sd and all(torch.is_tensor(v) for v in sd.values()):
            break
        sd = next(sd[k] for k in ("state_dict", "model", "module", "net", "ema", "net_ema", "model_ema") if k in sd)
    for prefix in ("module.", "net.", "_orig_mod.", "model."):
        if all(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):]: v for k, v in sd.items()}
            break
    sd = {k: v for k, v in sd.items() if not any(s in k for s in ("_extra_state", "pos_embedder", "accum"))}
    p, c = COSMOS_H_DREAMS.patch, COSMOS_H_DREAMS.in_channels
    w = sd["x_embedder.proj.1.weight"]
    sd["x_embedder.proj.1.weight"] = w[:, : (c + 1) * p * p].contiguous()
    lw = sd["final_layer.linear.weight"]
    sd["final_layer.linear.weight"] = (
        lw.reshape(1, p, p, c, -1).permute(3, 0, 1, 2, 4).reshape(lw.shape).contiguous()
    )
    return sd


def load_dit(path: str, dtype=torch.float32) -> CosmosHDreamsDiT:
    sd = unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=False, mmap=True))
    m = CosmosHDreamsDiT()
    m.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=True)
    return m.to(dtype).eval()
