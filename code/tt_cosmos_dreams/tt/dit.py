"""TTNN implementation of the Cosmos-H-Dreams DiT forward (28 AdaLN-LoRA blocks, self-attention over a streaming
per-frame K/V cache, cross-attention to the fixed CR1 context, GELU MLP) on one p150.

Layout: activations are [1, T, S, D] (T latent frames of S = 576 tokens) so the per-frame AdaLN tensors [1, T, 1, D]
broadcast over the tokens of their frame. Attention runs on [1, H, T*S, 128] heads. Weights come from the fp32 / bf16
reference module (tt_cosmos_dreams.reference.dit), whose parameter names match the upstream checkpoint."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..reference.dit import CosmosHDreamsDiT, rotate_half
from .profiles import PROFILES


def _rope_matrix(hd: int) -> torch.Tensor:
    """R with x @ R == rotate_half(x) for a row vector x of size hd."""
    return rotate_half(torch.eye(hd))


@dataclass
class BlockW:
    ada1: object      # [D, 3r]   first AdaLN-LoRA linears of the three branches, side by side
    ada2: list        # 3 x [r, 3D]
    qkv: object       # [D, 3D]
    q_norm: object
    k_norm: object
    o: object
    xq: object        # cross-attn q [D, D]
    xq_norm: object
    xo: object
    fc1: object
    fc2: object


class TtDiT:
    def __init__(self, device, model: CosmosHDreamsDiT, profile: str = "accurate", blocks: list[int] | None = None):
        import ttnn

        self.ttnn, self.device, self.c = ttnn, device, model.c
        p = PROFILES[profile]
        self.profile = profile
        wdt = getattr(ttnn, p.weights)
        self.act = getattr(ttnn, p.activations)
        self.ckc = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=getattr(ttnn.MathFidelity, p.fidelity), math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True)
        # norms and the RoPE matmul run at HiFi4 in every profile: at HiFi2 they cost fast 2.4 dB of rollout PSNR and
        # saved no measurable time (dev/fast_precision_probe.py)
        self.norm_ckc = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=True)
        self.sdpa_ckc = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=False)
        grid = device.compute_with_storage_grid_size()
        # K chunks of one latent frame (self) and of the whole 512-token context (cross): fewer online-softmax
        # rescales, faster and closer to fp32 than 64-token chunks (dev/sdpa_sweep.py)
        self.sdpa_self = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=64,
                                                k_chunk_size=self.c.tokens_per_frame, exp_approx_mode=False)
        self.sdpa_cross = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=64, k_chunk_size=512,
                                                 exp_approx_mode=False)

        def lin(w, dtype=wdt):  # torch [out, in] -> device [in, out]
            return ttnn.from_torch(w.detach().float().t().contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                                   device=device)

        def vec(v):  # norm weight -> [1, 1, 1, n] bf16 row-major-friendly tile
            return ttnn.from_torch(v.detach().float().reshape(1, 1, 1, -1), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=device)

        self.lin, self.vec = lin, vec
        self.block_ids = list(range(self.c.depth)) if blocks is None else blocks
        self.blocks = {}
        for i in self.block_ids:
            b = model.blocks[i]
            ada = (b.adaln_modulation_self_attn, b.adaln_modulation_cross_attn, b.adaln_modulation_mlp)
            sa, ca = b.self_attn, b.cross_attn
            self.blocks[i] = BlockW(
                ada1=lin(torch.cat([m[1].weight for m in ada], 0)),
                ada2=[lin(m[2].weight) for m in ada],
                qkv=lin(torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], 0)),
                q_norm=vec(sa.q_norm.weight), k_norm=vec(sa.k_norm.weight), o=lin(sa.output_proj.weight),
                xq=lin(ca.q_proj.weight), xq_norm=vec(ca.q_norm.weight), xo=lin(ca.output_proj.weight),
                fc1=lin(b.mlp.layer1.weight), fc2=lin(b.mlp.layer2.weight))
        fl = model.final_layer
        self.final_ada1 = lin(fl.adaln_modulation[1].weight)
        self.final_ada2 = lin(fl.adaln_modulation[2].weight)
        self.final_lin = lin(fl.linear.weight, ttnn.bfloat16)
        self.x_embed = lin(torch.nn.functional.pad(model.x_embedder.proj[1].weight, (0, 96 - 68)), ttnn.bfloat16)
        self.rope_R = ttnn.from_torch(_rope_matrix(self.c.head_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                      device=device)
        self.r = self.c.adaln_lora_dim

    # ---- host <-> device -------------------------------------------------------------------------------------------
    def to_dev(self, t: torch.Tensor, dtype=None):
        return self.ttnn.from_torch(t.float(), dtype=dtype or self.act, layout=self.ttnn.TILE_LAYOUT,
                                    device=self.device)

    def to_host(self, t) -> torch.Tensor:
        return self.ttnn.to_torch(t, mesh_composer=self.ttnn.ConcatMeshToTensor(self.device, dim=0)).float()

    def upload_rope(self, cos: torch.Tensor, sin: torch.Tensor):
        """cos/sin [L, hd] -> device [1, 1, L, hd] (fp32 so the angle products keep their precision)."""
        f32 = self.ttnn.float32
        return self.to_dev(cos[None, None], f32), self.to_dev(sin[None, None], f32)

    def upload_frames(self, x: torch.Tensor, frames: int):
        """[1, T*S, n] -> device [1, T, S, n]."""
        return self.to_dev(x.reshape(1, frames, -1, x.shape[-1]))

    def upload_ctx_kv(self, ctx_kv: dict):
        """Per block (k, v) [1, Lc, H, hd] (reference layout, k already RMS-normed) -> device heads [1, H, Lc, hd]."""
        return {i: tuple(self.to_dev(t.transpose(1, 2).contiguous()) for t in ctx_kv[i]) for i in self.block_ids}

    # ---- pieces ------------------------------------------------------------------------------------------------------
    def mm(self, x, w, **kw):
        return self.ttnn.linear(x, w, compute_kernel_config=self.ckc, dtype=self.act, **kw)

    def conditioning(self, emb: torch.Tensor, lora: torch.Tensor):
        """emb [1, T, D] (after t_embedding_norm), lora [1, T, 3D] -> device silu(emb), emb, lora as [1, T, 1, n]."""
        T = emb.shape[1]
        e = self.to_dev(emb.reshape(1, T, 1, -1))
        return {"silu": self.ttnn.silu(e), "lora": self.to_dev(lora.reshape(1, T, 1, -1)), "T": T}

    def modulation(self, i: int, cond):
        """9 per-frame tensors [1, T, 1, D]: (shift, 1 + scale, gate) for self-attn, cross-attn and MLP."""
        ttnn, D, r = self.ttnn, self.c.dim, self.r
        w = self.blocks[i]
        a1 = self.mm(cond["silu"], w.ada1)
        out = []
        for j in range(3):
            m = ttnn.add(self.mm(ttnn.slice(a1, [0, 0, 0, j * r], [1, cond["T"], 1, (j + 1) * r]), w.ada2[j]),
                         cond["lora"])
            sh = ttnn.slice(m, [0, 0, 0, 0], [1, cond["T"], 1, D])
            sc = ttnn.add(ttnn.slice(m, [0, 0, 0, D], [1, cond["T"], 1, 2 * D]), 1.0)
            g = ttnn.slice(m, [0, 0, 0, 2 * D], [1, cond["T"], 1, 3 * D])
            out += [sh, sc, g]
        return out

    def modulate(self, x, shift, scale1):
        ln = self.ttnn.layer_norm(x, epsilon=1e-6, compute_kernel_config=self.norm_ckc)
        return self.ttnn.add(self.ttnn.multiply(ln, scale1), shift)

    def norm_heads(self, h, norm_w):
        return self.ttnn.rms_norm(h, weight=norm_w, epsilon=1e-6, compute_kernel_config=self.norm_ckc)

    def rope(self, x, cos, sin):
        ttnn = self.ttnn
        rot = ttnn.matmul(x, self.rope_R, compute_kernel_config=self.norm_ckc)
        return ttnn.add(ttnn.multiply(x, cos, dtype=self.act), ttnn.multiply(rot, sin, dtype=self.act))

    def attend(self, q, k, v, cfg):
        ttnn = self.ttnn
        o = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, program_config=cfg,
                                                          compute_kernel_config=self.sdpa_ckc)
        return ttnn.transformer.concatenate_heads(o)  # [1, 1, L, D]

    def block(self, i: int, x, mod, rope, past_kv, ctx_kv):
        """x [1, T, S, D]; past_kv (k, v) [1, H, Lp, hd] or None; ctx_kv: (k, v) heads of the context.
        Returns (x, (k, v) of this chunk)."""
        ttnn, c = self.ttnn, self.c
        w = self.blocks[i]
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = mod
        _, T, S, D = x.shape
        L = T * S

        h = ttnn.reshape(self.modulate(x, sh1, sc1), (1, 1, L, D))
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(self.mm(h, w.qkv), num_heads=c.heads, num_kv_heads=c.heads,
                                                         transpose_k_heads=False)
        q = self.rope(self.norm_heads(q, w.q_norm), *rope)
        k = self.rope(self.norm_heads(k, w.k_norm), *rope)
        kk, vv = (k, v) if past_kv is None else (ttnn.concat([past_kv[0], k], 2), ttnn.concat([past_kv[1], v], 2))
        a = ttnn.reshape(self.mm(self.attend(q, kk, vv, self.sdpa_self), w.o), (1, T, S, D))
        x = ttnn.addcmul(x, a, g1)

        h = ttnn.reshape(self.modulate(x, sh2, sc2), (1, 1, L, D))
        # nlp_create_qkv_heads needs K/V as long as Q, so the cross-attention query splits its heads by hand
        q = ttnn.permute(ttnn.reshape(self.mm(h, w.xq), (1, L, c.heads, c.head_dim)), (0, 2, 1, 3))
        a = self.attend(self.norm_heads(q, w.xq_norm), *ctx_kv, self.sdpa_cross)
        a = ttnn.reshape(self.mm(a, w.xo), (1, T, S, D))
        x = ttnn.addcmul(x, a, g2)

        h = self.modulate(x, sh3, sc3)
        f = self.mm(ttnn.gelu(self.mm(h, w.fc1), fast_and_approximate_mode=False), w.fc2)
        x = ttnn.addcmul(x, f, g3)
        return x, (k, v)

    def embed(self, x_patched: torch.Tensor, frames: int):
        """[1, T*S, 64] noisy latent patches -> [1, T, S, D] (the all-zero condition-mask channel contributes 0)."""
        xp = torch.nn.functional.pad(x_patched, (0, 96 - x_patched.shape[-1]))
        return self.mm(self.upload_frames(xp, frames), self.x_embed)

    def final(self, x, emb: torch.Tensor, lora: torch.Tensor):
        """x [1, T, S, D] -> flow [1, T*S, 64] on the host."""
        ttnn, D = self.ttnn, self.c.dim
        T = x.shape[1]
        cond = self.conditioning(emb, lora)
        m = ttnn.add(self.mm(self.mm(cond["silu"], self.final_ada1), self.final_ada2),
                     ttnn.slice(cond["lora"], [0, 0, 0, 0], [1, T, 1, 2 * D]))
        sh = ttnn.slice(m, [0, 0, 0, 0], [1, T, 1, D])
        sc = ttnn.add(ttnn.slice(m, [0, 0, 0, D], [1, T, 1, 2 * D]), 1.0)
        y = self.mm(self.modulate(x, sh, sc), self.final_lin)
        return self.to_host(y).reshape(1, -1, y.shape[-1])

    def forward(self, x_patched, emb, lora, rope, ctx_kv, past_kv, frames: int, hook=None):
        """One DiT forward. emb/lora from the host conditioning (reference `conditioning`); past_kv per block or None.
        Returns (flow [1, L, 64] host fp32, per-block device (k, v) of this chunk)."""
        x = self.embed(x_patched, frames)
        cond = self.conditioning(emb, lora)
        new_kv = []
        for i in self.block_ids:
            x, kv = self.block(i, x, self.modulation(i, cond), rope, None if past_kv is None else past_kv[i],
                               ctx_kv[i])
            new_kv.append(kv)
            if hook is not None:
                hook(i, x)
        return self.final(x, emb, lora), new_kv
