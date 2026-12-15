"""Streaming Wan2.1 VAE decoder on one p150, built on tt-metal's models/tt_dit Wan VAE decoder (1x1 mesh).

One call decodes one AR step's latent chunk and carries the causal conv cache to the next call, the same contract as
the upstream FlashDreams `WanVAE.decode`: AR step 0 (empty cache) maps T latent frames to 1 + 4(T-1) pixel frames,
later steps map T to 4T."""

from __future__ import annotations

import torch

from ..latents import denormalize

WAN21 = dict(base_dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
             temperal_downsample=[False, True, True], out_channels=3)


class TtStreamingWanDecoder:
    def __init__(self, device, diffusers_state: dict, height: int = 288, width: int = 512, t_chunk: int = 3):
        import ttnn
        from models.tt_dit.models.vae.vae_wan2_1 import WanDecoder
        from models.tt_dit.parallel.config import ParallelFactor, VaeHWParallelConfig
        from models.tt_dit.parallel.manager import CCLManager

        self.ttnn, self.device = ttnn, device
        pc = VaeHWParallelConfig(height_parallel=ParallelFactor(factor=1, mesh_axis=0),
                                 width_parallel=ParallelFactor(factor=1, mesh_axis=1))
        self.m = WanDecoder(**WAN21, mesh_device=device, parallel_config=pc,
                            ccl_manager=CCLManager(device, topology=ttnn.Topology.Linear, num_links=1),
                            dtype=ttnn.bfloat16, height=height, width=width, t_chunk_size=t_chunk, cached=True)
        self.m.load_torch_state_dict(diffusers_state)
        self.reset()

    def reset(self):
        self.m.clear_cache()

    def __call__(self, z_norm: torch.Tensor) -> torch.Tensor:
        """z_norm [1, T, 16, h, w] (normalised, as the DiT emits it) -> pixels [1, T', 3, 8h, 8w] in [-1, 1]."""
        ttnn = self.ttnn
        x, logical_h, logical_w = self.m.prepare_input(denormalize(z_norm))
        x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        x = ttnn.to_layout(self.m.post_quant_conv(x), ttnn.ROW_MAJOR_LAYOUT)
        self.m._conv_idx = [0]
        out, h, w = self.m.decoder(x, logical_h, feat_cache=self.m._feat_cache, feat_idx=self.m._conv_idx,
                                   logical_w=logical_w)
        out = ttnn.to_torch(out).float()  # [1, T', H, W, C_padded]
        return out[:, :, :h, :w, :3].clamp(-1, 1).permute(0, 1, 4, 2, 3).contiguous()
