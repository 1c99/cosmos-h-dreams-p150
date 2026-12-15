"""Wan2.1 VAE on the host CPU in fp32 through diffusers `AutoencoderKLWan` with the Wan2.1_VAE.pth weights: the
encoder of the conditional frame (both backends) and the streaming decoder of the cpu_fp32 backend."""

from __future__ import annotations

import torch

from ..latents import WAN21_MEAN, WAN21_STD, denormalize
from ..vae_weights import wan21_to_diffusers


def load_wan21(sd: dict):
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan().eval()
    vae.load_state_dict(wan21_to_diffusers(sd), strict=True)
    return vae


@torch.inference_mode()
def encode_frame(vae, frame: torch.Tensor) -> torch.Tensor:
    """frame [1, 3, H, W] in [-1, 1] -> normalised latent [1, 1, 16, H/8, W/8] (upstream `(mu - mean) / std`)."""
    mu = vae.encode(frame.float()[:, :, None]).latent_dist.mean  # [1, 16, 1, h, w]
    mean = torch.tensor(WAN21_MEAN).view(1, 16, 1, 1, 1)
    std = torch.tensor(WAN21_STD).view(1, 16, 1, 1, 1)
    return ((mu - mean) / std).transpose(1, 2).contiguous()


class StreamingWanDecoderCPU:
    """Same contract as tt_cosmos_dreams.tt.vae_decoder.TtStreamingWanDecoder, frame by frame on the CPU."""

    def __init__(self, vae):
        self.vae = vae
        self.reset()

    def reset(self):
        self.feat = [None] * self.vae._cached_conv_counts["decoder"]
        self.first = True

    @torch.inference_mode()
    def __call__(self, z_norm: torch.Tensor) -> torch.Tensor:
        x = self.vae.post_quant_conv(denormalize(z_norm))
        outs = []
        for i in range(x.shape[2]):
            outs.append(self.vae.decoder(x[:, :, i:i + 1], feat_cache=self.feat, feat_idx=[0], first_chunk=self.first))
            self.first = False
        return torch.cat(outs, 2).clamp(-1, 1).transpose(1, 2).contiguous()
