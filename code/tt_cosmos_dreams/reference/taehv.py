"""fp32 reference of the TAEHV `lighttae` streaming decoder (Wan2.1 latents), written from the FlashDreams
`recipes/taehv` decoder (Apache-2.0): same layer list, MemBlock time shift, TGrow frame split, first-chunk trim and
output map to [-1, 1]. Weights load from `lighttaew2_1.pth` (keys `decoder.<layer index>.*`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..latents import WAN21_MEAN, WAN21_STD

# (layer index, kind, stride or None); the indices are the checkpoint's `decoder.<i>` keys
LAYERS = [(0, "clamp", None), (1, "conv", None), (2, "relu", None), (3, "mem", None), (4, "mem", None),
          (5, "mem", None), (6, "up", None), (7, "tgrow", 1), (8, "conv", None), (9, "mem", None),
          (10, "mem", None), (11, "mem", None), (12, "up", None), (13, "tgrow", 2), (14, "conv", None),
          (15, "mem", None), (16, "mem", None), (17, "mem", None), (18, "up", None), (19, "tgrow", 2),
          (20, "conv", None), (21, "relu", None), (22, "conv", None)]
FRAMES_TO_TRIM = 3  # 2 ** (number of x2 TGrow layers) - 1


def decoder_state(sd: dict) -> dict:
    return {k[len("decoder."):]: v.float() for k, v in sd.items() if k.startswith("decoder.")}


def latent_scale(z_norm: torch.Tensor) -> torch.Tensor:
    """[1, T, 16, h, w] normalised latent -> the raw latent TAEHV takes (upstream `z * std + mean`)."""
    return z_norm.float() * torch.tensor(WAN21_STD).view(1, 1, -1, 1, 1) + torch.tensor(WAN21_MEAN).view(1, 1, -1, 1, 1)


class TAEHVDecoder:
    def __init__(self, sd: dict):
        self.w = decoder_state(sd)
        self.reset()

    def reset(self):
        self.state: dict[int, torch.Tensor] = {}
        self.first = True

    def conv(self, i, x, sub=""):
        w = self.w[f"{i}{sub}.weight"]
        return F.conv2d(x, w, self.w.get(f"{i}{sub}.bias"), padding=w.shape[-1] // 2)

    def mem(self, i, x):
        prev = self.state.get(i, torch.zeros_like(x[:1]))
        past = torch.cat([prev, x[:-1]], 0)
        self.state[i] = x[-1:].clone()
        h = F.relu(self.conv(i, torch.cat([x, past], 1), ".conv.0"))
        h = F.relu(self.conv(i, h, ".conv.2"))
        return F.relu(self.conv(i, h, ".conv.4") + x)

    def __call__(self, z_norm: torch.Tensor) -> torch.Tensor:
        """z_norm [1, T, 16, h, w] -> pixels [1, T', 3, 8h, 8w] in [-1, 1]; T' = 4T, minus 3 on the first call."""
        x = latent_scale(z_norm)[0]
        for i, kind, stride in LAYERS:
            if kind == "clamp":
                x = torch.tanh(x / 3) * 3
            elif kind == "conv":
                x = self.conv(i, x)
            elif kind == "relu":
                x = F.relu(x)
            elif kind == "mem":
                x = self.mem(i, x)
            elif kind == "up":
                x = F.interpolate(x, scale_factor=2, mode="nearest")
            else:
                n, c, h, w = x.shape
                x = self.conv(i, x, ".conv").reshape(n * stride, c, h, w)
        x = x.clamp(0, 1) * 2 - 1
        if self.first:
            x, self.first = x[FRAMES_TO_TRIM:], False
        return x[None]
