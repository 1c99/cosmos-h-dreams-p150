"""TAEHV `lighttae` streaming decoder on the p150 (ttnn.conv2d, NHWC with frames as the batch dimension).
Mirrors tt_cosmos_dreams.reference.taehv; the input scaling and the tanh soft clamp run on the host (16-channel
latent, negligible)."""

from __future__ import annotations

import torch

from ..reference.taehv import FRAMES_TO_TRIM, LAYERS, decoder_state, latent_scale


class TtTAEHVDecoder:
    def __init__(self, device, sd: dict):
        import ttnn

        self.ttnn, self.device = ttnn, device
        self.w = decoder_state(sd)
        self.prepared: dict[str, tuple] = {}
        self.ckc = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                          math_approx_mode=False, fp32_dest_acc_en=True,
                                                          packer_l1_acc=False)
        for i, kind, stride in LAYERS:  # TGrow: one 1x1 conv per output frame phase
            if kind == "tgrow":
                w = self.w[f"{i}.conv.weight"]
                c = w.shape[1]
                for s in range(stride):
                    self.w[f"{i}.phase{s}.weight"] = w[s * c:(s + 1) * c]
        self.reset()

    def reset(self):
        self.state = {}
        self.first = True

    def nhwc(self, x, n, h, w):
        ttnn = self.ttnn
        x = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (n, h, w, x.shape[-1]))

    def conv(self, key, x):
        ttnn = self.ttnn
        n, h, w, c = x.shape
        wt = self.w[key + ".weight"]
        bias_key = key + ".bias"
        if key not in self.prepared:
            weight = ttnn.from_torch(wt, dtype=ttnn.float32)
            bias = ttnn.from_torch(self.w[bias_key].reshape(1, 1, 1, -1), dtype=ttnn.float32) if bias_key in self.w else None
        else:
            weight, bias = self.prepared[key]
        k = wt.shape[-1]
        out = ttnn.conv2d(input_tensor=x, weight_tensor=weight, bias_tensor=bias, device=self.device, in_channels=c,
                          out_channels=wt.shape[0], batch_size=n, input_height=h, input_width=w, kernel_size=(k, k),
                          stride=(1, 1), padding=(k // 2, k // 2),
                          conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16),
                          compute_config=self.ckc, dtype=ttnn.bfloat16, return_weights_and_bias=True)
        out, (pw, pb) = out
        self.prepared[key] = (pw, pb)
        return self.nhwc(out, n, h, w)

    def mem(self, i, x):
        ttnn = self.ttnn
        n = x.shape[0]
        prev = self.state.get(i)
        if prev is None:
            prev = ttnn.zeros_like(x[:1])
        past = prev if n == 1 else ttnn.concat([prev, x[: n - 1]], 0)
        self.state[i] = x[n - 1:]
        h = ttnn.relu(self.conv(f"{i}.conv.0", ttnn.concat([x, past], 3)))
        h = ttnn.relu(self.conv(f"{i}.conv.2", h))
        return ttnn.relu(ttnn.add(self.conv(f"{i}.conv.4", h), x))

    def __call__(self, z_norm: torch.Tensor) -> torch.Tensor:
        ttnn = self.ttnn
        z = torch.tanh(latent_scale(z_norm)[0] / 3) * 3  # [T, 16, h, w]
        z = torch.nn.functional.pad(z.permute(0, 2, 3, 1), (0, 16))  # NHWC, 16 -> 32 channels for the first conv
        x = ttnn.from_torch(z, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
        if "1.weight" in self.w and self.w["1.weight"].shape[1] == 16:
            self.w["1.weight"] = torch.nn.functional.pad(self.w["1.weight"], (0, 0, 0, 0, 0, 16))
        for i, kind, stride in LAYERS[1:]:
            if kind == "conv":
                x = self.conv(str(i), x)
            elif kind == "relu":
                x = ttnn.relu(x)
            elif kind == "mem":
                x = self.mem(i, x)
            elif kind == "up":
                x = ttnn.upsample(x, 2)
            else:
                phases = [self.conv(f"{i}.phase{s}", x) for s in range(stride)]
                x = phases[0] if stride == 1 else ttnn.concat(
                    [p[t:t + 1] for t in range(x.shape[0]) for p in phases], 0)
        x = ttnn.clamp(ttnn.to_layout(x, ttnn.TILE_LAYOUT), 0.0, 1.0)
        out = ttnn.to_torch(x, mesh_composer=ttnn.ConcatMeshToTensor(self.device, dim=0)).float()
        out = (out[..., :3] * 2 - 1).permute(0, 3, 1, 2)
        if self.first:
            out, self.first = out[FRAMES_TO_TRIM:], False
        return out[None].contiguous()
