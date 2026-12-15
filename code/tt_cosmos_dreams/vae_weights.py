"""Key map from the original Wan2.1 VAE checkpoint (`Wan2.1_VAE.pth`, the file the Cosmos-H-Dreams runtime loads) to the
diffusers `AutoencoderKLWan` layout that tt-metal's `models/tt_dit` Wan VAE decoder (and the host encoder) loads."""

from __future__ import annotations

import re

RESIDUAL = {"residual.0": "norm1", "residual.2": "conv1", "residual.3": "norm2", "residual.6": "conv2",
            "shortcut": "conv_shortcut"}
PER_STAGE = 4  # Wan2.1 decoder: 3 residual blocks then one Resample per up stage, flattened in `upsamples`


def _residual(rest: str) -> str:
    for a, b in RESIDUAL.items():
        if rest.startswith(a + "."):
            return b + rest[len(a):]
    raise KeyError(rest)


def _encoder_key(k: str) -> str:
    if k.startswith("conv1."):
        return "conv_in" + k[len("conv1"):]
    if k.startswith("head.0."):
        return "norm_out" + k[len("head.0"):]
    if k.startswith("head.2."):
        return "conv_out" + k[len("head.2"):]
    m = re.match(r"downsamples\.(\d+)\.(.*)", k)
    if m:
        rest = m[2]
        return f"down_blocks.{m[1]}." + (rest if rest.startswith(("resample.", "time_conv.")) else _residual(rest))
    return _decoder_key(k)  # middle.* is laid out as in the decoder


def _decoder_key(k: str) -> str:
    if k.startswith("conv1."):
        return "conv_in" + k[len("conv1"):]
    if k.startswith("head.0."):
        return "norm_out" + k[len("head.0"):]
    if k.startswith("head.2."):
        return "conv_out" + k[len("head.2"):]
    m = re.match(r"middle\.(\d)\.(.*)", k)
    if m:
        i, rest = int(m[1]), m[2]
        return f"mid_block.attentions.0.{rest}" if i == 1 else f"mid_block.resnets.{i // 2}.{_residual(rest)}"
    m = re.match(r"upsamples\.(\d+)\.(.*)", k)
    if m:
        stage, j = divmod(int(m[1]), PER_STAGE)
        if j == PER_STAGE - 1:
            return f"up_blocks.{stage}.upsamplers.0.{m[2]}"
        return f"up_blocks.{stage}.resnets.{j}.{_residual(m[2])}"
    raise KeyError(k)


def wan21_decoder_to_diffusers(sd: dict) -> dict:
    """`post_quant_conv.*` and `decoder.*` of a Wan2.1_VAE.pth state dict under diffusers names; encoder keys dropped."""
    out = {}
    for k, v in sd.items():
        if k.startswith("conv2."):
            out["post_quant_conv" + k[len("conv2"):]] = v
        elif k.startswith("decoder."):
            out["decoder." + _decoder_key(k[len("decoder."):])] = v
    return out


def wan21_to_diffusers(sd: dict) -> dict:
    """The whole Wan2.1_VAE.pth state dict (encoder, quant convs, decoder) under diffusers names."""
    out = wan21_decoder_to_diffusers(sd)
    for k, v in sd.items():
        if k.startswith("conv1."):
            out["quant_conv" + k[len("conv1"):]] = v
        elif k.startswith("encoder."):
            out["encoder." + _encoder_key(k[len("encoder."):])] = v
    return out
