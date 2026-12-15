import torch

from tt_cosmos_dreams.vae_weights import wan21_decoder_to_diffusers


def test_decoder_keys_map_to_diffusers_layout():
    sd = {k: torch.zeros(1) for k in [
        "conv1.weight", "conv2.weight", "conv2.bias", "encoder.conv1.weight",
        "decoder.conv1.weight", "decoder.middle.0.residual.0.gamma", "decoder.middle.1.to_qkv.weight",
        "decoder.middle.2.residual.6.bias", "decoder.upsamples.3.resample.1.weight", "decoder.upsamples.4.shortcut.weight",
        "decoder.upsamples.7.time_conv.bias", "decoder.upsamples.14.residual.3.gamma", "decoder.head.0.gamma",
        "decoder.head.2.weight"]}
    out = wan21_decoder_to_diffusers(sd)
    assert sorted(out) == sorted([
        "post_quant_conv.weight", "post_quant_conv.bias", "decoder.conv_in.weight",
        "decoder.mid_block.resnets.0.norm1.gamma", "decoder.mid_block.attentions.0.to_qkv.weight",
        "decoder.mid_block.resnets.1.conv2.bias", "decoder.up_blocks.0.upsamplers.0.resample.1.weight",
        "decoder.up_blocks.1.resnets.0.conv_shortcut.weight", "decoder.up_blocks.1.upsamplers.0.time_conv.bias",
        "decoder.up_blocks.3.resnets.2.norm2.gamma", "decoder.norm_out.gamma", "decoder.conv_out.weight"])
    assert out["decoder.conv_in.weight"] is sd["decoder.conv1.weight"]


def test_encoder_keys_map_to_diffusers_layout():
    from tt_cosmos_dreams.vae_weights import wan21_to_diffusers

    sd = {k: torch.zeros(1) for k in ["conv1.weight", "encoder.conv1.bias", "encoder.downsamples.3.shortcut.weight",
                                      "encoder.downsamples.5.time_conv.weight", "encoder.downsamples.2.resample.1.bias",
                                      "encoder.middle.1.norm.gamma", "encoder.middle.2.residual.3.gamma",
                                      "encoder.head.2.weight"]}
    assert sorted(wan21_to_diffusers(sd)) == sorted([
        "quant_conv.weight", "encoder.conv_in.bias", "encoder.down_blocks.3.conv_shortcut.weight",
        "encoder.down_blocks.5.time_conv.weight", "encoder.down_blocks.2.resample.1.bias",
        "encoder.mid_block.attentions.0.norm.gamma", "encoder.mid_block.resnets.1.norm2.gamma",
        "encoder.conv_out.weight"])
