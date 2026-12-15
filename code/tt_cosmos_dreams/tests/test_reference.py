import dataclasses

import torch

from tt_cosmos_dreams.metrics import compare, psnr
from tt_cosmos_dreams.reference.dit import COSMOS_H_DREAMS, CosmosHDreamsDiT, patchify, rope_cos_sin, unpatchify, visible_frames
from tt_cosmos_dreams.reference.rollout import HostBackend, ar_step, flow_match_schedule, init_state, num_actions

TINY = dataclasses.replace(COSMOS_H_DREAMS, dim=64, depth=2, heads=4, adaln_lora_dim=8, ctx_in=24, ctx_dim=16,
                           latent_hw=(4, 6), len_t=2, window_t=3)


def test_patchify_roundtrip():
    z = torch.randn(1, TINY.len_t, 16, 4, 6)
    x = patchify(z, 2)
    assert x.shape == (1, TINY.len_t * 6, 64)
    assert torch.equal(unpatchify(x, TINY, TINY.len_t), z)


def test_visible_frames_keeps_sink_and_window():
    assert visible_frames(3, 11, 1) == [0, 1, 2]
    assert visible_frames(15, 11, 1) == [0] + list(range(4, 15))


def test_rope_layout_full_model():
    cos, sin = rope_cos_sin(COSMOS_H_DREAMS, 3, 3)
    assert cos.shape == (3 * 576, 128)
    assert torch.allclose(cos.pow(2) + sin.pow(2), torch.ones_like(cos), atol=1e-6)


def test_schedule_is_shifted_and_decreasing():
    s = flow_match_schedule()
    assert s.timesteps[0] == 1000.0 and s.sigmas[0] == 1.0
    assert list(s.sigmas) == sorted(s.sigmas, reverse=True)


def test_num_actions_first_step_has_one_frame_less():
    assert num_actions(0, 3) == 8 and num_actions(1, 3) == 12


def test_tiny_rollout_runs_and_fills_cache():
    torch.manual_seed(0)
    m = CosmosHDreamsDiT(TINY).eval()
    be = HostBackend(m, torch.randn(1, 5, TINY.ctx_in))
    st = init_state(TINY, torch.randn(1, 1, 16, 4, 6))
    with torch.inference_mode():
        for ar in range(3):
            n = num_actions(ar, TINY.len_t)
            z = ar_step(be, st, torch.randn(1, n, 44), flow_match_schedule(), TINY)
            assert z.shape == (1, TINY.len_t, 16, 4, 6) and torch.isfinite(z).all()
    assert len(be.frame_kv) == 3 * TINY.len_t and st.ar == 3


def test_metrics():
    g = torch.randn(1000)
    assert compare(g, g)["pcc"] > 0.999999 and compare(g, g)["nrmse"] == 0
    assert compare(2 * g, g)["nrmse"] > 0.9
    assert psnr(g, g) == float("inf")


def test_schedule_and_action_counts_match_official_manifest():
    import json
    from pathlib import Path

    m = json.loads((Path(__file__).parent / "goldens" / "manifest.json").read_text())
    s = flow_match_schedule()
    assert list(s.timesteps) == m["denoising_timesteps"] and list(s.sigmas) == m["denoising_sigmas"]
    assert m["actions_per_ar_step"] == [num_actions(a, 3) for a in range(m["ar_steps"])]
    assert m["seed"] == 1 and m["text_encoder_at_inference"] is False


def test_taehv_shapes_trim_and_streaming():
    from tt_cosmos_dreams.reference.taehv import LAYERS, TAEHVDecoder

    torch.manual_seed(0)
    chans = {1: (8, 16, 3), 8: (4, 8, 3), 14: (4, 4, 3), 20: (4, 4, 3), 22: (3, 4, 3)}
    sd = {}
    for i, (o, ci, k) in chans.items():
        sd[f"decoder.{i}.weight"] = torch.randn(o, ci, k, k) * 0.1
    sd["decoder.1.bias"] = torch.zeros(8)
    sd["decoder.22.bias"] = torch.zeros(3)
    width = {3: 8, 4: 8, 5: 8, 9: 4, 10: 4, 11: 4, 15: 4, 16: 4, 17: 4}
    for i, c in width.items():
        for j, ci in ((0, 2 * c), (2, c), (4, c)):
            sd[f"decoder.{i}.conv.{j}.weight"] = torch.randn(c, ci, 3, 3) * 0.1
            sd[f"decoder.{i}.conv.{j}.bias"] = torch.zeros(c)
    for i, c_in, s in ((7, 8, 1), (13, 4, 2), (19, 4, 2)):
        sd[f"decoder.{i}.conv.weight"] = torch.randn(c_in * s, c_in, 1, 1) * 0.1
    assert {i for i, k, _ in LAYERS if k in ("conv", "mem", "tgrow")} <= {int(k.split(".")[1]) for k in sd}
    dec = TAEHVDecoder(sd)
    a = dec(torch.randn(1, 3, 16, 2, 3))
    b = dec(torch.randn(1, 3, 16, 2, 3))
    assert a.shape == (1, 9, 3, 16, 24) and b.shape == (1, 12, 3, 16, 24)
    assert a.abs().max() <= 1


def test_action_chunks_from_trajectory(tmp_path):
    import importlib.util

    from pathlib import Path

    import numpy as np

    spec = importlib.util.spec_from_file_location("r", Path(__file__).parents[2] / "scripts" / "rollout_device_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    np.save(tmp_path / "t.npy", np.arange(40 * 20, dtype=np.float32).reshape(40, 20))
    golden = [torch.zeros(1, 8, 44)]
    out = mod.action_chunks({"actions": golden}, tmp_path / "t.npy", 3, 3)
    assert [o.shape for o in out] == [(1, 8, 44), (1, 12, 44), (1, 12, 44)]
    assert out[1][0, 0, 0] == 8 * 20 and out[2][0, 0, 30] == 0
    assert mod.action_chunks({"actions": golden}, None, 1, 3)[0] is golden[0]
