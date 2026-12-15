import torch

from tt_cosmos_dreams.latents import WAN21_MEAN, WAN21_STD, denormalize
from tt_cosmos_dreams.reference.dit import rotate_half
from tt_cosmos_dreams.tt.dit import _rope_matrix
from tt_cosmos_dreams.tt.profiles import PROFILES


def test_rope_matrix_is_rotate_half():
    x = torch.randn(5, 128)
    assert torch.allclose(x @ _rope_matrix(128), rotate_half(x))


def test_profiles():
    assert set(PROFILES) == {"accurate", "fast"}


def test_denormalize_layout_and_values():
    z = torch.zeros(1, 2, 16, 3, 4)
    out = denormalize(z)
    assert out.shape == (1, 16, 2, 3, 4)
    assert torch.allclose(out[0, :, 0, 0, 0], torch.tensor(WAN21_MEAN))
    one = denormalize(torch.ones(1, 1, 16, 1, 1))
    assert torch.allclose(one.flatten(), torch.tensor(WAN21_MEAN) + torch.tensor(WAN21_STD))


class _FakeTtnn:
    """Records the compute_kernel_config of every op a DiT piece issues; no device."""

    bfloat16, bfloat8_b, float32, TILE_LAYOUT = "bfloat16", "bfloat8_b", "float32", "tile"
    MathFidelity = type("MathFidelity", (), {"HiFi2": "HiFi2", "HiFi4": "HiFi4"})

    def __init__(self):
        self.calls = []

    def init_device_compute_kernel_config(self, arch, **kw):
        import types

        return types.SimpleNamespace(**kw)

    def __getattr__(self, name):
        def op(*a, **kw):
            self.calls.append((name, kw.get("compute_kernel_config")))
            return name
        return op


def _tt_dit(profile, monkeypatch):
    import sys
    import types

    from tt_cosmos_dreams.tt.dit import TtDiT

    fake = _FakeTtnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    lin = lambda o, i: types.SimpleNamespace(weight=torch.zeros(o, i))  # noqa: E731
    model = types.SimpleNamespace(
        c=types.SimpleNamespace(head_dim=128, tokens_per_frame=32, depth=0, adaln_lora_dim=4),
        blocks=[], final_layer=types.SimpleNamespace(adaln_modulation=[None, lin(4, 8), lin(8, 4)], linear=lin(4, 8)),
        x_embedder=types.SimpleNamespace(proj=[None, lin(8, 68)]))
    device = types.SimpleNamespace(arch=lambda: "blackhole", compute_with_storage_grid_size=lambda: (11, 10))
    return TtDiT(device, model, profile=profile, blocks=[]), fake


def test_fast_runs_norms_and_rope_at_hifi4_and_only_weight_matmuls_at_hifi2(monkeypatch):
    """At HiFi2 the layer norms, per-head RMS norms and RoPE matmul cost fast 2.4 dB of rollout PSNR and put the
    gate-split lighttae gate out of reach (45.41 against 45.5); 3e53d1e moved them to HiFi4."""
    tt, fake = _tt_dit("fast", monkeypatch)
    tt.modulate("x", "shift", "scale")
    tt.norm_heads("h", "w")
    tt.rope("x", "cos", "sin")
    tt.mm("x", "w")
    used = {name: cfg for name, cfg in fake.calls if cfg is not None}
    for op in ("layer_norm", "rms_norm", "matmul"):
        assert (used[op].math_fidelity, used[op].fp32_dest_acc_en) == ("HiFi4", True), op
    assert (tt.sdpa_ckc.math_fidelity, tt.sdpa_ckc.fp32_dest_acc_en) == ("HiFi4", True)
    assert used["linear"].math_fidelity == "HiFi2"
