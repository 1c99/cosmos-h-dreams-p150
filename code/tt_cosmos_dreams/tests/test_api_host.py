import numpy as np
import pytest
import torch

from tt_cosmos_dreams.api import CosmosHDreams, load_cr1, pad_actions, to_model_frame, to_uint8


def test_frame_mapping_matches_upstream():
    img = np.random.default_rng(0).integers(0, 256, (288, 512, 3), dtype=np.uint8)
    x = to_model_frame(img)
    assert x.shape == (1, 3, 288, 512)
    assert torch.equal(x[0, :, 5, 7], torch.from_numpy(img[5, 7]).float() / 128 - 1)
    assert to_model_frame(np.zeros((100, 200, 4), np.uint8)).shape == (1, 3, 288, 512)


def test_to_uint8_roundtrip():
    px = torch.tensor([-1.0, 0.0, 1.0]).view(1, 1, 3, 1, 1)
    assert to_uint8(px).tolist() == [[[[0, 128, 255]]]]


def test_pad_actions():
    assert pad_actions(np.ones((8, 20))).shape == (1, 8, 44)
    with pytest.raises(ValueError):
        pad_actions(np.ones((8, 45)))


def test_load_cr1_shapes(tmp_path):
    torch.save([torch.ones(5, 7)], tmp_path / "a.pt")
    assert load_cr1(tmp_path / "a.pt").shape == (1, 5, 7)


def test_bad_backend_rejected():
    with pytest.raises(ValueError):
        CosmosHDreams("cuda", "accurate", "lighttae", None)
