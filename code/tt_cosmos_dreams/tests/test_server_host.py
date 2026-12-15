from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tt_cosmos_dreams.host import decode_image_b64, png_b64
from tt_cosmos_dreams.server import app as server


class Fake:
    backend, profile, decoder_name, DEFAULT_REVISION = "cpu_fp32", "accurate", "lighttae", "rev"

    def __init__(self):
        self.state = None

    def actions_needed(self):
        return 8 if self.state is None or self.state.ar == 0 else 12

    def reset(self, image, seed=1):
        self.state = SimpleNamespace(ar=0)
        return image[None]

    def step(self, actions):
        n = 9 if self.state.ar == 0 else 12
        self.state.ar += 1
        return np.zeros((n, 4, 6, 3), np.uint8)


@pytest.fixture
def client():
    server.STATE["model"] = Fake()
    yield TestClient(server.app)
    server.STATE.clear()


def test_reset_then_steps(client):
    img = png_b64(np.full((4, 6, 3), 7, np.uint8))
    assert client.post("/step", json={"actions": [[0.0] * 44] * 8}).status_code == 409
    r = client.post("/reset", json={"image": img}).json()
    assert r["actions_needed"] == 8 and decode_image_b64(r["frame"])[0, 0, 0] == 7
    assert client.post("/step", json={"actions": [[0.0] * 44] * 12}).status_code == 400
    r = client.post("/step", json={"actions": [[0.0] * 20] * 8}).json()
    assert len(r["frames"]) == 9 and r["ar_step"] == 0 and r["actions_needed"] == 12
    assert len(client.post("/step", json={"actions": [[0.0] * 44] * 12}).json()["frames"]) == 12
    info = client.get("/info").json()
    assert info["backend"] == "cpu_fp32" and info["ar_step"] == 2


def test_ragged_actions_are_a_400(client):
    client.post("/reset", json={"image": png_b64(np.zeros((4, 6, 3), np.uint8))})
    assert client.post("/step", json={"actions": [[0.0] * 44] * 7 + [[0.0] * 3]}).status_code == 400


def test_bad_image_and_health(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/reset", json={"image": "not base64!"}).status_code == 400


def test_mesh_shape():
    assert server.parse_mesh_shape("1x1") == (1, 1)
    with pytest.raises(ValueError):
        server.parse_mesh_shape("2x4")
