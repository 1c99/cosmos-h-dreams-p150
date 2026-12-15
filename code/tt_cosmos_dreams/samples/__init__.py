"""The shipped sample (see README.md) and its official fp32 reference."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np

DIR = Path(__file__).parent
THUMB = (36, 64)


def thumbnails(frames: np.ndarray) -> np.ndarray:
    """uint8 [T, 288, 512, 3] -> uint8 [T, 36, 64, 3] by 8 x 8 box averaging."""
    t, h, w, c = frames.shape
    f = frames.reshape(t, THUMB[0], h // THUMB[0], THUMB[1], w // THUMB[1], c).astype(np.float64)
    return f.mean((2, 4)).round().astype(np.uint8)


def load_reference(name: str = "episode_001866") -> dict:
    ref = json.loads((DIR / f"{name}.reference.json").read_text())
    for v in ref["frames"].values():
        v["array"] = np.frombuffer(base64.b64decode(v["uint8_b64"]), np.uint8).reshape(v["shape"])
    return ref


def thumb_psnr(frames: np.ndarray, ref: np.ndarray) -> float:
    mse = ((thumbnails(frames).astype(np.float64) - ref.astype(np.float64)) ** 2).mean()
    return math.inf if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
