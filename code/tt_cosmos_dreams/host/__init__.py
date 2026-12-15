"""Host-side image coding shared by the server, the client and the smoke test."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def png_b64(frame: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def decode_image_b64(b64: str, max_bytes: int = 8 << 20) -> np.ndarray:
    """base64 PNG or JPEG -> uint8 [H, W, 3]; ValueError on anything else."""
    raw = base64.b64decode(b64, validate=True)
    if len(raw) > max_bytes:
        raise ValueError(f"image over {max_bytes} bytes")
    im = Image.open(io.BytesIO(raw))
    if im.format not in ("PNG", "JPEG"):
        raise ValueError(f"image format {im.format}: expected PNG or JPEG")
    return np.asarray(im.convert("RGB"), dtype=np.uint8)
