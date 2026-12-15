"""Minimal client: reset from a PNG/JPEG frame, then one or more AR steps with actions from a .npy or .json file."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import httpx
import numpy as np

from tt_cosmos_dreams.host import decode_image_b64


class Client:
    def __init__(self, url: str = "http://localhost:20000", timeout: float = 600.0):
        self.http = httpx.Client(base_url=url, timeout=timeout)

    def info(self) -> dict:
        return self.http.get("/info").raise_for_status().json()

    def reset(self, image_path: str | Path, seed: int = 1) -> dict:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
        return self.http.post("/reset", json={"image": b64, "seed": seed}).raise_for_status().json()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, dict]:
        r = self.http.post("/step", json={"actions": np.asarray(actions, np.float32).tolist()}).raise_for_status().json()
        return np.stack([decode_image_b64(f) for f in r.pop("frames")]), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("actions", help=".npy [N, <=44] or a .reference.json with an 'actions' list")
    ap.add_argument("--url", default="http://localhost:20000")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("frames.npy"))
    a = ap.parse_args()
    acts = np.load(a.actions) if a.actions.endswith(".npy") else np.asarray(json.loads(Path(a.actions).read_text())["actions"])
    c = Client(a.url)
    need = c.reset(a.image)["actions_needed"]
    frames, off = [], 0
    for _ in range(a.steps):
        f, meta = c.step(acts[off:off + need])
        frames.append(f)
        off += need
        need = meta["actions_needed"]
        print(json.dumps({k: v for k, v in meta.items()}))
    np.save(a.out, np.concatenate(frames))


if __name__ == "__main__":
    main()
