"""FastAPI server for one interactive rollout at a time.

POST /reset {"image": base64 PNG/JPEG, "seed": 1}  start a rollout from one RGB frame
POST /step  {"actions": [[...44 floats] x n]}       one AR step (n = 8 on the first step, 12 after) -> PNG frames
GET /health, GET /info

Env: COSMOS_DREAMS_BACKEND (tt | cpu_fp32), COSMOS_DREAMS_PROFILE (fast | accurate), COSMOS_DREAMS_DECODER
(lighttae | wan), COSMOS_DREAMS_WEIGHTS_DIR (optional local weights), TT_MESH_SHAPE (1x1 only)."""

from __future__ import annotations

import binascii
import contextlib
import os
import re
import threading
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from tt_cosmos_dreams import PACKAGE_REPO
from tt_cosmos_dreams.host import decode_image_b64, png_b64

STATE: dict = {}
LOCK = threading.Lock()
NAME = PACKAGE_REPO.split("/")[-1]


def parse_mesh_shape(text: str) -> tuple[int, int]:
    nums = [int(n) for n in re.findall(r"\d+", text)]
    if len(nums) != 2:
        raise ValueError(f"mesh shape {text!r}: expected two integers")
    if tuple(nums) != (1, 1):
        raise ValueError(f"mesh shape {text!r}: this package runs on one p150 (1x1)")
    return nums[0], nums[1]


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image: str
    seed: int = 1


class StepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actions: list[list[float]] = Field(min_length=1)


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    if "model" not in STATE:
        from tt_cosmos_dreams.api import CosmosHDreams

        parse_mesh_shape(os.environ.get("TT_MESH_SHAPE", "1x1"))
        STATE["model"] = CosmosHDreams.from_pretrained()
        try:
            yield
        finally:
            STATE.pop("model").close()
        return
    yield


app = FastAPI(title=NAME, lifespan=lifespan)


def model():
    m = STATE.get("model")
    if m is None:
        raise HTTPException(503, "starting")
    return m


@app.get("/health")
def health():
    model()
    return {"status": "ok"}


@app.get("/info")
def info():
    m = model()
    return {"model": NAME, "backend": m.backend, "profile": m.profile, "decoder": m.decoder_name,
            "revision": m.DEFAULT_REVISION, "ar_step": m.state.ar if m.state else None,
            "actions_needed": m.actions_needed()}


@app.post("/reset")
def reset(req: ResetRequest):
    try:
        image = decode_image_b64(req.image)
    except (binascii.Error, ValueError, OSError) as e:
        raise HTTPException(400, f"image: {e}") from e
    m = model()
    t0 = time.perf_counter()
    with LOCK:
        frame = m.reset(image, seed=req.seed)
    return {"model": NAME, "backend": m.backend, "profile": m.profile, "frame": png_b64(frame[0]),
            "actions_needed": m.actions_needed(), "timing_ms": {"reset": round(1e3 * (time.perf_counter() - t0), 2)}}


@app.post("/step")
def step(req: StepRequest):
    m = model()
    if m.state is None:
        raise HTTPException(409, "POST /reset first")
    if len({len(a) for a in req.actions}) != 1:
        raise HTTPException(400, "actions: every row needs the same length")
    actions = np.asarray(req.actions, np.float32)
    if actions.ndim != 2 or actions.shape[0] != m.actions_needed() or actions.shape[1] > 44:
        raise HTTPException(400, f"actions must be [{m.actions_needed()}, <=44], got {list(actions.shape)}")
    t0 = time.perf_counter()
    with LOCK:
        frames = m.step(actions)
    t1 = time.perf_counter()
    return {"model": NAME, "backend": m.backend, "profile": m.profile, "ar_step": m.state.ar - 1,
            "frames": [png_b64(f) for f in frames], "actions_needed": m.actions_needed(),
            "timing_ms": {"step": round(1e3 * (t1 - t0), 2), "encode_png": round(1e3 * (time.perf_counter() - t1), 2)}}
