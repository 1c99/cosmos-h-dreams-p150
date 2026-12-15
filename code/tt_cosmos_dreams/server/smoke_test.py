"""Smoke test against a running server: POST /reset with the shipped sample frame, POST /step with its 8 actions,
then compare the 9 returned frames (36 x 64 thumbnails) with the official fp32 output of the same step.

  python -m tt_cosmos_dreams.server.smoke_test --url http://localhost:20000 [--expect-backend tt]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from tt_cosmos_dreams.samples import DIR, load_reference, thumb_psnr
from tt_cosmos_dreams.server.client import Client

MIN_THUMB_PSNR_DB = 35.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:20000")
    ap.add_argument("--expect-backend")
    ap.add_argument("--expect-profile", "--profile", dest="expect_profile")
    ap.add_argument("--wait", type=float, default=0, help="seconds to wait for /health")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    ref = load_reference()
    c = Client(a.url)
    deadline = time.time() + a.wait
    while True:
        try:
            if c.http.get("/health").status_code == 200:
                break
        except Exception:  # noqa: BLE001 -- not up yet
            pass
        if time.time() > deadline:
            break
        time.sleep(2)
    info = c.info()
    r = c.reset(DIR / ref["frame"], seed=ref["seed"])
    frames, meta = c.step(np.asarray(ref["actions"], np.float32))
    want = ref["frames"][info["decoder"]]["array"]
    out = {"info": info, "frames": int(frames.shape[0]), "thumb_psnr_db": thumb_psnr(frames, want),
           "timing_ms": {**r["timing_ms"], **meta["timing_ms"]}}
    ok = (frames.shape[0] == want.shape[0] and out["thumb_psnr_db"] >= MIN_THUMB_PSNR_DB
          and (a.expect_backend is None or info["backend"] == a.expect_backend)
          and (a.expect_profile is None or info["profile"] == a.expect_profile))
    out["result"] = "PASS" if ok else "FAIL"
    print(json.dumps(out, indent=1))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
