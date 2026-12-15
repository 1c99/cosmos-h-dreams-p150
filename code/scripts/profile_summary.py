"""Worst value per gated stage of p150 run reports against the frozen gates (tests/test_pcc_device.gates.json) of
the report's profile (accurate when the report names none).

  PYTHONPATH=code python code/scripts/profile_summary.py dit_blocks:run.json dit_forward:fwd.json wan_decode:vae.json ...
"""

import json
import sys

from tt_cosmos_dreams.gates import failures, load, worst

gates = load()["gates"]
for arg in sys.argv[1:]:
    kind, path = arg.split(":", 1)
    r = json.load(open(path))
    g = gates[r.get("profile", "accurate")]
    row = {"run": path, "kind": kind, "worst_pcc": worst(kind, r, "pcc", "min"),
           "worst_nrmse": worst(kind, r, "nrmse", "max"), "failures": failures(g, kind, r)}
    if kind.endswith("decode") or kind == "rollout":
        row["worst_psnr_db"] = worst(kind, r, "psnr_db", "min")
    print(json.dumps(row))
