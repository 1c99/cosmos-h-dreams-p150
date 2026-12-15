"""Accuracy gates of the p150 runs. `tests/test_pcc_device.gates.json` holds, per stage, a threshold per metric frozen at the first
green p150 run; every check needs finite numbers (a comparison with NaN is False, so NaN never passes)."""

from __future__ import annotations

import json
import math
from pathlib import Path

GATES = Path(__file__).parent / "tests" / "test_pcc_device.gates.json"


def passes(value: float, threshold: float, direction: str) -> bool:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and math.isfinite(threshold)):
        return False
    return value >= threshold if direction == "min" else value <= threshold


def stage_values(kind: str, report: dict) -> dict[str, list[dict]]:
    """Every compared tensor of a run report (the JSON a code/scripts/*_run.py writes), grouped by gated stage."""
    if kind == "dit_blocks":
        return {"dit_block": report["blocks"]}
    if kind == "dit_forward":
        calls = report["calls"].values()
        out = {"dit_flow_denoise": [c["flow"] for c in calls if c["timestep"] > 0],
               "dit_flow_finalize": [c["flow"] for c in calls if c["timestep"] == 0]}
        if any("blocks" in c for c in calls):  # block outputs exist only where the goldens saved them
            out["dit_chained_block"] = [b for c in calls for b in c.get("blocks", [])]
        return out
    if kind in ("wan_decode", "lighttae_decode"):
        return {kind: report["per_step"] + report.get("first_run_per_step", [])}
    if kind == "rollout":
        steps = compared_steps(report)
        return {"rollout_clean_latent": [s.get("clean_latent", {}) for s in steps],
                "rollout_wan_pixels": [s.get("vae_pixels", {}) for s in steps],
                "rollout_lighttae_pixels": [s.get("lighttae_pixels", {}) for s in steps]}
    raise KeyError(kind)


COMPARED_AR_STEPS = (0, 1, 2)


def compared_steps(report: dict) -> list[dict]:
    """The rollout steps the goldens cover (AR 0-2), in order; a step without its comparison is an empty dict, so
    its metrics read as missing and fail instead of dropping out."""
    by_ar = {s["ar"]: s for s in report["steps"] if "clean_latent" in s}
    return [by_ar.get(n, {}) for n in COMPARED_AR_STEPS]


def failures(gates: dict, kind: str, report: dict) -> list[str]:
    """Failed checks of one report. A stage with no values, or a gated metric missing from a value, fails."""
    out = []
    for stage, values in stage_values(kind, report).items():
        if stage not in gates:
            out.append(f"{stage}: no gate")
            continue
        if not values:
            out.append(f"{stage}: no values")
        for n, v in enumerate(values):
            for metric, g in gates[stage].items():
                if not passes(v.get(metric, math.nan), g["threshold"], g["direction"]):
                    out.append(f"{stage}[{n}].{metric} = {v.get(metric)} vs {g['direction']} {g['threshold']}")
    return out


def worst(kind: str, report: dict, metric: str, direction: str) -> dict[str, float]:
    pick = min if direction == "min" else max
    out = {}
    for s, vals in stage_values(kind, report).items():
        got = [v[metric] for v in vals if metric in v]
        if got:
            out[s] = pick(got)
    return out


def load() -> dict:
    return json.loads(GATES.read_text())


E2E_GATES = Path(__file__).parent / "tests" / "test_e2e_device.gates.json"
E2E_METRICS = {"clean_latent_pcc": ("clean_latent", "pcc"), "wan_psnr_db": ("vae_pixels", "psnr_db"),
               "lighttae_psnr_db": ("lighttae_pixels", "psnr_db")}


def e2e_metrics(rollout_report: dict) -> dict[str, float]:
    """Worst of AR steps 0-2 of a rollout report (code/scripts/rollout_device_run.py) for each end-to-end metric;
    NaN when any of those steps lacks the value."""
    steps = compared_steps(rollout_report)
    out = {}
    for key, (a, m) in E2E_METRICS.items():
        vals = [s.get(a, {}).get(m, math.nan) for s in steps]
        out[key] = math.nan if any(v != v for v in vals) else min(vals)
    return out


def e2e_failures(split: str, rollout_report: dict) -> list[str]:
    gates = json.loads(E2E_GATES.read_text())["gates"]
    got = e2e_metrics(rollout_report)
    out = []
    for key, g in gates.items():
        s, _, metric = key.partition(".")
        if s == split and not passes(got.get(metric, math.nan), g["threshold"], g["direction"]):
            out.append(f"{key} = {got.get(metric)} vs {g['direction']} {g['threshold']}")
    return out


def e2e_verdict(split: str, profile: str, rollout_report: dict) -> tuple[list[str], list[str]]:
    """(unexpected, expected) end-to-end results of one split and profile. A miss recorded in known_failures is
    expected only while its value stays within `tolerance` of the recorded one; a recorded miss that got worse, or
    that now passes its gate, is unexpected, so the recorded set is strict in both directions."""
    doc = json.loads(E2E_GATES.read_text())
    known = doc.get("known_failures", {}).get(profile, {})
    got = e2e_metrics(rollout_report)
    unexpected, expected = [], []
    for key, g in doc["gates"].items():
        s, _, metric = key.partition(".")
        if s != split:
            continue
        v, d = got.get(metric, math.nan), g["direction"]
        ok = passes(v, g["threshold"], d)
        k = known.get(key)
        if k is None:
            if not ok:
                unexpected.append(f"{key} = {v} vs {d} {g['threshold']}")
        elif ok:
            unexpected.append(f"{key} = {v} passes {d} {g['threshold']}: recorded miss fixed, update known_failures")
        elif not passes(v, k["value"] - k["tolerance"] if d == "min" else k["value"] + k["tolerance"], d):
            unexpected.append(f"{key} = {v} worse than the recorded {k['value']} by more than {k['tolerance']}")
        else:
            expected.append(f"{key} = {v} vs {d} {g['threshold']} (recorded {k['value']})")
    return unexpected, expected
