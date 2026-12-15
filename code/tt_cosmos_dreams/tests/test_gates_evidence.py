"""The committed p150 run reports agree with the frozen gates: every first-green report passes, every negative
control fails. Skipped where packaging/evidence is not present (it does not ship)."""

import json
from pathlib import Path

import pytest

from tt_cosmos_dreams.gates import failures, load, passes

ROOT = Path(__file__).resolve().parents[3]
EV = ROOT / "packaging" / "evidence" / "p150"
KIND = {"dit_block": "dit_blocks", "dit_flow_denoise": "dit_forward", "dit_flow_finalize": "dit_forward",
        "dit_chained_block": "dit_forward", "wan_decode": "wan_decode", "lighttae_decode": "lighttae_decode",
        "rollout_clean_latent": "rollout", "rollout_wan_pixels": "rollout", "rollout_lighttae_pixels": "rollout"}
G = load()
pytestmark = pytest.mark.skipif(not EV.is_dir(), reason="packaging/evidence/p150 not present")


def earlier_run(path):
    """A report of the runs the gates were frozen from. The public release does not ship them."""
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)}: freeze evidence, not shipped in the public release")
    return json.loads(path.read_text())


FIRST = [(p, s) for p in G["first_green"] for s in G["first_green"][p]]


@pytest.mark.parametrize("profile,stage", FIRST, ids=[f"{p}.{s}" for p, s in FIRST])
def test_first_green_passes(profile, stage):
    r = earlier_run(ROOT / G["first_green"][profile][stage])
    assert not [f for f in failures(G["gates"][profile], KIND[stage], r) if f.startswith((stage + "[", stage + ":"))]


@pytest.mark.parametrize("path", sorted((EV / "negative").glob("*.json")), ids=lambda p: p.name)
def test_negative_controls_fail(path):
    kind, profile = path.name.split(".")[:2]
    assert failures(G["gates"][profile], kind, json.loads(path.read_text()))


WAVEFIVE = "wavefive-r7-9700x"
WAVEFIVE_META = {"env.json", "goldens.json", "platform.json"}
RUNS = sorted([p for d in ("heldout", "current", "current/heldout") for p in (EV / d).glob("*.json")]
              + [p for d in (WAVEFIVE, f"{WAVEFIVE}/heldout") for p in (EV / d).glob("*.json")
                 if p.name not in WAVEFIVE_META])


@pytest.mark.parametrize("path", RUNS, ids=lambda p: str(p.relative_to(EV)))
def test_runs_fail_only_where_recorded(path):
    """Held-out runs and the current graph's reruns meet the gates of their profile, except the recorded misses."""
    kind, profile = path.name.split(".")[:2]
    known = G.get("known_failures", {}).get(profile, {}).get(str(path.relative_to(ROOT)), [])
    assert failures(G["gates"][profile], kind, json.loads(path.read_text())) == known


@pytest.mark.parametrize("path", sorted(p for d in ("current", WAVEFIVE) for p in (EV / d / "negative").glob("*.json")),
                         ids=lambda p: str(p.relative_to(EV)))
def test_current_negative_controls_fail(path):
    kind, profile = path.name.split(".")[:2]
    assert failures(G["gates"][profile], kind, json.loads(path.read_text()))


def test_every_gated_stage_has_a_first_green_report_and_a_kind():
    for p in G["gates"]:
        assert set(G["gates"][p]) == set(G["first_green"][p]) <= set(KIND)


def test_passes_rejects_nan():
    assert not passes(float("nan"), 0.9, "min") and passes(1.0, 0.9, "min") and not passes(0.2, 0.1, "max")


@pytest.mark.parametrize("key", sorted(json.loads((ROOT / "code/tt_cosmos_dreams/tests/test_e2e_device.gates.json")
                                                  .read_text())["gates"]))
def test_e2e_sources_meet_their_gates(key):
    from tt_cosmos_dreams.gates import E2E_GATES, e2e_failures

    g = json.loads(E2E_GATES.read_text())["gates"][key]
    for profile, src in g["source"].items():
        assert not [f for f in e2e_failures(key.split(".")[0], earlier_run(ROOT / src))
                    if f.startswith(key + " ")], (profile, src)


@pytest.mark.parametrize("folder", ["current", WAVEFIVE])
@pytest.mark.parametrize("profile", ["accurate", "fast"])
@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_e2e_current_graph_misses_only_the_recorded(folder, split, profile):
    from tt_cosmos_dreams.gates import e2e_verdict

    path = EV / folder / ("heldout" if split == "heldout" else "") / f"rollout.{profile}.json"
    if folder == WAVEFIVE:
        assert path.exists(), f"{path.relative_to(ROOT)} missing"
    assert e2e_verdict(split, profile, earlier_run(path))[0] == []


def test_e2e_known_failures_match_their_evidence():
    from tt_cosmos_dreams.gates import E2E_GATES, e2e_metrics

    doc = json.loads(E2E_GATES.read_text())
    for profile, known in doc["known_failures"].items():
        for key, k in known.items():
            got = e2e_metrics(json.loads((ROOT / k["evidence"]).read_text()))[key.partition(".")[2]]
            assert got == k["value"] and k["threshold"] == doc["gates"][key]["threshold"] and k["tolerance"] > 0
