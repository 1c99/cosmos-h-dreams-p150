import json

import pytest

from tt_cosmos_dreams import gates


def step(ar, pcc=0.99999, wan=60.0, tae=60.0):
    px = lambda db: {"pcc": 0.99999, "nrmse": 0.001, "psnr_db": db}  # noqa: E731
    return {"ar": ar, "clean_latent": {"pcc": pcc, "nrmse": 0.001}, "vae_pixels": px(wan), "lighttae_pixels": px(tae)}


def report(*steps):
    return {"steps": list(steps)}


@pytest.fixture
def e2e(tmp_path, monkeypatch):
    doc = {"gates": {"gate.clean_latent_pcc": {"threshold": 0.9998, "direction": "min"},
                     "gate.lighttae_psnr_db": {"threshold": 45.5, "direction": "min"},
                     "heldout.clean_latent_pcc": {"threshold": 0.9998, "direction": "min"}},
           "known_failures": {"fast": {"gate.lighttae_psnr_db": {"value": 45.41, "tolerance": 0.05}}}}
    path = tmp_path / "e2e.json"
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(gates, "E2E_GATES", path)


def test_e2e_metrics_need_every_compared_ar_step():
    assert gates.e2e_metrics(report(step(0), step(1, pcc=0.9997), step(2)))["clean_latent_pcc"] == 0.9997
    missing = gates.e2e_metrics(report(step(0), step(2), {"ar": 3}))
    assert all(v != v for v in missing.values()), missing


def test_rollout_stage_values_fail_a_missing_ar_step():
    g = {s: {"pcc": {"threshold": 0.9, "direction": "min"}}
         for s in ("rollout_clean_latent", "rollout_wan_pixels", "rollout_lighttae_pixels")}
    assert gates.failures(g, "rollout", report(step(0), step(1), step(2))) == []
    got = gates.failures(g, "rollout", report(step(0), step(1)))
    assert len(got) == 3 and all("[2]" in f for f in got), got


def test_e2e_verdict_unknown_miss_is_unexpected(e2e):
    bad, known = gates.e2e_verdict("gate", "accurate", report(step(0), step(1), step(2, tae=45.0)))
    assert [f.split(" ")[0] for f in bad] == ["gate.lighttae_psnr_db"] and known == []


def test_e2e_verdict_known_miss_within_tolerance_is_expected(e2e):
    bad, known = gates.e2e_verdict("gate", "fast", report(step(0), step(1), step(2, tae=45.37)))
    assert bad == [] and [f.split(" ")[0] for f in known] == ["gate.lighttae_psnr_db"]


def test_e2e_verdict_known_miss_that_got_worse_is_unexpected(e2e):
    bad, known = gates.e2e_verdict("gate", "fast", report(step(0), step(1), step(2, tae=45.30)))
    assert [f.split(" ")[0] for f in bad] == ["gate.lighttae_psnr_db"] and "worse" in bad[0] and known == []


def test_e2e_verdict_fixed_known_miss_is_unexpected(e2e):
    bad, known = gates.e2e_verdict("gate", "fast", report(step(0), step(1), step(2, tae=46.0)))
    assert [f.split(" ")[0] for f in bad] == ["gate.lighttae_psnr_db"] and "fixed" in bad[0] and known == []


def test_e2e_verdict_checks_only_its_split(e2e):
    assert gates.e2e_verdict("heldout", "fast", report(step(0), step(1), step(2, tae=40.0))) == ([], [])
