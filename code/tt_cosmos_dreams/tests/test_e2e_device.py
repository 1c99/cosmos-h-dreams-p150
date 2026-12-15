"""End-to-end gates on the p150 (marker `device`): the closed rollout (3 AR steps, both decoders) of each split
against the official fp32 rollout, per profile. Needs COSMOS_DREAMS_DATA with goldens/v1 (gate split) and
goldens/heldout1 (heldout split); about 4 minutes per case."""

import json

import pytest

pytest.importorskip("ttnn")

from tt_cosmos_dreams.gates import e2e_verdict  # noqa: E402

pytestmark = pytest.mark.device
SPLITS = {"gate": "v1", "heldout": "heldout1"}


@pytest.mark.parametrize("profile", ["accurate", "fast"])
@pytest.mark.parametrize("split", list(SPLITS))
def test_rollout_meets_e2e_gates(data_dir, run_script, split, profile):
    r = json.loads(run_script("rollout_device_run.py", "--ckpt", str(data_dir / "ckpt"), "--goldens",
                              str(data_dir / "goldens" / SPLITS[split]), "--ar-steps", "3",
                              "--profile", profile).read_text())
    unexpected, expected = e2e_verdict(split, profile, r)
    assert unexpected == [], unexpected
    if expected:
        pytest.xfail(f"recorded miss within its tolerance, threshold unchanged: {expected}")
