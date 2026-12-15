"""Per-stage gates on the p150 (marker `device`): each stage against the official fp32 goldens, then the same stage
with 5 % weight noise, which must fail (the DiT stages in both profiles; the decoders run bf16 in both). Needs
COSMOS_DREAMS_DATA (see conftest.py); about 13 minutes."""

import json

import pytest

pytest.importorskip("ttnn")

from tt_cosmos_dreams.gates import failures, load  # noqa: E402

pytestmark = pytest.mark.device
G = load()["gates"]["accurate"]
CASES = [("dit_blocks", "dit_device_run.py", ["--stage", "blocks"]),
         ("dit_forward", "dit_device_run.py", ["--stage", "forward"]),
         ("wan_decode", "vae_decoder_run.py", ["--decoder", "wan"]),
         ("lighttae_decode", "vae_decoder_run.py", ["--decoder", "lighttae"])]


def common(data_dir):
    return ["--ckpt", str(data_dir / "ckpt"), "--goldens", str(data_dir / "goldens" / "v1")]


@pytest.mark.parametrize("kind,script,args", CASES, ids=[c[0] for c in CASES])
def test_stage_passes_gates(data_dir, run_script, kind, script, args):
    r = json.loads(run_script(script, *common(data_dir), *args).read_text())
    assert failures(G, kind, r) == []


@pytest.mark.parametrize("kind,script,args", CASES, ids=[c[0] for c in CASES])
def test_perturbed_weights_fail_gates(data_dir, run_script, kind, script, args):
    extra = ["--max-ar", "1"] if kind == "dit_forward" else (["--repeat", "1"] if "decode" in kind else [])
    r = json.loads(run_script(script, *common(data_dir), *args, *extra, "--perturb", "0.05").read_text())
    assert failures(G, kind, r), "5 % weight noise passed every gate"


FAST = [c for c in CASES if c[0].startswith("dit")]


@pytest.mark.parametrize("kind,script,args", FAST, ids=[c[0] for c in FAST])
def test_perturbed_weights_fail_fast_gates(data_dir, run_script, kind, script, args):
    extra = ["--max-ar", "1"] if kind == "dit_forward" else []
    r = json.loads(run_script(script, *common(data_dir), *args, *extra, "--profile", "fast", "--perturb", "0.05")
                   .read_text())
    assert failures(load()["gates"]["fast"], kind, r), "5 % weight noise passed every fast gate"
