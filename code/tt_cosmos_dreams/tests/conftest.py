import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture(scope="session")
def data_dir():
    """COSMOS_DREAMS_DATA: a directory with ckpt/ (the four weight files under their Hub repo folders) and
    goldens/<split>/ written by code/scripts/make_goldens.py."""
    d = os.environ.get("COSMOS_DREAMS_DATA")
    if not d:
        pytest.skip("set COSMOS_DREAMS_DATA")
    return Path(d)


@pytest.fixture(scope="session")
def run_script(tmp_path_factory):
    def run(script: str, *args: str) -> Path:
        out = tmp_path_factory.mktemp("runs") / f"{script}.json"
        code = Path(__file__).resolve().parents[2]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(code), os.environ.get("PYTHONPATH", "")])}
        subprocess.run([sys.executable, str(SCRIPTS / script), *args, "--out", str(out)], check=True, env=env)
        return out

    return run
