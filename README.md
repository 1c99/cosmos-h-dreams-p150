**Research use only. Not a medical device. Not for a real robot or any hazardous use.**

# Cosmos-H-Dreams on Tenstorrent p150a

NVIDIA's Cosmos-H-Dreams action-conditioned surgical world model running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/cosmos-h-dreams-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/cosmos-h-dreams-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Starts a rollout from one RGB endoscope frame (512 x 288), then turns each chunk of robot actions (44 values per action) into the next video frames: 9 on the first step, 12 after.
- Runs the 28-block diffusion transformer, its attention cache and the frame decoder on the p150a (`tt`), or all of it in fp32 on any CPU (`cpu_fp32`), in two precision profiles: `fast` (bfloat8_b block matmul weights at HiFi2) and `accurate` (bf16, HiFi4, the default).
- Decodes frames with lighttae (the default) or the Wan2.1 VAE (`COSMOS_DREAMS_DECODER=wan`).
- Serves `POST /reset`, `POST /step`, `GET /health` and `GET /info` with FastAPI, one rollout at a time.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| DiT, one rollout step: 4 denoising forwards and 1 cache-writing forward (p50, N=12) | 1.30 | 1.36 | s |
| Python `CosmosHDreams.step`, lighttae, 12 frames (p50, N=12) | 1.45 | 1.51 | s |
| Frames per second, lighttae (12 warm steps) | 8.3 | 8.0 | frames/s |
| Python `CosmosHDreams.step`, Wan2.1 VAE, 12 frames (p50, N=12) | 1.85 | 1.91 | s |
| Frames per second, Wan2.1 VAE (12 warm steps) | 6.5 | 6.3 | frames/s |

Source: [`speed/bench_accurate_lighttae.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/bench_accurate_lighttae.json), [`speed/bench_accurate_wan.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/bench_accurate_wan.json), [`speed/bench_fast_lighttae.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/bench_fast_lighttae.json), [`speed/bench_fast_wan.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/bench_fast_wan.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/cosmos-h-dreams-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/cosmos-h-dreams-p150
cd cosmos-h-dreams-p150
pip install -e ".[server]"
```

**Run.**

```python
import numpy as np
from PIL import Image
from tt_cosmos_dreams.api import CosmosHDreams
from tt_cosmos_dreams.samples import DIR, load_reference

ref = load_reference()
m = CosmosHDreams.from_pretrained(backend="cpu_fp32")   # backend="tt" on a p150a
m.reset(np.asarray(Image.open(DIR / ref["frame"]).convert("RGB")), seed=ref["seed"])
print(m.step(np.asarray(ref["actions"], np.float32)[: m.actions_needed()]).shape)   # (9, 288, 512, 3)
```

**Serve.**

```bash
COSMOS_DREAMS_BACKEND=tt python -m uvicorn --port 20000 tt_cosmos_dreams.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Accuracy

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 6 | 6 | 0 | 0 | 0 | 0 |
| `fast` | 6 | 6 | 0 | 0 | 0 | 0 |

Port verdict: **PASS** (no row failed, and at least one passed). Scored on 2026-12-17 on the test PC's p150a, code at `81b9272`.

The speed numbers above come from separate runs, not from this check. Commit hashes on this page (for example `81b9272`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the packaged `code/` folder (this repository's `code/` plus the tt-metal files listed in `tt-model.yaml`).

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

## Limitations

- Research use only. Not a medical device. Not for a real robot or any hazardous use. Not for patient care. Generated frames are not real surgical video: the model follows the actions plausibly, not physically.
- One start-frame resolution (512 x 288) and one robot setup, the JHU tabletop dVRK the checkpoint was trained for.
- Not traced: every step is dispatched op by op, so the speed above includes host dispatch time.
- Agreement with fp32 was measured on two 3-step rollouts from one start frame. Error growth beyond step 2 was not measured.
- One rollout at a time per server. The served first step and `/reset` are slower than a warm step; see [docs/PERFORMANCE.md](https://github.com/1c99/cosmos-h-dreams-p150/blob/main/docs/PERFORMANCE.md).

## Citation

Cite the upstream release: NVIDIA, [Cosmos-H-Dreams](https://huggingface.co/nvidia/Cosmos-H-Dreams) (model) and
[isaac-for-healthcare/Cosmos-H-Dreams](https://github.com/isaac-for-healthcare/Cosmos-H-Dreams) (code). Paper cited on
the original model card: [World Simulation with Video Foundation Models for Physical AI](https://arxiv.org/abs/2511.00062).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads
  [nvidia/Cosmos-H-Dreams](https://huggingface.co/nvidia/Cosmos-H-Dreams) at commit
  `cd02fd05d56edf0470140a21420dffabef415309`, and the decoder weights of
  [lightx2v/Autoencoders](https://huggingface.co/lightx2v/Autoencoders) at commit
  `043793f3b3a2ea8db7d0ed8b5a0e8134436d529b`, from Hugging Face the first time it runs.
- **Built on NVIDIA Cosmos.**
- **Upstream terms.** Cosmos-H-Dreams is released under the
  [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
  ([model card](https://huggingface.co/nvidia/Cosmos-H-Dreams)). The decoder weights are Apache-2.0. Your use of
  the weights is governed by those terms.
- **Download.** Log in with your own Hugging Face account, accept any terms shown on the model page, then download:

  ```bash
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token
  hf download nvidia/Cosmos-H-Dreams --revision cd02fd05d56edf0470140a21420dffabef415309 \
    checkpoints/model_ema_bf16_jhutabletop_288x512_h73.pt checkpoints/cr1_empty_string_text_embeddings.pt
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The sample frame and actions are from the Cosmos-H-Dreams repository's examples, Apache-2.0. See
  [NOTICE](NOTICE) and `code/tt_cosmos_dreams/samples/README.md`.
