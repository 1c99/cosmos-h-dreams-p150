# Cosmos-H-Dreams on Tenstorrent p150a: accuracy

Port verdict: **PASS**. `accurate`: 6 PASS; `fast`: 6 PASS.

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-17, port code at `81b9272`.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `sample` is the input that ships with the port. `gate` and `heldout` are two fixed sets of cases chosen before the run. The names come from the earlier v1 check, where `gate` cases set the thresholds and `heldout` cases tested them; here both are judged by the same rule. `heldout` means kept out of that choice, not necessarily out of the model's training data.
- Metrics by type: similarity: `clean_latent_pcc`; psnr_db: `wan_psnr_db`, `lighttae_psnr_db`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- For PSNR rows (`psnr_db`) the distance is 10^(-PSNR/10), the mean squared error over the peak value squared, so a higher PSNR is a smaller distance. Its floor, 1e-05, is 50 dB.
- Commit hashes on this page (for example `81b9272`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the packaged `code/` folder (this repository's `code/` plus the tt-metal files listed in `tt-model.yaml`).

## `accurate` profile

6 PASS.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | clean_latent_pcc | 0.999956 | 4.381e-05 | 6.152e-05 | 0.0001023 | PASS |  |
| gate | wan_psnr_db | 49.6353 dB | 1.088e-05 | 1.443e-05 | 3.165e-05 | PASS |  |
| gate | lighttae_psnr_db | 51.7148 dB | 6.738e-06 | 1.054e-05 | 2.581e-05 | PASS |  |
| heldout | clean_latent_pcc | 0.999963 | 3.708e-05 | 0.0001011 | 0.0001616 | PASS |  |
| heldout | wan_psnr_db | 49.7948 dB | 1.048e-05 | 3.835e-05 | 6.752e-05 | PASS |  |
| heldout | lighttae_psnr_db | 51.559 dB | 6.984e-06 | 3.384e-05 | 6.076e-05 | PASS |  |

## `fast` profile

6 PASS.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | clean_latent_pcc | 0.999926 | 7.403e-05 | 6.152e-05 | 0.0001023 | PASS |  |
| gate | wan_psnr_db | 47.0555 dB | 1.97e-05 | 1.443e-05 | 3.165e-05 | PASS |  |
| gate | lighttae_psnr_db | 49.4912 dB | 1.124e-05 | 1.054e-05 | 2.581e-05 | PASS |  |
| heldout | clean_latent_pcc | 0.999876 | 0.0001241 | 0.0001011 | 0.0001616 | PASS |  |
| heldout | wan_psnr_db | 43.29 dB | 4.688e-05 | 3.835e-05 | 6.752e-05 | PASS |  |
| heldout | lighttae_psnr_db | 44.5411 dB | 3.515e-05 | 3.384e-05 | 6.076e-05 | PASS |  |

## Evidence

- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/device.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.log)
- [`cleanroom-v2/refs.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/refs.log)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The three steps need different setups, and run in this order in one checkout. The CPU settings below are the pre-registered ones; `results.json` records them under `host.env`.

- `refs` runs the official code on the CPU, not on a card. It needs [isaac-for-healthcare/Cosmos-H-Dreams](https://github.com/isaac-for-healthcare/Cosmos-H-Dreams/tree/dabb62f95c1b453d7a257a86ae222e9946a9b5e1) at `dabb62f9` with its `flashdreams/` and `cosmosHDreams/` folders on `PYTHONPATH` (and this repository's `code/`), `mediapy`, `safetensors`, and torch `2.11.0+cpu` on an x86 host with AVX2. It stops if the CPU settings below, the AVX2 capability, the 8 torch threads or the torch version differ.
- `device` needs this port installed in the tt-metal Python environment, a p150a and the inputs that `refs` saves.
- `refs` and `device` read the weights from `$COSMOS_DREAMS_DATA/ckpt/nvidia--Cosmos-H-Dreams/checkpoints/` and `$COSMOS_DREAMS_DATA/ckpt/lightx2v--Autoencoders/` (`COSMOS_DREAMS_DATA` defaults to `~/data/cosmos-h-dreams-p150`); `refs` also reads the upstream repository from `$COSMOS_DREAMS_DATA/upstream`.
- `score` reads the outputs of the two other steps from `eval/cache/v2/`. Without the references every row is INCONCLUSIVE; with references but no device outputs every row is FAIL.
- `refs` rewrites the reference manifest, and `device` and `score` rewrite `results.json`; git keeps the committed copies. `refs` stops if a tracked file has uncommitted changes, so restore or commit what an earlier run rewrote.

```bash
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python code/scripts/cleanroom_v2.py refs     # fp32 and bf16 CPU references and their manifest
python code/scripts/cleanroom_v2.py device   # every profile on the p150a, then the scores
python code/scripts/cleanroom_v2.py score    # the verdicts again, from the saved outputs
```

The inputs of each split are listed, with their sha256, under `inputs` in the reference manifest. The reference tensors are not shipped: compare your values with the committed ones (`git diff`).
