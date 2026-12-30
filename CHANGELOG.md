# Changelog

All notable changes to cosmos-h-dreams-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.7] - 2026-12-31

### Fixed

- `pyproject.toml` declares `diffusers==0.38.0`, and the `server` extra declares `httpx`. Checked on 2026-12-31 on Linux
  with Python 3.12, in clean venvs with the CPU wheels of torch and torchvision installed first and then
  `uv pip install --python <venv python> -e '.[server]'`: before this change `tt_cosmos_dreams.server.client` failed with
  `No module named 'httpx'` and `diffusers` was not installed; with it both import, and so does diffusers'
  `AutoencoderKLWan`. With `diffusers` 0.38.0, `huggingface_hub` resolved to 1.33.0 (2.9.0 without it). The model card's
  image package list already had both.
- `docs/PERFORMANCE.md`: the served smoke test files are only in the v0.1.0 tag; it now links them there.
- `docs/ACCURACY.md` says what each reproduce step needs. README and `docs/ACCURACY.md`: `build_info.json`'s
  `code_sha256` is the hash of the packaged `code/` folder (with the tt-metal files listed in `tt-model.yaml`).
- `SERVING.md`: the host smoke test ends with a `KeyError` in this release, and so `container_smoke.sh` cannot pass.
  `docs/VALIDATION.md`: `profile_summary.py` does not run.
- `SERVING.md`, `PYTHON.md`, `code/PYTHON.md` and `code/tt_cosmos_dreams/samples/README.md` said the sample's
  `.reference.json` is not in the release. It is, without the fp32 output frames.

### Changed

- Model card Limitations: the research-use sentence about medical use, then "Not for a real robot or any hazardous use."
- `__version__` is 0.2.7, equal to the release tag. Under `code/`, this release changes only
  `tt_cosmos_dreams/__init__.py`, `PYTHON.md` and `tt_cosmos_dreams/samples/README.md`.

## [0.2.6] - 2026-12-31

### Changed

- The research-use banner now reads "Research use only. Not a medical device. Not for a real robot or any hazardous use."
  (README, NOTICE, model card). No model or runtime code, number, gate or verdict changed.
- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- Docs wording only: the machine the numbers were measured on is now called "the test PC". No code, number or link changed.

## [0.2.5] - 2026-12-25

### Fixed

- README, NOTICE and model card say "Built on NVIDIA Cosmos", as section 3.2 of the NVIDIA Open Model License asks.

## [0.2.4] - 2026-12-20

### Changed

- CI installs `torch==2.11.0` and `torchvision==0.26.0` (CPU wheels), the versions of the test PC's reference
  environment and tt-metal `18b718f8`, instead of the newest wheels.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub (`gr00t-h-p150`,
  `nnunet-resenc-p150`, `rad-dino-p150`, `midnight-p150`, `totalsegmentator-p150` and `fast-foundationstereo-p150`)
  and no unpublished one.

## [0.2.3] - 2026-12-18

### Fixed

- Model card, speed section: it named `packaging/evidence/p150/wavefive-r7-9700x/` and `docs/PERFORMANCE.md` as plain
  paths, which the Hugging Face package does not ship. Both are now GitHub URLs.

## [0.2.2] - 2026-12-18

### Changed

- `tt-model.yaml` pins `torch==2.11.0` (CPU wheel) in `runtime.packages` and checks it in `verify`, as the test PC's
  reference environment and tt-metal `18b718f8` do.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub on 2026-12-18
  (`gr00t-h-p150`, `nnunet-resenc-p150`, `rad-dino-p150`, `midnight-p150` and `totalsegmentator-p150`) and no
  unpublished one (those entries were 404 links).
- README and model card: the Limitations link to `docs/PERFORMANCE.md` is now its GitHub URL, so it also resolves on
  the Hugging Face card, which does not ship `docs/`.

## [0.2.1] - 2026-12-17

### Removed

- Not listed in the 0.2.0 entry: 0.2.0 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read and the accuracy check v2 evidence.

### Fixed

- NOTICE names the vendored tt-med-common (`code/tt_cosmos_dreams/_vendor/tt_med_common`).
- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.2.0] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.
- Accuracy check v2 results from the test PC's p150a: every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md), the evidence in `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/` and
  the reference manifest `eval/v2/reference_manifest.v2.json`.

### Changed

- The README's Validation section is now an Accuracy section, and `docs/VALIDATION.md` points to `docs/ACCURACY.md`.
- `code/scripts/container_smoke.sh` rewritten, with a host test.

## [0.1.0] - 2026-12-15

### Added

- First public release of Cosmos-H-Dreams on Tenstorrent p150a.
- TTNN port of Cosmos-H-Dreams (`nvidia/Cosmos-H-Dreams`) for one Tenstorrent p150a: the 28-block DiT, its attention cache, and the lighttae and Wan2.1 VAE decoders, with `fast` and `accurate` profiles.
- fp32 CPU reference backend (`cpu_fp32`).
- FastAPI server (`POST /reset`, `POST /step`, `GET /health`, `GET /info`), Python API (`PYTHON.md`) and serving notes (`SERVING.md`).
- Speed evidence from the test PC, 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/` and `docs/PERFORMANCE.md`.
- Validation method in `docs/VALIDATION.md`; accuracy validation results are not published yet.
