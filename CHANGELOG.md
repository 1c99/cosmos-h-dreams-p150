# Changelog

All notable changes to cosmos-h-dreams-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-15

### Added

- First public release of Cosmos-H-Dreams on Tenstorrent p150a.
- TTNN port of Cosmos-H-Dreams (`nvidia/Cosmos-H-Dreams`) for one Tenstorrent p150a: the 28-block DiT, its attention cache, and the lighttae and Wan2.1 VAE decoders, with `fast` and `accurate` profiles.
- fp32 CPU reference backend (`cpu_fp32`).
- FastAPI server (`POST /reset`, `POST /step`, `GET /health`, `GET /info`), Python API (`PYTHON.md`) and serving notes (`SERVING.md`).
- Speed evidence from the WAVEFIVE test PC, 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/` and `docs/PERFORMANCE.md`.
- Validation method in `docs/VALIDATION.md`; accuracy validation results are not published yet.
