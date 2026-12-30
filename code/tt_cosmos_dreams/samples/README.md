# Sample

> **Release v0.2.** `episode_001866.reference.json` ships with the sample inputs only: the fp32 output frames
> described below are not in this release. Accuracy check v2 results are in `docs/ACCURACY.md`.


| file | source | licence |
| --- | --- | --- |
| `episode_001866_frame0.png` | `assets/example_data/offline/episode_001866_frame0.png` of [isaac-for-healthcare/Cosmos-H-Dreams](https://github.com/isaac-for-healthcare/Cosmos-H-Dreams) at `dabb62f95c1b453d7a257a86ae222e9946a9b5e1`, resized to 512 x 288 as the upstream example does (mediapy) | Apache-2.0 (NVIDIA, per the repository's REUSE.toml) |
| `episode_001866.reference.json` | the first 8 actions of `assets/example_data/offline/trajectory.npy` (same repository and licence), right-padded to 44 values, and the official code's fp32 CPU output of the first AR step (seed 1) for both decoders, as 36 x 64 thumbnails (8 x 8 box average) | Apache-2.0 |

`code/scripts/make_sample_refs.py` writes both files from the official-code goldens.
