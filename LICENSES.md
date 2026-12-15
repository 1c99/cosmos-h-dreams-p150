# Licences

| item | source | licence | in git |
|---|---|---|---|
| This repository's code | written for this package | Apache-2.0 | yes |
| Cosmos-H-Dreams code (reference for the port, golden generation) | github.com/isaac-for-healthcare/Cosmos-H-Dreams @ `dabb62f95c1b453d7a257a86ae222e9946a9b5e1` (cosmosHDreams + vendored FlashDreams) | Apache-2.0 | no (fetched separately to make the goldens) |
| Cosmos-H-Dreams DiT checkpoint and CR1 empty-string embedding | `nvidia/Cosmos-H-Dreams` @ `cd02fd05d56edf0470140a21420dffabef415309` | NVIDIA Open Model License | no |
| Wan2.1 VAE and lighttae (TAEHV) weights | `lightx2v/Autoencoders` @ `043793f3b3a2ea8db7d0ed8b5a0e8134436d529b` (`Wan2.1_VAE.pth`, `lighttaew2_1.pth`), the files the upstream runtime downloads | Apache-2.0 | no |
| TAEHV (lighttae) decoder architecture | github.com/madebyollin/taehv; this repository's decoder is written from the FlashDreams `recipes/taehv` code | MIT | no |
| tt-metal `models/tt_dit` Wan2.1 VAE decoder | tt-metal v0.81.0-rc1 `18b718f8` | Apache-2.0 | no (imported, unmodified) |
| diffusers `AutoencoderKLWan` (host encoder, cpu_fp32 decoder) | diffusers 0.38 | Apache-2.0 | no (dependency) |
| Sample frame and actions | upstream `assets/example_data/offline/` (same commit) | Apache-2.0 | yes (`code/tt_cosmos_dreams/samples/`) |
