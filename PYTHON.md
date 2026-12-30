# Python API

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs and the goldens are not in this release (the
> shipped `*.reference.json` holds only the sample inputs); accuracy check v2 results are in `docs/ACCURACY.md`.
> Commands below that compare with those files (the smoke test's reference check, the device accuracy tests) need them.


```python
import numpy as np
from PIL import Image
from tt_cosmos_dreams.api import CosmosHDreams

m = CosmosHDreams.from_pretrained(backend="tt", profile="accurate", decoder="lighttae")
first = m.reset(np.asarray(Image.open("frame.png").convert("RGB")), seed=1)  # uint8 [1, 288, 512, 3]
frames = m.step(actions)          # actions: float [m.actions_needed(), <=44]; 8 on the first step, 12 after
                                  # -> uint8 [9, 288, 512, 3] on the first step (conditional frame first), then [12, ...]
m.close()
```

| argument | env | values | default |
| --- | --- | --- | --- |
| `backend` | `COSMOS_DREAMS_BACKEND` | `tt` (p150), `cpu_fp32` (reference) | `tt` |
| `profile` | `COSMOS_DREAMS_PROFILE` | `accurate`, `fast` | `accurate` |
| `decoder` | `COSMOS_DREAMS_DECODER` | `lighttae` (TAEHV), `wan` (Wan2.1 VAE) | `lighttae` |
| `weights_dir` | `COSMOS_DREAMS_WEIGHTS_DIR` | a directory with `checkpoints/model_ema_bf16_jhutabletop_288x512_h73.pt`, `checkpoints/cr1_empty_string_text_embeddings.pt`, `Wan2.1_VAE.pth`, `lighttaew2_1.pth` | download the pinned Hub revisions |

Where each stage runs with `backend="tt"`:

| stage | where |
| --- | --- |
| Wan2.1 encode of the conditional frame (once per rollout) | host CPU, fp32 |
| timestep sinusoid, timestep MLP, action MLPs (a few [3, 2048] vectors per forward) | host CPU, fp32 |
| cross-attention K/V of the fixed CR1 context (once per rollout) | host CPU, fp32, then kept on the device |
| patch embedding, 28 DiT blocks, AdaLN-LoRA modulation, final layer, K/V cache | p150 |
| sampler (noise, x0 update, first-frame injection) | host CPU, fp32 |
| decoder (`lighttae` or `wan`) | p150 |

Actions are the upstream 44-wide vectors (shorter rows are right-padded with zeros), 4 per latent frame. The
rollout keeps a K/V cache of the first latent frame (the sink) and the 8 latent frames before the chunk
being denoised; with the chunk's own 3 frames, attention spans 12 latent frames.
