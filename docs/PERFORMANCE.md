# Performance

Every number below was measured on 2026-12-11 on the platform below, with the graph of `3e53d1e`. The speed rows are
read from the JSON files in [`packaging/evidence/p150/wavefive-r7-9700x/speed/`](../packaging/evidence/p150/wavefive-r7-9700x/speed/),
and the served smoke test rows from the JSON files in
[`served/` of the v0.1.0 tag](https://github.com/1c99/cosmos-h-dreams-p150/tree/v0.1.0/packaging/evidence/p150/wavefive-r7-9700x/served)
(releases from v0.2.0 do not ship them).

One p150a in the test PC: AMD Ryzen 7 9700X, ASRock B850M, 64 GB DDR5, p150a at PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`, fast dispatch with worker dispatch cores, 11 x 10 compute grid, 1 command queue.

## How the rows are measured

`code/scripts/bench.py` measures the rows. No trace: every step is dispatched op by op, so the times include host
dispatch. Rows are warm rollout steps after 3 warm-up steps, with the attention cache at its full window (the
start frame plus the 8 latent frames before the chunk); one step makes 12 frames. Frames/s is the frames of the
12 warm steps over their summed time (`fps`), so it is not 12 frames over the p50. Device jobs of other packages
ran between these runs, one at a time; the host load average stayed between 2 and 5 on 8 cores.

| path (one warm rollout step) | decoder | fast p50 / p90 s | fast frames/s | accurate p50 / p90 s | accurate frames/s | N |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Python `CosmosHDreams.step`, 12 frames | lighttae | 1.445 / 1.448 | 8.3 | 1.508 / 1.510 | 8.0 | 12 |
| Python `CosmosHDreams.step`, 12 frames | Wan2.1 VAE | 1.847 / 1.848 | 6.5 | 1.913 / 1.914 | 6.3 | 12 |

Parts of a warm step (p50 s, N = 12; the JSON records p50 only for the parts):

| part | run | fast | accurate |
| --- | --- | ---: | ---: |
| DiT: 4 denoising forwards, 1 cache-writing forward, sampler, host conditioning | lighttae runs | 1.296 | 1.359 |
| lighttae decode on the device, readback, uint8 frames | lighttae runs | 0.150 | 0.150 |
| DiT: 4 denoising forwards, 1 cache-writing forward, sampler, host conditioning | Wan2.1 VAE runs | 1.296 | 1.359 |
| Wan2.1 VAE decode on the device, readback, uint8 frames | Wan2.1 VAE runs | 0.551 | 0.554 |

Served smoke tests (one request each):

| run | `/reset` ms | first `/step` ms (9 frames) | PNG encode ms |
| --- | ---: | ---: | ---: |
| `accurate`, lighttae | 1568 | 1419 | 208 |
| `fast`, wan | 1563 | 1457 | 249 |

Sources: `speed/bench_{fast,accurate}_{lighttae,wan}.json`; `served/smoke.tt.*.json` in the v0.1.0 tag.

## Reading the table

- Fast is about 5 % faster than accurate in the DiT. Its bfloat8_b HiFi2 weight matmuls shorten only the matmuls,
  and much of a block's time is attention, elementwise ops, layout moves and slices.
- The served first step (`POST /step` after `/reset`, 9 frames) includes the decoder's first call. `/reset` covers
  the host Wan2.1 encode of the start frame and the cache setup.

## Precision profiles

`accurate` is the default of the Python API, the server and the card. `fast` runs the DiT weight matmuls in
bfloat8_b at HiFi2. Per-module settings are in `code/tt_cosmos_dreams/tt/` and the card (`tt-model.yaml`).
