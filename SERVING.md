# Serving

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs and the goldens are not in this release (the
> shipped `*.reference.json` holds only the sample inputs); accuracy check v2 results are in `docs/ACCURACY.md`.
> Commands below that compare with those files (the smoke test's reference check, the device accuracy tests) need them.


## Host run

```bash
pip install -e '.[server]'                      # plus tt-metal v0.81.0-rc1 (18b718f8) with ttnn for the tt backend
export COSMOS_DREAMS_BACKEND=tt COSMOS_DREAMS_PROFILE=accurate COSMOS_DREAMS_DECODER=lighttae
python -m uvicorn tt_cosmos_dreams.server.app:app --port 20000
python -m tt_cosmos_dreams.server.smoke_test --url http://localhost:20000 --expect-backend tt
```

In this release the last command ends with a `KeyError`: it sends `/reset` and one `/step`, then finds no fp32 output
frames to compare with. `code/scripts/container_smoke.sh` (below) runs the same test, so it cannot pass either.

`COSMOS_DREAMS_BACKEND=cpu_fp32` serves the fp32 reference on the CPU (no device; one AR step takes minutes).

## Container

```bash
tt-model package --container tt-model.yaml --out out
bash code/scripts/container_smoke.sh out/cosmos-h-dreams-p150 20000 --profile accurate
```

## HTTP contract

| route | request | response |
| --- | --- | --- |
| `GET /health` | | `{"status": "ok"}`, 503 while loading |
| `GET /info` | | `model`, `backend`, `profile`, `decoder`, `revision`, `ar_step`, `actions_needed` |
| `POST /reset` | `{"image": <base64 PNG or JPEG>, "seed": 1}` | `frame` (base64 PNG, 512 x 288), `actions_needed`, `timing_ms` |
| `POST /step` | `{"actions": [[<=44 floats] x actions_needed]}` | `frames` (base64 PNGs: 9 on the first step, the conditional frame first, then 12), `ar_step`, `actions_needed`, `timing_ms` |

One rollout at a time; `/reset` starts a new one. `/step` before `/reset` is 409; a wrong action count is 400.

## Environment

| variable | meaning | default |
| --- | --- | --- |
| `COSMOS_DREAMS_BACKEND` | `tt` or `cpu_fp32` | `tt` |
| `COSMOS_DREAMS_PROFILE` | `accurate` or `fast` | `accurate` |
| `COSMOS_DREAMS_DECODER` | `lighttae` or `wan` | `lighttae` |
| `COSMOS_DREAMS_WEIGHTS_DIR` | local weights instead of the Hub download | unset |
| `TT_MESH_SHAPE` | `1x1` only | `1x1` |
