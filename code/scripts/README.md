# Scripts

| script | runs on | what it does |
| --- | --- | --- |
| `make_goldens.py` | CPU, official code | one rollout of the official Cosmos-H-Dreams code in fp32: per-stage goldens and a manifest |
| `check_reference.py` | CPU | the fp32 reference (`tt_cosmos_dreams.reference`) against those goldens, call by call |
| `check_encoder.py` | CPU | the host Wan2.1 encode against the official encode |
| `vae_decoder_run.py` | p150 or CPU | streaming decode (`--decoder wan` or `lighttae`) of the golden latents against the official decode |
| `decoder_gap.py` | CPU | the official lighttae frames against the official Wan2.1 frames of the same latents |
| `dit_device_run.py` | p150 | the DiT: each block alone (`--stage blocks`) or whole forwards with the device K/V cache (`--stage forward`) |
| `rollout_device_run.py` | p150 | closed rollout with the sampler, both decoders, against the official rollout; FPS |
| `bench.py` | p150 | warm speed through the Python API |
| `profile_summary.py` | any | worst value per stage of run reports against the frozen gates |
| `make_sample_refs.py` | CPU | writes the shipped sample and its fp32 reference from the goldens |
| `make_demo.py` | p150 or CPU | renders a frame strip of a rollout into `media/` |
| `fetch_samples.sh` | any | fetches the upstream example frame and trajectory |
| `container_smoke.sh` | amd64 + Docker + p150 | serves the built container and runs the smoke test |

Every `--perturb` option adds relative Gaussian noise to the weights: the negative control the gates must reject.
