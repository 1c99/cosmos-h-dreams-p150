"""Host Wan2.1 encode of the conditional frame (diffusers with the mapped Wan2.1_VAE.pth) against the official
encode golden (vae_encode.pt).

  PYTHONPATH=code python code/scripts/check_encoder.py --ckpt $DATA/ckpt --goldens $DATA/goldens/v1
"""

import argparse
import json
from pathlib import Path

import torch

from tt_cosmos_dreams.metrics import compare
from tt_cosmos_dreams.reference.vae import encode_frame, load_wan21

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=Path, required=True)
ap.add_argument("--goldens", type=Path, required=True)
a = ap.parse_args()
vae = load_wan21(torch.load(a.ckpt / "lightx2v--Autoencoders/Wan2.1_VAE.pth", map_location="cpu", weights_only=False))
cond = torch.load(a.goldens / "inputs.pt", weights_only=False)["cond_pixels"]
frame = cond.reshape(1, 3, *cond.shape[-2:])
print(json.dumps({"cond_shape": list(cond.shape),
                  "encode": compare(encode_frame(vae, frame), torch.load(a.goldens / "vae_encode.pt")["latent"])}))
