#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fetch the upstream example inputs (Apache-2.0, isaac-for-healthcare/Cosmos-H-Dreams at a pinned commit) into DIR:
# the full-size example frame and the 168-step action trajectory the shipped sample comes from.
#   bash code/scripts/fetch_samples.sh [DIR]
set -euo pipefail
DIR="${1:-data/samples}"
REV=dabb62f95c1b453d7a257a86ae222e9946a9b5e1
BASE="https://raw.githubusercontent.com/isaac-for-healthcare/Cosmos-H-Dreams/$REV/assets/example_data/offline"
mkdir -p "$DIR"
for f in episode_001866_frame0.png trajectory.npy suturebot_inference_manifest.json; do
  curl -fsSL "$BASE/$f" -o "$DIR/$f"
done
ls -l "$DIR"
