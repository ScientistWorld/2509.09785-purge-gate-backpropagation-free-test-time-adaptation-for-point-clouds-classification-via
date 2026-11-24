#!/bin/bash
# Fetches every external artifact this gym needs into data/downloads/ (idempotent).
#   * Point-MAE ModelNet40 classifier (the frozen source model)       ~265 MB
#   * ModelNet40 (HDF5, 2048 pts) - only the training split is kept    ~435 MB download
#   * ModelNet40-C (Sun et al. 2022) - clean + 15 corruptions, sev. 5 ~2.0 GB download, ~470 MB kept:
#       dev half in plain form (data/downloads/modelnet40_c/), hidden-test half encrypted for the
#       hidden-test evaluator (data/downloads/modelnet40_c_hidden/), see data/prepare_modelnet40.py
# Disk after extraction: ~1.1 GB. Target labels are never written to data/: the archives (which
# contain them) are deleted when this script exits, also on failure, and the target shapes' labels
# live in the evaluators only.
set -euo pipefail
cd "$(dirname "$0")/.."
DL=data/downloads
mkdir -p "$DL/point_mae" "$DL/raw"
trap 'rm -rf "$DL/raw"' EXIT

fetch() {  # fetch <url> <dest>
  if [ ! -s "$2" ]; then
    echo "downloading $1"
    curl -fL --retry 5 --retry-delay 10 -o "$2.part" "$1"
    mv "$2.part" "$2"
  fi
}

# 1. Frozen source classifier: Point-MAE fine-tuned on ModelNet40 (1k points).
fetch https://github.com/Pang-Yatian/Point-MAE/releases/download/main/modelnet_1k.pth \
      "$DL/point_mae/modelnet_1k.pth"

# 2. Source-domain data: ModelNet40 training split (HDF5, 2048 points/shape).
if [ ! -s "$DL/modelnet40_ply_hdf5_2048/ply_data_train4.h5" ]; then
  fetch https://huggingface.co/datasets/Msun/modelnet40/resolve/main/modelnet40_ply_hdf5_2048.zip \
        "$DL/raw/modelnet40_ply_hdf5_2048.zip"
  python3 -I data/prepare_modelnet40.py extract-train "$DL/raw/modelnet40_ply_hdf5_2048.zip"
fi

# 3. Target-domain inputs: ModelNet40-C, clean + 15 corruptions at severity 5 (no labels kept).
if [ ! -s "$DL/modelnet40_c/lidar.npy" ] || [ ! -s "$DL/modelnet40_c/clean.npy" ] \
   || [ ! -s "$DL/modelnet40_c_hidden/manifest.json" ]; then
  fetch "https://zenodo.org/records/6017834/files/modelnet40_c.zip?download=1" "$DL/raw/modelnet40_c.zip"
  python3 -I data/prepare_modelnet40.py extract-targets "$DL/raw/modelnet40_c.zip"
fi

echo "data/downloads ready:"
du -sh "$DL"/* 2>/dev/null || true
