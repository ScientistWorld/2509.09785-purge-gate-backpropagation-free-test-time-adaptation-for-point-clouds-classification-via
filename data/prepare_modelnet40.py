"""Extracts the public inputs this gym needs from the downloaded archives (stdlib only).

Used by scripts/download.sh. Two archives are read:

* ``modelnet40_ply_hdf5_2048.zip`` (ModelNet40, 2048 points per shape): only the
  **training** split (source domain) is extracted, as the original HDF5 files, into
  ``data/downloads/modelnet40_ply_hdf5_2048/``. The test-split files are not extracted.
* ``modelnet40_c.zip`` (ModelNet40-C, Sun et al. 2022): the clean test clouds
  (``data_original.npy``) and the 15 corruptions at severity 5 are copied byte-for-byte
  into ``data/downloads/modelnet40_c/<name>.npy``. The archive's ``label.npy`` (the
  target labels) is **not** extracted: labels of the target shapes are held by the
  evaluators only.

Every extracted file is checked against a pinned SHA-256 so that a fresh clone gets
exactly the bytes the stored scores were computed on.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOWNLOADS = ROOT / "downloads"

# Target sets: name in this gym -> member name inside modelnet40_c.zip (severity 5, as in the paper).
CORRUPTIONS_SEV5 = {
    "uniform": "data_uniform_5.npy",
    "gaussian": "data_gaussian_5.npy",
    "background": "data_background_5.npy",
    "impulse": "data_impulse_5.npy",
    "upsampling": "data_upsampling_5.npy",
    "distortion_rbf": "data_distortion_rbf_5.npy",
    "distortion_rbf_inv": "data_distortion_rbf_inv_5.npy",
    "density": "data_density_5.npy",
    "density_inc": "data_density_inc_5.npy",
    "shear": "data_shear_5.npy",
    "rotation": "data_rotation_5.npy",
    "cutout": "data_cutout_5.npy",
    "distortion": "data_distortion_5.npy",
    "occlusion": "data_occlusion_5.npy",
    "lidar": "data_lidar_5.npy",
}
TARGET_FILES = {"clean": "data_original.npy", **CORRUPTIONS_SEV5}

TRAIN_H5 = [f"ply_data_train{i}.h5" for i in range(5)]
TRAIN_EXTRA = ["shape_names.txt", "train_files.txt"]

ARCHIVE_SHA256 = {
    "modelnet40_c.zip": "ee8dbb0345ced72e6ae4bdf3589a50942b46cd92b441909adf800fc046ebb00c",
    "modelnet40_ply_hdf5_2048.zip": "f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7",
}
CHECKPOINT_SHA256 = "419abf46db32a6792d7e884638ff7819f681a122f291559b31e0237d5570ab2d"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_member(zf: zipfile.ZipFile, member: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with zf.open(member) as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 22)
    tmp.replace(dest)


def check_archive(path: Path) -> None:
    want = ARCHIVE_SHA256[path.name]
    got = sha256_file(path)
    if got != want:
        raise SystemExit(f"{path}: sha256 {got} != pinned {want}")


def extract_train(archive: Path) -> None:
    check_archive(archive)
    out = DOWNLOADS / "modelnet40_ply_hdf5_2048"
    with zipfile.ZipFile(archive) as zf:
        for name in TRAIN_H5 + TRAIN_EXTRA:
            _copy_member(zf, f"modelnet40_ply_hdf5_2048/{name}", out / name)
    print(f"extracted ModelNet40 training split -> {out}")


def extract_targets(archive: Path) -> None:
    check_archive(archive)
    out = DOWNLOADS / "modelnet40_c"
    with zipfile.ZipFile(archive) as zf:
        for name, member in TARGET_FILES.items():
            _copy_member(zf, f"modelnet40_c/{member}", out / f"{name}.npy")
    print(f"extracted ModelNet40-C severity-5 inputs (no labels) -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["extract-train", "extract-targets", "sha256"])
    parser.add_argument("archive", nargs="?")
    args = parser.parse_args()
    if args.command == "extract-train":
        extract_train(Path(args.archive))
    elif args.command == "extract-targets":
        extract_targets(Path(args.archive))
    else:
        for path in sorted((DOWNLOADS / "modelnet40_c").glob("*.npy")):
            print(path.stem, sha256_file(path))
        ckpt = DOWNLOADS / "point_mae" / "modelnet_1k.pth"
        if ckpt.exists():
            print("checkpoint", sha256_file(ckpt))


if __name__ == "__main__":
    sys.exit(main())
