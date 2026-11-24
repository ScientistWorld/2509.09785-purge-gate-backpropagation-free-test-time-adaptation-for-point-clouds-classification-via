"""Extracts the public inputs this gym needs from the downloaded archives (stdlib only).

Used by scripts/download.sh. Two archives are read:

* ``modelnet40_ply_hdf5_2048.zip`` (ModelNet40, 2048 points per shape): only the
  **training** split (source domain) is extracted, as the original HDF5 files, into
  ``data/downloads/modelnet40_ply_hdf5_2048/``. The test-split files are not extracted.
* ``modelnet40_c.zip`` (ModelNet40-C, Sun et al. 2022): the clean test clouds
  (``data_original.npy``) and the 15 corruptions at severity 5. The 2468 shapes are split in
  two halves (``data/modelnet40_c_split.json``):

  - **dev half** (1234 shapes): written in plain form to
    ``data/downloads/modelnet40_c/<name>.npy`` (rows in increasing shape index). This is the
    target data a method author can look at; ``scripts/evaluate_train.sh`` scores on it.
  - **hidden half** (the other 1234 shapes): written **encrypted** to
    ``data/downloads/modelnet40_c_hidden/`` with a fresh random session key that is itself
    encrypted with the hidden-test evaluator's public key. Only ``eval/test/`` holds the
    private key, so the hidden-test inputs (and their clean versions) are never readable on
    disk; the hidden test decrypts them in memory and hands them to methods as a stream.

  The archive's ``label.npy`` (the target labels) is **not** extracted: labels of the target
  shapes are held by the evaluators only.

Every archive and every extracted member is checked against a pinned SHA-256.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import secrets
import shutil
import struct
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOWNLOADS = ROOT / "downloads"
SPLIT_FILE = ROOT / "modelnet40_c_split.json"
DEV_DIR = DOWNLOADS / "modelnet40_c"
HIDDEN_DIR = DOWNLOADS / "modelnet40_c_hidden"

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

# SHA-256 of the archive members (all 2468 shapes), as published in modelnet40_c.zip.
MEMBER_SHA256 = {
    "clean": "8aa5000d74a7ee7c3f827d9e80a1b325a12544a01b23aa2c76f990c0109a260c",
    "uniform": "2cfbe01e02ae6745503eddf548db8f362656e92ec7efc6636281468547c73572",
    "gaussian": "bf762a8f441a4234d0ca3e91da1f5101440acb7e5902c4854300041103f7171c",
    "impulse": "2174438eec71c4d98ebf23b48c5571805e280411a2a3a0ff51ee377462d50cfb",
    "upsampling": "4984bfac96c7b559727fd0d967d115855eab30a315c3c3b2608cc43878fd782e",
    "background": "db05e75cffb4440323a064df9e23ebd526584daf027f9ad02e391a36b051a616",
    "occlusion": "5f37e9de373402007214fcb9fc90e00db4783f9801d0620f21bbeee6328cda2c",
    "lidar": "99ccaf1d62b5b308dd34d4fc1b09013cba8b73e9d1c8f0df1e94cfb812b9e91a",
    "density_inc": "719fd79232fb6c6a72e83d4f5f219d499b253b2caadc55bd128110bb299ee86b",
    "density": "bdde461b92427a0eaafc125eb93c8af89d979c0141d6ca5ae8e2bd61d6be65ba",
    "cutout": "b3ffb68ec412f54c89e02b5c128b3590eeaf16dd4ff08cc89f7039247a6c9c4b",
    "rotation": "b75c5c8c0cb0ed57038d4677750a5e4fdad3aaf82de96357f33fe7c3a3bc4958",
    "shear": "78df0043e5cea431d10c817ac6a13e85e6e246fc64765e32546ecdd1d6614069",
    "distortion": "43b5849e878ba73bbda781491b689db3af5cd958dc8d57c2fd6b4460a584e19e",
    "distortion_rbf": "9cbcca3ee41e0f10e77b36aaa9b7021095aae860e81688009cbd8bab0055b596",
    "distortion_rbf_inv": "604c6acaacc4111dcef1cc22dee936c938e00cfafff9c7bb569d4b78a2439cce",
}

TRAIN_H5 = [f"ply_data_train{i}.h5" for i in range(5)]
TRAIN_EXTRA = ["shape_names.txt", "train_files.txt"]

ARCHIVE_SHA256 = {
    "modelnet40_c.zip": "ee8dbb0345ced72e6ae4bdf3589a50942b46cd92b441909adf800fc046ebb00c",
    "modelnet40_ply_hdf5_2048.zip": "f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7",
}
CHECKPOINT_SHA256 = "419abf46db32a6792d7e884638ff7819f681a122f291559b31e0237d5570ab2d"

# Hidden-test evaluator's RSA public key (the private key lives in eval/test/ only).
HIDDEN_PUBLIC_KEY_N = int(
    "c42965546bb9c8acee8f6b8b4b9f417af286a308f0becefa7e58325ed2d79ae6857b283a0e47a3f6a3c68696d2833a9a"
    "a26964ba82920e65b1ce836feed0827fc51c65a2aeb1f9a9fcf7e554dfe910b828d0d3c0fac66272efa2b2fc42ece745"
    "492144872636260536ace86819b672769dd3e2ff80663d1af421a263ecf79e82e193d954540d56cf7eee7fdf4d84b4f3"
    "f11b936b4b15940af42354b69d9cb56d31cccb53fde51d037f405f6bbf71589351fa57fd39fff59230a2721e63b740d1"
    "a22e813fe95c7d49d5263bcd292dcf73ebeb5286f53b969437fbbf9a1ba20cf9875070c64e6ec5a2097d9a9e74bc1400"
    "77aa9c8030208abc5091259c043568cd",
    16,
)
HIDDEN_PUBLIC_KEY_E = 65537
KEYSTREAM_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def keystream_xor(data: bytes, session_key: bytes, name: str) -> bytes:
    """XOR with a SHAKE-256 keystream (counter mode); the same call decrypts."""
    out = bytearray()
    for k, start in enumerate(range(0, len(data), KEYSTREAM_CHUNK)):
        block = data[start : start + KEYSTREAM_CHUNK]
        ks = hashlib.shake_256(session_key + name.encode() + k.to_bytes(8, "little")).digest(len(block))
        out += (int.from_bytes(block, "little") ^ int.from_bytes(ks, "little")).to_bytes(len(block), "little")
    return bytes(out)


def parse_npy(raw: bytes) -> tuple[tuple, int]:
    """Returns (shape, data offset) of a little-endian float32 C-order .npy blob."""
    if raw[:6] != b"\x93NUMPY":
        raise SystemExit("not an .npy file")
    major = raw[6]
    if major == 1:
        hlen, start = struct.unpack("<H", raw[8:10])[0], 10
    else:
        hlen, start = struct.unpack("<I", raw[8:12])[0], 12
    header = ast.literal_eval(raw[start : start + hlen].decode("latin1"))
    if header["descr"] != "<f4" or header["fortran_order"]:
        raise SystemExit(f"unexpected npy header {header}")
    return tuple(header["shape"]), start + hlen


def npy_header(shape: tuple) -> bytes:
    """numpy format 1.0 header for a little-endian float32 C-order array."""
    text = "{'descr': '<f4', 'fortran_order': False, 'shape': %s, }" % (repr(tuple(shape)),)
    pad = 64 - (10 + len(text) + 1) % 64
    text = text + " " * (pad % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text.encode("latin1")


def _copy_member(zf: zipfile.ZipFile, member: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with zf.open(member) as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 22)
    tmp.replace(dest)


def _write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(path)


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
    split = json.loads(SPLIT_FILE.read_text())
    n_total = int(split["num_shapes"])
    dev = sorted(int(i) for i in split["dev_indices"])
    dev_set = set(dev)
    hidden = [i for i in range(n_total) if i not in dev_set]
    session_key = secrets.token_bytes(32)
    manifest = {
        "about": "Hidden-test half of ModelNet40-C (rows not in data/modelnet40_c_split.json:dev_indices), "
                 "encrypted; only the hidden-test evaluator can read it.",
        "num_rows": len(hidden),
        "encrypted_session_key": hex(pow(int.from_bytes(session_key, "big"), HIDDEN_PUBLIC_KEY_E, HIDDEN_PUBLIC_KEY_N)),
        "domains": {},
    }
    with zipfile.ZipFile(archive) as zf:
        for name, member in TARGET_FILES.items():
            raw = zf.read(f"modelnet40_c/{member}")
            if hashlib.sha256(raw).hexdigest() != MEMBER_SHA256[name]:
                raise SystemExit(f"{member}: sha256 does not match the pinned value")
            shape, offset = parse_npy(raw)
            if shape[0] != n_total or len(shape) != 3 or shape[2] != 3:
                raise SystemExit(f"{member}: unexpected shape {shape}")
            row = shape[1] * shape[2] * 4
            rows = lambda idx: b"".join(raw[offset + i * row : offset + (i + 1) * row] for i in idx)  # noqa: E731
            _write(DEV_DIR / f"{name}.npy", npy_header((len(dev), shape[1], 3)) + rows(dev))
            _write(HIDDEN_DIR / f"{name}.bin", keystream_xor(rows(hidden), session_key, name))
            manifest["domains"][name] = {"shape": [len(hidden), shape[1], 3], "dtype": "<f4"}
            del raw
    _write(HIDDEN_DIR / "manifest.json", json.dumps(manifest, indent=1).encode())
    print(f"extracted ModelNet40-C severity-5 inputs (no labels): dev half -> {DEV_DIR}, "
          f"hidden half (encrypted) -> {HIDDEN_DIR}")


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
        for path in sorted(DEV_DIR.glob("*.npy")):
            print(path.stem, sha256_file(path))
        ckpt = DOWNLOADS / "point_mae" / "modelnet_1k.pth"
        if ckpt.exists():
            print("checkpoint", sha256_file(ckpt))


if __name__ == "__main__":
    sys.exit(main())
