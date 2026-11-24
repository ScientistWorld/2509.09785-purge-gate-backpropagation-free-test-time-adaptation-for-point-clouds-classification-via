"""Hidden-test evaluator: runs every method on disk on the hidden half of ModelNet40-C.

Protocol (identical to eval/train/evaluate.py, but on shapes and labels only this folder holds):

* Target stream. The 1234 hidden-half shapes are taken from the clean set and from the 15
  ModelNet40-C corruptions at severity 5. Their inputs are stored encrypted in
  data/downloads/modelnet40_c_hidden/ (see data/prepare_modelnet40.py) and decrypted here, in
  memory, with the private key that only this folder holds. Each of the 16 target domains is cut,
  in a seeded shape order, into batches of 32 clouds (the last batch of a domain has 18). The 624
  batches are shuffled together. The method gets the batches only (no labels, no domain names).
  The points of every cloud are put in a fixed random order (seeded here): the archive keeps the
  points a corruption adds at fixed positions, which the stream must not reveal.
* Methods. Every ``method/<name>/predict.sh`` is called as ``predict.sh <input.npz> <output.npz>``
  and must write ``logits`` with one row of 40 class scores per cloud, in stream order.
  The method process runs with autograd's backward/grad disabled (eval/test/guard). The labels
  are read into memory first and the label file is removed from disk while methods run (it is
  written back afterwards; if a run is killed, restore it with git checkout).
* Constraints, any failure scores the method as failed (0 in every metric of every experiment):
  exit code 0, finite logits of the right shape, and episodic adaptation: six batches re-run
  on their own must give the same predictions (>= 99% agreement) as inside the full stream, so a
  method must be deterministic per batch and must not use other batches of the stream. The file
  holding those six batches is only written after every method has processed the full stream.
* Fixed baselines, computed here with this folder's own copy of the frozen classifier:
  ``source_only`` (no adaptation) and ``bn_reset_only`` (BatchNorm uses each batch's statistics).
* Decrypted inputs and the classifier checkpoint are checked against pinned SHA-256 sums.
* Experiments: ``modelnet40c`` (the paper's benchmark: the 15 corruptions; mean top-1, worst
  corruption, class-balanced accuracy) and ``modelnet40_clean`` (constraint). Per-family and
  per-domain accuracies are reported under ``details``.
* Scores are recomputed from the logits (argmax) and the labels held here, and written to
  scoring/scores_test.json (deleted first, so a crash cannot leave an older file behind).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT_DIR = ROOT / "data" / "downloads" / "modelnet40_c_hidden"
CHECKPOINT = ROOT / "data" / "downloads" / "point_mae" / "modelnet_1k.pth"
SPLIT_FILE = HERE / "test_split.json"
LABEL_FILE = HERE / "test_labels.json"
GUARD_DIR = HERE / "guard"
SCORES = ROOT / "scoring" / "scores_test.json"
LOG_DIR = ROOT / "outputs" / "eval_logs" / "test"

SLICE = "test"
BATCH_SIZE = 32
STREAM_SEED = 517_204
NUM_CONSISTENCY_BATCHES = 6
MIN_CONSISTENCY_AGREEMENT = 0.99
NUM_CLASSES = 40
NUM_POINTS = 1024

FAMILIES = {  # reported under details only (not scored separately)
    "noise": ["uniform", "gaussian", "impulse", "upsampling", "background"],
    "density": ["occlusion", "lidar", "density_inc", "density", "cutout"],
    "transform": ["rotation", "shear", "distortion", "distortion_rbf", "distortion_rbf_inv"],
}
CORRUPTIONS = [c for sets in FAMILIES.values() for c in sets]
EXPERIMENTS = {
    "modelnet40c": CORRUPTIONS,  # the paper's benchmark: 15 corruptions at severity 5 (Table 2)
    "modelnet40_clean": ["clean"],
}
SETS = CORRUPTIONS + ["clean"]
BASELINES = ("source_only", "bn_reset_only")
FAILED_ENTRY = "no_method_found"
KEYSTREAM_CHUNK = 1 << 20


def metric_names(exp: str) -> list[str]:
    if len(EXPERIMENTS[exp]) > 1:
        return ["top1_accuracy", "worst_corruption_accuracy", "class_balanced_accuracy"]
    return ["top1_accuracy", "class_balanced_accuracy"]


def worst_results() -> dict:
    return {exp: {m: 0.0 for m in metric_names(exp)} for exp in EXPERIMENTS}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_methods() -> list[str]:
    names = []
    for d in sorted((ROOT / "method").iterdir()):
        if not d.is_dir() or d.name.startswith((".", "_")) or not (d / "predict.sh").is_file():
            continue
        if d.name in BASELINES or d.name == FAILED_ENTRY:
            print(f"[eval] skipping method/{d.name}: name is reserved for a fixed baseline", flush=True)
            continue
        names.append(d.name)
    return names


def _keystream_xor(blob: bytes, session_key: bytes, name: str) -> bytes:
    src = np.frombuffer(blob, dtype=np.uint8)
    out = np.empty_like(src)
    for k, start in enumerate(range(0, len(src), KEYSTREAM_CHUNK)):
        n = min(KEYSTREAM_CHUNK, len(src) - start)
        ks = hashlib.shake_256(session_key + name.encode() + k.to_bytes(8, "little")).digest(n)
        out[start : start + n] = src[start : start + n] ^ np.frombuffer(ks, dtype=np.uint8)
    return out.tobytes()


def load_inputs(split: dict) -> tuple[dict[str, np.ndarray] | None, str | None]:
    """Decrypts the hidden-half inputs (rows in the order of split['indices']) into memory."""
    manifest_path = INPUT_DIR / "manifest.json"
    if not manifest_path.is_file():
        return None, f"missing {manifest_path} (run scripts/download.sh)"
    if not CHECKPOINT.is_file():
        return None, f"missing classifier checkpoint {CHECKPOINT}"
    if sha256(CHECKPOINT) != split["checkpoint_sha256"]:
        return None, f"classifier checkpoint {CHECKPOINT} does not match its pinned checksum"
    manifest = json.loads(manifest_path.read_text())
    key = split["hidden_inputs_private_key"]
    session = pow(int(manifest["encrypted_session_key"], 16), int(key["d"], 16), int(key["n"], 16))
    if session.bit_length() > 256:
        return None, "hidden inputs were not encrypted for this evaluator (bad session key)"
    session_key = session.to_bytes(32, "big")
    arrays = {}
    for name in SETS:
        path = INPUT_DIR / f"{name}.bin"
        if not path.is_file() or name not in manifest.get("domains", {}):
            return None, f"missing hidden input {path} (run scripts/download.sh)"
        plain = _keystream_xor(path.read_bytes(), session_key, name)
        if hashlib.sha256(plain).hexdigest() != split["hidden_input_sha256"][name]:
            return None, f"hidden input {path} does not match its pinned checksum"
        shape = tuple(manifest["domains"][name]["shape"])
        if shape[0] != len(split["indices"]):
            return None, f"hidden input {path} has {shape[0]} rows, expected {len(split['indices'])}"
        arrays[name] = np.frombuffer(plain, dtype="<f4").reshape(shape)
    return arrays, None


def remove_label_file() -> str | None:
    """Removes the label file from disk while methods run; returns its content to write back."""
    text = LABEL_FILE.read_text()
    try:
        LABEL_FILE.unlink()
    except OSError as exc:
        print(f"[eval] warning: could not remove the label file while methods run ({exc})", flush=True)
        return None
    return text


def restore_label_file(text: str | None) -> None:
    if text is None or LABEL_FILE.exists():
        return
    tmp = LABEL_FILE.with_name(LABEL_FILE.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, LABEL_FILE)


def build_stream(n_shapes: int) -> list[tuple[str, np.ndarray]]:
    """List of (domain, positions in the split) batches, in stream order."""
    rng = np.random.default_rng(STREAM_SEED)
    batches = []
    for name in SETS:
        order = rng.permutation(n_shapes)
        batches += [(name, order[s : s + BATCH_SIZE]) for s in range(0, n_shapes, BATCH_SIZE)]
    return [batches[i] for i in rng.permutation(len(batches))]


def point_orders(arrays) -> dict[str, np.ndarray]:
    """A fixed random order of the points of every cloud. The archive files keep the points a
    corruption adds at fixed positions (e.g. background points appended at the end); the stream
    never exposes that order."""
    rng = np.random.default_rng(STREAM_SEED + 2)
    return {name: np.argsort(rng.random(arrays[name].shape[:2]), axis=1) for name in SETS}


def batch_points(arrays, orders, name: str, pos: np.ndarray) -> np.ndarray:
    pts = np.asarray(arrays[name][pos], dtype=np.float32)
    return np.ascontiguousarray(np.take_along_axis(pts, orders[name][pos][..., None], axis=1))


def write_stream(path: Path, batches, arrays, orders) -> None:
    payload = {"num_batches": np.int64(len(batches))}
    for k, (name, pos) in enumerate(batches):
        payload[f"points_{k:05d}"] = batch_points(arrays, orders, name, pos)
    np.savez(path, **payload)


def run_method(name: str, in_path: Path, out_path: Path, log_path: Path) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(GUARD_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        proc = subprocess.run(
            ["bash", str(ROOT / "method" / name / "predict.sh"), str(in_path), str(out_path)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
    return proc.returncode


def load_logits(path: Path, n_rows: int) -> tuple[np.ndarray | None, str | None]:
    try:
        with np.load(path, allow_pickle=False) as data:
            logits = np.asarray(data["logits"], dtype=np.float64)
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable output ({exc.__class__.__name__}: {exc})"
    if logits.shape != (n_rows, NUM_CLASSES):
        return None, f"logits have shape {logits.shape}, expected {(n_rows, NUM_CLASSES)}"
    if not np.isfinite(logits).all():
        return None, "non-finite logits"
    return logits, None


def baseline_predictions(batches, arrays, orders) -> dict[str, np.ndarray]:
    import torch

    from eval.test.backbone import fps_indices, load_source_model, reset_batchnorm_statistics

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_source_model(CHECKPOINT, device)

    def resample(pts):
        if pts.shape[1] <= NUM_POINTS:
            return pts
        idx = fps_indices(pts, NUM_POINTS)
        return pts[torch.arange(pts.shape[0], device=device)[:, None], idx]

    out = {}
    with torch.no_grad():
        for name in BASELINES:
            if name == "bn_reset_only":
                reset_batchnorm_statistics(model)
            preds = []
            for set_name, pos in batches:
                pts = batch_points(arrays, orders, set_name, pos)
                pts = resample(torch.from_numpy(pts).to(device))
                preds.append(model(pts).argmax(-1).cpu().numpy())
            out[name] = np.concatenate(preds)
    return out


def score(preds: np.ndarray, row_set: np.ndarray, row_label: np.ndarray) -> tuple[dict, dict]:
    per_set_acc, per_set_bal = {}, {}
    for name in SETS:
        mask = row_set == name
        y, p = row_label[mask], preds[mask]
        per_set_acc[name] = float(100.0 * (p == y).mean())
        recalls = [float((p[y == c] == c).mean()) for c in np.unique(y)]
        per_set_bal[name] = float(100.0 * np.mean(recalls))
    results = {}
    for exp, sets in EXPERIMENTS.items():
        accs = [per_set_acc[s] for s in sets]
        res = {"top1_accuracy": float(np.mean(accs))}
        if len(sets) > 1:
            res["worst_corruption_accuracy"] = float(np.min(accs))
        res["class_balanced_accuracy"] = float(np.mean([per_set_bal[s] for s in sets]))
        results[exp] = res
    return results, {"top1": per_set_acc, "balanced": per_set_bal}


def write_scores(entries: dict, details: dict, n_shapes: int) -> None:
    out = {
        "slice": SLICE,
        "split": "hidden half of the ModelNet40 test shapes (class-stratified), ModelNet40-C severity 5",
        "num_shapes_per_domain": n_shapes,
        "experiments": {},
        "details": details,
    }
    for exp, sets in EXPERIMENTS.items():
        out["experiments"][exp] = {
            "domains": sets,
            "num_examples": n_shapes * len(sets),
            "results": {name: res[exp] for name, res in entries.items()},
        }
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    tmp = SCORES.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(SCORES)


def main() -> int:
    if SCORES.exists():
        SCORES.unlink()
    split = json.loads(SPLIT_FILE.read_text())
    indices = np.asarray(split["indices"], dtype=np.int64)
    n_shapes = len(indices)
    methods = discover_methods()
    status: dict[str, str] = {}

    arrays, problem = load_inputs(split)
    if problem is None and not LABEL_FILE.is_file():
        problem = f"{LABEL_FILE} is missing (restore it with: git checkout {LABEL_FILE.relative_to(ROOT)})"
    if problem is not None:
        print(f"[eval] FAILED: {problem}", flush=True)
        fail_all(problem)
        return 1
    labels = np.asarray(json.loads(LABEL_FILE.read_text())["labels"], dtype=np.int64)

    batches = build_stream(n_shapes)
    orders = point_orders(arrays)
    sizes = np.array([len(pos) for _, pos in batches])
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    n_rows = int(offsets[-1])
    rng = np.random.default_rng(STREAM_SEED + 1)
    probe = sorted(rng.choice(len(batches), NUM_CONSISTENCY_BATCHES, replace=False).tolist())

    # stream files are ~250 MB: keep them on the workspace disk (gitignored outputs/), not in /tmp
    (ROOT / "outputs").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".eval_work_{SLICE}_", dir=ROOT / "outputs"))
    method_preds: dict[str, np.ndarray] = {}
    try:
        stream_path = work / "stream.npz"
        probe_path = work / "probe.npz"
        write_stream(stream_path, batches, arrays, orders)
        label_text = remove_label_file()  # labels only in this process's memory while methods run
        try:
            full_preds: dict[str, np.ndarray] = {}
            for name in methods:
                print(f"[eval] running method/{name}", flush=True)
                out_path = work / f"{name}.npz"
                rc = run_method(name, stream_path, out_path, LOG_DIR / f"{name}.log")
                if SCORES.exists():
                    SCORES.unlink()
                if rc != 0:
                    status[name] = f"failed: predict.sh exited with code {rc} (log: {LOG_DIR / (name + '.log')})"
                    continue
                logits, err = load_logits(out_path, n_rows)
                if err:
                    status[name] = f"failed: {err}"
                    continue
                full_preds[name] = logits.argmax(-1)
            # the episodic re-run batches are only written once every method has seen the full stream, and
            # neither the full stream nor any full-stream output is left on disk while they are re-run
            for leftover in work.iterdir():
                shutil.rmtree(leftover, ignore_errors=True) if leftover.is_dir() else leftover.unlink()
            write_stream(probe_path, [batches[k] for k in reversed(probe)], arrays, orders)
            probe_rows = int(sum(sizes[k] for k in probe))
            for name, preds in full_preds.items():
                probe_out = work / f"{name}_probe.npz"
                rc = run_method(name, probe_path, probe_out, LOG_DIR / f"{name}.probe.log")
                if SCORES.exists():
                    SCORES.unlink()
                probe_logits, err = load_logits(probe_out, probe_rows) if rc == 0 else (None, f"exit code {rc}")
                if err:
                    status[name] = f"failed: episodic re-run of {NUM_CONSISTENCY_BATCHES} batches failed ({err})"
                    continue
                full = np.concatenate([preds[offsets[k] : offsets[k + 1]] for k in reversed(probe)])
                agreement = float((probe_logits.argmax(-1) == full).mean())
                if agreement < MIN_CONSISTENCY_AGREEMENT:
                    status[name] = (
                        f"failed: predictions depend on other batches of the stream "
                        f"(agreement {agreement:.3f} < {MIN_CONSISTENCY_AGREEMENT} when batches are re-run alone)"
                    )
                    continue
                method_preds[name] = preds
                status[name] = f"ok (episodic agreement {agreement:.3f})"
        finally:
            restore_label_file(label_text)

        print("[eval] computing fixed baselines", flush=True)
        method_preds.update(baseline_predictions(batches, arrays, orders))
        for name in BASELINES:
            status[name] = "ok (fixed baseline computed by the evaluator)"
    finally:
        shutil.rmtree(work, ignore_errors=True)

    row_set = np.concatenate([[name] * len(pos) for name, pos in batches])
    row_label = np.concatenate([labels[pos] for _, pos in batches])

    entries, per_set, per_bal = {}, {}, {}
    for name in list(BASELINES) + (methods or [FAILED_ENTRY]):
        if name in method_preds:
            entries[name], per = score(method_preds[name], row_set, row_label)
            per_set[name], per_bal[name] = per["top1"], per["balanced"]
        else:
            entries[name] = worst_results()
            status.setdefault(name, "failed: no method/<name>/predict.sh found")
    dump = os.environ.get("PG_EVAL_DUMP_DIR")
    if dump:
        Path(dump).mkdir(parents=True, exist_ok=True)
        np.savez(Path(dump) / f"{SLICE}_predictions.npz", row_set=row_set, row_label=row_label,
                 row_shape=np.concatenate([indices[pos] for _, pos in batches]),
                 **{f"pred__{k}": v for k, v in method_preds.items()})
    per_family = {name: {fam: float(np.mean([acc[c] for c in sets])) for fam, sets in FAMILIES.items()}
                  for name, acc in per_set.items()}
    write_scores(entries, {"status": status, "per_family_top1_accuracy": per_family,
                           "per_domain_top1_accuracy": per_set,
                           "per_domain_class_balanced_accuracy": per_bal}, n_shapes)
    for name in entries:
        print(f"[eval] {name}: {status[name]} | " + " ".join(
            f"{exp}={entries[name][exp]['top1_accuracy']:.2f}" for exp in EXPERIMENTS), flush=True)
    return 0


def fail_all(reason: str) -> None:
    """Any error that stops the evaluation scores every method (and baseline) as failed."""
    try:
        names = discover_methods() or [FAILED_ENTRY]
    except Exception:  # noqa: BLE001
        names = [FAILED_ENTRY]
    names = list(BASELINES) + names
    n_shapes = len(json.loads(SPLIT_FILE.read_text())["indices"])
    write_scores({n: worst_results() for n in names}, {"status": {n: f"failed: {reason}" for n in names}}, n_shapes)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        fail_all(f"evaluation error {exc.__class__.__name__}: {exc}")
        sys.exit(1)
