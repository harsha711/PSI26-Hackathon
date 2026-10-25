"""Leakage guardrails: make "never train or tune on test data" enforced by code, not by memory.

What it enforces
  1. FROZEN SPLIT    split.json is hashed into split.lock the first time crops are made.
                     Any later edit to split.json aborts every script until someone deliberately
                     deletes split.lock (and says so in the write-up).
  2. NO DUPLICATES   Source files are fingerprinted; the same file under two names (e.g. _tutorial
                     == callus_9) can't end up in two different splits.
  3. CLEAN TRAINING  train.py refuses any crop whose sample is in val/test (or in a held-out organ),
                     any folder named val/test, any synthetic set calibrated on held-out samples,
                     and any train crop that looks like a near-copy of a held-out crop.
  4. TEST IS SEALED  run_cellpose.py / evaluate.py / compare.py refuse test data unless --final is
                     given; every test access is appended to logs/test_access.log (report the count).

split.json schema:
  {"train": [...], "val": [...], "test": [...],
   "test_organs": ["leaf"]}        # optional: every sample of these organs is test, now and later
"""
from __future__ import annotations

import csv
import getpass
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

HELDOUT = ("val", "test")
LOCK_NAME = "split.lock"


class LeakageError(RuntimeError):
    pass


# ------------------------------------------------------------------ split + lock
def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(split_path: str | Path) -> None:
    """Create split.lock next to split.json (first time only); verify it every time after."""
    split_path = Path(split_path)
    lock = split_path.with_name(LOCK_NAME)
    h = _sha(split_path)
    if not lock.exists():
        lock.write_text(json.dumps({"sha256": h, "frozen_at": time.strftime("%Y-%m-%d %H:%M"),
                                    "by": getpass.getuser()}, indent=2))
        print(f"[guard] split frozen -> {lock}")
        return
    if json.loads(lock.read_text())["sha256"] != h:
        raise LeakageError(
            f"{split_path} changed after it was frozen. Re-splitting after seeing results is how test "
            f"data leaks. If this is truly intended, delete {lock} on purpose and record why.")


class Split:
    def __init__(self, split_path: str | Path):
        self.path = Path(split_path)
        if not self.path.exists():
            raise LeakageError(f"no split file at {self.path}")
        freeze(self.path)
        d = json.loads(self.path.read_text())
        self.test_organs = set(d.get("test_organs", []))
        self.of: dict[str, str] = {}
        for part in ("train", "val", "test"):
            for s in d.get(part, []):
                if s in self.of:
                    raise LeakageError(f"sample {s} is listed in both {self.of[s]} and {part}")
                self.of[s] = part
        for s, part in self.of.items():
            if organ_of(s) in self.test_organs and part != "test":
                raise LeakageError(f"{s} is in '{part}' but its organ is a test_organ")

    def split_of(self, sample: str) -> str | None:
        if organ_of(sample) in self.test_organs:
            return "test"
        return self.of.get(sample)

    def is_heldout(self, sample: str) -> bool:
        return self.split_of(sample) in HELDOUT

    def heldout_samples(self) -> set[str]:
        return {s for s, p in self.of.items() if p in HELDOUT}


def find_split(start: str | Path) -> Path:
    """Look for split.json in start, its parents, then the CWD (so scripts work from any folder)."""
    p = Path(start).resolve()
    for d in [p, *p.parents, Path.cwd()]:
        if (d / "split.json").exists():
            return d / "split.json"
    raise LeakageError("split.json not found - create and freeze the split before anything else")


def organ_of(sample: str) -> str:
    return re.sub(r"_\d+$", "", sample)


def sample_of_crop(filename: str) -> str:
    """callus_3_y0_x3072_img.tif -> callus_3"""
    stem = re.sub(r"(_img)?(_masks|_pred)?\.tiff?$", "", Path(filename).name)
    return stem.rsplit("_y", 1)[0]


# ------------------------------------------------------------------ fingerprints
def fingerprint(path: str | Path, chunk: int = 1 << 20) -> str:
    """Fast content fingerprint of a (possibly huge) file: size + first/middle/last MB."""
    path = Path(path)
    n = path.stat().st_size
    h = hashlib.sha256(str(n).encode())
    with open(path, "rb") as f:
        for off in (0, max(0, n // 2 - chunk // 2), max(0, n - chunk)):
            f.seek(off)
            h.update(f.read(chunk))
    return h.hexdigest()[:24]


def check_fingerprints(fp_by_split: dict[str, dict[str, list[str]]]) -> None:
    seen: dict[str, tuple[str, str]] = {}
    for part, samples in fp_by_split.items():
        for sample, fps in samples.items():
            for fp in fps:
                if fp in seen and seen[fp][0] != part:
                    o_part, o_sample = seen[fp]
                    raise LeakageError(f"identical source file in {o_part}:{o_sample} and {part}:{sample} "
                                       f"(duplicate data across splits)")
                seen.setdefault(fp, (part, sample))


# ------------------------------------------------------------------ training-side checks
def _thumb(img: np.ndarray, n: int = 32) -> np.ndarray:
    x = img.astype(np.float32)
    x = x.mean(0) if x.ndim == 3 else x
    h, w = (x.shape[0] // n) * n, (x.shape[1] // n) * n
    t = x[:h, :w].reshape(n, h // n, n, w // n).mean((1, 3)).ravel()
    return (t - t.mean()) / (t.std() + 1e-6)


def check_training_sources(train_folders, split: Split, heldout_crop_dirs=(), near_dup_corr: float = 0.98,
                           allow_heldout_organ_meshes: bool = False) -> list[str]:
    """Raise LeakageError if any training input touches val/test. Returns human-readable notes."""
    import tifffile

    notes = []
    held_thumbs = []
    for d in heldout_crop_dirs:
        for f in sorted(Path(d).glob("*_img.tif")):
            held_thumbs.append((f.name, _thumb(tifffile.imread(f))))

    for folder in map(Path, train_folders):
        parts = {p.lower() for p in folder.resolve().parts[-2:]}   # the folder and its parent only
        if parts & set(HELDOUT):
            raise LeakageError(f"training folder {folder} is (inside) a val/test folder")

        synth_meta = folder / "synth_manifest.json"
        if synth_meta.exists():
            meta = json.loads(synth_meta.read_text())
            bad = [s for s in meta.get("calibration_samples", []) if split.is_heldout(s)]
            if bad:
                raise LeakageError(f"{folder}: renderer was calibrated on held-out samples {bad}")
            if meta.get("calibration_samples") is None:
                raise LeakageError(f"{folder}/synth_manifest.json must list calibration_samples (use [] if none)")
            mesh_organs = {organ_of(Path(m).stem.split("_tip")[0]) for m in meta.get("mesh_sources", [])}
            risky = mesh_organs & split.test_organs
            if risky and not allow_heldout_organ_meshes:
                raise LeakageError(
                    f"{folder}: synthetic masks come from meshes of test organ(s) {sorted(risky)}. If a mesh was "
                    f"built from the SAME specimen as a test image, its slices reproduce test cells. Confirm with "
                    f"the organizers, then pass --allow-heldout-organ-meshes and report it.")
            if risky:
                notes.append(f"{folder}: uses meshes of test organ(s) {sorted(risky)} (explicitly allowed)")
        else:
            for f in sorted(folder.glob("*_img.tif")):
                s = sample_of_crop(f.name)
                if split.split_of(s) is None:
                    raise LeakageError(f"{f.name}: sample '{s}' is not in split.json - add it to a split first")
                if split.is_heldout(s):
                    raise LeakageError(f"{f.name}: sample '{s}' is in {split.split_of(s)} - never train on it")

        if held_thumbs:
            for f in sorted(folder.glob("*_img.tif")):
                t = _thumb(tifffile.imread(f))
                for name, h in held_thumbs:
                    if t.shape == h.shape and float(np.dot(t, h) / len(t)) > near_dup_corr:
                        raise LeakageError(f"train crop {f.name} is a near-copy of held-out crop {name}")
    return notes


# ------------------------------------------------------------------ test-side gate
def heldout_kind(crop_dir: str | Path, split: Split) -> str:
    """'test', 'val', or 'train' for a crops folder (by folder name AND by the samples inside)."""
    crop_dir = Path(crop_dir)
    kinds = {split.split_of(sample_of_crop(f.name)) for f in crop_dir.glob("*_img*.tif")}
    if "test" in kinds or crop_dir.name.lower() == "test":
        return "test"
    if "val" in kinds or crop_dir.name.lower() == "val":
        return "val"
    return "train"


def gate_test_access(crop_dir, split: Split, final: bool, what: str, log_dir: str | Path = "logs") -> None:
    if heldout_kind(crop_dir, split) != "test":
        return
    log = Path(log_dir) / "test_access.log"
    n_before = sum(1 for _ in open(log)) if log.exists() else 0
    if not final:
        raise LeakageError(
            f"{crop_dir} contains TEST data. Tune on val; touch test only for the final run, with --final. "
            f"(test has been accessed {n_before} time(s) so far)")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", newline="") as fh:
        csv.writer(fh).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), getpass.getuser(),
                                 os.environ.get("SLURM_JOB_ID", "-"), what])
    print(f"[guard] TEST access #{n_before + 1} logged in {log}. Report this count in the write-up.")
