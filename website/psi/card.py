"""Candidate cards: one frozen segmentation setup = one `card.json` (see final_candidates/README.md).

A card says which model to run, on which channels, at which scale(s), how passes are merged and which
post-processing is applied. `load(path)` validates strictly (unknown fields or values fail loudly);
`Runner(card).run(polyt, dapi)` returns a full-resolution label mask. Used by hazel/job9.py and segment.py.

Inference modes (scale = downsample factor of the image before Cellpose sees it; 3 = one third of the size):
  single  one pass at `scale`
  merge   our multi-scale merge (cp.merge_scales) of passes at `scales`: each cell is taken from the scale where
          its size is closest to what Cellpose is comfortable with
  twopass team two-pass (harsha:pipeline/merge_passes.py): 3× pass, plus large cells from a 6× pass whose native
          area is ≥ `area_threshold` px²; fine cells mostly (> 50 %) inside a kept large cell are dropped
  ds2ds3  Pratham's merge (pratham:ncpsi_eval/merge.py) of a 2× and a 3× pass with his VAL choice k=2, cover=0.8
  script  the owner's own predictor, run as-is: `python <script> --polyt P.tif [--dapi D.tif] --out M.tif` must write
          a full-resolution label TIFF (0 = background). For pipelines that don't fit the modes above (e.g. a different
          backbone or merge). `pythonpath` lists extra import folders (relative to the card folder), e.g. ["../_deps"].
          Thresholds and post-processing live inside the script, so those card fields don't apply.
`isolation_gap` (optional filter, cp.drop_isolated): remove predicted cells with no other cell within this many
working px at 3× (2 = 6 native px). null = off.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import cp, evaluate as ev, io

STOCK = ("cpsam_v2", "cpsam")
CHANNELS = ("polyt", "both")
ORDERS = ("polyt_dapi", "dapi_polyt")
MODES = ("single", "merge", "twopass", "ds2ds3", "script")
TWOPASS_SCALES = (3, 6)          # harsha: fine 3×, coarse 6× (his frozen protocol)
TWOPASS_COVER = 0.5              # harsha: merge_passes.py default --cover
DS2DS3_SCALES = (2, 3)           # pratham: ds2 (small cells) + ds3 (large cells)
DS2DS3_K, DS2DS3_COVER = 2, 0.8  # pratham: chosen on his VAL (EXPERIMENT_LOG "k 2, cover 0.8")
GAP_SCALE = io.F                 # isolation gap is measured in px at 3× (as in job 8 clean)

BASE = {"name", "owner", "model", "channels", "inference", "val_ap_expected", "notes"}
INFER = {"cellprob_threshold", "flow_threshold", "isolation_gap"}       # not for 'script' (the script owns them)
COMMON = BASE | INFER
PER_MODE = {"single": {"scale"}, "merge": {"scales"}, "twopass": {"area_threshold"}, "ds2ds3": set(),
            "script": {"script", "pythonpath"}}
_DIRS = {}                       # card digest → its folder (set by load; used to find a script and its pythonpath)


class CardError(ValueError):
    pass


def _num(card, key, lo, hi, allow_none=False):
    v = card[key]
    if v is None and allow_none:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (lo <= v <= hi):
        raise CardError(f"'{key}' must be a number in [{lo}, {hi}]" + (" or null" if allow_none else "")
                        + f", got {v!r}")


def _scale(v, key):
    if isinstance(v, bool) or not isinstance(v, int) or not (1 <= v <= 16):
        raise CardError(f"'{key}' must hold whole numbers 1-16 (downsample factors), got {v!r}")


def validate(card, where="card"):
    """Raise CardError naming every problem; return the card unchanged if it is valid."""
    if not isinstance(card, dict):
        raise CardError(f"{where}: a card is a JSON object")
    try:
        mode = card.get("inference")
        if mode not in MODES:
            raise CardError(f"'inference' must be one of {MODES}, got {mode!r}")
        allowed = (BASE if mode == "script" else COMMON) | PER_MODE[mode] | \
            ({"channel_order"} if card.get("channels") == "both" and mode != "script" else set())
        unknown, missing = set(card) - allowed, allowed - set(card)
        if unknown:
            raise CardError(f"unknown or not-allowed field(s) for inference={mode!r}, channels={card.get('channels')!r}: "
                            f"{sorted(unknown)} (allowed: {sorted(allowed)})")
        if missing:
            raise CardError(f"missing field(s): {sorted(missing)}")
        if not isinstance(card["name"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", card["name"]):
            raise CardError(f"'name' must be letters/digits/_/- (≤ 64 chars), got {card['name']!r}")
        for k in ("owner", "model", "notes"):
            if not isinstance(card[k], str) or (k != "notes" and not card[k].strip()):
                raise CardError(f"'{k}' must be a" + (" non-empty" if k != "notes" else "") + " string")
        if card["channels"] not in CHANNELS:
            raise CardError(f"'channels' must be one of {CHANNELS}, got {card['channels']!r}")
        _num(card, "val_ap_expected", 0, 1, allow_none=True)
        if mode == "script":
            if not isinstance(card["script"], str) or not card["script"].strip():
                raise CardError("'script' must be the predictor's file name (relative to the card folder)")
            pp = card["pythonpath"]
            if not isinstance(pp, list) or not all(isinstance(x, str) for x in pp):
                raise CardError(f"'pythonpath' must be a list of folder names (may be empty), got {pp!r}")
            return card
        if card["channels"] == "both" and card["channel_order"] not in ORDERS:
            raise CardError(f"'channel_order' must be one of {ORDERS}, got {card['channel_order']!r}")
        _num(card, "cellprob_threshold", -6, 6)
        _num(card, "flow_threshold", 0, 10)
        g = card["isolation_gap"]
        if g is not None and (isinstance(g, bool) or not isinstance(g, int) or not 0 <= g <= 50):
            raise CardError(f"'isolation_gap' must be null or a whole number 0-50, got {g!r}")
        if mode == "single":
            _scale(card["scale"], "scale")
        elif mode == "merge":
            s = card["scales"]
            if not isinstance(s, list) or len(s) < 2 or len(set(s)) != len(s):
                raise CardError(f"'scales' must be a list of ≥ 2 different factors, got {s!r}")
            for v in s:
                _scale(v, "scales")
        elif mode == "twopass":
            _num(card, "area_threshold", 1, 1e8)
    except CardError as e:
        raise CardError(f"{where}: {e}") from None
    return card


def resolve_model(card, card_dir=None):
    """Stock name, or the model file path (relative paths are relative to the card's folder). Fails if the file is
    missing: Cellpose would otherwise silently fall back to stock cpsam_v2."""
    m = card["model"]
    if m in STOCK:
        return m
    p = Path(m).expanduser()
    if not p.is_absolute() and card_dir is not None:
        p = Path(card_dir) / p
    if not p.is_file():
        raise CardError(f"{card['name']}: model file not found: {p} (stock names: {STOCK})")
    return str(p)


def load(path):
    """Read + validate a card file. Adds nothing to the card; returns (card, model_path_or_name)."""
    path = Path(path)
    try:
        card = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise CardError(f"{path}: not valid JSON ({e})") from None
    validate(card, str(path))
    model = resolve_model(card, path.parent)
    if card["inference"] == "script":
        sp = path.parent / card["script"]
        if not sp.is_file():
            raise CardError(f"{card['name']}: script not found: {sp}")
        _DIRS[digest(card)] = path.parent
    return card, model


def digest(card):
    """Short fingerprint of a card's content (any edit changes it)."""
    return hashlib.sha256(json.dumps(card, sort_keys=True).encode()).hexdigest()[:12]


def scales(card):
    mode = card["inference"]
    return {"single": lambda: [card["scale"]], "merge": lambda: list(card["scales"]),
            "twopass": lambda: list(TWOPASS_SCALES), "ds2ds3": lambda: list(DS2DS3_SCALES),
            "script": lambda: []}[mode]()


def describe(card):
    mode = card["inference"]
    if mode == "script":
        return f"{Path(card['model']).name} · {card['channels']} · own script {card['script']}"
    how = {"single": lambda: f"{card['scale']}×",
           "merge": lambda: "merge " + "×".join(map(str, card["scales"])) + "×",
           "twopass": lambda: f"two-pass 3×+6× (≥ {card['area_threshold']:g} px²)",
           "ds2ds3": lambda: f"ds2+ds3 (k {DS2DS3_K}, cover {DS2DS3_COVER})"}[mode]()
    ch = card["channels"] + (f" ({card['channel_order']})" if card["channels"] == "both" else "")
    gap = card["isolation_gap"]
    return (f"{Path(card['model']).name} · {ch} · {how} · cellprob {card['cellprob_threshold']:g} · "
            f"flow {card['flow_threshold']:g} · isolation {'off' if gap is None else gap}")


class Runner:
    """Runs a card. `cache` (a dict) shares identical Cellpose passes between cards on the same image: key =
    (model, channels, order, scale, cellprob, flow). Use one cache dict per image (the key holds no image id)."""

    def __init__(self, card, model, net=None, cache=None, gpu=True, log=print):
        self.card, self.model, self.log = card, model, log
        self._net, self.gpu = net, gpu
        self.cache = cache if cache is not None else {}

    @property
    def net(self):
        if self._net is None:
            self._net = cp.model(path=None if self.model == "cpsam_v2" else self.model, gpu=self.gpu)
        return self._net

    def _pass(self, polyt, dapi, s):
        c = self.card
        key = (self.model, c["channels"], c.get("channel_order"), s, float(c["cellprob_threshold"]),
               float(c["flow_threshold"]))
        if key not in self.cache:
            a, b = (dapi, polyt) if c.get("channel_order") == "dapi_polyt" else (polyt, dapi)
            w, secs = cp.segment_working(self.net, a, b, f=s, channels=c["channels"],
                                         cellprob_threshold=c["cellprob_threshold"], flow_threshold=c["flow_threshold"])
            self.cache[key] = (w, secs)
        return self.cache[key]

    def run(self, polyt, dapi, use_scales=None):
        """Full-resolution int32 label mask + seconds of Cellpose time. `use_scales` (job 9 QUICK only) restricts
        a 'merge' card to the scales available."""
        c = self.card
        if c["channels"] == "both" and dapi is None:
            raise CardError(f"{c['name']}: channels 'both' needs a DAPI image")
        mode, sc = c["inference"], use_scales or scales(c)
        passes = {s: self._pass(polyt, dapi, s) for s in sc}
        secs = sum(p[1] for p in passes.values())
        shape = polyt.shape
        up = lambda w: w if w.shape == shape else ev.upsample_nearest(w, shape).astype(np.int32)
        if mode == "single" or len(sc) == 1:
            out = up(passes[sc[0]][0])
        elif mode == "merge":
            out = cp.merge_scales([up(passes[s][0]) for s in sc], list(sc))
        elif mode == "twopass":
            ff, fc = TWOPASS_SCALES
            fine = passes[ff][0]
            out = up(cp.merge_twopass(fine, ev.upsample_nearest(passes[fc][0], fine.shape), ff, c["area_threshold"],
                                      TWOPASS_COVER))
        else:  # ds2ds3: the 2× pass resampled onto the 3× grid, merged there (as pratham's multiscale.py)
            fs, fl = DS2DS3_SCALES
            large = passes[fl][0]
            out = up(cp.merge_ds2ds3(ev.upsample_nearest(passes[fs][0], large.shape), large, DS2DS3_K, DS2DS3_COVER))
        if c["isolation_gap"] is not None:
            out = cp.drop_isolated(out, c["isolation_gap"], GAP_SCALE)
        return out.astype(np.int32), secs


_RUNNING = set()                 # script predictors running now (so the web server can cancel them)


def cancel_scripts():
    """Stop every running script predictor (used by the web app's Cancel button). → how many were stopped"""
    procs = list(_RUNNING)
    for p in procs:
        p.cancelled = True
        p.kill()
    return len(procs)


def run_script(card, polyt_path, dapi_path, out_path, log=print, timeout=3600):
    """Run a 'script' card's own predictor on image files (card must come from load()). Returns (int32 mask, secs)."""
    import tifffile
    d = _DIRS.get(digest(card))
    if d is None:
        raise CardError(f"{card['name']}: script cards must be read with card.load() (its folder is unknown)")
    cmd = [sys.executable, str(d / card["script"]), "--polyt", str(polyt_path), "--out", str(out_path)]
    if card["channels"] == "both":
        if dapi_path is None:
            raise CardError(f"{card['name']}: channels 'both' needs a DAPI image")
        cmd += ["--dapi", str(dapi_path)]
    env = dict(os.environ)
    extra = [str((d / x).resolve()) for x in card["pythonpath"]]
    env["PYTHONPATH"] = os.pathsep.join(extra + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    proc = subprocess.Popen(cmd, cwd=str(d), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    _RUNNING.add(proc)
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        raise CardError(f"{card['name']}: script took longer than {timeout} s and was stopped")
    finally:
        _RUNNING.discard(proc)
    if proc.returncode != 0:
        if proc.returncode < 0 and getattr(proc, "cancelled", False):
            raise CardError(f"{card['name']}: cancelled")
        tail = "\n".join((out or "").strip().splitlines()[-15:])
        raise CardError(f"{card['name']}: script failed (exit {proc.returncode}):\n{tail}")
    out = tifffile.imread(out_path).astype(np.int32)
    log(f"{card['name']}: own script ran in {time.time() - t:.0f}s → {out.shape}, {len(np.unique(out)) - 1} cells")
    return out, time.time() - t
