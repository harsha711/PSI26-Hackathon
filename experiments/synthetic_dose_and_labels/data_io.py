"""Find samples in ~/hackathon-data and read them without blowing up 15 GB of RAM.

Layout (from the server survey): <root>/<organ>/{images,masks,3d,data}/
  images/<organ>_<n>_<stain>.tif   stain in {dapi, polyt, cellwall, dapi_cellwall}
  masks/<organ>_<n>_masks.tif
Anything ending in _stack / _merscope / _resolve / _xenium / _filtered is ignored here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile

STAINS = ("dapi_cellwall", "dapi", "polyt", "cellwall")  # longest first for suffix matching
SKIP = ("_stack", "_merscope", "_resolve", "_xenium", "_filtered")


@dataclass
class Sample:
    organ: str
    name: str                       # e.g. "callus_3"
    channels: dict = field(default_factory=dict)   # stain -> Path
    mask: Path | None = None


def _stain_of(stem: str, sample: str) -> str | None:
    rest = stem[len(sample):].lstrip("_")
    for s in STAINS:
        if rest == s:
            return s
    return None


def find_samples(root: str | Path) -> list[Sample]:
    root = Path(root).expanduser()
    samples: dict[str, Sample] = {}
    # Skip "_" folders: _tutorial is a duplicate of callus_9 (would leak train<->test), _bonus is alignment.
    for organ_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        organ = organ_dir.name
        for f in sorted((organ_dir / "masks").glob("*.tif*")):
            if any(k in f.stem for k in SKIP):
                continue
            name = re.sub(r"_masks?$", "", f.stem)
            samples.setdefault(name, Sample(organ, name)).mask = f
        for f in sorted((organ_dir / "images").glob("*.tif*")):
            if any(k in f.stem for k in SKIP):
                continue
            m = re.match(rf"({re.escape(organ)}_?\d*)", f.stem)
            if not m:
                continue
            name = m.group(1)
            stain = _stain_of(f.stem, name)
            if stain:
                samples.setdefault(name, Sample(organ, name)).channels[stain] = f
    return [samples[k] for k in sorted(samples)]


def open_lazy(path: Path):
    """Memory-map if the TIFF allows it, else return None (caller decides whether to load)."""
    try:
        return tifffile.memmap(path, mode="r")
    except Exception:
        return None


def tiff_shape(path: Path):
    with tifffile.TiffFile(path) as t:
        s = t.series[0]
        return tuple(s.shape), str(s.dtype)


_CACHE: dict = {}   # keeps at most the 4 most recently opened arrays (memmaps are free; full loads are not)


def _open(path: Path, max_full_load_gb: float):
    key = str(path)
    if key in _CACHE:
        return _CACHE[key]
    arr = open_lazy(path)
    if arr is None:
        if path.stat().st_size / 1e9 > max_full_load_gb:
            # zarr-backed lazy read for compressed/tiled TIFFs (pip install zarr if missing)
            import zarr
            arr = zarr.open(tifffile.imread(path, aszarr=True), mode="r")
            if hasattr(arr, "keys"):           # multiscale group -> level 0
                arr = arr[sorted(arr.keys())[0]]
        else:
            arr = tifffile.imread(path)
    while len(_CACHE) >= 4:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = arr
    return arr


class _StripBands:
    """Row-band reader for deflate TIFFs stored as many full-width strips (the leaf masks: 30 MB on
    disk, 16-19 GB decoded). Decodes only the strips a band needs and keeps the last band, so
    make_crops' scan along x decodes each band once instead of once per crop."""

    def __init__(self, path: Path):
        with tifffile.TiffFile(path) as t:
            p = t.pages[0]
            ok = (len(p.shape) == 2 and not p.is_tiled and p.compression == 8 and p.predictor == 1
                  and p.samplesperpixel == 1 and p.rowsperstrip < p.shape[0])
            if not ok:
                raise ValueError("not a plain strip-deflate 2D TIFF")
            self.shape, self.rps = p.shape, p.rowsperstrip
            self.dtype = p.dtype.newbyteorder(t.byteorder)
            self.offsets, self.counts = p.dataoffsets, p.databytecounts
        self.path, self.band = path, None

    def rows(self, y0: int, h: int) -> np.ndarray:
        import zlib
        y1 = min(y0 + h, self.shape[0])
        if self.band is None or self.band[0] != (y0, y1):
            s0, s1 = y0 // self.rps, -(-y1 // self.rps)
            parts = []
            with open(self.path, "rb") as f:
                for i in range(s0, s1):
                    f.seek(self.offsets[i])
                    parts.append(np.frombuffer(zlib.decompress(f.read(self.counts[i])), self.dtype))
            arr = np.concatenate(parts).reshape(-1, self.shape[1])
            self.band = ((y0, y1), arr[y0 - s0 * self.rps: y1 - s0 * self.rps])
        return self.band[1]


_STRIPS: dict = {}  # path -> _StripBands or None, decided once per file


def _strip_reader(path: Path, max_full_load_gb: float):
    """A _StripBands for compressed files too big to load whole when decoded (disk size hides that)."""
    key = str(path)
    if key not in _STRIPS:
        r = None
        shape, dtype = tiff_shape(path)
        if np.prod(shape) * np.dtype(dtype).itemsize / 1e9 > max_full_load_gb and open_lazy(path) is None:
            try:
                r = _StripBands(path)
            except ValueError:
                pass
        _STRIPS[key] = r
    return _STRIPS[key]


def read_region(path: Path, y0: int, x0: int, h: int, w: int, max_full_load_gb: float = 2.0):
    """Read a 2D crop. Memmap when possible; small compressed files are loaded once and cached."""
    strips = _strip_reader(path, max_full_load_gb)
    if strips is not None:
        return np.asarray(strips.rows(y0, h)[:, x0:x0 + w])
    arr = _open(path, max_full_load_gb)
    if arr.ndim == 3 and arr.shape[0] <= 4:     # (C, Y, X)
        return np.asarray(arr[:, y0:y0 + h, x0:x0 + w])
    if arr.ndim == 3 and arr.shape[-1] <= 4:    # (Y, X, C)
        return np.moveaxis(np.asarray(arr[y0:y0 + h, x0:x0 + w]), -1, 0)
    if arr.ndim != 2:
        raise ValueError(f"{path.name}: shape {arr.shape} looks 3D (z-stack); handle separately")
    return np.asarray(arr[y0:y0 + h, x0:x0 + w])
