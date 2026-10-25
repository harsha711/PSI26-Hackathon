"""Build a Cellpose training set of 512x512 image/mask tiles.

Synthetic sets render images with the procedural generator from two mask sources:
virtual 3D sections (mask bank) and real TRAIN masks. Real sets cut tiles from
real TRAIN images. Test samples are never touched.

  python scripts/build_dataset.py synth_calibrated --kind synth --params calibrated --n 1500
  python scripts/build_dataset.py synth_prior      --kind synth --params prior      --n 1500
  python scripts/build_dataset.py abl_no_optics    --kind synth --params calibrated --ablate no_optics
  python scripts/build_dataset.py naive            --kind naive --n 1500
  python scripts/build_dataset.py real_train       --kind real
"""
import argparse, csv, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries, relabel_sequential

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import SPLITS, load_image, load_mask
from synth import render, sample_params

T = 512
PRESET_CHANNELS = {"callus": ["polyt", "dapi"], "im": ["dapi"], "nodule": ["dapi_cellwall"]}
ABLATIONS = {
    "none": {},
    "no_optics": dict(psf_sigma=0.01, haze_amp=0.0, photons=1e6, read_sigma=0.0),
    "no_nuclei": dict(p_nuc=0.0),
    "no_artifacts": dict(blob_rate=0.0, bg_level=0.0, illum_amp=0.0, seam_sigma=0.0, p_gap=0.0),
    "no_vacuoles": dict(r_vac=1e6),
}

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--kind", choices=["synth", "naive", "real"], required=True)
ap.add_argument("--params", choices=["calibrated", "prior"], default="calibrated")
ap.add_argument("--ablate", choices=list(ABLATIONS), default="none")
ap.add_argument("--n", type=int, default=1500, help="mask tiles per preset (callus yields 2 images each)")
ap.add_argument("--bank_frac", type=float, default=0.6, help="share of tiles from 3D sections vs real train masks")
ap.add_argument("--bank", default="/ephemeral/work/maskbank")
ap.add_argument("--tx", action="store_true", help="callus only: 2-channel PolyT + transcript-density images")
ap.add_argument("--format", choices=["ours", "harsha"], default="ours",
                help="harsha: callus only, {id}_img.tif = (2, H, W) [polyt, dapi] + {id}_masks.tif + manifest.jsonl, "
                     "the layout read by the team's train_arms.py")
ap.add_argument("--out_root", default="/ephemeral/work/datasets")
ap.add_argument("--calib", default="results/calibrated_{}.json", help="calibration file per preset")
ap.add_argument("--preset", default="callus", help="harsha format: generator preset (callus or callus2)")
ap.add_argument("--sources", default="", help="keep only mask-bank sections from these 3D sources, e.g. callus,leaf,root")
args = ap.parse_args()
OUT = Path(args.out_root) / args.name
if args.tx:
    PRESET_CHANNELS = {"callus": ["polyt", "tx"]}
if args.format == "harsha":  # with --tx: (3, H, W) = [polyt, dapi, tx], read by train_arms_v3.py
    PRESET_CHANNELS = {args.preset: ["polyt", "dapi"] + (["tx"] if args.tx else [])}
ORGAN = {"callus2": "callus"}  # presets whose real masks and split come from another organ
OUT.mkdir(parents=True, exist_ok=True)


def random_tile(m, rng, min_fg=0.3, tries=30):
    """Random TxT window with enough labelled area; small masks are zero-padded."""
    if m.shape[0] < T or m.shape[1] < T:
        m = np.pad(m, ((0, max(T - m.shape[0], 0)), (0, max(T - m.shape[1], 0))))
    for _ in range(tries):
        y, x = rng.integers(0, m.shape[0] - T + 1), rng.integers(0, m.shape[1] - T + 1)
        t = m[y:y + T, x:x + T]
        if (t > 0).mean() >= min_fg:
            return relabel_sequential(t)[0]
    return None


def to_uint16(img):
    hi = np.percentile(img, 99.99)
    return np.clip(img / max(hi, 1e-8) * 50000, 0, 65535).astype(np.uint16)


def calibrated_params(preset, rng):
    acc = CAL[preset]
    p = {**sample_params(preset, rng), **json.loads(json.dumps(acc[rng.integers(len(acc))]["params"]))}
    jitter = lambda v: v * rng.uniform(0.85, 1.15) if isinstance(v, float) else v  # noqa: E731
    p = {k: ({kk: jitter(vv) for kk, vv in v.items()} if isinstance(v, dict) else jitter(v)) for k, v in p.items()}
    return p


def naive_image(mask, rng):
    """Baseline generator: bright outlines + uniform interior + Gaussian blur and noise, no biology."""
    x = find_boundaries(mask, mode="inner").astype(np.float32) + 0.3 * (mask > 0)
    x = ndi.gaussian_filter(x, rng.uniform(0.8, 2.0))
    return x + rng.normal(0, rng.uniform(0.02, 0.1), x.shape).astype(np.float32)


def synth_job(job):
    i, preset = job
    rng = np.random.default_rng(100_000 * list(PRESET_CHANNELS).index(preset) + i)
    src = BANK[preset] if rng.random() < args.bank_frac and BANK[preset] else None
    for _ in range(20):
        if src:
            f = src[rng.integers(len(src))]
            m, origin = np.load(f)["mask"], f.stem
        else:
            organ, s = REALMASK[preset][rng.integers(len(REALMASK[preset]))]
            m, origin = load_mask(organ, s, SPLITS[organ]["factor"]), f"real:{s}"
        if rng.random() < 0.5:
            m = np.rot90(m, rng.integers(4))
        t = random_tile(m, rng)
        if t is not None and t.max() >= 5:
            break
    else:
        return []
    rows = []
    if args.kind == "naive":
        chans = {c: naive_image(t, rng) for c in PRESET_CHANNELS[preset]}
    else:
        p = calibrated_params(preset, rng) if args.params == "calibrated" else sample_params(preset, rng)
        p.update(ABLATIONS[args.ablate])
        chans, t, _ = render(t, preset, PRESET_CHANNELS[preset], rng, params=p)
    if args.format == "harsha":
        name = f"{i:05d}"
        tifffile.imwrite(OUT / f"{name}_img.tif", np.stack([to_uint16(chans[c]) for c in PRESET_CHANNELS[preset]]))
        tifffile.imwrite(OUT / f"{name}_masks.tif", t.astype(np.uint16))
        return [dict(id=name, preset=preset, mask_source=origin, cells=int(t.max()))]
    if args.tx:  # one 2-channel image (C, H, W)
        chans = {"polyt+tx": np.stack([to_uint16(chans["polyt"]), to_uint16(chans["tx"])])}
    for c, img in chans.items():
        name = f"{preset}_{c}_{i:05d}"
        tifffile.imwrite(OUT / f"{name}.tif", img if img.dtype == np.uint16 else to_uint16(img))
        tifffile.imwrite(OUT / f"{name}_masks.tif", t.astype(np.uint16))
        rows.append(dict(name=name, preset=preset, channel=c, mask_source=origin, cells=int(t.max())))
    return rows


def real_tiles():
    rows = []
    for organ in ["callus"] if args.tx else ["callus", "im", "nodule"]:
        cfg = SPLITS[organ]
        for s in cfg["train"]:
            m = load_mask(organ, s, cfg["factor"])
            imgs = {c: load_image(organ, s, c, cfg["factor"]) for c in cfg["channels"]}
            if args.tx:
                imgs = {"polyt+tx": np.stack([load_image(organ, s, "polyt", cfg["factor"]),
                                              load_image(organ, s, "tx", cfg["factor"])])}
            k = 0
            for y in range(0, m.shape[0] - T + 1, 384):
                for x in range(0, m.shape[1] - T + 1, 384):
                    t = m[y:y + T, x:x + T]
                    if (t > 0).mean() < 0.3:
                        continue
                    t = relabel_sequential(t)[0]
                    for c, img in imgs.items():
                        name = f"real_{s}_{c}_{k:04d}"
                        tile = img[..., y:y + T, x:x + T]
                        tile = np.stack([to_uint16(ch) for ch in tile]) if tile.ndim == 3 else to_uint16(tile)
                        tifffile.imwrite(OUT / f"{name}.tif", tile)
                        tifffile.imwrite(OUT / f"{name}_masks.tif", t.astype(np.uint16))
                        rows.append(dict(name=name, preset=organ, channel=c, mask_source=f"real:{s}", cells=int(t.max())))
                    k += 1
            print(f"{s}: {k} tiles", flush=True)
    return rows


if args.kind == "real":
    rows = real_tiles()
else:
    CAL = {o: json.load(open(args.calib.format(o)))["accepted"] for o in PRESET_CHANNELS}
    BANK = {o: sorted(Path(args.bank).glob(f"{o}__*.npz")) for o in PRESET_CHANNELS}
    if args.sources:  # section stems look like <preset>__<source file stem>__<k>_<i>
        keep = tuple(args.sources.split(","))
        BANK = {o: [f for f in fs if f.stem.split("__")[1].startswith(keep)] for o, fs in BANK.items()}
        print({o: len(fs) for o, fs in BANK.items()}, "sections after --sources filter", flush=True)
    REALMASK = {o: [(ORGAN.get(o, o), s) for s in SPLITS[ORGAN.get(o, o)]["train"]] for o in PRESET_CHANNELS}
    for o in PRESET_CHANNELS:  # warm the downscaled-mask cache before forking
        for organ, s in REALMASK[o]:
            load_mask(organ, s, SPLITS[organ]["factor"])
    jobs = [(i, o) for o in PRESET_CHANNELS for i in range(args.n if o != "nodule" else args.n // 2)]
    rows = []
    with Pool(24) as pool:
        for k, r in enumerate(pool.imap_unordered(synth_job, jobs, chunksize=8), 1):
            rows += r
            if k % 500 == 0:
                print(f"{args.name}: {k}/{len(jobs)} tiles", flush=True)

if args.format == "harsha":  # train_arms.py waits on the line count, so write it last
    rows.sort(key=lambda r: r["id"])
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
else:
    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
print(f"{args.name}: wrote {len(rows)} image/mask pairs to {OUT}", flush=True)
