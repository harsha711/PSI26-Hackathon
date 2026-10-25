"""GAN refiner (pix2pix): make procedural synthetic images look like real ones while keeping the mask exact.

Training pairs come from DEV samples only: for a real dev crop, the procedural generator renders an image from
the SAME real mask, so (procedural image + mask outline) -> real image is a paired translation problem.
Generator: small U-Net. Discriminator: PatchGAN on (input, output) pairs. Loss: LSGAN + lambda * L1.
Both stains are refined together: input [polyt, dapi, outline], output [polyt, dapi], percentile-normalized.

  python scripts/train_refiner.py train --iters 6000          # -> /ephemeral/work/refiner/G.pt
  python scripts/train_refiner.py apply --src /ephemeral/psi_work/data/ours_v2_sections --dst .../refined_v2_sections
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tifffile
import torch
from skimage.segmentation import find_boundaries, relabel_sequential

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import SPLITS, load_image, load_mask, normalize  # noqa: E402
from refiner_net import PatchD, UNet  # noqa: E402
from synth import render  # noqa: E402

W = Path("/ephemeral/work/refiner")
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["pairs", "train", "apply"])
ap.add_argument("--n_pairs", type=int, default=1500)
ap.add_argument("--iters", type=int, default=6000)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--l1", type=float, default=50.0)
ap.add_argument("--calib", default="results/calibrated_callus2.json")
ap.add_argument("--src", default="")
ap.add_argument("--dst", default="")
args = ap.parse_args()
W.mkdir(parents=True, exist_ok=True)


def norm01(x):
    lo, hi = np.percentile(x, [1, 99.5])
    return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


# ------------------------------------------------------------------ paired data (dev only)
def pair_job(i):
    rng = np.random.default_rng(i)
    s = DEV[rng.integers(len(DEV))]
    m, imgs = MASKS[s], IMGS[s]
    for _ in range(50):
        y, x = rng.integers(0, m.shape[0] - 384), rng.integers(0, m.shape[1] - 384)
        mc = m[y:y + 384, x:x + 384]
        if (mc > 0).mean() >= 0.5:
            break
    mc = relabel_sequential(mc)[0]
    p = dict(CAL[rng.integers(len(CAL))]["params"], p_gap=0.0)
    syn, mc2, _ = render(mc, "callus2", ["polyt", "dapi"], rng, params=p)
    inp = np.stack([norm01(syn["polyt"]), norm01(syn["dapi"]), find_boundaries(mc2).astype(np.float32)])
    out = np.stack([norm01(imgs["polyt"][y:y + 384, x:x + 384]), norm01(imgs["dapi"][y:y + 384, x:x + 384])])
    return inp.astype(np.float16), out.astype(np.float16)


if args.stage == "pairs":
    cfg = SPLITS["callus"]
    DEV = cfg["train"]  # dev 9, 3, 4 only
    MASKS = {s: load_mask("callus", s, cfg["factor"]) for s in DEV}
    IMGS = {s: {c: load_image("callus", s, c, cfg["factor"]) for c in ["polyt", "dapi"]} for s in DEV}
    CAL = json.load(open(args.calib))["accepted"]
    with Pool(24) as pool:
        res = pool.map(pair_job, range(args.n_pairs), chunksize=8)
    np.savez(W / "pairs.npz", inp=np.stack([r[0] for r in res]), out=np.stack([r[1] for r in res]))
    print(f"wrote {len(res)} dev pairs (samples {DEV}) to {W / 'pairs.npz'}", flush=True)

elif args.stage == "train":
    dev = torch.device("cuda")
    d = np.load(W / "pairs.npz")
    X, Y = torch.from_numpy(d["inp"].astype(np.float32)), torch.from_numpy(d["out"].astype(np.float32))
    n_val = 64
    G, D = UNet().to(dev), PatchD().to(dev)
    oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    rng, t0, log = np.random.default_rng(0), time.time(), open(W / "train.log", "a")
    for it in range(1, args.iters + 1):
        idx = rng.integers(n_val, len(X), args.batch)
        y0, x0 = rng.integers(0, 384 - 256, 2)
        xb = X[idx, :, y0:y0 + 256, x0:x0 + 256].to(dev)
        yb = Y[idx, :, y0:y0 + 256, x0:x0 + 256].to(dev)
        if rng.random() < 0.5:
            xb, yb = xb.flip(-1), yb.flip(-1)
        fake = G(xb)
        lossD = 0.5 * (((D(xb, yb) - 1) ** 2).mean() + (D(xb, fake.detach()) ** 2).mean())
        oD.zero_grad(); lossD.backward(); oD.step()
        adv = ((D(xb, fake) - 1) ** 2).mean()
        l1 = (fake - yb).abs().mean()
        lossG = adv + args.l1 * l1
        oG.zero_grad(); lossG.backward(); oG.step()
        if it % 250 == 0:
            with torch.no_grad():
                vl1 = (G(X[:n_val].to(dev)) - Y[:n_val].to(dev)).abs().mean().item()
            msg = f"it {it} D={lossD.item():.3f} adv={adv.item():.3f} L1={l1.item():.4f} heldout_L1={vl1:.4f} {time.time() - t0:.0f}s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
    torch.save(G.state_dict(), W / "G.pt")
    print(f"saved {W / 'G.pt'}", flush=True)

else:  # apply to a synthetic set in the team layout; masks are copied unchanged
    dev = torch.device("cuda")
    G = UNet().to(dev)
    G.load_state_dict(torch.load(W / "G.pt", map_location=dev))
    G.eval()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(src / "manifest.jsonl")]
    with torch.no_grad():
        for r in rows:
            img = tifffile.imread(src / f"{r['id']}_img.tif").astype(np.float32)
            m = tifffile.imread(src / f"{r['id']}_masks.tif")
            inp = np.stack([norm01(img[0]), norm01(img[1]), find_boundaries(m).astype(np.float32)])
            out = G(torch.from_numpy(inp)[None].to(dev))[0].cpu().numpy()
            tifffile.imwrite(dst / f"{r['id']}_img.tif", (out * 50000).astype(np.uint16))
            tifffile.imwrite(dst / f"{r['id']}_masks.tif", m)
    (dst / "manifest.jsonl").write_text("".join(json.dumps({**r, "refined_from": str(src)}) + "\n" for r in rows))
    print(f"refined {len(rows)} pairs -> {dst}", flush=True)
