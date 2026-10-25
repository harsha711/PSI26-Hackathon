"""D2: a learned painter (pix2pix) that turns a cell mask into a [PolyT, DAPI] image.

Trained on real DEV tiles (mask → image pairs), then used to paint the mesh-sliced
masks from the D1 generator, so "rule-based painter vs learned painter" is compared
on exactly the same geometry.

Generator input is 3 maps (cond_maps): walls/background, distance to the wall, and a
per-cell brightness rank. The rank is the knob for variety: plain pix2pix ignores
random noise, so without it every cell comes out the same average grey (too easy).
Training uses each real cell's true rank; painting samples ranks from a smooth random
field plus noise (neighbouring cells tend to look alike, like the D1 tissue field).
Standard pix2pix otherwise: U-Net-256 + 70×70 PatchGAN, LSGAN + 100·L1, Adam 2e-4/β 0.5.
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import io

L1W = 100.0
SIZE = 256


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- conditioning maps
def cond_maps(mask, vals):
    """3×H×W float32 in [-1, 1]: wall/background, distance to wall (0 at the wall, 1 at the
    cell's deepest point), brightness rank. `vals` is aligned with the sorted labels > 0."""
    from .measure import wall_distance
    d = wall_distance(mask)
    lab = np.unique(mask)
    lab = lab[lab > 0]
    top = np.zeros(int(mask.max()) + 1, np.float32)
    v = np.zeros_like(top)
    if len(lab):
        top[lab] = ndi.maximum(d, mask, lab)
        v[lab] = vals
    dn = np.where(mask > 0, d / np.maximum(top[mask], 1), 0)
    return (np.stack([d <= 0, dn, v[mask]]).astype(np.float32) * 2 - 1)


def _ranks(z):
    return (np.argsort(np.argsort(z)) + 0.5) / max(len(z), 1)


def true_vals(mask, polyt_norm):
    """Each real cell's mean PolyT, as a rank within the tile."""
    lab = np.unique(mask)
    lab = lab[lab > 0]
    return _ranks(np.asarray(ndi.mean(polyt_norm, mask, lab))) if len(lab) else np.zeros(0)


def sample_vals(mask, rng):
    """Random brightness ranks: a smooth tissue-scale field at each cell's centre, mixed with noise."""
    lab = np.unique(mask)
    lab = lab[lab > 0]
    if not len(lab):
        return np.zeros(0)
    cy, cx = np.asarray(ndi.center_of_mass(np.ones(mask.shape), mask, lab)).T
    field = ndi.gaussian_filter(rng.standard_normal(mask.shape), sigma=rng.uniform(20, 60))
    f = field[cy.astype(int), cx.astype(int)]
    f = (f - f.mean()) / (f.std() + 1e-9)
    a = rng.uniform(0.2, 0.8)
    return _ranks(a * f + np.sqrt(1 - a * a) * rng.standard_normal(len(lab)))


def to_arrays(pairs):
    """[(H×W×2 raw [PolyT, DAPI], mask)] → X (N×2×H×W in [-1, 1]), C (N×3×H×W, true ranks)."""
    X, C = [], []
    for img, m in pairs:
        P, D = io.normalize(img[..., 0]), io.normalize(img[..., 1])
        X.append(np.stack([P, D]).clip(0, 1) * 2 - 1)
        C.append(cond_maps(m, true_vals(m, P)))
    return np.stack(X).astype(np.float32), np.stack(C)


# ---------------------------------------------------------------- data
def pairs(samples, f=io.F, stride=192, holdout=0.1, log=print, **tile_kw):
    """Real DEV (image, mask) tiles split per sample into train and held-out bottom rows.
    Training tiles that overlap the held-out rows are dropped. A sample that fails to load is skipped.
    tile_kw goes to cp.real_tiles (e.g. min_fg=0.2, min_cells=3 so the painter also sees background)."""
    from . import cp
    train, held = [], []
    for n in samples:
        try:
            xs, ys, where = cp.real_tiles("callus", [n], f=f, stride=stride, channels="both", pos=True, **tile_kw)
        except Exception as e:
            log(f"!! callus_{n} failed to load ({e!r}); continuing without it")
            continue
        if not xs:
            log(f"!! callus_{n}: no window passes the tile rule {tile_kw or '(≥ 90 % annotated)'}; skipped")
            continue
        cut = sorted(y for _, y, _ in where)[int(len(where) * (1 - holdout))]
        tr = [(x, m) for x, m, (_, y, _) in zip(xs, ys, where) if y + SIZE <= cut]
        ho = [(x, m) for x, m, (_, y, _) in zip(xs, ys, where) if y >= cut]
        log(f"painter tiles callus_{n} (stride {stride}): {len(tr)} train, {len(ho)} held out "
            f"({len(xs) - len(tr) - len(ho)} dropped next to the held-out rows)")
        train += tr
        held += ho
    return train, held


# ---------------------------------------------------------------- networks
def _nets():
    import torch.nn as nn

    class Block(nn.Module):
        """U-Net skip block (pix2pix 'UnetSkipConnectionBlock', without in-place ops)."""

        def __init__(self, outer, inner, sub=None, cin=None, outermost=False, innermost=False, drop=False):
            super().__init__()
            down = nn.Conv2d(cin or outer, inner, 4, 2, 1, bias=outermost)
            if outermost:
                layers = [down, sub, nn.ReLU(), nn.ConvTranspose2d(inner * 2, outer, 4, 2, 1), nn.Tanh()]
            elif innermost:
                layers = [nn.LeakyReLU(0.2), down, nn.ReLU(),
                          nn.ConvTranspose2d(inner, outer, 4, 2, 1, bias=False), nn.InstanceNorm2d(outer)]
            else:
                layers = [nn.LeakyReLU(0.2), down, nn.InstanceNorm2d(inner), sub, nn.ReLU(),
                          nn.ConvTranspose2d(inner * 2, outer, 4, 2, 1, bias=False), nn.InstanceNorm2d(outer)]
                layers += [nn.Dropout(0.5)] if drop else []
            self.m, self.outermost = nn.Sequential(*layers), outermost

        def forward(self, x):
            import torch
            return self.m(x) if self.outermost else torch.cat([x, self.m(x)], 1)

    def generator(cin=3, cout=2, ngf=64):
        b = Block(ngf * 8, ngf * 8, innermost=True)
        for _ in range(3):
            b = Block(ngf * 8, ngf * 8, b, drop=True)
        b = Block(ngf * 4, ngf * 8, b)
        b = Block(ngf * 2, ngf * 4, b)
        b = Block(ngf, ngf * 2, b)
        return Block(cout, ngf, b, cin=cin, outermost=True)

    def discriminator(cin=5, ndf=64):
        layers, c = [nn.Conv2d(cin, ndf, 4, 2, 1), nn.LeakyReLU(0.2)], ndf
        for i, s in ((1, 2), (2, 2), (3, 1)):
            n = ndf * min(2 ** i, 8)
            layers += [nn.Conv2d(c, n, 4, s, 1, bias=False), nn.InstanceNorm2d(n), nn.LeakyReLU(0.2)]
            c = n
        return nn.Sequential(*layers, nn.Conv2d(c, 1, 4, 1, 1))

    return generator, discriminator


def _aug(x, c, rng):
    import torch
    k, flip = int(rng.integers(4)), rng.random() < 0.5
    x, c = torch.rot90(x, k, (2, 3)), torch.rot90(c, k, (2, 3))
    return (torch.flip(x, (3,)), torch.flip(c, (3,))) if flip else (x, c)


# ---------------------------------------------------------------- training
def train(X, C, out, minutes=40.0, batch=16, seed=0, log=print):
    """Time-budgeted pix2pix training. Checkpoints every 5 min (p2p_last.pt) and resumes from it.
    Returns the path of the final generator (p2p_G.pt)."""
    import torch
    import torch.nn.functional as F
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = device()
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    generator, discriminator = _nets()
    G, D = generator().to(dev), discriminator().to(dev)
    oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    ck, it, spent, hist = out / "p2p_last.pt", 0, 0.0, []
    if ck.exists():
        s = torch.load(ck, map_location=dev)
        G.load_state_dict(s["G"]); D.load_state_dict(s["D"]); oG.load_state_dict(s["oG"]); oD.load_state_dict(s["oD"])
        it, spent, hist = s["it"], s["spent"], s["hist"]
        log(f"painter: resuming at step {it} ({spent / 60:.1f} of {minutes} min done)")
    X, C = torch.from_numpy(X).to(dev), torch.from_numpy(C).to(dev)
    rng = np.random.default_rng([seed, it])
    T, t0 = minutes * 60, time.time() - spent
    last_ck = last_log = time.time()

    def save():
        tmp = ck.with_suffix(".tmp")
        torch.save(dict(G=G.state_dict(), D=D.state_dict(), oG=oG.state_dict(), oD=oD.state_dict(),
                        it=it, spent=time.time() - t0, hist=hist), tmp)
        tmp.replace(ck)

    while (el := time.time() - t0) < T:
        lr = 2e-4 * min(1.0, 2 * (1 - el / T))          # constant, then linear decay over the 2nd half
        for o in (oG, oD):
            for g in o.param_groups:
                g["lr"] = lr
        idx = torch.from_numpy(rng.integers(0, len(X), batch)).to(dev)
        x, c = _aug(X[idx], C[idx], rng)
        fake = G(c)
        oD.zero_grad(set_to_none=True)
        pr, pf = D(torch.cat([c, x], 1)), D(torch.cat([c, fake.detach()], 1))
        lD = 0.5 * (F.mse_loss(pr, torch.ones_like(pr)) + F.mse_loss(pf, torch.zeros_like(pf)))
        lD.backward()
        oD.step()
        oG.zero_grad(set_to_none=True)
        pf = D(torch.cat([c, fake], 1))
        adv, l1 = F.mse_loss(pf, torch.ones_like(pf)), F.l1_loss(fake, x)
        (adv + L1W * l1).backward()
        oG.step()
        it += 1
        if it % 100 == 0:
            hist.append([it, round(lD.item(), 4), round(adv.item(), 4), round(l1.item(), 4)])
        if time.time() - last_log > 120:
            log(f"painter step {it} ({el / 60:.1f}/{minutes} min): D {lD.item():.3f} G_adv {adv.item():.3f} "
                f"L1 {l1.item():.4f}")
            last_log = time.time()
        if time.time() - last_ck > 300:
            save()
            last_ck = time.time()
    save()
    torch.save(G.state_dict(), out / "p2p_G.pt")
    (out / "p2p_train.json").write_text(json.dumps(dict(steps=it, minutes=minutes, batch=batch, n_tiles=len(X),
                                                        hist=hist)))
    log(f"painter trained: {it} steps × batch {batch} on {len(X)} tiles ({minutes} min)")
    return out / "p2p_G.pt"


# ---------------------------------------------------------------- painting
def load_generator(path, dev=None):
    """Generator in train mode on purpose: dropout is pix2pix's only source of randomness
    (InstanceNorm keeps no running statistics, so nothing else changes)."""
    import torch
    generator, _ = _nets()
    G = generator().to(dev or device())
    G.load_state_dict(torch.load(path, map_location=dev or device()))
    return G.train()


def run_G(G, C, batch=32):
    """C: N×3×H×W conditioning → list of H×W×2 float32 images in [0, 1] ([PolyT, DAPI])."""
    import torch
    dev = next(G.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(C), batch):
            y = G(torch.from_numpy(np.ascontiguousarray(C[i:i + batch])).to(dev)).cpu().numpy()
            out += [((t.transpose(1, 2, 0) + 1) / 2).astype(np.float32) for t in y]
    return out


def paint(G, masks, rng, batch=32):
    """Paint masks with random brightness ranks."""
    return run_G(G, np.stack([cond_maps(m, sample_vals(m, rng)) for m in masks]), batch)
