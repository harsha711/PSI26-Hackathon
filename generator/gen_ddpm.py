"""Mask- and statistics-conditioned diffusion model: cell mask + measured image statistics -> [PolyT, DAPI] at 3x.

Why (Sat 10:25 am, NOTES.md): the pix2pix model (gen_pix2pix.py) is deterministic per mask and averages texture (blurry,
checkerboard, ~6x too much PolyT high-frequency noise). A diffusion model samples texture and noise instead. The statistics
vector applies the "ranged" idea (stat_range_check.py) to a learned generator: in training it is measured on the real 512^2
window around each crop (demo_render.measure: the range-check statistics minus the two raw-intensity ones); at generation it is
drawn from real DEV windows, so each output is asked to land inside the real ranges. The vector is dropped for 15% of training
crops, so the same model can also run without it (to test whether it matters).

Model: U-Net (5 levels, ~22M parameters), v-prediction, cosine schedule, DDIM sampling. Input = noisy image (2 channels) +
mask conditioning (4, same as gen_pix2pix.condition); time and statistics embeddings modulate every residual block. EMA weights.
Train on DEV 9, 3, 4 only; spares 6, 10 are held out (gen_ddpm_eval.py). Never validation or test.
Input data: real_dev/callus_{n}_f3.npz (polyt, dapi uint16 at 3x; mask int32), as gen_pix2pix.py.

usage: python -I gen_ddpm.py --data real_dev --out gen_runs/ddpm_v1 --iters 20000
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import fastremap
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo_render  # noqa: E402

demo_render.SMALL, demo_render.LARGE = 40 * 4 / 3, 80 * 4 / 3   # statistics at 3x, as stat_range_check.py
STATS = [f'{c}.{k}' for c in ('dapi', 'polyt') for k in (
    'cell_mean', 'bg_mean', 'glow(near-far bg)', 'wall-inner(2-4px)', 'wallband(0-2)-inner(4-8)', 'small.rim-core',
    'large.rim-core', 'small.cellmean_iqr', 'large.cellmean_iqr', 'noise_bg', 'noise_cell')] + ['corr(dapi,polyt) cells']
ALLOWED = {9, 3, 4, 6, 10}   # DEV + spares only
WIN = 512


def norm_sample(x, fg):
    """Per-sample normalisation -> [0, 1.5]: lo = p0.5 of all non-padding pixels, hi = p99.5 inside cells.
    Not gen_pix2pix.norm_channel: its lo (p1 inside cells) clipped 14-52% of PolyT background pixels to a flat 0 (checked
    on 9, 3, 4, 6, 10, Sat 10:28 am), which removes background texture and noise from the training targets."""
    valid = x > 0                                           # 0 = zero-filled mosaic padding
    lo = np.percentile(x[valid][::17], 0.5)
    hi = np.percentile(x[fg & valid][::17], 99.5)
    return np.clip((x.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1.5).astype(np.float32), (float(lo), float(hi))


def condition(mask):
    """Same as gen_pix2pix.condition: mask (H, W) int labels -> (4, H, W) float32 (fg, wall, distance/20, log diameter)."""
    m = mask
    fg = m > 0
    wall = np.zeros(m.shape, bool)
    wall[:-1] |= m[:-1] != m[1:]
    wall[1:] |= m[1:] != m[:-1]
    wall[:, :-1] |= m[:, :-1] != m[:, 1:]
    wall[:, 1:] |= m[:, 1:] != m[:, :-1]
    d = ndi.distance_transform_edt(~wall) if wall.any() else np.full(m.shape, 99.0)
    area = np.bincount(m.ravel())
    diam = np.sqrt(4 * np.maximum(area, 1) / np.pi)
    ld = np.where(fg, np.log(diam[m]) / np.log(400.0), 0)
    return np.stack([fg, wall & fg, np.minimum(d / 20.0, 1.0) * fg, ld]).astype(np.float32)


def measure_vec(dapi, polyt, mask):
    """The STATS of one crop (raw intensities; demo_render.measure normalises each crop to its own p1..p99)."""
    m = fastremap.renumber(np.ascontiguousarray(mask).astype(np.uint32), preserve_zero=True)[0].astype(np.int32)
    st = demo_render.measure(np.asarray(dapi, np.float32), np.asarray(polyt, np.float32), m)
    return [float(st.get(k, float('nan'))) for k in STATS]


_W = {}


def _win_job(a):
    n, y, x = a
    m, pt, dp = _W[n]
    return n, y, x, measure_vec(dp[y:y + WIN, x:x + WIN], pt[y:y + WIN, x:x + WIN], m[y:y + WIN, x:x + WIN])


def windows(data, samples, stride=256, min_fg=0.3, min_cells=5, procs=8):
    """512^2 windows (>= 30% tissue, >= 5 cells, as stat_range_check.py) with their STATS; cached per sample as JSON."""
    assert set(samples) <= ALLOWED, samples
    out, todo = {}, []
    for n in samples:
        f = os.path.join(data, f'windows_{n}_w{WIN}s{stride}.json')
        if os.path.exists(f):
            out[n] = json.load(open(f))
            continue
        z = np.load(os.path.join(data, f'callus_{n}_f3.npz'))
        m = z['mask']
        _W[n] = (m, z['polyt'], z['dapi'])
        for y in range(0, m.shape[0] - WIN + 1, stride):
            for x in range(0, m.shape[1] - WIN + 1, stride):
                mc = m[y:y + WIN, x:x + WIN]
                if (mc > 0).mean() >= min_fg and len(fastremap.unique(mc)) - 1 >= min_cells:
                    todo.append((n, y, x))
    if todo:
        t0 = time.time()
        with Pool(procs) as pool:   # fork: the workers see _W
            res = pool.map(_win_job, todo, chunksize=4)
        print(f'measured {len(todo)} windows in {time.time() - t0:.0f}s', flush=True)
        for n in sorted({t[0] for t in todo}):
            rows = [{'y': int(y), 'x': int(x), 's': s} for (k, y, x, s) in res if k == n]
            json.dump(rows, open(os.path.join(data, f'windows_{n}_w{WIN}s{stride}.json'), 'w'))
            out[n] = rows
    return out


def style_vec(s, mu, sd, drop=False):
    """Statistics -> model input: z-scores (missing -> 0, clipped to +-5) + a 'no statistics' flag."""
    v = np.zeros(len(STATS) + 1, np.float32)
    if drop:
        v[-1] = 1.0
    else:
        z = (np.asarray(s, np.float64) - mu) / sd
        v[:-1] = np.clip(np.nan_to_num(z, nan=0.0), -5, 5)
    return v


class Crops(torch.utils.data.Dataset):
    def __init__(self, data, samples, crop, seed, mu, sd, pdrop):
        wins = windows(data, samples)
        self.crop, self.seed, self.mu, self.sd, self.pdrop = crop, seed, mu, sd, pdrop
        self.img, self.items = {}, []
        for n in samples:
            z = np.load(os.path.join(data, f'callus_{n}_f3.npz'))
            m = z['mask']
            fg = m > 0
            valid = (z['polyt'] > 0) & (z['dapi'] > 0)          # padding is left out of the loss
            self.img[n] = (m, np.stack([norm_sample(z['polyt'], fg)[0], norm_sample(z['dapi'], fg)[0]]), valid)
            self.items += [(n, r['y'], r['x'], np.array(r['s'], np.float64)) for r in wins[n]]

    def __len__(self):
        return 10 ** 7

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        n, y0, x0, s = self.items[rng.integers(len(self.items))]
        m, img, valid = self.img[n]
        C = self.crop
        for _ in range(20):
            y, x = y0 + int(rng.integers(0, WIN - C + 1)), x0 + int(rng.integers(0, WIN - C + 1))
            mc = m[y:y + C, x:x + C]
            if (mc > 0).mean() >= 0.2:
                break
        c = condition(mc)
        t = np.concatenate([img[:, y:y + C, x:x + C], valid[None, y:y + C, x:x + C].astype(np.float32)])
        k = int(rng.integers(4))
        c, t = np.rot90(c, k, (1, 2)), np.rot90(t, k, (1, 2))
        if rng.random() < 0.5:
            c, t = c[:, :, ::-1], t[:, :, ::-1]
        sv = style_vec(s, self.mu, self.sd, drop=rng.random() < self.pdrop)
        return torch.from_numpy(c.copy()), torch.from_numpy(t.copy()), torch.from_numpy(sv)


def temb(t, dim=128):
    f = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = 1000 * t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Res(nn.Module):
    def __init__(self, cin, cout, e):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(32, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.e = nn.Linear(e, 2 * cout)
        self.n2, self.c2 = nn.GroupNorm(32, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        sc, sh = self.e(e)[:, :, None, None].chunk(2, 1)
        h = self.c2(F.silu(self.n2(h) * (1 + sc) + sh))
        return h + self.skip(x)


class UNetD(nn.Module):
    def __init__(self, cin=6, cout=2, ch=(64, 128, 256, 256, 256), k=len(STATS), e=256):
        super().__init__()
        self.temb = nn.Sequential(nn.Linear(128, e), nn.SiLU(), nn.Linear(e, e))
        self.semb = nn.Sequential(nn.Linear(k + 1, e), nn.SiLU(), nn.Linear(e, e))
        self.inp = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.enc, self.down = nn.ModuleList(), nn.ModuleList()
        c = ch[0]
        for i, co in enumerate(ch):
            self.enc.append(nn.ModuleList([Res(c, co, e), Res(co, co, e)]))
            self.down.append(nn.Conv2d(co, co, 3, 2, 1) if i < len(ch) - 1 else nn.Identity())
            c = co
        self.mid = nn.ModuleList([Res(c, c, e), Res(c, c, e)])
        self.dec, self.up = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(ch))):
            self.dec.append(nn.ModuleList([Res(c + ch[i], ch[i], e), Res(ch[i], ch[i], e)]))
            self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                         nn.Conv2d(ch[i], ch[i - 1], 3, padding=1)) if i > 0 else nn.Identity())
            c = ch[i - 1] if i > 0 else ch[0]
        self.out = nn.Sequential(nn.GroupNorm(32, ch[0]), nn.SiLU(), nn.Conv2d(ch[0], cout, 3, padding=1))

    def forward(self, x, t, s):
        e = self.temb(temb(t)) + self.semb(s)
        x = self.inp(x)
        skips = []
        for blocks, down in zip(self.enc, self.down):
            for b in blocks:
                x = b(x, e)
            skips.append(x)
            x = down(x)
        for b in self.mid:
            x = b(x, e)
        for blocks, up in zip(self.dec, self.up):
            x = torch.cat([x, skips.pop()], 1)
            for b in blocks:
                x = b(x, e)
            x = up(x)
        return self.out(x)


def ac(t):
    """Cosine schedule (variance preserving): x_t = alpha x0 + sigma eps."""
    return torch.cos(t * math.pi / 2), torch.sin(t * math.pi / 2)


@torch.no_grad()
def sample(net, cond, sv, steps=50, eta=0.0, guidance=1.0, gen=None, x_init=None, t_start=1.0):
    """DDIM sampler. cond (B, 4, H, W), sv (B, k+1) -> x0 (B, 2, H, W) in [-1, 1] (= [0, 1.5] normalised intensity).
    x_init (B, 2, H, W) in [-1, 1] with t_start < 1: SDEdit refinement, i.e. noise x_init to time t_start and denoise from
    there, so the layout of x_init is kept and only detail at noise levels below sin(t_start * pi / 2) is redrawn."""
    B, _, H, W = cond.shape
    dev = cond.device
    x = torch.randn(B, 2, H, W, device=dev, generator=gen)
    if x_init is not None:
        a0, s0 = ac(torch.tensor(float(t_start), device=dev))
        x = a0 * x_init + s0 * x
    null = torch.zeros_like(sv)
    null[:, -1] = 1.0
    ts = torch.linspace(t_start, 0, steps + 1, device=dev)
    for i in range(steps):
        a_t, s_t = ac(ts[i])
        a_s, s_s = ac(ts[i + 1])
        inp = torch.cat([x, cond], 1)
        tt = ts[i].expand(B)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            v = net(inp, tt, sv).float()
            if guidance != 1.0:
                vu = net(inp, tt, null).float()
                v = vu + guidance * (v - vu)
        x0 = (a_t * x - s_t * v).clamp(-1, 1)
        eps = (x - a_t * x0) / s_t
        sig = eta * (s_s / s_t) * torch.sqrt(torch.clamp(1 - (a_t / a_s) ** 2, min=0)) if i < steps - 1 else 0.0
        x = a_s * x0 + torch.sqrt(torch.clamp(s_s ** 2 - sig ** 2, min=0)) * eps
        if eta > 0 and i < steps - 1:
            x = x + sig * torch.randn(x.shape, device=dev, generator=gen)
    return x


def load_model(path, dev='cuda'):
    ck = torch.load(path, map_location=dev, weights_only=False)   # our own checkpoint (numpy lists inside)
    net = UNetD().to(dev)
    net.load_state_dict(ck['ema'])
    net.eval()
    return net, np.array(ck['mu']), np.array(ck['sd'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--train', default='9,3,4')
    p.add_argument('--out', required=True)
    p.add_argument('--iters', type=int, default=20000)
    p.add_argument('--crop', type=int, default=256)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--pdrop', type=float, default=0.15)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    samples = [int(s) for s in args.train.split(',')]
    assert set(samples) <= {9, 3, 4, 6, 10}, 'DEV + spares only'
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.out, exist_ok=True)
    wins = windows(args.data, samples)
    S = np.array([r['s'] for n in samples for r in wins[n]], np.float64)
    mu, sd = np.nanmean(S, 0), np.nanstd(S, 0) + 1e-6
    print(f'{len(S)} windows from {samples}; statistics missing (NaN) per window: {np.isnan(S).mean():.1%}', flush=True)
    ds = Crops(args.data, samples, args.crop, args.seed, mu, sd, args.pdrop)
    dl = iter(torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=6, persistent_workers=True))
    dev = torch.device('cuda')
    net = UNetD().to(dev).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    print(f'parameters: {sum(q.numel() for q in net.parameters()) / 1e6:.1f} M', flush=True)
    opt = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=0.0)
    t0, run = time.time(), 0.0
    for it in range(1, args.iters + 1):
        c, tv, sv = (v.to(dev, non_blocking=True) for v in next(dl))
        x0, w = tv[:, :2] / 0.75 - 1, tv[:, 2:]   # [0, 1.5] -> [-1, 1]; w = 0 on mosaic padding
        t = torch.rand(x0.shape[0], device=dev)
        a, s = (v[:, None, None, None] for v in ac(t))
        eps = torch.randn_like(x0)
        inp = torch.cat([a * x0 + s * eps, c], 1).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = net(inp, t, sv)
        loss = (((pred.float() - (a * eps - s * x0)) ** 2) * w).sum() / (2 * w.sum() + 1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for g in opt.param_groups:
            g['lr'] = args.lr * min(1.0, it / 500)
        opt.step()
        d = min(args.ema, (1 + it) / (10 + it))
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - d)
        run = 0.98 * run + 0.02 * loss.item() if it > 1 else loss.item()
        if it % 250 == 0:
            print(f'it {it} loss {run:.4f} {(time.time() - t0) / it:.3f} s/it '
                  f'GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
        if it % 2500 == 0 or it == args.iters:
            torch.save({'ema': ema.state_dict(), 'net': net.state_dict(), 'mu': mu.tolist(), 'sd': sd.tolist(),
                        'stats': STATS, 'args': vars(args), 'it': it}, os.path.join(args.out, 'ddpm.pt.tmp'))
            os.replace(os.path.join(args.out, 'ddpm.pt.tmp'), os.path.join(args.out, 'ddpm.pt'))
    print('done', flush=True)


if __name__ == '__main__':
    main()
