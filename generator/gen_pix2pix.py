"""Mask-conditioned appearance model (pix2pix-style): cell mask -> [PolyT, DAPI] at the 3x training scale.

Hybrid generator: geometry from our procedural/mesh masks, appearance learned from real DEV image/mask pairs.
Train on DEV samples only (default 9, 3, 4); spares 6, 10 are held out to check realism. Never validation or test.
Input data: real_dev/callus_{n}_f3.npz (polyt, dapi uint16 at 3x; mask int32), exported from the VM cache.

Conditioning channels (computed from the mask only, so synthetic masks work the same way):
  foreground, wall (label boundary), distance to the nearest wall / 20 px (clipped at 1), log eq. diameter of the cell.
Output: 2 channels in [0, 1] = per-sample (p1, p99.5) normalised PolyT and DAPI.

usage: python -I gen_pix2pix.py --data real_dev --out gen_runs/p2p_v1 --iters 20000
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--train', default='9,3,4')
p.add_argument('--out', required=True)
p.add_argument('--iters', type=int, default=20000)
p.add_argument('--crop', type=int, default=256)
p.add_argument('--batch', type=int, default=8)
p.add_argument('--l1', type=float, default=50.0)
p.add_argument('--lr', type=float, default=2e-4)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()


def norm_channel(x, fg):
    lo, hi = np.percentile(x[fg][::17], [1, 99.5]) if fg.any() else np.percentile(x, [1, 99.5])
    return np.clip((x.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1.5).astype(np.float32), (float(lo), float(hi))


def condition(mask):
    """mask (H, W) int labels -> (4, H, W) float32 conditioning (same for real and synthetic masks)."""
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


class Real(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.items = []
        for n in samples:
            z = np.load(os.path.join(args.data, f'callus_{n}_f3.npz'))
            m = z['mask']
            fg = m > 0
            pt, _ = norm_channel(z['polyt'], fg)
            dp, _ = norm_channel(z['dapi'], fg)
            self.items.append((m, np.stack([pt, dp])))

    def __len__(self):
        return 10 ** 7

    def __getitem__(self, i):
        rng = np.random.default_rng((args.seed, i))
        m, img = self.items[rng.integers(len(self.items))]
        S = args.crop
        for _ in range(50):
            y, x = rng.integers(0, m.shape[0] - S), rng.integers(0, m.shape[1] - S)
            mc = m[y:y + S, x:x + S]
            if (mc > 0).mean() >= 0.2:
                break
        c, t = condition(mc), img[:, y:y + S, x:x + S]
        k = int(rng.integers(4))
        c, t = np.rot90(c, k, (1, 2)), np.rot90(t, k, (1, 2))
        if rng.random() < 0.5:
            c, t = c[:, :, ::-1], t[:, :, ::-1]
        return torch.from_numpy(c.copy()), torch.from_numpy(t.copy())


def block(i, o, down=True, norm=True, drop=False):
    layers = [nn.Conv2d(i, o, 4, 2, 1, bias=not norm) if down else nn.ConvTranspose2d(i, o, 4, 2, 1, bias=not norm)]
    if norm:
        layers.append(nn.InstanceNorm2d(o, affine=True))
    if drop:
        layers.append(nn.Dropout(0.3))
    layers.append(nn.LeakyReLU(0.2) if down else nn.ReLU())
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self, cin=4, cout=2, w=64):
        super().__init__()
        ch = [w, 2 * w, 4 * w, 8 * w, 8 * w, 8 * w]   # encoder outputs at /2 ... /64
        self.down = nn.ModuleList([block(cin, ch[0], norm=False)] + [block(ch[i], ch[i + 1]) for i in range(5)])
        # decoder: up_k maps to the size of encoder level 4-k and is concatenated with it
        self.up = nn.ModuleList([block(ch[5], ch[4], down=False, drop=True),
                                 block(2 * ch[4], ch[3], down=False, drop=True),
                                 block(2 * ch[3], ch[2], down=False),
                                 block(2 * ch[2], ch[1], down=False),
                                 block(2 * ch[1], ch[0], down=False)])
        self.last = nn.ConvTranspose2d(2 * ch[0], cout, 4, 2, 1)

    def forward(self, x):
        skips = []
        for d in self.down:
            x = d(x)
            skips.append(x)
        for k, u in enumerate(self.up):
            x = torch.cat([u(x), skips[4 - k]], 1)
        return torch.sigmoid(self.last(x)) * 1.5


class PatchD(nn.Module):
    def __init__(self, cin=6, w=64):
        super().__init__()
        self.net = nn.Sequential(block(cin, w, norm=False), block(w, 2 * w), block(2 * w, 4 * w),
                                 nn.Conv2d(4 * w, 8 * w, 4, 1, 1), nn.InstanceNorm2d(8 * w, affine=True),
                                 nn.LeakyReLU(0.2), nn.Conv2d(8 * w, 1, 4, 1, 1))

    def forward(self, c, x):
        return self.net(torch.cat([c, x], 1))


if __name__ == '__main__':
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device('cuda')
    ds = Real([int(s) for s in args.train.split(',')])
    dl = iter(torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=6, persistent_workers=True))
    G, D = UNet().to(dev), PatchD().to(dev)
    oG = torch.optim.Adam(G.parameters(), args.lr, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), args.lr, betas=(0.5, 0.999))
    scaler = torch.amp.GradScaler()
    t0 = time.time()
    for it in range(1, args.iters + 1):
        c, t = (v.to(dev, non_blocking=True) for v in next(dl))
        with torch.autocast('cuda', dtype=torch.float16):
            fake = G(c)
            ld = 0.5 * (F.mse_loss(D(c, t), torch.ones_like(D(c, t)))
                        + F.mse_loss(D(c, fake.detach()), torch.zeros_like(D(c, t))))
        oD.zero_grad(set_to_none=True)
        scaler.scale(ld).backward()
        scaler.step(oD)
        with torch.autocast('cuda', dtype=torch.float16):
            pf = D(c, fake)
            lg = F.mse_loss(pf, torch.ones_like(pf)) + args.l1 * F.l1_loss(fake, t)
        oG.zero_grad(set_to_none=True)
        scaler.scale(lg).backward()
        scaler.step(oG)
        scaler.update()
        if it % 500 == 0:
            print(f'it {it} D {ld.item():.3f} G {lg.item():.3f} L1 {F.l1_loss(fake, t).item():.4f} '
                  f'{(time.time() - t0) / it:.3f} s/it', flush=True)
        if it % 5000 == 0 or it == args.iters:
            torch.save({'G': G.state_dict(), 'args': vars(args), 'it': it}, os.path.join(args.out, 'G.pt'))
    print('done', flush=True)
