"""Held-out check of the statistics-conditioned diffusion model (gen_ddpm.py) against the other generators on the SAME real
masks, and dataset generation from synthetic masks.

--check: 512^2 tiles of the spares 6 and 10 (never validation or test; stride 384, >= 30% tissue, >= 5 cells, the
  stat_range_check.py rule, all tiles). Each tile's real mask is rendered by
    ddpm_dev   diffusion model, statistics vector of a random real DEV window (the intended use: targets from the real ranges)
    ddpm_own   diffusion model, the tile's own measured statistics (controllability: does the output follow the request?)
    ddpm_none  diffusion model, no statistics (flag): does the vector matter?
    v3         render_v3 with random parameters (px_scale 4/3, as for 3x masks)
    p2p        the pix2pix model (gen_runs/p2p_v1/G.pt)
    hybNN      hybrid: the v3 render of the tile refined by the diffusion model (SDEdit from t_start = NN / 100,
               statistics vector of a random real DEV window); same v3 render as the v3 variant, so the pair is matched
  and compared with the real tile:
    KS distance per statistic over the tiles (generated vs real, same masks) for the 23 gen_ddpm.STATS; floor = real DEV
      windows vs the real held-out tiles (sample-to-sample variation);
    controllability: Spearman r between requested and achieved statistics (ddpm_dev, ddpm_own);
    real-vs-generated classifier (C2ST): small CNN on 128^2 patches normalised per tile (p1..p99, as Cellpose sees them),
      trained on sample 6, tested on 10 and swapped; AUC 0.5 = indistinguishable, 1.0 = always told apart.
    mask fidelity (--judge, Codex review 11:00 am): a real-trained Cellpose model segments each tile; AP@0.5 against the
      tile's own mask, generated vs the real image of the same tile. Lower AP on generated tiles = borders that do
      not follow the labels (or harder images); similar AP = the labels are visible where they should be.
  Writes numbers to --out-json; --fig writes a LOCAL-ONLY figure of real tiles (never commit it).
--masks-from DIR --out DIR: training set in build_synth_dataset.py format from synthetic masks, statistics drawn from real DEV
  windows, de-normalised with that DEV sample's intensity range; candidates.jsonl holds measured statistics (as gen_apply.py).

usage: python -I gen_ddpm_eval.py --model gen_runs/ddpm_v1/ddpm.pt --check --out-json gen_runs/ddpm_v1/heldout.json
       python -I gen_ddpm_eval.py --model gen_runs/ddpm_v1/ddpm.pt --masks-from data/synth_v3_tissue --out data/synth_ddpm_tissue
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ks_2samp, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_ddpm as D  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--data', default='real_dev')
p.add_argument('--check', action='store_true')
p.add_argument('--heldout', default='6,10')
p.add_argument('--variants', default='ddpm_dev,ddpm_own,ddpm_none,v3,p2p')
p.add_argument('--p2p', default='gen_runs/p2p_v1/G.pt')
p.add_argument('--steps', type=int, default=50)
p.add_argument('--eta', type=float, default=0.0)
p.add_argument('--guidance', type=float, default=1.0)
p.add_argument('--max-tiles', type=int, default=0)
p.add_argument('--out-json', default='')
p.add_argument('--fig', default='')
p.add_argument('--judge', default='', help='fine-tuned Cellpose model: segments every tile (real and generated) '
               'and scores it against the tile mask (mask fidelity: do the generated borders follow the labels?)')
p.add_argument('--batch', type=int, default=4, help='tiles per diffusion batch (lower = less GPU memory)')
p.add_argument('--hybrid', type=float, default=0.0, help='--masks-from: refine the v3 images in that directory '
               '(SDEdit from this t_start) instead of sampling from noise')
p.add_argument('--masks-from', default='')
p.add_argument('--out', default='')
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
DEVS = [9, 3, 4]
DEVWIN = D.windows(args.data, DEVS)                # (measured with a fork pool, so before CUDA starts)
POOL = [(n, r) for n in DEVS for r in DEVWIN[n]]   # real DEV windows: (sample, {'y', 'x', 's'})
HELD = [int(s) for s in args.heldout.split(',')]
assert set(HELD) <= {6, 10}, 'held-out check uses the spares only'
HW = D.windows(args.data, HELD, stride=384) if args.check else None
dev = torch.device('cuda')
net, MU, SD = D.load_model(args.model)


def lohi(n):
    z = np.load(os.path.join(args.data, f'callus_{n}_f3.npz'))
    fg = z['mask'] > 0
    return {ch: D.norm_sample(z[ch], fg)[1] for ch in ('polyt', 'dapi')}


def ddpm(masks, svs, seed, inits=None, t_start=1.0):
    """masks: list of (H, W) label arrays (same shape) -> list of (polyt, dapi) in normalised units [0, 1.5].
    inits: optional list of (polyt, dapi) in the same units to refine from t_start (SDEdit)."""
    H, W = masks[0].shape
    Hp, Wp = -(-H // 16) * 16, -(-W // 16) * 16
    cond = np.zeros((len(masks), 4, Hp, Wp), np.float32)
    for i, m in enumerate(masks):
        cond[i, :, :H, :W] = D.condition(m)
    x_init, steps = None, args.steps
    if inits is not None:
        x_init = np.full((len(masks), 2, Hp, Wp), -1.0, np.float32)
        for i, (ip, idp) in enumerate(inits):
            x_init[i, :, :H, :W] = np.stack([ip, idp]) / 0.75 - 1
        x_init = torch.from_numpy(np.clip(x_init, -1, 1)).to(dev)
        steps = max(1, round(args.steps * t_start))            # same step size as a full run
    g = torch.Generator(device=dev).manual_seed(seed)
    x = D.sample(net, torch.from_numpy(cond).to(dev), torch.from_numpy(np.stack(svs)).to(dev), steps=steps,
                 eta=args.eta, guidance=args.guidance, gen=g, x_init=x_init, t_start=t_start)
    x = ((x[:, :, :H, :W] + 1) * 0.75).float().cpu().numpy()
    return [(a[0], a[1]) for a in x]


def hybrid(masks, renders, svs, seed, t_start):
    """Renderer v3 + diffusion refinement. renders: list of raw (polyt, dapi) -> raw (polyt, dapi), each channel mapped
    back with the render's own normalisation range, so the renderer keeps setting the intensity scale."""
    inits, lhs = [], []
    for m, (rp, rd) in zip(masks, renders):
        (np_, lp), (nd, ld) = D.norm_sample(rp, m > 0), D.norm_sample(rd, m > 0)
        inits.append((np_, nd))
        lhs.append((lp, ld))
    outs = ddpm(masks, svs, seed, inits=inits, t_start=t_start)
    return [(denorm(gp, lp), denorm(gd, ld)) for (gp, gd), (lp, ld) in zip(outs, lhs)]


def denorm(g, lh):
    return (lh[0] + g * (lh[1] - lh[0])).astype(np.float32)


def tile_norm(x, valid):
    lo, hi = np.percentile(x[valid], [1, 99]) if valid.sum() > 100 else np.percentile(x, [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-6), -0.5, 1.5)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        L = []
        for i, o in [(2, 32), (32, 64), (64, 128), (128, 128)]:
            L += [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
        self.f = nn.Sequential(*L, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1))

    def forward(self, x):
        return self.f(x)[:, 0]


def auc(score, y):
    order = np.argsort(score)
    r = np.empty(len(score))
    r[order] = np.arange(1, len(score) + 1)
    n1, n0 = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def c2st(real, fake, tr, te, seed=0):
    """real/fake: dict sample -> (N, 2, 128, 128) float16 patches. Train on sample tr, AUC on sample te."""
    torch.manual_seed(seed)
    X = torch.from_numpy(np.concatenate([real[tr], fake[tr]]).astype(np.float32))
    Y = torch.cat([torch.ones(len(real[tr])), torch.zeros(len(fake[tr]))])
    net_c = Critic().to(dev)
    opt = torch.optim.Adam(net_c.parameters(), 1e-3)
    rng = np.random.default_rng(seed)
    for _ in range(400):
        i = torch.from_numpy(rng.integers(0, len(X), 64))
        xb = X[i]
        k = int(rng.integers(4))
        xb = torch.rot90(xb, k, (2, 3))
        loss = F.binary_cross_entropy_with_logits(net_c(xb.to(dev)), Y[i].to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
    net_c.eval()
    Xt = torch.from_numpy(np.concatenate([real[te], fake[te]]).astype(np.float32))
    Yt = np.concatenate([np.ones(len(real[te])), np.zeros(len(fake[te]))])
    with torch.no_grad():
        s = np.concatenate([net_c(Xt[j:j + 256].to(dev)).cpu().numpy() for j in range(0, len(Xt), 256)])
    return auc(s, Yt)


if args.check:
    import render_v3 as R3
    held = HELD
    variants = args.variants.split(',')
    G = None
    if 'p2p' in variants:
        sys.argv, _a = sys.argv[:1] + ['--data', '.', '--out', '.'], sys.argv
        import gen_pix2pix as P
        sys.argv = _a
        G = P.UNet().to(dev)
        G.load_state_dict(torch.load(args.p2p, map_location=dev, weights_only=True)['G'])
        G.eval()
    judge = None
    if args.judge:
        from cellpose import models as cp_models
        import evalkit
        judge = cp_models.CellposeModel(gpu=True, pretrained_model=args.judge, use_bfloat16=False)
    jt = {v: np.zeros(3, np.int64) for v in ['real'] + variants}   # judge tp, fp, fn at IoU 0.5
    jtile = {v: [] for v in ['real'] + variants}
    rng = np.random.default_rng(args.seed)
    real_st, gen_st, req = [], {v: [] for v in variants}, {v: [] for v in variants}
    patches = {v: {n: [] for n in held} for v in ['real'] + variants}
    figrows, t0 = [], time.time()
    for n in held:
        z = np.load(os.path.join(args.data, f'callus_{n}_f3.npz'))
        M, PT, DP = z['mask'], z['polyt'], z['dapi']
        LH = lohi(n)
        LH_p2p = {ch: P.norm_channel(z[ch], M > 0)[1] for ch in ('polyt', 'dapi')} if G is not None else None
        tiles = HW[n][:args.max_tiles] if args.max_tiles else HW[n]
        for b0 in range(0, len(tiles), args.batch):
            batch = tiles[b0:b0 + args.batch]
            ms = [M[r['y']:r['y'] + 512, r['x']:r['x'] + 512] for r in batch]
            out = {}
            r3 = {}
            if any(v == 'v3' or v.startswith('hyb') for v in variants):
                for r, m in zip(batch, ms):
                    rr = np.random.default_rng([args.seed, n, r['y'], r['x']])
                    d3, p3, _, _ = R3.render_full(m.astype(np.int64), rr, R3.sample_params(rr, px_scale=4 / 3))
                    r3[(r['y'], r['x'])] = (p3.astype(np.float32), d3.astype(np.float32))
            for v in variants:
                if v.startswith('hyb'):        # hyb35 = v3 refined from t_start 0.35, DEV-window statistics
                    hr = np.random.default_rng([args.seed, 77, n, b0])
                    picks = [POOL[int(hr.integers(len(POOL)))] for _ in batch]
                    out[v] = (hybrid(ms, [r3[(r['y'], r['x'])] for r in batch],
                                     [D.style_vec(pr['s'], MU, SD) for _, pr in picks],
                                     args.seed * 1000 + b0 + 3, int(v[3:]) / 100), None)
            if 'ddpm_dev' in variants:
                picks = [POOL[int(rng.integers(len(POOL)))] for _ in batch]
                svs = [D.style_vec(r['s'], MU, SD) for _, r in picks]
                out['ddpm_dev'] = (ddpm(ms, svs, args.seed * 1000 + b0), [r['s'] for _, r in picks])
            if 'ddpm_own' in variants:
                out['ddpm_own'] = (ddpm(ms, [D.style_vec(r['s'], MU, SD) for r in batch], args.seed * 1000 + b0 + 1),
                                   [r['s'] for r in batch])
            if 'ddpm_none' in variants:
                out['ddpm_none'] = (ddpm(ms, [D.style_vec(None, MU, SD, drop=True) for _ in batch],
                                         args.seed * 1000 + b0 + 2), [None] * len(batch))
            for j, (r, m) in enumerate(zip(batch, ms)):
                y, x = r['y'], r['x']
                rp, rd = PT[y:y + 512, x:x + 512].astype(np.float32), DP[y:y + 512, x:x + 512].astype(np.float32)
                valid = (rp > 0) & (rd > 0)
                real_st.append(r['s'])
                pos = [(int(rng.integers(0, 385)), int(rng.integers(0, 385))) for _ in range(8)]
                pos = [(a, b) for a, b in pos if valid[a:a + 128, b:b + 128].mean() > 0.5] or [(192, 192)]
                ims = {'real': (rp, rd)}
                for v in variants:
                    if v.startswith('ddpm'):
                        (gp, gd), s_req = out[v][0][j], out[v][1][j]
                        ims[v] = (denorm(gp, LH['polyt']), denorm(gd, LH['dapi']))
                    elif v == 'v3':
                        ims[v], s_req = r3[(y, x)], None
                    elif v.startswith('hyb'):
                        ims[v], s_req = out[v][0][j], None
                    elif v == 'p2p':
                        with torch.no_grad():
                            g = G(torch.from_numpy(P.condition(m))[None].to(dev))[0].float().cpu().numpy()
                        ims[v], s_req = (denorm(g[0], LH_p2p['polyt']), denorm(g[1], LH_p2p['dapi'])), None
                    gen_st[v].append(D.measure_vec(ims[v][1], ims[v][0], m))
                    req[v].append(s_req)
                if judge is not None:
                    gt = D.fastremap.renumber(np.ascontiguousarray(m).astype(np.uint32), preserve_zero=True)[0].astype(np.int64)
                    for v, (ip, idp) in ims.items():
                        pr = judge.eval(np.stack([ip, idp], -1).astype(np.float32), channel_axis=-1, diameter=None)[0]
                        pr = pr.astype(np.int64)
                        nb = (gt.max() + 1) * (pr.max() + 1)
                        ov = np.bincount((gt * (pr.max() + 1) + pr).ravel(), minlength=nb).reshape(gt.max() + 1, pr.max() + 1)
                        r = evalkit.score(ov)
                        jt[v] += [r['all_tp50'], r['all_fp50'], r['all_fn50']]
                        jtile[v].append(r['all_AP50'])
                for v, (ip, idp) in ims.items():
                    vv = valid if v == 'real' else np.ones_like(valid)
                    a = np.stack([tile_norm(ip, vv), tile_norm(idp, vv)])
                    patches[v][n] += [a[:, py:py + 128, px:px + 128].astype(np.float16) for py, px in pos]
                if args.fig and len(figrows) < 2 and rng.random() < 0.15:
                    figrows.append({v: (tile_norm(ip, valid), tile_norm(idp, valid)) for v, (ip, idp) in ims.items()})
            print(f'callus {n}: {b0 + len(batch)}/{len(tiles)} tiles ({time.time() - t0:.0f}s)', flush=True)
    R = np.array(real_st, float)
    devS = np.array([r['s'] for _, r in POOL], float)
    res = {'n_tiles': len(R), 'stats': D.STATS, 'variants': {}}

    def ks_row(A, B):
        out = []
        for k in range(len(D.STATS)):
            a, b = A[:, k][np.isfinite(A[:, k])], B[:, k][np.isfinite(B[:, k])]
            out.append(float(ks_2samp(a, b).statistic) if len(a) > 10 and len(b) > 10 else float('nan'))
        return out

    noise = [i for i, k in enumerate(D.STATS) if 'noise' in k]
    floor = ks_row(devS, R)
    res['floor_dev_vs_heldout'] = {'ks': floor, 'median': float(np.nanmedian(floor))}
    for v in variants:
        Gs = np.array(gen_st[v], float)
        ks = ks_row(Gs, R)
        row = {'ks': ks, 'ks_median': float(np.nanmedian(ks)), 'ks_mean': float(np.nanmean(ks)),
               'n_ks_ge_0.4': int(np.sum(np.array(ks) >= 0.4)),
               'ks_noise_median': float(np.nanmedian([ks[i] for i in noise])),
               'noise_ratio_gen_over_real': {D.STATS[i]: float(np.nanmedian(Gs[:, i]) / np.nanmedian(R[:, i]))
                                             for i in noise}}
        if req[v][0] is not None:
            Q = np.array(req[v], float)
            rs = []
            for k in range(len(D.STATS)):
                ok = np.isfinite(Q[:, k]) & np.isfinite(Gs[:, k])
                rs.append(float(spearmanr(Q[ok, k], Gs[ok, k])[0]) if ok.sum() > 10 else float('nan'))
            row['spearman_requested_vs_achieved'] = rs
            row['spearman_median'] = float(np.nanmedian(rs))
        A = {n: np.stack(patches[v][n]) for n in held}
        Rp = {n: np.stack(patches['real'][n]) for n in held}
        if len(held) == 2:
            row['c2st_auc'] = float(np.mean([c2st(Rp, A, held[0], held[1]), c2st(Rp, A, held[1], held[0])]))
        res['variants'][v] = row
    print(f"\n{res['n_tiles']} held-out tiles (samples {held}); KS vs real tiles over {len(D.STATS)} statistics "
          f"(floor, real DEV vs held-out: median {res['floor_dev_vs_heldout']['median']:.2f})")
    print(f"{'variant':10s} {'KS median':>9s} {'KS mean':>8s} {'#KS>=.4':>8s} {'KS noise':>9s} {'C2ST AUC':>9s} "
          f"{'req~ach r':>9s}   noise ratio gen/real (dapi bg, dapi cell, polyt bg, polyt cell)")
    for v, r in res['variants'].items():
        nr = ' '.join(f'{x:.2f}' for x in r['noise_ratio_gen_over_real'].values())
        print(f"{v:10s} {r['ks_median']:9.2f} {r['ks_mean']:8.2f} {r['n_ks_ge_0.4']:8d} {r['ks_noise_median']:9.2f} "
              f"{r.get('c2st_auc', float('nan')):9.2f} {r.get('spearman_median', float('nan')):9.2f}   {nr}")
    if judge is not None:
        print(f'\nmask fidelity (judge {args.judge}): AP@0.5 against the tile masks, pooled and median per tile')
        res['judge'] = {'model': args.judge}
        for v, (tp, fp, fn) in jt.items():
            res['judge'][v] = {'pooled_AP50': float(tp / max(tp + fp + fn, 1)), 'median_tile_AP50': float(np.median(jtile[v])),
                               'tp': int(tp), 'fp': int(fp), 'fn': int(fn)}
            print(f"  {v:10s} pooled {res['judge'][v]['pooled_AP50']:.3f}  median tile {res['judge'][v]['median_tile_AP50']:.3f}")
    if args.out_json:
        json.dump(res, open(args.out_json, 'w'), indent=1)
        print('wrote', args.out_json)
    if args.fig and figrows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        cols = list(figrows[0])
        fig, ax = plt.subplots(2 * len(figrows), len(cols), figsize=(3.2 * len(cols), 6.4 * len(figrows)))
        for i, fr in enumerate(figrows):
            for j, v in enumerate(cols):
                for c, cname in enumerate(('PolyT', 'DAPI')):
                    a = ax[2 * i + c, j]
                    a.imshow(np.clip(fr[v][c], 0, 1), cmap='gray')
                    a.set_title(f'{v} {cname}', fontsize=9)
                    a.axis('off')
        fig.tight_layout()
        fig.savefig(args.fig, dpi=80)
        print('figure (LOCAL ONLY, shows real data):', args.fig)

if args.masks_from:
    import demo_render
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.basename(args.out.rstrip('/'))
    LHD = {n: lohi(n) for n in DEVS}
    man_in = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(args.masks_from, 'manifest.jsonl'))}
    files = sorted(glob.glob(os.path.join(args.masks_from, '*_masks.tif')))
    rng = np.random.default_rng(args.seed)
    man = open(os.path.join(args.out, 'manifest.jsonl'), 'w')
    cand = open(os.path.join(args.out, 'candidates.jsonl'), 'w')
    t0 = time.time()
    for i, f in enumerate(files):
        sid_in = os.path.basename(f)[:-len('_masks.tif')]
        mask = tifffile.imread(f).astype(np.int32)
        n, r = POOL[int(rng.integers(len(POOL)))]
        if args.hybrid > 0:
            src_img = tifffile.imread(os.path.join(args.masks_from, f'{sid_in}_img.tif')).astype(np.float32)
            (gp, gd), = hybrid([mask], [(src_img[0], src_img[1])], [D.style_vec(r['s'], MU, SD)],
                               args.seed * 100000 + i, args.hybrid)
        else:
            (gp, gd), = ddpm([mask], [D.style_vec(r['s'], MU, SD)], args.seed * 100000 + i)
            gp, gd = denorm(gp, LHD[n]['polyt']), denorm(gd, LHD[n]['dapi'])
        polyt = np.clip(gp, 0, 65535).astype(np.uint16)
        dapi = np.clip(gd, 0, 65535).astype(np.uint16)
        sid = f'{tag}_{i:05d}'
        tifffile.imwrite(os.path.join(args.out, f'{sid}_img.tif'), np.stack([polyt, dapi]), compression='zlib')
        tifffile.imwrite(os.path.join(args.out, f'{sid}_masks.tif'), mask.astype(np.uint16), compression='zlib')
        src = man_in.get(sid_in, {})
        man.write(json.dumps({'id': sid, 'mask_from': sid_in, 'source': src.get('source'), 'box': src.get('box'),
                              'n_cells': int(len(np.unique(mask)) - 1),
                              'renderer': f'v3+gen_ddpm_sdedit{args.hybrid}' if args.hybrid > 0 else 'gen_ddpm',
                              'model': args.model,
                              'style_window': [n, r['y'], r['x']], 'steps': args.steps, 'eta': args.eta,
                              'seed': args.seed * 100000 + i}) + '\n')
        st = demo_render.measure(dapi.astype(np.float32), polyt.astype(np.float32), mask)
        cand.write(json.dumps({'i': i, 'source': src.get('source'), 'stats': {k: float(v) for k, v in st.items()
                                                                            if np.isscalar(v)}, 'accept': True}) + '\n')
        if (i + 1) % 50 == 0:
            print(f'{i + 1}/{len(files)} ({time.time() - t0:.0f}s)', flush=True)
    man.close()
    cand.close()
    print('wrote', len(files), 'pairs to', args.out)
