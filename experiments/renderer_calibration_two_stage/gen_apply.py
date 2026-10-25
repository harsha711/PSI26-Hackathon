"""Apply the mask-conditioned appearance model (gen_pix2pix.py) and check it.

1. --check: on held-out real samples (default spares 6, 10), generate images from the REAL masks and compare with the
   real images (per-crop Pearson correlation and mean abs error, per channel), and write a side-by-side figure.
2. --masks-from DIR: generate [PolyT, DAPI] for every *_masks.tif in DIR (e.g. synth_v3_tissue: the same crops as
   synth_v2b_*), write a dataset in build_synth_dataset.py format to --out, and save each crop's demo_render.measure
   statistics in candidates.jsonl (so compare_sets-style KS checks against real crops work unchanged).

usage: python -I gen_apply.py --model gen_runs/p2p_v1/G.pt --data real_dev --check --fig out.png
       python -I gen_apply.py --model gen_runs/p2p_v1/G.pt --masks-from data/synth_v3_tissue --out data/synth_gen_tissue
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import tifffile
import torch

sys.argv, _argv = sys.argv[:1], sys.argv  # gen_pix2pix parses its own args at import; give it a dummy set
sys.argv += ['--data', '.', '--out', '.']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_pix2pix as P  # noqa: E402
import demo_render  # noqa: E402
sys.argv = _argv

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--data', default='real_dev')
p.add_argument('--heldout', default='6,10')
p.add_argument('--check', action='store_true')
p.add_argument('--fig', default='')
p.add_argument('--masks-from', default='')
p.add_argument('--out', default='')
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
dev = torch.device('cuda')
G = P.UNet().to(dev)
G.load_state_dict(torch.load(args.model, map_location=dev)['G'])
G.eval()  # dropout off; appearance variety comes from the mask


@torch.no_grad()
def generate(mask):
    c = torch.from_numpy(P.condition(mask))[None].to(dev)
    return G(c)[0].float().cpu().numpy()  # (2, H, W) in [0, 1.5]: PolyT, DAPI


if args.check:
    rng = np.random.default_rng(args.seed)
    rows, panels = [], []
    for n in [int(s) for s in args.heldout.split(',')]:
        z = np.load(os.path.join(args.data, f'callus_{n}_f3.npz'))
        m = z['mask']
        real = np.stack([P.norm_channel(z['polyt'], m > 0)[0], P.norm_channel(z['dapi'], m > 0)[0]])
        S, k = 512, 0
        for y in range(0, m.shape[0] - S + 1, S):
            for x in range(0, m.shape[1] - S + 1, S):
                mc = m[y:y + S, x:x + S]
                if (mc > 0).mean() < 0.3:
                    continue
                g, r = generate(mc), real[:, y:y + S, x:x + S]
                fg = mc > 0
                rows.append([n] + [float(np.corrcoef(g[i][fg], r[i][fg])[0, 1]) for i in (0, 1)]
                            + [float(np.abs(g[i][fg] - r[i][fg]).mean()) for i in (0, 1)])
                if k < 2 and rng.random() < 0.3:
                    panels.append((r, g, mc))
                    k += 1
    a = np.array(rows)
    print(f'held-out crops {len(a)} (samples {args.heldout}); generated vs real, inside cells:')
    print(f'  PolyT correlation median {np.median(a[:, 1]):.2f}, DAPI {np.median(a[:, 2]):.2f}; '
          f'mean abs error PolyT {np.median(a[:, 3]):.3f}, DAPI {np.median(a[:, 4]):.3f} (images in p1..p99.5 units)')
    if args.fig and panels:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(panels), 4, figsize=(16, 4 * len(panels)))
        for i, (r, g, mc) in enumerate(panels):
            for j, (im, t) in enumerate([(r[0], 'real PolyT'), (g[0], 'generated PolyT'), (r[1], 'real DAPI'),
                                         (g[1], 'generated DAPI')]):
                ax[i, j].imshow(np.clip(im, 0, 1), cmap='gray')
                ax[i, j].set_title(t)
                ax[i, j].axis('off')
        fig.tight_layout()
        fig.savefig(args.fig, dpi=70)
        print('figure', args.fig)

if args.masks_from:
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.basename(args.out.rstrip('/'))
    man_in = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(args.masks_from, 'manifest.jsonl'))}
    demo_render.SMALL, demo_render.LARGE = 40 * 4 / 3, 80 * 4 / 3   # statistics at 3x, as calibrate_synth.py
    man, cand = open(os.path.join(args.out, 'manifest.jsonl'), 'w'), open(os.path.join(args.out, 'candidates.jsonl'), 'w')
    for i, f in enumerate(sorted(glob.glob(os.path.join(args.masks_from, '*_masks.tif')))):
        sid_in = os.path.basename(f)[:-len('_masks.tif')]
        mask = tifffile.imread(f).astype(np.int32)
        g = generate(mask)
        polyt = (2000 + 20000 * g[0]).astype(np.uint16)     # camera-like offset + range; Cellpose normalises per image
        dapi = (2000 + 8000 * g[1]).astype(np.uint16)
        sid = f'{tag}_{i:05d}'
        tifffile.imwrite(os.path.join(args.out, f'{sid}_img.tif'), np.stack([polyt, dapi]), compression='zlib')
        tifffile.imwrite(os.path.join(args.out, f'{sid}_masks.tif'), mask.astype(np.uint16), compression='zlib')
        src = man_in.get(sid_in, {})
        man.write(json.dumps({'id': sid, 'mask_from': sid_in, 'source': src.get('source'), 'box': src.get('box'),
                              'n_cells': int(len(np.unique(mask)) - 1), 'renderer': 'gen_pix2pix',
                              'model': args.model}) + '\n')
        st = demo_render.measure(dapi.astype(np.float32), polyt.astype(np.float32), mask)
        cand.write(json.dumps({'i': i, 'source': src.get('source'), 'stats': {k: float(v) for k, v in st.items()
                                                                            if np.isscalar(v)}, 'accept': True}) + '\n')
    print('wrote', i + 1, 'pairs to', args.out)
