"""Stage-1 warm-up pairs from OTHER organs' real labelled images + synthetic pairs, in the layout train_arms_v3.py reads
({id}_img.tif = (2, 512, 512) uint16 with the stain in channel 0, {id}_masks.tif, manifest.jsonl).

Each organ is rescaled so its median cell area matches callus at the 3x training scale (median areas are measured on
cells lying fully inside sampled windows). Callus images are never used here (stage 2 trains on them separately).
Readers: memmap where possible, else tifffile zarr stores, read in row bands (the leaf masks are 16 GB when decoded).

usage (on the VM): ~/venvs/dino/bin/python -I build_multiorgan.py --out ~/psi_work/data/organs
                   ~/venvs/dino/bin/python -I build_multiorgan.py --synth-src ~/psi_work/data/refined_v1_sections \
                       --synth-n 600 --out ~/psi_work/data/syn3x
"""
import argparse
import glob
import json
import os

import cv2
import fastremap
import numpy as np
import tifffile
import zarr

D = '/srv/hackathon-data'
T = 512
p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--synth-src', default='', help='refined synthetic set at 4x: rescale by 4/3 to 3x, crop 512')
p.add_argument('--synth-n', type=int, default=600)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(args.seed)


def arr(path, level_z=None):
    """2D (or 3D) array-like supporting slicing without decoding the whole file"""
    t = tifffile.TiffFile(path)
    if t.pages[0].is_memmappable:
        return tifffile.memmap(path, mode='r')
    return zarr.open(t.aszarr(), mode='r')


def to_u16(x):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, [1, 99.9])
    return np.clip((x - lo) / max(hi - lo, 1e-6) * 50000, 0, 65535).astype(np.uint16)


def median_area(get_mask, H, W, n=6, win=2048):
    areas = []
    for _ in range(n):
        y, x = rng.integers(0, max(H - win, 1)), rng.integers(0, max(W - win, 1))
        m = np.asarray(get_mask(y, x, win)).astype(np.int64)
        if m.max() == 0:
            continue
        edge = np.unique(np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]))
        c = np.bincount(m.ravel())
        c[edge] = 0
        c[0] = 0
        areas += list(c[c > 0])
    return float(np.median(areas)) if areas else np.nan


rows = []


def write(img, msk, organ, src):
    msk = fastremap.renumber(msk.astype(np.uint32), preserve_zero=True)[0]
    i = f'{len(rows):05d}'
    tifffile.imwrite(f'{args.out}/{i}_img.tif', np.stack([to_u16(img), np.zeros_like(img, np.uint16)]))
    tifffile.imwrite(f'{args.out}/{i}_masks.tif', msk.astype(np.uint16 if msk.max() < 65535 else np.uint32))
    rows.append(dict(id=i, organ=organ, source=src, cells=int(msk.max())))


if args.synth_src:
    files = sorted(glob.glob(f'{args.synth_src}/*_img.tif'))[:args.synth_n]
    for f in files:
        img = tifffile.imread(f)[0].astype(np.float32)
        m = tifffile.imread(f.replace('_img.tif', '_masks.tif')).astype(np.float32)
        s = int(round(img.shape[0] * 4 / 3))
        img = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)
        m = cv2.resize(m, (s, s), interpolation=cv2.INTER_NEAREST)
        y, x = rng.integers(0, s - T + 1, 2)
        write(img[y:y + T, x:x + T], m[y:y + T, x:x + T], 'synthetic', os.path.basename(f))
else:
    cm = tifffile.memmap(f'{D}/callus/masks/callus_9_masks.tif', mode='r')
    med_c = median_area(lambda y, x, w: cm[y:y + w, x:x + w], *cm.shape)
    print(f'callus median cell area {med_c:.0f} native px^2 (trained at 3x)', flush=True)
    # organ -> (image path pattern, mask path pattern, crops wanted)
    plan = {
        'leaf': ('leaf/images/leaf_{}_polyt.tif', 'leaf/masks/leaf_{}_masks.tif', [1, 2], 120),
        'im': ('im/images/im_{}_cellwall.tif', 'im/masks/im_{}_masks.tif', list(range(1, 15)), 80),
        'sam': ('sam/images/sam_{}_cellwall.tif', 'sam/masks/sam_{}_masks.tif', [1, 2], 40),
        'nodule': ('nodule/images/nodule_{}_dapi_cellwall.tif', 'nodule/masks/nodule_{}_masks.tif', [1, 2, 3], 40),
        'root': ('root/images/root_{}_cellwall_stack.tif', 'root/masks/root_{}_masks.tif', [1, 3, 4, 5, 6], 40),
    }
    for organ, (ip, mp, ids, want) in plan.items():
        per = max(want // len(ids), 1)
        got = 0
        for n in ids:
            I, M = arr(f'{D}/{ip.format(n)}'), arr(f'{D}/{mp.format(n)}')
            stack = organ == 'root'
            zs = [int(M.shape[0] * q) for q in (0.35, 0.5, 0.65)] if stack else [None]
            H, W = M.shape[-2:]

            def get(y, x, w, z=None, A=M):
                return A[z, y:y + w, x:x + w] if z is not None else A[y:y + w, x:x + w]
            med = median_area(lambda y, x, w: get(y, x, w, zs[0]), H, W)
            if not np.isfinite(med):
                continue
            s = 3 * np.sqrt(med / med_c)  # native px per training px
            win = int(round(T * s))
            k, tries = 0, 0
            while k < per and tries < per * 15:
                tries += 1
                z = zs[rng.integers(len(zs))]
                y, x = rng.integers(0, max(H - win, 1)), rng.integers(0, max(W - win, 1))
                m = np.asarray(get(y, x, win, z)).astype(np.float32)
                if m.shape[0] < win // 2 or m.shape[1] < win // 2:
                    continue
                m = cv2.resize(m, (T, T), interpolation=cv2.INTER_NEAREST)
                if (m > 0).mean() < 0.3 or len(np.unique(m)) < 6:
                    continue
                im = np.asarray(get(y, x, win, z, I)).astype(np.float32)
                if im.ndim == 3:  # nodule_1 is RGB: use the mean of its channels
                    im = im.mean(-1)
                im = cv2.resize(im, (T, T), interpolation=cv2.INTER_AREA)
                write(im, m, organ, f'{organ}_{n}' + (f'_z{z}' if z is not None else ''))
                k += 1
            got += k
            print(f'{organ}_{n}: median cell {med:.0f} px^2 -> {s:.2f} native px per training px, {k} crops', flush=True)
        print(f'== {organ}: {got} crops', flush=True)
with open(f'{args.out}/manifest.jsonl', 'w') as fh:
    fh.writelines(json.dumps(r) + '\n' for r in rows)
print(f'wrote {len(rows)} pairs to {args.out}', flush=True)
