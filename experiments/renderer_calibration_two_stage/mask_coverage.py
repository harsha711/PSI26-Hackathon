"""mask_coverage.py -- do the hand-drawn callus masks cover the tissue? (Sat Oct 24, ~2:50 pm; for the slides, after the
organizers' representative asked to "check if masks and area covered").

Per sample (3x laptop caches of DEV 9, 3, 4 and spares 6, 10; never validation or test), PolyT (cytoplasm stain) and DAPI:
  * tissue region = masks closed by a radius-3 disk with holes < 2000 px filled; internal gaps = tissue minus masks;
  * signal = image smoothed (Gaussian sigma 2) above bg + 0.5 * (q75 - bg): bg = median of pixels > 30 px outside the
    tissue (> 10 px if too few), q75 = 75th percentile inside masks (bright cytoplasm; vacuolated interiors are dark).
    A first version used bg + 5 * noise (MAD), but bright material away from the tissue inflated the noise (sample 4
    PolyT: 8,000 counts) and no pixel passed. The 0.3 threshold is reported as a sensitivity check;
  * where the signal lies: inside masks, 1-3 px outside, 4-10 px outside, > 10 px from any mask;
  * unannotated signal blobs: connected signal regions > 10 px from any mask with area >= 300 px (about one medium cell at
    3x), count and area relative to the masked area;
  * the same share restricted to pixels within 30 px of the tissue: PolyT has a smooth background glow beside the tissue
    in some samples (4, 10; checked visually, LOCALONLY figure), which the whole-image share counts as signal.
Zero pixels (mosaic padding) are excluded everywhere. Prints a markdown table; --out writes JSON.
usage: python -I mask_coverage.py --data ~/Documents/psi/localwork/real_dev [--out coverage.json]
"""
import argparse
import json
import os

import numpy as np
from scipy import ndimage as ndi

FORBIDDEN = {1, 2, 5, 7, 8, 11}


def coverage(mask, img, closed, d_out, frac=0.5):
    valid = img > 0
    fg = mask > 0
    sm = ndi.gaussian_filter(img.astype(np.float32), 2.0)
    far = valid & ~closed & (ndi.distance_transform_edt(~closed) > 30)
    if far.sum() < 10000:
        far = valid & ~closed & (d_out > 10)
    bg = float(np.median(sm[far]))
    q75 = float(np.percentile(sm[fg & valid], 75))
    out = {'bg': bg, 'q75_in_masks': q75}
    for f in (frac, 0.3):
        thr = bg + f * (q75 - bg)
        sig = valid & (sm > thr)
        n_sig = int(sig.sum())
        zones = {'inside_masks': sig & fg, 'out_1_3px': sig & ~fg & (d_out <= 3),
                 'out_4_10px': sig & ~fg & (d_out > 3) & (d_out <= 10), 'beyond_10px': sig & ~fg & (d_out > 10)}
        share = {k: float(v.sum() / max(n_sig, 1)) for k, v in zones.items()}
        near = sig & (ndi.distance_transform_edt(~closed) <= 30)
        share['inside_masks_near_tissue'] = float((near & fg).sum() / max(near.sum(), 1))
        lab, n = ndi.label(zones['beyond_10px'])
        sizes = np.bincount(lab.ravel())[1:] if n else np.zeros(0, int)
        big = sizes[sizes >= 300]
        out[f'thr{f}'] = {'threshold': thr, 'signal_px': n_sig, 'signal_share': share,
                          'mask_px_without_signal': float((fg & valid & ~sig).sum() / max((fg & valid).sum(), 1)),
                          'unannotated_blobs_ge300px': int(len(big)),
                          'unannotated_blob_area_vs_masks': float(big.sum() / max(fg.sum(), 1))}
    return out


def main():
    from skimage.morphology import disk, remove_small_holes
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--samples', default='9,3,4,6,10')
    p.add_argument('--out', default='')
    a = p.parse_args()
    samples = [int(s) for s in a.samples.split(',')]
    assert not set(samples) & FORBIDDEN, 'validation/test samples are off limits'
    out = {}
    for n in samples:
        with np.load(os.path.join(a.data, f'callus_{n}_f3.npz')) as z:
            mask, polyt, dapi = z['mask'], z['polyt'], z['dapi']
        fg = mask > 0
        closed = ndi.binary_closing(fg, structure=disk(3)) | fg
        closed = remove_small_holes(closed, area_threshold=2000)
        d_out = ndi.distance_transform_edt(~fg)
        valid = polyt > 0
        r = {'n_cells': int(len(np.unique(mask)) - 1), 'image_px_valid': int(valid.sum()),
             'mask_share_of_image': float((fg & valid).sum() / max(valid.sum(), 1)),
             'internal_gap_share_of_tissue': float((closed & ~fg).sum() / max(closed.sum(), 1))}
        r['polyt'] = coverage(mask, polyt, closed, d_out)
        r['dapi'] = coverage(mask, dapi, closed, d_out)
        out[n] = r
        print(f'sample {n} done', flush=True)
        del mask, polyt, dapi, closed, d_out
    print('\n| Sample | Cells | Masks / image | Internal gaps / tissue | PolyT signal inside masks | 1-3 px outside | '
          '4-10 px | > 10 px | Unannotated blobs >= 300 px (area vs masks) | PolyT inside masks, within 30 px of tissue | '
          'DAPI inside masks |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for n, r in out.items():
        c = r['polyt']['thr0.5']
        s = c['signal_share']
        print(f"| {n} | {r['n_cells']} | {r['mask_share_of_image']:.0%} | {r['internal_gap_share_of_tissue']:.1%} | "
              f"{s['inside_masks']:.1%} | {s['out_1_3px']:.1%} | {s['out_4_10px']:.1%} | {s['beyond_10px']:.1%} | "
              f"{c['unannotated_blobs_ge300px']} ({c['unannotated_blob_area_vs_masks']:.1%}) | "
              f"{s['inside_masks_near_tissue']:.1%} | {r['dapi']['thr0.5']['signal_share']['inside_masks']:.1%} |")
    print('\nSensitivity and DAPI: signal inside masks at threshold 0.5 / 0.3; mask pixels below the PolyT threshold (dark interiors):')
    for n, r in out.items():
        pi = [r['polyt'][k]['signal_share']['inside_masks'] for k in ('thr0.5', 'thr0.3')]
        di = [r['dapi'][k]['signal_share']['inside_masks'] for k in ('thr0.5', 'thr0.3')]
        print(f"  {n}: PolyT {pi[0]:.1%} / {pi[1]:.1%}; DAPI {di[0]:.1%} / {di[1]:.1%}; "
              f"PolyT-dark mask pixels {r['polyt']['thr0.5']['mask_px_without_signal']:.1%}")
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
