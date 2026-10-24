"""Transcript-density channel for the team evalkit (imported by train_arms_v3.py / eval_test_v3.py).

Adds channels 'tx' and 'polyt+tx' to evalkit.load_image by patching it in place, so evalkit.run_eval and
real_crops pick them up unchanged. 'tx' = smoothed count image of ALL detected transcripts from the UNFILTERED
MERSCOPE file (the filtered file keeps only transcripts under the manual masks, which would leak the labels).
Smoothing is 6 native px (sigma 1.5 px at 4x, 2 px at 3x), as for the synthetic transcripts.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import evalkit

_load_image = evalkit.load_image
SIGMA_NATIVE = 6.0


def tx_density(n, f, root=evalkit.ROOT):
    def make():
        H, W = evalkit.mask_memmap(n, root).shape
        tx = pd.read_csv(f'{root}/data/callus_{n}_transcripts_merscope.txt', sep='\t', usecols=['x', 'y'])
        yi = np.clip((tx.y.values / f).astype(int), 0, H // f - 1)
        xi = np.clip((tx.x.values / f).astype(int), 0, W // f - 1)
        img = np.zeros((H // f, W // f), np.float32)
        np.add.at(img, (yi, xi), 1)
        return ndi.gaussian_filter(img, SIGMA_NATIVE / f)
    return evalkit._cached(f'{evalkit.CACHE}/img_callus_{n}_tx_f{f}.npy', make)


def load_image(n, channels, f, root=evalkit.ROOT):
    if 'tx' not in channels.split('+'):
        return _load_image(n, channels, f, root)
    x = [tx_density(n, f, root) if c == 'tx' else _load_image(n, c, f, root) for c in channels.split('+')]
    return np.stack(x, axis=-1) if len(x) > 1 else x[0]


evalkit.load_image = load_image
