"""Pre-build evalkit caches so training and scoring stop re-reading the 12000^2 TIFFs.

Reads each source TIFF once: validation samples get compressed native ground truth plus 3x/6x
images (6x derived from 3x); development samples get 3x masks and 3x images.

usage (on the VM, in tmux): ~/venvs/psi/bin/python -I scripts/warm_cache.py --val 1,2 --dev 9,3,4
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--val', default='1,2')
p.add_argument('--dev', default='9,3,4')
p.add_argument('--channels', default='polyt,dapi')
args = p.parse_args()
t0 = time.time()


def log(*a):
    print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)


for n in [int(s) for s in args.val.split(',') if s]:
    evalkit.gt_native(n)
    log('gt', n)
    for c in args.channels.split(','):
        x3 = evalkit.load_image(n, c, 3)
        H, W = x3.shape
        evalkit._cached(f'{evalkit.CACHE}/img_callus_{n}_{c}_f6.npy',
                        lambda: x3.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3)))
        log('img', n, c, '3x+6x')
for n in [int(s) for s in args.dev.split(',') if s]:
    evalkit.load_mask(n, 3)
    log('mask 3x', n)
    for c in args.channels.split(','):
        evalkit.load_image(n, c, 3)
        log('img', n, c, '3x')
log('done')
