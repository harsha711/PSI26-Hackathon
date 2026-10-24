"""Apply the fixed tissue-edge association ablation to an existing v3 pair set.

Images change; masks are copied byte for byte. Input/output pairs retain order.
No real images or masks are read.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edge_assoc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.input, '*_img.tif')))
    if len(files) != 300:
        raise ValueError(f'expected 300 input pairs, found {len(files)}')
    with open(os.path.join(a.out, 'manifest.jsonl'), 'w') as man:
        for i, img_path in enumerate(files):
            stem = img_path[:-len('_img.tif')]
            mask_path = stem + '_masks.tif'
            img, mask = tifffile.imread(img_path), tifffile.imread(mask_path)
            if img.shape[0] != 2 or img.shape[1:] != mask.shape:
                raise ValueError(f'shape mismatch: {img_path}')
            out_stem = os.path.join(a.out, f'{os.path.basename(a.out)}_{i:05d}')
            out_img = img.copy()
            out_img[0] = edge_assoc.apply(img[0], mask, 0.12)  # PolyT
            out_img[1] = edge_assoc.apply(img[1], mask, 0.20)  # DAPI
            tifffile.imwrite(out_stem + '_img.tif', out_img, compression='zlib')
            shutil.copyfile(mask_path, out_stem + '_masks.tif')
            man.write(json.dumps({'id': os.path.basename(out_stem), 'source_pair': os.path.basename(stem),
                                  'edge_assoc': {'polyt': 0.12, 'dapi': 0.20, 'length': 3.0}}) + '\n')
            if (i + 1) % 50 == 0:
                print(f'{i + 1}/{len(files)} pairs', flush=True)
    print(f'wrote {len(files)} pairs to {a.out}', flush=True)


if __name__ == '__main__':
    main()
