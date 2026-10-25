"""T4 speed check for Cellpose-SAM on one callus crop: inference (bf16 vs fp32, two scales)
and a short fine-tune (batch 1 vs 4). Development sample only.

usage: python -I bench_cellpose.py <polyt.tif> <masks.tif> <out_dir>
"""
import json
import os
import sys
import time

import numpy as np
import tifffile
import torch
from cellpose import metrics, models, train

img_path, mask_path, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
img = tifffile.memmap(img_path, mode='r')
msk = tifffile.memmap(mask_path, mode='r')
H, W = img.shape

# 4096 px crop centred on the labelled tissue
ys, xs = np.nonzero(np.asarray(msk[::64, ::64]) > 0)
S = 4096
y0 = int(np.clip(ys.mean() * 64 - S // 2, 0, H - S))
x0 = int(np.clip(xs.mean() * 64 - S // 2, 0, W - S))
crop = np.asarray(img[y0:y0 + S, x0:x0 + S], dtype=np.float32)
gt = np.asarray(msk[y0:y0 + S, x0:x0 + S]).astype(np.int32)


def down(a, f):
    return a.reshape(a.shape[0] // f, f, a.shape[1] // f, f).mean(axis=(1, 3))


def down_lab(m, f):
    return np.ascontiguousarray(m[f // 2::f, f // 2::f])


res = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'crop_yx_size': [y0, x0, S]}


def log(key, val):
    res[key] = val
    print(key, json.dumps(val), flush=True)
    with open(f'{out_dir}/bench.json', 'w') as f:
        json.dump(res, f, indent=1)


t = time.time()
models.CellposeModel(gpu=True)  # triggers the one-time weight download
log('model_load_incl_download_sec', round(time.time() - t, 1))

for bf16 in (True, False):
    model = models.CellposeModel(gpu=True, use_bfloat16=bf16)
    model.eval(down(crop, 4)[:256, :256])  # warm-up
    for f in (4, 2):
        x, y = down(crop, f), down_lab(gt, f)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        masks = model.eval(x, diameter=None)[0]
        torch.cuda.synchronize()
        dt = time.time() - t
        ap = metrics.average_precision([y], [masks.astype(np.int32)], threshold=[0.5, 0.75])[0][0]
        log(f'infer_bf16={bf16}_down={f}', {
            'shape': list(x.shape), 'sec': round(dt, 2), 'sec_per_Mpx': round(dt / (x.size / 1e6), 2),
            'peak_gpu_GB': round(torch.cuda.max_memory_allocated() / 1e9, 2),
            'n_pred': int(masks.max()), 'n_gt_in_crop': int(len(np.unique(y)) - 1),
            'AP50_crop': round(float(ap[0]), 3), 'AP75_crop': round(float(ap[1]), 3)})
    del model
    torch.cuda.empty_cache()

# short fine-tune on 4 tiles of the 4x-downsampled crop (timing only)
x4, y4 = down(crop, 4), down_lab(gt, 4)
tiles_x = [x4[i:i + 512, j:j + 512] for i in (0, 512) for j in (0, 512)]
tiles_y = [y4[i:i + 512, j:j + 512] for i in (0, 512) for j in (0, 512)]
for bs in (1, 4):
    model = models.CellposeModel(gpu=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    path, tr_loss, _ = train.train_seg(model.net, train_data=tiles_x, train_labels=tiles_y,
                                       n_epochs=3, nimg_per_epoch=32, batch_size=bs,
                                       min_train_masks=1, save_path=out_dir, model_name=f'bench_bs{bs}')
    torch.cuda.synchronize()
    dt = time.time() - t
    log(f'train_bs={bs}', {
        'images_seen': 96, 'sec': round(dt, 1), 'sec_per_image': round(dt / 96, 3),
        'est_hours_200img_100ep': round(dt / 96 * 200 * 100 / 3600, 2),
        'peak_gpu_GB': round(torch.cuda.max_memory_allocated() / 1e9, 2),
        'loss_first_last': [round(float(tr_loss[0]), 4), round(float(tr_loss[-1]), 4)]})
    if os.path.exists(path):
        os.remove(path)  # benchmark checkpoint, not needed
    del model
    torch.cuda.empty_cache()
print('done', flush=True)
