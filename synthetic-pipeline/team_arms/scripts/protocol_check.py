"""Same adit_v3 predictions (validation 1+2), scored under different common protocols. Formula always TP/(TP+FP+FN)."""
import sys, numpy as np, tifffile
sys.path.insert(0, "scripts")
import evalkit

def counts(ov, keep_t=None, keep_p=None):
    at, ap_ = ov.sum(1)[1:], ov.sum(0)[1:]
    ht, hp = at > 0, ap_ > 0
    if keep_t is not None: ht &= keep_t
    if keep_p is not None: hp &= keep_p
    inter = ov[1:, 1:]
    it, ip = np.nonzero(inter)
    iou = inter[it, ip] / (at[it] + ap_[ip] - inter[it, ip])
    s = iou >= 0.5
    mt = np.zeros(len(at), bool); mp = np.zeros(len(ap_), bool)
    mt[it[s]] = True; mp[ip[s]] = True
    return int((mt & ht).sum()), int((hp & ~mp).sum()), int((ht & ~mt).sum())

def ov_of(g, p):
    g = g.astype(np.int64); p = p.astype(np.int64); pm = int(p.max())
    return np.bincount((g * (pm + 1) + p).ravel(), minlength=(int(g.max()) + 1) * (pm + 1)).reshape(-1, pm + 1)

ap = lambda t, f, n: t / max(t + f + n, 1)
# from ~/psi_work, after adit_v3 predict.py outputs are in adit_v3_check/
res = {k: [0, 0, 0] for k in ("native whole (ours)", "medium+large cells only", "3x downsampled masks", "512px tiles (3x), mean")}
tile_aps = []
for n in (1, 2):
    pred = tifffile.imread(f"adit_v3_check/callus_{n}_pred.tif")
    ov = evalkit.overlap(evalkit.mask_memmap(n), pred, 1)
    for k, c in zip(("native whole (ours)",), [counts(ov)]):
        res[k] = [a + b for a, b in zip(res[k], c)]
    at, ap_ = ov.sum(1)[1:], ov.sum(0)[1:]
    c = counts(ov, at >= 5000, ap_ >= 5000)
    res["medium+large cells only"] = [a + b for a, b in zip(res["medium+large cells only"], c)]
    g3 = evalkit.load_mask(n, 3); p3 = pred[::3, ::3][:g3.shape[0], :g3.shape[1]]
    c = counts(ov_of(g3, p3))
    res["3x downsampled masks"] = [a + b for a, b in zip(res["3x downsampled masks"], c)]
    for y in range(0, g3.shape[0] - 511, 512):
        for x in range(0, g3.shape[1] - 511, 512):
            gt_t, pr_t = g3[y:y+512, x:x+512], p3[y:y+512, x:x+512]
            if len(np.unique(gt_t)) - 1 < 10: continue
            t, f, m = counts(ov_of(np.unique(gt_t, return_inverse=True)[1].reshape(gt_t.shape), np.unique(pr_t, return_inverse=True)[1].reshape(pr_t.shape)))
            tile_aps.append(ap(t, f, m))
for k in ("native whole (ours)", "medium+large cells only", "3x downsampled masks"):
    t, f, m = res[k]
    print(f"{k:28s} AP50={ap(t, f, m):.3f}  F1={2*t/(2*t+f+m):.3f}  precision={t/max(t+f,1):.3f}  recall={t/max(t+m,1):.3f}", flush=True)
lbl = "512px tiles (3x), mean"
q = sorted(tile_aps)[-len(tile_aps)//4:]
print(f"{lbl:28s} AP50={np.mean(tile_aps):.3f} over {len(tile_aps)} tiles with >= 10 GT cells; best quarter of tiles: {np.mean(q):.3f}", flush=True)
