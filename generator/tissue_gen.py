#!/usr/bin/env python3
"""Recursive-division plant tissue generator -> 2D cell label masks (team 4, PSI 2026).

    lab, used = generate_tissue(rng, shape=(2048, 2048), params=None)   # uint32, 0 = bg
    p = sample_params(rng)                                              # dict (JSON-able)

Scale: pixels of the team's 4x-downsampled working scale (median cell ~30 px, giants
150-400 px).  Pipeline (pure numpy/scipy/cv2, ~1-3 s per 2048^2 mask on one core):

 1. Outline  procedural "club": noisy super-ellipse head + curved, tapered stalk, smooth
             union (fillet) + boundary noise.  outline='real' uses the warped foreground of a
             DEV callus mask (and its measured size/orientation fields; see tissue_qc.py prep).
 2. Fields   target cell diameter D(x): dense small-cell core, giant cells at the head
             periphery, stalk files, optional narrow vascular strand fanning into the head;
             local growth axis + anisotropy (nematic field); smooth lognormal regional noise.
 3. Divide   shared-vertex polygon mesh.  A cell divides while A > pi/4 D(x)^2 * LN(0, s).
             The new wall is a straight chord through the centroid (Errera's rule); its angle
             is drawn stochastically, P ~ exp(-beta (L/Lmin - 1)) (Besson & Dumais 2011),
             with L measured in the local anisotropic metric (so stalk cells form files along
             the axis) and penalised when it would land on an existing junction (no 4-way
             junctions).  Neighbours get the new vertex inserted into their shared wall.
 4. Physics  vertex model: wall line tension + turgor / area elasticity, scale-free gradient
             descent -> T-junctions relax to ~120 deg Y-junctions and outer walls bulge
             (scalloped outline).  Walls then bow by Laplace's law (sagitta = dP l^2 / 8T)
             and the whole sheet gets a mild smooth elastic warp.
 5. Raster   cv2.fillPoly, every label one 4-connected component, no holes, consecutive.

CLI:  python -I tissue_gen.py --n 50 --out ~/psi_work/tissue/masks   (zlib TIFF + JSON each)
"""
import argparse
import itertools
import json
import os
import time

import cv2
import numpy as np
from scipy import ndimage

cv2.setNumThreads(1)

G = 4             # grid step (px) of the outline / field rasters
PAD = 96          # tissue may extend this far outside the frame
S_OUT = 5.0       # outline vertex spacing (px)
A_MIN = 50.0      # cells smaller than 2*A_MIN never divide
D_MAX = 480.0     # cap on the target diameter (px); real 4x max cell ~250-400 px
REAL_DIR = os.path.expanduser('~/psi_work/tissue/real_ds4')


# ----------------------------------------------------------------------------- params
def sample_params(rng):
    u = rng.uniform
    nh = 6
    p = {
        'outline': 'procedural',
        'rot_deg': u(0, 360),
        'head_r': u(550, 1150),            # head half-width, px (real 4x: ~650-1400)
        'head_aspect': u(0.6, 1.0),        # head height / width
        'head_square': u(2.0, 3.2),        # super-ellipse exponent
        'head_harm': [[float(rng.normal(0, 0.10 / (k + 1))), float(u(0, 2 * np.pi))]
                      for k in range(2, 2 + nh)],
        'center_jitter': [u(-0.12, 0.12), u(-0.12, 0.12)],  # (y, x) frame fraction
        'head_shift': u(0.0, 0.15),        # head centre pushed this frame-fraction away from stalk
        'neck_frac': u(0.5, 0.85),         # neck sits this many head-heights below centre
        'stalk_w_frac': u(0.3, 0.75),       # stalk width / head width
        'stalk_len_frac': u(0.8, 2.5),     # stalk length / head half-width
        'stalk_taper': u(-0.2, 0.3),
        'stalk_bend': u(-0.3, 0.3),
        'fillet': u(0.04, 0.10),           # neck smoothing, fraction of head_r
        'outline_noise': u(0.1, 0.4),
        'outline_noise_px': u(80, 250),
        # size field: target equivalent diameters (px)
        'd_core': u(34, 56),
        'd_periph': u(200, 420),
        'd_stalk': u(60, 130),
        'core_offset': [u(-0.25, 0.25), u(-0.1, 0.4)],   # (across, along) in head radii
        'core_r0': u(0.05, 0.35),
        'core_r1': u(0.5, 1.1),
        'core_gamma': u(0.6, 1.5),
        'edge_boost': u(0.1, 0.5),        # extra log-size in the outermost head layer
        'edge_depth': u(0.05, 0.15),
        'field_noise': u(0.08, 0.25),
        'field_noise_px': u(150, 400),
        'cell_noise': u(0.4, 0.75),        # per-cell lognormal sd on the area threshold
        # anisotropy (aspect of the target cell shape along the local axis)
        'a_stalk': u(1.6, 3.2),
        'a_head': u(1.8, 3.5),
        'strand': bool(rng.random() < 0.65),
        'strand_w_frac': u(0.12, 0.35),    # strand half-width / stalk half-width
        'd_strand': u(20, 32),
        'a_strand': u(4.0, 8.0),
        'strand_head_len': u(0.3, 0.9),
        'strand_fan': u(0.5, 3.0),
        # division rule
        'beta': u(4, 15),                  # Besson-Dumais selectivity (large = strict Errera)
        'n_angles': 16,
        'offset_sd': u(0.02, 0.15),         # asymmetric division, fraction of sqrt(A)
        'junction_avoid': 2.0,
        # physics
        'relax_iters': int(rng.integers(60, 160)),
        'tension_out': u(0.8, 2.0),
        'stiffness': u(10, 25),
        'turgor': u(0.03, 0.12),
        'bow': u(0.2, 0.8),
        'bow_noise': u(0.03, 0.10),
        'warp_amp': u(3, 12),
        'warp_px': u(150, 400),
        'warp2_amp': u(2.0, 5.0),          # fine wiggle of walls
        'warp2_px': u(25, 60),
        'seed': int(rng.integers(2 ** 31)),
    }
    return {k: (float(v) if isinstance(v, (np.floating, float)) and not isinstance(v, bool) else v)
            for k, v in p.items()}


# ----------------------------------------------------------------------------- helpers
def _noise(rng, shape, corr_px, step=G):
    """Unit-variance smooth random field on a grid with spacing `step` px."""
    k = max(corr_px / step / 3.0, 1.0)
    cs = (int(shape[0] / k) + 4, int(shape[1] / k) + 4)
    z = ndimage.gaussian_filter(rng.standard_normal(cs), 1.5, mode='wrap').astype(np.float32)
    z = cv2.resize(z, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return (z - z.mean()) / (z.std() + 1e-9)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _grid(shape):
    H, W = shape
    ny, nx = (H + 2 * PAD) // G + 1, (W + 2 * PAD) // G + 1
    Y, X = np.mgrid[0:ny, 0:nx].astype(np.float64)
    return X * G - PAD, Y * G - PAD


def _largest_filled(mask):
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return ndimage.binary_fill_holes(lab == big)


def _outline_polygon(tissue):
    """Smooth closed polygon (image px coords, positive shoelace area) of a grid mask."""
    from skimage.measure import find_contours
    f = ndimage.gaussian_filter(np.pad(tissue.astype(np.float32), 3), 1.5)
    cs = find_contours(f, 0.5)
    c = max(cs, key=len)
    xy = np.stack([(c[:, 1] - 3) * G - PAD, (c[:, 0] - 3) * G - PAD], 1)
    if np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]
    seg = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(s[-1] / S_OUT), 16)
    t = np.linspace(0, s[-1], n, endpoint=False)
    xc = np.vstack([xy, xy[:1]])
    out = np.stack([np.interp(t, s, xc[:, 0]), np.interp(t, s, xc[:, 1])], 1)
    out = ndimage.gaussian_filter1d(out, 2.5, axis=0, mode='wrap')
    x, y = out[:, 0], out[:, 1]
    if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0:
        out = out[::-1].copy()
    return out


# ----------------------------------------------------------------------------- fields
def _procedural_fields(prm, shape, rng):
    H, W = shape
    X, Y = _grid(shape)
    phi = np.deg2rad(prm['rot_deg'])
    e = np.array([np.cos(phi), np.sin(phi)])          # canonical +u (stalk -> head)
    en = np.array([-np.sin(phi), np.cos(phi)])        # canonical +v
    rx = prm['head_r']
    ry = rx * prm['head_aspect']
    u_h = ry * prm['neck_frac']
    c_img = (np.array([W / 2 + prm['center_jitter'][1] * W, H / 2 + prm['center_jitter'][0] * H])
             + prm['head_shift'] * min(H, W) * e)
    O = c_img - u_h * e
    u = (X - O[0]) * e[0] + (Y - O[1]) * e[1]
    v = (X - O[0]) * en[0] + (Y - O[1]) * en[1]

    # head super-ellipse with angular harmonics
    du, dv = (u - u_h) / ry, v / rx
    n = prm['head_square']
    rho = (np.abs(du) ** n + np.abs(dv) ** n) ** (1 / n)
    ang = np.arctan2(du, dv)
    rr = np.ones_like(rho)
    for k, (a, ph) in enumerate(prm['head_harm'], start=2):
        rr += a * np.cos(k * ang + ph)
    head_in = rho < rr

    # stalk: tapered, bent band from the head centre down to -L, round end cap
    L = prm['stalk_len_frac'] * rx
    hw0 = prm['stalk_w_frac'] * rx
    t = np.clip(-u / L, 0, 1)
    hw = hw0 * (1 + prm['stalk_taper'] * t)
    vc = prm['stalk_bend'] * rx * t ** 2
    dvc = np.where(u < 0, -2 * prm['stalk_bend'] * rx * t / L, 0.0)
    stalk_in = (np.abs(v - vc) < hw) & (u >= -L) & (u <= u_h)
    cap = (u < -L) & ((u + L) ** 2 + (v - vc) ** 2 < hw ** 2)
    ind = (head_in | stalk_in | cap).astype(np.float32)
    ind = ndimage.gaussian_filter(ind, max(prm['fillet'] * rx / G, 1.0))
    ind += 0.5 * prm['outline_noise'] * _noise(rng, ind.shape, prm['outline_noise_px'])
    tissue = _largest_filled(ind > 0.5)

    # ---- log target diameter
    core_v = prm['core_offset'][0] * rx
    core_u = u_h + prm['core_offset'][1] * ry
    rc = np.hypot((v - core_v) / rx, (u - core_u) / ry)
    s_head = _smoothstep((rc - prm['core_r0']) / (prm['core_r1'] - prm['core_r0'])) ** prm['core_gamma']
    ld_head = np.log(prm['d_core']) + (np.log(prm['d_periph']) - np.log(prm['d_core'])) * s_head
    band = np.clip((1.15 - np.abs(v - vc) / hw) / 0.3, 0, 1)
    w_st = band * np.clip(-u / (0.25 * ry), 0, 1)
    logd = (1 - w_st) * ld_head + w_st * np.log(prm['d_stalk'])
    dist = ndimage.distance_transform_edt(tissue) * G
    logd += prm['edge_boost'] * np.exp(-dist / (prm['edge_depth'] * rx)) * (1 - w_st)

    # ---- nematic orientation field Q = log(a) * (cos 2psi, sin 2psi)
    ax_x = e[0] + en[0] * dvc                          # stalk axis (centre-line tangent)
    ax_y = e[1] + en[1] * dvc
    psi_s = np.arctan2(ax_y, ax_x)
    psi_h = np.arctan2(e[1] * u + en[1] * v, e[0] * u + en[0] * v)   # radial from the neck
    la_h = np.log(prm['a_head']) * (1 - s_head)
    la_s = np.log(prm['a_stalk'])
    qx = (1 - w_st) * la_h * np.cos(2 * psi_h) + w_st * la_s * np.cos(2 * psi_s)
    qy = (1 - w_st) * la_h * np.sin(2 * psi_h) + w_st * la_s * np.sin(2 * psi_s)

    if prm['strand']:
        Lh = prm['strand_head_len'] * (u_h + ry)
        whw = prm['strand_w_frac'] * hw * (1 + prm['strand_fan'] * np.clip(u / max(Lh, 1), 0, 1))
        fade = np.where(u > 0, np.clip((Lh - u) / (0.3 * Lh + 1e-9), 0, 1), 1.0)
        w_str = np.clip(1.5 - np.abs(v - vc) / whw, 0, 1) * fade * (u >= -L)
        logd = (1 - w_str) * logd + w_str * np.log(prm['d_strand'])
        psi_str = np.where(u > 0, psi_h, psi_s)
        la_str = np.log(prm['a_strand'])
        qx = (1 - w_str) * qx + w_str * la_str * np.cos(2 * psi_str)
        qy = (1 - w_str) * qy + w_str * la_str * np.sin(2 * psi_str)

    logd += prm['field_noise'] * _noise(rng, logd.shape, prm['field_noise_px'])
    logd = np.minimum(logd, np.log(D_MAX))
    return tissue, logd.astype(np.float32), qx.astype(np.float32), qy.astype(np.float32)


def _real_fields(prm, shape, rng):
    """Warped DEV callus outline + its measured log-size / orientation fields."""
    d = np.load(f"{REAL_DIR}/callus_{prm['real_sample']}_fields.npz")
    fg, logd, qx, qy = d['fg'].astype(np.float32), d['logd'], d['qx'], d['qy']
    step = float(d['step'])                    # px (4x scale) per field cell
    H, W = shape
    X, Y = _grid(shape)
    th = np.deg2rad(prm['rot_deg'])
    sc = prm['real_scale']
    cy0, cx0 = np.array(fg.shape) * step * np.array(prm['real_center_frac'])
    # frame centre -> source point; rotate + scale + smooth warp
    dx, dy = X - W / 2, Y - H / 2
    wx = prm['real_warp_px'] * _noise(rng, X.shape, prm['real_warp_scale'])
    wy = prm['real_warp_px'] * _noise(rng, X.shape, prm['real_warp_scale'])
    sx = (np.cos(th) * dx - np.sin(th) * dy) / sc + cx0 + wx
    sy = (np.sin(th) * dx + np.cos(th) * dy) / sc + cy0 + wy
    if prm['real_flip']:
        sx = 2 * cx0 - sx
    coords = [sy / step - 0.5, sx / step - 0.5]
    tissue = _largest_filled(ndimage.map_coordinates(fg, coords, order=1, cval=0) > 0.5)
    lg = ndimage.map_coordinates(logd, coords, order=1, mode='nearest')
    qxx = ndimage.map_coordinates(qx, coords, order=1, mode='nearest')
    qyy = ndimage.map_coordinates(qy, coords, order=1, mode='nearest')
    # rotate the nematic field with the image (angle doubles), mirror flips its sign of y
    if prm['real_flip']:
        qyy = -qyy
    c2, s2 = np.cos(-2 * th), np.sin(-2 * th)
    qx2, qy2 = c2 * qxx - s2 * qyy, s2 * qxx + c2 * qyy
    lg = lg + prm['field_noise'] * _noise(rng, lg.shape, prm['field_noise_px'])
    lg += np.log(prm['real_size_mult'])
    lg = np.minimum(lg, np.log(D_MAX))
    return tissue, lg.astype(np.float32), qx2.astype(np.float32), qy2.astype(np.float32)


# ----------------------------------------------------------------------------- division
def _divide(outline, logd, qx, qy, prm, rng):
    nyg, nxg = logd.shape
    N0 = len(outline)
    cap = N0 + 400000
    V = np.empty((cap, 2))
    V[:N0] = outline
    nV = N0
    isj = np.zeros(cap, bool)        # vertex is a junction (>=3 cells, or >=2 cells on outline)
    cells = [list(range(N0))]
    edge = {(i, (i + 1) % N0): 0 for i in range(N0)}
    xi = [rng.standard_normal()]
    K = int(prm['n_angles'])
    th0 = np.arange(K) * (np.pi / K)
    beta, sig, osd, jav = prm['beta'], prm['cell_noise'], prm['offset_sd'], prm['junction_avoid']
    rows = np.arange(K)
    stack = [0]
    ndiv = 0
    while stack:
        c = stack.pop()
        poly = cells[c]
        P = V[poly]
        x, y = P[:, 0], P[:, 1]
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y
        A2 = cr.sum()
        A = 0.5 * A2
        if A < 2 * A_MIN:
            continue
        cx = ((x + x1) * cr).sum() / (3 * A2)
        cy = ((y + y1) * cr).sum() / (3 * A2)
        gi = min(max(int((cy + PAD) / G + 0.5), 0), nyg - 1)
        gj = min(max(int((cx + PAD) / G + 0.5), 0), nxg - 1)
        vi = np.clip(((y + PAD) / G + 0.5).astype(np.int64), 0, nyg - 1)
        vj = np.clip(((x + PAD) / G + 0.5).astype(np.int64), 0, nxg - 1)
        ld = 0.8 * logd[gi, gj] + 0.2 * logd[vi, vj].min()
        At = 0.7853981634 * np.exp(2 * ld + sig * xi[c])
        if A <= At:
            continue
        # --- candidate walls through (centroid + small offset), Errera / Besson-Dumais
        th = th0 + rng.random() * (np.pi / K)
        ct, st = np.cos(th), np.sin(th)
        Qx, Qy = x - cx, y - cy
        dX, dY = np.roll(Qx, -1) - Qx, np.roll(Qy, -1) - Qy
        elen = np.hypot(dX, dY)
        off = rng.normal(0, osd) * np.sqrt(A) if osd > 0 else 0.0
        ok = None
        for attempt in range(2):
            s = -st[:, None] * Qx + ct[:, None] * Qy - off
            s[s == 0] = 1e-9
            s1 = np.roll(s, -1, axis=1)
            crossing = s * s1 < 0
            te = s / np.where(crossing, s - s1, 1.0)
            px = Qx + te * dX
            py = Qy + te * dY
            proj = px * ct[:, None] + py * st[:, None]
            negm = crossing & (proj <= 0)
            pos = np.where(crossing & (proj > 0), proj, np.inf)
            neg = np.where(negm, proj, -np.inf)
            ia = pos.argmin(1)
            ib = neg.argmax(1)
            tp, tn = pos[rows, ia], neg[rows, ib]
            ok = (negm.sum(1) % 2 == 1) & np.isfinite(tp) & np.isfinite(tn)
            if ok.any():
                break
            # centroid outside a non-convex cell: use an interior point instead
            from shapely.geometry import Polygon
            rp = Polygon(P).representative_point()
            cx, cy, off = rp.x, rp.y, 0.0
            Qx, Qy = x - cx, y - cy
        if not ok.any():
            continue
        L = np.where(ok, tp - tn, np.inf)
        # anisotropic metric: cells should look isotropic after stretching by a along psi
        q1, q2 = qx[gi, gj], qy[gi, gj]
        la = np.hypot(q1, q2)
        if la > 1e-3:
            a = np.exp(la)
            psi = 0.5 * np.arctan2(q2, q1)
            cd = np.cos(th - psi) ** 2
            L = L * np.sqrt(cd / a + (1 - cd) * a)
        # junction avoidance: walls should not land on/near existing junctions
        if jav > 0:
            jf = isj[poly]
            ie = np.stack([ia, ib])
            t_e = te[rows, ie]
            le = elen[ie]
            dmin = np.minimum(np.where(jf[ie], t_e * le, np.inf),
                              np.where(jf[(ie + 1) % len(poly)], (1 - t_e) * le, np.inf)).min(0)
            delta = max(1.5, 0.12 * np.sqrt(A))
            L = L * (1 + jav * np.clip(1 - dmin / delta, 0, 1))
        Lm = L.min()
        w = np.where(np.isfinite(L), np.exp(-beta * (L / Lm - 1)), 0.0)
        cw = np.cumsum(w)
        kk = min(int(np.searchsorted(cw, rng.random() * cw[-1])), K - 1)
        if not np.isfinite(L[kk]):
            kk = int(np.argmin(L))
        ea, eb = int(ia[kk]), int(ib[kk])
        pa = (cx + px[kk, ea], cy + py[kk, ea])
        pb = (cx + px[kk, eb], cy + py[kk, eb])
        if ea > eb:
            ea, eb, pa, pb = eb, ea, pb, pa
        k = len(poly)
        va, vb = nV, nV + 1
        V[va] = pa
        V[vb] = pb
        nV += 2
        isj[va] = isj[vb] = True
        for vn, i in ((va, ea), (vb, eb)):
            a_, b_ = poly[i], poly[(i + 1) % k]
            del edge[(a_, b_)]
            nb = edge.pop((b_, a_), -1)
            if nb >= 0:
                pl = cells[nb]
                q = pl.index(b_)
                pl.insert(q + 1, vn)
                edge[(b_, vn)] = nb
                edge[(vn, a_)] = nb
        d1 = [va] + poly[ea + 1:eb + 1] + [vb]
        d2 = [vb] + poly[eb + 1:] + poly[:ea + 1] + [va]
        c2 = len(cells)
        cells[c] = d1
        cells.append(d2)
        for t in range(len(d1)):
            edge[(d1[t], d1[(t + 1) % len(d1)])] = c
        for t in range(len(d2)):
            edge[(d2[t], d2[(t + 1) % len(d2)])] = c2
        xi[c] = rng.standard_normal()
        xi.append(rng.standard_normal())
        stack.append(c)
        stack.append(c2)
        ndiv += 1
        if ndiv > 60000:
            break
    return V[:nV].copy(), isj[:nV].copy(), cells, N0


# ----------------------------------------------------------------------------- physics
def _mesh_arrays(cells, nV):
    nc = len(cells)
    lens = np.fromiter((len(p) for p in cells), np.int64, nc)
    cv = np.fromiter(itertools.chain.from_iterable(cells), np.int64, int(lens.sum()))
    cc = np.repeat(np.arange(nc), lens)
    start = np.cumsum(lens) - lens
    loc = np.arange(len(cv)) - start[cc]
    nxt = cv[start[cc] + (loc + 1) % lens[cc]]
    prv = cv[start[cc] + (loc - 1) % lens[cc]]
    lo, hi = np.minimum(cv, nxt), np.maximum(cv, nxt)
    key = lo * nV + hi
    uk, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    ea, eb = lo[first], hi[first]
    fwd = cv < nxt
    cp = np.full(len(uk), -1)
    cm = np.full(len(uk), -1)
    cp[inv[fwd]] = cc[fwd]
    cm[inv[~fwd]] = cc[~fwd]
    return dict(nc=nc, cv=cv, cc=cc, nxt=nxt, prv=prv, ea=ea, eb=eb, cp=cp, cm=cm,
                outer=(cnt == 1), einv=inv, efwd=fwd)


def _areas(X, m):
    xa, ya = X[m['cv'], 0], X[m['cv'], 1]
    xn, yn = X[m['nxt'], 0], X[m['nxt'], 1]
    return 0.5 * np.bincount(m['cc'], xa * yn - xn * ya, m['nc'])


def _relax(V, m, prm):
    """Vertex model: E = sum_e T_e l_e + sum_c K_c/2 (A_c - A0_c)^2 / A0_c, K_c = k/sqrt(A0)."""
    X = V.copy()
    nV = len(X)
    cv, cc, nxt, prv, ea, eb = m['cv'], m['cc'], m['nxt'], m['prv'], m['ea'], m['eb']
    A = _areas(X, m)
    A0 = np.maximum(A, 1.0) * (1 + prm['turgor'])
    Kc = prm['stiffness'] / np.sqrt(A0)
    lam = np.where(m['outer'], prm['tension_out'], 1.0)
    r_c = np.sqrt(A0 / np.pi)
    deg = np.bincount(cv, minlength=nV)
    r_v = np.bincount(cv, r_c[cc], nV) / np.maximum(deg, 1)
    el = np.hypot(*(X[eb] - X[ea]).T)
    lmin = np.full(nV, np.inf)
    np.minimum.at(lmin, ea, el)
    np.minimum.at(lmin, eb, el)
    mu = 0.05 * np.minimum(r_v, 4 * lmin)
    smax = (0.08 * r_v)[:, None]
    for _ in range(int(prm['relax_iters'])):
        xa, ya = X[cv, 0], X[cv, 1]
        xn, yn = X[nxt, 0], X[nxt, 1]
        xp, yp = X[prv, 0], X[prv, 1]
        A = 0.5 * np.bincount(cc, xa * yn - xn * ya, m['nc'])
        g = (Kc * (A - A0) / A0)[cc]
        gx = np.bincount(cv, 0.5 * g * (yn - yp), nV)
        gy = np.bincount(cv, 0.5 * g * (xp - xn), nV)
        dx, dy = X[eb, 0] - X[ea, 0], X[eb, 1] - X[ea, 1]
        l = np.hypot(dx, dy) + 1e-9
        f = lam * np.clip(l / 1.5, 0, 1) / l          # no tension on ~collapsed edges (no T1s)
        tx, ty = f * dx, f * dy
        gx += np.bincount(ea, -tx, nV) + np.bincount(eb, tx, nV)
        gy += np.bincount(ea, -ty, nV) + np.bincount(eb, ty, nV)
        step = -mu[:, None] * np.stack([gx, gy], 1)
        nrm = np.linalg.norm(step, axis=1, keepdims=True)
        step *= np.minimum(1.0, smax / (nrm + 1e-12))
        X += step
    A = _areas(X, m)
    P = -Kc * (A - A0) / A0                            # turgor-like pressure per cell
    return X, P, lam


# ----------------------------------------------------------------------------- raster
def _rasterize(X, m, P, lam, prm, shape, rng):
    H, W = shape
    ea, eb, cp, cm = m['ea'], m['eb'], m['cp'], m['cm']
    d = X[eb] - X[ea]
    l = np.hypot(d[:, 0], d[:, 1]) + 1e-9
    nl = np.stack([-d[:, 1], d[:, 0]], 1) / l[:, None]        # left normal: points into cp
    dP = P[cp] - np.where(cm >= 0, P[np.maximum(cm, 0)], 0.0)
    h = -dP * l ** 2 / (8 * lam) * prm['bow'] + prm['bow_noise'] * l * rng.standard_normal(len(l))
    h = np.clip(h, -0.12 * l, 0.12 * l)
    ms = np.maximum(1, np.ceil(l / 4.0)).astype(np.int64)        # segments per edge
    off = np.cumsum(ms) - ms
    eid = np.repeat(np.arange(len(l)), ms)
    t = (np.arange(int(ms.sum())) - off[eid]) / ms[eid]
    pts = X[ea[eid]] + t[:, None] * d[eid] + (4 * t * (1 - t) * h[eid])[:, None] * nl[eid]
    PT = np.vstack([pts, X])
    # elastic warp of every point
    Xg, _ = _grid(shape)
    wx = prm['warp_amp'] * _noise(rng, Xg.shape, prm['warp_px'])
    wy = prm['warp_amp'] * _noise(rng, Xg.shape, prm['warp_px'])
    if prm.get('warp2_amp', 0) > 0:
        wx += prm['warp2_amp'] * _noise(rng, Xg.shape, prm['warp2_px'])
        wy += prm['warp2_amp'] * _noise(rng, Xg.shape, prm['warp2_px'])
    cr = [(PT[:, 1] + PAD) / G, (PT[:, 0] + PAD) / G]
    PT = PT + np.stack([ndimage.map_coordinates(wx, cr, order=1, mode='nearest'),
                        ndimage.map_coordinates(wy, cr, order=1, mode='nearest')], 1)
    # per-corner index lists: forward edge -> its points, reverse -> [b] + reversed interior
    e_of = m['einv']
    fwd = m['efwd']
    mk = ms[e_of]
    cid = np.repeat(np.arange(len(e_of)), mk)
    j = np.arange(int(mk.sum())) - np.repeat(np.cumsum(mk) - mk, mk)
    ec = e_of[cid]
    # forward corner (cv < nxt): the edge's own points from cv; reverse corner: start at
    # vertex cv (stored in PT at len(pts) + cv), then the interior points backwards
    idx = np.where(fwd[cid], off[ec] + j,
                   np.where(j == 0, len(pts) + m['cv'][cid], off[ec] + (mk[cid] - j)))
    poly_pts = np.round(PT[idx] * 8).astype(np.int32)
    cnt = np.bincount(m['cc'][cid], minlength=m['nc'])
    bounds = np.concatenate([[0], np.cumsum(cnt)])
    A = _areas(X, m)
    lab = np.zeros((H, W), np.int32)
    for c in np.argsort(-A):
        if cnt[c] >= 3:
            cv2.fillPoly(lab, [poly_pts[bounds[c]:bounds[c + 1]]], int(c + 1), lineType=8, shift=3)
    return lab


# ----------------------------------------------------------------------------- cleanup
def _cleanup(lab, min_area=25):
    """Keep the largest 4-connected piece of every label (and only pieces >= min_area),
    give orphaned / unlabelled tissue pixels to a 4-neighbour, relabel 1..N."""
    from skimage.measure import label as cc_label
    H, W = lab.shape
    tissue = ndimage.binary_fill_holes(lab > 0)
    comp = cc_label(lab, background=0, connectivity=1)
    ncomp = int(comp.max())
    carea = np.bincount(comp.ravel(), minlength=ncomp + 1)
    corig = np.zeros(ncomp + 1, np.int64)
    corig[comp.ravel()] = lab.ravel()
    order = np.lexsort((-carea[1:], corig[1:])) + 1          # by label, largest piece first
    firsts = np.ones(len(order), bool)
    firsts[1:] = corig[order[1:]] != corig[order[:-1]]
    keep = np.zeros(ncomp + 1, bool)
    keep[order[firsts]] = True
    keep &= carea >= min_area
    keep[0] = False
    bad = tissue & ~keep[comp]
    if bad.any():
        lab = np.where(keep[comp], lab, 0).astype(np.int32)
        ys, xs = np.nonzero(bad)
        for _ in range(200):                                 # sparse 4-neighbour flood
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                yy = np.clip(ys + dy, 0, H - 1)
                xx = np.clip(xs + dx, 0, W - 1)
                val = lab[yy, xx]
                take = (lab[ys, xs] == 0) & (val > 0)
                lab[ys[take], xs[take]] = val[take]
            rem = lab[ys, xs] == 0
            if not rem.any():
                break
            ys, xs = ys[rem], xs[rem]
    present = np.bincount(lab.ravel())
    lut = np.cumsum(present > 0) - 1
    lut[0] = 0
    return lut[lab].astype(np.uint32)


# ----------------------------------------------------------------------------- main API
def generate_tissue(rng, shape=(2048, 2048), params=None):
    """Return (labels uint32 HxW, used_params).  0 = background, labels 1..N consecutive."""
    t0 = time.time()
    prm = sample_params(rng)
    if params:
        prm.update(params)
    if prm['outline'] == 'real':
        prm.setdefault('real_sample', int(rng.choice([9, 3, 4])))
        prm.setdefault('real_scale', float(rng.uniform(0.75, 1.0)))
        prm.setdefault('real_center_frac', [float(rng.uniform(0.35, 0.65)), float(rng.uniform(0.35, 0.65))])
        prm.setdefault('real_warp_px', float(rng.uniform(10, 40)))
        prm.setdefault('real_warp_scale', float(rng.uniform(250, 600)))
        prm.setdefault('real_flip', bool(rng.random() < 0.5))
        prm.setdefault('real_size_mult', float(np.exp(rng.normal(0, 0.1))))
    r = np.random.default_rng(prm['seed'])
    timing = {}
    if prm['outline'] == 'real':
        tissue, logd, qx, qy = _real_fields(prm, shape, r)
    else:
        tissue, logd, qx, qy = _procedural_fields(prm, shape, r)
    outline = _outline_polygon(tissue)
    timing['fields'] = time.time() - t0
    V, isj, cells, N0 = _divide(outline, logd, qx, qy, prm, r)
    timing['divide'] = time.time() - t0 - timing['fields']
    cells = _thin_outline(V, isj, cells, N0)
    m = _mesh_arrays(cells, len(V))
    X, P, lam = _relax(V, m, prm)
    timing['relax'] = time.time() - t0 - sum(timing.values())
    lab = _rasterize(X, m, P, lam, prm, shape, r)
    timing['raster'] = time.time() - t0 - sum(timing.values())
    lab = _cleanup(lab)
    timing['cleanup'] = time.time() - t0 - sum(timing.values())
    used = dict(prm)
    used.update(n_cells=int(lab.max()), n_divisions=len(cells) - 1, shape=list(shape),
                seconds=round(time.time() - t0, 3),
                timing={k: round(v, 3) for k, v in timing.items()})
    return lab, used


def _thin_outline(V, isj, cells, N0):
    """Coarsen each cell's outer-wall chain to ~r/4 spacing (keeps the relaxation stable)."""
    out = []
    for p in cells:
        if len(p) <= 8 or min(p) >= N0:
            out.append(p)
            continue
        P = V[p]
        x, y = P[:, 0], P[:, 1]
        A = 0.5 * abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())
        k = max(1, int(round(np.sqrt(A / np.pi) / 4 / S_OUT)))
        if k == 1:
            out.append(p)
            continue
        q = [v for v in p if v >= N0 or isj[v] or v % k == 0]
        out.append(q if len(q) >= 3 else p)
    return out


# ----------------------------------------------------------------------------- CLI
def main():
    import tifffile
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.expanduser('~/psi_work/tissue/masks'))
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--size', type=int, default=2048)
    ap.add_argument('--real-frac', type=float, default=0.0)
    ap.add_argument('--prefix', default='tissue')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = []
    for i in range(args.n):
        rng = np.random.default_rng([args.seed, i])
        params = {'outline': 'real'} if rng.random() < args.real_frac else None
        lab, used = generate_tissue(rng, (args.size, args.size), params)
        name = f'{args.prefix}_{i:03d}'
        tifffile.imwrite(f'{args.out}/{name}.tif', lab, compression='zlib')
        with open(f'{args.out}/{name}.json', 'w') as f:
            json.dump(used, f, indent=1)
        summary.append({'name': name, 'n_cells': used['n_cells'], 'seconds': used['seconds'],
                        'outline': used['outline']})
        print(json.dumps(summary[-1]), flush=True)
    with open(f'{args.out}/summary.json', 'w') as f:
        json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()
