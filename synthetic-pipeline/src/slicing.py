"""Virtual sectioning of labelled 3D tissue into 2D instance masks.

Two sources:
  - label volumes (im_tip_*_masks_stack.tif): resample the volume on an arbitrary plane.
  - MorphoGraphX meshes (*.ply): intersect every labelled triangle with the plane
    (as in starter notebook 01, vectorized), polygonize each cell's segments and rasterize.

In both cases the pixel size is chosen so that the median cell diameter in the
section matches a requested target, putting sections on the same scale as the
real images they are meant to imitate.
"""
import numpy as np
import shapely
import tifffile
import trimesh
from scipy import ndimage as ndi
from skimage.draw import polygon as draw_polygon
from skimage.segmentation import relabel_sequential


def random_normal(rng):
    n = rng.standard_normal(3)
    return n / np.linalg.norm(n)


def plane_basis(normal):
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n


def median_diameter(mask):
    areas = np.bincount(mask.ravel())[1:]
    areas = areas[areas > 0]
    return float(np.median(2 * np.sqrt(areas / np.pi))) if len(areas) else 0.0


def rescale_to_diameter(mask, target):
    d = median_diameter(mask)
    if d == 0:
        return mask
    return ndi.zoom(mask, target / d, order=0)


# ---------------------------------------------------------------- volumes
class LabelVolume:
    def __init__(self, path):
        self.vol = tifffile.imread(path)
        self.fg = np.argwhere(self.vol[::4, ::4, ::4] > 0) * 4

    def section(self, rng, target_diam, size=None):
        origin = self.fg[rng.integers(len(self.fg))].astype(float)
        u, v, _ = plane_basis(random_normal(rng))
        size = size or int(max(self.vol.shape) * 1.2)
        ii, jj = np.mgrid[-size // 2: size // 2, -size // 2: size // 2].astype(np.float32)
        coords = origin[:, None, None] + u[:, None, None] * jj + v[:, None, None] * ii
        m = ndi.map_coordinates(self.vol, coords, order=0, mode="constant", cval=0)
        m = crop_to_tissue(relabel_sequential(m)[0])
        return rescale_to_diameter(m, target_diam), dict(origin=origin.tolist(), u=u.tolist(), v=v.tolist())


# ---------------------------------------------------------------- meshes
class LabelMesh:
    def __init__(self, path):
        mesh = trimesh.load(path, process=False)
        self.tri = mesh.vertices[mesh.faces].astype(np.float64)
        self.labels = mesh.metadata["_ply_raw"]["face"]["data"]["label"].ravel().astype(np.int64)
        keep = self.labels > 0
        self.tri, self.labels = self.tri[keep], self.labels[keep]
        self.lo, self.hi = mesh.bounds

    def _segments(self, origin, n):
        dist = (self.tri - origin) @ n
        hit = (dist.min(1) < 0) & (dist.max(1) > 0)
        t, d, lab = self.tri[hit], dist[hit], self.labels[hit]
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            di, dj = d[:, i], d[:, j]
            cross = (di < 0) != (dj < 0)
            tt = np.where(cross, di / np.where(cross, di - dj, 1), np.nan)
            pts.append(t[:, i] + tt[:, None] * (t[:, j] - t[:, i]))
        pts = np.stack(pts, 1)                       # (F, 3 edges, 3)
        ok = ~np.isnan(pts[..., 0])
        two = ok.sum(1) == 2
        pts, ok, lab = pts[two], ok[two], lab[two]
        seg = pts[ok].reshape(-1, 2, 3)              # the two crossing points of each face
        return seg, lab

    def section(self, rng, target_diam, max_px=4096):
        origin = rng.uniform(self.lo + 0.25 * (self.hi - self.lo), self.hi - 0.25 * (self.hi - self.lo))
        u, v, n = plane_basis(random_normal(rng))
        seg, lab = self._segments(origin, n)
        if len(seg) == 0:
            return None, None
        xy = np.stack([(seg - origin) @ v, (seg - origin) @ u], -1).round(6)   # (S, 2 points, 2)
        lines = shapely.linestrings(xy)
        order = np.argsort(lab, kind="stable")
        bounds = np.flatnonzero(np.diff(lab[order])) + 1
        polys = {}
        for idx in np.split(order, bounds):
            g = shapely.polygonize(lines[idx])
            parts = [p for p in getattr(g, "geoms", [g]) if p.area > 0]
            if parts:
                polys[int(lab[idx[0]])] = parts
        if len(polys) < 10:
            return None, None
        areas = np.array([sum(p.area for p in ps) for ps in polys.values()])
        # Open or merged cell surfaces polygonize into huge artefact regions; drop them.
        ok = areas < 25 * np.median(areas)
        polys = {k: ps for (k, ps), keep in zip(polys.items(), ok) if keep}
        areas = areas[ok]
        pixel = float(np.median(2 * np.sqrt(areas / np.pi))) / target_diam
        allb = np.array([p.bounds for ps in polys.values() for p in ps])
        y0, x0 = allb[:, 0].min(), allb[:, 1].min()
        h, w = int((allb[:, 2].max() - y0) / pixel) + 3, int((allb[:, 3].max() - x0) / pixel) + 3
        if max(h, w) > max_px:
            return None, None
        m = np.zeros((h, w), np.int32)
        for k, (_, ps) in enumerate(polys.items(), start=1):
            for p in ps:
                c = np.asarray(p.exterior.coords)
                rr, cc = draw_polygon((c[:, 0] - y0) / pixel + 1, (c[:, 1] - x0) / pixel + 1, m.shape)
                m[rr, cc] = k
        return relabel_sequential(m)[0], dict(origin=origin.tolist(), normal=n.tolist(), pixel=pixel)


def crop_to_tissue(m, pad=8):
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return m
    return m[max(ys.min() - pad, 0): ys.max() + pad, max(xs.min() - pad, 0): xs.max() + pad]
