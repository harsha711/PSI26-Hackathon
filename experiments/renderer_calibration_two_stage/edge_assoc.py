"""Fixed tissue-edge signal intervention for the matched-mask association ablation.

This is a diagnostic post-render operation. It preserves the images' cell masks
and their interior texture while changing the signal at cell-background edges.
"""
import numpy as np
from scipy import ndimage as ndi


def apply(image, mask, strength, length=3.0):
    fg = mask > 0
    if not fg.any() or fg.all():
        return image.copy()
    distance = ndi.distance_transform_edt(fg)
    weight = np.exp(-np.maximum(distance - 1.0, 0.0) / length) * fg
    valid = image > 0
    lo, hi = np.percentile(image[valid], [1, 99])
    out = image.astype(np.float32) + float(strength) * (hi - lo) * weight.astype(np.float32)
    return np.clip(np.rint(out), 0, 65535).astype(np.uint16)
