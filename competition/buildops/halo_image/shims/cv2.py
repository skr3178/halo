"""The three OpenCV calls the Smart Buildings simulator makes, without OpenCV.

Halo's images do not ship OpenCV. The simulator uses it only while it builds a floor plan (room labels, the
distance used to grow zones, a no-op dilation), never during the simulation itself. These replacements are
checked against real OpenCV on every floor plan in buildops/halo_image/check_cv2_shim.py; anything else raises.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

DIST_L2 = 2
INTER_NEAREST = 0

# OpenCV's 3x3 chamfer weights for DIST_L2 (imgproc/src/distransform.cpp, getDistanceTransformMask).
_A, _B = 0.955, 1.3693


def connectedComponentsWithStats(image, connectivity=8, ltype=None):  # noqa: N802 (OpenCV's name)
    binary = np.asarray(image) != 0
    structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    labels, n = ndimage.label(binary, structure=structure)
    labels = labels.astype(np.int32)
    stats = np.zeros((n + 1, 5), dtype=np.int32)
    centroids = np.zeros((n + 1, 2), dtype=np.float64)
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        mask = labels[sl] == i
        ys, xs = np.nonzero(mask)
        stats[i] = [sl[1].start, sl[0].start, sl[1].stop - sl[1].start, sl[0].stop - sl[0].start, mask.sum()]
        centroids[i] = [xs.mean() + sl[1].start, ys.mean() + sl[0].start]
    bg = ~binary
    if bg.any():
        ys, xs = np.nonzero(bg)
        stats[0] = [xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, bg.sum()]
        centroids[0] = [xs.mean(), ys.mean()]
    return n + 1, labels, stats, centroids


def connectedComponents(image, connectivity=8, ltype=None):  # noqa: N802
    n, labels, _, _ = connectedComponentsWithStats(image, connectivity)
    return n, labels


def distanceTransform(src, distanceType, maskSize, dstType=None):  # noqa: N802
    """OpenCV's two-pass 3x3 chamfer distance to the nearest zero pixel, as float32."""
    if distanceType != DIST_L2 or maskSize != 3:
        raise NotImplementedError("only DIST_L2 with a 3x3 mask is implemented")
    return _chamfer3(np.asarray(src) != 0)


def dilate(src, kernel, iterations=1, **kwargs):
    src = np.asarray(src)
    if iterations == 0:
        return src.copy()
    raise NotImplementedError("only iterations=0 is used by the simulator")


def _chamfer3(nonzero: np.ndarray) -> np.ndarray:
    try:
        from numba import njit
    except ImportError:  # pragma: no cover
        njit = lambda f: f  # noqa: E731
    return njit(_chamfer3_impl)(nonzero)


def _chamfer3_impl(nonzero):
    # Fixed point with 16 fractional bits, as OpenCV does: HV = cvRound(0.955 * 2**16), DIAG = cvRound(1.3693 * 2**16).
    h, w = nonzero.shape
    big = np.int64(2147483647)
    hv = np.int64(62587)
    diag = np.int64(89738)
    d = np.empty((h + 2, w + 2), dtype=np.int64)
    for i in range(h + 2):
        for j in range(w + 2):
            d[i, j] = big
    for i in range(h):
        for j in range(w):
            d[i + 1, j + 1] = big if nonzero[i, j] else np.int64(0)
    for i in range(1, h + 1):
        for j in range(1, w + 1):
            if d[i, j] > 0:
                v = min(d[i - 1, j - 1] + diag, d[i - 1, j] + hv, d[i - 1, j + 1] + diag, d[i, j - 1] + hv)
                d[i, j] = min(v, big)
    for i in range(h, 0, -1):
        for j in range(w, 0, -1):
            if d[i, j] > 0:
                v = min(d[i, j], d[i + 1, j + 1] + diag, d[i + 1, j] + hv, d[i + 1, j - 1] + diag, d[i, j + 1] + hv)
                d[i, j] = min(v, big)
    out = np.empty((h, w), dtype=np.float32)
    scale = np.float32(1.0 / 65536.0)
    for i in range(h):
        for j in range(w):
            out[i, j] = np.float32(d[i + 1, j + 1]) * scale
    return out


def resize(*args, **kwargs):
    raise NotImplementedError("cv2.resize is only used for previews")
