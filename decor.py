"""Decorative highlight candidates (sparkles, stars) and region tools. NumPy + Pillow only.

Official maps treat sparkles inconsistently: Argenti's four-point stars carry a B highlight,
Fu Xuan's stars do not. So candidates are offered to the user, never added silently.
"""
import numpy as np
from PIL import Image, ImageFilter

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _luma(rgb):
    return rgb.astype(np.float32) @ LUMA


def _box(a, r):
    """Mean filter with a (2r+1) square window via an integral image."""
    p = np.pad(a.astype(np.float64), r + 1, mode='edge')
    c = p.cumsum(0).cumsum(1)
    n = 2 * r + 1
    s = c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    h, w = a.shape
    return (s[:h, :w] / (n * n)).astype(np.float32)


def label(mask):
    """4-connected components of a boolean mask -> (labels with 0 = background, count)."""
    import hair
    lab = hair.segment(np.repeat(mask[..., None].astype(np.uint8), 3, 2), 0)
    bg = lab[~mask]
    if len(bg):
        # renumber: background -> 0, components -> 1..k
        ids = np.unique(lab[mask])
        table = np.zeros(lab.max() + 1, np.int32)
        table[ids] = np.arange(1, len(ids) + 1)
        return table[lab], len(ids)
    return lab + 1, int(lab.max() + 1)


def _bbox(lab, k):
    h, w = lab.shape
    yy, xx = np.indices((h, w))
    m = lab > 0
    y0 = np.full(k + 1, h); y1 = np.zeros(k + 1, int); x0 = np.full(k + 1, w); x1 = np.zeros(k + 1, int)
    np.minimum.at(y0, lab[m], yy[m]); np.maximum.at(y1, lab[m], yy[m])
    np.minimum.at(x0, lab[m], xx[m]); np.maximum.at(x1, lab[m], xx[m])
    return y1 - y0 + 1, x1 - x0 + 1


def blobs(rgb, strong=22, area_frac=0.0012):
    """Label map of small isolated bright blobs. Large bright shapes (and their rims) are rejected."""
    h, w = rgb.shape[:2]
    s = max(h, w) / 1024
    Y = _luma(rgb)
    d_near = Y - _box(Y, max(2, int(12 * s)))
    d_far = Y - _box(Y, max(4, int(35 * s)))
    region = d_far > 12
    lab, k = label(region)
    if not k:
        return lab, 0
    flat = lab.ravel()
    size = np.bincount(flat, minlength=k + 1).astype(float)
    peak = np.full(k + 1, -1e9, np.float32)
    np.maximum.at(peak, flat, d_near.ravel())
    bh, bw = _bbox(lab, k)
    amin, amax = 8 * s * s, area_frac * h * w
    keep = (size >= amin) & (size <= amax) & (peak >= strong) & (np.maximum(bh, bw) <= 6 * np.minimum(bh, bw) + 4)
    keep[0] = False
    # Trim each blob to its bright core (drop the soft halo around the sparkle).
    thr = 0.3 * peak
    lab = np.where(keep[lab] & (d_near > thr[lab]), lab, 0)
    return lab, int(keep.sum())


def candidates(rgb):
    lab, n = blobs(rgb)
    return lab > 0, n


def dilate(mask, r):
    if r < 1:
        return mask
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * r + 1))) > 0


def similar(rgb, x, y, tol=28):
    """Every blob like the one at (x, y): similar colour and size. None if no blob is there."""
    lab, n = blobs(rgb, strong=12, area_frac=0.004)
    h, w = rgb.shape[:2]
    r = max(2, round(4 * max(h, w) / 1024))
    win = lab[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
    ids = win[win > 0]
    if not len(ids):
        return None
    i0 = np.bincount(ids).argmax()
    k = lab.max()
    flat = lab.ravel()
    size = np.bincount(flat, minlength=k + 1).astype(float)
    col = np.stack([np.bincount(flat, rgb[..., c].ravel().astype(float), minlength=k + 1) for c in range(3)], 1) / np.maximum(size, 1)[:, None]
    ok = (np.abs(col - col[i0]).max(1) <= tol) & (size >= size[i0] / 6) & (size <= size[i0] * 6)
    ok[0] = False
    return dilate(ok[lab], max(1, round(max(h, w) / 2048)))


def region(rgb, x, y, tol=16):
    """Connected area around (x, y) whose colour stays within tol of the clicked pixel."""
    near = np.abs(rgb.astype(np.int16) - rgb[y, x].astype(np.int16)).max(2) <= tol
    lab, k = label(near)
    return lab == lab[y, x]
