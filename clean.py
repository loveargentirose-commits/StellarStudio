"""0.8: speck cleanup for the G (shadow) and B (highlight) channels.

The learned models judge each pixel on its own, so painted strokes inside one cloth panel come out
as scattered dark or bright specks. These helpers remove them, only with numpy and Pillow.

speck(): values are grouped into bands (G: dark / mid / normal / bright). A pixel is a speck when,
inside a window around it, fewer than `frac` of the pixels share its band; it then takes the mean
value of the window's most common band. Ink lines (R < 128) never change
and do not vote. Thin long lines keep more same-value neighbours than specks of the same width, so
they survive at the default setting.

unify(): every material group inside a selection takes its most common value (ink excluded).
"""
import numpy as np
from PIL import Image, ImageFilter

BANDS = {1: [40, 80, 115], 2: [16, 60, 100, 140, 170]}   # G: dark / mid / normal / bright; B: highlight strengths


def _box(ind, r):
    """Fraction (0..255) of pixels in the (2r+1)^2 window where ind is set."""
    return np.asarray(Image.fromarray(ind.astype(np.uint8) * 255).filter(ImageFilter.BoxBlur(r)), dtype=np.uint8)


def _boxsum(a, r):
    """Window sums of an int plane (exact, via an integral image)."""
    k = 2 * r + 1
    p = np.pad(a.astype(np.int32), ((r + 1, r), (r + 1, r)), mode='edge')
    p[0, :] = 0; p[:, 0] = 0
    c = p.cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def speck(chan, keep, r, frac, edges):
    """chan: uint8 plane; keep: bool, pixels that vote and may change; edges: band limits.
    A pixel whose band covers less than frac of its window takes the mean value of the window's
    most common band. Returns a cleaned copy."""
    out = chan.copy()
    if frac <= 0 or not keep.any():
        return out
    band = np.digitize(chan, edges).astype(np.uint8)
    nb = len(edges) + 1
    area = (2 * r + 1) ** 2
    own = np.zeros(chan.shape, np.int32); best = np.zeros(chan.shape, np.int32); best_b = band.copy()
    for b in range(nb):
        ind = (band == b) & keep
        if not ind.any():
            continue
        cnt = _boxsum(ind, r)
        own = np.where(band == b, cnt, own)
        better = cnt > best
        best = np.where(better, cnt, best); best_b = np.where(better, b, best_b)
    hit = keep & (own < frac * area) & (best_b != band)
    if not hit.any():
        return out
    ys, xs = np.nonzero(hit)
    for b in np.unique(best_b[hit]):
        ind = (band == b) & keep
        s = _boxsum(np.where(ind, chan, 0), r); n = _boxsum(ind, r)
        m = hit & (best_b == b)
        out[m] = np.clip(np.rint(s[m] / np.maximum(n[m], 1)), 0, 255).astype(np.uint8)
    return out


def unify(chan, sel, labels, keep, rgb=None, near=56):
    """Inside sel, pixels are grouped by material and colour, and each group takes its most common
    value (only pixels in keep change). The largest group also takes in pixels of any material whose
    colour is within `near` of it, because painted strokes on a panel are often read as another
    material. Dark gaps and other materials form their own groups."""
    out = chan.copy()
    left = sel & keep
    if rgb is None:
        for k in np.unique(labels[left]):
            m = left & (labels == k)
            out[m] = np.bincount(chan[m], minlength=256).argmax()
        return out
    col = rgb.astype(np.int16)
    # Shading lines along panel borders sit on strong colour edges; they keep their values.
    y = Image.fromarray(np.ascontiguousarray(rgb)).convert('L')
    edge = (np.asarray(y.filter(ImageFilter.MaxFilter(5)), np.int16) - np.asarray(y.filter(ImageFilter.MinFilter(5)), np.int16)) > 70
    left &= ~edge
    first = True
    for _ in range(16):
        if not left.any():
            break
        ks, cnt = np.unique(labels[left], return_counts=True)
        k = ks[cnt.argmax()]
        med = np.median(rgb[left & (labels == k)], axis=0).astype(np.int16)
        m = left & (np.abs(col - med).max(-1) < near)
        if not first:
            m &= labels == k
        if not m.any():
            m = left & (labels == k)
        out[m] = np.bincount(chan[m], minlength=256).argmax()
        left &= ~m
        first = False
    return out


def radius(w, h):
    return max(2, round(4 * max(w, h) / 2048))


def clean_map(out, labels, amount, mask=None, channels=(1, 2)):
    """Global pass: amount 0 = off, 1 = default. out is the RGBA uint8 LightMap (changed in place)."""
    if amount <= 0:
        return out
    h, w = labels.shape
    keep = out[:, :, 0] >= 128
    if mask is not None:
        keep &= mask
    for c in channels:
        out[:, :, c] = speck(out[:, :, c], keep, radius(w, h), 0.15 * amount, BANDS[c])
    return out
