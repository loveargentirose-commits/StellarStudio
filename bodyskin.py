"""Skin detection and skin LightMap encoding for body maps (0.5). NumPy + Pillow only.

Detection: tree ensemble (skin_model.npz) on luminance / colour / paint-region features at a
1024 px analysis size, then a paint-region vote. Trained on official maps, label = skin
(material region 1, no specular, skin-coloured paint), leave-character-out validated.

Encoding, following the official maps and the user's hand method:
  gradient  G = 89 .. 172 by skin brightness (Mydei; hand method 255,89,0 -> 255,172,0)
  flat      G = 100 (Guinaifen, March 7th, Hook, Hanya)
  R = 255, B = 0, A = 5 (material region 1, about 2 % opacity)
  dark details inside skin (lashes, mouth, lines) -> 254,0,0 (G = 0)
  tattoos / prints enclosed by skin inherit the surrounding skin gradient (Mydei's tattoos)
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import hair

WORK = 1024
SKIN_A = 5
G_DARK, G_LIGHT = 89, 172


def _box(a, r):
    return np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(r)), np.float32)


def features(rgb):
    F, lab = hair.full_features(rgb)
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    s = max(rgb.shape[:2]) / 1024
    extra = [r, g, b, r - g, g - b, r - b]
    for rad in (4, 16):
        rr = max(1, round(rad * s))
        mr, mg, mb = _box(r, rr), _box(g, rr), _box(b, rr)
        extra += [mr - mg, mg - mb, mr - mb]
    tone = (r >= g) & (g >= b - 4) & (r - b >= 12) & (r - b <= 150) & (r >= 110)
    extra.append(tone * 255.0)
    extra.append(_box(tone * 255.0, max(1, round(10 * s))))
    return np.concatenate([F, np.stack(extra).astype(np.float32)]), lab


_FEAT = {}


def cached_features(sm):
    """features() for the analysis-size image, shared by the skin and highlight models."""
    import hashlib
    k = (hashlib.sha1(sm.tobytes()).digest(), sm.shape)
    if k not in _FEAT:
        _FEAT.clear(); _FEAT[k] = features(sm)
    return _FEAT[k]


NAMES = hair.NAMES + ['r', 'g', 'b', 'r-g', 'g-b', 'r-b'] + [f'{k}{s}' for s in (4, 16) for k in ('mrg', 'mgb', 'mrb')] + ['tone', 'tone10']

_MODEL = None


def load(path=None):
    global _MODEL
    p = Path(path) if path else Path(__file__).with_name('skin_model.npz')
    if path is None and _MODEL is not None:
        return _MODEL
    with np.load(p) as z:
        m = [z[k] for k in sorted(z.files)]
    if path is None:
        _MODEL = m
    return m


def small(rgb):
    H, W = rgb.shape[:2]
    s = min(1.0, WORK / max(H, W))
    if s >= 1:
        return rgb
    return np.asarray(Image.fromarray(rgb).resize((max(1, round(W * s)), max(1, round(H * s))), Image.Resampling.BOX))


def probability(rgb, model=None, vote=0.6):
    """Skin probability at full resolution."""
    model = model or load()
    H, W = rgb.shape[:2]
    sm = small(rgb)
    F, lab = cached_features(sm)
    h, w = sm.shape[:2]
    p = hair.predict(model, np.ascontiguousarray(F.reshape(F.shape[0], -1).T), cascade=6, gate=0.1).reshape(h, w)
    if vote > 0:
        flat = lab.ravel()
        size = np.bincount(flat)
        mean = np.bincount(flat, p.ravel()) / size
        big = (size >= 20)[lab]
        p = np.where(big, (1 - vote) * p + vote * mean[lab], p)
    return np.asarray(Image.fromarray((p * 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR), np.float32) / 255


def mask(p, thr=0.5, smooth=1.0):
    H, W = p.shape
    m = p > thr
    r = max(0, round(smooth * max(H, W) / 2048))
    return hair._majority(m, r) if r else m


def _fill(m, r):
    """Morphological closing: tattoo strokes and prints enclosed by skin join the skin.
    Done at <=1024 px (radius scaled): the full-size rank filter took ~8 s on 4K maps."""
    if r < 1:
        return m
    H, W = m.shape
    s = min(1.0, 1024 / max(H, W))
    rs = max(1, round(r * s))
    small = Image.fromarray(m.astype(np.uint8) * 255).resize((max(1, round(W * s)), max(1, round(H * s))), Image.Resampling.BOX)
    k = 2 * rs + 1
    closed = small.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
    return np.asarray(closed.resize((W, H), Image.Resampling.BILINEAR)) > 127


def fill_holes(skin, max_frac=0.015, rel=0.6):
    """Non-skin pieces enclosed by one skin piece (tattoos, prints, small marks) join it,
    if they are smaller than `rel` of that skin piece and `max_frac` of the image."""
    import decor
    H, W = skin.shape
    s = min(1.0, 1024 / max(H, W))
    sm = np.asarray(Image.fromarray(skin.astype(np.uint8) * 255).resize((max(1, round(W * s)), max(1, round(H * s))), Image.Resampling.NEAREST)) > 0
    h, w = sm.shape
    sl, ns = decor.label(sm)
    hl, nh = decor.label(~sm)
    if not ns or not nh:
        return skin
    ssize = np.bincount(sl.ravel(), minlength=ns + 1)
    hsize = np.bincount(hl.ravel(), minlength=nh + 1)
    border = np.zeros(nh + 1, bool)
    border[np.unique(np.concatenate([hl[0], hl[-1], hl[:, 0], hl[:, -1]]))] = True
    # which skin piece touches each hole (4-neighbours); a hole touching two pieces is not enclosed
    touch = np.zeros(nh + 1, np.int64); multi = np.zeros(nh + 1, bool)
    for a, b in ((hl[1:], sl[:-1]), (hl[:-1], sl[1:]), (hl[:, 1:], sl[:, :-1]), (hl[:, :-1], sl[:, 1:])):
        m = (a > 0) & (b > 0)
        ha, sb = a[m], b[m]
        first = touch[ha] == 0
        touch[ha[first]] = sb[first]
        multi[ha[(touch[ha] != sb)]] = True
    ok = (~border) & (~multi) & (touch > 0) & (hsize < rel * ssize[touch]) & (hsize < max_frac * h * w)
    ok[0] = False
    filled = sm | ok[hl]
    return skin | (np.asarray(Image.fromarray(filled.astype(np.uint8) * 255).resize((W, H), Image.Resampling.NEAREST)) > 0)


def encode(rgb, skin, style='gradient', dark_cut=70):
    """Return (region, R, G, B, A) arrays for skin pixels. region: final skin mask incl. enclosed tattoos."""
    H, W = skin.shape
    Y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    r = max(1, round(max(H, W) / 512))
    region = fill_holes(_fill(skin, r) | skin)
    c = rgb.astype(np.int16)
    inked = (c[..., 0] - c[..., 1] > 60) & (c[..., 0] > 90)  # saturated red tattoo paint is not a dark detail
    dark = region & (Y < dark_cut) & ~inked
    paint = region & ~dark
    G = np.full((H, W), 100.0, np.float32)
    if style == 'gradient' and paint.any():
        # Brightness from genuine skin only, spread over enclosed tattoos (normalised masked blur).
        base = skin & ~dark
        rr = max(2, round(max(H, W) / 256))
        import decor
        num = decor._box(np.where(base, Y, 0).astype(np.float32), rr)
        den = decor._box(base.astype(np.float32), rr)
        smoothY = num / np.maximum(den, 1e-3)
        Ys = np.where(base, Y, smoothY)
        lo, hi = np.percentile(Y[base], [5, 97]) if base.sum() > 50 else (150, 235)
        t = np.clip((Ys - lo) / max(8, hi - lo), 0, 1)
        G = G_DARK + (G_LIGHT - G_DARK) * t
    R = np.where(dark, 254, 255)
    G = np.where(dark, 0, G)
    return region, R, np.clip(np.rint(G), 0, 255), np.zeros((H, W)), np.full((H, W), SKIN_A)
