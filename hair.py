"""Stellar Studio hair LightMap generator (0.4).

Layers, following the hair research and the StellarToon - Hair node maths:
  M  lit / shadow mask            -> G (base G or 0) and R (lit R or dark R)
  H  painted highlight mask       -> B (independent; may overlap shadow)
  A  constant (Hair shader does not use material IDs)

M and H come from small axis-aligned tree ensembles trained on official pairs
(hair_model.npz).  Inference needs only NumPy and Pillow.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

WORK = 1024  # analysis resolution (longest side)
SHADOW_THR = 0.5  # tuned on held-out characters, see hairtune.py
SHINE_THR = 0.7  # 0.5 -> 0.7: held-out highlight F1 36.4 -> 40.6, fewer stray pink strands
ADAPT = 0.0  # per-image Otsu blend; neutral on average (hairtune), kept as an option
RED_SHARE = 0.6  # strongly red hair: 0.3 region-growing rule beats the model (Argenti, Himeko, Himeko Nova)

PRESETS = {
    # name: dark R, lit R, base G, highlight G, highlight B, alpha
    'red':      dict(dark_r=255, lit_r=255, base_g=100, hi_g=100, hi_b=130, alpha=255),   # Argenti, Boothill, Jing Yuan
    'black':    dict(dark_r=0,   lit_r=255, base_g=100, hi_g=100, hi_b=255, alpha=255),   # Mydeimos, Jiaoqiu, Black Swan
    'nearblack':dict(dark_r=20,  lit_r=255, base_g=100, hi_g=100, hi_b=219, alpha=255),   # Firefly, Dan Heng, Hanya
    'deepred':  dict(dark_r=188, lit_r=255, base_g=100, hi_g=100, hi_b=248, alpha=255),   # Ruan Mei
}
DEFAULT = dict(preset='red', shadow=1.0, shine=1.0, highlight=True, smooth=1.0, vote=0.5, alpha=None, engine='auto')


# ---------------------------------------------------------------- features
def _blur(a, r):
    return np.asarray(Image.fromarray(a).filter(ImageFilter.BoxBlur(r)), np.float32)


def _minmax(a, r):
    # Separable square min/max: O(r) per pixel instead of PIL's O(r^2).
    from numpy.lib.stride_tricks import sliding_window_view as win
    k = 2 * r + 1
    p = np.pad(a, r, mode='edge')
    lo = win(win(p, k, axis=1).min(-1), k, axis=0).min(-1)
    hi = win(win(p, k, axis=1).max(-1), k, axis=0).max(-1)
    return lo.astype(np.float32), hi.astype(np.float32)


def _kmeans(x, k, seed=7, it=12):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)]
    for _ in range(it):
        lab = ((x[:, None, :] - c[None]) ** 2).sum(2).argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                c[j] = x[m].mean(0)
    return c


def features(rgb):
    """rgb: HxWx3 uint8 at work resolution -> (F, H, W) float32 feature stack."""
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    L = 0.299 * r + 0.587 * g + 0.114 * b
    L8 = np.clip(L, 0, 255).astype(np.uint8)
    mx, mn = a.max(2), a.min(2)
    sat = (mx - mn) / (mx + 1)
    # opponent chroma, used for hue clusters and hue features
    c1, c2 = r - g, 0.5 * (r + g) - b
    hue = np.arctan2(c2, c1)
    h, w = L.shape
    fs = [L, mx - mn, sat * 255, np.cos(hue) * (mx - mn), np.sin(hue) * (mx - mn)]
    # global rank of luminance
    flat = np.sort(L8.ravel())
    fs.append(np.searchsorted(flat, L8, side='right') / flat.size * 255)
    # colour clusters on chroma, then rank of L inside own cluster
    step = max(1, int(np.sqrt(h * w / 6000)))
    sample = np.stack([c1[::step, ::step].ravel(), c2[::step, ::step].ravel()], 1)
    cent = _kmeans(sample, 5)
    lab = ((np.stack([c1, c2], -1)[..., None, :] - cent) ** 2).sum(-1).argmin(-1)
    rank = np.zeros_like(L)
    cmean = np.zeros_like(L)
    for j in range(len(cent)):
        m = lab == j
        if not m.any():
            continue
        v = np.sort(L8[m])
        rank[m] = np.searchsorted(v, L8[m], side='right') / v.size * 255
        cmean[m] = v.mean()
    fs += [rank, L - cmean]
    # multi-scale local relative lightness (scales in px at 1024)
    s = max(h, w) / 1024
    for rad in (2, 6, 16, 40):
        rr = max(1, round(rad * s))
        fs.append(L - _blur(L8, rr))
    for rad in (3, 10, 28):
        rr = max(1, round(rad * s))
        lo, hi = _minmax(L8, rr)
        fs.append((L - lo) / (hi - lo + 8) * 255)
        fs.append(hi - lo)
    # chroma deviation from local mean (painted glints often shift hue slightly)
    for rad in (4, 14):
        rr = max(1, round(rad * s))
        fs.append(np.abs(r - _blur(a[..., 0].astype(np.uint8), rr)) + np.abs(g - _blur(a[..., 1].astype(np.uint8), rr)) + np.abs(b - _blur(a[..., 2].astype(np.uint8), rr)))
    return np.stack(fs).astype(np.float32)


NAMES = ['L', 'chroma', 'sat', 'hue_c', 'hue_s', 'rankG', 'rankC', 'dC',
         'd2', 'd6', 'd16', 'd40', 'p3', 'rg3', 'p10', 'rg10', 'p28', 'rg28', 'cd4', 'cd14']
REGION_SRC = ['L', 'rankG', 'rankC', 'dC', 'd16', 'd40', 'p28']
NAMES = NAMES + ['reg_' + n for n in REGION_SRC] + ['reg_size', 'reg_ring', 'reg_rank']


def segment(rgb, tol=4):
    """Connected runs of slowly changing paint (4-neighbour, max channel step <= tol)."""
    a = rgb.astype(np.int16)
    h, w = a.shape[:2]
    cut = np.ones((h, w), bool)
    cut[:, 1:] = np.abs(np.diff(a, axis=1)).max(2) > tol
    runs = np.cumsum(cut.ravel()).reshape(h, w) - 1
    parent = np.arange(int(runs.max()) + 1, dtype=np.int64)
    vert = np.abs(np.diff(a, axis=0)).max(2) <= tol
    u, v = runs[1:][vert], runs[:-1][vert]
    pair = np.unique(np.minimum(u, v) * (1 << 32) + np.maximum(u, v))
    u, v = pair & ((1 << 32) - 1), pair >> 32
    while len(u):
        np.minimum.at(parent, u, v)
        np.minimum.at(parent, v, parent[u])
        while True:
            q = parent[parent]
            if np.array_equal(q, parent):
                break
            parent = q
        u, v = parent[u], parent[v]
        m = u != v
        u, v = u[m], v[m]
    lab = parent[runs]
    _, lab = np.unique(lab, return_inverse=True)
    return lab.reshape(h, w)


def quantize(rgb, k=14):
    """Per-image colour quantisation in (L, opponent chroma); stops gradients chaining regions."""
    a = rgb.astype(np.float32)
    L = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    X = np.stack([L * 1.5, a[..., 0] - a[..., 1], 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]], -1)
    h, w = L.shape
    step = max(1, int(np.sqrt(h * w / 8000)))
    cent = _kmeans(X[::step, ::step].reshape(-1, 3).copy(), k)
    q = np.empty((h, w), np.uint8)
    for j in range(0, h, 128):
        q[j:j + 128] = ((X[j:j + 128, :, None, :] - cent) ** 2).sum(-1).argmin(-1)
    return q


def region_features(F, rgb):
    q = quantize(rgb)
    lab = segment(np.repeat(q[..., None], 3, 2), 0)
    n = lab.max() + 1
    flat = lab.ravel()
    size = np.bincount(flat, minlength=n).astype(np.float32)
    out = []
    for name in REGION_SRC:
        f = F[NAMES.index(name)].ravel()
        out.append((np.bincount(flat, f, minlength=n) / size)[lab])
    out.append(np.log1p(size)[lab] * 20)
    # region darkness against its wide surroundings (ring approximated by a wide blur)
    L = F[0]
    s = max(L.shape) / 1024
    wide = _blur(np.clip(L, 0, 255).astype(np.uint8), max(2, round(48 * s)))
    out.append(((np.bincount(flat, (L - wide).ravel(), minlength=n)) / size)[lab])
    # rank of the region mean among all regions, area weighted
    mean = np.bincount(flat, L.ravel(), minlength=n) / size
    order = np.argsort(mean)
    cum = np.cumsum(size[order]) / size.sum()
    r = np.empty(n, np.float32); r[order] = cum * 255
    out.append(r[lab])
    return np.stack(out).astype(np.float32), lab


def otsu(v):
    h = np.bincount(v.ravel(), minlength=256).astype(np.float64)
    if h.sum() == 0:
        return 128.0
    p = h / h.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256)); mt = mu[-1]
    between = (mt * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(between.argmax())


def full_features(rgb):
    F = features(rgb)
    R, lab = region_features(F, rgb)
    return np.concatenate([F, R]), lab


# ---------------------------------------------------------------- trees
def _walk(t, X, cols=None):
    import forest
    XT, N = cols if cols is not None else forest.columns(X)
    return t[:, 4][forest.leaves(t, XT, N)]


def predict(trees, X, cascade=0, gate=0.15):
    """Mean leaf probability. cascade=k: after k trees, only pixels whose running mean
    exceeds `gate` are evaluated further (rare classes such as highlights)."""
    if not trees:
        return np.zeros(len(X), np.float32)
    import forest
    if len(X) > 131072:  # 0.7.1: rows are independent; run row chunks side by side
        return np.concatenate(forest.pmap(lambda se: predict(trees, X[se[0]:se[1]], cascade, gate), forest.chunks(len(X), 65536)))
    cols = forest.columns(X)
    if not cascade or cascade >= len(trees):
        return (sum(_walk(t, X, cols) for t in trees) / len(trees)).astype(np.float32)
    head = sum(_walk(t, X, cols) for t in trees[:cascade]) / cascade
    out = head.astype(np.float32) * cascade / len(trees)
    idx = np.nonzero(head > gate)[0]
    if len(idx):
        Xi = X[idx]
        ci = forest.columns(Xi)
        out[idx] += sum(_walk(t, Xi, ci) for t in trees[cascade:]) / len(trees)
    return out


_MODEL = None


def load(path=None):
    global _MODEL
    if path is None:
        if _MODEL is None:
            p = Path(__file__).with_name('hair_model.npz')
            with np.load(p) as z:
                _MODEL = {k: [z[n] for n in sorted(z.files) if n.startswith(k + '_')] for k in ('shadow', 'shine')}
        return _MODEL
    with np.load(path) as z:
        return {k: [z[n] for n in sorted(z.files) if n.startswith(k + '_')] for k in ('shadow', 'shine')}


def _majority(mask, r):
    if r < 1:
        return mask
    a = np.pad(mask.astype(np.int32), r, mode='edge')
    a = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    n = 2 * r + 1
    s = a[n:, n:] - a[:-n, n:] - a[n:, :-n] + a[:-n, :-n]
    return s * 2 > n * n


def red_share(rgb):
    a = rgb[::4, ::4].astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return float(np.mean((r > g + 55) & (r > b + 50)))


def use_classic(rgb, opt=None):
    e = {**DEFAULT, **(opt or {})}['engine']
    return e == 'classic' or (e == 'auto' and red_share(rgb) > RED_SHARE)


def collapsed(ps, opt=None):
    """Model is unsure and keeps almost no shadow (grey dark hair such as Dan Heng):
    fall back to the 0.3 percentile rule. Only Dan Heng triggers among the 53 official hairs."""
    if {**DEFAULT, **(opt or {})}['engine'] != 'auto':
        return False
    q = ps[::4, ::4]
    return bool((q > SHADOW_THR).mean() < 0.12 and q.mean() > 0.2)


def classic_shadow(rgb_full, opt=None):
    """Stellar Studio 0.3 shadow rule (red paint region growing / percentile cut)."""
    import detail
    opt = {**DEFAULT, **(opt or {})}
    cut = detail.cut(Image.fromarray(rgb_full), {'shadow': opt['shadow'], 'shine': 1, 'median': 7})
    return (cut == 0).astype(np.float32)


def masks(rgb_full, opt=None, model=None):
    """Model probability maps for shadow and highlight at full resolution."""
    opt = {**DEFAULT, **(opt or {})}
    model = model or load()
    H, W = rgb_full.shape[:2]
    scale = min(1.0, WORK / max(H, W))
    im = Image.fromarray(rgb_full)
    small = np.asarray(im.resize((max(1, round(W * scale)), max(1, round(H * scale))), Image.Resampling.BOX)) if scale < 1 else rgb_full
    F, lab = full_features(small)
    h, w = small.shape[:2]
    # Shadow at half density, then back to analysis size; the region vote re-aligns edges.
    Fs = F[:, ::2, ::2]
    hs, ws = Fs.shape[1:]
    ps = predict(model['shadow'], np.ascontiguousarray(Fs.reshape(F.shape[0], -1).T)).reshape(hs, ws)
    ps = np.asarray(Image.fromarray((ps * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255
    X = np.ascontiguousarray(F.reshape(F.shape[0], -1).T)
    ph = predict(model['shine'], X, cascade=6).reshape(h, w)
    # Paint regions vote: shadows in official maps follow whole paint layers.
    vote = opt.get('vote', 0.5)
    if vote > 0:
        flat = lab.ravel()
        size = np.bincount(flat)
        mean = np.bincount(flat, ps.ravel()) / size
        big = (size >= 30)[lab]
        ps = np.where(big, (1 - vote) * ps + vote * mean[lab], ps)
    up = lambda p: np.asarray(Image.fromarray((p * 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR), np.float32) / 255
    return up(ps), up(ph)


def params(opt):
    """Channel values: preset, then any explicit per-value override from the UI."""
    opt = {**DEFAULT, **(opt or {})}
    p = dict(PRESETS.get(opt['preset'], PRESETS['red']))
    for k in p:
        if opt.get(k) is not None:
            p[k] = int(np.clip(opt[k], 0, 255))
    return p


def layers(ps, ph, opt=None, fixed=False):
    """Boolean shadow / highlight layers from probabilities.
    fixed=True: ps is already a decided mask (classic rule applied the shadow slider itself)."""
    opt = {**DEFAULT, **(opt or {})}
    H, W = ps.shape
    # Sliders shift decision thresholds: >1 means more shadow / more highlight.
    base = SHADOW_THR
    if opt.get('adapt', ADAPT) > 0:
        # Per-image cut on the probability histogram: the model ranks shadow well but its
        # confidence level varies by character (Argenti, Dan Heng sit around 0.3).
        q = (ps * 255).astype(np.uint8)
        t_img = otsu(q[::2, ::2]) / 255
        base = (1 - opt.get('adapt', ADAPT)) * SHADOW_THR + opt.get('adapt', ADAPT) * t_img
    thr = 0.5 if fixed else np.clip(base - 0.25 * (opt['shadow'] - 1), 0.05, 0.95)
    r = max(0, round(opt['smooth'] * max(H, W) / 1024))
    dark = _majority(_majority(ps > thr, r), max(0, r // 2))
    hi = np.zeros_like(dark)
    if opt['highlight']:
        hthr = np.clip(SHINE_THR - 0.25 * (opt['shine'] - 1), 0.05, 0.98)
        hi = _majority(ph > hthr, max(0, r // 2)) if r else ph > hthr
    return dark, hi


def encode(dark, hi, p):
    """Pack layers. Highlight may sit on shadow: (dark_r, 0, hi_b) like Castorice / Evernight."""
    H, W = dark.shape
    out = np.empty((H, W, 4), np.uint8)
    out[..., 0] = np.where(dark, p['dark_r'], p['lit_r'])
    out[..., 1] = np.where(dark, 0, np.where(hi, p['hi_g'], p['base_g']))
    out[..., 2] = np.where(hi, p['hi_b'], 0)
    out[..., 3] = p['alpha']
    return out


def compose(rgb_full, ps, ph, opt=None, fixed=False):
    dark, hi = layers(ps, ph, opt, fixed)
    return encode(dark, hi, params(opt))


def generate(im, opt=None, model=None):
    rgb = np.asarray(im.convert('RGBA'))[..., :3].copy()  # hidden RGB under alpha=0 is kept
    ps, ph = masks(rgb, opt, model)
    fixed = use_classic(rgb, opt) or collapsed(ps, opt)
    if fixed:
        ps = classic_shadow(rgb, opt)
    return Image.fromarray(compose(rgb, ps, ph, opt, fixed))
