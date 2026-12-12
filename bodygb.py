"""Body shadow (G) and highlight (B) levels from Color (0.6). NumPy + Pillow at runtime.

Two tree ensembles (body_gb_model.npz) give class probabilities at a 1024 px analysis size.
Each pixel then takes the level that minimises the expected render-equivalent error under
the StellarToon - Base formulas (lit factor for G, specular mask for B), not just the most
likely class: a wrong G=0 costs far more than a wrong G=110.
"""
from pathlib import Path
import numpy as np
from PIL import Image
import hair, bodyskin

G_EDGES = [0, 8, 40, 80, 96, 105, 125, 256]
G_REP = np.array([0, 25, 60, 89, 100, 110, 140])
B_EDGES = [0, 16, 48, 96, 144, 192, 256]
B_REP = np.array([0, 30, 70, 120, 165, 220])


def g_class(g):
    return np.digitize(g, G_EDGES[1:-1])


def b_class(b):
    return np.digitize(b, B_EDGES[1:-1])


def _lit(g):
    ndl = np.linspace(-1, 1, 33)
    H = np.clip(0.5 * ndl + 0.5, 0.1, 1)
    ramp = 0.15 + 3.4 * (np.asarray(g, float)[:, None] / 255) * H[None]
    return np.clip((ramp - 0.29) / 0.71, 0, 1)


def _spec(b, n=10, w=0.02):
    ndh = np.linspace(0.8, 1, 9)
    x = ndh[None] ** n
    t = 1.01 - np.asarray(b, float)[:, None] / 255
    s = np.clip((x - (t - w)) / (2 * w), 0, 1)
    return s * s * (3 - 2 * s)


# Training oversampled the rare high-highlight classes; these factors restore the real class shares
# (true share / sampled share over the 58 training maps).
PRIOR_B = np.array([1.14, 1.14, 0.57, 0.60, 0.74, 0.56])

# cost[i, j]: render error of writing level i when the truth is class j
G_COST = np.abs(_lit(G_REP)[:, None] - _lit(G_REP)[None]).mean(2)
B_COST = np.abs(_spec(B_REP)[:, None] - _spec(B_REP)[None]).mean(2)


def decide(prob, cost, rep):
    """prob: (N, C) class probabilities -> level minimising expected cost."""
    return rep[(prob @ cost.T).argmin(1)]


def decide_maps(pg, pb, prior=None):
    h, w = pg.shape[:2]
    pg, pb = pg.reshape(h * w, -1), pb.reshape(h * w, -1)
    if prior is not None:  # undo the rare-class oversampling used in training
        pg, pb = pg * prior[0], pb * prior[1]
    g = decide(pg, G_COST, G_REP).reshape(h, w).astype(np.uint8)
    b = decide(pb, B_COST, B_REP).reshape(h, w).astype(np.uint8)
    return g, b


def highlight_maps(rgb, model=None):
    """Full-size uint8 class-probability planes: B (H, W, 6) for b_levels(), and for the shadow
    model two planes (H, W, 2) = P(G<40), P(G>=80), or None when the model has no G trees."""
    model = model or load()
    H, W = rgb.shape[:2]
    pg, pb = probs(rgb, model, only_b=not model['g'])
    up = lambda a: np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR))
    out = np.empty((H, W, pb.shape[2]), np.uint8)
    for c in range(pb.shape[2]):
        out[..., c] = up(pb[..., c])
    g = None
    if model['g']:
        g = np.stack([up(pg[..., 0] + pg[..., 1]), up(pg[..., 3:].sum(-1))], -1)
    return out, g


def shadow_fix(G, gplanes, keep, thr=0.6):
    """0.7 shadow rule on top of the rule map: confident always-dark areas -> 0, confident lit areas the
    rules darkened -> 100. Leave-one-character-out on 51 Festivity materials: render error 3.02 -> 2.77."""
    t = int(thr * 255)
    p0, p100 = gplanes[..., 0], gplanes[..., 1]
    dark = keep & (p0 > t)
    lift = keep & ~dark & (G < 80) & (p100 > t)
    G[dark] = 0
    G[lift] = 100
    return G


def b_levels(planes):
    p = planes.reshape(-1, planes.shape[-1]).astype(np.float32) * PRIOR_B
    return B_REP[(p @ B_COST.T).argmin(1)].reshape(planes.shape[:-1])


def features(rgb_small):
    return bodyskin.features(rgb_small)


_MODEL = None


def load(path=None):
    global _MODEL
    if path is None and _MODEL is not None:
        return _MODEL
    p = Path(path) if path else Path(__file__).with_name('body_gb_model.npz')
    with np.load(p) as z:
        m = {k: [z[n] for n in sorted(z.files) if n.startswith(k + '_')] for k in ('g', 'b')}
        m['prior'] = None
    if path is None:
        _MODEL = m
    return m


def predict_proba(trees, X, ncls):
    """Multi-class: exported leaves hold class distributions (columns 4..)."""
    import forest
    def part(se):
        Xc = X[se[0]:se[1]]
        XT, N = forest.columns(Xc)
        out = np.zeros((N, ncls), np.float32)
        for t in trees:
            out += t[forest.leaves(t, XT, N), 4:4 + ncls]
        return out
    return np.concatenate(forest.pmap(part, forest.chunks(len(X), 65536))) / len(trees)


def probs(rgb, model=None, vote=0.5, only_b=False):
    """Class probabilities at the analysis size: (pg (h,w,7), pb (h,w,6))."""
    model = model or load()
    sm = bodyskin.small(rgb)
    F, lab = bodyskin.cached_features(sm)
    h, w = sm.shape[:2]
    X = np.ascontiguousarray(F.reshape(F.shape[0], -1).T)
    pg = np.zeros((len(X), len(G_REP)), np.float32) if only_b or not model['g'] else predict_proba(model['g'], X, len(G_REP))
    if not only_b and model['g']:
        vote_g = False  # the shadow model was validated without region voting
    else:
        vote_g = True
    pb = predict_proba(model['b'], X, len(B_REP))
    if vote > 0:  # paint regions vote, as for hair shadows
        flat = lab.ravel()
        size = np.bincount(flat).astype(np.float32)
        big = (size >= 20)[flat][:, None]
        for p in ((pb,) if only_b or not vote_g else (pg, pb)):
            mean = np.stack([np.bincount(flat, p[:, c]) / size for c in range(p.shape[1])], 1)[flat]
            p[:] = np.where(big, (1 - vote) * p + vote * mean, p)
    return pg.reshape(h, w, -1), pb.reshape(h, w, -1)


def levels(rgb, model=None, vote=0.5, prior=True):
    """G and B level maps at full resolution (uint8)."""
    model = model or load()
    H, W = rgb.shape[:2]
    pg, pb = probs(rgb, model, vote)
    h, w = pg.shape[:2]
    g, b = decide_maps(pg, pb, model.get('prior') if prior else None)
    up = lambda a: np.asarray(Image.fromarray(a).resize((W, H), Image.Resampling.NEAREST))
    return up(g), up(b)
