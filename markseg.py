"""0.8.3: point-prompt selection, in the spirit of Segment Anything's add / remove points.

Green points say "this belongs", red points say "this does not". All points of one material are
solved together (not as separate flood fills), so a red point between two green areas cuts the
selection along the weakest colour edge between them.

Method: seeded watershed on colour edges. The edge between two neighbouring pixels costs the largest
channel difference. Going up through cost levels, each connected piece takes the label of the points
it reaches first; where green and red reach the same piece at the same level, both grow outward step
by step and meet in between. Green never spreads across an edge above the sensitivity `tol`, so a
single green point selects one connected piece of similar paint, like before.

Big pictures are solved at most 1024 px wide; the boundary is then refined at full resolution by
giving each border pixel the label of the neighbouring cell with the closest colour.
Only numpy and Pillow are used.
"""
import numpy as np
from PIL import Image, ImageFilter

LEVELS = (1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 24, 28, 32, 38, 45, 52, 60, 70, 80, 95, 110, 120)
MAX_SIDE = 768
_memo = {}


def _prep(rgb):
    key = (id(rgb), rgb.shape, rgb[::97, ::89].tobytes())
    hit = _memo.get('k') == key and _memo.get('v')
    if hit:
        return hit
    h, w = rgb.shape[:2]
    f = max(1, int(np.ceil(max(h, w) / MAX_SIDE)))
    low = np.asarray(Image.fromarray(np.ascontiguousarray(rgb)).reduce(f)) if f > 1 else rgb
    a = low.astype(np.int16)
    wh = np.abs(np.diff(a, axis=1)).max(2)   # edge (y,x)-(y,x+1)
    wv = np.abs(np.diff(a, axis=0)).max(2)   # edge (y,x)-(y+1,x)
    if f > 1:
        # Averaging cells softens hard paint edges; a cell that holds a hard edge at full size
        # keeps that strength, so selections stop at material borders.
        full = rgb.astype(np.int16)
        g = np.zeros((h, w), np.int16)
        g[:, :-1] = np.abs(np.diff(full, axis=1)).max(2)
        g[:-1] = np.maximum(g[:-1], np.abs(np.diff(full, axis=0)).max(2))
        cell = _maxpool(g, f)
        wh = np.maximum(wh, np.minimum(cell[:, 1:], cell[:, :-1]))
        wv = np.maximum(wv, np.minimum(cell[1:], cell[:-1]))
    wh = np.minimum(wh, 255).astype(np.uint8); wv = np.minimum(wv, 255).astype(np.uint8)
    v = dict(f=f, low=low, wh=wh, wv=wv)
    _memo.clear(); _memo['k'] = key; _memo['v'] = v
    return v


def _maxpool(g, f):
    h, w = g.shape
    H, W = -(-h // f), -(-w // f)
    p = np.zeros((H * f, W * f), g.dtype); p[:h, :w] = g
    return p.reshape(H, f, W, f).max((1, 3))


def _components(hok, vok):
    """4-connected pieces where horizontal / vertical steps are allowed. Returns labels."""
    h, w = vok.shape[0] + 1, hok.shape[1] + 1
    cuts = np.ones((h, w), bool); cuts[:, 1:] = ~hok
    runs = np.cumsum(cuts, dtype=np.int32).reshape(h, w) - 1
    parent = np.arange(int(runs[-1, -1]) + 1, dtype=np.int32)
    vert = vok.copy()
    vert[:, 1:] &= cuts[1:, 1:] | cuts[:-1, 1:] | ~vert[:, :-1]
    u, v = runs[1:][vert], runs[:-1][vert]
    while len(u):
        np.minimum.at(parent, np.maximum(u, v), np.minimum(u, v))
        while True:
            q = parent[parent]
            if np.array_equal(q, parent):
                break
            parent = q
        u = parent[u]; v = parent[v]; m = u != v; u = u[m]; v = v[m]
    return parent[runs]


def _dil(m, k):
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(k))) > 0


def _grow(A, todo, hok, vok, c=4):
    """Green and red pixels that reached the same piece at the same level share it: each open pixel
    goes to the nearer side (worked out on a coarse grid, then finished pixel by pixel where both meet).
    Inside such a piece there is no colour edge left to follow, so nearness is what decides."""
    ys, xs = np.nonzero(todo)
    H, W = A.shape
    y0, y1, x0, x1 = max(0, ys.min() - c), min(H, ys.max() + c + 1), max(0, xs.min() - c), min(W, xs.max() + c + 1)
    S = np.s_[y0:y1, x0:x1]
    a = A[S].copy(); t = todo[S]
    h, w = a.shape
    Hc, Wc = -(-h // c), -(-w // c)
    def pool(m):
        p = np.zeros((Hc * c, Wc * c), bool); p[:h, :w] = m
        return p.reshape(Hc, c, Wc, c).any((1, 3))
    F, B = pool(a == 1), pool(a == 2)
    # coarse nearest-side fill
    for _ in range(Hc + Wc):
        empty = ~(F | B)
        if not empty.any():
            break
        F2 = _dil(F, 3) & empty; B2 = _dil(B, 3) & empty
        if not (F2.any() or B2.any()):
            break
        F |= F2; B |= B2
    up = lambda m: np.repeat(np.repeat(m, c, 0), c, 1)[:h, :w]
    Fu, Bu = up(F), up(B)
    a[t & (a == 0) & Fu & ~Bu] = 1
    a[t & (a == 0) & Bu & ~Fu] = 2
    for _ in range(4 * c):
        open_ = t & (a == 0)
        if not open_.any():
            break
        f = _dil(a == 1, 3) & open_; b = _dil(a == 2, 3) & open_ & ~f
        if not (f.any() or b.any()):
            break
        a[f] = 1; a[b] = 2
    a[t & (a == 0)] = 1
    A[S] = np.where(t, a, A[S])


BIG = np.float32(1e9)


def _sweep(D, ch, cv, rounds=6):
    """Geodesic distance by fast sweeping: each pass along rows or columns is an exact prefix scan
    D[x] = min_k (D[k] + cost(k..x)), done with cumsum + minimum.accumulate."""
    def scan(D, c):  # left to right along axis 1; c[:, x] = cost of the step x-1 -> x
        S = np.zeros(D.shape, np.float64); S[:, 1:] = np.cumsum(c, axis=1, dtype=np.float64)
        return np.minimum(D, (S + np.minimum.accumulate(D - S, axis=1)).astype(np.float32))
    for _ in range(rounds):
        old = D
        D = scan(D, ch)
        D = scan(D[:, ::-1], ch[:, ::-1])[:, ::-1]
        D = scan(D.T, cv.T).T
        D = scan(D.T[:, ::-1], cv.T[:, ::-1])[:, ::-1].T
        if np.array_equal(D, old):
            break
    return D


def segment(rgb, points, tol=16):
    """points: [{'x': 0..1, 'y': 0..1, 's': 1 or -1}]. Returns a full-size bool mask.
    Each pixel goes to the kind of point (green or red) it is nearest to, where a step costs more the
    stronger the colour edge it crosses; green cannot cross edges above `tol` or reach colours far
    from every green point."""
    h, w = rgb.shape[:2]
    if not any(p.get('s', 1) > 0 for p in points):
        return np.zeros((h, w), bool)
    P = _prep(rgb); f, low, wh, wv = P['f'], P['low'], P['wh'], P['wv']
    lh, lw = low.shape[:2]
    G = np.full((lh, lw), BIG, np.float32); R = np.full((lh, lw), BIG, np.float32)
    seeds = []
    for p in points:
        y = min(lh - 1, max(0, int(p['y'] * lh))); x = min(lw - 1, max(0, int(p['x'] * lw)))
        if p.get('s', 1) > 0:
            G[y, x] = 0; seeds.append(low[y, x].astype(np.int16))
        else:
            R[y, x] = 0
    # step cost: 1 per pixel plus a strong penalty for crossing colour edges
    ch = (1 + (wh.astype(np.float32) / 3) ** 2).astype(np.float32)
    cv = (1 + (wv.astype(np.float32) / 3) ** 2).astype(np.float32)
    gh = np.where(wh <= tol, ch, BIG).astype(np.float32); gv = np.where(wv <= tol, cv, BIG).astype(np.float32)
    drift = max(48, 2.5 * tol)
    near = np.zeros((lh, lw), bool)
    for c in seeds:
        near |= np.abs(low.astype(np.int16) - c).max(2) <= drift
    # green may not step into far colours
    gh = np.where(near[:, 1:] & near[:, :-1], gh, BIG); gv = np.where(near[1:] & near[:-1], gv, BIG)
    G = _sweep(G, gh, gv)
    if (R == 0).any():
        R = _sweep(R, ch, cv)
    fg = (G < BIG / 2) & (G <= R)
    out = fg if f == 1 else _refine(rgb, low, fg, f)
    return _close(out)


def _close(m, k=5):
    """Ink lines and thin gaps inside a selection (narrower than about k pixels) join it, so fold
    lines on a coat take the coat's material. Outer borders are unchanged."""
    if not m.any():
        return m
    im = Image.fromarray(m.astype(np.uint8) * 255)
    c = np.asarray(im.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))) > 0
    return m | c


def _refine(rgb, low, fg, f):
    """Upsample the low-res answer; along its border each pixel takes the label of the neighbouring
    cell (3x3) whose mean colour is closest to the pixel."""
    h, w = rgb.shape[:2]
    lh, lw = fg.shape
    out = np.repeat(np.repeat(fg, f, 0), f, 1)[:h, :w]
    pad = np.pad(fg, 1, mode='edge')
    mixed = np.zeros_like(fg)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            mixed |= pad[dy:dy + lh, dx:dx + lw] != fg
    cy, cx = np.nonzero(mixed)
    if not len(cy):
        return out
    # full-res pixels of the border cells
    oy, ox = np.meshgrid(np.arange(f), np.arange(f), indexing='ij')
    py = (cy[:, None] * f + oy.ravel()[None]).ravel(); px = (cx[:, None] * f + ox.ravel()[None]).ravel()
    ok = (py < h) & (px < w); py, px = py[ok], px[ok]
    cyy, cxx = py // f, px // f
    col = rgb[py, px].astype(np.int16)
    lowp = np.pad(low.astype(np.int16), ((1, 1), (1, 1), (0, 0)), mode='edge')
    fgp = np.pad(fg, 1, mode='edge')
    best = np.full(len(py), 1 << 14, np.int32); lab = out[py, px].copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            c = lowp[cyy + dy, cxx + dx]
            d = np.abs(col - c).sum(1)
            if dy == 1 and dx == 1:
                d = d - 1          # ties keep the pixel's own cell
            better = d < best
            best = np.where(better, d, best)
            lab = np.where(better, fgp[cyy + dy, cxx + dx], lab)
    out[py, px] = lab
    return out
