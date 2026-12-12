"""Fast exact traversal of the exported decision trees (NumPy only).
Every row walks a fixed number of levels; leaves point to themselves, so rows that reached a
leaf early just stay there. Comparisons and leaf sums are the same as the old walkers, so the
results are identical; it avoids the per-level compaction, which was the slow part."""
import numpy as np

_PREP = {}


def prep(t):
    k = id(t)
    hit = _PREP.get(k)
    if hit is not None and hit[0] is t:
        return hit[1]
    feat = t[:, 0].astype(np.int64)
    leaf = feat < 0
    idx = np.arange(len(t), dtype=np.int32)
    left = np.where(leaf, idx, t[:, 2].astype(np.int32))
    right = np.where(leaf, idx, t[:, 3].astype(np.int32))
    depth = np.zeros(len(t), np.int32)
    for i in range(len(t)):  # parents come before children in exported trees
        if not leaf[i]:
            depth[left[i]] = depth[i] + 1
            depth[right[i]] = depth[i] + 1
    p = (np.where(leaf, 0, feat), t[:, 1], left, right, int(depth.max()))
    _PREP[k] = (t, p)
    return p


def columns(X):
    """X (N, F) -> flat feature-major array used by leaves()."""
    return np.ascontiguousarray(np.asarray(X).T).ravel(), len(X)


def leaves(t, XT, N):
    feat, thr, left, right, depth = prep(t)
    rows = np.arange(N, dtype=np.int64)
    node = np.zeros(N, np.int32)
    for _ in range(depth):
        go = XT[feat[node] * N + rows] <= thr[node]
        node = np.where(go, left[node], right[node])
    return node


_POOL = None


def pmap(fn, items):
    """Map over independent chunks on a worker pool (NumPy releases the GIL in the heavy steps).
    Used for row chunks whose results do not depend on each other, so output is unchanged.
    Separate from studio's stage pool, and tasks here never submit more work, so it cannot deadlock."""
    global _POOL
    items = list(items)
    if len(items) <= 1:
        return [fn(x) for x in items]
    if _POOL is None:
        import concurrent.futures, os
        _POOL = concurrent.futures.ThreadPoolExecutor(max_workers=max(2, min(16, os.cpu_count() or 2)))
    return list(_POOL.map(fn, items))


def chunks(n, size):
    return [(s, min(n, s + size)) for s in range(0, n, size)]
