"""Calculate coverage against continuous Pareto fronts. Only NumPy is required."""

from itertools import combinations

import numpy as np


def ranges(p):
    return np.array([[0.0, 1.0]])


def curve(p, t):
    x = t if p == "ZDT2" else t * t
    y = 1 - t if p in ("ZDT1", "ZDT4") else 1 - t * t
    return np.stack([x, y], axis=-1)


def dist(f, y):
    return np.sqrt(np.minimum.reduce([np.sum((y - r) ** 2, axis=-1) for r in f]))


def radius2(p, f, tol=2e-10):
    # The coordinate extrema of every monotone subarc lie at its ends.
    # Its bounding box gives an upper bound for distance to each sampled site.
    z = np.vstack([np.linspace(a, b, 65) for a, b in ranges(p)])
    lo, hi = z[:, :-1].ravel(), z[:, 1:].ravel()
    best = -1.0
    for it in range(80):
        left = curve(p, lo)
        right = curve(p, hi)
        pts = np.vstack((left, right))
        d = dist(f, pts)
        j = d.argmax()
        if d[j] > best:
            best = d[j]
            at = pts[j]
        upper = np.sqrt(
            np.minimum.reduce([np.maximum((left - q) ** 2, (right - q) ** 2).sum(1) for q in f])
        )
        keep = upper > best + tol
        if not keep.any():
            return best, at
        lo, hi = lo[keep], hi[keep]
        mid = (lo + hi) / 2
        lo, hi = np.r_[lo, mid], np.r_[mid, hi]
    raise ArithmeticError("arc refinement failed")


def radius3(p, f):
    # The nearest-site cells are cut by affine bisectors and the three coordinate planes.
    # On a triangle the maximum of each active distance is at a vertex.
    # On the sphere also include stationary points of the distance on each circle.
    f = np.unique(f, axis=0)
    candidates = []
    for i, site in enumerate(f):
        normals = list(np.eye(3))
        values = [0.0, 0.0, 0.0]
        for j, g in enumerate(f):
            if i == j:
                continue
            n = g - site
            normals.append(n / np.linalg.norm(n))
            values.append(np.dot(normals[-1], g + site) * 0.5)
        n = np.array(normals)
        h = np.array(values)
        a, b = np.array(list(combinations(range(len(n)), 2))).T
        u, v = n[a], n[b]
        line = np.cross(u, v)
        den = (line * line).sum(1)
        if p == "DTLZ1":
            det = line.sum(1)
            ok = np.abs(det) > 1e-14
            vals = (
                0.5 * line
                + h[a, None] * np.cross(v, np.ones(3))
                + h[b, None] * np.cross(np.ones(3), u)
            )
            candidates.extend(vals[ok] / det[ok, None])
        else:
            ok = den > 1e-25
            c = (h[a, None] * np.cross(v, line) + h[b, None] * np.cross(line, u))[ok] / den[
                ok, None
            ]
            L = line[ok] / np.sqrt(den[ok, None])
            delta = 1 - (c * c).sum(1)
            k = delta >= -1e-13
            shift = L[k] * np.sqrt(np.maximum(0, delta[k, None]))
            candidates.extend(c[k] + shift)
            candidates.extend(c[k] - shift)
            proj = site - n * (n @ site)[:, None]
            plen = np.linalg.norm(proj, axis=1)
            k = (plen > 1e-13) & (abs(h) <= 1 + 1e-13)
            shift = proj[k] * (np.sqrt(np.maximum(0, 1 - h[k] ** 2)) / plen[k])[:, None]
            c = n[k] * h[k, None]
            candidates.extend(c + shift)
            candidates.extend(c - shift)
            if np.linalg.norm(site) > 0:
                candidates.append(site / np.linalg.norm(site))
                candidates.append(-site / np.linalg.norm(site))
    pts = np.asarray(candidates)
    pts = np.maximum(0, pts[pts.min(1) > -1e-10])
    if p == "DTLZ1":
        pts *= 0.5 / pts.sum(1, keepdims=True)
    else:
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    d = dist(f, pts)
    j = d.argmax()
    return d[j], pts[j]


def area2(f):
    top = 1.0
    total = 0.0
    for x, y in sorted(map(tuple, f)):
        if x < 1.0 and y < top:
            total += (1.0 - x) * (top - y)
            top = y
    return total


def hv(f):
    if f.shape[1] == 2:
        return area2(f)
    f = f[(f < 1.0).all(axis=1)]
    f = f[f[:, 2].argsort()]
    return sum(
        (b - a) * area2(f[: i + 1, :2])
        for i, (a, b) in enumerate(zip(f[:, 2], np.r_[f[1:, 2], 1.0]))
    )
