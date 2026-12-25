"""
geom.py -- 2D geometry in the local metric frame (numpy + scipy only).

Polygons are (n, 2) arrays, polylines (k, 2) arrays. `RowSet` is the rows of
one field, generated or traced: it answers "how far is this point from the
nearest row centre line", which drives the row profile (ridges, beds,
furrows) and the on-row / between-row scatter filters.
"""

import numpy as np


def point_in_polygon(x, y, poly):
    """Even-odd rule, vectorised over points."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    inside = np.zeros(x.shape, bool)
    px, py = poly[:, 0], poly[:, 1]
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = px[i], py[i], px[j], py[j]
        cond = (yi > y) != (yj > y)
        with np.errstate(divide='ignore', invalid='ignore'):
            xc = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= cond & (x < xc)
        j = i
    return inside


def distance_to_boundary(x, y, poly):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = np.full(x.shape, np.inf)
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / L2, 0, 1) if L2 > 0 else 0.0
        d = np.minimum(d, np.hypot(x - (ax + t * dx), y - (ay + t * dy)))
    return d


def polygon_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def hull_buffer(points, pad):
    """Convex hull of points pushed out by ~`pad` (field outline for traced rows)."""
    from scipy.spatial import ConvexHull
    pts = np.asarray(points, float)
    if len(pts) < 3:
        c = pts.mean(0)
        return np.array([c + [-pad, -pad], c + [pad, -pad], c + [pad, pad], c + [-pad, pad]])
    try:
        hull = pts[ConvexHull(pts).vertices]
    except Exception:   # noqa: BLE001 -- collinear rows: fall back to a box
        lo, hi = pts.min(0) - pad, pts.max(0) + pad
        return np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    c = hull.mean(0)
    v = hull - c
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return hull + v / np.where(n > 0, n, 1) * pad * 1.42


def polyline_length(line):
    return float(np.sum(np.linalg.norm(np.diff(line, axis=0), axis=1)))


def densify(line, step):
    """Points every <= `step` along the polyline; returns (points, is_vertex)."""
    pts, flags = [line[0]], [True]
    for a, b in zip(line[:-1], line[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        t = np.arange(1, n + 1) / n
        pts.extend(a + (b - a) * t[:, None])
        flags.extend([False] * (n - 1) + [True])
    return np.asarray(pts), np.asarray(flags)


def runs(mask):
    """[start, end) index pairs of True runs."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def clip_polyline(line, inside, step=0.1, min_length=0.0):
    """Pieces of `line` where inside(x, y) holds; keeps original vertices plus
    the cut points so traced rows don't turn into thousands of points."""
    pts, is_v = densify(line, step)
    ok = inside(pts[:, 0], pts[:, 1])
    if ok.all():
        return [np.asarray(line, float)] if polyline_length(line) >= min_length else []
    out = []
    for a, b in runs(ok):
        seg, fl = pts[a:b], is_v[a:b].copy()
        fl[0] = fl[-1] = True
        seg = seg[fl]
        if len(seg) >= 2 and polyline_length(seg) >= min_length:
            out.append(seg)
    return out


def arc_points(line, s):
    """Points at arc lengths `s` along the polyline + the unit normal (left) there."""
    seg = np.diff(line, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(L)])
    s = np.clip(s, 0, cum[-1])
    i = np.clip(np.searchsorted(cum, s, side='right') - 1, 0, len(seg) - 1)
    t = (s - cum[i]) / np.where(L[i] > 0, L[i], 1)
    p = line[i] + seg[i] * t[:, None]
    d = seg[i] / np.where(L[i] > 0, L[i], 1)[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    return p, n


class RowSet:
    """Rows of one field: centre polylines + the field outline."""

    def __init__(self, name, lines, spacing, poly, step=0.05):
        from scipy.spatial import cKDTree
        self.name = name
        self.lines = [np.asarray(ln, float) for ln in lines]
        self.spacing = float(spacing)
        self.poly = poly
        dense = [densify(ln, step)[0] for ln in self.lines]
        self.points = np.concatenate(dense) if dense else np.zeros((0, 2))
        self.tree = cKDTree(self.points) if len(self.points) else None

    def distance(self, x, y):
        """Distance to the nearest row centre line (inf when there are no rows)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.tree is None:
            return np.full(x.shape, np.inf)
        d, _ = self.tree.query(np.stack([x.ravel(), y.ravel()], 1), workers=-1)
        return d.reshape(x.shape)

    def inside(self, x, y):
        return point_in_polygon(x, y, self.poly)
