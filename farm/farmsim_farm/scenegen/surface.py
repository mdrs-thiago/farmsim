"""
surface.py -- the ground the robot drives on: DEM + per-field row profiles.

A row profile shapes the soil across the rows of a field:

    ridges   potato-style ridges centred on each row   ___/^^\\___/^^\\___
    beds     wide raised beds (vegetables, strawberries) _/‾‾‾‾\\_/‾‾‾‾\\_
    furrows  channels between the rows (sugarcane, irrigated crops) ‾‾\\_/‾‾\\_/‾‾

Across a row the shape is a flat top of `top_width_m` with cosine shoulders
down to `base_width_m` (default: the row spacing; for furrows, the channel
is centred between rows). `noise_m` adds a slow random height variation along
the rows. The profile fades out within 0.3 m of the field outline.

`Surface(x, y)` = DEM height + every field's profile; plants, weeds, pests,
the heightmap npz and the fine terrain patches all sample it, so plants sit
on the ridge tops and the robot's wheels roll over the same shape.
"""

import numpy as np

from .geom import distance_to_boundary, point_in_polygon


def bump(d, top, base):
    """1 on the flat top (|d| <= top/2), cosine shoulder to 0 at base/2."""
    ht = top / 2.0
    hb = max(base / 2.0, ht + 1e-6)
    t = np.clip((np.abs(d) - ht) / (hb - ht), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


class ValueNoise:
    """Smooth 2D noise in [-1, 1] on a `cell` m lattice (seeded)."""

    def __init__(self, seed, bounds, cell=4.0):
        rng = np.random.default_rng(seed)
        self.x0, self.y0 = bounds[0] - cell, bounds[1] - cell
        self.cell = cell
        nx = int((bounds[2] - bounds[0]) / cell) + 4
        ny = int((bounds[3] - bounds[1]) / cell) + 4
        self.g = rng.uniform(-1, 1, (nx, ny))

    def __call__(self, x, y):
        fx = np.clip((x - self.x0) / self.cell, 0, self.g.shape[0] - 1.001)
        fy = np.clip((y - self.y0) / self.cell, 0, self.g.shape[1] - 1.001)
        i, j = fx.astype(int), fy.astype(int)
        tx, ty = fx - i, fy - j
        tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
        g = self.g
        return ((1 - tx) * (1 - ty) * g[i, j] + tx * (1 - ty) * g[i + 1, j]
                + (1 - tx) * ty * g[i, j + 1] + tx * ty * g[i + 1, j + 1])


class Profile:

    def __init__(self, cfg, rowset, seed):
        self.type = cfg['type']
        self.h = float(cfg['height_m'])
        self.top = float(cfg['top_width_m'])
        sp = rowset.spacing
        base = cfg.get('base_width_m')
        self.base = float(base) if base else (0.6 * sp if self.type == 'furrows' else sp)
        self.rows = rowset
        self.poly = rowset.poly
        lo, hi = self.poly.min(0), self.poly.max(0)
        self.bbox = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
        self.noise_m = float(cfg.get('noise_m', 0.0))
        self.noise = ValueNoise(seed, self.bbox) if self.noise_m > 0 else None

    @property
    def active(self):
        return self.type != 'flat' and self.h > 0

    def offset(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.zeros(x.shape)
        if not self.active:
            return out
        x0, y0, x1, y1 = self.bbox
        m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        if not m.any():
            return out
        xm, ym = x[m], y[m]
        inside = point_in_polygon(xm, ym, self.poly)
        if not inside.any():
            return out
        xm, ym = xm[inside], ym[inside]
        fade = np.clip(distance_to_boundary(xm, ym, self.poly) / 0.3, 0, 1)
        d = self.rows.distance(xm, ym)
        h = self.h + (self.noise_m * self.noise(xm, ym) if self.noise is not None else 0.0)
        if self.type == 'furrows':
            sp = self.rows.spacing
            near = d <= sp
            v = -h * bump(np.where(near, sp / 2 - d, np.inf), self.top, self.base)
        else:
            v = h * bump(d, self.top, self.base)
        sub = np.zeros(m.sum())
        sub[inside] = v * fade
        out[m] = sub
        return out


class Surface:
    """Callable z(x, y): base heightfield + row profiles."""

    def __init__(self, hf, profiles=()):
        self.hf = hf
        self.profiles = [p for p in profiles if p.active]

    def __call__(self, x, y):
        z = self.hf(x, y)
        for p in self.profiles:
            z = z + p.offset(x, y)
        return z

    def finest_feature(self):
        """Smallest profile width (sets the patch mesh / npz resolution)."""
        if not self.profiles:
            return None
        return min(min(p.top if p.top > 0 else p.base, p.base) for p in self.profiles)
