"""
layout.py -- where every row, plant, weed, stone and pest goes. Seeded.

The user gives intent; everything else is drawn at random from it, so one
scenario plus different seeds gives many distinct but equally plausible
fields. Each field / zone / pest has its own random stream (seed, kind,
index), so editing one item does not reshuffle the others.

Rows (per field), one of:
  generated  parallel lines at `bearing_deg` (compass direction the rows
             run, 0 = north-south), `spacing_m` apart, shifted by `offset_m`,
             clipped to the polygon shrunk by `headland_m`; `wobble_m` bends
             them with a slow sinusoid.
  manual     the polylines in rows.lines, traced by hand in the studio (or
             generated, converted and then edited). Without a polygon the
             field outline is the rows' hull.
Rows are always clipped to the region.

Surface. The rows define each field's row profile (ridges/beds/furrows,
surface.py); every z below comes from DEM + profiles.

Plants. Along each row: spacing from `plant_spacing_m`, lateral jitter
`jitter_m`, gaps (`gap_prob`, `gap_length_m`), random yaw, size = asset scale
x `rows.scale`. One crop per row from the field's crop weights.

Scatter zones. Poisson points at `density_per_m2` in the zone polygon (or
the region), optionally only inside fields / outside / on rows / between
rows, thinned to `min_spacing_m`.

Pests. `hotspots` outbreak centres on host plants, each with a radius from
`radius_m`; a plant at distance d from a centre has intensity
I = exp(-(d/r)^2 / 2). It is infested with probability
background + (incidence - background) * I, with severity ~ I. Infested
plants get a damaged variant of their mesh (holes / defoliation and
yellowing, 3 levels), and Poisson(pests_per_plant * severity) visible pest
models sit on their leaves (or on the ground next to them, for ground
pests such as slugs).

Density guides. A grayscale PNG over the scenario's lon/lat bbox (white = 1,
black = 0); candidates are kept with the guide's value at their position
(for pests: where hotspots are likely).
"""

from dataclasses import dataclass, field

import numpy as np

from .geo import polygon_to_local
from .geom import (RowSet, arc_points, clip_polyline, distance_to_boundary, hull_buffer,  # noqa: F401
                   point_in_polygon, polygon_area, polyline_length, runs)
from .spec import resolve
from .surface import Profile, Surface

KIND_CODE = {'field': 1, 'zone': 2, 'pest': 3, 'rows': 4, 'profile': 5}


def item_rng(seed, kind, i):
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, KIND_CODE[kind], int(i)])


# ---------------------------------------------------------------- guides


class Guide:
    """Density guide image over a lon/lat bbox (saved alongside the PNG as
    <name>.json if present, else the scenario's bbox); sample(x, y) in [0, 1]."""

    def __init__(self, path, frame, bbox):
        import json
        from pathlib import Path
        from PIL import Image
        p = Path(path)
        img = Image.open(p).convert('L')
        self.a = np.asarray(img, np.float32) / 255.0
        meta = p.with_suffix('.json')
        if meta.is_file():
            try:
                saved = json.loads(meta.read_text()).get('bbox')
                if saved and len(saved) == 4:
                    bbox = [float(v) for v in saved]
            except (ValueError, TypeError, OSError):
                pass
        self.frame, self.bbox = frame, bbox

    def sample(self, x, y):
        lon, lat = self.frame.to_lonlat(x, y)
        h, w = self.a.shape
        lon0, lat0, lon1, lat1 = self.bbox
        inside = (lon >= lon0) & (lon <= lon1) & (lat >= lat0) & (lat <= lat1)
        c = np.clip(((lon - lon0) / (lon1 - lon0) * w).astype(int), 0, w - 1)
        r = np.clip(((lat1 - lat) / (lat1 - lat0) * h).astype(int), 0, h - 1)
        out = self.a[r, c]
        return np.where(inside, out, 1.0)


def _guide(spec_dir, rel, frame, bbox):
    if not rel:
        return None
    p = resolve(spec_dir, rel)
    if not p.is_file():
        raise FileNotFoundError(f'density guide {p} does not exist')
    return Guide(p, frame, bbox)


# ---------------------------------------------------------------- results


@dataclass
class Instances:
    asset: str
    source: str
    xyz: np.ndarray
    yaw: np.ndarray
    scale: np.ndarray
    variant: np.ndarray = None      # '' healthy, else a damage key ('<pest>:<level>')
    severity: np.ndarray = None     # 0 healthy .. 1
    pest: np.ndarray = None         # pest name infesting the plant ('' none)
    host: np.ndarray = None         # pests: (group index, index in group) of the host plant

    def __post_init__(self):
        n = len(self.xyz)
        if self.variant is None:
            self.variant = np.full(n, '', dtype=object)
        if self.severity is None:
            self.severity = np.zeros(n)
        if self.pest is None:
            self.pest = np.full(n, '', dtype=object)

    def select(self, m):
        return Instances(self.asset, self.source, self.xyz[m], self.yaw[m], self.scale[m], self.variant[m],
                         self.severity[m], self.pest[m], None if self.host is None else self.host[m])


@dataclass
class Layout:
    rows: list = field(default_factory=list)         # [{'id', 'field', 'crop', 'points'}]
    instances: list = field(default_factory=list)    # [Instances]
    stats: dict = field(default_factory=dict)
    rowsets: list = field(default_factory=list)      # [(field spec, RowSet)]
    surface: Surface = None
    hotspots: list = field(default_factory=list)     # [{'pest', 'x', 'y', 'r'}]
    damage: dict = field(default_factory=dict)       # variant key -> damage cfg

    def count(self):
        return int(sum(len(i.xyz) for i in self.instances))

    def rows_yaml(self):
        return {'rows': [{'id': r['id'], 'points': [[round(float(x), 3), round(float(y), 3)] for x, y in r['points']]}
                         for r in self.rows]}


# ---------------------------------------------------------------- rows


class RowLattice:
    """Generated row geometry: centre line k at lateral offset offset + k*spacing."""

    def __init__(self, f, poly, phase):
        r = f['rows']
        b = np.radians(float(r['bearing_deg']))
        self.d = np.array([np.sin(b), np.cos(b)])         # along the rows
        self.n = np.array([-self.d[1], self.d[0]])        # across the rows
        self.spacing = float(r['spacing_m'])
        self.offset = float(r['offset_m'])
        self.wobble = float(r['wobble_m'])
        self.wavelength = max(float(r['wobble_wavelength_m']), 1.0)
        self.phase = phase
        self.poly = poly

    def wob(self, s):
        if self.wobble == 0:
            return np.zeros_like(s)
        return self.wobble * np.sin(2 * np.pi * s / self.wavelength + self.phase)

    def point(self, o, s):
        lat = o + self.wob(s)
        return np.outer(s, self.d) + np.outer(lat, self.n)

    def lines(self, f, inside_region):
        r = f['rows']
        headland = float(r['headland_m'])
        poly = self.poly
        proj_n = poly @ self.n
        proj_d = poly @ self.d
        pad = self.wobble + 1e-6
        k0 = int(np.ceil((proj_n.min() - pad - self.offset) / self.spacing))
        k1 = int(np.floor((proj_n.max() + pad - self.offset) / self.spacing))
        ds = min(0.1, self.spacing / 4)
        s = np.arange(proj_d.min(), proj_d.max() + ds, ds)
        out = []
        for k in range(k0, k1 + 1):
            o = self.offset + k * self.spacing
            pts = self.point(o, s)
            ok = point_in_polygon(pts[:, 0], pts[:, 1], poly)
            if inside_region is not None:
                ok &= inside_region(pts[:, 0], pts[:, 1])
            if headland > 0 and ok.any():
                ok[ok] = distance_to_boundary(pts[ok, 0], pts[ok, 1], poly) >= headland
            for a, b in runs(ok):
                if s[b - 1] - s[a] < float(r['min_length_m']):
                    continue
                if self.wobble == 0:
                    out.append(pts[[a, b - 1]])
                else:   # keep the bend: a point every ~1 m
                    step = max(1, int(round(1.0 / ds)))
                    idx = np.unique(np.r_[np.arange(a, b, step), b - 1])
                    out.append(pts[idx])
        return out


def field_outline(f, frame, lines):
    if f['polygon'] is not None:
        return polygon_to_local(frame, f['polygon'])
    pts = np.concatenate(lines) if lines else np.zeros((0, 2))
    return hull_buffer(pts, float(f['rows']['spacing_m']) / 2 + 0.3)


def build_rowsets(spec, frame, region_poly=None):
    """RowSet per field (generated or traced), clipped to the region."""
    inside_region = (lambda x, y: point_in_polygon(x, y, region_poly)) if region_poly is not None else None
    out = []
    for fi, f in enumerate(spec['fields']):
        r = f['rows']
        rng = item_rng(spec['seed'], 'rows', fi)
        if r['mode'] == 'manual' and r['lines']:
            lines = [polygon_to_local(frame, ln) for ln in r['lines']]
            if inside_region is not None:
                lines = [p for ln in lines for p in clip_polyline(ln, inside_region, min_length=0.2)]
            poly = field_outline(f, frame, lines)
        else:
            poly = field_outline(f, frame, [])
            lines = RowLattice(f, poly, rng.uniform(0, 2 * np.pi)).lines(f, inside_region) if r['mode'] == 'generated' else []
        out.append((f, RowSet(f['name'], lines, r['spacing_m'], poly)))
    return out


def generated_rows_lonlat(spec, frame, field_name, region_poly=None):
    """The rows a generated field would get, as lon/lat polylines (the studio's
    'convert to editable rows')."""
    for f, rs in build_rowsets(spec, frame, region_poly):
        if f['name'] == field_name:
            out = []
            for ln in rs.lines:
                lon, lat = frame.to_lonlat(ln[:, 0], ln[:, 1])
                out.append(np.round(np.stack([lon, lat], 1), 8).tolist())
            return out
    raise KeyError(field_name)


def _plants_along(rng, r, L):
    lo, hi = r['plant_spacing_m']
    n = int(L / max(lo, 1e-3)) + 2
    s = rng.uniform(0, hi) + np.concatenate([[0.0], np.cumsum(rng.uniform(lo, hi, n))])
    s = s[s <= L]
    if len(s) and r['gap_prob'] > 0:
        keep = np.ones(len(s), bool)
        starts = np.flatnonzero(rng.random(len(s)) < float(r['gap_prob']))
        glo, ghi = r['gap_length_m']
        for i in starts:
            g = rng.uniform(glo, ghi)
            keep &= ~((s >= s[i]) & (s < s[i] + g))
        s = s[keep]
    return s


def _choose(rng, weights, n):
    names = list(weights)
    p = np.array([weights[k] for k in names], float)
    p /= p.sum()
    return np.array(names)[rng.choice(len(names), size=n, p=p)] if n else np.array([], str)


# ---------------------------------------------------------------- scatter


def thin_min_distance(x, y, min_d, order):
    """Greedy Poisson-disk thinning in the given random order."""
    if min_d <= 0 or len(x) == 0:
        return np.ones(len(x), bool)
    keep = np.zeros(len(x), bool)
    cell = min_d / np.sqrt(2)
    grid = {}
    md2 = min_d * min_d
    for i in order:
        cx, cy = int(np.floor(x[i] / cell)), int(np.floor(y[i] / cell))
        ok = True
        for gx in range(cx - 2, cx + 3):
            for gy in range(cy - 2, cy + 3):
                j = grid.get((gx, gy))
                if j is not None and (x[j] - x[i]) ** 2 + (y[j] - y[i]) ** 2 < md2:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            grid[(cx, cy)] = i
            keep[i] = True
    return keep


# ---------------------------------------------------------------- main


def generate(spec, frame, bounds, height, library, spec_dir='.', log=print, preview=False, region_poly=None):
    """Layout for a normalised spec. `height` is the DEM heightfield (callable);
    the returned layout's `surface` adds the row profiles to it. With
    `preview`, instances are decimated to keep the studio's 3D view light
    (rows and statistics stay exact)."""
    seed = int(spec['seed'])
    bbox = spec['bbox']
    out = Layout()
    max_n = int(spec['limits']['max_instances'])
    if region_poly is None:
        xmin, ymin, xmax, ymax = bounds
        region_poly = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])

    # 1. rows and the surface they shape
    out.rowsets = build_rowsets(spec, frame, region_poly)
    out.surface = Surface(height, [Profile(f['profile'], rs, seed * 7919 + i)
                                   for i, (f, rs) in enumerate(out.rowsets)])
    z = out.surface
    row_id = 0
    total = 0

    # 2. crops along the rows
    for fi, (f, rs) in enumerate(out.rowsets):
        library.check(f['crop'], ('crop', 'weed', 'prop'), f'field {f["name"]}')
        if f.get('ground'):
            library.check([f['ground']], ('ground',), f'field {f["name"]}')
        rng = item_rng(seed, 'field', fi)
        guide = _guide(spec_dir, f.get('density_guide'), frame, bbox)
        r = f['rows']
        crops = _choose(rng, f['crop'], len(rs.lines))
        per_asset = {}
        for line, crop in zip(rs.lines, crops):
            out.rows.append({'id': row_id, 'field': f['name'], 'crop': str(crop), 'points': line})
            row_id += 1
            s = _plants_along(rng, r, polyline_length(line))
            if not len(s):
                continue
            p, n = arc_points(line, s)
            p = p + n * rng.normal(0, float(r['jitter_m']), len(s))[:, None]
            if guide is not None:
                p = p[rng.random(len(p)) < guide.sample(p[:, 0], p[:, 1])]
            per_asset.setdefault(str(crop), []).append(p)
        n_plants = 0
        for crop, ps in per_asset.items():
            p = np.concatenate(ps)
            n_plants += len(p)
            total += len(p)
            if total > max_n:
                raise ValueError(f'field {f["name"]}: more than {max_n} instances; increase plant spacing, '
                                 'shrink the field or raise limits.max_instances')
            lo, hi = library[crop].scale_range
            scale = rng.uniform(lo, hi, len(p)) * rng.uniform(*r['scale'], len(p))
            yaw = rng.uniform(0, 2 * np.pi, len(p))
            out.instances.append(Instances(crop, f['name'], _xyz(p, z), yaw, scale))
        out.stats[f['name']] = {'rows': len(rs.lines), 'area_m2': float(polygon_area(rs.poly)),
                                'plants': n_plants, 'profile': f['profile']['type']}

    # 3. scatter zones
    for zi, zn in enumerate(spec['zones']):
        library.check(zn['assets'], ('crop', 'weed', 'prop', 'pest'), f'zone {zn["name"]}')
        rng = item_rng(seed, 'zone', zi)
        poly = polygon_to_local(frame, zn['polygon']) if zn['polygon'] is not None else region_poly
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        n = rng.poisson(float(zn['density_per_m2']) * (x1 - x0) * (y1 - y0))
        if n > 4 * max_n:
            raise ValueError(f'zone {zn["name"]}: density {zn["density_per_m2"]}/m2 gives ~{n} points; lower it')
        x = rng.uniform(x0, x1, n)
        y = rng.uniform(y0, y1, n)
        ok = point_in_polygon(x, y, poly) & point_in_polygon(x, y, region_poly)
        if zn['where'] != 'anywhere':
            in_field = np.zeros(n, bool)
            near_row = np.full(n, np.inf)
            for f, rs in out.rowsets:
                inside = rs.inside(x, y)
                in_field |= inside
                if inside.any() and zn['where'] in ('rows', 'corridors'):
                    d = np.full(n, np.inf)
                    d[inside] = rs.distance(x[inside], y[inside]) / rs.spacing
                    near_row = np.minimum(near_row, d)
            if zn['where'] == 'fields':
                ok &= in_field
            elif zn['where'] == 'outside_fields':
                ok &= ~in_field
            elif zn['where'] == 'rows':
                ok &= in_field & (near_row < 0.15)
            elif zn['where'] == 'corridors':
                ok &= in_field & (near_row > 0.25) & np.isfinite(near_row)
        guide = _guide(spec_dir, zn.get('density_guide'), frame, bbox)
        if guide is not None and ok.any():
            ok[ok] = rng.random(int(ok.sum())) < guide.sample(x[ok], y[ok])
        x, y = x[ok], y[ok]
        keep = thin_min_distance(x, y, float(zn['min_spacing_m']), rng.permutation(len(x)))
        x, y = x[keep], y[keep]
        names = _choose(rng, zn['assets'], len(x))
        count = 0
        for a in zn['assets']:
            m = names == a
            if not m.any():
                continue
            p = np.stack([x[m], y[m]], 1)
            lo, hi = library[a].scale_range
            scale = rng.uniform(lo, hi, len(p)) * rng.uniform(*zn['scale'], len(p))
            out.instances.append(Instances(a, zn['name'], _xyz(p, z), rng.uniform(0, 2 * np.pi, len(p)), scale))
            count += len(p)
        total += count
        if total > max_n:
            raise ValueError(f'zone {zn["name"]}: more than {max_n} instances in total; lower densities')
        out.stats[zn['name']] = {'instances': count, 'area_m2': float(polygon_area(poly))}

    # 4. pests: outbreaks on host plants, damage + visible pests
    for pi, pz in enumerate(spec['pests']):
        total += _pests(out, pz, pi, seed, library, z, spec_dir, frame, bbox)
        if total > max_n:
            raise ValueError(f'pest {pz["name"]}: more than {max_n} instances in total; lower pests_per_plant')

    if preview:
        cap = 60000
        n = out.count()
        if n > cap:
            frac = cap / n
            prng = np.random.default_rng(0)
            # keep every infested plant and pest; decimate the rest
            out.instances = [inst.select((prng.random(len(inst.xyz)) < frac) | (inst.severity > 0)
                                         | (library[inst.asset].kind == 'pest'))
                             for inst in out.instances]
            out.stats['_preview_decimation'] = frac
    out.stats['_total_instances'] = total
    out.stats['_rows'] = len(out.rows)
    return out


def _pests(out, pz, pi, seed, library, z, spec_dir, frame, bbox):
    """Infest host plants around random hotspots; returns the number of pest instances added."""
    pest = library[pz['pest']]
    if pest.kind != 'pest':
        raise ValueError(f'pest {pz["name"]}: asset {pz["pest"]} is a {pest.kind}, not a pest')
    rng = item_rng(seed, 'pest', pi)
    hosts = set(pz['hosts']) or {f['name'] for f, _ in out.rowsets}
    groups = [(gi, inst) for gi, inst in enumerate(out.instances)
              if inst.source in hosts and library[inst.asset].kind == 'crop' and len(inst.xyz)]
    stats = {'hotspots': 0, 'infested_plants': 0, 'pests': 0}
    out.stats[pz['name']] = stats
    if not groups:
        return 0
    allp = np.concatenate([inst.xyz[:, :2] for _, inst in groups])
    # hotspot centres on host plants (weighted by the guide if any)
    w = np.ones(len(allp))
    guide = _guide(spec_dir, pz.get('density_guide'), frame, bbox)
    if guide is not None:
        w = guide.sample(allp[:, 0], allp[:, 1]).astype(float) + 1e-9
    n_hot = int(pz['hotspots'])
    centres = allp[rng.choice(len(allp), size=n_hot, p=w / w.sum())] if n_hot else np.zeros((0, 2))
    radii = rng.uniform(*pz['radius_m'], n_hot)
    for c, r in zip(centres, radii):
        out.hotspots.append({'pest': pz['name'], 'x': float(c[0]), 'y': float(c[1]), 'r': float(r)})
    stats['hotspots'] = n_hot

    dmg = pz['damage']
    habitat = pest.meta.get('habitat', 'plant')
    pest_xyz, pest_host = [], []
    for gi, inst in groups:
        p = inst.xyz[:, :2]
        intensity = np.zeros(len(p))
        for c, r in zip(centres, radii):
            d2 = np.sum((p - c) ** 2, axis=1)
            intensity = np.maximum(intensity, np.exp(-0.5 * d2 / (r * r)))
        prob = float(pz['background']) + (float(pz['incidence']) - float(pz['background'])) * intensity
        inf = rng.random(len(p)) < prob
        sev = np.where(intensity > 0.05, np.clip(intensity * rng.uniform(0.7, 1.1, len(p)), 0.1, 1.0),
                       rng.uniform(0.1, 0.35, len(p)))
        take = inf & (sev > inst.severity)          # a worse infestation wins
        if not take.any():
            continue
        level = 1 + (sev > 0.4).astype(int) + (sev > 0.7).astype(int)
        for lv in (1, 2, 3):
            key = f'{pz["name"]}:{lv}'
            out.damage[key] = {'defoliation': float(dmg.get('defoliation', 0)) * lv / 3,
                               'discoloration': float(dmg.get('discoloration', 0)) * lv / 3,
                               'seed': int(seed) * 31 + pi * 7 + lv}
        if dmg.get('defoliation', 0) > 0 or dmg.get('discoloration', 0) > 0:
            inst.variant[take] = [f'{pz["name"]}:{lv}' for lv in level[take]]
        inst.severity[take] = sev[take]
        inst.pest[take] = pz['name']
        stats['infested_plants'] += int(take.sum())

        idx = np.flatnonzero(take)
        counts = rng.poisson(float(pz['pests_per_plant']) * sev[idx])
        if counts.sum() == 0:
            continue
        host_idx = np.repeat(idx, counts)
        if habitat == 'ground':
            ang = rng.uniform(0, 2 * np.pi, len(host_idx))
            rad = rng.uniform(0.03, 0.2, len(host_idx)) * inst.scale[host_idx]
            q = inst.xyz[host_idx, :2] + np.stack([np.cos(ang), np.sin(ang)], 1) * rad[:, None]
            xyz = np.column_stack([q, z(q[:, 0], q[:, 1]) + 0.003])
        else:
            local = library[inst.asset].leaf_points(rng, len(host_idx))
            yaw, s = inst.yaw[host_idx], inst.scale[host_idx]
            c, sn = np.cos(yaw), np.sin(yaw)
            lx, ly, lz = local[:, 0] * s, local[:, 1] * s, local[:, 2] * s
            xyz = inst.xyz[host_idx] + np.stack([c * lx - sn * ly, sn * lx + c * ly, lz + 0.004], 1)
        pest_xyz.append(xyz)
        pest_host.append(np.stack([np.full(len(host_idx), gi), host_idx], 1))
    if pest_xyz:
        xyz = np.concatenate(pest_xyz)
        lo, hi = pest.scale_range
        out.instances.append(Instances(pest.name, pz['name'], xyz, rng.uniform(0, 2 * np.pi, len(xyz)),
                                       rng.uniform(lo, hi, len(xyz)), host=np.concatenate(pest_host)))
        stats['pests'] = int(len(xyz))
    return stats['pests']


def _xyz(p, height):
    if len(p) == 0:
        return np.zeros((0, 3))
    return np.column_stack([p[:, 0], p[:, 1], height(p[:, 0], p[:, 1])])
