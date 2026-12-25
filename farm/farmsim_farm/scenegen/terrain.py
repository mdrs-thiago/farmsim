"""
terrain.py -- DEM grid -> heightfield, textured terrain meshes, ground blending.

Terrain mesh = one base grid over the (possibly rotated) region at the DEM
resolution, with holes where fields have a row profile, plus one fine patch
per profiled field. A patch's grid is aligned with the field's rows: fine
across them (a ridge needs ~6 samples across) and coarse along them, so a
hectare of potato ridges costs ~0.5 M triangles instead of millions. Patch
cells reach a little past the field outline and sit 1 cm lower there, so the
seam with the base grid has no gap and no z-fighting.

The heightfield npz is stored exactly like bake_terrain_heightmap.py's output
(heights[i_x, j_y], x0, y0, resolution; NaN outside the region), so
world_gen.load_heightmap / spawn_height and the rest of farmsim treat a
generated field like a surveyed one. With row profiles it is sampled finely
enough to resolve them.
"""

import math
from pathlib import Path

import numpy as np

from .geo import polygon_to_local
from .geom import distance_to_boundary, point_in_polygon
from .meshio import Material, Part, write_glb


class HeightField:

    def __init__(self, heights, x0, y0, res):
        self.h = np.asarray(heights, np.float64)
        self.x0, self.y0, self.res = float(x0), float(y0), float(res)
        self.nx, self.ny = self.h.shape

    @property
    def xs(self):
        return self.x0 + np.arange(self.nx) * self.res

    @property
    def ys(self):
        return self.y0 + np.arange(self.ny) * self.res

    @property
    def extent(self):
        return self.x0, self.y0, self.x0 + (self.nx - 1) * self.res, self.y0 + (self.ny - 1) * self.res

    def __call__(self, x, y):
        """Bilinear height, clamped at the edges."""
        fx = np.clip((np.asarray(x, float) - self.x0) / self.res, 0, self.nx - 1 - 1e-9)
        fy = np.clip((np.asarray(y, float) - self.y0) / self.res, 0, self.ny - 1 - 1e-9)
        i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - i, fy - j
        h = self.h
        return ((1 - tx) * (1 - ty) * h[i, j] + tx * (1 - ty) * h[i + 1, j]
                + (1 - tx) * ty * h[i, j + 1] + tx * ty * h[i + 1, j + 1])

    def save_npz(self, path):
        np.savez_compressed(path, heights=self.h.astype(np.float32), x0=self.x0, y0=self.y0,
                            resolution=self.res, nx=self.nx, ny=self.ny)
        return path


def surface_heightmap(surface, bounds, region_poly, base_res, max_cells=8_000_000):
    """HeightField of the full surface (DEM + profiles), NaN outside the region."""
    fine = surface.finest_feature()
    res = base_res if fine is None else min(base_res, max(0.04, fine / 4))
    w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    while (w / res + 1) * (h / res + 1) > max_cells:
        res *= 1.25
    xs = bounds[0] + np.arange(int(math.floor(w / res)) + 1) * res
    ys = bounds[1] + np.arange(int(math.floor(h / res)) + 1) * res
    if fine is None and region_poly is None and abs(res - surface.hf.res) < 1e-9:
        return surface.hf
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    Z = surface(X, Y)
    if region_poly is not None:
        # keep a one-cell margin so lookups right at the edge still hit data
        out = ~point_in_polygon(X, Y, region_poly)
        out[out] = distance_to_boundary(X[out], Y[out], region_poly) > res
        Z[out] = np.nan
    return HeightField(Z, xs[0], ys[0], res)


# ---------------------------------------------------------------- meshes


def grid_part(origin, u, v, nu, nv, du, dv, zfun, bounds, keep=None, name='terrain', texture=None, z_shift=None):
    """Grid of (nu x nv) cells spanned by unit axes u, v (right-handed) from
    `origin`; keep(x, y) on cell centres selects cells; uv maps `bounds`."""
    origin, u, v = (np.asarray(a, float) for a in (origin, u, v))
    i = np.arange(nu + 1) * du
    j = np.arange(nv + 1) * dv
    I, J = np.meshgrid(i, j, indexing='ij')
    X = origin[0] + I * u[0] + J * v[0]
    Y = origin[1] + I * u[1] + J * v[1]
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    if keep is not None:
        cx = (X[:-1, :-1] + X[1:, 1:]).ravel() / 2
        cy = (Y[:-1, :-1] + Y[1:, 1:]).ravel() / 2
        m = keep(cx, cy)
        a, b, c, d = a[m], b[m], c[m], d[m]
    f = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    if len(f) == 0:
        return None
    used = np.unique(f)
    remap = np.full(idx.size, -1)
    remap[used] = np.arange(len(used))
    x, y = X.ravel()[used], Y.ravel()[used]
    z = zfun(x, y)
    if z_shift is not None:
        z = z + z_shift(x, y)
    xmin, ymin, xmax, ymax = bounds
    uv = np.stack([(x - xmin) / (xmax - xmin), (y - ymin) / (ymax - ymin)], 1)
    return Part(np.stack([x, y, z], 1), remap[f], Material(name, (1.0, 1.0, 1.0), texture), uv)


def _row_direction(rowset):
    segs = [np.diff(ln, axis=0) for ln in rowset.lines]
    if not segs:
        return np.array([1.0, 0.0])
    s = np.concatenate(segs)
    # orientation-free average: principal axis of the segment vectors
    vals, vecs = np.linalg.eigh(s.T @ s)
    return vecs[:, np.argmax(vals)]


def terrain_parts(hf, surface, bounds, region_poly, max_triangles=600000, texture=None, log=print):
    """Base grid (rotated to the region, holes under profiled fields) + one
    row-aligned fine patch per profiled field."""
    if region_poly is not None:
        o = region_poly[0]
        ue, ve = region_poly[1] - o, region_poly[3] - o
        W, H = np.linalg.norm(ue), np.linalg.norm(ve)
        u, v = ue / W, ve / H
    else:
        o = np.array([bounds[0], bounds[1]])
        W, H = bounds[2] - bounds[0], bounds[3] - bounds[1]
        u, v = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    r = max(hf.res, math.sqrt(2 * W * H / max_triangles))
    nu, nv = max(1, int(math.ceil(W / r))), max(1, int(math.ceil(H / r)))
    du, dv = W / nu, H / nv
    profs = surface.profiles

    def keep_base(x, y):
        m = np.ones(x.shape, bool)
        for p in profs:
            hole = point_in_polygon(x, y, p.poly)
            near = ~hole
            near[near] = distance_to_boundary(x[near], y[near], p.poly) < max(du, dv)
            m &= ~(hole | near)
        return m

    parts = []
    base = grid_part(o, u, v, nu, nv, du, dv, hf, bounds, keep_base if profs else None, 'terrain', texture)
    if base is not None:
        parts.append(base)
    info = {'base_triangles': 0 if base is None else int(len(base.faces)), 'base_res_m': round(max(du, dv), 3),
            'patches': []}
    margin = 2.2 * max(du, dv)
    for k, p in enumerate(profs):
        d = _row_direction(p.rows)
        n = np.array([-d[1], d[0]])
        pu, pv = p.poly @ d, p.poly @ n
        u0, u1 = pu.min() - margin, pu.max() + margin
        v0, v1 = pv.min() - margin, pv.max() + margin
        feat = min(p.top if p.top > 0 else p.base, p.base, p.rows.spacing)
        dv_f = float(np.clip(feat / 4, 0.04, 0.2))
        du_f = float(min(0.5, r))
        nu_f, nv_f = int(math.ceil((u1 - u0) / du_f)), int(math.ceil((v1 - v0) / dv_f))
        origin = d * u0 + n * v0

        def keep(x, y, p=p):
            m = point_in_polygon(x, y, p.poly)
            out = ~m
            out[out] = distance_to_boundary(x[out], y[out], p.poly) < margin
            return m | out

        def lower_outside(x, y, p=p):
            return np.where(point_in_polygon(x, y, p.poly), 0.0, -0.01)

        patch = grid_part(origin, d, n, nu_f, nv_f, du_f, dv_f, surface, bounds, keep, f'terrain_field{k}',
                          texture, lower_outside)
        if patch is not None:
            parts.append(patch)
            info['patches'].append({'triangles': int(len(patch.faces)), 'across_res_m': round(dv_f, 3),
                                    'along_res_m': round(du_f, 3)})
    total = sum(len(pt.faces) for pt in parts)
    info['triangles'] = int(total)
    log(f'terrain mesh: {total} triangles (base {info["base_triangles"]} at {info["base_res_m"]} m'
        + ''.join(f', field patch {q["triangles"]} at {q["across_res_m"]} m across rows' for q in info['patches']) + ')')
    return parts, info


# ---------------------------------------------------------------- texture

def _pixel_world(shape, bounds):
    h, w = shape
    xmin, ymin, xmax, ymax = bounds
    x = xmin + (np.arange(w) + 0.5) * (xmax - xmin) / w
    y = ymax - (np.arange(h) + 0.5) * (ymax - ymin) / h
    return np.meshgrid(x, y)


def tiled(asset, X, Y):
    from PIL import Image
    tile = np.asarray(Image.open(asset.texture).convert('RGB'), np.float32)
    th, tw = tile.shape[:2]
    tm = float(asset.meta.get('tile_m', 2.0))
    c = ((X / tm) % 1.0 * tw).astype(int) % tw
    r = ((-Y / tm) % 1.0 * th).astype(int) % th
    return tile[r, c]


def _soft(mask, px):
    from scipy.ndimage import gaussian_filter
    m = mask.astype(np.float32)
    return gaussian_filter(m, px) if px > 0 else m


def compose_texture(rgb, bounds, spec, frame, library, log=print, rowsets=None):
    """Imagery with ground textures painted on: terrain.base_ground everywhere,
    then each field's `ground` inside its outline (soft edges)."""
    out = rgb.astype(np.float32)
    X, Y = _pixel_world(rgb.shape[:2], bounds)
    ppm = rgb.shape[1] / (bounds[2] - bounds[0])
    t = spec['terrain']
    if t.get('base_ground'):
        a = float(t.get('base_ground_opacity', 1.0))
        out = out * (1 - a) + tiled(library[t['base_ground']], X, Y) * a
        log(f'texture: base ground {t["base_ground"]} ({a:.0%})')
    outlines = {f['name']: rs.poly for f, rs in (rowsets or [])}
    for f in spec['fields']:
        if not f.get('ground'):
            continue
        poly = outlines.get(f['name'])
        if poly is None:
            if f['polygon'] is None:
                continue
            poly = polygon_to_local(frame, f['polygon'])
        m = _soft(point_in_polygon(X, Y, poly), 0.3 * ppm)[..., None] * float(f['ground_opacity'])
        out = out * (1 - m) + tiled(library[f['ground']], X, Y) * m
        log(f'texture: field {f["name"]} ground {f["ground"]}')
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- gz model

MODEL_CONFIG = """<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.8">model.sdf</sdf>
  <description>{description}</description>
</model>
"""


def write_terrain_model(model_dir, name, parts, texture_rgb, log=print):
    """farm/fields/<id>/model/<name>/: static textured GLB mesh (visual + collision)."""
    from PIL import Image
    model_dir = Path(model_dir)
    (model_dir / 'meshes').mkdir(parents=True, exist_ok=True)
    tex_path = model_dir / 'meshes' / 'terrain_texture.jpg'
    Image.fromarray(texture_rgb).save(tex_path, quality=92)
    for p in parts:
        p.material.texture = tex_path
    write_glb(model_dir / 'meshes' / 'terrain.glb', parts)
    uri = f'model://{name}/meshes/terrain.glb'
    (model_dir / 'model.config').write_text(MODEL_CONFIG.format(name=name, description='Generated terrain'))
    (model_dir / 'model.sdf').write_text(f"""<?xml version="1.0"?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <visual name="visual">
        <geometry><mesh><uri>{uri}</uri></mesh></geometry>
      </visual>
      <collision name="collision">
        <geometry><mesh><uri>{uri}</uri></mesh></geometry>
        <surface>
          <friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction>
        </surface>
      </collision>
    </link>
  </model>
</sdf>
""")
