"""
assets.py -- the asset library scenegen fills fields from.

One folder per asset in farm/assets/<name>/ with an asset.yaml:

    kind: crop            # crop | weed | prop | pest | ground
    mesh: mesh.obj        # crop/weed/prop: any mesh trimesh reads (obj+mtl, stl, dae, glb, ply)
    texture: tile.jpg     # ground: a seamless tile
    tile_m: 2.0           # ground: metres covered by one tile
    base_scale: 1.0       # mesh units -> metres (acanthus.stl is in mm-ish: 0.005)
    up: z                 # z | y (y-up meshes, e.g. most glTF exports)
    scale: [0.8, 1.2]     # random size range per instance
    color: [0.3, 0.55, 0.1]   # flat colour when the mesh has no material (stl)
    height_m: 0.8         # for the preview / docs only
    footprint_m: 0.25     # spacing hint; the studio shows it
    collision: none       # none | cylinder (robot bumps into it: rocks, posts)
    habitat: plant        # pest only: plant (sits on leaves) | ground (next to the plant)
    description: ...

Drop a new folder in and it shows up in the studio and in scenario.yaml.
`python -m farmsim_farm.scenegen.placeholders` (re)creates the shipped
placeholder assets.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..fields import FARM_DIR

ASSETS_DIR = FARM_DIR / 'assets'
KINDS = ('crop', 'weed', 'prop', 'pest', 'ground')


@dataclass
class Asset:
    name: str
    kind: str
    dir: Path
    meta: dict

    @property
    def mesh(self):
        m = self.meta.get('mesh')
        return self.dir / m if m else None

    @property
    def texture(self):
        t = self.meta.get('texture')
        return self.dir / t if t else None

    @property
    def scale_range(self):
        s = self.meta.get('scale', [1.0, 1.0])
        return (float(s), float(s)) if isinstance(s, (int, float)) else (float(s[0]), float(s[1]))

    @property
    def color(self):
        return tuple(self.meta.get('color', (0.35, 0.55, 0.15)))

    def parts(self):
        """Mesh parts in metres (cached per process)."""
        from .meshio import load_parts
        if self.kind == 'ground':
            raise ValueError(f'{self.name} is a ground texture, not a mesh')
        key = (str(self.mesh), self.mesh.stat().st_mtime)
        if _PARTS_CACHE.get(self.name, (None,))[0] != key:
            parts = load_parts(self.mesh, float(self.meta.get('base_scale', 1.0)),
                               self.meta.get('up', 'z'), self.color, self.name)
            _PARTS_CACHE[self.name] = (key, parts)
        return _PARTS_CACHE[self.name][1]

    def leaf_points(self, rng, n):
        """n random points (asset frame, metres, unscaled) on upward-facing
        surfaces in the upper part of the plant: where a pest sits."""
        key = ('leaf', self.name)
        if key not in _PARTS_CACHE:
            import numpy as np
            v = np.concatenate([p.vertices[p.faces] for p in self.parts()])    # (m, 3, 3)
            nrm = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
            area = 0.5 * np.linalg.norm(nrm, axis=1)
            up = np.abs(nrm[:, 2]) / np.maximum(2 * area, 1e-12)
            zc = v[:, :, 2].mean(1)
            zmax = max(float(v[:, :, 2].max()), 1e-6)
            w = area * (0.2 + up) * (0.3 + zc / zmax)
            _PARTS_CACHE[key] = (v, w / w.sum())
        v, w = _PARTS_CACHE[key]
        import numpy as np
        tri = rng.choice(len(v), size=n, p=w)
        a, b = rng.random((2, n))
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        t = v[tri]
        return t[:, 0] + a[:, None] * (t[:, 1] - t[:, 0]) + b[:, None] * (t[:, 2] - t[:, 0])

    def damaged_parts(self, cfg):
        """Parts of a damaged plant: holes chewed out of the leaves
        (`defoliation` = fraction of leaf area removed, in clustered bites)
        and green turning yellow-brown (`discoloration`). Cached per cfg."""
        key = ('dmg', self.name, round(cfg['defoliation'], 3), round(cfg['discoloration'], 3), cfg.get('seed', 0))
        if key not in _PARTS_CACHE:
            _PARTS_CACHE[key] = _damage(self.parts(), cfg, self.name)
        return _PARTS_CACHE[key]

    def summary(self):
        return {'name': self.name, 'kind': self.kind,
                'description': self.meta.get('description', ''),
                'scale': list(self.scale_range), 'color': list(self.color),
                'height_m': self.meta.get('height_m'), 'footprint_m': self.meta.get('footprint_m'),
                'collision': self.meta.get('collision', 'none'),
                'tile_m': self.meta.get('tile_m'), 'habitat': self.meta.get('habitat'),
                'thumbnail': (self.dir / 'thumbnail.png').is_file()}


_PARTS_CACHE = {}

DAMAGE_COLOR = (0.62, 0.52, 0.18)


def _leaf_components(vertices, faces):
    """Connected pieces (leaves) of a mesh, joining vertices by position so the
    front and back copies of a two-sided leaf count as one piece."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, vid = np.unique(np.round(vertices, 6), axis=0, return_inverse=True)
    vid = vid.ravel()
    f = vid[faces]
    n = int(vid.max()) + 1
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    _, labels = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    return labels[f[:, 0]]


def _damage(parts, cfg, name):
    import numpy as np
    from .meshio import Material, Part
    rng = np.random.default_rng(int(cfg.get('seed', 0)))
    defol = float(cfg.get('defoliation', 0.0))
    disc = float(cfg.get('discoloration', 0.0))
    out = []
    for p in parts:
        kd = np.asarray(p.material.kd[:3], float)
        green = kd[1] > kd[0] and kd[1] > kd[2]
        faces = p.faces
        if defol > 0 and green and len(faces) > 4:
            comp = _leaf_components(p.vertices, faces)
            n_comp = comp.max() + 1
            area = 0.5 * np.linalg.norm(np.cross(p.vertices[faces[:, 1]] - p.vertices[faces[:, 0]],
                                                 p.vertices[faces[:, 2]] - p.vertices[faces[:, 0]]), axis=1)
            total = area.sum() or 1.0
            remove = np.zeros(len(faces), bool)
            # whole leaves eaten first (about 60 % of the target), then bites out of the rest
            for k in rng.permutation(n_comp):
                if area[remove].sum() >= 0.6 * defol * total or n_comp < 3:
                    break
                remove |= comp == k
            c = p.vertices[faces].mean(1)
            size = float(np.ptp(p.vertices, axis=0).max()) or 1.0
            for _ in range(300):
                if area[remove].sum() >= defol * total:
                    break
                centre = c[rng.integers(len(c))]
                remove |= np.linalg.norm(c - centre, axis=1) < rng.uniform(0.03, 0.08) * size
            faces = faces[~remove]
        if disc > 0 and green:
            kd = kd * (1 - disc) + np.asarray(DAMAGE_COLOR) * disc
        if len(faces) == 0:
            continue
        mat = Material(f'{p.material.name}_dmg', tuple(float(v) for v in kd), p.material.texture)
        out.append(Part(p.vertices, faces, mat, p.uv, p.normals))
    return out or parts


class AssetLibrary:

    def __init__(self, root=None):
        self.root = Path(root or ASSETS_DIR)
        self.assets = {}
        for f in sorted(self.root.glob('*/asset.yaml')):
            with open(f) as fh:
                meta = yaml.safe_load(fh) or {}
            kind = meta.get('kind')
            if kind not in KINDS:
                raise ValueError(f'{f}: kind must be one of {KINDS}, got {kind!r}')
            self.assets[f.parent.name] = Asset(f.parent.name, kind, f.parent, meta)

    def __getitem__(self, name):
        try:
            return self.assets[name]
        except KeyError:
            raise KeyError(f'no asset {name!r} in {self.root} (have: {sorted(self.assets)})') from None

    def __contains__(self, name):
        return name in self.assets

    def of_kind(self, *kinds):
        return [a for a in self.assets.values() if a.kind in kinds]

    def check(self, names, kinds, where):
        for n in names:
            a = self[n]
            if a.kind not in kinds:
                raise ValueError(f'{where}: asset {n!r} is a {a.kind}, expected {"/".join(kinds)}')
