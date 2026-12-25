"""
placeholders.py -- write the shipped placeholder assets into farm/assets/.

Low-poly procedural stand-ins (tens to a few hundred triangles each) so a
generated field is usable before real crop models exist. Replace any of them
by dropping a real mesh into the folder and pointing asset.yaml's `mesh` at
it. Deterministic, so re-running only rewrites identical files.

    python -m farmsim_farm.scenegen.placeholders [--out farm/assets] [--force]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import yaml

from .assets import ASSETS_DIR
from .meshio import Material, Part, double_sided, merge, write_obj

# ---------------------------------------------------------------- geometry


def leaf(length, width, elevation, azimuth, droop=0.0, segments=5, base=(0, 0, 0), twist=0.0):
    """A strip of quads along a drooping curve: a blade/leaf of `length` m."""
    t = np.linspace(0.0, 1.0, segments + 1)
    s = t * length
    ce, se = math.cos(elevation), math.sin(elevation)
    d = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    side = np.array([-math.sin(azimuth + twist), math.cos(azimuth + twist), 0.0])
    centre = (np.asarray(base, float)[None, :] + s[:, None] * ce * d[None, :]
              + (s * se - droop * s ** 2)[:, None] * np.array([0, 0, 1.0])[None, :])
    w = width * np.sin(np.pi * np.clip(t * 0.92 + 0.04, 0, 1)) ** 0.7 / 2.0
    left = centre - w[:, None] * side
    right = centre + w[:, None] * side
    v = np.empty((2 * len(t), 3))
    v[0::2], v[1::2] = left, right
    f = []
    for i in range(segments):
        a, b, c, e = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        f += [[a, b, e], [a, e, c]]
    return v, np.array(f)


def prism(radius, height, sides=6, base=(0, 0, 0), top_radius=None):
    top_radius = radius if top_radius is None else top_radius
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    b = np.stack([radius * np.cos(ang), radius * np.sin(ang), np.zeros(sides)], 1)
    t = np.stack([top_radius * np.cos(ang), top_radius * np.sin(ang), np.full(sides, height)], 1)
    v = np.concatenate([b, t]) + np.asarray(base, float)
    f = []
    for i in range(sides):
        j = (i + 1) % sides
        f += [[i, j, sides + j], [i, sides + j, sides + i]]
    return v, np.array(f)


def rock(radius, rng, flatten=0.6, subdivisions=1):
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    v = np.asarray(m.vertices).copy()
    v *= (1.0 + rng.uniform(-0.25, 0.25, size=(len(v), 1)))
    v[:, 2] *= flatten
    v[:, 2] -= v[:, 2].min() * 0.3   # partly buried
    return v, np.asarray(m.faces)


def _join(pieces):
    vs, fs, off = [], [], 0
    for v, f in pieces:
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    return np.concatenate(vs), np.concatenate(fs)


def _part(pieces, name, kd, two_sided=True):
    v, f = _join(pieces)
    p = Part(v, f, Material(name, kd))
    return double_sided(p) if two_sided else p.with_normals()


# ---------------------------------------------------------------- assets


def wheat(rng):
    blades, heads = [], []
    for k in range(5):
        az = k * 2 * np.pi / 5 + rng.uniform(-0.3, 0.3)
        base = (rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0)
        blades.append(leaf(rng.uniform(0.35, 0.55), 0.02, rng.uniform(1.0, 1.35), az, 0.9, 2, base))
    for k in range(3):
        x, y = rng.uniform(-0.03, 0.03, 2)
        h = rng.uniform(0.6, 0.75)
        blades.append(leaf(h, 0.008, 1.45, rng.uniform(0, np.pi), 0.1, 1, (x, y, 0)))
        heads.append(prism(0.012, 0.08, 3, (x, y, h), 0.006))
    return [_part(blades, 'wheat_leaf', (0.42, 0.55, 0.16)),
            _part(heads, 'wheat_ear', (0.72, 0.66, 0.30), two_sided=False)]


def maize(rng):
    stalk = [prism(0.015, 1.7, 5, (0, 0, 0), 0.009)]
    leaves = []
    for k in range(8):
        z = 0.25 + k * 0.17
        az = k * math.pi + rng.uniform(-0.4, 0.4)
        leaves.append(leaf(rng.uniform(0.55, 0.8), 0.07, rng.uniform(0.5, 0.9), az, 1.1, 4, (0, 0, z)))
    tassel = [prism(0.006, 0.25, 4, (0, 0, 1.7), 0.002)]
    return [_part(stalk, 'maize_stalk', (0.45, 0.6, 0.25), two_sided=False),
            _part(leaves, 'maize_leaf', (0.25, 0.5, 0.12)),
            _part(tassel, 'maize_tassel', (0.75, 0.68, 0.4), two_sided=False)]


def potato(rng):
    leaves = []
    for k in range(12):
        az = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0.0, 0.12)
        base = (r * math.cos(az), r * math.sin(az), rng.uniform(0.05, 0.25))
        leaves.append(leaf(rng.uniform(0.12, 0.2), 0.1, rng.uniform(0.1, 0.6), az, 0.6, 2, base))
    stems = [prism(0.006, 0.3, 4, (0, 0, 0), 0.004)]
    return [_part(leaves, 'potato_leaf', (0.22, 0.45, 0.14)),
            _part(stems, 'potato_stem', (0.35, 0.5, 0.2), two_sided=False)]


def soybean(rng):
    leaves = []
    for k in range(7):
        az = rng.uniform(0, 2 * np.pi)
        base = (rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), rng.uniform(0.15, 0.5))
        for t in (-0.5, 0.0, 0.5):     # trifoliate leaves
            leaves.append(leaf(0.09, 0.06, rng.uniform(0.0, 0.4), az + t, 0.8, 1, base))
    stems = [leaf(0.55, 0.008, 1.5, rng.uniform(0, np.pi), 0.05, 1)]
    return [_part(leaves, 'soy_leaf', (0.26, 0.5, 0.14)),
            _part(stems, 'soy_stem', (0.4, 0.45, 0.2))]


def sugarcane(rng):
    stalks, leaves = [], []
    for k in range(4):
        x, y = rng.uniform(-0.08, 0.08, 2)
        h = rng.uniform(2.2, 2.8)
        stalks.append(prism(0.018, h, 5, (x, y, 0), 0.014))
        for j in range(4):
            az = rng.uniform(0, 2 * np.pi)
            leaves.append(leaf(rng.uniform(0.9, 1.3), 0.05, rng.uniform(0.7, 1.1), az, 0.7, 3, (x, y, h - 0.6 + 0.15 * j)))
    return [_part(stalks, 'cane_stalk', (0.55, 0.6, 0.3), two_sided=False),
            _part(leaves, 'cane_leaf', (0.3, 0.52, 0.16))]


def lettuce(rng):
    leaves = [leaf(rng.uniform(0.1, 0.16), 0.11, rng.uniform(0.3, 0.9), k * 2 * np.pi / 9 + rng.uniform(-0.2, 0.2),
                   1.5, 2, (0, 0, 0.01)) for k in range(9)]
    return [_part(leaves, 'lettuce_leaf', (0.45, 0.7, 0.25))]


def _ellipsoid(rx, ry, rz, base=(0, 0, 0), sub=1):
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1.0)
    v = np.asarray(m.vertices) * np.array([rx, ry, rz]) + np.asarray(base, float)
    return v, np.asarray(m.faces)


def potato_beetle(rng):
    body = [_ellipsoid(0.005, 0.0035, 0.003, (0, 0, 0.003))]
    head = [_ellipsoid(0.002, 0.002, 0.0015, (0.0055, 0, 0.002), 0)]
    return [_part(body, 'beetle_body', (0.85, 0.7, 0.25), two_sided=False),
            _part(head, 'beetle_head', (0.6, 0.25, 0.08), two_sided=False)]


def caterpillar(rng):
    segs = [_ellipsoid(0.0035, 0.003, 0.003, (k * 0.005 - 0.015, 0.0015 * math.sin(k), 0.003), 0) for k in range(7)]
    return [_part(segs, 'larva', (0.35, 0.5, 0.22), two_sided=False)]


def stink_bug(rng):
    body = [_ellipsoid(0.006, 0.004, 0.0018, (0, 0, 0.002))]
    return [_part(body, 'bug_shield', (0.45, 0.33, 0.18), two_sided=False)]


def slug(rng):
    body = [_ellipsoid(0.02, 0.006, 0.005, (0, 0, 0.004))]
    return [_part(body, 'slug_body', (0.42, 0.36, 0.28), two_sided=False)]


def weed_rosette(rng):
    leaves = [leaf(rng.uniform(0.08, 0.14), 0.05, rng.uniform(0.15, 0.35), k * 2 * np.pi / 7 + rng.uniform(-0.2, 0.2),
                   1.2, 2) for k in range(6)]
    return [_part(leaves, 'rosette_leaf', (0.3, 0.52, 0.12))]


def weed_tall(rng):
    stem = [leaf(0.5, 0.008, 1.5, 0.0, 0.0, 1)]
    leaves = [leaf(rng.uniform(0.1, 0.16), 0.04, rng.uniform(0.2, 0.6), rng.uniform(0, 2 * np.pi), 0.8, 3,
                   (0, 0, rng.uniform(0.05, 0.45))) for _ in range(6)]
    head = [prism(0.02, 0.04, 4, (0, 0, 0.5), 0.01)]
    return [_part(stem + leaves, 'thistle_leaf', (0.33, 0.48, 0.2)),
            _part(head, 'thistle_head', (0.55, 0.35, 0.6), two_sided=False)]


def rock_small(rng):
    return [_part([rock(0.08, rng)], 'rock', (0.45, 0.43, 0.40), two_sided=False)]


def rock_large(rng):
    return [_part([rock(0.35, rng, 0.55, 2)], 'rock', (0.42, 0.40, 0.38), two_sided=False)]


# ---------------------------------------------------------------- ground tiles


def _noise(rng, size, power):
    """Periodic (seamless) fractal noise in [0, 1] via filtered FFT."""
    k = np.fft.fftfreq(size)
    kk = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    kk[0, 0] = 1.0
    spec = (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))) / kk ** power
    n = np.real(np.fft.ifft2(spec))
    return (n - n.min()) / (n.max() - n.min())


def ground_tile(rng, palette, size=512, power=1.3, speckle=0.15):
    n = _noise(rng, size, power)
    fine = _noise(rng, size, 0.6)
    t = np.clip(0.75 * n + 0.25 * fine + rng.normal(0, speckle * 0.2, (size, size)), 0, 1)
    pal = np.asarray(palette, float)
    idx = t * (len(pal) - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(pal) - 1)
    w = (idx - lo)[..., None]
    return np.clip(pal[lo] * (1 - w) + pal[hi] * w, 0, 255).astype(np.uint8)


GROUNDS = {
    'soil_dry': ([(95, 75, 55), (125, 100, 75), (150, 125, 95), (170, 145, 112)], 1.3,
                 'Dry tilled soil, light brown', 2.0),
    'soil_wet': ([(45, 35, 27), (65, 50, 38), (85, 66, 50), (100, 80, 60)], 1.2,
                 'Wet dark soil', 2.0),
    'grass': ([(48, 78, 30), (70, 105, 40), (95, 130, 50), (125, 150, 70)], 0.9,
              'Short grass / pasture', 3.0),
    'gravel': ([(105, 100, 92), (135, 130, 120), (165, 160, 150), (190, 185, 175)], 0.5,
               'Gravel farm road', 1.5),
}

MESH_ASSETS = {
    'wheat': (wheat, 'crop', dict(scale=[0.85, 1.15], height_m=0.7, footprint_m=0.12,
                                  description='Placeholder wheat tuft (blades + ears)')),
    'maize': (maize, 'crop', dict(scale=[0.85, 1.15], height_m=1.9, footprint_m=0.3,
                                  description='Placeholder maize plant')),
    'potato': (potato, 'crop', dict(scale=[0.8, 1.2], height_m=0.4, footprint_m=0.35,
                                    description='Placeholder potato plant')),
    'soybean': (soybean, 'crop', dict(scale=[0.8, 1.2], height_m=0.6, footprint_m=0.3,
                                      description='Placeholder soybean plant')),
    'sugarcane': (sugarcane, 'crop', dict(scale=[0.85, 1.15], height_m=2.8, footprint_m=0.5,
                                          description='Placeholder sugarcane clump')),
    'lettuce': (lettuce, 'crop', dict(scale=[0.8, 1.2], height_m=0.2, footprint_m=0.3,
                                      description='Placeholder lettuce head')),
    'potato_beetle': (potato_beetle, 'pest', dict(scale=[0.85, 1.15], height_m=0.006, footprint_m=0.01, habitat='plant',
                                                  description='Colorado potato beetle (~1 cm), on leaves')),
    'caterpillar': (caterpillar, 'pest', dict(scale=[0.7, 1.3], height_m=0.006, footprint_m=0.035, habitat='plant',
                                              description='Caterpillar, e.g. fall armyworm (~3.5 cm), on leaves')),
    'stink_bug': (stink_bug, 'pest', dict(scale=[0.85, 1.15], height_m=0.004, footprint_m=0.012, habitat='plant',
                                          description='Stink bug, e.g. Euschistus heros (~1.2 cm), on leaves')),
    'slug': (slug, 'pest', dict(scale=[0.6, 1.3], height_m=0.01, footprint_m=0.04, habitat='ground',
                                description='Slug (~4 cm), on the ground next to plants')),
    'weed_rosette': (weed_rosette, 'weed', dict(scale=[0.6, 1.6], height_m=0.05, footprint_m=0.2,
                                                description='Placeholder low rosette weed (dandelion-like)')),
    'weed_tall': (weed_tall, 'weed', dict(scale=[0.7, 1.4], height_m=0.5, footprint_m=0.2,
                                          description='Placeholder tall weed (thistle-like)')),
    'rock_small': (rock_small, 'prop', dict(scale=[0.5, 1.8], height_m=0.08, footprint_m=0.15,
                                            description='Small stone')),
    'rock_large': (rock_large, 'prop', dict(scale=[0.7, 1.4], height_m=0.35, footprint_m=0.7,
                                            collision='cylinder', description='Large boulder (robot collides)')),
}


def write_all(out=ASSETS_DIR, force=False, log=print):
    from PIL import Image
    out = Path(out)
    for i, (name, (fn, kind, meta)) in enumerate(MESH_ASSETS.items()):
        d = out / name
        if (d / 'asset.yaml').exists() and not force:
            continue
        rng = np.random.default_rng(1000 + i)
        parts = merge(fn(rng))
        d.mkdir(parents=True, exist_ok=True)
        write_obj(d / 'mesh.obj', parts, header=f'farmsim placeholder asset {name} (scenegen.placeholders)')
        info = {'kind': kind, 'mesh': 'mesh.obj', 'base_scale': 1.0, 'up': 'z', **meta,
                'color': list(parts[0].material.kd), 'placeholder': True}
        info.setdefault('collision', 'none')
        (d / 'asset.yaml').write_text(yaml.safe_dump(info, sort_keys=False))
        log(f'wrote {d} ({sum(len(p.faces) for p in parts)} triangles)')

    for i, (name, (palette, power, desc, tile_m)) in enumerate(GROUNDS.items()):
        d = out / name
        if (d / 'asset.yaml').exists() and not force:
            continue
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ground_tile(np.random.default_rng(2000 + i), palette, power=power)).save(d / 'tile.jpg', quality=90)
        (d / 'asset.yaml').write_text(yaml.safe_dump(
            {'kind': 'ground', 'texture': 'tile.jpg', 'tile_m': tile_m, 'description': desc,
             'color': [c / 255 for c in palette[1]], 'placeholder': True}, sort_keys=False))
        log(f'wrote {d}')

    # the existing weed mesh, used by world_gen.add_weeds, as a library asset
    d = out / 'acanthus'
    if not (d / 'asset.yaml').exists() or force:
        d.mkdir(parents=True, exist_ok=True)
        (d / 'asset.yaml').write_text(yaml.safe_dump(
            {'kind': 'weed', 'mesh': '../../models/plants_disorganized/meshes/acanthus.stl',
             'base_scale': 0.005, 'up': 'z', 'scale': [0.6, 1.4], 'color': [0.25, 0.55, 0.08],
             'height_m': 0.24, 'footprint_m': 0.45, 'collision': 'none',
             'description': 'Acanthus weed mesh (the one world_gen scatters); ~4.8k triangles, use sparingly'},
            sort_keys=False))
        log(f'wrote {d}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(ASSETS_DIR))
    ap.add_argument('--force', action='store_true', help='overwrite existing placeholder folders')
    a = ap.parse_args()
    write_all(a.out, a.force)


if __name__ == '__main__':
    main()
