"""
spec.py -- scenario.yaml: the single source of truth for a generated field.

The studio UI and the CLI both read and write this file, so a field can
always be rebuilt from it (same spec + same seed = same world). Paths inside
it (density guides, file: sources) are relative to the scenario folder.

    id: vollebekk_demo
    seed: 1
    region:                              # rotated rectangle the world covers
      center: [lon, lat]
      size_m: [220, 180]                 # width (along the rotated x axis), height
      rotation_deg: 15                   # counter-clockwise from east
    bbox: [lon_min, lat_min, lon_max, lat_max]   # derived from region (download area)
    sources: {dem: auto, imagery: auto}
    terrain: {resolution_m: 0.5, texture_px_per_m: 8, base_ground: null}
    fields:
      - name: potato_a
        preset: potato_ridges            # informational: which preset filled it
        polygon: [[lon, lat], ...]       # optional when rows are traced
        crop: {potato: 1.0}              # asset name -> weight (one crop per row)
        rows:
          mode: generated                # generated | manual
          bearing_deg: 90                # generated: compass direction the rows run
          spacing_m: 0.75                # row-to-row distance (also used by traced rows)
          headland_m: 3
          lines: [[[lon, lat], ...], ...]   # manual: traced/edited row centre lines
        profile: {type: ridges, height_m: 0.18, top_width_m: 0.25, base_width_m: 0.75}
        ground: soil_dry
        density_guide: guides/field_potato_a.png
    zones:                               # weeds / stones / props scattered at random
      - name: weeds
        polygon: null                    # null = the whole region
        assets: {weed_rosette: 0.7, rock_small: 0.3}
        density_per_m2: 0.05
        where: anywhere                  # anywhere | fields | outside_fields | rows | corridors
    pests:                               # infestations: damaged plants + visible pests
      - name: beetles
        pest: potato_beetle
        hosts: [potato_a]                # field names; empty = every field
        hotspots: 3
        radius_m: [3, 8]
        incidence: 0.8                   # chance a plant at a hotspot centre is infested
        background: 0.01                 # chance anywhere else
        pests_per_plant: 3               # mean visible pests on a fully damaged plant
        damage: {defoliation: 0.5, discoloration: 0.6}
"""

import copy
import math
import re
from pathlib import Path

import yaml

ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_\-]*$')

DEM_SOURCES = ('auto', 'kartverket_dtm', 'kartverket_dom', 'terrarium', 'flat')
IMAGERY_SOURCES = ('auto', 'nib', 'esri', 's2cloudless', 'none')
PROFILE_TYPES = ('flat', 'ridges', 'beds', 'furrows')
ROW_MODES = ('generated', 'manual')

DEFAULTS = {
    'seed': 0,
    'region': None,
    'sources': {'dem': 'auto', 'imagery': 'auto'},
    'terrain': {
        'resolution_m': 0.5,        # heightmap + mesh grid spacing (outside profiled fields)
        'texture_px_per_m': 8,      # terrain texture resolution
        'texture_max_px': 8192,     # cap on the texture's long side
        'z_exaggeration': 1.0,
        'base_ground': None,        # ground asset tiled over the whole terrain
        'base_ground_opacity': 1.0,
        'max_triangles': 600000,    # terrain mesh budget (outside profiled fields)
    },
    'world': {'shadows': True, 'vegetation_shadows': False},
    'limits': {'max_instances': 400000, 'max_area_km2': 1.0},
    'fields': [],
    'zones': [],
    'pests': [],
}

ROW_DEFAULTS = {
    'mode': 'generated',
    'lines': None,                  # manual mode: list of lon/lat polylines
    'bearing_deg': 90.0,            # rows run east-west
    'spacing_m': 0.75,
    'offset_m': 0.0,                # shift the row lattice sideways
    'headland_m': 3.0,              # crop-free border inside the polygon
    'plant_spacing_m': [0.15, 0.30],
    'jitter_m': 0.02,               # lateral plant jitter around the row line
    'gap_prob': 0.03,               # chance that a gap starts at any plant
    'gap_length_m': [0.3, 1.5],
    'wobble_m': 0.0,                # lateral sinusoidal drift of the row line
    'wobble_wavelength_m': 25.0,
    'scale': [0.85, 1.15],          # growth-stage multiplier on top of the asset's own range
    'min_length_m': 2.0,            # drop row pieces shorter than this
}

PROFILE_DEFAULTS = {
    'type': 'flat',                 # flat | ridges | beds | furrows
    'height_m': 0.15,               # ridge/bed height, or furrow depth
    'top_width_m': 0.25,            # flat top of a ridge/bed (bottom of a furrow)
    'base_width_m': None,           # footprint at ground level; null = row spacing
    'noise_m': 0.02,                # slow random height variation along the rows
}

FIELD_DEFAULTS = {
    'name': None,
    'preset': None,
    'polygon': None,
    'crop': {'wheat': 1.0},
    'rows': ROW_DEFAULTS,
    'profile': PROFILE_DEFAULTS,
    'ground': None,
    'ground_opacity': 0.85,
    'density_guide': None,
}

ZONE_DEFAULTS = {
    'name': None,
    'polygon': None,
    'assets': {'weed_rosette': 1.0},
    'density_per_m2': 0.05,
    'min_spacing_m': 0.25,
    'scale': [0.8, 1.2],
    'where': 'anywhere',
    'density_guide': None,
}

PEST_DEFAULTS = {
    'name': None,
    'pest': 'potato_beetle',
    'hosts': [],
    'hotspots': 3,
    'radius_m': [3.0, 8.0],
    'incidence': 0.8,
    'background': 0.01,
    'pests_per_plant': 2.0,
    'damage': {'defoliation': 0.5, 'discoloration': 0.5},
    'density_guide': None,          # where hotspots are likely
}

ZONE_WHERE = ('anywhere', 'fields', 'outside_fields', 'rows', 'corridors')

def m_lat(lat):
    """Metres per degree of latitude on WGS84 (same series as the studio's geo.js)."""
    p = math.radians(lat)
    return 111132.954 - 559.822 * math.cos(2 * p) + 1.175 * math.cos(4 * p)


def m_lon(lat):
    """Metres per degree of longitude on WGS84."""
    p = math.radians(lat)
    return 111412.84 * math.cos(p) - 93.5 * math.cos(3 * p) + 0.118 * math.cos(5 * p)


class SpecError(ValueError):
    pass


# weight maps (asset -> weight) replace the default mix instead of merging into it
REPLACE = {'crop', 'assets'}


def _merge(defaults, value):
    out = copy.deepcopy(defaults)
    for k, v in (value or {}).items():
        if k in REPLACE:
            out[k] = copy.deepcopy(v)
        elif isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def region_corners(region):
    """Lon/lat corners of the rotated region rectangle (equirectangular around
    its centre; < 1 cm off over 1 km). Counter-clockwise from the -x,-y corner."""
    lon0, lat0 = region['center']
    w, h = region['size_m']
    a = math.radians(region.get('rotation_deg', 0.0))
    ca, sa = math.cos(a), math.sin(a)
    out = []
    for u, v in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        x, y = u * ca - v * sa, u * sa + v * ca
        out.append([lon0 + x / m_lon(lat0), lat0 + y / m_lat(lat0)])
    return out


def bbox_of(points, pad_frac=0.0):
    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    dx = (max(lons) - min(lons)) * pad_frac
    dy = (max(lats) - min(lats)) * pad_frac
    return [min(lons) - dx, min(lats) - dy, max(lons) + dx, max(lats) + dy]


def normalize(raw):
    """Fill defaults and validate. Returns a new dict; raises SpecError."""
    spec = _merge(DEFAULTS, raw)
    sid = str(spec.get('id') or '')
    if not ID_RE.match(sid):
        raise SpecError(f'id {sid!r} must be letters, digits, _ or - (it names folders and the world)')
    spec['id'] = sid

    reg = spec.get('region')
    if reg:
        try:
            reg = {'center': [float(reg['center'][0]), float(reg['center'][1])],
                   'size_m': [float(reg['size_m'][0]), float(reg['size_m'][1])],
                   'rotation_deg': (float(reg.get('rotation_deg', 0.0)) + 180.0) % 360.0 - 180.0}
        except (KeyError, TypeError, IndexError, ValueError) as e:
            raise SpecError(f'region needs center [lon, lat], size_m [w, h], rotation_deg: {e}') from e
        if min(reg['size_m']) < 5:
            raise SpecError('region is smaller than 5 m')
        spec['region'] = reg
        spec['bbox'] = bbox_of(region_corners(reg), pad_frac=0.01)

    bbox = spec.get('bbox')
    if not bbox or len(bbox) != 4:
        raise SpecError('draw a region (or give bbox [lon_min, lat_min, lon_max, lat_max])')
    bbox = [float(v) for v in bbox]
    if not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
        raise SpecError(f'bbox {bbox} is empty or reversed')
    if not (-180 <= bbox[0] <= 180 and -85 <= bbox[1] <= 85):
        raise SpecError(f'bbox {bbox} is not lon/lat degrees')
    spec['bbox'] = bbox

    for key, allowed in (('dem', DEM_SOURCES), ('imagery', IMAGERY_SOURCES)):
        src = str(spec['sources'].get(key) or 'auto')
        if src not in allowed and not src.startswith('file:'):
            raise SpecError(f'sources.{key} {src!r}: use one of {allowed} or file:<path.tif>')
        spec['sources'][key] = src

    t = spec['terrain']
    if not 0.05 <= float(t['resolution_m']) <= 10:
        raise SpecError('terrain.resolution_m must be in [0.05, 10]')

    spec['fields'] = [_field(f, i) for i, f in enumerate(spec['fields'] or [])]
    spec['zones'] = [_zone(z, i) for i, z in enumerate(spec['zones'] or [])]
    spec['pests'] = [_pest(p, i) for i, p in enumerate(spec['pests'] or [])]
    names = [f['name'] for f in spec['fields']] + [z['name'] for z in spec['zones']] + [p['name'] for p in spec['pests']]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise SpecError(f'field/zone/pest names must be unique: {sorted(dup)}')
    fnames = {f['name'] for f in spec['fields']}
    for p in spec['pests']:
        bad = [h for h in p['hosts'] if h not in fnames]
        if bad:
            raise SpecError(f'pest {p["name"]}: hosts {bad} are not fields')
    return spec


def _polygon(poly, where):
    if poly is None:
        return None
    if len(poly) < 3:
        raise SpecError(f'{where}: a polygon needs at least 3 points')
    pts = [[float(p[0]), float(p[1])] for p in poly]
    if pts[0] == pts[-1]:
        pts = pts[:-1]
    return pts


def _weights(d, where):
    if isinstance(d, str):
        d = {d: 1.0}
    if not d:
        raise SpecError(f'{where}: needs at least one asset')
    d = {str(k): float(v) for k, v in d.items()}
    if any(v < 0 for v in d.values()) or sum(d.values()) <= 0:
        raise SpecError(f'{where}: asset weights must be >= 0 and not all zero')
    return d


def _range(v, where):
    if isinstance(v, (int, float)):
        return [float(v), float(v)]
    lo, hi = float(v[0]), float(v[1])
    if lo > hi or lo < 0:
        raise SpecError(f'{where}: range {v} must be [low, high] with 0 <= low <= high')
    return [lo, hi]


def _field(raw, i):
    f = _merge(FIELD_DEFAULTS, raw)
    f['name'] = str(f['name'] or f'field{i}')
    where = f'field {f["name"]}'
    f['polygon'] = _polygon(f['polygon'], where)
    f['crop'] = _weights(f['crop'], where)
    r = f['rows']
    if r['mode'] not in ROW_MODES:
        raise SpecError(f'{where}: rows.mode must be one of {ROW_MODES}')
    if float(r['spacing_m']) <= 0.05:
        raise SpecError(f'{where}: rows.spacing_m must be > 0.05')
    for key in ('plant_spacing_m', 'gap_length_m', 'scale'):
        r[key] = _range(r[key], f'{where} rows.{key}')
    if r['plant_spacing_m'][0] < 0.02:
        raise SpecError(f'{where}: rows.plant_spacing_m must be >= 0.02')
    lines = []
    for k, line in enumerate(r.get('lines') or []):
        pts = [[float(p[0]), float(p[1])] for p in line]
        if len(pts) >= 2:
            lines.append(pts)
    r['lines'] = lines or None
    if r['mode'] == 'generated' and f['polygon'] is None:
        raise SpecError(f'{where}: generated rows need a field polygon (draw one, or trace rows by hand)')
    if r['mode'] == 'manual' and not r['lines'] and f['polygon'] is None:
        raise SpecError(f'{where}: trace at least one row or draw the field polygon')
    p = f['profile']
    if p['type'] not in PROFILE_TYPES:
        raise SpecError(f'{where}: profile.type must be one of {PROFILE_TYPES}')
    for k in ('height_m', 'top_width_m', 'noise_m'):
        if float(p[k]) < 0:
            raise SpecError(f'{where}: profile.{k} must be >= 0')
    if p['base_width_m'] is not None and float(p['base_width_m']) < float(p['top_width_m']):
        raise SpecError(f'{where}: profile.base_width_m must be >= top_width_m')
    return f


def _zone(raw, i):
    z = _merge(ZONE_DEFAULTS, raw)
    z['name'] = str(z['name'] or f'zone{i}')
    where = f'zone {z["name"]}'
    z['polygon'] = _polygon(z['polygon'], where)
    z['assets'] = _weights(z['assets'], where)
    z['scale'] = _range(z['scale'], f'{where} scale')
    if z['where'] not in ZONE_WHERE:
        raise SpecError(f'{where}: where must be one of {ZONE_WHERE}')
    if float(z['density_per_m2']) < 0:
        raise SpecError(f'{where}: density_per_m2 must be >= 0')
    return z


def _pest(raw, i):
    p = _merge(PEST_DEFAULTS, raw)
    p['name'] = str(p['name'] or f'pest{i}')
    where = f'pest {p["name"]}'
    p['hosts'] = [str(h) for h in (p['hosts'] or [])]
    p['radius_m'] = _range(p['radius_m'], f'{where} radius_m')
    if p['radius_m'][0] <= 0:
        raise SpecError(f'{where}: radius_m must be > 0')
    for k in ('incidence', 'background'):
        if not 0 <= float(p[k]) <= 1:
            raise SpecError(f'{where}: {k} must be in [0, 1]')
    for k in ('defoliation', 'discoloration'):
        if not 0 <= float(p['damage'].get(k, 0)) <= 1:
            raise SpecError(f'{where}: damage.{k} must be in [0, 1]')
    if int(p['hotspots']) < 0 or float(p['pests_per_plant']) < 0:
        raise SpecError(f'{where}: hotspots and pests_per_plant must be >= 0')
    p['hotspots'] = int(p['hotspots'])
    return p


def load(path):
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return normalize(raw)


def save(spec, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        yaml.safe_dump(spec, f, sort_keys=False, default_flow_style=None, width=120)
    return path


def resolve(spec_dir, rel):
    """A path written in scenario.yaml, relative to the scenario folder."""
    if rel is None:
        return None
    p = Path(rel)
    return p if p.is_absolute() else Path(spec_dir) / p
