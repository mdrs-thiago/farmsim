"""
variants.py -- generate families of maps from one base scenario.

Supports two workflows:
  1. Single-shot overrides on `scenegen build` / `preview`:
       --id my_variant --seed 2 --preset potato_a=maize --set zones.0.density_per_m2=0.2
  2. Batch sweeps from a YAML file (`scenegen sweep cfg/sweeps/exp.yaml`):
       base: scenarios/vollebekk_demo/scenario.yaml
       prefix: exp_crops
       seeds: [1, 2]
       auto_path: true            # optional: writes a default cfg/paths/<id>.yaml per map
       variants:
         - {name: potato_clean, preset: potato_ridges, weed_density: 0.02}
         - {name: maize_gaps,   preset: maize,         gap_prob: 0.15, ground: soil_wet}

Terrain + imagery are prepared once and reused across all variants that share
the same region, sources and terrain settings.
"""

import copy
import json
from pathlib import Path

import yaml

from . import spec as spec_mod
from .export import Workspace, build, prepare
from .presets import PRESETS


def _apply_preset_to_field(field, preset_key):
    if preset_key not in PRESETS:
        raise spec_mod.SpecError(f'unknown preset {preset_key!r} (available: {sorted(PRESETS)})')
    p = PRESETS[preset_key]
    field['preset'] = preset_key
    field['crop'] = copy.deepcopy(p['crop'])
    field['rows'].update(copy.deepcopy(p['rows']))
    prof = copy.deepcopy(spec_mod.PROFILE_DEFAULTS)
    prof.update(copy.deepcopy(p.get('profile') or {}))
    field['profile'] = prof
    if 'ground' in p:
        field['ground'] = p['ground']


def apply_preset(spec, selector, preset_key):
    """Apply preset `preset_key` to field `selector` (name, 0-based index, or '*')."""
    fields = spec.get('fields') or []
    if selector == '*':
        for f in fields:
            _apply_preset_to_field(f, preset_key)
        return spec
    if selector.isdigit():
        idx = int(selector)
        if not 0 <= idx < len(fields):
            raise spec_mod.SpecError(f'field index {idx} out of range (have {len(fields)})')
        _apply_preset_to_field(fields[idx], preset_key)
        return spec
    for f in fields:
        if f.get('name') == selector:
            _apply_preset_to_field(f, preset_key)
            return spec
    raise spec_mod.SpecError(f'no field {selector!r} (have {[f.get("name") for f in fields]})')


def _step_into(container, token):
    if isinstance(container, list):
        if token.isdigit():
            idx = int(token)
            if 0 <= idx < len(container):
                return container, idx
            raise spec_mod.SpecError(f'list index {idx} out of range (len {len(container)})')
        for idx, item in enumerate(container):
            if isinstance(item, dict) and item.get('name') == token:
                return container, idx
        raise spec_mod.SpecError(f'no item named {token!r} in list')
    if isinstance(container, dict):
        return container, token
    raise spec_mod.SpecError(f'cannot traverse into {type(container).__name__} with key {token!r}')


def apply_set(spec, path, value):
    """Set dotted `path` (e.g. `fields.0.rows.gap_prob` or `zones.weeds.density_per_m2`)."""
    tokens = [t for t in str(path).split('.') if t]
    if not tokens:
        raise spec_mod.SpecError('empty override path')
    cur = spec
    for tok in tokens[:-1]:
        parent, key = _step_into(cur, tok)
        if isinstance(parent, dict) and (key not in parent or parent[key] is None):
            parent[key] = {}
        cur = parent[key]
    parent, key = _step_into(cur, tokens[-1])
    parent[key] = value
    return spec


def parse_cli_kv(item, parse_value=True):
    if '=' not in item:
        raise spec_mod.SpecError(f'expected KEY=VALUE, got {item!r}')
    k, raw = item.split('=', 1)
    return k.strip(), (yaml.safe_load(raw) if parse_value else raw.strip())


def apply_overrides(base_spec, *, out_id=None, seed=None, presets=(), sets=()):
    """Return a normalized copy of `base_spec` with id/seed/preset/set overrides."""
    s = copy.deepcopy(base_spec)
    if out_id is not None:
        s['id'] = str(out_id)
    if seed is not None:
        s['seed'] = int(seed)
    for sel, pname in presets:
        apply_preset(s, sel, pname)
    for path, val in sets:
        apply_set(s, path, val)
    return spec_mod.normalize(s)


def apply_variant(base_spec, variant, out_id, seed):
    """Apply a sweep variant dict (shorthands + `presets` + `set`) to `base_spec`."""
    s = copy.deepcopy(base_spec)
    s['id'] = str(out_id)
    s['seed'] = int(seed)

    # Shorthand `preset` applies to all fields (or use `presets: {field: preset}`)
    if 'preset' in variant and variant['preset']:
        apply_preset(s, '*', str(variant['preset']))
    for sel, pname in (variant.get('presets') or {}).items():
        apply_preset(s, str(sel), str(pname))

    # Field-level shorthands (applied to all fields)
    for f in s.get('fields') or []:
        if 'crop' in variant:
            c = variant['crop']
            f['crop'] = {c: 1.0} if isinstance(c, str) else copy.deepcopy(c)
        if 'ground' in variant:
            f['ground'] = variant['ground']
        for rk in ('spacing_m', 'headland_m', 'gap_prob', 'wobble_m', 'plant_spacing_m', 'jitter_m'):
            if rk in variant:
                f['rows'][rk] = copy.deepcopy(variant[rk])
        if 'profile' in variant:
            prof = variant['profile']
            if isinstance(prof, str):
                f['profile']['type'] = prof
            else:
                f['profile'].update(copy.deepcopy(prof))

    # Zone / pest / world shorthands
    if 'weed_density' in variant:
        for z in s.get('zones') or []:
            if z.get('where') in ('corridors', 'rows', 'fields', 'anywhere'):
                z['density_per_m2'] = float(variant['weed_density'])
    if 'pest_incidence' in variant:
        for p in s.get('pests') or []:
            p['incidence'] = float(variant['pest_incidence'])
    if 'vegetation_shadows' in variant:
        s.setdefault('world', {})['vegetation_shadows'] = bool(variant['vegetation_shadows'])

    for path, val in (variant.get('set') or {}).items():
        apply_set(s, path, copy.deepcopy(val))
    return spec_mod.normalize(s)


def _prepare_key(spec):
    return json.dumps([
        spec['bbox'], spec.get('region'), spec['sources'],
        spec['terrain']['resolution_m'], spec['terrain']['texture_px_per_m'],
        spec['terrain']['texture_max_px'], spec['terrain']['z_exaggeration'], spec['limits'],
    ], sort_keys=True)


def _write_auto_path(field_dir, field_id, out_path, n_rows=2):
    """Write a simple alternating row-pass path YAML for `run_control.py`."""
    rows_file = Path(field_dir) / 'rows_centerline.yaml'
    if not rows_file.is_file():
        return None
    rows = (yaml.safe_load(rows_file.read_text()) or {}).get('rows') or []
    if not rows:
        return None
    mid = len(rows) // 2
    lo = max(0, mid - n_rows // 2)
    picked = rows[lo:lo + max(1, n_rows)]
    passes = []
    for k, r in enumerate(picked):
        pts = r['points']
        dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
        if abs(dx) >= abs(dy):
            a, b = ('west', 'east') if k % 2 == 0 else ('east', 'west')
        else:
            a, b = ('south', 'north') if k % 2 == 0 else ('north', 'south')
        passes.append({'row': int(r['id']), 'enter': a, 'exit': b})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump({
        'field': field_id, 'lead_in_m': 2.0, 'lead_out_m': 2.0, 'passes': passes,
    }, sort_keys=False))
    return str(out_path)


def run_sweep(sweep_path, ws=None, dry_run=False, log=print):
    """Build every (variant, seed) declared in `sweep_path`. Returns a manifest dict."""
    sweep_path = Path(sweep_path)
    cfg = yaml.safe_load(sweep_path.read_text()) or {}
    ws = ws or Workspace.default()
    repo = ws.fields_dir.parents[1]

    base_raw = cfg.get('base')
    if not base_raw:
        raise spec_mod.SpecError(f'{sweep_path}: missing `base` scenario path')
    base_path = Path(base_raw)
    if not base_path.is_absolute():
        cand = sweep_path.parent / base_path
        base_path = cand if cand.is_file() else (repo / base_path)
    base_spec = spec_mod.load(base_path)

    prefix = str(cfg.get('prefix') or base_spec['id'])
    seeds = [int(s) for s in (cfg.get('seeds') or [base_spec.get('seed', 0)])]
    variants = cfg.get('variants') or [{'name': 'base'}]
    auto_path = cfg.get('auto_path', False)
    auto_path_rows = int(auto_path.get('rows', 2)) if isinstance(auto_path, dict) else 2
    auto_path_dir = (Path(auto_path.get('out_dir', repo / 'cfg' / 'paths' / 'sweeps'))
                     if isinstance(auto_path, dict) else repo / 'cfg' / 'paths' / 'sweeps')
    if not auto_path_dir.is_absolute():
        auto_path_dir = repo / auto_path_dir

    plan = []
    for v in variants:
        vname = str(v.get('name') or 'v')
        for seed in seeds:
            sid = f'{prefix}_{vname}_s{seed}' if len(seeds) > 1 else f'{prefix}_{vname}'
            spec = apply_variant(base_spec, v, sid, seed)
            plan.append((vname, seed, spec))

    if dry_run:
        return {'prefix': prefix, 'base': str(base_path), 'dry_run': True,
                'entries': [{'id': s['id'], 'variant': vn, 'seed': sd,
                             'crops': {f['name']: f['crop'] for f in s['fields']}} for vn, sd, s in plan]}

    prepared_cache = {}
    entries = []
    for i, (vname, seed, spec) in enumerate(plan, 1):
        log(f'[{i}/{len(plan)}] building {spec["id"]} (variant={vname}, seed={seed})')
        pk = _prepare_key(spec)
        if pk not in prepared_cache:
            prepared_cache[pk] = prepare(spec, base_path.parent, ws, log)
        res = build(spec, base_path, ws, log, prepared=prepared_cache[pk])
        entry = {'id': spec['id'], 'variant': vname, 'seed': seed, 'field_dir': res['field_dir'],
                 'world': res['world'], 'rows': res['rows'], 'instances': res['instances'],
                 'seconds': res['seconds']}
        if auto_path:
            pfile = _write_auto_path(res['field_dir'], spec['id'], auto_path_dir / f'{spec["id"]}.yaml',
                                     n_rows=auto_path_rows)
            if pfile:
                entry['path'] = pfile
        entries.append(entry)

    manifest = {'prefix': prefix, 'base': str(base_path), 'sweep': str(sweep_path), 'entries': entries}
    ws.preview_dir.mkdir(parents=True, exist_ok=True)
    mpath = ws.preview_dir / f'{prefix}_manifest.yaml'
    mpath.write_text(yaml.safe_dump(manifest, sort_keys=False))
    manifest['manifest'] = str(mpath)
    log(f'sweep done: {len(entries)} maps written, manifest at {mpath}')
    return manifest
