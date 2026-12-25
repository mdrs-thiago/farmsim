"""
python -m farmsim_farm.scenegen <command> ...

  new <id> --bbox LON_MIN LAT_MIN LON_MAX LAT_MAX   write scenarios/<id>/scenario.yaml
  fetch <scenario.yaml>                             download + cache elevation and imagery only
  preview <scenario.yaml> [--seed N] [--id ID] [--preset F=P] [--set K=V]
                                                    layout image to outputs/scenegen/<id>/layout.jpg
  build <scenario.yaml> [--seed N] [--id ID] [--preset F=P] [--set K=V]
                                                    write farm/fields/<id>/ and farm/worlds/<id>.sdf
  sweep <sweep.yaml> [--dry-run]                    build a family of map variants from one base scenario
  assets                                            list the asset library

The studio (python scenario_studio.py) does the same through a map UI.
"""

import argparse
import json
import sys
from pathlib import Path

from ..fields import FARM_DIR
from . import spec as spec_mod
from .assets import AssetLibrary
from .export import Workspace, build, prepare, preview
from .variants import apply_overrides, parse_cli_kv, run_sweep

SCENARIOS_DIR = FARM_DIR.parent / 'scenarios'


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m farmsim_farm.scenegen', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_new = sub.add_parser('new')
    p_new.add_argument('id')
    p_new.add_argument('--bbox', nargs=4, type=float, required=True, metavar=('LON_MIN', 'LAT_MIN', 'LON_MAX', 'LAT_MAX'))
    for name in ('fetch', 'preview', 'build'):
        p = sub.add_parser(name)
        p.add_argument('scenario')
        p.add_argument('--seed', type=int)
        if name in ('preview', 'build'):
            p.add_argument('--id', dest='out_id', help='output field/world id (avoids overwriting the base field)')
            p.add_argument('--preset', action='append', default=[], metavar='FIELD=PRESET',
                           help='apply a crop preset to a field name, index, or "*" (repeatable)')
            p.add_argument('--set', dest='sets', action='append', default=[], metavar='KEY=VALUE',
                           help='dotted override into scenario.yaml, e.g. zones.0.density_per_m2=0.2 (repeatable)')
    p_sw = sub.add_parser('sweep')
    p_sw.add_argument('sweep_file', help='YAML file defining base scenario, seeds and variants')
    p_sw.add_argument('--dry-run', action='store_true', help='validate and print the planned variants without building')
    sub.add_parser('assets')
    a = ap.parse_args(argv)

    if a.cmd == 'assets':
        for asset in AssetLibrary().assets.values():
            print(f'{asset.kind:7s} {asset.name:16s} {asset.meta.get("description", "")}')
        return 0
    if a.cmd == 'new':
        path = SCENARIOS_DIR / a.id / 'scenario.yaml'
        if path.exists():
            sys.exit(f'{path} already exists')
        spec = spec_mod.normalize({'id': a.id, 'bbox': a.bbox})
        spec_mod.save(spec, path)
        print(path)
        return 0
    if a.cmd == 'sweep':
        res = run_sweep(a.sweep_file, dry_run=a.dry_run)
        print(json.dumps(res, indent=2, default=str))
        return 0

    spec = spec_mod.load(a.scenario)
    if a.cmd in ('preview', 'build'):
        presets = [parse_cli_kv(p, parse_value=False) for p in a.preset]
        sets = [parse_cli_kv(s, parse_value=True) for s in a.sets]
        spec = apply_overrides(spec, out_id=a.out_id, seed=a.seed, presets=presets, sets=sets)
    elif a.seed is not None:
        spec['seed'] = a.seed
    ws = Workspace.default()
    if a.cmd == 'fetch':
        p = prepare(spec, Path(a.scenario).parent, ws)
        print(json.dumps(p.info, indent=2))
    elif a.cmd == 'preview':
        res = preview(spec, a.scenario, ws)
        print(json.dumps({'stats': res['stats'], 'image': str(ws.preview_dir / spec['id'] / 'layout.jpg')}, indent=2))
    else:
        res = build(spec, a.scenario, ws)
        print(json.dumps(res, indent=2, default=str))
        print(f'\nnext:\n  ros2 launch farmsim_farm farm_sim.launch.py field:={spec["id"]} headless:=false\n'
              f'  python select_path.py --field {spec["id"]} --list-rows')
    return 0


if __name__ == '__main__':
    sys.exit(main())
