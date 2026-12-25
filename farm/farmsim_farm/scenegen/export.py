"""
export.py -- scenario.yaml -> field folder + world SDF (and studio previews).

    farm/fields/<id>/
        field.yaml                 marks the field as generated; names its world
        scenario.yaml              snapshot of the spec it was built from
        rows_centerline.yaml       rows (select_path.py, controllers)
        terrain_heightmap.npz      same format as bake_terrain_heightmap.py (incl. row profiles)
        georef.json                local frame + lon/lat origin ('geo' block)
        label_mesh.glb             terrain mesh in world coordinates (with UVs)
        vegetation_raster.png      synthetic canopy/soil/void ground-truth raster (+ _georef.json)
        structure_raster.png       synthetic bed/corridor/void ground-truth raster (+ _georef.json)
        placements.npz             every instance: asset, x, y, z, yaw, scale, infestation
        pests.json / pests.npz     pest ground truth: hotspots, infested plants, every pest
        topdown.png / topdown.yaml orthographic top view, pinhole-equivalent meta
        model/<id>_terrain/        static textured terrain mesh (gz model)
        model/<id>_vegetation/     crops/weeds/props/pests baked into GLB meshes
    farm/worlds/<id>.sdf

Surveyed fields are never touched: building refuses to write into a field
folder that has no field.yaml saying `source: scenegen`.
"""

import json
import math
import shutil
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from . import layout as layout_mod
from . import spec as spec_mod
from .assets import AssetLibrary
from .geo import LocalFrame, frame_for, region_local
from .meshio import bake_instances, merge, write_glb
from .sources import Cache, fetch_dem, fetch_imagery
from .terrain import HeightField, compose_texture, surface_heightmap, terrain_parts, write_terrain_model


@dataclass
class Workspace:
    """Where things go; tests point it at a tmp dir."""
    fields_dir: Path
    worlds_dir: Path
    cache_dir: Path
    preview_dir: Path
    assets_dir: Path = None

    @classmethod
    def default(cls):
        from ..fields import FIELDS_DIR, WORLDS_DIR
        from .assets import ASSETS_DIR
        repo = FIELDS_DIR.parents[1]
        return cls(FIELDS_DIR, WORLDS_DIR, repo / 'outputs' / 'geocache',
                   repo / 'outputs' / 'scenegen', ASSETS_DIR)


@dataclass
class Prepared:
    spec: dict
    frame: LocalFrame
    bounds: tuple
    region_poly: np.ndarray
    hf: HeightField
    imagery: np.ndarray
    info: dict


def prepare(spec, spec_dir, ws, log=print):
    """Fetch (or load cached) elevation + imagery on the local grid."""
    frame = frame_for(spec)
    region_poly, bounds = region_local(spec, frame)
    w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    area = w * h / 1e6
    if area > float(spec['limits']['max_area_km2']):
        raise ValueError(f'region is {w:.0f} x {h:.0f} m = {area:.2f} km2, over limits.max_area_km2 '
                         f'({spec["limits"]["max_area_km2"]}); draw a smaller region')
    rot = f', rotated {spec["region"]["rotation_deg"]:.1f} deg' if spec.get('region') else ''
    log(f'region {w:.0f} x {h:.0f} m{rot}, local frame {frame.to_dict()["crs"]}')
    cache = Cache(ws.cache_dir)
    heights, xs, ys, dem_info = fetch_dem(spec, frame, bounds, cache, spec_dir, log)
    z_min = float(np.min(heights))
    ex = float(spec['terrain']['z_exaggeration'])
    hf = HeightField((heights - z_min) * ex, xs[0], ys[0], xs[1] - xs[0] if len(xs) > 1 else 1.0)
    log(f'elevation: {dem_info["dem"]}, relief {float(np.ptp(heights)):.1f} m (z_ref {z_min:.1f} m)')
    rgb, img_info = fetch_imagery(spec, frame, bounds, cache, spec_dir, log)
    log(f'imagery: {img_info["imagery"]}, {rgb.shape[1]}x{rgb.shape[0]} px')
    info = {**dem_info, **img_info, 'z_ref': z_min, 'z_exaggeration': ex,
            'attribution': '; '.join(a for a in (dem_info.get('attribution'), img_info.get('attribution')) if a)}
    return Prepared(spec, frame, bounds, region_poly, hf, rgb, info)


def make_layout(spec, p, library, spec_dir, log, preview=False):
    return layout_mod.generate(spec, p.frame, p.bounds, p.hf, library, spec_dir, log, preview=preview,
                               region_poly=p.region_poly)


# ---------------------------------------------------------------- vegetation


def _variant_parts(library, asset_name, variant, lay):
    asset = library[asset_name]
    if not variant:
        return asset.parts()
    return asset.damaged_parts(lay.damage[variant])


def write_vegetation_model(model_dir, name, lay, library, tile_m=32.0, cast_shadows=False, log=print):
    """Bake instances into one GLB per (asset, damage variant, tile); collision
    cylinders for assets that ask for them."""
    model_dir = Path(model_dir)
    mesh_dir = model_dir / 'meshes'
    mesh_dir.mkdir(parents=True, exist_ok=True)
    groups = {}
    for inst in lay.instances:
        for variant in np.unique(inst.variant.astype(str)):
            m = inst.variant.astype(str) == variant
            groups.setdefault((inst.asset, variant), []).append(inst.select(m))
    visuals, collisions, tris = [], [], 0
    for (asset_name, variant), insts in groups.items():
        asset = library[asset_name]
        xyz = np.concatenate([i.xyz for i in insts])
        yaw = np.concatenate([i.yaw for i in insts])
        scale = np.concatenate([i.scale for i in insts])
        if len(xyz) == 0:
            continue
        parts = _variant_parts(library, asset_name, variant, lay)
        tiles = np.floor(xyz[:, :2] / tile_m).astype(int)
        keys, inv = np.unique(tiles, axis=0, return_inverse=True)
        inv = inv.ravel()
        tag = asset_name + ('_' + variant.replace(':', '_l') if variant else '')
        for k, (tx, ty) in enumerate(keys):
            m = inv == k
            baked = merge([bake_instances(p, xyz[m], yaw[m], scale[m]) for p in parts])
            fname = f'{tag}_{tx}_{ty}.glb'.replace('-', 'm')
            write_glb(mesh_dir / fname, baked)
            tris += sum(len(b.faces) for b in baked)
            visuals.append(fname)
        if asset.meta.get('collision', 'none') == 'cylinder':
            fp = float(asset.meta.get('footprint_m', 0.3))
            hgt = float(asset.meta.get('height_m', 0.3))
            for p, s in zip(xyz, scale):
                collisions.append((p, fp / 2 * s, hgt * s))
    if len(collisions) > 5000:
        log(f'vegetation: {len(collisions)} collision cylinders is a lot for gz physics')
    root = ET.Element('sdf', version='1.8')
    model = ET.SubElement(root, 'model', name=name)
    ET.SubElement(model, 'static').text = 'true'
    link = ET.SubElement(model, 'link', name='link')
    for i, fname in enumerate(visuals):
        vis = ET.SubElement(link, 'visual', name=f'v{i}_{Path(fname).stem}')
        ET.SubElement(vis, 'cast_shadows').text = 'true' if cast_shadows else 'false'
        mesh = ET.SubElement(ET.SubElement(vis, 'geometry'), 'mesh')
        ET.SubElement(mesh, 'uri').text = f'model://{name}/meshes/{fname}'
    for i, (p, r, h) in enumerate(collisions):
        col = ET.SubElement(link, 'collision', name=f'c{i}')
        ET.SubElement(col, 'pose').text = f'{p[0]:.3f} {p[1]:.3f} {p[2] + h / 2:.3f} 0 0 0'
        cyl = ET.SubElement(ET.SubElement(col, 'geometry'), 'cylinder')
        ET.SubElement(cyl, 'radius').text = f'{r:.3f}'
        ET.SubElement(cyl, 'length').text = f'{h:.3f}'
    ET.indent(root)
    (model_dir / 'model.sdf').write_text('<?xml version="1.0"?>\n' + ET.tostring(root, encoding='unicode') + '\n')
    (model_dir / 'model.config').write_text(
        f'<?xml version="1.0"?>\n<model>\n  <name>{name}</name>\n  <version>1.0</version>\n'
        f'  <sdf version="1.8">model.sdf</sdf>\n  <description>Generated vegetation</description>\n</model>\n')
    log(f'vegetation: {lay.count()} instances baked into {len(visuals)} meshes, {tris} triangles, '
        f'{len(collisions)} collision cylinders')
    return {'meshes': len(visuals), 'triangles': int(tris), 'collisions': len(collisions)}


# ---------------------------------------------------------------- world


WORLD_TEMPLATE = """<?xml version="1.0"?>
<!-- Generated by farmsim scenegen from {scenario}. Rebuild with
     python -m farmsim_farm.scenegen build {scenario}
     Terrain and vegetation live in farm/fields/{id}/model/. -->
<sdf version="1.8">
  <world name="{world_name}">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"></plugin>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"></plugin>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"></plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"></plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"></plugin>

    <light name="sun" type="directional">
      <cast_shadows>{shadows}</cast_shadows>
      <pose>0 0 10 0 -0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <attenuation>
        <range>1000</range>
        <constant>0.9</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>

    <scene>
      <ambient>0.4 0.4 0.4 1</ambient>
      <background>0.7 0.75 0.8 1</background>
      <shadows>{shadows}</shadows>
    </scene>

    <include>
      <uri>model://{terrain}</uri>
      <pose>0 0 0 0 0 0</pose>
    </include>
{vegetation}
  </world>
</sdf>
"""


def world_sdf(sid, scenario_rel, shadows, has_vegetation):
    veg = (f'    <include>\n      <uri>model://{sid}_vegetation</uri>\n      <pose>0 0 0 0 0 0</pose>\n'
           f'    </include>\n') if has_vegetation else ''
    return WORLD_TEMPLATE.format(scenario=scenario_rel, id=sid, world_name=sid,
                                 shadows='true' if shadows else 'false',
                                 terrain=f'{sid}_terrain', vegetation=veg)


# ---------------------------------------------------------------- topdown


def topdown_meta(bounds, w, h, ground_z, height=1000.0):
    """topdown.yaml for an orthographic image, as the pinhole camera that
    topdown_projection.py expects: straight down from far away (yaw pi/2 puts
    +x right and +y up in the image), so mark_rows / select_path / annotate
    tools work on generated fields unchanged."""
    xmin, ymin, xmax, ymax = bounds
    ppm = w / (xmax - xmin)
    return {
        'camera_pose': {'x': float((xmin + xmax) / 2), 'y': float((ymin + ymax) / 2),
                        'z': float(ground_z + height), 'roll': 0.0, 'pitch': math.pi / 2, 'yaw': math.pi / 2},
        'ground_plane_z': float(ground_z),
        'width': int(w), 'height': int(h),
        'image_path': 'topdown.png',
        'intrinsics': {'fx': float(height * ppm), 'fy': float(height * h / (ymax - ymin)),
                       'cx': w / 2.0, 'cy': h / 2.0},
        'orthographic': True,
    }


def draw_overlay(rgb, bounds, lay, library, region_poly=None, max_points=200000):
    """Rows, instances, pest hotspots and the region outline on the texture."""
    from PIL import Image, ImageDraw
    img = Image.fromarray(rgb).convert('RGB')
    h, w = rgb.shape[:2]
    xmin, ymin, xmax, ymax = bounds
    ppm = w / (xmax - xmin)

    def px(x, y):
        return (x - xmin) / (xmax - xmin) * w, (ymax - y) / (ymax - ymin) * h

    veil = Image.new('RGBA', img.size, (0, 0, 0, 0))
    vd = ImageDraw.Draw(veil)
    if region_poly is not None:   # darken what is outside the simulated region
        vd.rectangle([0, 0, w, h], fill=(0, 0, 0, 120))
        vd.polygon([px(x, y) for x, y in region_poly], fill=(0, 0, 0, 0))
    for row in lay.rows:
        pts = [px(x, y) for x, y in row['points']]
        vd.line(pts, fill=(255, 220, 0, 110), width=max(1, int(0.08 * ppm)))
    img = Image.alpha_composite(img.convert('RGBA'), veil).convert('RGB')
    d = ImageDraw.Draw(img)
    n = lay.count()
    step = max(1, int(math.ceil(n / max_points)))
    for inst in lay.instances:
        a = library[inst.asset]
        col = np.array([int(c * 255) for c in a.color[:3]])
        r0 = max(1.0, 0.5 * float(a.meta.get('footprint_m', 0.2)) * ppm)
        if a.kind == 'pest':
            r0, col = max(1.5, r0 * 2), np.array([230, 20, 20])
        for (x, y, _), s, sev in zip(inst.xyz[::step], inst.scale[::step], inst.severity[::step]):
            u, v = px(x, y)
            rr = r0 * s
            c = col if sev <= 0 else (col * (1 - sev) + np.array([150, 90, 20]) * sev)
            d.ellipse([u - rr, v - rr, u + rr, v + rr], fill=tuple(int(q) for q in c))
    for hs in lay.hotspots:
        u, v = px(hs['x'], hs['y'])
        rr = hs['r'] * ppm
        d.ellipse([u - rr, v - rr, u + rr, v + rr], outline=(255, 255, 255), width=2)
    return np.asarray(img)


# ---------------------------------------------------------------- build


def _guard_field_dir(fdir):
    fy = fdir / 'field.yaml'
    if fdir.exists() and any(fdir.iterdir()):
        if not fy.is_file() or (yaml.safe_load(fy.read_text()) or {}).get('source') != 'scenegen':
            raise FileExistsError(f'{fdir} exists and is not a generated field; pick another scenario id')


def build(spec, spec_path, ws=None, log=print, prepared=None):
    """Write the field folder and the world. Returns a summary dict."""
    t0 = time.time()
    ws = ws or Workspace.default()
    spec_path = Path(spec_path)
    spec_dir = spec_path.parent
    library = AssetLibrary(ws.assets_dir)
    sid = spec['id']
    fdir = Path(ws.fields_dir) / sid
    _guard_field_dir(fdir)

    p = prepared or prepare(spec, spec_dir, ws, log)
    lay = make_layout(spec, p, library, spec_dir, log)
    texture = compose_texture(p.imagery, p.bounds, spec, p.frame, library, log, lay.rowsets)
    log(f'layout: {len(lay.rows)} rows, {lay.count()} instances')

    if (fdir / 'model').exists():
        shutil.rmtree(fdir / 'model')
    fdir.mkdir(parents=True, exist_ok=True)
    parts, terrain_info = terrain_parts(p.hf, lay.surface, p.bounds, p.region_poly,
                                        int(spec['terrain'].get('max_triangles', 600000)), log=log)
    write_terrain_model(fdir / 'model' / f'{sid}_terrain', f'{sid}_terrain', parts, texture, log)
    veg_info = {'meshes': 0, 'triangles': 0, 'collisions': 0}
    if lay.count():
        veg_info = write_vegetation_model(
            fdir / 'model' / f'{sid}_vegetation', f'{sid}_vegetation', lay,
            library, cast_shadows=bool(spec['world'].get('vegetation_shadows', False)), log=log)

    with open(fdir / 'rows_centerline.yaml', 'w') as f:
        yaml.safe_dump(lay.rows_yaml(), f, sort_keys=False)
    hm = surface_heightmap(lay.surface, p.bounds, p.region_poly, p.hf.res)
    hm.save_npz(fdir / 'terrain_heightmap.npz')
    xmin, ymin, xmax, ymax = p.bounds
    georef = {'x0': xmin, 'y0': ymin, 'width_m': xmax - xmin, 'height_m': ymax - ymin,
              'z_min': float(np.nanmin(hm.h)), 'z_max': float(np.nanmax(hm.h)),
              'sdf_pose': [0, 0, 0, 0, 0, 0], 'composed_transform': np.eye(4).tolist(),
              'geo': {**p.frame.to_dict(), 'bbox': spec['bbox'], 'region': spec.get('region'),
                      'region_local': None if p.region_poly is None else np.round(p.region_poly, 3).tolist(),
                      'z_ref': p.info['z_ref'], 'z_exaggeration': p.info['z_exaggeration']},
              'sources': {k: p.info.get(k) for k in ('dem', 'imagery', 'attribution')}}
    (fdir / 'georef.json').write_text(json.dumps(georef, indent=2))
    _write_label_mesh(fdir / 'label_mesh.glb', parts)
    gt_info = _write_ground_truth_rasters(fdir, georef, lay, library, p.region_poly, log=log)
    _write_placements(fdir / 'placements.npz', lay, library)
    pest_info = _write_pests(fdir, lay, library, p.frame)

    from PIL import Image
    over = draw_overlay(texture, p.bounds, lay, library, p.region_poly)
    Image.fromarray(texture).save(fdir / 'topdown.png')
    Image.fromarray(over).save(fdir / 'layout_preview.jpg', quality=88)
    meta = topdown_meta(p.bounds, texture.shape[1], texture.shape[0], float(np.nanmedian(hm.h)))
    (fdir / 'topdown.yaml').write_text(yaml.safe_dump(meta, sort_keys=False))

    spec_mod.save(spec, fdir / 'scenario.yaml')
    # generated fields are rebuilt from scenarios/<id>/scenario.yaml, not versioned
    (fdir / '.gitignore').write_text('# generated by scenegen; rebuild from the scenario instead of committing\n*\n')
    world_file = f'{sid}.sdf'
    (fdir / 'field.yaml').write_text(yaml.safe_dump({
        'source': 'scenegen', 'world': world_file, 'world_name': sid,
        'scenario': str(spec_path), 'seed': spec['seed'],
        'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'attribution': p.info.get('attribution', '')},
        sort_keys=False))
    Path(ws.worlds_dir).mkdir(parents=True, exist_ok=True)
    world_path = Path(ws.worlds_dir) / world_file
    world_path.write_text(world_sdf(sid, _rel(spec_path), spec['world'].get('shadows', True), lay.count() > 0))
    dt = time.time() - t0
    log(f'built {fdir} and {world_path} in {dt:.1f} s')
    return {'field_dir': str(fdir), 'world': str(world_path), 'rows': len(lay.rows),
            'instances': lay.count(), 'terrain': terrain_info, 'vegetation': veg_info, 'pests': pest_info,
            'ground_truth': gt_info, 'stats': lay.stats, 'sources': georef['sources'], 'seconds': round(dt, 1)}


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(p)


def _write_label_mesh(path, parts):
    import trimesh
    from trimesh.visual import TextureVisuals
    v = np.concatenate([p.vertices for p in parts])
    offs = np.cumsum([0] + [len(p.vertices) for p in parts[:-1]])
    f = np.concatenate([p.faces + o for p, o in zip(parts, offs)])
    uv = np.concatenate([p.uv if p.uv is not None else np.zeros((len(p.vertices), 2)) for p in parts])
    trimesh.Trimesh(v, f, visual=TextureVisuals(uv=uv), process=False).export(path)


def _write_ground_truth_rasters(fdir, georef, lay, library, region_poly=None, target_res=0.05, max_px=4096, log=print):
    """Synthesize vegetation_raster.png and structure_raster.png (plus their
    *_georef.json sidecars) on the exact same world-XY grid that
    farmsim_perception.labeling.render_labels expects, so record_dataset.py
    works directly on generated fields."""
    from PIL import Image, ImageDraw
    from ..palettes import (STRUCT_BED, STRUCT_CORRIDOR, STRUCT_PALETTE, STRUCT_VOID,
                            VEG_NOT_VEG, VEG_PALETTE, VEG_VEG, VEG_VOID, classid_to_rgb)
    from .. import raster_common as rc
    from .geom import point_in_polygon

    w_m, h_m = float(georef['width_m']), float(georef['height_m'])
    res = max(float(target_res), max(w_m, h_m) / max_px)
    _, _, grid_x, grid_y, flat_x, flat_y, w_px, h_px = rc.build_output_grid(georef, res)
    x0, y0 = float(georef['x0']), float(georef['y0'])

    in_region = (point_in_polygon(flat_x, flat_y, region_poly) if region_poly is not None
                 else np.ones(len(flat_x), bool))

    # Structure channel: VOID outside fields, CORRIDOR inside fields, BED along rows
    struct_ids = np.full(len(flat_x), STRUCT_VOID, dtype=np.uint8)
    for f, rs in lay.rowsets:
        inside = in_region & rs.inside(flat_x, flat_y)
        if not inside.any():
            continue
        struct_ids[inside] = STRUCT_CORRIDOR
        if rs.lines:
            pr = f['profile']
            bed_half = 0.25 * rs.spacing
            if pr['type'] in ('ridges', 'beds'):
                bed_half = max(bed_half, 0.5 * float(pr.get('top_width_m') or 0.0))
            bed_half = min(bed_half, 0.42 * rs.spacing)
            d = rs.distance(flat_x[inside], flat_y[inside])
            idx = np.flatnonzero(inside)
            struct_ids[idx[d <= bed_half]] = STRUCT_BED
    struct_ids = struct_ids.reshape(h_px, w_px)

    # Vegetation channel: VOID outside region, NOT_VEG inside region, VEG where crops/weeds sit
    veg_ids = np.where(in_region, VEG_NOT_VEG, VEG_VOID).astype(np.uint8).reshape(h_px, w_px)
    veg_img = Image.fromarray(veg_ids, mode='L')
    draw = ImageDraw.Draw(veg_img)
    for inst in lay.instances:
        a = library[inst.asset]
        if a.kind not in ('crop', 'weed'):
            continue
        r0 = 0.5 * float(a.meta.get('footprint_m') or 0.2)
        ux = (inst.xyz[:, 0] - x0) / res
        vy = (y0 + h_m - inst.xyz[:, 1]) / res
        rr = np.maximum(1.0, (r0 * inst.scale) / res)
        for u, v, r in zip(ux, vy, rr):
            draw.ellipse((u - r, v - r, u + r, v + r), fill=int(VEG_VEG))
    veg_ids = np.array(veg_img, dtype=np.uint8)
    if region_poly is not None:
        veg_ids[~in_region.reshape(h_px, w_px)] = VEG_VOID

    veg_path = fdir / 'vegetation_raster.png'
    struct_path = fdir / 'structure_raster.png'
    Image.fromarray(classid_to_rgb(veg_ids, VEG_PALETTE)[:, :, ::-1], 'RGB').save(veg_path)
    Image.fromarray(classid_to_rgb(struct_ids, STRUCT_PALETTE)[:, :, ::-1], 'RGB').save(struct_path)
    rc.write_raster_georef(georef, str(veg_path), res, w_px, h_px)
    rc.write_raster_georef(georef, str(struct_path), res, w_px, h_px)
    log(f'ground truth rasters: {w_px}x{h_px} px at {res:.3f} m/px '
        f'(veg={float((veg_ids == VEG_VEG).mean()):.1%}, bed={float((struct_ids == STRUCT_BED).mean()):.1%}, '
        f'corridor={float((struct_ids == STRUCT_CORRIDOR).mean()):.1%})')
    return {'width_px': int(w_px), 'height_px': int(h_px), 'resolution_m': round(res, 4)}


def _instance_table(lay):
    """Global index of every instance (placements order) per group."""
    offs, n = [], 0
    for inst in lay.instances:
        offs.append(n)
        n += len(inst.xyz)
    return offs, n


def _write_placements(path, lay, library):
    cat = (lambda key, dtype: np.concatenate([np.asarray(getattr(i, key), dtype) for i in lay.instances])
           if lay.instances else np.zeros(0, dtype))
    if not lay.instances:
        np.savez_compressed(path, asset=np.array([], str), kind=np.array([], str), source=np.array([], str),
                            xyz=np.zeros((0, 3)), yaw=np.zeros(0), scale=np.zeros(0), severity=np.zeros(0),
                            pest=np.array([], str), variant=np.array([], str))
        return
    np.savez_compressed(
        path,
        asset=np.concatenate([[i.asset] * len(i.xyz) for i in lay.instances]).astype(str),
        kind=np.concatenate([[library[i.asset].kind] * len(i.xyz) for i in lay.instances]).astype(str),
        source=np.concatenate([[i.source] * len(i.xyz) for i in lay.instances]).astype(str),
        xyz=np.concatenate([i.xyz for i in lay.instances]).astype(np.float32),
        yaw=cat('yaw', np.float32), scale=cat('scale', np.float32), severity=cat('severity', np.float32),
        pest=np.concatenate([i.pest.astype(str) for i in lay.instances]),
        variant=np.concatenate([i.variant.astype(str) for i in lay.instances]))


def _write_pests(fdir, lay, library, frame):
    """pests.json (summary + hotspots in local and lon/lat) and pests.npz (every
    visible pest with its host plant's index into placements.npz)."""
    offs, _ = _instance_table(lay)
    rows = []
    for gi, inst in enumerate(lay.instances):
        if library[inst.asset].kind != 'pest' or inst.host is None:
            continue
        host = np.array([offs[g] + k for g, k in inst.host], int)
        rows.append((inst, host, offs[gi]))
    hotspots = []
    for h in lay.hotspots:
        lon, lat = frame.to_lonlat(h['x'], h['y'])
        hotspots.append({**h, 'lon': float(lon), 'lat': float(lat)})
    summary = {k: v for k, v in lay.stats.items() if isinstance(v, dict) and 'infested_plants' in v}
    (fdir / 'pests.json').write_text(json.dumps({'outbreaks': summary, 'hotspots': hotspots,
                                                  'damage_levels': lay.damage}, indent=2))
    if rows:
        np.savez_compressed(
            fdir / 'pests.npz',
            index=np.concatenate([o + np.arange(len(i.xyz)) for i, _, o in rows]),
            asset=np.concatenate([[i.asset] * len(i.xyz) for i, _, _ in rows]).astype(str),
            outbreak=np.concatenate([[i.source] * len(i.xyz) for i, _, _ in rows]).astype(str),
            xyz=np.concatenate([i.xyz for i, _, _ in rows]).astype(np.float32),
            host=np.concatenate([h for _, h, _ in rows]))
    elif (fdir / 'pests.npz').exists():
        (fdir / 'pests.npz').unlink()
    return {'hotspots': len(hotspots), 'pests': int(sum(len(i.xyz) for i, _, _ in rows)),
            'infested_plants': int(sum(v['infested_plants'] for v in summary.values()))}


# ---------------------------------------------------------------- studio preview


def preview(spec, spec_path, ws=None, log=print, prepared=None, grid_max=256, tex_max=2048):
    """Light-weight bundle for the studio: decimated heights + texture with the
    layout drawn on it + per-asset instance points. Files go to
    outputs/scenegen/<id>/; returns the JSON-able description."""
    from PIL import Image
    ws = ws or Workspace.default()
    spec_dir = Path(spec_path).parent
    library = AssetLibrary(ws.assets_dir)
    p = prepared or prepare(spec, spec_dir, ws, log)
    lay = make_layout(spec, p, library, spec_dir, log, preview=True)
    texture = compose_texture(p.imagery, p.bounds, spec, p.frame, library, log, lay.rowsets)
    out = Path(ws.preview_dir) / spec['id']
    out.mkdir(parents=True, exist_ok=True)

    hf = p.hf
    ex0, ey0, ex1, ey1 = hf.extent
    gx = np.linspace(ex0, ex1, min(hf.nx, grid_max))
    gy = np.linspace(ey0, ey1, min(hf.ny, grid_max))
    GX, GY = np.meshgrid(gx, gy, indexing='ij')
    g = hf(GX, GY)      # the base DEM; row profiles are finer than this grid (shown as a cross-section)
    stamp = str(int(time.time() * 1000))
    small = Image.fromarray(texture)
    small.thumbnail((tex_max, tex_max))
    small.save(out / 'texture.jpg', quality=88)
    over = Image.fromarray(draw_overlay(np.asarray(small), p.bounds, lay, library, p.region_poly))
    over.save(out / 'layout.jpg', quality=88)

    assets = {}
    for inst in lay.instances:
        a = library[inst.asset]
        e = assets.setdefault(inst.asset, {'xyz': [], 'scale': [], 'severity': [], 'color': list(a.color),
                                           'height_m': a.meta.get('height_m') or 0.3, 'kind': a.kind})
        e['xyz'].append(np.round(inst.xyz, 3))
        e['scale'].append(np.round(inst.scale, 2))
        e['severity'].append(np.round(inst.severity, 2))
    for e in assets.values():
        e['xyz'] = np.concatenate(e['xyz']).ravel().tolist()
        e['scale'] = np.concatenate(e['scale']).tolist()
        sev = np.concatenate(e['severity'])
        e['severity'] = sev.tolist() if sev.any() else None

    def lonlat(pts):
        lon, lat = p.frame.to_lonlat(pts[:, 0], pts[:, 1])
        return np.round(np.stack([lon, lat], 1), 8).tolist()

    rows_ll = [{'id': r['id'], 'field': r['field'], 'crop': r['crop'], 'lonlat': lonlat(np.asarray(r['points']))}
               for r in lay.rows]
    hot = []
    for h in lay.hotspots:
        lon, lat = p.frame.to_lonlat(h['x'], h['y'])
        hot.append({'pest': h['pest'], 'lon': float(lon), 'lat': float(lat), 'r': h['r']})
    xmin, ymin, xmax, ymax = p.bounds
    return {
        'id': spec['id'], 'stamp': stamp,
        'bounds': [xmin, ymin, xmax, ymax],
        'region_local': None if p.region_poly is None else np.round(p.region_poly, 3).tolist(),
        'grid': {'nx': int(g.shape[0]), 'ny': int(g.shape[1]),
                 'x0': hf.x0, 'y0': hf.y0, 'x1': hf.extent[2], 'y1': hf.extent[3],
                 'heights': np.round(g.T.ravel(), 2).tolist()},   # row-major by y then x
        'z_range': [float(hf.h.min()), float(hf.h.max())],
        'texture': f'/preview/{spec["id"]}/texture.jpg?{stamp}',
        'layout_image': f'/preview/{spec["id"]}/layout.jpg?{stamp}',
        'assets': assets, 'rows': rows_ll, 'hotspots': hot, 'stats': lay.stats,
        'rows_local': [np.round(np.asarray(r['points']), 2).tolist() for r in lay.rows],
        'triangles': _triangle_estimate(lay, library),
        'info': {k: v for k, v in p.info.items() if isinstance(v, (str, int, float))},
    }


def _triangle_estimate(lay, library):
    """Triangles the baked vegetation will have (full layout, not the decimated preview)."""
    total = 0
    frac = lay.stats.get('_preview_decimation', 1.0)
    for inst in lay.instances:
        a = library[inst.asset]
        n = len(inst.xyz) if (a.kind == 'pest' or frac == 1.0) else int((inst.severity == 0).sum() / frac
                                                                         + (inst.severity > 0).sum())
        total += n * sum(len(p.faces) for p in a.parts())
    return int(total)
