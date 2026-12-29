"""scenegen: region -> field generation, offline (sources are synthetic GeoTIFFs)."""

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

pytest.importorskip('pyproj')
tifffile = pytest.importorskip('tifffile')

from farmsim_farm.fields import Field  # noqa: E402
from farmsim_farm.scenegen import layout, spec as spec_mod  # noqa: E402
from farmsim_farm.scenegen.assets import AssetLibrary  # noqa: E402
from farmsim_farm.scenegen.export import Workspace, build, prepare, preview, topdown_meta  # noqa: E402
from farmsim_farm.scenegen.geo import LocalFrame, local_bounds, polygon_to_local  # noqa: E402
from farmsim_farm.scenegen.placeholders import write_all  # noqa: E402
from farmsim_farm.scenegen.sources import read_geotiff, resample  # noqa: E402
from farmsim_farm.scenegen.surface import Surface  # noqa: E402
from farmsim_farm.scenegen.terrain import HeightField, terrain_parts  # noqa: E402
from farmsim_farm.topdown_projection import pixel_to_world, world_to_pixel  # noqa: E402
from farmsim_farm import world_gen  # noqa: E402

BBOX = [10.7600, 59.6620, 10.7612, 59.6626]       # ~67 x 67 m at Vollebekk


def utm32(lon, lat):
    from pyproj import Transformer
    return Transformer.from_crs(4326, 32632, always_xy=True).transform(lon, lat)
FIELD = [[10.76025, 59.66215], [10.76095, 59.66215], [10.76095, 59.66250], [10.76025, 59.66250]]


# ---------------------------------------------------------------- fixtures

def write_geotiff(path, data, epsg, origin, px):
    """North-up GeoTIFF with the tags scenegen reads (pixel-is-area)."""
    keys = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]
    tifffile.imwrite(path, data, extratags=[
        (33550, 'd', 3, (px, px, 0.0)),
        (33922, 'd', 6, (0.0, 0.0, 0.0, origin[0], origin[1], 0.0)),
        (34735, 'H', len(keys), keys),
    ])


@pytest.fixture(scope='module')
def library(tmp_path_factory):
    d = tmp_path_factory.mktemp('assets')
    write_all(d, log=lambda *_: None)
    return d


@pytest.fixture
def scenario(tmp_path, library):
    """A scenario with file: sources: a tilted-plane DEM and a gradient orthophoto in UTM32."""
    frame = LocalFrame.from_bbox(BBOX)
    ce, cn = utm32(frame.lon0, frame.lat0)
    e0, n0 = ce - 60, cn + 60                       # raster covers the bbox with margin
    px = 0.5
    h = w = 240
    E = e0 + (np.arange(w) + 0.5) * px
    dem = (100.0 + 0.05 * (E - ce))[None, :].repeat(h, 0).astype(np.float32)
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = np.linspace(0, 255, w)[None, :]
    rgb[..., 1] = 120
    src = tmp_path / 'scen' / 'sources'
    src.mkdir(parents=True)
    write_geotiff(src / 'dem.tif', dem, 32632, (e0, n0), px)
    write_geotiff(src / 'ortho.tif', rgb, 32632, (e0, n0), px)
    raw = {
        'id': 'gen_test', 'seed': 3, 'bbox': BBOX,
        'sources': {'dem': 'file:sources/dem.tif', 'imagery': 'file:sources/ortho.tif'},
        'terrain': {'resolution_m': 0.5, 'texture_px_per_m': 4},
        'fields': [{'name': 'f', 'polygon': FIELD, 'crop': {'wheat': 1.0}, 'ground': 'soil_dry',
                    'rows': {'bearing_deg': 90, 'spacing_m': 1.5, 'headland_m': 2, 'plant_spacing_m': [0.3, 0.5]}}],
        'zones': [{'name': 'stones', 'assets': {'rock_small': 1.0, 'rock_large': 0.2},
                   'density_per_m2': 0.02, 'where': 'outside_fields'}],
    }
    path = tmp_path / 'scen' / 'scenario.yaml'
    spec_mod.save(spec_mod.normalize(raw), path)
    ws = Workspace(tmp_path / 'fields', tmp_path / 'worlds', tmp_path / 'cache', tmp_path / 'preview', library)
    return path, ws, frame


# ---------------------------------------------------------------- geo / spec

def test_local_frame_round_trip():
    f = LocalFrame.from_bbox(BBOX)
    assert f.utm == 32632
    lon = np.array([10.7600, 10.7612, 10.7606])
    lat = np.array([59.6620, 59.6626, 59.6623])
    x, y = f.to_local(lon, lat)
    lon2, lat2 = f.to_lonlat(x, y)
    assert np.allclose(lon, lon2, atol=1e-9) and np.allclose(lat, lat2, atol=1e-9)
    assert abs(float(x[2])) < 1 and abs(float(y[2])) < 1           # origin at the bbox centre
    b = local_bounds(f, BBOX)
    assert 60 < b[2] - b[0] < 75 and 60 < b[3] - b[1] < 75


def test_spec_defaults_and_validation():
    s = spec_mod.normalize({'id': 'a', 'bbox': BBOX, 'fields': [{'polygon': FIELD}]})
    assert s['fields'][0]['name'] == 'field0'
    assert s['fields'][0]['rows']['spacing_m'] == spec_mod.ROW_DEFAULTS['spacing_m']
    assert s['sources'] == {'dem': 'auto', 'imagery': 'auto'}
    for bad in ({'id': 'a b', 'bbox': BBOX}, {'id': 'a', 'bbox': [1, 1, 0, 0]},
                {'id': 'a', 'bbox': BBOX, 'sources': {'dem': 'google'}},
                {'id': 'a', 'bbox': BBOX, 'fields': [{'polygon': FIELD[:2]}]},
                {'id': 'a', 'bbox': BBOX, 'zones': [{'where': 'sky'}]}):
        with pytest.raises(spec_mod.SpecError):
            spec_mod.normalize(bad)


# ---------------------------------------------------------------- layout

def _flat(x, y):
    return np.zeros_like(np.asarray(x, float))


def test_layout_rows_inside_polygon_and_deterministic(library):
    s = spec_mod.normalize({'id': 'a', 'seed': 7, 'bbox': BBOX,
                            'fields': [{'polygon': FIELD, 'rows': {'bearing_deg': 30, 'headland_m': 2, 'spacing_m': 1.0}}]})
    f = LocalFrame.from_bbox(BBOX)
    lib = AssetLibrary(library)
    bounds = local_bounds(f, BBOX)
    a = layout.generate(s, f, bounds, _flat, lib)
    b = layout.generate(s, f, bounds, _flat, lib)
    assert a.count() > 100 and len(a.rows) > 5
    assert np.array_equal(a.instances[0].xyz, b.instances[0].xyz)
    poly = polygon_to_local(f, FIELD)
    for r in a.rows:
        p = np.asarray(r['points'])
        assert layout.point_in_polygon(p[:, 0], p[:, 1], poly).all()
        assert (layout.distance_to_boundary(p[:, 0], p[:, 1], poly) >= 2 - 0.11).all()
        d = p[-1] - p[0]
        bearing = math.degrees(math.atan2(d[0], d[1])) % 180
        assert abs(bearing - 30) < 0.5
    xyz = a.instances[0].xyz
    assert layout.point_in_polygon(xyz[:, 0], xyz[:, 1], poly).all()
    s['seed'] = 8
    c = layout.generate(s, f, bounds, _flat, lib)
    assert not np.array_equal(a.instances[0].xyz[:50], c.instances[0].xyz[:50])


def test_layout_density_guide_and_zone_filters(tmp_path, library):
    from PIL import Image
    Image.fromarray(np.zeros((32, 32), np.uint8)).save(tmp_path / 'zero.png')
    s = spec_mod.normalize({'id': 'a', 'bbox': BBOX,
                            'fields': [{'polygon': FIELD, 'density_guide': 'zero.png'}],
                            'zones': [{'name': 'out', 'density_per_m2': 0.5, 'where': 'outside_fields', 'min_spacing_m': 0.5},
                                      {'name': 'corr', 'density_per_m2': 0.5, 'where': 'corridors'}]})
    f = LocalFrame.from_bbox(BBOX)
    lay = layout.generate(s, f, local_bounds(f, BBOX), _flat, AssetLibrary(library), spec_dir=tmp_path)
    assert lay.stats['field0']['plants'] == 0 and lay.stats['field0']['rows'] > 0
    poly = polygon_to_local(f, FIELD)
    out = np.concatenate([i.xyz for i in lay.instances if i.source == 'out'])
    assert len(out) > 100 and not layout.point_in_polygon(out[:, 0], out[:, 1], poly).any()
    d = np.hypot(*(out[:, None, :2] - out[None, :, :2]).transpose(2, 0, 1))
    assert d[~np.eye(len(out), dtype=bool)].min() >= 0.5 - 1e-9
    corr = np.concatenate([i.xyz for i in lay.instances if i.source == 'corr'])
    _, rs = lay.rowsets[0]
    assert (rs.distance(corr[:, 0], corr[:, 1]) > 0.25 * rs.spacing - 1e-9).all()


# ---------------------------------------------------------------- terrain / sources

def test_heightfield_matches_world_gen_loader(tmp_path):
    xs, ys = np.arange(11) * 0.5 - 2, np.arange(7) * 0.5 + 1
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    hf = HeightField(0.3 * X + 0.1 * Y, xs[0], ys[0], 0.5)
    hf.save_npz(tmp_path / 'h.npz')
    sample = world_gen.load_heightmap(str(tmp_path / 'h.npz'))
    for x, y in ((-2, 1), (0.5, 2.5), (3, 4)):
        assert sample(x, y) == pytest.approx(0.3 * x + 0.1 * y, abs=1e-5)
        assert float(hf(x, y)) == pytest.approx(0.3 * x + 0.1 * y, abs=1e-9)
    parts, _ = terrain_parts(hf, Surface(hf), (-2, 1, 3, 4), None, log=lambda *_: None)
    part = parts[0]
    assert np.allclose(part.vertices[:, 2], 0.3 * part.vertices[:, 0] + 0.1 * part.vertices[:, 1])
    assert part.uv.min() >= 0 and part.uv.max() <= 1
    n = np.cross(part.vertices[part.faces[:, 1]] - part.vertices[part.faces[:, 0]],
                 part.vertices[part.faces[:, 2]] - part.vertices[part.faces[:, 0]])
    assert (n[:, 2] > 0).all()                     # faces point up


def test_geotiff_read_and_resample(tmp_path):
    f = LocalFrame.from_bbox(BBOX)
    data = np.arange(20 * 30, dtype=np.float32).reshape(20, 30)
    ce, cn = utm32(f.lon0, f.lat0)
    write_geotiff(tmp_path / 'g.tif', data, 32632, (ce - 7.5, cn + 5.0), 0.5)
    r = read_geotiff(tmp_path / 'g.tif')
    assert r.epsg == 32632 and r.gt == (ce - 7.5, 0.5, cn + 5.0, -0.5)
    e, n = ce - 7.5 + 6.5 * 0.5, cn + 5.0 - 4.5 * 0.5      # centre of pixel (row 4, col 6) in UTM
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(32632, 4326, always_xy=True).transform(e, n)
    x, y = f.to_local(lon, lat)
    v = resample(r, f, np.array([x]), np.array([y]), order=1)
    assert float(v[0]) == pytest.approx(data[4, 6], abs=1e-3)


def test_topdown_meta_is_orthographic():
    meta = topdown_meta((-10, -5, 30, 15), 400, 200, 1.0)
    for x, y in ((-10, 15), (30, -5), (0, 0)):
        u, v = world_to_pixel(x, y, meta)
        assert u == pytest.approx((x + 10) * 10, abs=1e-6) and v == pytest.approx((15 - y) * 10, abs=1e-6)
        assert pixel_to_world(u, v, meta) == pytest.approx((x, y), abs=1e-6)


# ---------------------------------------------------------------- build / studio

def test_build_writes_a_usable_field(scenario):
    path, ws, frame = scenario
    spec = spec_mod.load(path)
    res = build(spec, path, ws, log=lambda *_: None)
    assert res['rows'] > 5 and res['instances'] > 100

    field = Field('gen_test', fields_dir=ws.fields_dir)
    assert field.generated and field.info['world'] == 'gen_test.sdf' and field.world_name == 'gen_test'
    world = ws.worlds_dir / 'gen_test.sdf'
    root = ET.parse(world).getroot()
    uris = [u.text for u in root.iter('uri')]
    assert uris == ['model://gen_test_terrain', 'model://gen_test_vegetation']
    for name in ('gen_test_terrain', 'gen_test_vegetation'):
        assert (field.model_dir / name / 'model.sdf').is_file()
    ter_sdf = ET.parse(field.model_dir / 'gen_test_terrain' / 'model.sdf').getroot()
    assert any(u.text.endswith('terrain.glb') for u in ter_sdf.iter('uri'))
    assert (field.model_dir / 'gen_test_terrain' / 'meshes' / 'terrain.glb').is_file()
    veg = ET.parse(field.model_dir / 'gen_test_vegetation' / 'model.sdf').getroot()
    assert all((field.model_dir / 'gen_test_vegetation' / 'meshes' / u.text.rsplit('/', 1)[1]).is_file()
               for u in veg.iter('uri'))
    assert field.has_ground_truth
    from PIL import Image
    import trimesh
    from farmsim_farm.palettes import STRUCT_BED, STRUCT_CORRIDOR, STRUCT_PALETTE, VEG_PALETTE, VEG_VEG, rgb_to_classid
    lm = trimesh.load(field.label_mesh, process=False)
    if isinstance(lm, trimesh.Scene):
        lm = list(lm.geometry.values())[0]
    assert lm.visual.uv is not None and len(lm.visual.uv) == len(lm.vertices)
    veg_ids = rgb_to_classid(np.asarray(Image.open(field.vegetation_raster).convert('RGB'))[:, :, ::-1], VEG_PALETTE)
    struct_ids = rgb_to_classid(np.asarray(Image.open(field.structure_raster).convert('RGB'))[:, :, ::-1], STRUCT_PALETTE)
    assert veg_ids.shape == struct_ids.shape
    assert (veg_ids == VEG_VEG).any() and (struct_ids == STRUCT_BED).any() and (struct_ids == STRUCT_CORRIDOR).any()
    assert (field.dir / 'vegetation_raster_georef.json').is_file()
    assert (field.dir / 'structure_raster_georef.json').is_file()
    cylinders = [c for c in veg.iter('collision') if c.find('geometry/cylinder') is not None]
    assert len(cylinders) == res['vegetation']['collisions'] > 0      # rock_large collides

    # heightmap follows the 0.05 m/m tilt of the source DEM (z relative to the region minimum)
    hm = world_gen.load_heightmap(str(field.heightmap))
    assert hm(10, 0) - hm(-10, 0) == pytest.approx(1.0, abs=0.05)

    rows = yaml.safe_load(field.rows_file.read_text())['rows']
    assert [r['id'] for r in rows] == list(range(len(rows)))
    georef = yaml.safe_load((field.dir / 'georef.json').read_text())
    assert georef['geo']['utm_epsg'] == 32632 and georef['geo']['bbox'] == BBOX
    assert LocalFrame.from_dict(georef['geo']).to_local(*BBOX[:2])[0] < 0

    # the existing session generator runs on a generated field unchanged
    args = world_gen.default_args(rows_file=str(field.rows_file), world_template=str(world),
                                  out_world_dir=str(ws.preview_dir / 'sessions'), session_name='s',
                                  seed=1, terrain_heightmap=str(field.heightmap))
    params = world_gen.generate(args)
    assert params['row_id'] in [r['id'] for r in rows]
    assert 0 <= params['spawn']['z'] < 5

    # refuses to overwrite a surveyed field
    (ws.fields_dir / 'surveyed').mkdir()
    (ws.fields_dir / 'surveyed' / 'rows.yaml').write_text('rows: []')
    with pytest.raises(FileExistsError):
        build(dict(spec, id='surveyed'), path, ws, log=lambda *_: None)


def test_preview_bundle(scenario):
    path, ws, _ = scenario
    spec = spec_mod.load(path)
    p = prepare(spec, path.parent, ws, log=lambda *_: None)
    assert p.info['dem'].startswith('file:') and p.info['imagery'].startswith('file:')
    b = preview(spec, path, ws, log=lambda *_: None, prepared=p)
    g = b['grid']
    assert len(g['heights']) == g['nx'] * g['ny']
    assert (ws.preview_dir / 'gen_test' / 'texture.jpg').is_file()
    assert 'wheat' in b['assets'] and len(b['rows']) == len(b['rows_local'])
    assert b['triangles'] > 0


def test_studio_api(scenario, tmp_path):
    pytest.importorskip('fastapi')
    from fastapi.testclient import TestClient
    from farmsim_farm.studio.server import create_app
    path, ws, _ = scenario
    scen_dir = path.parents[1] / 'scenarios'
    (scen_dir / 'gen_test').mkdir(parents=True)
    import shutil
    shutil.copytree(path.parent / 'sources', scen_dir / 'gen_test' / 'sources')
    shutil.copy(path, scen_dir / 'gen_test' / 'scenario.yaml')
    client = TestClient(create_app(scen_dir, ws))

    assert [s['id'] for s in client.get('/api/scenarios').json()] == ['gen_test']
    assert any(a['name'] == 'wheat' for a in client.get('/api/assets').json())
    r = client.post('/api/scenarios/new_one', json={'bbox': BBOX})
    assert r.status_code == 200 and r.json()['id'] == 'new_one'
    assert client.post('/api/scenarios/new_one', json={'bbox': BBOX}).status_code == 409
    bad = client.put('/api/scenarios/new_one', json={'bbox': [1, 1, 0, 0]})
    assert bad.status_code == 400 and 'bbox' in bad.json()['detail']

    import base64
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.full((8, 8), 255, np.uint8)).save(buf, 'PNG')
    g = client.put('/api/scenarios/gen_test/guides/f', json={
        'png_base64': 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode(),
        'bbox': BBOX,
    })
    assert g.json()['path'] == 'guides/f.png'
    gr = client.get('/api/scenarios/gen_test/guides/f.png')
    assert gr.status_code == 200 and 'X-Guide-Bbox' in gr.headers

    assert client.get('/api/robot').json()['track_width_m'] > 0
    assert client.post('/api/scenarios/new_one/duplicate', json={'new_id': 'new_copy'}).status_code == 200
    assert client.post('/api/scenarios/new_copy/rename', json={'new_id': 'new_renamed'}).status_code == 200
    assert client.delete('/api/scenarios/new_renamed').status_code == 200
    assert 'new_renamed' not in [s['id'] for s in client.get('/api/scenarios').json()]

    jid = client.post('/api/jobs', json={'action': 'preview', 'scenario': 'gen_test'}).json()['id']
    import time
    for _ in range(300):
        st = client.get(f'/api/jobs/{jid}').json()
        if st['status'] in ('done', 'error'):
            break
        time.sleep(0.1)
    assert st['status'] == 'done', st
    assert client.get(st['result']['texture'].split('?')[0]).status_code == 200


# ---------------------------------------------------------------- region, traced rows, profiles, pests

def test_crop_mix_replaces_default():
    s = spec_mod.normalize({'id': 'a', 'bbox': BBOX, 'fields': [{'polygon': FIELD, 'crop': {'potato': 1.0}}],
                            'zones': [{'assets': {'rock_small': 1.0}}]})
    assert s['fields'][0]['crop'] == {'potato': 1.0}
    assert s['zones'][0]['assets'] == {'rock_small': 1.0}


def test_rotated_region_clips_everything(library):
    from farmsim_farm.scenegen.geo import frame_for, region_local
    reg = {'center': [10.7606, 59.6623], 'size_m': [50, 30], 'rotation_deg': 30}
    s = spec_mod.normalize({'id': 'a', 'region': reg, 'fields': [{'polygon': FIELD, 'rows': {'headland_m': 0}}],
                            'zones': [{'density_per_m2': 0.2}]})
    assert s['bbox'][0] < 10.7606 < s['bbox'][2]
    f = frame_for(s)
    poly, bounds = region_local(s, f)
    edges = np.diff(np.vstack([poly, poly[:1]]), axis=0)
    assert np.linalg.norm(edges, axis=1) == pytest.approx([50, 30, 50, 30], abs=0.05)
    assert math.degrees(math.atan2(edges[0, 1], edges[0, 0])) == pytest.approx(30, abs=0.1)
    lay = layout.generate(s, f, bounds, _flat, AssetLibrary(library), region_poly=poly)
    for inst in lay.instances:
        assert layout.point_in_polygon(inst.xyz[:, 0], inst.xyz[:, 1], poly).all()
    for r in lay.rows:
        p = np.asarray(r['points'])
        assert (layout.point_in_polygon(p[:, 0], p[:, 1], poly) | (layout.distance_to_boundary(p[:, 0], p[:, 1], poly) < 0.15)).all()


def test_traced_rows_without_outline(library):
    lines = [[[10.76040, 59.66220 + k * 1e-5], [10.76060, 59.66221 + k * 1e-5], [10.76080, 59.66220 + k * 1e-5]]
             for k in range(5)]
    s = spec_mod.normalize({'id': 'a', 'bbox': BBOX, 'seed': 2,
                            'fields': [{'crop': {'maize': 1.0}, 'rows': {'mode': 'manual', 'lines': lines,
                                                                        'plant_spacing_m': [0.2, 0.3]}}]})
    f = LocalFrame.from_bbox(BBOX)
    lay = layout.generate(s, f, local_bounds(f, BBOX), _flat, AssetLibrary(library))
    assert len(lay.rows) == 5 and [len(r['points']) for r in lay.rows] == [3] * 5
    _, rs = lay.rowsets[0]
    xyz = lay.instances[0].xyz
    assert lay.instances[0].asset == 'maize' and len(xyz) > 100
    assert rs.distance(xyz[:, 0], xyz[:, 1]).max() < 0.15                    # plants sit on the traced lines
    assert rs.inside(xyz[:, 0], xyz[:, 1]).all()                             # hull outline covers them
    with pytest.raises(spec_mod.SpecError):
        spec_mod.normalize({'id': 'a', 'bbox': BBOX, 'fields': [{'rows': {'mode': 'generated'}}]})


def test_generated_rows_convert_to_lonlat():
    s = spec_mod.normalize({'id': 'a', 'bbox': BBOX, 'fields': [{'name': 'f', 'polygon': FIELD,
                                                                 'rows': {'spacing_m': 2.0, 'headland_m': 1}}]})
    f = LocalFrame.from_bbox(BBOX)
    lines = layout.generated_rows_lonlat(s, f, 'f')
    assert len(lines) > 5 and all(len(ln) == 2 for ln in lines)
    s['fields'][0]['rows'].update(mode='manual', lines=lines)
    s2 = spec_mod.normalize(s)
    a = layout.build_rowsets(s2, f)[0][1].lines
    assert len(a) == len(lines)


@pytest.mark.parametrize('kind', ['ridges', 'beds', 'furrows'])
def test_row_profile_shapes_the_surface(library, kind):
    from farmsim_farm.scenegen.surface import Surface
    s = spec_mod.normalize({'id': 'a', 'bbox': BBOX, 'fields': [{'polygon': FIELD, 'rows': {
        'bearing_deg': 90, 'spacing_m': 1.0, 'headland_m': 2}, 'profile': {
        'type': kind, 'height_m': 0.2, 'top_width_m': 0.2, 'noise_m': 0.0}}]})
    f = LocalFrame.from_bbox(BBOX)
    lay = layout.generate(s, f, local_bounds(f, BBOX), _flat, AssetLibrary(library))
    surf = lay.surface
    assert isinstance(surf, Surface) and len(surf.profiles) == 1
    line = np.asarray(lay.rows[len(lay.rows) // 2]['points'])
    mid = line.mean(0)
    on_row = float(surf(np.array([mid[0]]), np.array([mid[1]]))[0])
    between = float(surf(np.array([mid[0]]), np.array([mid[1] + 0.5]))[0])
    if kind == 'furrows':
        assert on_row == pytest.approx(0, abs=1e-6) and between == pytest.approx(-0.2, abs=0.01)
    else:
        assert on_row == pytest.approx(0.2, abs=0.01) and between < on_row - 0.15
    plants = lay.instances[0].xyz
    if kind != 'furrows':
        assert np.median(plants[:, 2]) > 0.15                                 # plants sit on the ridge tops
    outside = local_bounds(f, BBOX)[0] + 1
    assert float(surf(np.array([outside]), np.array([0.0]))[0]) == 0          # flat outside the field


def test_pests_damage_and_ground_truth(library):
    s = spec_mod.normalize({'id': 'a', 'bbox': BBOX, 'seed': 5,
                            'fields': [{'name': 'pot', 'polygon': FIELD, 'crop': {'potato': 1.0},
                                        'rows': {'spacing_m': 0.75, 'headland_m': 1}}],
                            'pests': [{'name': 'b', 'pest': 'potato_beetle', 'hotspots': 2, 'radius_m': [3, 4],
                                       'incidence': 0.9, 'background': 0.0, 'pests_per_plant': 3,
                                       'damage': {'defoliation': 0.6, 'discoloration': 0.5}}]})
    f = LocalFrame.from_bbox(BBOX)
    lib = AssetLibrary(library)
    lay = layout.generate(s, f, local_bounds(f, BBOX), _flat, lib)
    plants = lay.instances[0]
    st = lay.stats['b']
    assert st['hotspots'] == 2 and st['infested_plants'] > 10 and st['pests'] > 10
    inf = plants.severity > 0
    assert inf.sum() == st['infested_plants'] and set(plants.pest[inf]) == {'b'}
    # infestation is concentrated at the hotspots (background is 0)
    hs = np.array([[h['x'], h['y']] for h in lay.hotspots])
    d = np.min(np.linalg.norm(plants.xyz[inf, None, :2] - hs[None], axis=2), axis=1)
    assert np.percentile(d, 90) < 2.5 * 4
    assert set(plants.variant[inf]) <= {'b:1', 'b:2', 'b:3'}
    # damaged meshes lose leaves and turn yellow-brown
    healthy = sum(len(p.faces) for p in lib['potato'].parts())
    worst = lib['potato'].damaged_parts(lay.damage['b:3'])
    assert sum(len(p.faces) for p in worst) < 0.75 * healthy
    # pests sit on their host plant
    pests = next(i for i in lay.instances if i.asset == 'potato_beetle')
    host_xyz = plants.xyz[pests.host[:, 1]]
    assert (np.linalg.norm(pests.xyz[:, :2] - host_xyz[:, :2], axis=1) < 0.5).all()
    assert (pests.xyz[:, 2] >= host_xyz[:, 2]).all()


def test_build_with_region_profile_and_pests(scenario):
    path, ws, frame = scenario
    spec = spec_mod.load(path)
    spec['region'] = {'center': BBOX[:2], 'size_m': [60, 50], 'rotation_deg': 20}
    spec['region']['center'] = [(BBOX[0] + BBOX[2]) / 2, (BBOX[1] + BBOX[3]) / 2]
    spec['fields'][0]['crop'] = {'potato': 1.0}
    spec['fields'][0]['profile'] = {'type': 'ridges', 'height_m': 0.2, 'top_width_m': 0.2}
    spec['pests'] = [{'name': 'b', 'pest': 'potato_beetle', 'hotspots': 2, 'radius_m': [3, 5], 'pests_per_plant': 2}]
    spec = spec_mod.normalize(spec)
    res = build(spec, path, ws, log=lambda *_: None)
    assert len(res['terrain']['patches']) == 1 and res['pests']['pests'] > 0
    field = Field('gen_test', fields_dir=ws.fields_dir)
    import json
    pj = json.loads((field.dir / 'pests.json').read_text())
    assert len(pj['hotspots']) == 2 and 'lon' in pj['hotspots'][0]
    pn = np.load(field.dir / 'pests.npz')
    pl = np.load(field.dir / 'placements.npz')
    assert (pl['kind'][pn['index']] == 'pest').all()
    assert (pl['asset'][pn['host']] == 'potato').all() and (pl['severity'][pn['host']] > 0).all()
    hm = np.load(field.heightmap)
    assert float(hm['resolution']) < 0.5 and np.isnan(hm['heights']).any()     # fine (ridges) + NaN outside the rotated box
    sample = world_gen.load_heightmap(str(field.heightmap))
    row = np.asarray(yaml.safe_load(field.rows_file.read_text())['rows'][3]['points']).mean(0)
    half = spec['fields'][0]['rows']['spacing_m'] / 2                       # rows run east-west here
    assert sample(*row) - sample(row[0], row[1] + half) > 0.15                 # ridge top above the furrow


def test_variants_overrides_and_sweep(scenario, tmp_path):
    from farmsim_farm.scenegen.variants import apply_overrides, parse_cli_kv, run_sweep
    path, ws, _ = scenario
    base = spec_mod.load(path)
    out = apply_overrides(
        base, out_id='gen_maize', seed=9,
        presets=[parse_cli_kv('f=maize', parse_value=False)],
        sets=[parse_cli_kv('fields.f.rows.gap_prob=0.15'), parse_cli_kv('zones.stones.density_per_m2=0.05')],
    )
    assert out['id'] == 'gen_maize' and out['seed'] == 9
    assert out['fields'][0]['crop'] == {'maize': 1.0}
    assert out['fields'][0]['rows']['gap_prob'] == pytest.approx(0.15)
    assert out['zones'][0]['density_per_m2'] == pytest.approx(0.05)

    sweep_yaml = tmp_path / 'sweep.yaml'
    sweep_yaml.write_text(yaml.safe_dump({
        'base': str(path),
        'prefix': 'exp',
        'seeds': [1, 2],
        'auto_path': {'rows': 2, 'out_dir': str(tmp_path / 'paths')},
        'variants': [
            {'name': 'maize', 'preset': 'maize', 'gap_prob': 0.1},
            {'name': 'potato', 'preset': 'potato_ridges', 'ground': 'soil_wet'},
        ],
    }))

    dry = run_sweep(sweep_yaml, ws=ws, dry_run=True, log=lambda *_: None)
    assert dry['dry_run'] and [e['id'] for e in dry['entries']] == [
        'exp_maize_s1', 'exp_maize_s2', 'exp_potato_s1', 'exp_potato_s2',
    ]

    res = run_sweep(sweep_yaml, ws=ws, log=lambda *_: None)
    assert len(res['entries']) == 4
    assert (ws.preview_dir / 'exp_manifest.yaml').is_file()
    for e in res['entries']:
        f = Field(e['id'], fields_dir=ws.fields_dir)
        assert f.generated and f.has_ground_truth
        assert (ws.worlds_dir / f'{e["id"]}.sdf').is_file()
        assert 'path' in e and (tmp_path / 'paths' / f'{e["id"]}.yaml').is_file()


def test_shipped_realistic_assets_are_light_textured_and_credited():
    lib = AssetLibrary()
    names = [n for n, a in lib.assets.items() if 'license' in a.meta]
    assert len(names) == 33
    for n in names:
        a = lib[n]
        parts = a.parts()
        assert a.meta['source'] and a.kind in ('crop', 'weed', 'pest'), n
        assert all(p.uv is not None and p.material.texture is not None for p in parts), n
        assert sum(len(p.faces) for p in parts) <= {'pest': 600, 'crop': 900, 'weed': 5000}[a.kind], n
        v = np.concatenate([p.vertices for p in parts])
        size = np.ptp(v, axis=0).max()
        assert np.isfinite(v).all() and v[:, 2].min() > -0.05, n
        lo, hi = {'pest': (0.005, 0.08), 'crop': (0.15, 2.5), 'weed': (0.1, 0.9)}[a.kind]
        assert lo < size < hi, n
        if a.kind == 'crop':     # pests must be able to eat the leaves
            hurt = a.damaged_parts({'defoliation': 0.4, 'discoloration': 0.5})
            assert sum(len(p.faces) for p in hurt) < 0.9 * sum(len(p.faces) for p in parts), n
