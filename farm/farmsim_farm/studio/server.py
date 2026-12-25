"""
server.py -- Scenario Studio backend (FastAPI). Started by scenario_studio.py.

A thin HTTP layer over farmsim_farm.scenegen: it lists/saves scenario.yaml
files, stores density guides and uploaded GeoTIFFs next to them, and runs
fetch/preview/build as background jobs whose log the page polls. All the
logic lives in scenegen, so anything the UI does can be repeated from the
CLI with the saved scenario.yaml.
"""

import base64
import json
import re
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..fields import FARM_DIR
from ..scenegen import spec as spec_mod
from ..scenegen.assets import AssetLibrary
from ..scenegen.export import Workspace, build, prepare, preview
from ..scenegen.geo import frame_for, region_local
from ..scenegen.layout import generated_rows_lonlat
from ..scenegen.presets import PRESETS
from ..scenegen.sources import ATTRIBUTION

STATIC = Path(__file__).resolve().parent / 'static'
NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_\-]*$')


class JobRequest(BaseModel):
    action: str          # fetch | preview | build
    scenario: str
    seed: int | None = None


class GuideUpload(BaseModel):
    png_base64: str
    bbox: list[float] | None = None


class NewIdRequest(BaseModel):
    new_id: str


class Jobs:
    """One worker: builds are CPU/IO heavy and share the download cache."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(1)
        self.jobs = {}
        self.lock = threading.Lock()

    def submit(self, fn, label):
        jid = uuid.uuid4().hex[:10]
        job = {'id': jid, 'label': label, 'status': 'queued', 'log': [], 'result': None, 'error': None,
               'started': time.time(), 'cancelled': False}
        with self.lock:
            self.jobs[jid] = job
            for old in sorted(self.jobs.values(), key=lambda j: j['started'])[:-30]:
                self.jobs.pop(old['id'], None)

        def log(msg):
            job['log'].append(f'{time.strftime("%H:%M:%S")} {msg}')

        def run():
            if job['cancelled']:
                job['status'] = 'cancelled'
                return
            job['status'] = 'running'
            try:
                res = fn(log)
                if job['cancelled']:
                    job['status'] = 'cancelled'
                else:
                    job['result'] = res
                    job['status'] = 'done'
            except Exception as e:   # noqa: BLE001 -- reported to the page
                job['error'] = f'{type(e).__name__}: {e}'
                job['log'].append(traceback.format_exc(limit=3))
                job['status'] = 'error'
        self.pool.submit(run)
        return job

    def cancel(self, jid):
        job = self.jobs.get(jid)
        if job is None:
            return None
        if job['status'] in ('queued', 'running'):
            job['cancelled'] = True
            if job['status'] == 'queued':
                job['status'] = 'cancelled'
            job['log'].append(f'{time.strftime("%H:%M:%S")} cancellation requested')
        return job


def create_app(scenarios_dir, ws=None):
    scenarios_dir = Path(scenarios_dir)
    ws = ws or Workspace.default()
    jobs = Jobs()
    prepared = {}   # scenario id -> (key, Prepared): skip re-sampling when only the layout changed
    app = FastAPI(title='farmsim Scenario Studio')

    def spec_path(sid):
        if not NAME_RE.match(sid):
            raise HTTPException(400, f'bad scenario id {sid!r}')
        return scenarios_dir / sid / 'scenario.yaml'

    def load(sid):
        p = spec_path(sid)
        if not p.is_file():
            raise HTTPException(404, f'no scenario {sid}')
        try:
            return spec_mod.load(p)
        except spec_mod.SpecError as e:
            raise HTTPException(400, str(e)) from e

    def get_prepared(spec, log):
        key = json.dumps([spec['bbox'], spec.get('region'), spec['sources'], spec['terrain']['resolution_m'],
                          spec['terrain']['texture_px_per_m'], spec['terrain']['texture_max_px'],
                          spec['terrain']['z_exaggeration'], spec['limits']], sort_keys=True)
        hit = prepared.get(spec['id'])
        if hit and hit[0] == key:
            return hit[1]
        p = prepare(spec, spec_path(spec['id']).parent, ws, log)
        prepared[spec['id']] = (key, p)
        return p

    # ------------------------------------------------------------ assets

    @app.get('/api/assets')
    def assets():
        lib = AssetLibrary(ws.assets_dir)
        return [a.summary() for a in lib.assets.values()]

    @app.get('/api/assets/{name}/tile')
    def asset_tile(name: str):
        lib = AssetLibrary(ws.assets_dir)
        if name not in lib or lib[name].texture is None:
            raise HTTPException(404)
        return FileResponse(lib[name].texture)

    @app.get('/api/presets')
    def presets():
        return PRESETS

    @app.post('/api/rows/generate')
    def rows_generate(body: dict):
        """Rows a generated field would get (lon/lat lines), for 'convert to
        editable rows'. Body: the current (unsaved) spec + field name."""
        try:
            spec = spec_mod.normalize(body['spec'])
        except spec_mod.SpecError as e:
            raise HTTPException(400, str(e)) from e
        frame = frame_for(spec)
        region_poly, _ = region_local(spec, frame)
        try:
            return {'lines': generated_rows_lonlat(spec, frame, body['field'], region_poly)}
        except KeyError as e:
            raise HTTPException(404, f'no field {body["field"]}') from e

    @app.get('/api/sources')
    def sources():
        return {'dem': list(spec_mod.DEM_SOURCES), 'imagery': list(spec_mod.IMAGERY_SOURCES),
                'attribution': ATTRIBUTION}

    @app.get('/api/robot')
    def robot_info():
        """Active Thorvald variant dimensions (track width, wheel radius) so the
        studio can show wheel positions against the configured row spacing."""
        repo = FARM_DIR.parent
        info = {'variant': 'thorvald', 'track_width_m': 1.5, 'wheel_width_m': 0.16, 'length_m': 1.5}
        try:
            rcfg = yaml.safe_load((repo / 'cfg' / 'robot.yaml').read_text()) or {}
            variant = (rcfg.get('robot') or {}).get('variant')
            if variant:
                info['variant'] = variant
                vpath = repo / 'robots' / 'thorvald_model' / 'config' / variant / f'{variant}.yaml'
                if vpath.is_file():
                    vcfg = yaml.safe_load(vpath.read_text()) or {}
                    drives = (vcfg.get('motor_drives') or {}).values()
                    ys = [abs(float(d['y'])) for d in drives if 'y' in d]
                    xs = [float(d['x']) for d in drives if 'x' in d]
                    casters = (vcfg.get('casters') or {}).values()
                    xs += [float(c['x']) for c in casters if 'x' in c]
                    if ys:
                        info['track_width_m'] = round(2.0 * max(ys), 3)
                    if xs:
                        info['length_m'] = round(max(xs) - min(xs) + 0.5, 3)
        except Exception:  # noqa: BLE001 -- informational only
            pass
        return info

    # ------------------------------------------------------------ scenarios

    @app.get('/api/scenarios')
    def list_scenarios():
        out = []
        for p in sorted(scenarios_dir.glob('*/scenario.yaml')):
            try:
                raw = yaml.safe_load(p.read_text()) or {}
            except yaml.YAMLError:
                raw = {}
            built = (Path(ws.fields_dir) / p.parent.name / 'field.yaml').is_file()
            out.append({'id': p.parent.name, 'bbox': raw.get('bbox'), 'built': built,
                        'modified': p.stat().st_mtime})
        return out

    @app.get('/api/scenarios/{sid}')
    def get_scenario(sid: str):
        return load(sid)

    @app.put('/api/scenarios/{sid}')
    def put_scenario(sid: str, body: dict):
        body = dict(body, id=sid)
        try:
            spec = spec_mod.normalize(body)
        except spec_mod.SpecError as e:
            raise HTTPException(400, str(e)) from e
        spec_mod.save(spec, spec_path(sid))
        return spec

    @app.post('/api/scenarios/{sid}')
    def new_scenario(sid: str, body: dict):
        p = spec_path(sid)
        if p.exists():
            raise HTTPException(409, f'scenario {sid} already exists')
        if (Path(ws.fields_dir) / sid).exists() and not (Path(ws.fields_dir) / sid / 'field.yaml').exists():
            raise HTTPException(409, f'{sid} is the name of a surveyed field; pick another id')
        try:
            spec = spec_mod.normalize(dict(body, id=sid))
        except spec_mod.SpecError as e:
            raise HTTPException(400, str(e)) from e
        spec_mod.save(spec, p)
        return spec

    def _check_new_id(new_id: str):
        p = spec_path(new_id)
        if p.exists():
            raise HTTPException(409, f'scenario {new_id} already exists')
        if (Path(ws.fields_dir) / new_id).exists() and not (Path(ws.fields_dir) / new_id / 'field.yaml').exists():
            raise HTTPException(409, f'{new_id} is the name of a surveyed field; pick another id')
        return p

    @app.post('/api/scenarios/{sid}/duplicate')
    def duplicate_scenario(sid: str, body: NewIdRequest):
        src = spec_path(sid)
        if not src.is_file():
            raise HTTPException(404, f'no scenario {sid}')
        dst = _check_new_id(body.new_id)
        shutil.copytree(src.parent, dst.parent)
        spec = spec_mod.load(dst)
        spec['id'] = body.new_id
        spec_mod.save(spec, dst)
        return spec

    @app.post('/api/scenarios/{sid}/rename')
    def rename_scenario(sid: str, body: NewIdRequest):
        src = spec_path(sid)
        if not src.is_file():
            raise HTTPException(404, f'no scenario {sid}')
        dst = _check_new_id(body.new_id)
        shutil.move(str(src.parent), str(dst.parent))
        prepared.pop(sid, None)
        spec = spec_mod.load(dst)
        spec['id'] = body.new_id
        spec_mod.save(spec, dst)
        return spec

    @app.delete('/api/scenarios/{sid}')
    def delete_scenario(sid: str, delete_built: bool = False):
        p = spec_path(sid)
        if not p.is_file():
            raise HTTPException(404, f'no scenario {sid}')
        shutil.rmtree(p.parent)
        prepared.pop(sid, None)
        prev = Path(ws.preview_dir) / sid
        if prev.is_dir():
            shutil.rmtree(prev, ignore_errors=True)
        if delete_built:
            fdir = Path(ws.fields_dir) / sid
            fy = fdir / 'field.yaml'
            if fy.is_file() and (yaml.safe_load(fy.read_text()) or {}).get('source') == 'scenegen':
                shutil.rmtree(fdir, ignore_errors=True)
                w = Path(ws.worlds_dir) / f'{sid}.sdf'
                if w.is_file():
                    w.unlink()
        return {'deleted': sid}

    @app.put('/api/scenarios/{sid}/guides/{name}')
    def put_guide(sid: str, name: str, body: GuideUpload):
        if not NAME_RE.match(name):
            raise HTTPException(400, 'bad guide name')
        data = body.png_base64.split(',', 1)[-1]
        raw = base64.b64decode(data)
        if raw[:8] != b'\x89PNG\r\n\x1a\n':
            raise HTTPException(400, 'guide must be a PNG')
        d = spec_path(sid).parent / 'guides'
        d.mkdir(parents=True, exist_ok=True)
        (d / f'{name}.png').write_bytes(raw)
        if body.bbox and len(body.bbox) == 4:
            (d / f'{name}.json').write_text(json.dumps({'bbox': [float(v) for v in body.bbox]}))
        return {'path': f'guides/{name}.png'}

    @app.get('/api/scenarios/{sid}/guides/{name}.png')
    def get_guide(sid: str, name: str):
        p = spec_path(sid).parent / 'guides' / f'{name}.png'
        if not NAME_RE.match(name) or not p.is_file():
            raise HTTPException(404)
        headers = {'Cache-Control': 'no-store'}
        meta = p.with_suffix('.json')
        if meta.is_file():
            try:
                bb = json.loads(meta.read_text()).get('bbox')
                if bb and len(bb) == 4:
                    headers['X-Guide-Bbox'] = json.dumps(bb)
            except (ValueError, OSError):
                pass
        return FileResponse(p, headers=headers)

    @app.post('/api/scenarios/{sid}/upload')
    async def upload(sid: str, file: UploadFile = File(...)):
        fname = Path(file.filename or 'upload.tif').name
        if not re.match(r'^[\w.\-]+\.(tif|tiff)$', fname, re.I):
            raise HTTPException(400, 'upload a GeoTIFF (.tif/.tiff)')
        d = spec_path(sid).parent / 'sources'
        d.mkdir(parents=True, exist_ok=True)
        dst = d / fname
        with open(dst, 'wb') as f:
            while chunk := await file.read(1 << 22):
                f.write(chunk)
        return {'source': f'file:sources/{fname}', 'bytes': dst.stat().st_size}

    # ------------------------------------------------------------ jobs

    @app.post('/api/jobs')
    def start_job(req: JobRequest):
        spec = load(req.scenario)
        if req.seed is not None:
            spec['seed'] = req.seed
        path = spec_path(req.scenario)
        if req.action == 'fetch':
            def fn(log):
                p = get_prepared(spec, log)
                return {'info': {k: v for k, v in p.info.items() if isinstance(v, (str, int, float))}}
        elif req.action == 'preview':
            def fn(log):
                p = get_prepared(spec, log)
                return preview(spec, path, ws, log, prepared=p)
        elif req.action == 'build':
            def fn(log):
                p = get_prepared(spec, log)
                res = build(spec, path, ws, log, prepared=p)
                res['commands'] = [
                    f'ros2 launch farmsim_farm farm_sim.launch.py field:={spec["id"]} headless:=false',
                    f'python select_path.py --field {spec["id"]} --list-rows',
                    f'python -m farmsim_farm.scenegen build {_rel(path)} --seed {spec["seed"]}',
                ]
                return res
        else:
            raise HTTPException(400, f'unknown action {req.action}')
        job = jobs.submit(fn, f'{req.action} {req.scenario}')
        return {'id': job['id']}

    @app.get('/api/jobs/{jid}')
    def get_job(jid: str, since: int = 0):
        job = jobs.jobs.get(jid)
        if job is None:
            raise HTTPException(404)
        return JSONResponse({**{k: v for k, v in job.items() if k != 'log'}, 'log': job['log'][since:],
                             'log_len': len(job['log'])})

    @app.post('/api/jobs/{jid}/cancel')
    def cancel_job(jid: str):
        job = jobs.cancel(jid)
        if job is None:
            raise HTTPException(404)
        return {'id': jid, 'status': job['status']}

    @app.get('/api/fields')
    def fields():
        out = []
        for d in sorted(Path(ws.fields_dir).iterdir()):
            fy = d / 'field.yaml'
            info = yaml.safe_load(fy.read_text()) if fy.is_file() else {}
            out.append({'id': d.name, 'generated': info.get('source') == 'scenegen', 'built': info.get('built')})
        return out

    Path(ws.preview_dir).mkdir(parents=True, exist_ok=True)
    app.mount('/preview', StaticFiles(directory=str(ws.preview_dir)), name='preview')
    app.mount('/', StaticFiles(directory=str(STATIC), html=True), name='static')
    return app


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(FARM_DIR.parent.resolve()))
    except ValueError:
        return str(p)

