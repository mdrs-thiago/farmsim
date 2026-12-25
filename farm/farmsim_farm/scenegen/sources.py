"""
sources.py -- elevation and imagery for a region, on the field's local grid.

Every source ends as a north-up raster in some CRS (`SrcRaster`), which
`resample` samples at local (x, y) points through pyproj, so mixing a UTM33
DTM, a Web-Mercator imagery mosaic and your own ODM GeoTIFF needs no GDAL.

Elevation (sources.dem):
    kartverket_dtm   Kartverket national terrain model, 1 m (or better), Norway only. Open data (CC BY 4.0).
    kartverket_dom   Kartverket surface model (includes trees/buildings), Norway only.
    terrarium        AWS Terrain Tiles (Mapzen terrarium), global, ~30 m (less in places). Open, no key.
    flat             z = 0 everywhere.
    file:<tif>       Your GeoTIFF DEM/DSM (e.g. ODM dsm.tif / dtm.tif), any projected CRS.
    auto             kartverket_dtm inside Norway, terrarium elsewhere.

Imagery (sources.imagery):
    nib              Norge i bilder orthophoto WMS. Needs an authorised network (Norge digitalt
                     members, e.g. NMBU) or a ticket in $NIB_TOKEN; falls back to esri under auto.
    esri             Esri World Imagery tiles, global, ~0.3-1 m. Attribution required; check Esri's
                     terms of use before redistributing generated textures.
    s2cloudless      EOX Sentinel-2 cloudless mosaic, global, 10 m. CC BY-NC-SA 4.0.
    none             plain soil colour (use terrain.base_ground to texture it).
    file:<tif>       Your orthophoto GeoTIFF (e.g. ODM odm_orthophoto.tif), any region.
    auto             nib inside Norway (if authorised), else esri.

Downloads are cached in outputs/geocache/ keyed by the request, so rebuilding
a scenario (new seed, new rows) does not hit the network again.
"""

import hashlib
import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

USER_AGENT = 'farmsim-scenegen/0.1 (research simulator)'
MERC_HALF = 20037508.342789244

ATTRIBUTION = {
    'kartverket_dtm': '© Kartverket (CC BY 4.0)',
    'kartverket_dom': '© Kartverket (CC BY 4.0)',
    'terrarium': 'AWS Terrain Tiles (Mapzen, USGS, JAXA, Copernicus, ...)',
    'nib': '© Norge i bilder / Kartverket',
    'esri': 'Esri World Imagery (Esri, Maxar, Earthstar Geographics, GIS User Community)',
    's2cloudless': 'Sentinel-2 cloudless by EOX IT Services GmbH (contains modified Copernicus data) CC BY-NC-SA 4.0',
    'flat': '',
    'none': '',
}

KARTVERKET_WCS = {
    'kartverket_dtm': ('https://wcs.geonorge.no/skwms1/wcs.hoyde-dtm-nhm-25833', 'nhm_dtm_topo_25833'),
    'kartverket_dom': ('https://wcs.geonorge.no/skwms1/wcs.hoyde-dom-nhm-25833', 'nhm_dom_topo_25833'),
}
NIB_WMS = 'https://wms.geonorge.no/skwms1/wms.nib'
XYZ = {
    # url template, max zoom, tile format
    'terrarium': ('https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png', 15),
    'esri': ('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', 19),
    's2cloudless': ('https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg', 15),
}
MAX_TILES = 2500
MAX_REQUEST_PX = 2000

# generous lon/lat box around mainland Norway (Kartverket answers nodata outside it)
NORWAY_BOX = (4.0, 57.8, 31.5, 71.5)


class SourceError(RuntimeError):
    pass


@dataclass
class SrcRaster:
    """North-up raster: pixel (row r, col c) covers x in [ox + c*sx, ox + (c+1)*sx],
    y in [oy + r*sy, oy + (r+1)*sy] (sy < 0) of CRS `epsg`."""
    data: np.ndarray
    epsg: int
    gt: tuple   # (ox, sx, oy, sy)
    nodata: float = None


def in_norway(bbox):
    lon_min, lat_min, lon_max, lat_max = bbox
    b = NORWAY_BOX
    return lon_min >= b[0] and lon_max <= b[2] and lat_min >= b[1] and lat_max <= b[3]


# ---------------------------------------------------------------- cache / http

class Cache:
    def __init__(self, root):
        self.root = Path(root)

    def _path(self, key):
        h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
        return self.root / f'{key.get("kind", "x")}_{h}.npz'

    def get(self, key):
        p = self._path(key)
        if not p.is_file():
            return None
        d = np.load(p, allow_pickle=False)
        nodata = float(d['nodata']) if 'nodata' in d and not np.isnan(d['nodata']) else None
        return SrcRaster(d['data'], int(d['epsg']), tuple(float(v) for v in d['gt']), nodata)

    def put(self, key, r):
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, data=r.data, epsg=r.epsg, gt=np.array(r.gt),
                            nodata=np.nan if r.nodata is None else r.nodata)
        os.replace(tmp, p)
        return r


def _http_get(url, params=None, timeout=60):
    import requests
    try:
        resp = requests.get(url, params=params, timeout=timeout, headers={'User-Agent': USER_AGENT})
    except requests.RequestException as e:
        raise SourceError(f'{url}: {e}') from e
    return resp


# ---------------------------------------------------------------- GeoTIFF

def _geotiff_georef(tif, page):
    meta = tif.geotiff_metadata or {}
    if 'ModelPixelScale' not in meta or 'ModelTiepoint' not in meta:
        raise SourceError('GeoTIFF has no ModelPixelScale/ModelTiepoint (rotated or unreferenced rasters are not supported)')
    sx, sy = float(meta['ModelPixelScale'][0]), float(meta['ModelPixelScale'][1])
    tp = meta['ModelTiepoint']
    i, j, x, y = float(tp[0]), float(tp[1]), float(tp[3]), float(tp[4])
    ox, oy = x - i * sx, y + j * sy
    if int(meta.get('GTRasterTypeGeoKey', 1)) == 2:   # PixelIsPoint: tiepoint is a pixel centre
        ox, oy = ox - sx / 2, oy + sy / 2
    epsg = meta.get('ProjectedCSTypeGeoKey') or meta.get('GeographicTypeGeoKey')
    epsg = int(epsg) if epsg is not None else None
    if epsg in (None, 32767):
        raise SourceError('GeoTIFF CRS is user-defined; re-export it with an EPSG code (e.g. gdalwarp -t_srs EPSG:32632)')
    if epsg == 4258:   # ETRS89 geographic ~ WGS84 for our purposes
        epsg = 4326
    nodata = None
    tag = page.tags.get(42113)   # GDAL_NODATA
    if tag is not None:
        try:
            nodata = float(str(tag.value).strip('\x00 '))
        except ValueError:
            nodata = None
    return epsg, (ox, sx, oy, -sy), nodata


def read_geotiff(src, target_res=None):
    """GeoTIFF (path or bytes) -> SrcRaster. With `target_res` (CRS units),
    reads the coarsest internal overview that is still at least that fine,
    so a multi-GB ODM orthophoto previews quickly."""
    import tifffile
    f = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src)
    with tifffile.TiffFile(f) as tif:
        page = tif.pages[0]
        epsg, (ox, sx, oy, sy), nodata = _geotiff_georef(tif, page)
        series = tif.series[0]
        levels = list(getattr(series, 'levels', None) or [series])
        level, factor = levels[0], 1.0
        if target_res and len(levels) > 1:
            full_w = levels[0].shape[-2] if levels[0].shape[-1] <= 4 and len(levels[0].shape) == 3 else levels[0].shape[-1]
            for lv in levels[1:]:
                w = lv.shape[-2] if lv.shape[-1] <= 4 and len(lv.shape) == 3 else lv.shape[-1]
                f_ = full_w / w
                if abs(sx) * f_ <= target_res:
                    level, factor = lv, f_
        data = level.asarray()
    if data.ndim == 3 and data.shape[0] <= 4 and data.shape[-1] > 4:   # planar (C, H, W)
        data = np.moveaxis(data, 0, -1)
    return SrcRaster(data, epsg, (ox, sx * factor, oy, sy * factor), nodata)


# ---------------------------------------------------------------- resampling

def resample(src, frame, xs, ys, order=1, fill=np.nan):
    """Sample `src` at local points (xs, ys) (any matching shapes). Returns
    float array of shape xs.shape (+ channels)."""
    from scipy.ndimage import map_coordinates
    a, b = frame.to_crs(src.epsg, xs.ravel(), ys.ravel())
    ox, sx, oy, sy = src.gt
    col = (a - ox) / sx - 0.5
    row = (b - oy) / sy - 0.5
    data = src.data.astype(np.float32)
    if src.nodata is not None:
        data = np.where(data == src.nodata, np.nan, data)
    chans = [data] if data.ndim == 2 else [data[..., c] for c in range(data.shape[-1])]
    out = []
    for ch in chans:
        valid = np.isfinite(ch)
        if valid.all():
            v = map_coordinates(ch, [row, col], order=order, mode='constant', cval=np.nan)
        else:
            # interpolate a hole-free copy, then re-mask samples that touch holes
            filled = np.where(valid, ch, np.nanmean(ch) if valid.any() else 0.0)
            v = map_coordinates(filled, [row, col], order=order, mode='constant', cval=np.nan)
            near_hole = map_coordinates((~valid).astype(np.float32), [row, col], order=1,
                                        mode='constant', cval=1.0) > 0.5
            v[near_hole] = np.nan
        out.append(v.reshape(xs.shape))
    res = out[0] if len(out) == 1 else np.stack(out, axis=-1)
    if not np.isnan(fill):
        res = np.where(np.isnan(res), fill, res)
    return res


def fill_nan_nearest(a):
    """Replace NaNs by the nearest valid value (DEM holes, edges of a file source)."""
    from scipy.ndimage import distance_transform_edt
    mask = np.isnan(a)
    if not mask.any():
        return a
    if mask.all():
        return np.zeros_like(a)
    idx = distance_transform_edt(mask, return_distances=False, return_indices=True)
    return a[tuple(idx)]


# ---------------------------------------------------------------- XYZ tiles

def _lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def pick_zoom(lat, res_m, max_zoom):
    z = math.log2(156543.03392 * math.cos(math.radians(lat)) / max(res_m, 1e-3))
    return int(min(max_zoom, max(1, math.ceil(z))))


def _placeholder(img):
    """Esri answers 'Map data not yet available' grey tiles where it has no
    imagery at that zoom."""
    return img is not None and (np.abs(img[::4, ::4].astype(int) - 204).max(-1) <= 2).mean() > 0.8


def xyz_mosaic(name, bbox, res_m, decode=None, log=print, zoom=None):
    """Stitch the XYZ tiles of source `name` covering the lon/lat bbox. If
    most imagery tiles are 'no data' placeholders, retries one zoom lower."""
    url, max_zoom = XYZ[name]
    lat_c = (bbox[1] + bbox[3]) / 2
    z = zoom or pick_zoom(lat_c, res_m, max_zoom)
    while True:
        x0, y0 = _lonlat_to_tile(bbox[0], bbox[3], z)
        x1, y1 = _lonlat_to_tile(bbox[2], bbox[1], z)
        tx0, ty0, tx1, ty1 = int(x0), int(y0), int(x1), int(y1)
        n_tiles = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
        if n_tiles <= MAX_TILES or z <= 1:
            break
        z -= 1
    log(f'{name}: zoom {z}, {n_tiles} tiles')

    def fetch(txy):
        from PIL import Image
        tx, ty = txy
        r = _http_get(url.format(z=z, x=tx, y=ty), timeout=30)
        if r.status_code == 404:
            return txy, None
        if r.status_code != 200:
            raise SourceError(f'{name}: tile {z}/{tx}/{ty} HTTP {r.status_code}')
        img = Image.open(io.BytesIO(r.content)).convert('RGB')
        return txy, np.asarray(img)

    tiles = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
    missing = np.zeros(mosaic.shape[:2], bool)
    n_placeholder = 0
    with ThreadPoolExecutor(8) as ex:
        for (tx, ty), img in ex.map(fetch, tiles):
            r0, c0 = (ty - ty0) * 256, (tx - tx0) * 256
            if decode is None and _placeholder(img):
                n_placeholder += 1
                img = None
            if img is None:
                missing[r0:r0 + 256, c0:c0 + 256] = True
            else:
                mosaic[r0:r0 + 256, c0:c0 + 256] = img[:256, :256]
    if decode is None and n_placeholder > 0.2 * len(tiles) and z > 10:
        log(f'{name}: no imagery at zoom {z} here, trying {z - 1}')
        return xyz_mosaic(name, bbox, res_m, decode, log, zoom=z - 1)
    tile_m = 2 * MERC_HALF / 2 ** z
    px = tile_m / 256
    gt = (-MERC_HALF + tx0 * tile_m, px, MERC_HALF - ty0 * tile_m, -px)
    if decode is not None:
        data = decode(mosaic)
        data[missing] = np.nan
        return SrcRaster(data, 3857, gt)
    if missing.any():
        data = mosaic.astype(np.float32)
        data[missing] = np.nan
        return SrcRaster(data, 3857, gt)
    return SrcRaster(mosaic, 3857, gt)


def decode_terrarium(rgb):
    rgb = rgb.astype(np.float32)
    return rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0


# ---------------------------------------------------------------- OGC services

def _chunks(bounds, res, max_px=MAX_REQUEST_PX):
    xmin, ymin, xmax, ymax = bounds
    w = max(1, int(math.ceil((xmax - xmin) / res)))
    h = max(1, int(math.ceil((ymax - ymin) / res)))
    for r0 in range(0, h, max_px):
        for c0 in range(0, w, max_px):
            cw, ch = min(max_px, w - c0), min(max_px, h - r0)
            yield (r0, c0, ch, cw), (xmin + c0 * res, ymax - (r0 + ch) * res, xmin + (c0 + cw) * res, ymax - r0 * res)


def _mosaic_requests(bounds, res, channels, dtype, fetch_one):
    xmin, ymin, xmax, ymax = bounds
    w = max(1, int(math.ceil((xmax - xmin) / res)))
    h = max(1, int(math.ceil((ymax - ymin) / res)))
    shape = (h, w) if channels == 1 else (h, w, channels)
    out = np.full(shape, np.nan if np.issubdtype(dtype, np.floating) else 0, dtype)
    for (r0, c0, ch, cw), b in _chunks(bounds, res):
        out[r0:r0 + ch, c0:c0 + cw] = fetch_one(b, cw, ch)
    return out, (xmin, res, ymax, -res)


def kartverket_dem(kind, frame, bounds, res, log=print):
    url, coverage = KARTVERKET_WCS[kind]
    res = max(res, 0.25)
    b = frame.bounds_in(25833, bounds, pad=3 * res)

    def one(bb, w, h):
        r = _http_get(url, params={
            'SERVICE': 'WCS', 'VERSION': '1.0.0', 'REQUEST': 'GetCoverage', 'COVERAGE': coverage,
            'CRS': 'EPSG:25833', 'BBOX': ','.join(f'{v:.3f}' for v in bb),
            'WIDTH': w, 'HEIGHT': h, 'FORMAT': 'GeoTIFF'}, timeout=120)
        if r.status_code != 200 or not r.content[:4] in (b'II*\x00', b'MM\x00*'):
            raise SourceError(f'{kind}: WCS answered {r.status_code} {r.content[:200]!r}')
        t = read_geotiff(r.content)
        a = t.data.astype(np.float32)
        if t.nodata is not None:
            a[a == t.nodata] = np.nan
        a[a < -1000] = np.nan
        return a[:h, :w]

    log(f'{kind}: WCS {coverage} at {res} m')
    data, gt = _mosaic_requests(b, res, 1, np.float32, one)
    if not np.isfinite(data).any():
        raise SourceError(f'{kind}: no data here (outside Norway?)')
    return SrcRaster(data, 25833, gt)


def nib_imagery(frame, bounds, res, log=print):
    from PIL import Image
    res = max(res, 0.1)
    b = frame.bounds_in(25833, bounds, pad=3 * res)
    token = os.environ.get('NIB_TOKEN')

    def one(bb, w, h):
        params = {'SERVICE': 'WMS', 'VERSION': '1.3.0', 'REQUEST': 'GetMap', 'LAYERS': 'ortofoto',
                  'STYLES': '', 'CRS': 'EPSG:25833', 'BBOX': ','.join(f'{v:.3f}' for v in bb),
                  'WIDTH': w, 'HEIGHT': h, 'FORMAT': 'image/jpeg'}
        if token:
            params['ticket'] = token
        r = _http_get(NIB_WMS, params=params, timeout=120)
        if r.status_code != 200 or not r.headers.get('content-type', '').startswith('image/'):
            msg = r.content[:400].decode('latin-1', 'replace')
            raise SourceError('nib: Norge i bilder refused the request (needs an authorised network or '
                              f'$NIB_TOKEN): {" ".join(msg.split())[:200]}')
        return np.asarray(Image.open(io.BytesIO(r.content)).convert('RGB'))[:h, :w]

    log(f'nib: WMS ortofoto at {res} m')
    data, gt = _mosaic_requests(b, res, 3, np.uint8, one)
    return SrcRaster(data, 25833, gt)


# ---------------------------------------------------------------- public API

def local_grid(bounds, res):
    """Node coordinates of the heightmap grid: x[i], y[j] from the minimum corner."""
    xmin, ymin, xmax, ymax = bounds
    nx = int(math.floor((xmax - xmin) / res)) + 1
    ny = int(math.floor((ymax - ymin) / res)) + 1
    return xmin + np.arange(nx) * res, ymin + np.arange(ny) * res


def _file_src(spec_dir, src):
    from .spec import resolve
    p = resolve(spec_dir, src[len('file:'):])
    if not p.is_file():
        raise SourceError(f'{src}: no such file {p}')
    return p


def fetch_dem(spec, frame, bounds, cache, spec_dir='.', log=print):
    """Heights on the local grid, indexed [i_x, j_y] like terrain_heightmap.npz.
    Returns (heights, xs, ys, info)."""
    res = float(spec['terrain']['resolution_m'])
    xs, ys = local_grid(bounds, res)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    choice = spec['sources']['dem']
    order = []
    if choice == 'auto':
        order = ['kartverket_dtm', 'terrarium'] if in_norway(spec['bbox']) else ['terrarium']
    else:
        order = [choice]

    errors = []
    for name in order:
        try:
            if name == 'flat':
                return np.zeros_like(X), xs, ys, {'dem': 'flat', 'attribution': ''}
            key = {'kind': 'dem', 'src': name, 'bbox': spec['bbox'], 'res': res}
            if name.startswith('file:'):
                p = _file_src(spec_dir, name)
                key.update(mtime=p.stat().st_mtime, size=p.stat().st_size)
            raster = cache.get(key)
            if raster is None:
                if name in KARTVERKET_WCS:
                    raster = kartverket_dem(name, frame, bounds, res, log)
                elif name == 'terrarium':
                    raster = xyz_mosaic('terrarium', _pad_bbox(spec['bbox']), res, decode_terrarium, log)
                elif name.startswith('file:'):
                    raster = read_geotiff(p, target_res=res / 2)
                    if raster.data.ndim == 3:
                        raster.data = raster.data[..., 0]
                cache.put(key, raster)
            h = resample(raster, frame, X, Y, order=1)
            if not np.isfinite(h).any():
                raise SourceError(f'{name}: the raster does not cover this bbox')
            cover = float(np.isfinite(h).mean())
            if cover < 0.999:
                log(f'{name}: {100 * (1 - cover):.1f}% of the area has no data; filled from the nearest valid height')
            return fill_nan_nearest(h), xs, ys, {'dem': name, 'attribution': ATTRIBUTION.get(name, name),
                                                 'coverage': cover}
        except SourceError as e:
            log(f'DEM source {name} failed: {e}')
            errors.append(str(e))
    raise SourceError('no elevation source worked: ' + ' | '.join(errors))


def texture_size(bounds, spec):
    xmin, ymin, xmax, ymax = bounds
    t = spec['terrain']
    ppm = float(t['texture_px_per_m'])
    w_m, h_m = xmax - xmin, ymax - ymin
    ppm = min(ppm, t['texture_max_px'] / max(w_m, h_m))
    return max(2, int(round(w_m * ppm))), max(2, int(round(h_m * ppm))), ppm


def fetch_imagery(spec, frame, bounds, cache, spec_dir='.', log=print):
    """North-up RGB uint8 image exactly covering `bounds` (pixel centres
    inset half a pixel). Returns (rgb, info)."""
    w, h, ppm = texture_size(bounds, spec)
    xmin, ymin, xmax, ymax = bounds
    px = (xmax - xmin) / w
    py = (ymax - ymin) / h
    gx = xmin + (np.arange(w) + 0.5) * px
    gy = ymax - (np.arange(h) + 0.5) * py
    X, Y = np.meshgrid(gx, gy)   # row = north -> south
    choice = spec['sources']['imagery']
    if choice == 'auto':
        order = ['nib', 'esri'] if in_norway(spec['bbox']) else ['esri']
    else:
        order = [choice]
    errors = []
    res = 1.0 / ppm
    for name in order:
        try:
            if name == 'none':
                img = np.empty((h, w, 3), np.uint8)
                img[:] = (112, 92, 70)
                return img, {'imagery': 'none', 'attribution': ''}
            key = {'kind': 'img', 'src': name, 'bbox': spec['bbox'], 'res': round(res, 4)}
            if name.startswith('file:'):
                p = _file_src(spec_dir, name)
                key.update(mtime=p.stat().st_mtime, size=p.stat().st_size)
            raster = cache.get(key)
            if raster is None:
                if name == 'nib':
                    raster = nib_imagery(frame, bounds, res, log)
                elif name in XYZ:
                    raster = xyz_mosaic(name, _pad_bbox(spec['bbox']), res, None, log)
                elif name.startswith('file:'):
                    raster = read_geotiff(p, target_res=res / 2)
                cache.put(key, raster)
            data = raster.data
            if data.ndim == 2:
                data = np.repeat(data[..., None], 3, axis=-1)
            alpha = None
            if data.shape[-1] == 4:
                alpha = data[..., 3]
            data = data[..., :3]
            if data.dtype == np.uint16:
                data = (data / 256).astype(np.uint8)
            if alpha is not None:
                data = data.astype(np.float32)
                data[alpha == 0] = np.nan
            rgb = resample(SrcRaster(data, raster.epsg, raster.gt, raster.nodata), frame, X, Y, order=1)
            cover = float(np.isfinite(rgb[..., 0]).mean())
            if cover == 0:
                raise SourceError(f'{name}: the image does not cover this bbox')
            if cover < 0.999:
                log(f'{name}: {100 * (1 - cover):.1f}% of the area has no imagery; filled with soil colour')
            fallback = np.array([112, 92, 70], np.float32)
            rgb = np.where(np.isfinite(rgb), rgb, fallback)
            return np.clip(rgb, 0, 255).astype(np.uint8), {'imagery': name, 'coverage': cover,
                                                            'attribution': ATTRIBUTION.get(name, name)}
        except SourceError as e:
            log(f'imagery source {name} failed: {e}')
            errors.append(str(e))
    raise SourceError('no imagery source worked: ' + ' | '.join(errors))


def _pad_bbox(bbox, frac=0.02):
    dx, dy = (bbox[2] - bbox[0]) * frac, (bbox[3] - bbox[1]) * frac
    return [bbox[0] - dx, bbox[1] - dy, bbox[2] + dx, bbox[3] + dy]
