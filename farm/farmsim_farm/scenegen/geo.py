"""
geo.py -- the local metric frame of a generated field.

Every farmsim world uses x = east, y = north, metres. A generated field puts
the origin at the centre of its region, in a transverse Mercator projection
centred there (scale 1, grid north = true north at the origin), so a map
polygon drawn in the studio becomes world (x, y) without the ~1-3 deg grid
rotation a UTM frame would add away from the zone's central meridian. The
frame is stored in georef.json ('geo' block) so any tool can go back to lon/lat.
"""

import numpy as np
from pyproj import CRS, Transformer

WGS84 = 4326
WEB_MERCATOR = 3857


def utm_epsg(lon, lat):
    zone = int((lon + 180.0) // 6.0) + 1
    zone = min(max(zone, 1), 60)
    return (32600 if lat >= 0 else 32700) + zone


def tmerc(lon0, lat0):
    return (f'+proj=tmerc +lat_0={lat0:.9f} +lon_0={lon0:.9f} +k=1 +x_0=0 +y_0=0 '
            '+ellps=WGS84 +towgs84=0,0,0 +units=m +no_defs')


class LocalFrame:
    """Local east/north metres around (lon0, lat0)."""

    def __init__(self, lon0, lat0, proj=None):
        self.lon0, self.lat0 = float(lon0), float(lat0)
        self.proj = proj or tmerc(self.lon0, self.lat0)
        self.crs = CRS.from_user_input(self.proj)
        self._fwd = Transformer.from_crs(WGS84, self.crs, always_xy=True)
        self._inv = Transformer.from_crs(self.crs, WGS84, always_xy=True)
        self.e0, self.n0 = 0.0, 0.0
        self.utm = utm_epsg(self.lon0, self.lat0)
        self._cache = {}

    @classmethod
    def from_bbox(cls, bbox):
        lon_min, lat_min, lon_max, lat_max = bbox
        return cls((lon_min + lon_max) / 2.0, (lat_min + lat_max) / 2.0)

    @classmethod
    def from_dict(cls, d):
        return cls(d['origin_lon'], d['origin_lat'], d.get('proj'))

    def to_dict(self):
        return {'crs': 'local transverse Mercator', 'proj': self.proj,
                'origin_lon': self.lon0, 'origin_lat': self.lat0, 'utm_epsg': self.utm}

    def to_local(self, lon, lat):
        x, y = self._fwd.transform(np.asarray(lon, float), np.asarray(lat, float))
        return np.asarray(x), np.asarray(y)

    def to_lonlat(self, x, y):
        lon, lat = self._inv.transform(np.asarray(x, float), np.asarray(y, float))
        return np.asarray(lon), np.asarray(lat)

    def to_crs(self, epsg, x, y):
        """Local (x, y) -> coordinates in another CRS (for sampling a source raster)."""
        epsg = int(epsg)
        if epsg not in self._cache:
            self._cache[epsg] = Transformer.from_crs(self.crs, epsg, always_xy=True)
        a, b = self._cache[epsg].transform(np.asarray(x, float), np.asarray(y, float))
        return np.asarray(a), np.asarray(b)

    def from_crs(self, epsg, a, b):
        tr = Transformer.from_crs(int(epsg), self.crs, always_xy=True)
        x, y = tr.transform(np.asarray(a, float), np.asarray(b, float))
        return np.asarray(x), np.asarray(y)

    def bounds_in(self, epsg, bounds, pad=0.0, samples=11):
        """Bounding box, in `epsg`, of the local rectangle `bounds` (densified
        edges, so the box stays correct under rotation between projections)."""
        xmin, ymin, xmax, ymax = bounds
        t = np.linspace(0.0, 1.0, samples)
        xs = np.concatenate([xmin + (xmax - xmin) * t, np.full_like(t, xmax),
                             xmax - (xmax - xmin) * t, np.full_like(t, xmin)])
        ys = np.concatenate([np.full_like(t, ymin), ymin + (ymax - ymin) * t,
                             np.full_like(t, ymax), ymax - (ymax - ymin) * t])
        a, b = self.to_crs(epsg, xs, ys)
        return float(a.min() - pad), float(b.min() - pad), float(a.max() + pad), float(b.max() + pad)


def frame_for(spec):
    """Local frame of a scenario: origin at the region centre (or bbox centre)."""
    reg = spec.get('region')
    if reg:
        return LocalFrame(*reg['center'])
    return LocalFrame.from_bbox(spec['bbox'])


def region_local(spec, frame):
    """(polygon (4, 2) or None, axis-aligned local bounds) of the simulated area.
    With a rotated region the bounds are its envelope; the terrain mesh and
    every scattered object are clipped to the polygon."""
    from .spec import region_corners
    reg = spec.get('region')
    if not reg:
        return None, local_bounds(frame, spec['bbox'])
    # the same lon/lat corners the studio draws, so the world is exactly the drawn box
    poly = polygon_to_local(frame, region_corners(reg))
    return poly, (float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max()))


def local_bounds(frame, bbox):
    """Axis-aligned local rectangle covering the lon/lat bbox."""
    lon_min, lat_min, lon_max, lat_max = bbox
    lon = np.array([lon_min, lon_max, lon_max, lon_min])
    lat = np.array([lat_min, lat_min, lat_max, lat_max])
    x, y = frame.to_local(lon, lat)
    return float(x.min()), float(y.min()), float(x.max()), float(y.max())


def crs_name(epsg):
    try:
        return CRS.from_epsg(int(epsg)).name
    except Exception:   # noqa: BLE001 -- only used for display
        return f'EPSG:{epsg}'


def polygon_to_local(frame, polygon_lonlat):
    pts = np.asarray(polygon_lonlat, float)
    x, y = frame.to_local(pts[:, 0], pts[:, 1])
    return np.stack([x, y], axis=1)
