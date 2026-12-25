// Small local-metre helpers for the map (equirectangular around a point; exact
// enough for drawing hints over < 1 km). The real geometry is done by scenegen.
const Geo = (() => {
  // metres per degree on WGS84 (same series as scenegen.spec.m_lat / m_lon)
  const mLat = (lat) => { const p = lat * Math.PI / 180; return 111132.954 - 559.822 * Math.cos(2 * p) + 1.175 * Math.cos(4 * p); };
  const mLon = (lat) => { const p = lat * Math.PI / 180; return 111412.84 * Math.cos(p) - 93.5 * Math.cos(3 * p) + 0.118 * Math.cos(5 * p); };

  function toXY(origin, lon, lat) {
    return [(lon - origin[0]) * mLon(origin[1]), (lat - origin[1]) * mLat(origin[1])];
  }
  function toLonLat(origin, x, y) {
    return [origin[0] + x / mLon(origin[1]), origin[1] + y / mLat(origin[1])];
  }
  function bboxSize(b) {
    const lat = (b[1] + b[3]) / 2;
    return [(b[2] - b[0]) * mLon(lat), (b[3] - b[1]) * mLat(lat)];
  }
  function centroid(poly) {
    let x = 0, y = 0;
    for (const p of poly) { x += p[0]; y += p[1]; }
    return [x / poly.length, y / poly.length];
  }
  function areaM2(poly) {
    const o = centroid(poly);
    const p = poly.map(q => toXY(o, q[0], q[1]));
    let a = 0;
    for (let i = 0; i < p.length; i++) {
      const j = (i + 1) % p.length;
      a += p[i][0] * p[j][1] - p[j][0] * p[i][1];
    }
    return Math.abs(a) / 2;
  }

  function pointInPoly(x, y, P) {
    let inside = false;
    for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
      const xi = P[i][0], yi = P[i][1], xj = P[j][0], yj = P[j][1];
      if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) inside = !inside;
    }
    return inside;
  }

  function distToPoly(x, y, P) {
    let best = Infinity;
    for (let i = 0; i < P.length; i++) {
      const a = P[i], b = P[(i + 1) % P.length];
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const l2 = dx * dx + dy * dy;
      const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / l2)) : 0;
      const d = Math.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy));
      if (d < best) best = d;
    }
    return best;
  }

  // Row sketch: lines at `bearing` every `spacing` m clipped to the polygon
  // (respecting `headland` and optional `regionPoly`). Returns lon/lat polylines and stride.
  function rowSketch(poly, bearingDeg, spacing, offset, headland = 0, regionPoly = null, maxLines = 160) {
    const o = centroid(poly);
    const P = poly.map(q => toXY(o, q[0], q[1]));
    const R = regionPoly ? regionPoly.map(q => toXY(o, q[0], q[1])) : null;
    const b = bearingDeg * Math.PI / 180;
    const d = [Math.sin(b), Math.cos(b)], n = [-d[1], d[0]];
    const pn = P.map(p => p[0] * n[0] + p[1] * n[1]);
    const pd = P.map(p => p[0] * d[0] + p[1] * d[1]);
    const k0 = Math.ceil((Math.min(...pn) - offset) / spacing);
    const k1 = Math.floor((Math.max(...pn) - offset) / spacing);
    const total = k1 - k0 + 1;
    const stride = Math.max(1, Math.ceil(total / maxLines));
    const s0 = Math.min(...pd) - 1, s1 = Math.max(...pd) + 1;
    const hl = Math.max(0, Number(headland) || 0);
    const lines = [];
    for (let k = k0; k <= k1; k += stride) {
      const off = offset + k * spacing;
      const a = [n[0] * off + d[0] * s0, n[1] * off + d[1] * s0];
      const e = [n[0] * off + d[0] * s1, n[1] * off + d[1] * s1];
      const ts = [];
      for (let i = 0; i < P.length; i++) {
        const t = segIntersect(a, e, P[i], P[(i + 1) % P.length]);
        if (t !== null) ts.push(t);
      }
      if (R) {
        for (let i = 0; i < R.length; i++) {
          const t = segIntersect(a, e, R[i], R[(i + 1) % R.length]);
          if (t !== null) ts.push(t);
        }
      }
      ts.sort((x, y) => x - y);
      for (let i = 0; i + 1 < ts.length; i++) {
        const tm = 0.5 * (ts[i] + ts[i + 1]);
        const mx = a[0] + (e[0] - a[0]) * tm, my = a[1] + (e[1] - a[1]) * tm;
        if (!pointInPoly(mx, my, P) || (R && !pointInPoly(mx, my, R))) continue;
        let x0 = a[0] + (e[0] - a[0]) * ts[i], y0 = a[1] + (e[1] - a[1]) * ts[i];
        let x1 = a[0] + (e[0] - a[0]) * ts[i + 1], y1 = a[1] + (e[1] - a[1]) * ts[i + 1];
        const segLen = Math.hypot(x1 - x0, y1 - y0);
        if (segLen < 0.2) continue;
        if (hl > 0) {
          // shrink ends that touch the field polygon boundary by headland
          const trim0 = distToPoly(x0, y0, P) < hl ? hl : 0;
          const trim1 = distToPoly(x1, y1, P) < hl ? hl : 0;
          if (trim0 + trim1 >= segLen - 0.5) continue;
          const ux = (x1 - x0) / segLen, uy = (y1 - y0) / segLen;
          x0 += ux * trim0; y0 += uy * trim0;
          x1 -= ux * trim1; y1 -= uy * trim1;
          if (distToPoly((x0 + x1) / 2, (y0 + y1) / 2, P) < hl * 0.8) continue;
        }
        lines.push([toLonLat(o, x0, y0), toLonLat(o, x1, y1)]);
      }
    }
    return { lines, stride, total: Math.max(0, total) };
  }

  function segIntersect(a, b, p, q) {
    const r = [b[0] - a[0], b[1] - a[1]], s = [q[0] - p[0], q[1] - p[1]];
    const den = r[0] * s[1] - r[1] * s[0];
    if (Math.abs(den) < 1e-12) return null;
    const t = ((p[0] - a[0]) * s[1] - (p[1] - a[1]) * s[0]) / den;
    const u = ((p[0] - a[0]) * r[1] - (p[1] - a[1]) * r[0]) / den;
    return (u >= 0 && u < 1 && t >= 0 && t <= 1) ? t : null;
  }

  // point at distance `m` along compass bearing from lon/lat `p`
  function offsetBearing(p, bearingDeg, m) {
    const b = bearingDeg * Math.PI / 180;
    return toLonLat(p, m * Math.sin(b), m * Math.cos(b));
  }
  function bearingTo(p, q) {
    const v = toXY(p, q[0], q[1]);
    let deg = Math.atan2(v[0], v[1]) * 180 / Math.PI;
    deg = ((deg % 180) + 180) % 180;   // rows are undirected
    return deg;
  }

  // Rotated region: same equirectangular formula as scenegen.spec.region_corners
  function regionCorners(reg) {
    const [lon0, lat0] = reg.center, [w, h] = reg.size_m;
    const a = (reg.rotation_deg || 0) * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
    return [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]].map(([u, v]) => {
      const x = u * ca - v * sa, y = u * sa + v * ca;
      return [lon0 + x / mLon(lat0), lat0 + y / mLat(lat0)];
    });
  }
  function bboxOf(points, pad = 0) {
    const lons = points.map((p) => p[0]), lats = points.map((p) => p[1]);
    const dx = (Math.max(...lons) - Math.min(...lons)) * pad, dy = (Math.max(...lats) - Math.min(...lats)) * pad;
    return [Math.min(...lons) - dx, Math.min(...lats) - dy, Math.max(...lons) + dx, Math.max(...lats) + dy];
  }
  // region-local coordinates (u along width, v along height) of a lon/lat point
  function toRegionUV(reg, lon, lat) {
    const [x, y] = toXY(reg.center, lon, lat);
    const a = (reg.rotation_deg || 0) * Math.PI / 180;
    return [x * Math.cos(a) + y * Math.sin(a), -x * Math.sin(a) + y * Math.cos(a)];
  }
  function fromRegionUV(reg, u, v) {
    const a = (reg.rotation_deg || 0) * Math.PI / 180;
    return toLonLat(reg.center, u * Math.cos(a) - v * Math.sin(a), u * Math.sin(a) + v * Math.cos(a));
  }

  // polyline shifted sideways by `d` metres (left of the drawing direction = +)
  function offsetLine(line, d) {
    const o = line[0];
    const P = line.map((q) => toXY(o, q[0], q[1]));
    const out = P.map((p, i) => {
      const a = P[Math.max(0, i - 1)], b = P[Math.min(P.length - 1, i + 1)];
      let tx = b[0] - a[0], ty = b[1] - a[1];
      const L = Math.hypot(tx, ty) || 1;
      tx /= L; ty /= L;
      return toLonLat(o, p[0] - ty * d, p[1] + tx * d);
    });
    return out.map((q) => [Math.round(q[0] * 1e8) / 1e8, Math.round(q[1] * 1e8) / 1e8]);
  }
  function lineLength(line) {
    let s = 0;
    for (let i = 1; i < line.length; i++) {
      const [x, y] = toXY(line[i - 1], line[i][0], line[i][1]);
      s += Math.hypot(x, y);
    }
    return s;
  }

  // "lat, lon" | "lat lon" | DMS (22°54'23"S 47°03'45"W) | Google Maps URL (@lat,lon,zoom)
  // -> [lat, lon] or null
  function parseCoords(text) {
    const t = String(text).trim();
    let m = t.match(/@(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)/);
    if (m) return valid(+m[1], +m[2]);
    m = t.match(/^\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*$/);
    if (m) return valid(+m[1], +m[2]);
    const dms = [...t.matchAll(/(\d+(?:\.\d+)?)\s*°\s*(?:(\d+(?:\.\d+)?)\s*['′]\s*)?(?:(\d+(?:\.\d+)?)\s*["″]\s*)?([NSEWnsewOo])/g)];
    if (dms.length === 2) {
      const v = dms.map((d) => {
        let x = +d[1] + (+d[2] || 0) / 60 + (+d[3] || 0) / 3600;
        const h = d[4].toUpperCase();
        if (h === 'S' || h === 'W' || h === 'O') x = -x;     // O = oeste (pt-BR)
        return { x, lat: h === 'N' || h === 'S' };
      });
      const lat = v.find((q) => q.lat), lon = v.find((q) => !q.lat);
      if (lat && lon) return valid(lat.x, lon.x);
    }
    return null;
    function valid(lat, lon) { return Math.abs(lat) <= 90 && Math.abs(lon) <= 180 ? [lat, lon] : null; }
  }

  return { toXY, toLonLat, bboxSize, centroid, areaM2, rowSketch, offsetBearing, bearingTo, regionCorners, bboxOf,
    toRegionUV, fromRegionUV, offsetLine, lineLength, parseCoords, mLon, mLat };
})();
