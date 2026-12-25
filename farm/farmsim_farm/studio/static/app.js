// Scenario Studio front end. State = the scenario spec (the same dict as
// scenario.yaml). Every edit updates it, is snapshotted for undo, and is
// autosaved through the API; map and panels are redrawn from it. Heavy work
// (fetch, preview, build) runs as server jobs whose log streams into the log box.
(() => {
  'use strict';

  const COLORS = ['#e8a33d', '#4fb0c6', '#c86dd7', '#7cc243', '#e2603b', '#5b7be0', '#d4c64a', '#3fbf9b'];
  const ROW_DEF = { mode: 'generated', lines: null, bearing_deg: 90, spacing_m: 0.75, offset_m: 0, headland_m: 3,
    plant_spacing_m: [0.15, 0.3], jitter_m: 0.02, gap_prob: 0.03, gap_length_m: [0.3, 1.5], wobble_m: 0,
    wobble_wavelength_m: 25, scale: [0.85, 1.15], min_length_m: 2 };
  const PROFILE_DEF = { type: 'flat', height_m: 0.15, top_width_m: 0.25, base_width_m: null, noise_m: 0.02 };
  const PROFILE_HELP = {
    flat: 'Level ground (cereals, soybean, maize).',
    ridges: 'A ridge under every row, e.g. potatoes.',
    beds: 'Wide raised beds, e.g. vegetables or strawberries.',
    furrows: 'Channels between the rows, e.g. sugarcane or furrow irrigation.',
  };

  const S = {
    spec: null, assets: [], sources: null, presets: {}, robot: { variant: 'thorvald', track_width_m: 1.5, wheel_width_m: 0.16, length_m: 1.5 },
    step: 'region', view: 'map',
    sel: null,            // {kind: 'field'|'zone'|'pest', i}
    selRow: null,         // index into the selected field's rows.lines
    tracing: false, painting: false, preview: null, previewKey: null, layoutKey: null,
    built: null, builtKey: null, activeJobId: null, history: [], hidx: -1, saveTimer: 0, commitTimer: 0, copyN: 1,
  };
  const $ = (sel) => document.querySelector(sel);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = (v, d = 0) => Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
  const clone = (o) => JSON.parse(JSON.stringify(o));
  const r7 = (v) => Math.round(v * 1e7) / 1e7;

  // ---------------------------------------------------------------- API

  async function api(method, url, body) {
    const r = await fetch(url, {
      method, headers: body && !(body instanceof FormData) ? { 'Content-Type': 'application/json' } : undefined,
      body: body instanceof FormData ? body : body ? JSON.stringify(body) : undefined,
    });
    const text = await r.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = text; }
    if (!r.ok) throw new Error((data && data.detail) || `${r.status} ${r.statusText}`);
    return data;
  }

  function showError(msg) {
    const el = $('#error');
    el.hidden = !msg;
    el.textContent = msg || '';
  }

  // ---------------------------------------------------------------- map

  const saved = (() => { try { return JSON.parse(localStorage.getItem('studio.view')); } catch { return null; } })();
  const map = L.map('map', { zoomControl: true }).setView(saved ? saved.c : [59.663, 10.762], saved ? saved.z : 16);
  map.on('moveend', () => localSet('studio.view', JSON.stringify({ c: [map.getCenter().lat, map.getCenter().lng], z: map.getZoom() })));
  const base = {
    'Satellite (Esri)': L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
      maxZoom: 21, maxNativeZoom: 19, attribution: 'Esri, Maxar, Earthstar Geographics, GIS User Community' }),
    'Satellite (Sentinel-2, 10 m, cloud-free)': L.tileLayer('https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg', {
      maxZoom: 21, maxNativeZoom: 15, attribution: 'Sentinel-2 cloudless by EOX (Copernicus data)' }),
    'Topo Norway (Kartverket)': L.tileLayer('https://cache.kartverket.no/v1/wmts/1.0.0/topo/default/webmercator/{z}/{y}/{x}.png', {
      maxZoom: 21, maxNativeZoom: 18, attribution: '© Kartverket' }),
    'OpenStreetMap': L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 21, maxNativeZoom: 19, attribution: '© OpenStreetMap contributors' }),
  };
  const labels = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}', {
    maxZoom: 21, maxNativeZoom: 19, pane: 'overlayPane', opacity: 0.9 });
  base['Satellite (Esri)'].addTo(map);
  labels.addTo(map);
  L.control.layers(base, { 'Place names & borders': labels }, { position: 'topright' }).addTo(map);
  L.control.scale({ imperial: false, position: 'bottomright' }).addTo(map);

  const layers = {
    region: L.layerGroup().addTo(map), handles: L.layerGroup().addTo(map), items: L.layerGroup().addTo(map),
    rows: L.layerGroup().addTo(map), sketch: L.layerGroup().addTo(map), knob: L.layerGroup().addTo(map),
    preview: L.layerGroup().addTo(map), marks: L.layerGroup().addTo(map),
  };
  const brush = new GuideBrush(map);
  let drawer = null, drawTarget = null;

  // cursor coordinates (click to copy)
  const cursorEl = $('#cursor-pos');
  map.on('mousemove', (e) => { cursorEl.textContent = `${e.latlng.lat.toFixed(6)}, ${e.latlng.lng.toFixed(6)}`; });
  cursorEl.addEventListener('click', () => { navigator.clipboard.writeText(cursorEl.textContent); flash(cursorEl, 'copied'); });

  function flash(el, text) {
    const old = el.textContent;
    el.textContent = text;
    setTimeout(() => { el.textContent = old; }, 900);
  }

  function setHint(text) {
    const el = $('#mode-hint');
    el.hidden = !text;
    el.textContent = text || '';
  }

  // ---------------------------------------------------------------- drawing modes

  const yellow = { color: '#f2c200', weight: 2, fillOpacity: 0.08 };

  function startDraw(kind, target) {
    if (drawer) { drawer.disable(); drawer = null; }
    drawTarget = target;
    if (kind === 'rect') drawer = new L.Draw.Rectangle(map, { shapeOptions: yellow, showArea: false });
    else if (kind === 'line') drawer = new L.Draw.Polyline(map, { shapeOptions: { color: '#ffe066', weight: 3 }, showLength: true, metric: true });
    else drawer = new L.Draw.Polygon(map, { shapeOptions: yellow, allowIntersection: false, showArea: false });
    drawTarget = target;
    drawer.enable();
    setHint({
      rect: 'Drag a rectangle over the area to simulate · Esc cancels',
      line: 'Click along the row, double-click to finish it, then trace the next one · Esc stops',
      poly: 'Click the outline corners; click the first point to close it · Esc cancels',
    }[kind]);
    setView('map');
  }

  map.on(L.Draw.Event.CREATED, (e) => {
    const t = drawTarget;
    const raw = e.layer.getLatLngs();
    const pts = (Array.isArray(raw[0]) ? raw[0] : raw).map((p) => [r7(p.lng), r7(p.lat)]);
    drawTarget = null; drawer = null;
    if (!t) return;
    if (t.kind === 'region') {
      const b = Geo.bboxOf(pts);
      const [w, h] = Geo.bboxSize(b);
      S.spec.region = { center: [r7((b[0] + b[2]) / 2), r7((b[1] + b[3]) / 2)], size_m: [Math.round(w), Math.round(h)], rotation_deg: 0 };
    } else if (t.kind === 'row') {
      const f = S.spec.fields[t.i];
      if (pts.length >= 2 && Geo.lineLength(pts) > 0.3) {
        f.rows.lines = (f.rows.lines || []).concat([pts]);
        S.selRow = f.rows.lines.length - 1;
      }
      changed();
      // keep tracing the next row (after Leaflet.draw has finished tearing down this one)
      if (S.tracing) setTimeout(() => { if (S.tracing) startDraw('line', t); }, 0);
      return;
    } else {
      list(t.kind)[t.i].polygon = pts;
      S.sel = { kind: t.kind, i: t.i };
    }
    setHint(null);
    changed();
  });

  function stopModes(render = true) {
    S.tracing = false;
    drawTarget = null;
    if (drawer) { drawer.disable(); drawer = null; }
    if (S.painting) { S.painting = false; brush.hide(); }
    layers.items.eachLayer((l) => l.editing && l.editing.enabled() && l.editing.disable());
    layers.rows.eachLayer((l) => l.editing && l.editing.enabled() && l.editing.disable());
    setHint(null);
    if (render) redraw();
  }

  document.addEventListener('keydown', (e) => {
    const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement && document.activeElement.tagName);
    if (e.key === 'Escape') { stopModes(); return; }
    if (typing) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (S.painting) { if (e.shiftKey) brush.redo(); else brush.undo(); return; }
      if (e.shiftKey) redo(); else undo();
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
      e.preventDefault();
      if (S.painting) { brush.redo(); return; }
      redo();
    }
    if ((e.key === 'Delete' || e.key === 'Backspace') && S.selRow !== null && S.sel && S.sel.kind === 'field') {
      e.preventDefault(); deleteRow();
    }
  });

  // ---------------------------------------------------------------- map drawing

  const list = (kind) => ({ field: S.spec.fields, zone: S.spec.zones, pest: S.spec.pests }[kind]);
  const selItem = () => (S.sel && list(S.sel.kind) ? list(S.sel.kind)[S.sel.i] : null);
  const regionPoly = () => (S.spec.region ? Geo.regionCorners(S.spec.region) : (() => {
    const b = S.spec.bbox; return [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]];
  })());
  const ll = (p) => [p[1], p[0]];

  function drawMap(fit = false) {
    if (!S.spec) return;
    drawRegion();
    if (fit) map.fitBounds(L.latLngBounds(regionPoly().map(ll)), { padding: [40, 40] });
    layers.items.clearLayers();
    layers.rows.clearLayers();
    layers.sketch.clearLayers();
    layers.knob.clearLayers();
    S.spec.fields.forEach((f, i) => drawField(f, i));
    S.spec.zones.forEach((z, i) => drawZone(z, i));
  }

  let regionLayer = null;
  function drawRegion() {
    layers.region.clearLayers();
    layers.handles.clearLayers();
    regionLayer = L.polygon(regionPoly().map(ll), { color: '#ffffff', weight: 2, dashArray: '7 5', fill: false, interactive: false })
      .addTo(layers.region);
    if (S.step === 'region' && S.spec.region) drawRegionHandles();
  }

  function handle(latlng, cls, html = '') {
    const big = cls === 'move';
    return L.marker(latlng, { draggable: true, zIndexOffset: 1000,
      icon: L.divIcon({ className: '', html: `<div class="handle ${cls}">${html}</div>`, iconSize: big ? [20, 20] : [14, 14],
        iconAnchor: big ? [10, 10] : [7, 7] }) });
  }

  function drawRegionHandles() {
    const reg = S.spec.region;
    const rotPos = () => Geo.fromRegionUV(reg, 0, reg.size_m[1] / 2 + Math.max(8, 0.12 * reg.size_m[1]));
    const corners = [];
    let rot = null, centre = null;
    const live = () => {
      const cs = Geo.regionCorners(reg);
      regionLayer.setLatLngs(cs.map(ll));
      corners.forEach((m, k) => m.setLatLng(ll(cs[k])));
      rot.setLatLng(ll(rotPos()));
      centre.setLatLng(ll(reg.center));
      refreshRegionInputs();
    };
    centre = handle(ll(reg.center), 'move', '✥').addTo(layers.handles).bindTooltip('drag to move the region');
    centre.on('drag', (e) => { reg.center = [r7(e.latlng.lng), r7(e.latlng.lat)]; live(); });
    centre.on('dragend', () => changed());
    Geo.regionCorners(reg).forEach((c) => {
      const m = handle(ll(c), 'corner').addTo(layers.handles).bindTooltip('drag to resize');
      m.on('drag', (e) => {
        const [u, v] = Geo.toRegionUV(reg, e.latlng.lng, e.latlng.lat);
        reg.size_m = [Math.max(5, Math.round(2 * Math.abs(u))), Math.max(5, Math.round(2 * Math.abs(v)))];
        live();
      });
      m.on('dragend', () => changed());
      corners.push(m);
    });
    rot = handle(ll(rotPos()), 'rot').addTo(layers.handles).bindTooltip('drag to rotate');
    rot.on('drag', (e) => {
      const [x, y] = Geo.toXY(reg.center, e.latlng.lng, e.latlng.lat);
      reg.rotation_deg = Math.round(Math.atan2(-x, y) * 180 / Math.PI * 10) / 10;     // -180..180
      live();
    });
    rot.on('dragend', () => changed());
  }

  const fieldColor = (i) => COLORS[i % COLORS.length];

  function drawField(f, i) {
    const selected = S.sel && S.sel.kind === 'field' && S.sel.i === i;
    const color = fieldColor(i);
    const busy = S.painting || S.tracing;
    if (f.polygon) {
      const layer = L.polygon(f.polygon.map(ll), { color, weight: selected ? 3 : 2, fillOpacity: selected ? 0.1 : 0.05,
        interactive: !busy }).addTo(layers.items);
      layer.bindTooltip(esc(f.name), { className: 'map-label', sticky: true });
      layer.on('click', () => selectItem('field', i));
      if (selected) {
        layer._farmsimEditable = true;
        layer.on('edit', () => { f.polygon = layer.getLatLngs()[0].map((p) => [r7(p.lng), r7(p.lat)]); changed(false); });
      }
    }
    if (f.rows.mode === 'manual') {
      (f.rows.lines || []).forEach((line, k) => {
        const isSel = selected && S.selRow === k;
        const pl = L.polyline(line.map(ll), {
          color: isSel ? '#ff7a00' : (selected ? '#ffe066' : color), weight: isSel ? 5 : (selected ? 3 : 2),
          opacity: selected ? 1 : 0.8, interactive: !busy,
        }).addTo(layers.rows);
        pl.on('click', (e) => {
          L.DomEvent.stopPropagation(e);
          if (!selected) { selectItem('field', i); return; }
          S.selRow = k; drawMap(); renderPanel();
        });
        if (isSel) {
          pl._farmsimRow = true;
          pl.on('edit', () => { f.rows.lines[k] = pl.getLatLngs().map((p) => [r7(p.lng), r7(p.lat)]); changed(false); });
        }
      });
    } else if (f.polygon && selected) {
      drawRowSketch(f);
    }
  }

  function drawRowSketch(f) {
    const r = f.rows;
    const sketch = () => {
      layers.sketch.clearLayers();
      const sk = Geo.rowSketch(f.polygon, r.bearing_deg, r.spacing_m, r.offset_m || 0, r.headland_m || 0, regionPoly());
      for (const ln of sk.lines) {
        L.polyline(ln.map(ll), { color: '#f2c200', weight: 1, opacity: 0.75, interactive: false }).addTo(layers.sketch);
      }
      if (sk.stride > 1) {
        L.marker(ll(Geo.centroid(f.polygon)), { interactive: false,
          icon: L.divIcon({ className: 'map-label', html: `<span style="padding:2px 6px;white-space:nowrap">1 in ${sk.stride} of ${sk.total} rows shown</span>`, iconSize: null }) }).addTo(layers.sketch);
      }
    };
    sketch();
    const c = Geo.centroid(f.polygon);
    const lons = f.polygon.map((p) => p[0]), lats = f.polygon.map((p) => p[1]);
    const [wm, hm] = Geo.bboxSize([Math.min(...lons), Math.min(...lats), Math.max(...lons), Math.max(...lats)]);
    const len = 0.35 * Math.hypot(wm, hm);
    const axis = L.polyline([ll(Geo.offsetBearing(c, r.bearing_deg, -len)), ll(Geo.offsetBearing(c, r.bearing_deg, len))],
      { color: '#222', weight: 3, opacity: 0.8, interactive: false }).addTo(layers.knob);
    const knob = handle(ll(Geo.offsetBearing(c, r.bearing_deg, len)), 'rot').addTo(layers.knob).bindTooltip('drag to turn the rows');
    knob.on('drag', (e) => {
      r.bearing_deg = Math.round(Geo.bearingTo(c, [e.latlng.lng, e.latlng.lat]) * 10) / 10;
      axis.setLatLngs([ll(Geo.offsetBearing(c, r.bearing_deg, -len)), ll(Geo.offsetBearing(c, r.bearing_deg, len))]);
      sketch();
      document.querySelectorAll('[data-bind$=".rows.bearing_deg"]').forEach((inp) => { inp.value = r.bearing_deg; });
    });
    knob.on('dragend', () => { changed(false); drawMap(); });
  }

  function drawZone(z, i) {
    const selected = S.sel && S.sel.kind === 'zone' && S.sel.i === i;
    if (!z.polygon) return;
    const layer = L.polygon(z.polygon.map(ll), { color: '#ff5a5f', weight: selected ? 3 : 2, dashArray: '4 4',
      fillOpacity: 0.03, interactive: !S.painting && !S.tracing }).addTo(layers.items);
    layer.bindTooltip(`zone ${esc(z.name)}`, { className: 'map-label', sticky: true });
    layer.on('click', () => selectItem('zone', i));
    if (selected) {
      layer._farmsimEditable = true;
      layer.on('edit', () => { z.polygon = layer.getLatLngs()[0].map((p) => [r7(p.lng), r7(p.lat)]); changed(false); });
    }
  }

  function drawPreview(bundle) {
    layers.preview.clearLayers();
    if (!bundle) return;
    const manual = new Set(S.spec.fields.filter((f) => f.rows.mode === 'manual').map((f) => f.name));
    const rows = bundle.rows.filter((r) => !manual.has(r.field));
    const stride = Math.max(1, Math.ceil(rows.length / 1500));
    rows.forEach((r, k) => {
      if (k % stride) return;
      L.polyline(r.lonlat.map(ll), { color: '#ffe066', weight: 1.5, opacity: 0.9, interactive: false }).addTo(layers.preview);
    });
    for (const h of bundle.hotspots || []) {
      L.circle([h.lat, h.lon], { radius: h.r, color: '#ff2d2d', weight: 2, dashArray: '5 4', fillOpacity: 0.08 })
        .bindTooltip(`${esc(h.pest)} hotspot · radius ${h.r.toFixed(1)} m`, { className: 'map-label' }).addTo(layers.preview);
    }
  }

  // ---------------------------------------------------------------- spec edits, undo, save

  function setPath(obj, path, value) {
    const keys = path.split('.');
    let o = obj;
    for (let i = 0; i < keys.length - 1; i++) o = o[keys[i]];
    o[keys[keys.length - 1]] = value;
  }
  function getPath(obj, path) { return path.split('.').reduce((o, k) => (o == null ? o : o[k]), obj); }

  function syncBbox() {
    if (S.spec.region) S.spec.bbox = Geo.bboxOf(Geo.regionCorners(S.spec.region), 0.01);
  }

  function changed(rerender = true) {
    syncBbox();
    layers.preview.clearLayers();
    clearTimeout(S.saveTimer);
    setSave('editing…');
    S.saveTimer = setTimeout(save, 500);
    clearTimeout(S.commitTimer);
    S.commitTimer = setTimeout(snapshot, 300);
    if (rerender) redraw(); else renderChecklist();
  }

  function snapshot() {
    const j = JSON.stringify(S.spec);
    if (S.history[S.hidx] === j) return;
    S.history = S.history.slice(0, S.hidx + 1);
    S.history.push(j);
    if (S.history.length > 150) S.history.shift();
    S.hidx = S.history.length - 1;
    undoButtons();
  }
  function undoButtons() {
    $('#btn-undo').disabled = S.hidx <= 0;
    $('#btn-redo').disabled = S.hidx >= S.history.length - 1;
  }
  function restore(idx) {
    S.hidx = idx;
    S.spec = JSON.parse(S.history[idx]);
    stopModes(false);
    if (S.sel && (!list(S.sel.kind) || !list(S.sel.kind)[S.sel.i])) S.sel = null;
    S.selRow = null;
    clearTimeout(S.saveTimer);
    S.saveTimer = setTimeout(save, 300);
    undoButtons();
    redraw();
  }
  function undo() { snapshot(); if (S.hidx > 0) restore(S.hidx - 1); }
  function redo() { if (S.hidx < S.history.length - 1) restore(S.hidx + 1); }
  $('#btn-undo').addEventListener('click', undo);
  $('#btn-redo').addEventListener('click', redo);

  function incomplete() {
    const f = S.spec.fields.find((x) => !x.polygon && !(x.rows.mode === 'manual' && (x.rows.lines || []).length));
    if (f) return `field “${f.name}” has no outline or rows yet`;
    const g = S.spec.fields.find((x) => x.rows.mode === 'generated' && !x.polygon);
    if (g) return `field “${g.name}” needs an outline for generated rows`;
    return null;
  }

  async function save() {
    const why = incomplete();
    if (why) { setSave(`not saved yet: ${why}`, true); return false; }
    try {
      // the server validates and normalises; the local object stays the source of
      // truth so map handles keep pointing at live items
      await api('PUT', `/api/scenarios/${S.spec.id}`, S.spec);
      setSave('saved');
      showError(null);
      return true;
    } catch (e) {
      setSave('not saved', true);
      showError(e.message);
      return false;
    }
  }

  function setSave(text, bad = false) {
    const el = $('#save-state');
    el.textContent = text;
    el.classList.toggle('bad', bad);
  }

  function redraw() {
    renderPanel();
    drawMap();
    if (S.painting) brush.show();
  }

  function selectItem(kind, i) {
    if (S.painting || S.tracing) return;
    S.sel = { kind, i };
    S.selRow = null;
    const step = kind === 'field' ? 'fields' : 'extras';
    if (S.step !== step) setStep(step); else redraw();
  }

  // ---------------------------------------------------------------- panel helpers

  const assetsOf = (...kinds) => S.assets.filter((a) => kinds.includes(a.kind));

  function num(path, opts = {}) {
    const v = getPath(S.spec, path);
    return `<input type="number" data-bind="${path}" data-type="num" value="${v ?? ''}" step="${opts.step || 'any'}" ${opts.min !== undefined ? `min="${opts.min}"` : ''} ${opts.max !== undefined ? `max="${opts.max}"` : ''} ${opts.placeholder ? `placeholder="${esc(opts.placeholder)}"` : ''}>`;
  }
  function slider(path, min, max, step) {
    const v = getPath(S.spec, path);
    return `<span class="row" style="margin:0"><input type="range" min="${min}" max="${max}" step="${step}" data-bind="${path}" data-type="num" value="${v}">
      <output data-out="${path}">${v}</output></span>`;
  }
  function sel(path, options, allowNone = false) {
    const v = getPath(S.spec, path);
    const opts = (allowNone ? [['', '— none —']] : []).concat(options.map((o) => (Array.isArray(o) ? o : [o, o])));
    return `<select data-bind="${path}" data-type="${allowNone ? 'strnull' : 'str'}">${opts.map(([k, l]) => `<option value="${esc(k)}" ${String(v ?? '') === String(k) ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select>`;
  }
  function range(path, label, unit = 'm') {
    return `<label>${label}</label><span class="pair">${num(path + '.0')}–${num(path + '.1')}<small>${unit}</small></span>`;
  }
  function section(title, sub, body) {
    return `<div class="section"><div class="title"><b>${title}</b>${sub ? `<small>${sub}</small>` : ''}</div>${body}</div>`;
  }

  function mix(path, kinds) {
    const m = getPath(S.spec, path) || {};
    const avail = assetsOf(...kinds);
    const rows = Object.entries(m).map(([name, w]) => `
      <select data-action="mix-rename" data-path="${path}" data-old="${esc(name)}">
        ${avail.map((a) => `<option value="${esc(a.name)}" ${a.name === name ? 'selected' : ''}>${esc(a.name)}</option>`).join('')}
      </select>
      <input type="number" min="0" step="0.1" data-bind="${path}.${name}" data-type="num" value="${w}" title="relative weight">
      <button class="ghost small" data-action="mix-remove" data-path="${path}" data-name="${esc(name)}" title="remove">×</button>`).join('');
    const free = avail.filter((a) => !(a.name in m));
    return `<div class="mix">${rows}
      ${free.length ? `<select class="add" data-action="mix-add" data-path="${path}"><option value="">+ add…</option>${free.map((a) => `<option value="${esc(a.name)}">${esc(a.name)} — ${esc(a.description)}</option>`).join('')}</select>` : ''}
    </div>`;
  }

  function groundTiles(path) {
    const v = getPath(S.spec, path);
    return `<div class="tiles">
      <button data-action="set" data-path="${path}" data-value="" class="${!v ? 'on' : ''}"><span>photo only</span></button>
      ${assetsOf('ground').map((t) => `<button data-action="set" data-path="${path}" data-value="${esc(t.name)}" class="${v === t.name ? 'on' : ''}" title="${esc(t.description)}"><img src="/api/assets/${encodeURIComponent(t.name)}/tile" alt=""><span>${esc(t.name)}</span></button>`).join('')}
    </div>`;
  }

  // ---------------------------------------------------------------- panels

  function renderPanel() {
    const el = $('#panel');
    renderChecklist();
    if (!S.spec) {
      el.innerHTML = `<h2>Welcome</h2>
        <p class="hint">A scenario turns a real place into a simulated field. Go to the place first
        (<b>Go to lat, lon</b> or <b>Search</b>, top right), then press <b>+ New</b>.</p>
        <p class="hint">Press <b>?</b> (top right) for a short guide.</p>`;
      return;
    }
    el.innerHTML = ({ region: panelRegion, terrain: panelTerrain, fields: panelFields, extras: panelExtras, generate: panelGenerate }[S.step])();
    paintProfiles();
  }

  function refreshRegionInputs() {
    if (S.step !== 'region' || !S.spec.region) return;
    const reg = S.spec.region;
    for (const [p, v] of [['region.center.0', reg.center[0]], ['region.center.1', reg.center[1]], ['region.size_m.0', reg.size_m[0]],
      ['region.size_m.1', reg.size_m[1]], ['region.rotation_deg', reg.rotation_deg]]) {
      const inp = document.querySelector(`[data-bind="${p}"]`);
      if (inp) inp.value = v;
    }
    const sz = $('#region-size');
    if (sz) sz.textContent = regionSizeText();
  }

  function regionSizeText() {
    const [w, h] = S.spec.region.size_m;
    return `${fmt(w)} × ${fmt(h)} m · ${fmt(w * h / 1e4, 2)} ha`;
  }

  function panelRegion() {
    const sp = S.spec;
    if (!sp.region) {
      return `<h2>Region</h2><p class="hint">Draw the rectangle the simulated world will cover.</p>
        <div class="row"><button class="primary" data-action="draw-region">Draw region</button>
        <button data-action="region-view">Use current map view</button></div>`;
    }
    const [w, h] = sp.region.size_m;
    const over = w * h / 1e6 > sp.limits.max_area_km2;
    return `
      <h2>Region</h2>
      <p class="hint">The white dashed rectangle is the simulated world. Drag the handles on the map:
        <b>✥</b> moves it, the square corners resize it, the yellow knob rotates it to follow the field.</p>
      <div class="row"><button class="primary" data-action="draw-region">Redraw</button>
        <button data-action="region-view">Use current map view</button>
        <button data-action="zoom-region">Zoom to region</button></div>
      ${section('Size', `<span id="region-size">${regionSizeText()}</span> <span class="pill ${over ? 'warn' : 'ok'}">${over ? 'too large' : 'ok'}</span>`, `
        <div class="grid">
          <label>Width (m)</label>${num('region.size_m.0', { step: 1, min: 5 })}
          <label>Height (m)</label>${num('region.size_m.1', { step: 1, min: 5 })}
          <label>Rotation (° counter-clockwise)</label>${num('region.rotation_deg', { step: 1 })}
        </div>
        ${over ? `<div class="notice">Over ${sp.limits.max_area_km2} km². Big regions make heavy meshes and slow simulations; a few hundred metres is plenty.</div>` : ''}`)}
      <details class="adv"><summary>Exact centre</summary>
        <div class="grid">
          <label>Latitude</label>${num('region.center.1', { step: 0.00001 })}
          <label>Longitude</label>${num('region.center.0', { step: 0.00001 })}
        </div></details>
      <p class="hint" style="margin-top:14px">Next: <a href="#" data-action="goto" data-step="terrain">elevation &amp; imagery →</a></p>`;
  }

  function panelTerrain() {
    const sp = S.spec;
    const src = S.sources || { dem: [], imagery: [] };
    const demOpts = [['auto', 'auto — best available'], ['kartverket_dtm', 'Kartverket terrain 1 m (Norway)'], ['kartverket_dom', 'Kartverket surface 1 m, incl. trees (Norway)'],
      ['terrarium', 'Global terrain ~30 m (AWS Terrain Tiles)'], ['flat', 'flat']].filter(([k]) => src.dem.includes(k));
    const imgOpts = [['auto', 'auto — best available'], ['nib', 'Norge i bilder (Norway, needs access)'], ['esri', 'Esri satellite (global)'],
      ['s2cloudless', 'Sentinel-2 10 m (global)'], ['none', 'none (plain soil)']].filter(([k]) => src.imagery.includes(k));
    for (const [k, opts] of [['dem', demOpts], ['imagery', imgOpts]]) {
      if (sp.sources[k].startsWith('file:')) opts.push([sp.sources[k], `your file: ${sp.sources[k].slice(5)}`]);
    }
    return `
      <h2>Terrain</h2>
      <p class="hint"><b>auto</b>: Kartverket 1 m elevation + Norge i bilder in Norway (Esri if your network has no access);
        elsewhere, global ~30 m elevation + Esri imagery. For better data anywhere (e.g. Brazil), upload your drone's
        GeoTIFFs (ODM <code>odm_orthophoto.tif</code>, <code>dsm.tif</code>).</p>
      ${section('Elevation', '', `<div class="row">${sel('sources.dem', demOpts)}
        <input type="file" accept=".tif,.tiff" data-upload="dem" hidden><button data-action="pick-upload" data-for="dem">Upload GeoTIFF…</button></div>`)}
      ${section('Imagery', '', `<div class="row">${sel('sources.imagery', imgOpts)}
        <input type="file" accept=".tif,.tiff" data-upload="imagery" hidden><button data-action="pick-upload" data-for="imagery">Upload GeoTIFF…</button></div>`)}
      ${section('Ground texture', 'optional — covers the photo', `<p class="tip">Use it when the photo shows crops or tracks you don't want under the generated field.</p>
        ${groundTiles('terrain.base_ground')}
        <div class="grid" style="margin-top:6px"><label>Opacity</label>${slider('terrain.base_ground_opacity', 0, 1, 0.05)}</div>`)}
      <details class="adv"><summary>Resolution</summary><div class="grid">
        <label>Height grid (m)</label>${num('terrain.resolution_m', { step: 0.1, min: 0.1 })}
        <label>Texture (px per m)</label>${num('terrain.texture_px_per_m', { step: 1, min: 1 })}
        <label>Height exaggeration</label>${num('terrain.z_exaggeration', { step: 0.1, min: 0 })}
      </div></details>
      <div class="row" style="margin-top:14px">
        <button data-action="job" data-job="fetch" title="Download and cache elevation + imagery without running layout">Fetch terrain only</button>
        <button class="primary" data-action="job" data-job="preview">Fetch &amp; preview in 3D</button>
      </div>
      ${S.preview ? `<p class="tip">Last fetch: ${esc(S.preview.info.dem)} + ${esc(S.preview.info.imagery)}. ${esc(S.preview.info.attribution || '')}</p>` : ''}`;
  }

  // ---- fields

  function panelFields() {
    const cards = S.spec.fields.map((f, i) => fieldCard(f, i)).join('');
    return `
      <h2>Fields</h2>
      <p class="hint">A field is a crop planted in rows. Click a field on the map or in the list to edit it.</p>
      ${cards || '<p class="tip">No fields yet.</p>'}
      <div class="row"><button class="primary" data-action="add-field">+ New field</button></div>`;
  }

  function fieldMeta(f) {
    const n = f.rows.mode === 'manual' ? `${(f.rows.lines || []).length} traced rows` : (f.polygon ? `${fmt(Geo.areaM2(f.polygon) / 1e4, 2)} ha` : 'not drawn');
    return `${esc(Object.keys(f.crop).join(', '))} · ${n}`;
  }

  function fieldCard(f, i) {
    const selected = S.sel && S.sel.kind === 'field' && S.sel.i === i;
    const head = `<div class="card ${selected ? 'selected' : ''}">
      <div class="card-head" data-action="select" data-kind="field" data-i="${i}">
        <span class="swatch" style="background:${fieldColor(i)}"></span>
        <input class="name" type="text" value="${esc(f.name)}" data-action="rename" data-kind="field" data-i="${i}">
        <span class="meta">${fieldMeta(f)}</span>
      </div>`;
    if (!selected) return head + '</div>';
    const p = `fields.${i}`;
    const r = f.rows;
    const hasGeom = f.polygon || (r.mode === 'manual' && (r.lines || []).length);
    const presetOpts = Object.entries(S.presets).map(([k, v]) => `<option value="${k}" ${f.preset === k ? 'selected' : ''}>${esc(v.label)}</option>`).join('');
    let body = `<div class="card-body">
      <div class="grid"><label>Crop preset</label><select data-action="preset" data-i="${i}"><option value="">— custom —</option>${presetOpts}</select></div>
      ${f.preset && S.presets[f.preset] && S.presets[f.preset].note ? `<p class="tip">${esc(S.presets[f.preset].note)}</p>` : ''}`;

    if (!hasGeom && !S.tracing && !drawTarget) {
      body += `<p class="hint" style="margin-top:10px"><b>How do you want to lay out the rows?</b></p>
        <div class="big-choice">
          <button data-action="draw-poly" data-kind="field" data-i="${i}"><b>Draw the field outline</b><small>Rows are generated parallel, at the direction and spacing you choose.</small></button>
          <button data-action="trace" data-i="${i}"><b>Trace rows by hand</b><small>Click along each row, e.g. over rows visible in the satellite photo.</small></button>
        </div>
        <div class="row"><button class="ghost danger" data-action="delete" data-kind="field" data-i="${i}">Cancel</button></div>`;
    } else {
      body += section('Rows', '', `
        <div class="seg"><button data-action="row-mode" data-mode="generated" class="${r.mode === 'generated' ? 'on' : ''}">Generated</button><button data-action="row-mode" data-mode="manual" class="${r.mode === 'manual' ? 'on' : ''}">Traced / edited</button></div>
        ${r.mode === 'generated' ? rowsGenerated(f, i, p) : rowsManual(f, i, p)}`);
      body += section('Crop', 'one crop per row; weights mix them', mix(`${p}.crop`, ['crop']));
      body += section('Soil profile', esc(PROFILE_HELP[f.profile.type]), profileEditor(f, i, p));
      body += `<details class="adv"><summary>Plants: spacing, gaps, size</summary><div class="grid">
          ${range(`${p}.rows.plant_spacing_m`, 'Plant spacing')}
          <label>Sideways jitter (m)</label>${num(`${p}.rows.jitter_m`, { step: 0.01, min: 0 })}
          <label>Gap probability</label>${num(`${p}.rows.gap_prob`, { step: 0.01, min: 0, max: 1 })}
          ${range(`${p}.rows.gap_length_m`, 'Gap length')}
          ${range(`${p}.rows.scale`, 'Plant size ×', '')}
        </div></details>`;
      body += `<details class="adv"><summary>Ground texture under the crop</summary>${groundTiles(`${p}.ground`)}
        <div class="grid" style="margin-top:6px"><label>Opacity</label>${slider(`${p}.ground_opacity`, 0, 1, 0.05)}</div></details>`;
      body += guideControls('field', i, f, 'Density guide', 'paint where the stand is sparse or full');
      body += `<div class="row" style="margin-top:12px"><button class="ghost danger" data-action="delete" data-kind="field" data-i="${i}">Delete field</button></div>`;
    }
    return head + body + '</div></div>';
  }

  function robotFitHint(spacingM, headlandM) {
    const tw = S.robot.track_width_m || 1.5;
    const nRows = Math.max(1, Math.round(tw / Math.max(0.05, spacingM)));
    const err = Math.abs(nRows * spacingM - tw);
    const warns = [];
    if (err > 0.12) {
      warns.push(`Thorvald track is ${tw.toFixed(2)} m (wheels may clip rows at ${spacingM} m spacing; nearest fit: ${(tw / nRows).toFixed(2)} m for ${nRows} row${nRows > 1 ? 's' : ''})`);
    }
    if (headlandM !== undefined && headlandM < (S.robot.length_m || 1.5) * 1.4) {
      warns.push(`headland ${headlandM} m is tight for turning (${(S.robot.length_m || 1.5).toFixed(1)} m robot)`);
    }
    return warns.length ? `<div class="notice">${esc(warns.join(' · '))}</div>` : '';
  }

  function rowsGenerated(f, i, p) {
    const r = f.rows;
    return `
      <p class="tip">Drag the yellow knob on the map to turn the rows; the yellow lines sketch them (including headland &amp; region clip).</p>
      <div class="grid">
        <label>Direction (° from north)</label><span class="bearing"><input type="range" min="0" max="179.5" step="0.5" data-bind="${p}.rows.bearing_deg" data-type="num" value="${r.bearing_deg}">
          <input type="number" step="0.5" data-bind="${p}.rows.bearing_deg" data-type="num" value="${r.bearing_deg}"></span>
        <label>Row spacing (m)</label>${num(`${p}.rows.spacing_m`, { step: 0.05, min: 0.1 })}
        <label>Headland (m)</label>${num(`${p}.rows.headland_m`, { step: 0.5, min: 0 })}
      </div>
      ${robotFitHint(r.spacing_m, r.headland_m)}
      <details class="adv"><summary>Shift, wobble</summary><div class="grid">
        <label>Shift sideways (m)</label>${num(`${p}.rows.offset_m`, { step: 0.05 })}
        <label>Wobble (m)</label>${num(`${p}.rows.wobble_m`, { step: 0.05, min: 0 })}
        <label>Wobble wavelength (m)</label>${num(`${p}.rows.wobble_wavelength_m`, { step: 1, min: 1 })}
      </div></details>
      <div class="row">
        <button data-action="draw-poly" data-kind="field" data-i="${i}">${f.polygon ? 'Redraw' : 'Draw'} outline</button>
        ${f.polygon ? '<button data-action="edit-poly">Edit corners</button>' : ''}
        ${f.polygon ? `<button data-action="convert-rows" data-i="${i}" title="Turn the generated rows into lines you can move, delete or copy one by one">Make rows editable →</button>` : ''}
      </div>`;
  }

  function rowsManual(f, i, p) {
    const n = (f.rows.lines || []).length;
    const has = S.selRow !== null && S.selRow < n;
    return `
      <p class="tip">${n} rows. ${S.tracing ? '<b>Tracing:</b> click along a row, double-click to finish it, then the next. Esc stops.' : 'Click a row on the map to select it (orange). <span class="kbd">Del</span> deletes it.'}</p>
      <div class="row">
        <button class="${S.tracing ? 'on' : 'primary'}" data-action="trace" data-i="${i}">${S.tracing ? 'Stop tracing' : '✎ Trace rows'}</button>
        <button data-action="row-edit" ${has ? '' : 'disabled'}>Move points</button>
        <button class="ghost danger" data-action="row-delete" ${has ? '' : 'disabled'}>Delete row</button>
      </div>
      <div class="row">
        <button data-action="row-copy" data-side="1" ${has ? '' : 'disabled'} title="Parallel copies to the left of the selected row">⇐ copy</button>
        <input type="number" min="1" max="200" step="1" value="${S.copyN}" data-local="copyN" style="width:56px" title="number of copies">
        <button data-action="row-copy" data-side="-1" ${has ? '' : 'disabled'} title="Parallel copies to the right of the selected row">copy ⇒</button>
        <span class="tip">every</span>${num(`${p}.rows.spacing_m`, { step: 0.05, min: 0.1 })}<span class="tip">m</span>
      </div>
      <div class="row">
        <button data-action="draw-poly" data-kind="field" data-i="${i}" title="Optional: limits weeds and the ground texture; without it the rows' outline is used">${f.polygon ? 'Redraw' : 'Draw'} outline (optional)</button>
        ${f.polygon ? `<button data-action="edit-poly">Edit corners</button><button data-action="clear-outline" data-i="${i}">Remove outline</button>` : ''}
        ${n ? `<button class="ghost danger" data-action="rows-clear" data-i="${i}">Delete all rows</button>` : ''}
      </div>`;
  }

  function profileEditor(f, i, p) {
    const pr = f.profile;
    const types = ['flat', 'ridges', 'beds', 'furrows'];
    return `<div class="seg">${types.map((t) => `<button data-action="profile" data-path="${p}.profile.type" data-value="${t}" class="${pr.type === t ? 'on' : ''}">${t}</button>`).join('')}</div>
      ${pr.type !== 'flat' ? `<div class="grid" style="margin-top:6px">
        <label>${pr.type === 'furrows' ? 'Depth' : 'Height'} (m)</label>${num(`${p}.profile.height_m`, { step: 0.01, min: 0 })}
        <label>${pr.type === 'furrows' ? 'Bottom width' : 'Top width'} (m)</label>${num(`${p}.profile.top_width_m`, { step: 0.05, min: 0 })}
        <label>Base width (m)</label>${num(`${p}.profile.base_width_m`, { step: 0.05, min: 0, placeholder: pr.type === 'furrows' ? '0.6 × spacing' : '= row spacing' })}
        <label>Random variation (m)</label>${num(`${p}.profile.noise_m`, { step: 0.01, min: 0 })}
      </div>` : ''}
      <svg class="profile-svg" data-profile="${i}" viewBox="0 0 360 92" preserveAspectRatio="none"></svg>`;
  }

  // cross-section of three rows, from the same formula scenegen.surface uses
  function paintProfiles() {
    document.querySelectorAll('svg[data-profile]').forEach((svg) => {
      const f = S.spec.fields[+svg.dataset.profile];
      if (!f) return;
      const pr = f.profile, sp = +f.rows.spacing_m;
      const top = +pr.top_width_m || 0;
      const baseW = pr.base_width_m ? +pr.base_width_m : (pr.type === 'furrows' ? 0.6 * sp : sp);
      const bump = (d) => {
        const ht = top / 2, hb = Math.max(baseW / 2, ht + 1e-6);
        const t = Math.min(1, Math.max(0, (Math.abs(d) - ht) / (hb - ht)));
        return 0.5 * (1 + Math.cos(Math.PI * t));
      };
      const W = 3 * sp, h = pr.type === 'flat' ? 0 : +pr.height_m;
      const z = (x) => {
        let v = 0;
        for (const r of [-sp, 0, sp]) {
          if (pr.type === 'ridges' || pr.type === 'beds') v = Math.max(v, h * bump(x - r));
          if (pr.type === 'furrows') v = Math.min(v, -h * bump(x - r - sp / 2));
        }
        return v;
      };
      const X = (x) => 10 + (x + W / 2) / W * 340;
      const zs = Math.max(0.3, h) * 1.4;
      const Y = (v) => 58 - v / zs * 45;
      let d = `M ${X(-W / 2)} 92 `;
      for (let k = 0; k <= 160; k++) { const x = -W / 2 + W * k / 160; d += `L ${X(x).toFixed(1)} ${Y(z(x)).toFixed(1)} `; }
      d += `L ${X(W / 2)} 92 Z`;
      const plants = [-sp, 0, sp].map((r) => `<path d="M ${X(r)} ${Y(z(r))} l -6 -16 l 6 5 l 6 -5 z" fill="#3f9a3a"/>`).join('');
      // Thorvald wheel tracks centred on the middle row (or straddling rows)
      const tw = S.robot.track_width_m || 1.5;
      const ww = S.robot.wheel_width_m || 0.16;
      const wheelCenter = Math.round(tw / Math.max(0.05, sp)) % 2 === 0 ? 0 : sp / 2;
      const wheels = [-tw / 2, tw / 2].map((dx) => {
        const wx = wheelCenter + dx;
        if (Math.abs(wx) > W / 2) return '';
        const x1 = X(wx - ww / 2), x2 = X(wx + ww / 2), y0 = Y(z(wx));
        return `<rect x="${x1.toFixed(1)}" y="${(y0 - 14).toFixed(1)}" width="${Math.max(4, x2 - x1).toFixed(1)}" height="14" rx="2" fill="#2c3e50" opacity="0.75"><title>Thorvald wheel (${tw.toFixed(2)} m track)</title></rect>`;
      }).join('');
      const zt = pr.type === 'furrows' ? -h : h;
      const ann = h ? `<line x1="${X(0) + 24}" x2="${X(0) + 24}" y1="${Y(0)}" y2="${Y(zt)}" stroke="#333" stroke-dasharray="2 2"/>
        <text x="${X(0) + 28}" y="${(Y(0) + Y(zt)) / 2 + 4}" font-size="10" fill="#333">${h} m</text>` : '';
      svg.innerHTML = `<line x1="0" x2="360" y1="${Y(0)}" y2="${Y(0)}" stroke="#999" stroke-dasharray="3 3"/>
        <path d="${d}" fill="#8a6a4a" stroke="#5a4330"/>${plants}${wheels}${ann}
        <text x="180" y="88" font-size="10" text-anchor="middle" fill="#f3eee8">rows ${sp} m apart · Thorvald track ${tw.toFixed(2)} m</text>`;
    });
  }

  function guideControls(kind, i, item, title, sub) {
    const on = S.painting && S.sel && S.sel.kind === kind && S.sel.i === i;
    return section(title, sub, `
      <div class="row">
        <button class="${on ? 'on' : ''}" data-action="paint" data-kind="${kind}" data-i="${i}">${on ? 'Stop painting' : (item.density_guide ? 'Edit guide' : 'Paint guide')}</button>
        ${item.density_guide ? `<button class="ghost danger" data-action="clear-guide" data-kind="${kind}" data-i="${i}">Remove guide</button>` : '<span class="pill">uniform</span>'}
      </div>
      ${on ? `<div class="grid">
        <label>Brush</label><span class="seg"><button class="${brush.mode === 'add' ? 'on' : ''}" data-action="brush-mode" data-mode="add">+ more</button><button class="${brush.mode === 'remove' ? 'on' : ''}" data-action="brush-mode" data-mode="remove">− less</button></span>
        <label>Radius (m)</label><input type="number" min="1" step="1" value="${brush.radiusM}" data-brush="radiusM">
        <label>Strength</label><input type="range" min="0.05" max="1" step="0.05" value="${brush.strength}" data-brush="strength">
        <label>Fill all</label><span class="row" style="margin:0"><button data-action="brush-fill" data-v="255">100%</button><button data-action="brush-fill" data-v="128">50%</button><button data-action="brush-fill" data-v="0">0%</button></span>
      </div><p class="tip">Paint on the map (map dragging is off while painting). Green = more, dark = less.</p>` : ''}`);
  }

  // ---- weeds & pests

  function panelExtras() {
    const sp = S.spec;
    return `
      <h2>Weeds, stones &amp; pests</h2>
      <p class="hint">Placed at random from what you set; change the seed in step 5 for variants.</p>
      <h3>Scatter zones</h3>
      <p class="tip">Weeds, stones or other props, over the whole region or a drawn area.</p>
      ${sp.zones.map((z, i) => zoneCard(z, i)).join('')}
      <div class="row"><button data-action="add-zone">+ Zone</button></div>
      <h3>Pest outbreaks</h3>
      <p class="tip">Hotspots where plants get damaged (eaten leaves, yellowing) and visible pests sit on them.
        Every damaged plant and pest is saved with its position (pests.json / pests.npz) for identification datasets.</p>
      ${sp.pests.map((p, i) => pestCard(p, i)).join('')}
      <div class="row"><button data-action="add-pest" ${sp.fields.length ? '' : 'disabled title="add a field first"'}>+ Pest outbreak</button></div>`;
  }

  function zoneCard(z, i) {
    const p = `zones.${i}`;
    const selected = S.sel && S.sel.kind === 'zone' && S.sel.i === i;
    const area = z.polygon ? Geo.areaM2(z.polygon) : (S.spec.region ? S.spec.region.size_m[0] * S.spec.region.size_m[1] : 0);
    const where = { anywhere: 'anywhere', fields: 'in fields', outside_fields: 'outside fields', rows: 'on rows', corridors: 'between rows' }[z.where];
    let html = `<div class="card ${selected ? 'selected' : ''}">
      <div class="card-head" data-action="select" data-kind="zone" data-i="${i}">
        <span class="swatch" style="background:#ff5a5f"></span>
        <input class="name" type="text" value="${esc(z.name)}" data-action="rename" data-kind="zone" data-i="${i}">
        <span class="meta">${esc(Object.keys(z.assets).join(', '))} · ${where}</span>
      </div>`;
    if (selected) {
      html += `<div class="card-body">
        <div class="grid">
          <label>Where</label>${sel(`${p}.where`, [['anywhere', 'anywhere'], ['fields', 'inside fields'], ['outside_fields', 'outside fields'], ['rows', 'on crop rows'], ['corridors', 'between crop rows']])}
          <label>Density (per m²)</label>${num(`${p}.density_per_m2`, { step: 0.01, min: 0 })}
        </div>
        <p class="tip">≈ ${fmt(area * z.density_per_m2)} candidates over ${z.polygon ? 'the drawn area' : 'the whole region'} (before the “where” filter).</p>
        <div class="row"><button data-action="draw-poly" data-kind="zone" data-i="${i}">${z.polygon ? 'Redraw area' : 'Limit to an area'}</button>
          ${z.polygon ? `<button data-action="edit-poly">Edit corners</button><button data-action="zone-all" data-i="${i}">Whole region</button>` : ''}</div>
        ${section('What', '', mix(`${p}.assets`, ['weed', 'prop', 'crop']))}
        <details class="adv"><summary>Spacing &amp; size</summary><div class="grid">
          <label>Min spacing (m)</label>${num(`${p}.min_spacing_m`, { step: 0.05, min: 0 })}
          ${range(`${p}.scale`, 'Size ×', '')}
        </div></details>
        ${guideControls('zone', i, z, 'Density guide', 'paint where there are more or fewer')}
        <div class="row" style="margin-top:10px"><button class="ghost danger" data-action="delete" data-kind="zone" data-i="${i}">Delete zone</button></div>
      </div>`;
    }
    return html + '</div>';
  }

  function pestCard(pz, i) {
    const p = `pests.${i}`;
    const selected = S.sel && S.sel.kind === 'pest' && S.sel.i === i;
    const asset = S.assets.find((a) => a.name === pz.pest);
    let html = `<div class="card ${selected ? 'selected' : ''}">
      <div class="card-head" data-action="select" data-kind="pest" data-i="${i}">
        <span class="swatch" style="background:#e01e1e"></span>
        <input class="name" type="text" value="${esc(pz.name)}" data-action="rename" data-kind="pest" data-i="${i}">
        <span class="meta">${esc(pz.pest)} · ${pz.hotspots} hotspots</span>
      </div>`;
    if (selected) {
      const pestOpts = assetsOf('pest').map((a) => [a.name, `${a.name} — ${a.description}`]);
      html += `<div class="card-body">
        <div class="grid"><label>Pest</label>${sel(`${p}.pest`, pestOpts)}</div>
        ${asset ? `<p class="tip">${asset.habitat === 'ground' ? 'Lives on the ground next to plants.' : 'Sits on the leaves.'} Add your own pest model as a folder in farm/assets/ with <code>kind: pest</code>.</p>` : ''}
        ${section('Host fields', 'none ticked = every field', `<div class="chips">${S.spec.fields.map((f) => `<label><input type="checkbox" data-action="host" data-i="${i}" value="${esc(f.name)}" ${pz.hosts.includes(f.name) ? 'checked' : ''}> ${esc(f.name)}</label>`).join('')}</div>`)}
        ${section('Outbreak', '', `<div class="grid">
          <label>Hotspots</label>${num(`${p}.hotspots`, { step: 1, min: 0 })}
          ${range(`${p}.radius_m`, 'Hotspot radius')}
          <label>Infested at a hotspot centre</label>${slider(`${p}.incidence`, 0, 1, 0.05)}
          <label>Infested elsewhere</label>${slider(`${p}.background`, 0, 0.2, 0.005)}
          <label>Pests on a badly hit plant</label>${num(`${p}.pests_per_plant`, { step: 0.5, min: 0 })}
        </div>`)}
        ${section('Damage', 'at full severity; milder towards the hotspot edge', `<div class="grid">
          <label>Leaves eaten</label>${slider(`${p}.damage.defoliation`, 0, 1, 0.05)}
          <label>Yellowing</label>${slider(`${p}.damage.discoloration`, 0, 1, 0.05)}
        </div>`)}
        ${guideControls('pest', i, pz, 'Where outbreaks start', 'paint likely areas, e.g. field edges')}
        <div class="row" style="margin-top:10px"><button class="ghost danger" data-action="delete" data-kind="pest" data-i="${i}">Delete outbreak</button></div>
      </div>`;
    }
    return html + '</div>';
  }

  // ---- generate

  function panelGenerate() {
    const sp = S.spec;
    const pv = S.preview;
    let stats = '';
    if (pv && pv.id === sp.id && pv.stats) {
      const entries = Object.entries(pv.stats).filter(([k]) => !k.startsWith('_'));
      const fieldRows = entries.filter(([, v]) => 'plants' in v);
      const zoneRows = entries.filter(([, v]) => 'instances' in v);
      const pestRows = entries.filter(([, v]) => 'infested_plants' in v);
      stats = `<h3>Last preview ${S.layoutKey === JSON.stringify(sp) ? '' : '<span class="pill warn">outdated</span>'}</h3>
        <table class="stats"><tr><th>field</th><th>rows</th><th>plants</th><th>profile</th></tr>
        ${fieldRows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v.rows}</td><td>${fmt(v.plants)}</td><td>${esc(v.profile)}</td></tr>`).join('')}</table>
        ${zoneRows.length ? `<table class="stats"><tr><th>zone</th><th>instances</th></tr>${zoneRows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${fmt(v.instances)}</td></tr>`).join('')}</table>` : ''}
        ${pestRows.length ? `<table class="stats"><tr><th>outbreak</th><th>hotspots</th><th>damaged</th><th>pests</th></tr>${pestRows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v.hotspots}</td><td>${fmt(v.infested_plants)}</td><td>${fmt(v.pests)}</td></tr>`).join('')}</table>` : ''}
        <p>Vegetation ≈ <b>${fmt(pv.triangles / 1e6, 2)} M</b> triangles
          <span class="pill ${pv.triangles > 8e6 ? 'warn' : 'ok'}">${pv.triangles > 8e6 ? 'heavy for gz-sim' : 'ok'}</span></p>
        ${pv.triangles > 8e6 ? '<div class="notice">Many triangles make gz-sim slow. Increase plant spacing, shrink fields, or use lighter assets.</div>' : ''}`;
    }
    const built = S.built;
    return `
      <h2>Generate</h2>
      <p class="hint">The layout is random but reproducible: the same scenario and seed always give the same field.
        Change the seed for another variant of the same design.</p>
      <div class="grid">
        <label>Seed</label><span class="row" style="margin:0">${num('seed', { step: 1 })}<button data-action="random-seed" title="random seed">🎲</button></span>
        <label>Vegetation shadows</label><input type="checkbox" data-bind="world.vegetation_shadows" data-type="bool" ${sp.world && sp.world.vegetation_shadows ? 'checked' : ''} title="More realistic lighting for perception, heavier in gz-sim">
      </div>
      <div class="row" style="margin-top:10px">
        <button data-action="job" data-job="preview">Preview layout</button>
        <button class="primary" data-action="job" data-job="build">Build field + world</button>
      </div>
      ${stats}
      ${built ? `<h3>Built ${S.builtKey === JSON.stringify(sp) ? '' : '<span class="pill warn">scenario changed since</span>'}</h3>
        <p class="tip">${esc(built.field_dir)}<br>${esc(built.world)}<br>${fmt(built.rows)} rows, ${fmt(built.instances)} instances,
          ${fmt(built.terrain.triangles)} terrain triangles, ${built.seconds} s</p>
        ${(built.commands || []).map((c) => `<div class="cmd"><code>${esc(c)}</code><button class="small" data-action="copy" data-text="${esc(c)}">copy</button></div>`).join('')}` : ''}
      <details class="adv"><summary>What gets written</summary>
        <p class="tip"><code>farm/fields/${esc(sp.id)}/</code>: terrain + vegetation models, rows_centerline.yaml, terrain_heightmap.npz
        (with ridges/beds), georef.json, placements.npz (every plant), pests.json/pests.npz (hotspots, damaged plants, every pest),
        topdown.png/yaml; and <code>farm/worlds/${esc(sp.id)}.sdf</code>. Use it like any field: <code>farm.field=${esc(sp.id)}</code>.</p></details>`;
  }

  // ---------------------------------------------------------------- checklist

  function checks() {
    const sp = S.spec;
    if (!sp) return [];
    const area = sp.region ? sp.region.size_m[0] * sp.region.size_m[1] / 1e6 : 0;
    const terrainKey = JSON.stringify([sp.region, sp.sources, sp.terrain]);
    const fieldsOk = sp.fields.length && !incomplete();
    const cur = JSON.stringify(sp);
    return [
      { step: 'region', label: sp.region ? `Region ${regionSizeText()}` : 'Draw the region', st: sp.region ? (area > sp.limits.max_area_km2 ? 'warn' : 'ok') : 'todo' },
      { step: 'terrain', label: S.previewKey === terrainKey ? 'Terrain fetched' : 'Fetch & preview the terrain', st: S.previewKey === terrainKey ? 'ok' : 'todo' },
      { step: 'fields', label: sp.fields.length ? `${sp.fields.length} field${sp.fields.length > 1 ? 's' : ''}${fieldsOk ? '' : ' (one is unfinished)'}` : 'Add a field', st: fieldsOk ? 'ok' : (sp.fields.length ? 'warn' : 'todo') },
      { step: 'extras', label: `${sp.zones.length} zone${sp.zones.length === 1 ? '' : 's'}, ${sp.pests.length} outbreak${sp.pests.length === 1 ? '' : 's'} (optional)`, st: 'ok' },
      { step: 'generate', label: S.layoutKey === cur ? 'Layout previewed' : (S.layoutKey ? 'Preview is outdated' : 'Preview the layout'), st: S.layoutKey === cur ? 'ok' : (S.layoutKey ? 'warn' : 'todo') },
      { step: 'generate', label: S.builtKey === cur ? 'Built' : 'Build field + world', st: S.builtKey === cur ? 'ok' : 'todo' },
    ];
  }

  function renderChecklist() {
    const el = $('#checklist');
    const cs = checks();
    el.hidden = !cs.length;
    el.innerHTML = '<div class="head">Progress</div>' + cs.map((c) => `<button class="${c.st}" data-step="${c.step}"><span class="st">${c.st === 'ok' ? '✓' : c.st === 'warn' ? '!' : '○'}</span>${esc(c.label)}</button>`).join('');
    const done = new Set(cs.filter((c) => c.st === 'ok').map((c) => c.step));
    document.querySelectorAll('#steps button').forEach((b) => b.classList.toggle('done', done.has(b.dataset.step)));
  }
  $('#checklist').addEventListener('click', (e) => { const b = e.target.closest('button[data-step]'); if (b) setStep(b.dataset.step); });

  // ---------------------------------------------------------------- events

  const panel = $('#panel');
  panel.addEventListener('input', (e) => {
    const t = e.target;
    if (t.dataset.brush) { brush[t.dataset.brush] = Number(t.value); return; }
    if (t.dataset.local) { S[t.dataset.local] = Number(t.value); return; }
    if (t.dataset.bind && t.type === 'range') applyBind(t, false);
  });
  panel.addEventListener('change', (e) => {
    const t = e.target;
    if (t.dataset.brush || t.dataset.local) return;
    if (t.dataset.upload) { upload(t.dataset.upload, t.files[0]); return; }
    if (t.dataset.bind) { applyBind(t, t.type !== 'range'); return; }
    const a = t.dataset.action;
    if (a === 'mix-rename') {
      const m = getPath(S.spec, t.dataset.path);
      const out = {};
      for (const [k, v] of Object.entries(m)) out[k === t.dataset.old ? t.value : k] = v;
      setPath(S.spec, t.dataset.path, out);
      changed();
    } else if (a === 'mix-add' && t.value) {
      getPath(S.spec, t.dataset.path)[t.value] = 1.0;
      changed();
    } else if (a === 'rename') {
      const item = list(t.dataset.kind)[+t.dataset.i];
      const old = item.name;
      const name = t.value.trim().replace(/[^\w-]/g, '_') || old;
      item.name = name;
      if (t.dataset.kind === 'field') S.spec.pests.forEach((p) => { p.hosts = p.hosts.map((h) => (h === old ? name : h)); });
      changed();
    } else if (a === 'preset') {
      applyPreset(S.spec.fields[+t.dataset.i], t.value);
      changed();
    } else if (a === 'host') {
      const pz = S.spec.pests[+t.dataset.i];
      pz.hosts = [...panel.querySelectorAll(`input[data-action="host"][data-i="${t.dataset.i}"]:checked`)].map((x) => x.value);
      changed();
    }
  });

  function applyBind(t, rerender) {
    let v = t.value;
    const type = t.dataset.type;
    if (type === 'bool') {
      v = !!t.checked;
    } else if (type === 'num') {
      if (v === '') { if (t.dataset.bind.endsWith('base_width_m')) v = null; else return; } else v = Number(v);
    } else if (type === 'strnull') {
      v = v || null;
    }
    setPath(S.spec, t.dataset.bind, v);
    const out = panel.querySelector(`[data-out="${t.dataset.bind}"]`);
    if (out) out.textContent = v;
    if (t.dataset.bind.endsWith('bearing_deg')) {
      panel.querySelectorAll(`[data-bind="${t.dataset.bind}"]`).forEach((o) => { if (o !== t) o.value = v; });
      drawMap();
      changed(false);
      return;
    }
    if (t.dataset.bind.startsWith('region.')) { syncBbox(); drawMap(); refreshRegionInputs(); changed(false); return; }
    if (t.dataset.bind.includes('.profile.') || t.dataset.bind.endsWith('.rows.spacing_m')) paintProfiles();
    changed(rerender);
  }

  function applyPreset(f, key) {
    f.preset = key || null;
    const P = S.presets[key];
    if (!P) return;
    f.crop = clone(P.crop);
    Object.assign(f.rows, clone(P.rows));
    f.profile = Object.assign(clone(PROFILE_DEF), clone(P.profile || {}));
    if (P.ground !== undefined) f.ground = P.ground;
  }

  panel.addEventListener('click', async (e) => {
    const t = e.target.closest('[data-action]');
    if (!t || t.tagName === 'SELECT' || (t.tagName === 'INPUT' && t.type !== 'button')) return;
    if (t.disabled) return;
    const a = t.dataset.action;
    const kind = t.dataset.kind, i = t.dataset.i !== undefined ? +t.dataset.i : null;
    e.preventDefault();
    const f = S.sel && S.sel.kind === 'field' ? S.spec.fields[S.sel.i] : null;
    switch (a) {
      case 'goto': setStep(t.dataset.step); break;
      case 'draw-region': stopModes(false); startDraw('rect', { kind: 'region' }); break;
      case 'region-view': {
        const b = map.getBounds(), c = map.getCenter();
        const [w, h] = Geo.bboxSize([b.getWest(), b.getSouth(), b.getEast(), b.getNorth()]);
        S.spec.region = { center: [r7(c.lng), r7(c.lat)], size_m: [Math.round(w * 0.8), Math.round(h * 0.8)], rotation_deg: 0 };
        changed(); break;
      }
      case 'zoom-region': drawMap(true); setView('map'); break;
      case 'select':
        if (S.sel && S.sel.kind === kind && S.sel.i === i) return;
        stopModes(false); S.sel = { kind, i }; S.selRow = null; redraw(); break;
      case 'add-field': {
        const names = new Set(S.spec.fields.map((x) => x.name));
        let k = S.spec.fields.length; while (names.has(`field${k}`)) k++;
        const nf = { name: `field${k}`, preset: null, polygon: null, crop: {}, rows: clone(ROW_DEF), profile: clone(PROFILE_DEF),
          ground: null, ground_opacity: 0.85, density_guide: null };
        applyPreset(nf, Object.keys(S.presets)[0]);
        S.spec.fields.push(nf);
        stopModes(false);
        S.sel = { kind: 'field', i: S.spec.fields.length - 1 };
        S.selRow = null;
        redraw(); break;
      }
      case 'add-zone':
        S.spec.zones.push({ name: uniqueName('weeds'), polygon: null, assets: { [firstAsset('weed')]: 1.0 },
          density_per_m2: 0.05, min_spacing_m: 0.25, scale: [0.8, 1.2], where: 'corridors', density_guide: null });
        S.sel = { kind: 'zone', i: S.spec.zones.length - 1 };
        changed(); break;
      case 'add-pest':
        S.spec.pests.push({ name: uniqueName('outbreak'), pest: firstAsset('pest'), hosts: [], hotspots: 3, radius_m: [3, 8],
          incidence: 0.8, background: 0.01, pests_per_plant: 2, damage: { defoliation: 0.5, discoloration: 0.5 }, density_guide: null });
        S.sel = { kind: 'pest', i: S.spec.pests.length - 1 };
        changed(); break;
      case 'draw-poly':
        stopModes(false);
        if (kind === 'field' && !(S.spec.fields[i].rows.lines || []).length) S.spec.fields[i].rows.mode = 'generated';
        startDraw('poly', { kind, i }); renderPanel(); break;
      case 'edit-poly':
        setView('map');
        layers.items.eachLayer((l) => { if (l._farmsimEditable && l.editing) l.editing.enable(); });
        setHint('Drag the corners (click a midpoint to add one) · Esc when done'); break;
      case 'clear-outline': S.spec.fields[i].polygon = null; changed(); break;
      case 'zone-all': S.spec.zones[i].polygon = null; changed(); break;
      case 'trace': {
        if (S.tracing) { stopModes(); break; }
        stopModes(false);
        S.spec.fields[i].rows.mode = 'manual';
        S.sel = { kind: 'field', i };
        S.tracing = true;
        startDraw('line', { kind: 'row', i });
        renderPanel(); drawMap(); break;
      }
      case 'row-mode': {
        if (!f) break;
        if (t.dataset.mode === 'generated' && !f.polygon) {
          f.rows.mode = 'generated'; stopModes(false); startDraw('poly', { kind: 'field', i: S.sel.i }); renderPanel(); break;
        }
        f.rows.mode = t.dataset.mode; S.selRow = null; changed(); break;
      }
      case 'convert-rows': await convertRows(i); break;
      case 'row-edit':
        setView('map');
        layers.rows.eachLayer((l) => { if (l._farmsimRow && l.editing) l.editing.enable(); });
        setHint('Drag the row points (click a midpoint to add one) · Esc when done'); break;
      case 'row-copy': {
        if (!f || S.selRow === null) break;
        const n = Math.max(1, Math.min(200, S.copyN || 1));
        let line = f.rows.lines[S.selRow];
        const side = +t.dataset.side;
        for (let k = 0; k < n; k++) {
          line = Geo.offsetLine(line, side * f.rows.spacing_m);
          f.rows.lines.push(line);
        }
        S.selRow = f.rows.lines.length - 1;
        changed(); break;
      }
      case 'row-delete': deleteRow(); break;
      case 'rows-clear':
        if (!confirm('Delete all rows of this field?')) return;
        S.spec.fields[i].rows.lines = null; S.selRow = null; changed(); break;
      case 'profile': setPath(S.spec, t.dataset.path, t.dataset.value); changed(); break;
      case 'delete':
        if (list(kind)[i].polygon || (kind === 'field' && list(kind)[i].rows.lines)) {
          if (!confirm(`Delete ${kind} “${list(kind)[i].name}”?`)) return;
        }
        stopModes(false);
        if (kind === 'field') { const nm = S.spec.fields[i].name; S.spec.pests.forEach((p) => { p.hosts = p.hosts.filter((h) => h !== nm); }); }
        list(kind).splice(i, 1); S.sel = null; S.selRow = null; changed(); break;
      case 'mix-remove': {
        const m = getPath(S.spec, t.dataset.path);
        if (Object.keys(m).length <= 1) { showError('Keep at least one asset in the mix.'); return; }
        delete m[t.dataset.name]; changed(); break;
      }
      case 'set': setPath(S.spec, t.dataset.path, t.dataset.value || null); changed(); break;
      case 'paint': await togglePaint(kind, i); break;
      case 'clear-guide':
        list(kind)[i].density_guide = null;
        if (S.painting) { S.painting = false; brush.hide(); }
        changed(); break;
      case 'brush-mode': brush.mode = t.dataset.mode; renderPanel(); break;
      case 'brush-fill': brush.fill(+t.dataset.v); break;
      case 'random-seed': S.spec.seed = Math.floor(Math.random() * 1e6); changed(); break;
      case 'job': runJob(t.dataset.job); break;
      case 'pick-upload': panel.querySelector(`[data-upload="${t.dataset.for}"]`).click(); break;
      case 'copy': navigator.clipboard.writeText(t.dataset.text); flash(t, 'copied'); break;
      default: break;
    }
  });

  function deleteRow() {
    const f = selItem();
    if (!f || S.selRow === null || !f.rows.lines) return;
    f.rows.lines.splice(S.selRow, 1);
    if (!f.rows.lines.length) f.rows.lines = null;
    S.selRow = f.rows.lines && f.rows.lines.length ? Math.min(S.selRow, f.rows.lines.length - 1) : null;
    changed();
  }

  async function convertRows(i) {
    const f = S.spec.fields[i];
    if (f.rows.lines && f.rows.lines.length && !confirm('Replace the traced rows of this field with the generated ones?')) return;
    try {
      const res = await api('POST', '/api/rows/generate', { spec: S.spec, field: f.name });
      f.rows.lines = res.lines;
      f.rows.mode = 'manual';
      S.selRow = null;
      changed();
      setHint(`${res.lines.length} rows are now editable: click one to select it`);
      setTimeout(() => setHint(null), 4000);
    } catch (e) { showError(e.message); }
  }

  function uniqueName(prefix) {
    const names = new Set([...S.spec.fields, ...S.spec.zones, ...S.spec.pests].map((x) => x.name));
    for (let k = 0; ; k++) { const n = `${prefix}${k}`; if (!names.has(n)) return n; }
  }
  // light placeholders first (acanthus is a 4.8k-triangle mesh)
  const PREFERRED = { weed: 'weed_rosette', pest: 'potato_beetle', crop: 'potato', prop: 'rock_small' };
  const firstAsset = (kind) => (S.assets.find((a) => a.name === PREFERRED[kind] && a.kind === kind)
    || assetsOf(kind)[0] || S.assets[0] || { name: 'wheat' }).name;

  async function togglePaint(kind, i) {
    if (S.painting && S.sel && S.sel.kind === kind && S.sel.i === i) {
      S.painting = false; brush.hide(); setHint(null); redraw(); return;
    }
    stopModes(false);
    S.sel = { kind, i };
    const item = list(kind)[i];
    const gname = `${kind}_${item.name}`.replace(/[^A-Za-z0-9_-]/g, '_');
    const url = item.density_guide ? `/api/scenarios/${S.spec.id}/guides/${item.density_guide.replace(/^guides\//, '').replace(/\.png$/, '')}.png` : null;
    await brush.load(S.spec.bbox, url, kind === 'pest' ? 128 : 255);
    brush.onCommit = async (dataUrl, bbox) => {
      try {
        const res = await api('PUT', `/api/scenarios/${S.spec.id}/guides/${gname}`, { png_base64: dataUrl, bbox });
        if (item.density_guide !== res.path) { item.density_guide = res.path; changed(false); renderPanel(); }
      } catch (err) { showError(err.message); }
    };
    S.painting = true;
    setView('map');
    brush.show();
    brush.setActive(true);
    setHint('Painting: drag on the map · Esc to stop');
    redraw();
    if (!item.density_guide) brush._commit();
  }

  async function upload(which, file) {
    if (!file) return;
    const fd = new FormData();
    fd.append('file', file);
    setSave(`uploading ${file.name}…`);
    try {
      const res = await api('POST', `/api/scenarios/${S.spec.id}/upload`, fd);
      S.spec.sources[which === 'dem' ? 'dem' : 'imagery'] = res.source;
      changed();
    } catch (e) { showError(e.message); setSave('upload failed', true); }
  }

  // ---------------------------------------------------------------- jobs

  async function runJob(action) {
    clearTimeout(S.saveTimer);
    if (!(await save())) { showError(`${$('#save-state').textContent}. Fix it before generating.`); return; }
    const key = JSON.stringify(S.spec);
    const terrainKey = JSON.stringify([S.spec.region, S.spec.sources, S.spec.terrain]);
    panel.querySelectorAll('[data-action="job"]').forEach((b) => { b.disabled = true; });
    const logEl = $('#log-body');
    $('#log').hidden = false;
    $('#log-title').textContent = `${action} ${S.spec.id}…`;
    logEl.textContent = '';
    let job;
    try { job = await api('POST', '/api/jobs', { action, scenario: S.spec.id }); } catch (e) { showError(e.message); finishJob(); return; }
    S.activeJobId = job.id;
    $('#log-cancel').hidden = false;
    let since = 0;
    const poll = async () => {
      let st;
      try { st = await api('GET', `/api/jobs/${job.id}?since=${since}`); } catch (e) { showError(e.message); finishJob(); return; }
      if (st.log.length) { logEl.textContent += `${st.log.join('\n')}\n`; logEl.scrollTop = logEl.scrollHeight; }
      since = st.log_len;
      if (st.status === 'done') {
        $('#log-title').textContent = `${action} ${S.spec.id}: done`;
        onJobDone(action, st.result, key, terrainKey);
        finishJob();
        return;
      }
      if (st.status === 'cancelled') {
        $('#log-title').textContent = `${action} ${S.spec.id}: cancelled`;
        finishJob();
        return;
      }
      if (st.status === 'error') {
        $('#log-title').textContent = `${action} ${S.spec.id}: failed`;
        showError(st.error);
        finishJob();
        return;
      }
      setTimeout(poll, 600);
    };
    poll();
  }

  function finishJob() {
    S.activeJobId = null;
    $('#log-cancel').hidden = true;
    panel.querySelectorAll('[data-action="job"]').forEach((b) => { b.disabled = false; });
  }

  let view3d = null;
  function onJobDone(action, result, key, terrainKey) {
    showError(null);
    if (action === 'fetch') {
      S.previewKey = terrainKey;
      renderPanel();
    } else if (action === 'preview') {
      S.preview = result;
      S.previewKey = terrainKey;
      S.layoutKey = key;
      drawPreview(result);
      const img = $('#layout-img');
      img.src = result.layout_image; img.hidden = false; $('#layout-empty').hidden = true;
      $('#view3d-empty').hidden = true;
      setView('3d');
      if (!view3d) view3d = new View3D($('#view3d'));
      view3d.load(result);
      view3d.setVisible($('#show-plants').checked, $('#show-rows').checked);
      renderPanel();
    } else if (action === 'build') {
      S.built = result;
      S.builtKey = key;
      S.previewKey = terrainKey;
      renderPanel();
    }
  }

  $('#log-close').addEventListener('click', () => { $('#log').hidden = true; });
  $('#log-cancel').addEventListener('click', async () => {
    if (!S.activeJobId) return;
    try { await api('POST', `/api/jobs/${S.activeJobId}/cancel`); } catch (e) { showError(e.message); }
  });
  $('#z-scale').addEventListener('input', (e) => { $('#z-scale-out').textContent = e.target.value; if (view3d) view3d.setZScale(+e.target.value); });
  $('#show-plants').addEventListener('change', () => view3d && view3d.setVisible($('#show-plants').checked, $('#show-rows').checked));
  $('#show-rows').addEventListener('change', () => view3d && view3d.setVisible($('#show-plants').checked, $('#show-rows').checked));

  // ---------------------------------------------------------------- steps / views

  function setStep(step) {
    if (S.step !== step) stopModes(false);
    S.step = step;
    document.querySelectorAll('#steps button').forEach((b) => b.classList.toggle('active', b.dataset.step === step));
    if (S.spec) {
      if (step === 'fields' && (!S.sel || S.sel.kind !== 'field') && S.spec.fields.length) S.sel = { kind: 'field', i: 0 };
      if (step === 'extras' && S.sel && S.sel.kind === 'field') S.sel = null;
    }
    redraw();
  }
  $('#steps').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) setStep(b.dataset.step); });

  function setView(v) {
    S.view = v;
    document.querySelectorAll('#views button').forEach((b) => b.classList.toggle('active', b.dataset.view === v));
    $('#map').hidden = v !== 'map';
    cursorEl.hidden = v !== 'map';
    $('#view3d').hidden = v !== '3d';
    $('#viewlayout').hidden = v !== 'layout';
    if (v === 'map') setTimeout(() => map.invalidateSize(), 0);
    if (v === '3d' && view3d) setTimeout(() => view3d.resize(), 0);
  }
  $('#views').addEventListener('click', (e) => { const b = e.target.closest('button[data-view]'); if (b) setView(b.dataset.view); });

  // ---------------------------------------------------------------- scenarios

  async function refreshScenarioList(selectId) {
    const items = await api('GET', '/api/scenarios');
    const sel = $('#scenario-select');
    sel.innerHTML = items.length ? items.map((s) => `<option value="${esc(s.id)}">${esc(s.id)}${s.built ? ' ✓' : ''}</option>`).join('')
      : '<option value="">(none yet)</option>';
    const id = selectId || localGet('studio.scenario') || (items[0] && items[0].id);
    if (id && items.some((s) => s.id === id)) { sel.value = id; await openScenario(id); } else { S.spec = null; renderPanel(); }
  }

  async function openScenario(id) {
    stopModes(false);
    S.spec = await api('GET', `/api/scenarios/${id}`);
    if (!S.spec.region) {     // older scenarios: turn the bbox into an editable region
      const b = S.spec.bbox, [w, h] = Geo.bboxSize(b);
      S.spec.region = { center: [r7((b[0] + b[2]) / 2), r7((b[1] + b[3]) / 2)], size_m: [Math.round(w), Math.round(h)], rotation_deg: 0 };
      syncBbox();
    }
    S.sel = S.spec.fields.length ? { kind: 'field', i: 0 } : null;
    S.selRow = null;
    S.preview = null; S.previewKey = null; S.layoutKey = null; S.built = null; S.builtKey = null;
    S.history = [JSON.stringify(S.spec)]; S.hidx = 0; undoButtons();
    layers.preview.clearLayers();
    localSet('studio.scenario', id);
    setSave('saved');
    showError(null);
    renderPanel();
    drawMap(true);
  }
  $('#scenario-select').addEventListener('change', (e) => e.target.value && openScenario(e.target.value));

  $('#btn-new').addEventListener('click', async () => {
    const id = (prompt('Name for the new scenario (letters, digits, _ or -). It names the field folder and the world:', '') || '').trim();
    if (!id) return;
    const c = map.getCenter();
    try {
      await api('POST', `/api/scenarios/${encodeURIComponent(id)}`, {
        region: { center: [r7(c.lng), r7(c.lat)], size_m: [200, 150], rotation_deg: 0 },
        zones: [{ name: 'weeds', assets: { [firstAsset('weed')]: 1.0 }, density_per_m2: 0.03, where: 'corridors' }],
      });
      await refreshScenarioList(id);
      setStep('region');
      setHint('Drag the handles to fit the region to your area');
      setTimeout(() => setHint(null), 5000);
    } catch (e) { showError(e.message); }
  });

  $('#btn-dup').addEventListener('click', async () => {
    if (!S.spec) return;
    const id = (prompt(`Duplicate "${S.spec.id}" as:`, `${S.spec.id}_copy`) || '').trim();
    if (!id) return;
    try {
      await api('POST', `/api/scenarios/${encodeURIComponent(S.spec.id)}/duplicate`, { new_id: id });
      await refreshScenarioList(id);
    } catch (e) { showError(e.message); }
  });

  $('#btn-ren').addEventListener('click', async () => {
    if (!S.spec) return;
    const id = (prompt(`Rename "${S.spec.id}" to:`, S.spec.id) || '').trim();
    if (!id || id === S.spec.id) return;
    try {
      await api('POST', `/api/scenarios/${encodeURIComponent(S.spec.id)}/rename`, { new_id: id });
      await refreshScenarioList(id);
    } catch (e) { showError(e.message); }
  });

  $('#btn-del').addEventListener('click', async () => {
    if (!S.spec) return;
    if (!confirm(`Delete scenario "${S.spec.id}" and its guides/uploads?`)) return;
    const delBuilt = confirm('Also remove the built field/world in farm/fields/ if it was generated?');
    try {
      await api('DELETE', `/api/scenarios/${encodeURIComponent(S.spec.id)}?delete_built=${delBuilt}`);
      await refreshScenarioList();
    } catch (e) { showError(e.message); }
  });

  // ---------------------------------------------------------------- go to / search

  function goTo(lat, lon) {
    map.setView([lat, lon], Math.max(map.getZoom(), 17));
    setView('map');
    layers.marks.clearLayers();
    const m = L.circleMarker([lat, lon], { radius: 9, color: '#ff2d55', weight: 3, fillOpacity: 0.2 }).addTo(layers.marks);
    if (S.spec) {
      const box = document.createElement('div');
      box.innerHTML = `<b>${lat.toFixed(6)}, ${lon.toFixed(6)}</b><br>`;
      const b = document.createElement('button');
      b.textContent = 'Move the region here';
      b.onclick = () => { S.spec.region.center = [r7(lon), r7(lat)]; map.closePopup(); setStep('region'); changed(); };
      box.appendChild(b);
      m.bindPopup(box).openPopup();
    }
  }

  $('#goto-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const c = Geo.parseCoords($('#goto-input').value);
    if (!c) {
      showError('Could not read the coordinates. Use "lat, lon" (e.g. -22.9035, -47.0616), degrees like 22°54\'S 47°03\'W, or paste a Google Maps link.');
      return;
    }
    showError(null);
    goTo(c[0], c[1]);
  });

  $('#search-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const q = $('#search-input').value.trim();
    const box = $('#search-results');
    if (!q) { box.hidden = true; return; }
    const c = Geo.parseCoords(q);
    if (c) { goTo(c[0], c[1]); box.hidden = true; return; }
    try {
      const r = await fetch(`https://nominatim.openstreetmap.org/search?format=json&limit=6&q=${encodeURIComponent(q)}`);
      const items = await r.json();
      box.innerHTML = items.length ? items.map((it, k) => `<button type="button" data-k="${k}">${esc(it.display_name)}</button>`).join('') : '<button type="button" disabled>No results</button>';
      box.hidden = false;
      box.onclick = (ev) => {
        const b = ev.target.closest('button[data-k]');
        if (!b) return;
        const it = items[+b.dataset.k];
        if (it.boundingbox) {
          const bb = it.boundingbox.map(Number);
          map.fitBounds([[bb[0], bb[2]], [bb[1], bb[3]]], { maxZoom: 17 });
        } else map.setView([+it.lat, +it.lon], 17);
        box.hidden = true;
        setView('map');
      };
    } catch (err) { showError(`Search failed: ${err.message}`); }
  });
  document.addEventListener('click', (e) => { if (!e.target.closest('#search-form')) $('#search-results').hidden = true; });

  $('#btn-help').addEventListener('click', () => $('#help').showModal());

  // ---------------------------------------------------------------- utils / boot

  function localGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
  function localSet(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } }

  (async () => {
    try {
      [S.assets, S.sources, S.presets, S.robot] = await Promise.all([
        api('GET', '/api/assets'), api('GET', '/api/sources'), api('GET', '/api/presets'), api('GET', '/api/robot'),
      ]);
      await refreshScenarioList();
      if (!localGet('studio.helpSeen')) { $('#help').showModal(); localSet('studio.helpSeen', '1'); }
    } catch (e) { showError(e.message); }
  })();
})();
