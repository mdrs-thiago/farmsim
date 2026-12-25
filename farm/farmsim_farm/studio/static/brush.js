// Density guides: a grayscale canvas over the scenario's lon/lat bbox
// (white = full density, black = none), painted with a soft brush on the
// map and saved as guides/<name>.png. scenegen.layout.Guide reads the same
// mapping (linear in lon/lat), so what you paint is what the layout uses.
class GuideBrush {
  constructor(map) {
    this.map = map;
    this.canvas = document.createElement('canvas');
    this.view = document.createElement('canvas');
    this.overlay = null;
    this.bbox = null;
    this.active = false;
    this.mode = 'add';       // add | remove
    this.radiusM = 10;
    this.strength = 0.35;
    this.onCommit = null;    // called with (pngDataUrl, bbox) after each stroke
    this._down = false;
    this._raf = 0;
    this._hist = [];
    this._hidx = -1;
    map.on('mousedown', (e) => this._start(e));
    map.on('mousemove', (e) => this._move(e));
    map.on('mouseup', () => this._end());
    map.getContainer().addEventListener('mouseleave', () => this._end());
  }

  async load(bbox, url, fill = 255) {
    this.bbox = bbox.slice();
    let imgBlobUrl = null;
    if (url) {
      try {
        const r = await fetch(url + (url.includes('?') ? '&' : '?') + 't=' + Date.now());
        if (r.ok) {
          const hdr = r.headers.get('X-Guide-Bbox');
          if (hdr) {
            const parsed = JSON.parse(hdr);
            if (Array.isArray(parsed) && parsed.length === 4) this.bbox = parsed;
          }
          imgBlobUrl = URL.createObjectURL(await r.blob());
        }
      } catch { /* fallback to blank */ }
    }
    const [wm, hm] = Geo.bboxSize(this.bbox);
    const long = 1024;
    this.canvas.width = Math.max(16, Math.round(long * wm / Math.max(wm, hm)));
    this.canvas.height = Math.max(16, Math.round(long * hm / Math.max(wm, hm)));
    this.view.width = this.canvas.width;
    this.view.height = this.canvas.height;
    const ctx = this.canvas.getContext('2d');
    ctx.fillStyle = `rgb(${fill},${fill},${fill})`;
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    if (imgBlobUrl) {
      await new Promise((resolve) => {
        const img = new Image();
        img.onload = () => { ctx.drawImage(img, 0, 0, this.canvas.width, this.canvas.height); URL.revokeObjectURL(imgBlobUrl); resolve(); };
        img.onerror = () => { URL.revokeObjectURL(imgBlobUrl); resolve(); };
        img.src = imgBlobUrl;
      });
    }
    this._hist = [ctx.getImageData(0, 0, this.canvas.width, this.canvas.height)];
    this._hidx = 0;
    this._render();
  }

  _pushHistory() {
    const ctx = this.canvas.getContext('2d');
    this._hist = this._hist.slice(0, this._hidx + 1);
    this._hist.push(ctx.getImageData(0, 0, this.canvas.width, this.canvas.height));
    if (this._hist.length > 40) this._hist.shift();
    this._hidx = this._hist.length - 1;
  }

  undo() {
    if (this._hidx <= 0) return false;
    this._hidx--;
    this.canvas.getContext('2d').putImageData(this._hist[this._hidx], 0, 0);
    this._render();
    this._commit();
    return true;
  }

  redo() {
    if (this._hidx >= this._hist.length - 1) return false;
    this._hidx++;
    this.canvas.getContext('2d').putImageData(this._hist[this._hidx], 0, 0);
    this._render();
    this._commit();
    return true;
  }

  show() {
    const b = this.bbox;
    const bounds = [[b[1], b[0]], [b[3], b[2]]];
    if (!this.overlay) {
      this.overlay = L.imageOverlay(this.view.toDataURL(), bounds, { opacity: 1, interactive: false, zIndex: 450 });
    } else {
      this.overlay.setBounds(L.latLngBounds(bounds));
    }
    this.overlay.addTo(this.map);
    this._render();
  }

  hide() {
    if (this.overlay) this.map.removeLayer(this.overlay);
    this.setActive(false);
  }

  setActive(on) {
    this.active = on;
    if (on) this.map.dragging.disable(); else this.map.dragging.enable();
    this.map.getContainer().style.cursor = on ? 'crosshair' : '';
  }

  fill(v) {
    const ctx = this.canvas.getContext('2d');
    ctx.fillStyle = `rgb(${v},${v},${v})`;
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this._pushHistory();
    this._render();
    this._commit();
  }

  _px(latlng) {
    const b = this.bbox;
    return [(latlng.lng - b[0]) / (b[2] - b[0]) * this.canvas.width,
            (b[3] - latlng.lat) / (b[3] - b[1]) * this.canvas.height];
  }

  _dab(latlng) {
    const [x, y] = this._px(latlng);
    const [wm] = Geo.bboxSize(this.bbox);
    const r = Math.max(1, this.radiusM / wm * this.canvas.width);
    const ctx = this.canvas.getContext('2d');
    const c = this.mode === 'add' ? '255,255,255' : '0,0,0';
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, `rgba(${c},${this.strength})`);
    g.addColorStop(1, `rgba(${c},0)`);
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
    if (!this._raf) this._raf = requestAnimationFrame(() => { this._raf = 0; this._render(); });
  }

  _start(e) {
    if (!this.active) return;
    this._down = true;
    this._dab(e.latlng);
  }
  _move(e) { if (this.active && this._down) this._dab(e.latlng); }
  _end() {
    if (!this._down) return;
    this._down = false;
    this._pushHistory();
    this._render();
    this._commit();
  }
  _commit() { if (this.onCommit) this.onCommit(this.canvas.toDataURL('image/png'), this.bbox); }

  // gray -> green tint where dense, dark veil where sparse
  _render() {
    const w = this.canvas.width, h = this.canvas.height;
    if (!w || !h) return;
    const src = this.canvas.getContext('2d').getImageData(0, 0, w, h).data;
    const vctx = this.view.getContext('2d');
    const out = vctx.createImageData(w, h);
    const d = out.data;
    for (let i = 0; i < src.length; i += 4) {
      const v = src[i] / 255;
      d[i] = 40 * v; d[i + 1] = 210 * v; d[i + 2] = 90 * v;
      d[i + 3] = 150 * (1 - v) + 70 * v;
    }
    vctx.putImageData(out, 0, 0);
    if (this.overlay) this.overlay.setUrl(this.view.toDataURL());
  }
}
