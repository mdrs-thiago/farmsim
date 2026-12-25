// 3D preview of a scenegen preview bundle: textured heightfield, one
// InstancedMesh per asset (cone / rock stand-ins, coloured like the asset),
// rows as lines. z-up, local metres, centred on the terrain.
class View3D {
  constructor(el) {
    this.el = el;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    if ('sRGBEncoding' in THREE) this.renderer.outputEncoding = THREE.sRGBEncoding;
    el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xb9cde0);
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.1, 20000);
    this.camera.up.set(0, 0, 1);
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x667766, 0.9));
    const sun = new THREE.DirectionalLight(0xffffff, 0.65);
    sun.position.set(-0.5, -0.3, 1);
    this.scene.add(sun);
    this.world = new THREE.Group();
    this.scene.add(this.world);
    this.plants = new THREE.Group();
    this.rows = new THREE.Group();
    this.zScale = 1;
    new ResizeObserver(() => this.resize()).observe(el);
    const loop = () => {
      requestAnimationFrame(loop);
      if (this.el.offsetParent === null) return;
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    };
    loop();
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setZScale(s) {
    this.zScale = s;
    this.world.scale.z = s;
  }

  clear() {
    for (const g of [this.world, this.plants, this.rows]) {
      while (g.children.length) {
        const c = g.children.pop();
        if (c.geometry) c.geometry.dispose();
        if (c.material) { if (c.material.map) c.material.map.dispose(); c.material.dispose(); }
      }
    }
  }

  load(bundle) {
    this.clear();
    const g = bundle.grid;
    const cx = (g.x0 + g.x1) / 2, cy = (g.y0 + g.y1) / 2;
    this.center = [cx, cy];
    this.grid = g;
    const wx = g.x1 - g.x0, wy = g.y1 - g.y0;
    const geom = new THREE.PlaneGeometry(wx, wy, g.nx - 1, g.ny - 1);
    const pos = geom.attributes.position;
    // PlaneGeometry rows go from +y (top) to -y; heights are south-first
    for (let iy = 0; iy < g.ny; iy++) {
      for (let ix = 0; ix < g.nx; ix++) {
        pos.setZ(iy * g.nx + ix, g.heights[(g.ny - 1 - iy) * g.nx + ix]);
      }
    }
    if (bundle.region_local) {
      // keep only the cells inside the (rotated) region; the envelope around it is not simulated
      const poly = bundle.region_local;
      const inside = (x, y) => {
        let c = false;
        for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
          const [xi, yi] = poly[i], [xj, yj] = poly[j];
          if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) c = !c;
        }
        return c;
      };
      const idx = geom.index.array, keep = [];
      for (let t = 0; t < idx.length; t += 3) {
        const a = idx[t], b = idx[t + 1], c = idx[t + 2];
        const x = (pos.getX(a) + pos.getX(b) + pos.getX(c)) / 3 + cx, y = (pos.getY(a) + pos.getY(b) + pos.getY(c)) / 3 + cy;
        if (inside(x, y)) keep.push(a, b, c);
      }
      geom.setIndex(keep);
    }
    geom.computeVertexNormals();
    const tex = new THREE.TextureLoader().load(bundle.texture);
    tex.anisotropy = 8;
    if ('sRGBEncoding' in THREE) tex.encoding = THREE.sRGBEncoding;
    const terrain = new THREE.Mesh(geom, new THREE.MeshLambertMaterial({ map: tex }));
    this.world.add(terrain);

    for (const [name, a] of Object.entries(bundle.assets || {})) {
      const n = a.scale.length;
      if (!n) continue;
      const h = Math.max(0.05, a.height_m || 0.3);
      let ag;
      if (a.kind === 'pest') {
        // real pests are ~1 cm: drawn as 6 cm red balls so outbreaks are visible here
        ag = new THREE.SphereGeometry(0.03, 6, 4);
      } else if (a.kind === 'prop') {
        ag = new THREE.DodecahedronGeometry(Math.max(0.05, h * 0.8), 0);
        ag.scale(1, 1, 0.6);
      } else {
        ag = new THREE.ConeGeometry(Math.max(0.04, h * 0.3), h, 5);
        ag.rotateX(Math.PI / 2);
        ag.translate(0, 0, h / 2);
      }
      const base = a.kind === 'pest' ? new THREE.Color(0.88, 0.1, 0.1) : new THREE.Color(a.color[0], a.color[1], a.color[2]);
      const sick = new THREE.Color(0.6, 0.41, 0.11);
      const mesh = new THREE.InstancedMesh(ag, new THREE.MeshLambertMaterial({ color: 0xffffff }), n);
      const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3();
      const c = new THREE.Color();
      for (let i = 0; i < n; i++) {
        p.set(a.xyz[3 * i] - cx, a.xyz[3 * i + 1] - cy, a.xyz[3 * i + 2]);
        s.setScalar(a.kind === 'pest' ? 1 : a.scale[i]);
        m.compose(p, q, s);
        mesh.setMatrixAt(i, m);
        const sev = a.severity ? a.severity[i] : 0;
        c.copy(base).lerp(sick, Math.min(1, sev * 1.2));
        mesh.setColorAt(i, c);
      }
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.name = name;
      this.plants.add(mesh);
    }
    this.world.add(this.plants);

    const rowMat = new THREE.LineBasicMaterial({ color: 0xf2c200 });
    for (const r of bundle.rows_local || []) {
      const pts = r.map(([x, y]) => new THREE.Vector3(x - cx, y - cy, this.heightAt(x, y) + 0.05));
      this.rows.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), rowMat));
    }
    this.world.add(this.rows);
    this.world.position.set(0, 0, -bundle.z_range[0]);
    this.world.scale.z = this.zScale;

    const span = Math.max(wx, wy);
    this.camera.near = span / 2000;
    this.camera.far = span * 20;
    this.camera.updateProjectionMatrix();
    this.camera.position.set(-span * 0.15, -span * 0.85, span * 0.55);
    this.controls.target.set(0, 0, 0);
    this.resize();
  }

  heightAt(x, y) {
    const g = this.grid;
    const fx = Math.min(Math.max((x - g.x0) / (g.x1 - g.x0) * (g.nx - 1), 0), g.nx - 1);
    const fy = Math.min(Math.max((y - g.y0) / (g.y1 - g.y0) * (g.ny - 1), 0), g.ny - 1);
    return g.heights[Math.round(fy) * g.nx + Math.round(fx)];
  }

  setVisible(plants, rows) {
    this.plants.visible = plants;
    this.rows.visible = rows;
  }
}
