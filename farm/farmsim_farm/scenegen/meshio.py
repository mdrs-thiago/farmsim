"""
meshio.py -- the little mesh plumbing scenegen needs.

Meshes are handled as `Part`s: one material each (a flat colour and/or a
texture). An asset (any format trimesh reads: obj, stl, dae, glb, ply) loads
into a list of parts; `bake_instances` copies a part to many poses in one
vectorised step, so a field with tens of thousands of plants becomes a few
static OBJ meshes instead of tens of thousands of gz models (gz-sim's cost is
per model/visual, not per triangle). `write_obj` writes parts as one OBJ
with an MTL, the format gz-sim and the existing ODM terrain meshes use.
"""

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Material:
    name: str
    kd: tuple = (0.6, 0.6, 0.6)
    texture: Path = None


@dataclass
class Part:
    vertices: np.ndarray            # (N, 3) float
    faces: np.ndarray               # (M, 3) int
    material: Material
    uv: np.ndarray = None           # (N, 2) or None
    normals: np.ndarray = None      # (N, 3) or None
    extra: dict = field(default_factory=dict)

    def with_normals(self):
        if self.normals is None:
            self.normals = vertex_normals(self.vertices, self.faces)
        return self


def vertex_normals(v, f):
    n = np.zeros_like(v, dtype=np.float64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n /= np.where(ln > 0, ln, 1.0)
    n[ln[:, 0] == 0] = (0.0, 0.0, 1.0)
    return n


def double_sided(part):
    """Leaves and blades are single sheets; gz culls back faces, so add a
    flipped copy with flipped normals."""
    part.with_normals()
    n = len(part.vertices)
    v = np.concatenate([part.vertices, part.vertices])
    f = np.concatenate([part.faces, part.faces[:, ::-1] + n])
    nn = np.concatenate([part.normals, -part.normals])
    uv = None if part.uv is None else np.concatenate([part.uv, part.uv])
    return Part(v, f, part.material, uv, nn)


def load_parts(path, scale=1.0, up='z', default_kd=(0.4, 0.6, 0.3), name='asset'):
    """Any trimesh-readable mesh -> list of Parts in metres, z up."""
    import trimesh
    scene = trimesh.load(str(path), force='scene', process=False)
    parts = []
    geoms = scene.dump() if hasattr(scene, 'dump') else [scene]
    for gi, g in enumerate(geoms):
        if not hasattr(g, 'faces') or len(g.faces) == 0:
            continue
        v = np.asarray(g.vertices, np.float64) * scale
        if up == 'y':      # y-up (glTF, many DCC exports) -> z-up: (x, y, z) -> (x, -z, y)
            v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
        f = np.asarray(g.faces, np.int64)
        uv, kd, tex = None, tuple(default_kd), None
        vis = getattr(g, 'visual', None)
        if vis is not None and getattr(vis, 'kind', None) == 'texture':
            if getattr(vis, 'uv', None) is not None and len(vis.uv) == len(v):
                uv = np.asarray(vis.uv, np.float64)
            mat = vis.material
            img = getattr(mat, 'image', None) or getattr(mat, 'baseColorTexture', None)
            if img is not None and uv is not None:
                tex = img   # PIL image, saved by write_obj
            col = getattr(mat, 'main_color', None)
            if col is not None:
                kd = tuple(float(c) / 255.0 for c in col[:3])
        elif vis is not None and getattr(vis, 'kind', None) in ('face', 'vertex'):
            cols = vis.face_colors if vis.kind == 'face' else vis.vertex_colors
            kd = tuple(float(c) / 255.0 for c in np.asarray(cols)[:, :3].mean(axis=0))
        parts.append(Part(v, f, Material(f'{name}_{gi}', kd, tex), uv))
    if not parts:
        raise ValueError(f'{path}: no triangles')
    return parts


def bake_instances(part, xyz, yaw, scale):
    """Copies of `part` at n poses (position xyz, yaw about z, uniform scale)."""
    xyz = np.asarray(xyz, np.float64)
    n = len(xyz)
    part.with_normals()
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.zeros((n, 3, 3))
    rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = c, -s, s, c, 1.0
    v = np.einsum('nij,kj->nki', rot, part.vertices) * np.asarray(scale)[:, None, None] + xyz[:, None, :]
    nn = np.einsum('nij,kj->nki', rot, part.normals)
    k = len(part.vertices)
    f = part.faces[None, :, :] + (np.arange(n) * k)[:, None, None]
    uv = None if part.uv is None else np.tile(part.uv, (n, 1))
    return Part(v.reshape(-1, 3), f.reshape(-1, 3), part.material, uv, nn.reshape(-1, 3))


def merge(parts):
    """Concatenate parts sharing a material (same object)."""
    by = {}
    for p in parts:
        by.setdefault(id(p.material), []).append(p)
    out = []
    for group in by.values():
        if len(group) == 1:
            out.append(group[0])
            continue
        offs = np.cumsum([0] + [len(p.vertices) for p in group[:-1]])
        v = np.concatenate([p.vertices for p in group])
        f = np.concatenate([p.faces + o for p, o in zip(group, offs)])
        nn = np.concatenate([p.with_normals().normals for p in group])
        uv = None
        if all(p.uv is not None for p in group):
            uv = np.concatenate([p.uv for p in group])
        out.append(Part(v, f, group[0].material, uv, nn))
    return out


def _save_texture(tex, out_dir, stem):
    out_dir = Path(out_dir)
    if isinstance(tex, (str, Path)):
        src = Path(tex)
        if src.parent.resolve() == out_dir.resolve():
            return src.name
        dst = out_dir / f'{stem}{src.suffix.lower()}'
        if not dst.exists():    # many baked chunks share one material texture
            shutil.copyfile(src, dst)
        return dst.name
    dst = out_dir / f'{stem}.png'
    if not dst.exists():
        tex.convert('RGB').save(dst)
    return dst.name


def write_glb(path, parts):
    """Binary glTF: ~10x smaller and faster to write than OBJ text, which
    matters for baked vegetation (millions of triangles). gz-sim (assimp)
    keeps the vertices z-up as written. Colours go in as 0-255 bytes: trimesh
    reads float factors as bytes and the mesh would come out transparent."""
    import trimesh
    from PIL import Image
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    for i, p in enumerate(parts):
        p.with_normals()
        m = p.material
        img = None
        if m.texture is not None and p.uv is not None:
            img = Image.open(m.texture) if isinstance(m.texture, (str, Path)) else m.texture
        rgba = np.array([*(int(round(255 * min(max(c, 0.0), 1.0))) for c in m.kd[:3]), 255], np.uint8)
        mat = PBRMaterial(name=m.name, baseColorFactor=rgba, baseColorTexture=img,
                          metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True)
        uv = p.uv if p.uv is not None else np.zeros((len(p.vertices), 2))
        mesh = trimesh.Trimesh(p.vertices, p.faces, vertex_normals=p.normals,
                               visual=TextureVisuals(uv=uv, material=mat), process=False)
        scene.add_geometry(mesh, geom_name=f'{m.name}_{i}')
    path.write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=True))
    return path


def write_obj(path, parts, header=''):
    """Write parts to `path` (.obj) + sibling .mtl (+ copied textures)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = path.with_suffix('.mtl')
    lines_mtl = []
    seen = {}
    with open(path, 'w') as f:
        if header:
            f.write(''.join(f'# {h}\n' for h in header.splitlines()))
        f.write(f'mtllib {mtl_path.name}\n')
        base = 1
        for p in parts:
            p.with_normals()
            m = p.material
            if id(m) not in seen:
                mname = m.name if m.name not in seen.values() else f'{m.name}_{len(seen)}'
                seen[id(m)] = mname
                lines_mtl.append(f'newmtl {mname}')
                lines_mtl.append('Ka {:.4f} {:.4f} {:.4f}'.format(*[c * 0.6 for c in m.kd]))
                lines_mtl.append('Kd {:.4f} {:.4f} {:.4f}'.format(*m.kd))
                lines_mtl.append('Ks 0.0300 0.0300 0.0300')
                lines_mtl.append('Ns 10\nd 1.0\nillum 2')
                if m.texture is not None:
                    lines_mtl.append(f'map_Kd {_save_texture(m.texture, path.parent, mname)}')
                lines_mtl.append('')
            n = len(p.vertices)
            f.write(f'o {seen[id(m)]}\nusemtl {seen[id(m)]}\n')
            np.savetxt(f, p.vertices, fmt='v %.4f %.4f %.4f')
            uv = p.uv if p.uv is not None else np.zeros((n, 2))
            np.savetxt(f, uv, fmt='vt %.5f %.5f')
            np.savetxt(f, p.normals, fmt='vn %.4f %.4f %.4f')
            idx = p.faces + base
            np.savetxt(f, np.repeat(idx, 3, axis=1), fmt='f %d/%d/%d %d/%d/%d %d/%d/%d')
            base += n
    mtl_path.write_text('\n'.join(lines_mtl) + '\n')
    return path
