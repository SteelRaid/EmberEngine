"""ashen_easy.baking -- Blender-style texture baking, one easy call (wave 10).

Bakes a mesh into its UV layout (texel = surface point, reconstructed by
barycentric interpolation inside each UV triangle):

    from baking import bake, grid_mesh, box_occluder
    mesh = grid_mesh(segments=32, bump=0.18)       # or your own dict, below
    r = bake(mesh, size=256, occluders=[box_occluder(at=(0, 0, 0.7))])
    r.diffuse    # HxWx3 float32 linear RGB (vertex/face/base colour)
    r.normal     # HxWx3 tangent-space normal, encoded 0.5+0.5*n (flat = .5,.5,1)
    r.ao         # HxW   0..1 ambient occlusion (1 = fully open sky)
    r.roughness  # HxW   0..1 Principled roughness (0 = mirror, 1 = matte)
    r.combined   # diffuse * ao * (ambient + light_colour*max(dot(N,L),0))
                 # (+ opt-in GGX specular when specular>0, see below)
    r.mask       # HxW bool, texels covered by a UV triangle (before margin)
    r.save_pngs("proof/")   # diffuse/normal/ao/roughness/combined PNGs

Your own mesh is a dict (or BakeMesh): ``vertices`` Nx3, ``faces`` Mx3
indices, ``uvs`` Nx2, optional ``colors`` Nx3, ``face_colors`` Mx3 and
``normals`` Nx3 (smooth vertex normals are computed when absent).

Roughness sources, highest precedence first: ``bake(roughness=0.3)``
scalar override, per-vertex ``roughness`` (N or Nx1, barycentric like
vertex colour), per-face ``face_roughness`` (M), a mesh/bake ``material``
(a ``materials.MaterialSpec``, a dict with ``roughness``/``color``, or a
preset name like ``"copper"`` -- its colour also becomes the diffuse base
when the mesh has no colours), then the 0.5 default. Values must be in
[0, 1]; ``metadata["roughness_source"]`` says which source won.
``r.glossiness`` is ``1 - roughness``; ``r.orm(metallic=0)`` packs the
glTF/Blender ORM texture (R=AO, G=roughness, B=metallic), and
``save_pngs(dir, orm=True)`` writes it too. ``bake(specular=1.0,
view_dir=(0,0,1))`` adds a roughness-driven GGX highlight (Schlick
Fresnel F0=0.04, Smith geometry) to combined; default ``specular=0``
keeps the exact diffuse formula above. The GGX peak is
physical/HDR (>>1 at low roughness under a directional light);
PNG saving clips it.
Occluders are the same dict shape (only vertices/faces are read) or a raw
``(vertices, faces)`` pair; they block AO rays but are not baked.

AO is real ray casting: deterministic cosine-weighted Fibonacci hemisphere
samples per texel against the occluder triangles (Moeller-Trumbore),
``ao_distance`` caps ray length. ``include_self=True`` also casts against
the target mesh itself (correct for concave meshes, slower). Margin
dilation (Blender's bake margin) bleeds colours ``margin`` texels past UV
island edges so mip/seam filtering does not pull in black; ``mask`` always
reports true coverage. Overlapping UV islands: the last face wins and the
overlap count lands in ``metadata["overlap_texels"]``.

Limits, plainly: no cage / selected-to-active high-to-low projection (the
baked normals are the target mesh's own interpolated normals, in tangent
space), no Cycles-style multi-bounce GI in combined (one directional light
+ ambient term), diffuse is vertex/face colour, not a shader graph.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["BakeError", "BakeMesh", "BakeResult", "bake", "describe",
           "grid_mesh", "box_occluder", "BAKE_TYPES"]

BAKE_TYPES = ("diffuse", "normal", "ao", "roughness", "combined")
_ALIASES = {"color": "diffuse", "colour": "diffuse", "normals": "normal",
            "ambient_occlusion": "ao", "occlusion": "ao", "rough": "roughness",
            "beauty": "combined"}


class BakeError(ValueError):
    """Bad bake input (mesh, size, types, occluder, ...)."""


@dataclass
class BakeMesh:
    vertices: object
    faces: object
    uvs: object = None
    colors: object = None
    face_colors: object = None
    normals: object = None
    roughness: object = None       # scalar or per-vertex N
    face_roughness: object = None  # per-face M
    material: object = None        # MaterialSpec / dict / preset name


@dataclass
class BakeResult:
    diffuse: object = None     # HxWx3 float32 or None if not requested
    normal: object = None      # HxWx3 float32, encoded tangent-space
    ao: object = None          # HxW float32 0..1
    roughness: object = None   # HxW float32 0..1 (0 mirror, 1 matte)
    combined: object = None    # HxWx3 float32
    mask: object = None        # HxW bool, true UV coverage
    position: object = None    # HxWx3 world position per texel (0 outside)
    world_normal: object = None
    metadata: dict = field(default_factory=dict)

    def names(self):
        return [n for n in BAKE_TYPES if getattr(self, n) is not None]

    def __getitem__(self, name):
        name = _ALIASES.get(name, name)
        if name not in BAKE_TYPES or getattr(self, name) is None:
            raise BakeError(f"pass {name!r} not baked (have {self.names()})")
        return getattr(self, name)

    @property
    def glossiness(self):
        """1 - roughness (HxW float32), or None if roughness not baked."""
        if self.roughness is None:
            return None
        return (1.0 - self.roughness).astype(np.float32)

    def orm(self, metallic=0.0):
        """Packed ORM texture HxWx3 float32: R=AO, G=roughness, B=metallic.

        The glTF metallic-roughness / Blender ORM convention. Needs both
        ao and roughness baked; ``metallic`` is a scalar in [0, 1] or an
        HxW array (there is no metallic bake type -- it is usually a
        constant or painted, so it is supplied, not invented).
        """
        if self.ao is None or self.roughness is None:
            raise BakeError("orm() needs ao and roughness baked "
                            f"(have {self.names()})")
        m = np.asarray(metallic, float)
        if m.ndim == 0:
            m = np.full(self.ao.shape, float(m))
        if m.shape != self.ao.shape or not np.isfinite(m).all() \
                or (m < 0).any() or (m > 1).any():
            raise BakeError("metallic must be a scalar in [0,1] or an "
                            "HxW array in [0,1] matching the bake")
        return np.stack([self.ao, self.roughness,
                         m.astype(np.float32)], axis=-1).astype(np.float32)

    def stats(self):
        out = {"coverage": float(self.mask.mean()),
               "covered_texels": int(self.mask.sum())}
        for name in self.names():
            a = getattr(self, name)[self.mask]
            out[name] = {"min": float(a.min()), "max": float(a.max()),
                         "mean": float(a.mean()), "std": float(a.std())}
        return out

    def save_pngs(self, directory, prefix="bake_", orm=False, metallic=0.0):
        """Write one 8-bit PNG per baked map; returns {name: path}.

        ``orm=True`` also writes ``<prefix>orm.png`` (see :meth:`orm`)."""
        try:
            from PIL import Image
        except ImportError as e:  # pragma: no cover
            raise BakeError("save_pngs needs Pillow") from e
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name in self.names():
            a = getattr(self, name)
            if a.ndim == 2:
                a = np.repeat(a[..., None], 3, axis=-1)
            img = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
            p = d / f"{prefix}{name}.png"
            Image.fromarray(img).save(p)
            paths[name] = str(p)
        if orm:
            img = (np.clip(self.orm(metallic), 0, 1) * 255 + 0.5
                   ).astype(np.uint8)
            p = d / f"{prefix}orm.png"
            Image.fromarray(img).save(p)
            paths["orm"] = str(p)
        return paths


def describe():
    return {"bake_types": list(BAKE_TYPES), "aliases": dict(_ALIASES),
            "ao": "cosine Fibonacci hemisphere rays vs occluder triangles",
            "normal_space": "tangent (OpenGL, +Y up), encoded 0.5+0.5*n",
            "roughness": "0..1 Principled; vertex>face>material>0.5, "
                         "bake(roughness=) overrides; glossiness=1-r; "
                         "orm() packs R=AO G=roughness B=metallic",
            "combined": "diffuse*ao*(ambient+light*max(dot(N,L),0)) "
                        "+ opt-in GGX specular (specular>0)"}


# ---------------------------------------------------------------- meshes
def grid_mesh(segments=32, size=2.0, bump=0.18, uv_margin=0.0):
    """Wavy subdivided plane facing +Z with a checker of vertex colours.

    A ready-made bake target whose normals genuinely vary (so the normal
    map is not flat) and whose diffuse is not a solid fill.
    """
    if segments < 1:
        raise BakeError("segments must be >= 1")
    n = segments + 1
    xs = np.linspace(-size / 2, size / 2, n)
    verts, uvs, colors, normals, rough = [], [], [], [], []
    for j, y in enumerate(xs):
        for i, x in enumerate(xs):
            z = bump * math.sin(2.2 * x) * math.cos(2.2 * y)
            dzdx = bump * 2.2 * math.cos(2.2 * x) * math.cos(2.2 * y)
            dzdy = -bump * 2.2 * math.sin(2.2 * x) * math.sin(2.2 * y)
            nrm = np.array([-dzdx, -dzdy, 1.0])
            verts.append([x, y, z])
            normals.append(nrm / np.linalg.norm(nrm))
            u = uv_margin + (1 - 2 * uv_margin) * i / segments
            v = uv_margin + (1 - 2 * uv_margin) * j / segments
            uvs.append([u, v])
            block = max(1, segments // 6)
            checker = (i // block + j // block) % 2 == 0
            colors.append([0.85, 0.35, 0.15] if checker
                          else [0.15, 0.45, 0.80])
            # matte orange blocks, polished blue blocks: the roughness
            # map genuinely varies and correlates with the diffuse
            rough.append(0.88 if checker else 0.24)
    faces = []
    for j in range(segments):
        for i in range(segments):
            a = j * n + i
            faces += [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
    return BakeMesh(verts, faces, uvs, colors, normals=normals,
                    roughness=rough)


def box_occluder(at=(0.0, 0.0, 0.7), size=(1.1, 1.1, 0.5)):
    """Axis-aligned box as an AO occluder (vertices/faces dict)."""
    c = np.asarray(at, float)
    h = np.asarray(size, float) / 2
    if c.shape != (3,) or h.shape != (3,) or (h <= 0).any():
        raise BakeError("box_occluder needs at=(x,y,z), size>0")
    v = [[c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]]
         for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return {"vertices": v, "faces": f}


# ---------------------------------------------------------------- helpers

def _rough_values(value, count, name):
    """Validate roughness data: scalar -> (None, scalar); N/Nx1 -> array."""
    a = np.asarray(value, float)
    if a.ndim == 0:
        v = float(a)
        if not math.isfinite(v) or not 0.0 <= v <= 1.0:
            raise BakeError(f"{name} must be in [0, 1], got {v}")
        return None, v
    a = a.reshape(-1) if a.ndim == 2 and a.shape[1] == 1 else a
    if a.shape != (count,) or not np.isfinite(a).all() \
            or (a < 0).any() or (a > 1).any():
        raise BakeError(f"{name} must be a scalar or {count} values "
                        "in [0, 1]")
    return a, None


def _material_values(material):
    """(linear_rgb_or_None, roughness_or_None) from a material spec.

    Accepts a ``materials.MaterialSpec`` (or anything with ``roughness``
    and ``color`` attributes / a ``kwargs()`` dict), a plain dict, or a
    preset name string resolved through ``materials.material()``. Hex
    colours are sRGB and converted to linear (^2.2, as in materials);
    RGB tuples are taken as linear already.
    """
    if material is None:
        return None, None
    if isinstance(material, str):
        try:
            from materials import material as _preset
            material = _preset(material)
        except Exception as e:
            raise BakeError(f"unknown material preset {material!r}: {e}"
                            ) from e
    if isinstance(material, dict):
        d = material
    elif hasattr(material, "kwargs"):
        d = material.kwargs()
    else:
        d = {k: getattr(material, k, None)
             for k in ("color", "base_color", "roughness")}
    rough = d.get("roughness")
    if rough is not None:
        _, rough = _rough_values(rough, 1, "material roughness")
        if rough is None:
            raise BakeError("material roughness must be a scalar")
    color = d.get("color", d.get("base_color"))
    rgb = None
    if color is not None:
        if isinstance(color, str):
            text = color.strip().lstrip("#")
            if len(text) == 3:
                text = "".join(c * 2 for c in text)
            try:
                srgb = [int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
            except (ValueError, IndexError) as e:
                raise BakeError(f"material color {color!r} is not #rrggbb"
                                ) from e
            if len(text) != 6:
                raise BakeError(f"material color {color!r} is not #rrggbb")
            rgb = tuple(c ** 2.2 for c in srgb)
        else:
            rgb = tuple(float(c) for c in color)
            if len(rgb) != 3 or not all(math.isfinite(c) for c in rgb):
                raise BakeError("material color must be an RGB triple")
    return rgb, rough


def _as_mesh(mesh, need_uv=True):
    if isinstance(mesh, BakeMesh):
        d = vars(mesh)
    elif isinstance(mesh, dict):
        d = mesh
    elif isinstance(mesh, (tuple, list)) and len(mesh) == 2:
        d = {"vertices": mesh[0], "faces": mesh[1]}
    else:
        raise BakeError("mesh must be a dict, BakeMesh or (vertices, faces)")
    try:
        verts = np.asarray(d["vertices"], float)
        faces = np.asarray(d["faces"], int)
    except (KeyError, TypeError, ValueError) as e:
        raise BakeError(f"mesh needs numeric vertices/faces: {e}") from e
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 3:
        raise BakeError("vertices must be Nx3 with N>=3")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 1:
        raise BakeError("faces must be Mx3 with M>=1")
    if faces.min() < 0 or faces.max() >= len(verts):
        raise BakeError("face index out of range")
    if not np.isfinite(verts).all():
        raise BakeError("vertices contain non-finite values")
    out = {"vertices": verts, "faces": faces}
    if need_uv:
        if d.get("uvs") is None:
            raise BakeError("bake target needs uvs (Nx2)")
        uvs = np.asarray(d["uvs"], float)
        if uvs.shape != (len(verts), 2) or not np.isfinite(uvs).all():
            raise BakeError("uvs must be finite Nx2 matching vertices")
        out["uvs"] = uvs
    for key, width in (("colors", 3), ("normals", 3)):
        if d.get(key) is not None:
            a = np.asarray(d[key], float)
            if a.shape != (len(verts), width) or not np.isfinite(a).all():
                raise BakeError(f"{key} must be finite Nx{width}")
            out[key] = a
    if d.get("face_colors") is not None:
        a = np.asarray(d["face_colors"], float)
        if a.shape != (len(faces), 3) or not np.isfinite(a).all():
            raise BakeError("face_colors must be finite Mx3 matching faces")
        out["face_colors"] = a
    if need_uv:  # roughness/material only matter for the bake target
        if d.get("roughness") is not None:
            arr, scalar = _rough_values(d["roughness"], len(verts),
                                         "roughness")
            out["roughness_vertex"], out["roughness_scalar"] = arr, scalar
        if d.get("face_roughness") is not None:
            arr, scalar = _rough_values(d["face_roughness"], len(faces),
                                         "face_roughness")
            if scalar is not None:
                arr = np.full(len(faces), scalar)
            out["roughness_face"] = arr
        if d.get("material") is not None:
            out["material"] = d["material"]
    return out


def _smooth_normals(verts, faces):
    n = np.zeros_like(verts)
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    if (ln == 0).any():
        raise BakeError("degenerate mesh: a vertex has no surface normal")
    return n / ln


def _dilate(img, filled, margin):
    """Bleed ``img`` values ``margin`` texels past the filled region."""
    img = img.copy()
    known = filled.copy()
    for _ in range(margin):
        if known.all():
            break
        acc = np.zeros_like(img)
        cnt = np.zeros(known.shape, float)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            src = np.roll(known, (dy, dx), axis=(0, 1))
            val = np.roll(img, (dy, dx), axis=(0, 1))
            if dy == 1:
                src[0, :] = False
            elif dy == -1:
                src[-1, :] = False
            if dx == 1:
                src[:, 0] = False
            elif dx == -1:
                src[:, -1] = False
            w = src & ~known
            acc += val * w[..., None] if img.ndim == 3 else val * w
            cnt += w
        new = cnt > 0
        if not new.any():
            break
        if img.ndim == 3:
            img[new] = acc[new] / cnt[new][:, None]
        else:
            img[new] = acc[new] / cnt[new]
        known |= new
    return img


def _ao(points, normals, tangents, bitangents, tris, samples, max_dist, bias):
    """Cosine-weighted hemisphere visibility, 1 = open. Chunked rays."""
    if len(tris) == 0 or len(points) == 0:
        return np.ones(len(points), np.float32)
    i = np.arange(samples)
    r = np.sqrt((i + 0.5) / samples)
    phi = i * 2.39996322972865332  # golden angle
    local = np.stack([r * np.cos(phi), r * np.sin(phi),
                      np.sqrt(np.maximum(0.0, 1.0 - r * r))], axis=1)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    visible = np.zeros(len(points), float)
    chunk = max(1, int(2_000_000 // max(1, samples * len(tris))))
    for s in range(0, len(points), chunk):
        p, n = points[s:s + chunk], normals[s:s + chunk]
        dirs = (tangents[s:s + chunk, None, :] * local[None, :, 0, None]
                + bitangents[s:s + chunk, None, :] * local[None, :, 1, None]
                + n[:, None, :] * local[None, :, 2, None])  # PxSx3
        origin = p[:, None, :] + n[:, None, :] * bias
        # Moeller-Trumbore, broadcast P x S x T
        pv = np.cross(dirs[:, :, None, :], e2[None, None])
        det = np.einsum("tj,pstj->pst", e1, pv)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = origin[:, :, None, :] - tris[None, None, :, 0]
        u = np.einsum("pstj,pstj->pst", tv, pv) * inv
        qv = np.cross(tv, e1[None, None])
        v = np.einsum("pstj,pstj->pst", dirs[:, :, None, :], qv) * inv
        t = np.einsum("tj,pstj->pst", e2, qv) * inv
        hit = (ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
               & (t > bias) & (t < max_dist)).any(axis=2)
        visible[s:s + chunk] = (~hit).mean(axis=1)
    return visible.astype(np.float32)


# ---------------------------------------------------------------- bake
def bake(mesh, size=256, types=BAKE_TYPES, occluders=None, base_color=None,
         ao_samples=32, ao_distance=None, ao_bias=1e-4, include_self=False,
         light_dir=(0.4, 0.3, 0.85), light_color=(1.0, 0.95, 0.88),
         ambient=0.22, margin=4, roughness=None, material=None,
         specular=0.0, view_dir=(0.0, 0.0, 1.0)):
    """Bake ``types`` of ``mesh`` at ``size`` (int or (width, height))."""
    if isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise BakeError("size must be an int or (width, height)")
        width, height = int(size[0]), int(size[1])
    else:
        width = height = int(size)
    if not (8 <= width <= 2048 and 8 <= height <= 2048):
        raise BakeError("bake size must be 8..2048 per side (RAM-light cap)")
    if isinstance(types, str):
        types = (types,)
    wanted = []
    for t in types:
        t = _ALIASES.get(str(t).lower(), str(t).lower())
        if t not in BAKE_TYPES:
            raise BakeError(f"unknown bake type {t!r}; have {BAKE_TYPES}")
        if t not in wanted:
            wanted.append(t)
    if not wanted:
        raise BakeError("no bake types requested")
    if ao_samples < 1 or margin < 0 or ambient < 0:
        raise BakeError("ao_samples>=1, margin>=0, ambient>=0 required")
    if ao_distance is not None and not (ao_distance > 0):
        raise BakeError("ao_distance must be > 0 or None (unlimited)")
    light = np.asarray(light_dir, float)
    if light.shape != (3,) or np.linalg.norm(light) == 0:
        raise BakeError("light_dir must be a non-zero 3-vector")
    light = light / np.linalg.norm(light)
    lcol = np.asarray(light_color, float)
    if lcol.shape != (3,):
        raise BakeError("light_color must be an RGB triple")
    if base_color is not None:
        base = np.asarray(base_color, float)
        if base.shape != (3,) or not np.isfinite(base).all():
            raise BakeError("base_color must be a finite RGB triple")
    else:
        base = None
    rough_override = None
    if roughness is not None:
        _, rough_override = _rough_values(roughness, 1, "roughness")
        if rough_override is None:
            raise BakeError("bake(roughness=) is a scalar override; "
                            "per-vertex values go on the mesh")
    if not math.isfinite(specular) or specular < 0:
        raise BakeError("specular must be >= 0")
    view = np.asarray(view_dir, float)
    if view.shape != (3,) or np.linalg.norm(view) == 0:
        raise BakeError("view_dir must be a non-zero 3-vector")
    view = view / np.linalg.norm(view)

    m = _as_mesh(mesh)
    verts, faces, uvs = m["vertices"], m["faces"], m["uvs"]
    normals = m.get("normals")
    if normals is None:
        normals = _smooth_normals(verts, faces)
    else:
        ln = np.linalg.norm(normals, axis=1, keepdims=True)
        if (ln == 0).any():
            raise BakeError("zero-length vertex normal")
        normals = normals / ln
    colors = m.get("colors")
    mat_rgb, mat_rough = _material_values(
        material if material is not None else m.get("material"))
    if base is None:
        base = np.asarray(mat_rgb if mat_rgb is not None
                          else (0.8, 0.8, 0.8), float)
    if rough_override is not None:
        rough_source = "bake_override"
    elif m.get("roughness_vertex") is not None:
        rough_source = "vertex"
    elif m.get("roughness_face") is not None:
        rough_source = "face"
    elif m.get("roughness_scalar") is not None:
        rough_source = "mesh_scalar"
    elif mat_rough is not None:
        rough_source = "material"
    else:
        rough_source = "default"
    rough_scalar = {"bake_override": rough_override,
                    "mesh_scalar": m.get("roughness_scalar"),
                    "material": mat_rough}.get(rough_source, 0.5)

    H, W = height, width
    mask = np.zeros((H, W), bool)
    overlap = 0
    pos = np.zeros((H, W, 3))
    wnor = np.zeros((H, W, 3))
    diff = np.zeros((H, W, 3))
    rough = np.zeros((H, W))
    tan = np.zeros((H, W, 3))
    bit = np.zeros((H, W, 3))

    for fi, face in enumerate(faces):
        uv = uvs[face]                                   # 3x2
        x0 = max(0, int(math.floor(uv[:, 0].min() * W - 0.5)))
        x1 = min(W - 1, int(math.ceil(uv[:, 0].max() * W - 0.5)))
        y0 = max(0, int(math.floor((1 - uv[:, 1].max()) * H - 0.5)))
        y1 = min(H - 1, int(math.ceil((1 - uv[:, 1].min()) * H - 0.5)))
        if x1 < x0 or y1 < y0:
            continue
        xs = (np.arange(x0, x1 + 1) + 0.5) / W
        ys = 1.0 - (np.arange(y0, y1 + 1) + 0.5) / H
        gu, gv = np.meshgrid(xs, ys)
        (u0, v0), (u1, v1), (u2, v2) = uv
        den = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if abs(den) < 1e-14:
            continue                                     # degenerate UV tri
        w0 = ((v1 - v2) * (gu - u2) + (u2 - u1) * (gv - v2)) / den
        w1 = ((v2 - v0) * (gu - u2) + (u0 - u2) * (gv - v2)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        w = np.stack([w0, w1, w2], axis=-1)[inside]     # Kx3
        sub = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        overlap += int((mask[sub] & inside).sum())
        # tangent frame from UV derivatives of this face
        dp1, dp2 = verts[face[1]] - verts[face[0]], verts[face[2]] - verts[face[0]]
        duv1, duv2 = uv[1] - uv[0], uv[2] - uv[0]
        det = duv1[0] * duv2[1] - duv2[0] * duv1[1]
        if abs(det) < 1e-14:
            t_face = dp1 / (np.linalg.norm(dp1) or 1.0)
        else:
            t_face = (dp1 * duv2[1] - dp2 * duv1[1]) / det
        n_i = w @ normals[face]
        n_i /= np.linalg.norm(n_i, axis=1, keepdims=True)
        t_i = np.repeat(t_face[None], len(w), axis=0)
        t_i -= n_i * np.einsum("ij,ij->i", n_i, t_i)[:, None]
        tl = np.linalg.norm(t_i, axis=1, keepdims=True)
        bad = (tl[:, 0] < 1e-9)
        if bad.any():  # tangent parallel to normal: pick any perpendicular
            ref = np.where(np.abs(n_i[:, :1]) < 0.9,
                           np.array([1.0, 0, 0]), np.array([0.0, 1, 0]))
            t_i[bad] = np.cross(n_i[bad], ref[bad])
            tl = np.linalg.norm(t_i, axis=1, keepdims=True)
        t_i = t_i / tl
        hand = 1.0 if det >= 0 else -1.0
        b_i = np.cross(n_i, t_i) * hand
        mask[sub] |= inside
        pos[sub][inside] = w @ verts[face]
        wnor[sub][inside] = n_i
        tan[sub][inside] = t_i
        bit[sub][inside] = b_i
        if colors is not None:
            diff[sub][inside] = w @ colors[face]
        elif "face_colors" in m:
            diff[sub][inside] = m["face_colors"][fi]
        else:
            diff[sub][inside] = base
        if rough_source == "vertex":
            rough[sub][inside] = w @ m["roughness_vertex"][face]
        elif rough_source == "face":
            rough[sub][inside] = m["roughness_face"][fi]
        else:
            rough[sub][inside] = rough_scalar

    if not mask.any():
        raise BakeError("no texel covered: UVs miss the 0..1 bake area")

    # AO (needed for ao + combined)
    ao = np.zeros((H, W), np.float32)  # 0 outside island+margin
    ao[mask] = 1.0  # open sky until occluder rays say otherwise
    occ_tris = []
    for occ in (occluders or []):
        o = _as_mesh(occ, need_uv=False)
        occ_tris.append(o["vertices"][o["faces"]])
    if include_self:
        occ_tris.append(verts[faces])
    n_occ = int(sum(len(t) for t in occ_tris))
    if ("ao" in wanted or "combined" in wanted) and occ_tris:
        tris = np.concatenate(occ_tris)
        ao[mask] = _ao(pos[mask], wnor[mask], tan[mask], bit[mask], tris,
                       int(ao_samples),
                       float(ao_distance) if ao_distance else np.inf,
                       float(ao_bias))

    result = BakeResult(mask=mask, position=pos.astype(np.float32),
                        world_normal=wnor.astype(np.float32),
                        metadata={"size": [W, H], "types": wanted,
                                  "ao_samples": int(ao_samples),
                                  "ao_distance": ao_distance,
                                  "occluder_triangles": n_occ,
                                  "include_self": bool(include_self),
                                  "margin": int(margin),
                                  "overlap_texels": int(overlap),
                                  "light_dir": [float(v) for v in light],
                                  "ambient": float(ambient),
                                  "roughness_source": rough_source,
                                  "specular": float(specular)})
    nmap = _detail_normal_map(verts, faces, uvs, normals, H, W)
    combined = diff * ao[..., None] * (
        ambient + lcol * np.maximum(wnor @ light, 0.0)[..., None])
    if specular > 0:
        # GGX highlight driven by the baked roughness (alpha = r^2,
        # Schlick F0=0.04, Smith-Schlick geometry), AO-occluded.
        half = light + view
        hl = np.linalg.norm(half)
        if hl > 1e-12:
            half = half / hl
            ndl = np.maximum(wnor @ light, 0.0)
            ndv = np.maximum(wnor @ view, 0.0)
            ndh = np.maximum(wnor @ half, 0.0)
            vdh = float(np.clip(view @ half, 0.0, 1.0))
            alpha = np.clip(rough, 0.02, 1.0) ** 2
            a2 = alpha * alpha
            dist = a2 / (np.pi * (ndh ** 2 * (a2 - 1.0) + 1.0) ** 2)
            fres = 0.04 + 0.96 * (1.0 - vdh) ** 5
            k = alpha / 2.0
            geom = (ndl / np.maximum(ndl * (1 - k) + k, 1e-12)
                    * ndv / np.maximum(ndv * (1 - k) + k, 1e-12))
            spec = np.where((ndl > 0) & (ndv > 0),
                            dist * fres * geom
                            / np.maximum(4.0 * ndv, 1e-12), 0.0)
            combined = combined + (specular * ao * spec)[..., None] * lcol
    full = {"diffuse": diff, "normal": nmap, "ao": ao,
            "roughness": np.clip(rough, 0.0, 1.0), "combined": combined}
    for name in wanted:
        a = full[name].astype(np.float32)
        if margin:
            a = _dilate(a, mask, int(margin)).astype(np.float32)
            if name == "normal":  # renormalise dilated normals
                d = a * 2 - 1
                ln = np.linalg.norm(d, axis=-1, keepdims=True)
                a = np.where(ln > 1e-9, 0.5 + 0.5 * d / np.maximum(ln, 1e-9),
                             a).astype(np.float32)
        setattr(result, name, a)
    return result


def _detail_normal_map(verts, faces, uvs, normals, H, W):
    """Tangent-space normal of the interpolated vertex normal.

    The frame (tan/bit/wnor) was orthonormalised against the interpolated
    normal itself, so expressing that same normal in it is trivially
    (0,0,1). The useful bake -- Blender's, and what a renderer consumes --
    expresses the detailed normal in the *geometric* tangent frame of the
    UV mapping. We therefore rebuild, per texel, the frame from the face's
    position/UV derivatives and the geometric face normal, then transform
    the interpolated (detail) normal into it. Flat/smooth-identical
    geometry bakes to (0.5, 0.5, 1); bumpy vertex normals bake to real
    red/green variation.
    """
    nmap = np.zeros((H, W, 3))
    nmap[..., 0] = nmap[..., 1] = 0.5
    nmap[..., 2] = 1.0
    for face in faces:
        uv = uvs[face]
        x0 = max(0, int(math.floor(uv[:, 0].min() * W - 0.5)))
        x1 = min(W - 1, int(math.ceil(uv[:, 0].max() * W - 0.5)))
        y0 = max(0, int(math.floor((1 - uv[:, 1].max()) * H - 0.5)))
        y1 = min(H - 1, int(math.ceil((1 - uv[:, 1].min()) * H - 0.5)))
        if x1 < x0 or y1 < y0:
            continue
        xs = (np.arange(x0, x1 + 1) + 0.5) / W
        ys = 1.0 - (np.arange(y0, y1 + 1) + 0.5) / H
        gu, gv = np.meshgrid(xs, ys)
        (u0, v0), (u1, v1), (u2, v2) = uv
        den = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if abs(den) < 1e-14:
            continue
        w0 = ((v1 - v2) * (gu - u2) + (u2 - u1) * (gv - v2)) / den
        w1 = ((v2 - v0) * (gu - u2) + (u0 - u2) * (gv - v2)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        sub = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        fresh = inside
        if not fresh.any():
            continue
        w = np.stack([w0, w1, w2], axis=-1)[fresh]
        dp1 = verts[face[1]] - verts[face[0]]
        dp2 = verts[face[2]] - verts[face[0]]
        duv1, duv2 = uv[1] - uv[0], uv[2] - uv[0]
        det = duv1[0] * duv2[1] - duv2[0] * duv1[1]
        gn = np.cross(dp1, dp2)
        gl = np.linalg.norm(gn)
        if gl < 1e-14 or abs(det) < 1e-14:
            continue
        gn = gn / gl
        t_face = (dp1 * duv2[1] - dp2 * duv1[1]) / det
        t_face = t_face - gn * (gn @ t_face)
        tl = np.linalg.norm(t_face)
        if tl < 1e-12:
            continue
        t_face = t_face / tl
        b_face = np.cross(gn, t_face) * (1.0 if det >= 0 else -1.0)
        detail = w @ normals[face]
        detail /= np.linalg.norm(detail, axis=1, keepdims=True)
        ts = np.stack([detail @ t_face, detail @ b_face,
                       detail @ gn], axis=1)
        ts /= np.linalg.norm(ts, axis=1, keepdims=True)
        block = nmap[sub]
        block[fresh] = 0.5 + 0.5 * ts
        nmap[sub] = block
    return nmap
