"""ashen_easy scene graph: named objects, hierarchy, collections, material
slots, indexed mesh + UV, and scene save/load -- the Blender-style object
model Ashen Core does not have, in the same easy vocabulary.

    from ashen_easy import SceneGraph

    g = SceneGraph(lighting="sunset")
    g.add_empty("Rig", at=(0, 0, 0), rotate=(0, 0, 30))
    g.add_box("Crate", size=(1, 1, 1), at=(2, 0, 0), parent="Rig",
              color="terracotta")
    g.add_slot("Crate", "gold")                 # second material slot
    g.assign_faces("Crate", [1], slot=1)        # gold top face
    g.create_collection("Props")
    g.link_object("Crate", "Props")
    g.save("shot.scene.json")
    scene, camera = SceneGraph.load("shot.scene.json").build_core()

Conventions match scene_easy / Ashen Core: metres, Z-up, ground top z=0,
rotations in degrees (XYZ euler, applied Rz @ Ry @ Rx like core Scene.add).
Stdlib-only at import (light RAM); the real ashen_core is imported lazily
only by build_core(). Meshes stay INDEXED (shared vertices + polygon faces
+ per-corner UV layers) until build_core expands per material slot for the
core renderer. build_core() passes the active UV layer and each slot's
albedo texture (material={"texture": checker(...)} or texture=...) to
core, which samples it in GL; UVs also survive expanded() and save files.
"""
from __future__ import annotations

import copy
import json
import math
import os

from .scene_easy import (
    LIGHTING_PRESETS, DuplicateNameWarning, EasyError, _unique_name,
    _warn_duplicate, camera_path, frame_bounds, make_camera, make_material,
    resolve_color, shot_plan,
)

__all__ = [
    "SceneGraph", "DuplicateNameWarning", "SceneObject", "SceneCollection", "IndexedMesh",
    "MaterialSlot", "Transform", "EvaluatedObject",
    "box_mesh", "plane_mesh", "cylinder_mesh", "sphere_mesh",
    "SCENE_FORMAT", "SCENE_VERSION",
]

SCENE_FORMAT = "ashen_easy.scene_graph"
SCENE_VERSION = 2
ROOT_COLLECTION = "Scene Collection"
OBJECT_TYPES = ("MESH", "EMPTY", "CAMERA")
SLOT_LINKS = ("data", "object")
ATTRIBUTE_DOMAINS = ("point", "face", "corner")


def _err(code, what, where, fix, try_this=""):
    return EasyError(f"{what}. Fix: {fix}", code=code, what=what,
                     where=where, fix=fix, try_this=try_this)


def _name(value, kind="name"):
    if not isinstance(value, str) or not value.strip():
        raise _err("E_BAD_NAME", f"{kind} must be a non-empty string, got {value!r}",
                   kind, f"pass e.g. {kind}='Crate'", "Crate")
    value = value.strip()
    if len(value) > 63:
        raise _err("E_BAD_NAME", f"{kind} {value!r} is over 63 characters",
                   kind, "shorten it (Blender-style 63-char limit)")
    return value


def _vec3(value, what):
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise _err("E_BAD_VECTOR", f"{what} must be three numbers, got {value!r}",
                   what, f"use e.g. {what}=(0, 0, 0)") from None
    if len(items) != 3 or not all(math.isfinite(v) for v in items):
        raise _err("E_BAD_VECTOR", f"{what} must be three finite numbers, got {value!r}",
                   what, f"use e.g. {what}=(0, 0, 0)")
    return items


def _unique(name, existing):
    return _unique_name(name, existing)


def _unique_warn(name, existing, kind):
    """Blender-style auto-rename, but never silently: a caller-supplied
    name that is already taken emits DuplicateNameWarning naming both
    the requested and the actual name."""
    actual = _unique(name, existing)
    if actual != name:
        _warn_duplicate(kind, name, actual)
    return actual


def _det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


# --------------------------------------------------------------------------
# 4x4 matrices as tuple-of-tuples (pure python, no numpy at import)
# --------------------------------------------------------------------------
_IDENTITY = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))


def _mat_mul(a, b):
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4))
        for r in range(4))


def _mat_point(m, p):
    x, y, z = p
    return (m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3],
            m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3],
            m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3])


def _mat_dir(m, p):
    x, y, z = p
    return (m[0][0] * x + m[0][1] * y + m[0][2] * z,
            m[1][0] * x + m[1][1] * y + m[1][2] * z,
            m[2][0] * x + m[2][1] * y + m[2][2] * z)


def _mat_inverse(m):
    a, b, c = m[0][0], m[0][1], m[0][2]
    d, e, f = m[1][0], m[1][1], m[1][2]
    g, h, i = m[2][0], m[2][1], m[2][2]
    A = e * i - f * h
    B = -(d * i - f * g)
    C = d * h - e * g
    det = a * A + b * B + c * C
    if abs(det) < 1e-14:
        raise _err("E_SINGULAR_TRANSFORM", "transform cannot be inverted (zero scale?)",
                   "transform", "keep every scale component non-zero")
    inv3 = ((A / det, (c * h - b * i) / det, (b * f - c * e) / det),
            (B / det, (a * i - c * g) / det, (c * d - a * f) / det),
            (C / det, (b * g - a * h) / det, (a * e - b * d) / det))
    t = (m[0][3], m[1][3], m[2][3])
    it = tuple(-sum(inv3[r][k] * t[k] for k in range(3)) for r in range(3))
    return (inv3[0] + (it[0],), inv3[1] + (it[1],), inv3[2] + (it[2],),
            (0, 0, 0, 1))


def _normal_matrix(m):
    """Inverse-transpose 3x3, for transforming normals."""
    inv = _mat_inverse(m)
    return tuple(tuple(inv[c][r] for c in range(3)) for r in range(3))


def _apply3(m3, p):
    return tuple(sum(m3[r][k] * p[k] for k in range(3)) for r in range(3))


def _tri_area2(points):
    """Squared doubled triangle area; ~0 means degenerate."""
    u = tuple(points[1][i] - points[0][i] for i in range(3))
    v = tuple(points[2][i] - points[0][i] for i in range(3))
    cross = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
             u[0] * v[1] - u[1] * v[0])
    return sum(c * c for c in cross)


def _normalize(v):
    n = math.sqrt(sum(x * x for x in v))
    if n < 1e-12:
        raise _err("E_DEGENERATE", f"zero-length vector {v}", "mesh",
                   "remove degenerate faces / duplicated vertices")
    return tuple(x / n for x in v)


class Transform:
    """Location / rotation (degrees, XYZ) / scale / pivot.

    Matrix = T(location) @ Rz @ Ry @ Rx @ S(scale) @ T(-pivot), so the
    pivot point of the mesh sits exactly at the object origin.
    """

    __slots__ = ("location", "rotation", "scale", "pivot")

    def __init__(self, location=(0, 0, 0), rotation=(0, 0, 0),
                 scale=(1, 1, 1), pivot=(0, 0, 0)):
        self.location = _vec3(location, "location")
        self.rotation = _vec3(rotation, "rotation")
        if isinstance(scale, (int, float)):
            scale = (scale, scale, scale)
        self.scale = _vec3(scale, "scale")
        if any(s == 0 for s in self.scale):
            raise _err("E_BAD_SCALE", f"scale components must be non-zero, got {scale!r}",
                       "scale", "use e.g. scale=2 or scale=(1, 1, 2)")
        self.pivot = _vec3(pivot, "pivot")

    def matrix(self):
        rx, ry, rz = (math.radians(a) for a in self.rotation)
        cx, sx, cy, sy, cz, sz = (math.cos(rx), math.sin(rx), math.cos(ry),
                                  math.sin(ry), math.cos(rz), math.sin(rz))
        rot = ((cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx, 0),
               (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx, 0),
               (-sy, cy * sx, cy * cx, 0), (0, 0, 0, 1))
        scl = ((self.scale[0], 0, 0, 0), (0, self.scale[1], 0, 0),
               (0, 0, self.scale[2], 0), (0, 0, 0, 1))
        loc = ((1, 0, 0, self.location[0]), (0, 1, 0, self.location[1]),
               (0, 0, 1, self.location[2]), (0, 0, 0, 1))
        piv = ((1, 0, 0, -self.pivot[0]), (0, 1, 0, -self.pivot[1]),
               (0, 0, 1, -self.pivot[2]), (0, 0, 0, 1))
        return _mat_mul(loc, _mat_mul(rot, _mat_mul(scl, piv)))

    @classmethod
    def from_matrix(cls, m):
        """Decompose an affine matrix; refuses shear instead of faking it."""
        cols = [tuple(m[r][c] for r in range(3)) for c in range(3)]
        scale = tuple(math.sqrt(sum(v * v for v in col)) for col in cols)
        if any(s < 1e-12 for s in scale):
            raise _err("E_SINGULAR_TRANSFORM", "matrix has a zero scale axis",
                       "transform", "keep every scale component non-zero")
        rot_cols = [tuple(v / s for v in col) for col, s in zip(cols, scale)]
        for a in range(3):
            for b in range(a + 1, 3):
                if abs(sum(rot_cols[a][k] * rot_cols[b][k] for k in range(3))) > 1e-6:
                    raise _err(
                        "E_SHEAR", "transform contains shear (rotated non-uniform "
                        "parent scale) and cannot be stored as location/rotation/scale",
                        "transform", "use keep_world=False, or make the parent scale uniform")
        # R[r][c] = rot_cols[c][r]; euler for R = Rz @ Ry @ Rx
        r = [[rot_cols[c][row] for c in range(3)] for row in range(3)]
        y = math.asin(max(-1.0, min(1.0, -r[2][0])))
        if abs(math.cos(y)) > 1e-8:
            x = math.atan2(r[2][1], r[2][2])
            z = math.atan2(r[1][0], r[0][0])
        else:
            x = math.atan2(-r[1][2], r[1][1])
            z = 0.0
        return cls(location=(m[0][3], m[1][3], m[2][3]),
                   rotation=tuple(math.degrees(a) for a in (x, y, z)),
                   scale=scale)

    def copy(self):
        return Transform(self.location, self.rotation, self.scale, self.pivot)

    def to_dict(self):
        return {"location": list(self.location), "rotation": list(self.rotation),
                "scale": list(self.scale), "pivot": list(self.pivot)}

    @classmethod
    def from_dict(cls, d):
        return cls(d.get("location", (0, 0, 0)), d.get("rotation", (0, 0, 0)),
                   d.get("scale", (1, 1, 1)), d.get("pivot", (0, 0, 0)))

    def __repr__(self):
        return (f"Transform(location={self.location}, rotation={self.rotation}, "
                f"scale={self.scale}, pivot={self.pivot})")


# --------------------------------------------------------------------------
# Materials + slots
# --------------------------------------------------------------------------
def _extract_texture(material, texture=None):
    """(material-without-texture, texture-or-None) from any slot input."""
    if isinstance(material, dict) and "texture" in material:
        material = dict(material)
        texture = material.pop("texture") if texture is None else texture
    elif hasattr(material, "to_core"):
        texture = material if texture is None else texture
        material = None
    elif getattr(material, "texture", None) is not None:
        texture = material.texture if texture is None else texture
    return material, texture


def _material_spec(material=None, color=None, name=None, texture=None):
    """Any easy material input -> serializable spec dict (validated).

    The texture object itself is NOT in the spec (pixels are not JSON);
    MaterialSlot keeps it beside the spec. Colour defaults white when a
    texture is present so the image renders untinted.
    """
    material, texture = _extract_texture(material, texture)
    mat = make_material(material, color=color, texture=texture)
    spec = {"color": resolve_color(mat.color), "roughness": mat.roughness,
            "metallic": mat.metallic, "grain": mat.grain,
            "reflection": mat.reflection}
    if name is not None:
        spec = {"name": _name(name, "material name"), **spec}
    elif isinstance(material, str) and material.strip().lower() not in (
            "matte",) and not material.strip().startswith("#"):
        spec = {"name": material.strip(), **spec}
    return spec


class MaterialSlot:
    """One slot: material spec + optional albedo texture + link.

    texture is an ashen_easy Texture (load_texture/checker/...) or core
    Texture; build_core() renders it through the mesh's active UV layer.
    Save/load keeps file-backed textures by source path + sampler/UV
    params; procedural/core textures raise on save (save a PNG first).
    """

    __slots__ = ("material", "link", "texture")

    def __init__(self, material=None, color=None, link="data", name=None,
                 texture=None):
        material, texture = _extract_texture(material, texture)
        if isinstance(material, dict) and "color" in material and color is None:
            spec = _material_spec(
                {k: v for k, v in material.items() if k != "name"},
                name=name or material.get("name"), texture=texture)
        else:
            spec = _material_spec(material, color=color, name=name,
                                  texture=texture)
        if link not in SLOT_LINKS:
            raise _err("E_BAD_SLOT_LINK", f"slot link must be one of {SLOT_LINKS}, got {link!r}",
                       "link", "use link='data' (shared with mesh) or link='object' (per object)")
        self.material = spec
        self.link = link
        self.texture = texture

    @property
    def name(self):
        return self.material.get("name", "Material")

    def copy(self):
        slot = MaterialSlot.__new__(MaterialSlot)
        slot.material = copy.deepcopy(self.material)
        slot.link = self.link
        slot.texture = self.texture  # shared: textures are treated immutable
        return slot

    def to_dict(self):
        out = {"material": copy.deepcopy(self.material), "link": self.link}
        if self.texture is not None:
            out["texture"] = _texture_to_dict(self.texture)
        return out

    @classmethod
    def from_dict(cls, d):
        slot = cls.__new__(cls)
        texture = _texture_from_dict(d["texture"]) if d.get("texture") else None
        slot.material = _material_spec(
            {k: v for k, v in d["material"].items() if k != "name"},
            name=d["material"].get("name"), texture=texture)
        slot.texture = texture
        slot.link = d.get("link", "data")
        if slot.link not in SLOT_LINKS:
            raise _err("E_BAD_SLOT_LINK", f"saved slot link {slot.link!r} is invalid",
                       "link", f"use one of {SLOT_LINKS}")
        return slot

    def __repr__(self):
        tex = ", textured" if self.texture is not None else ""
        return f"MaterialSlot({self.name!r}, link={self.link!r}{tex})"


def _texture_to_dict(texture):
    source = getattr(texture, "source", "")
    if not source or not os.path.isfile(source):
        raise _err("E_TEXTURE_SAVE",
                   "only file-backed textures save in a scene file "
                   f"(this one has source {source!r})",
                   "texture",
                   "tex.save('albedo.png') then use load_texture('albedo.png')")
    sampler, uv = texture.sampler, texture.uv_transform
    return {"source": source, "width": texture.width,
            "height": texture.height, "channels": texture.channels,
            "color_space": texture.color_space, "role": texture.role,
            "name": texture.name,
            "sampler": {"wrap_u": sampler.wrap_u, "wrap_v": sampler.wrap_v,
                        "filter": sampler.filter,
                        "anisotropy": sampler.anisotropy,
                        "mipmaps": sampler.mipmaps},
            "uv_transform": {"scale": list(uv.scale),
                             "offset": list(uv.offset),
                             "rotation": uv.rotation,
                             "center": list(uv.center)}}


def _texture_from_dict(d):
    from .textures import UVTransform, load_texture
    sampler = d.get("sampler") or {}
    uv = d.get("uv_transform") or {}
    return load_texture(
        d["source"], role=d.get("role", "albedo"),
        color_space=d.get("color_space", "auto"),
        wrap_u=sampler.get("wrap_u"), wrap_v=sampler.get("wrap_v"),
        filter=sampler.get("filter", "linear"),
        anisotropy=sampler.get("anisotropy", 1.0),
        mipmaps=sampler.get("mipmaps", True),
        uv_transform=UVTransform(
            scale=tuple(uv.get("scale", (1, 1))),
            offset=tuple(uv.get("offset", (0, 0))),
            rotation=uv.get("rotation", 0.0),
            center=tuple(uv.get("center", (0.5, 0.5)))),
        channels=d.get("channels"),
        resize=(d["width"], d["height"]) if d.get("width") else None,
        name=d.get("name") or None)


# --------------------------------------------------------------------------
# Indexed mesh + UV + attributes
# --------------------------------------------------------------------------
class IndexedMesh:
    """Shared vertices + polygon faces. NOT expanded until you ask.

    uv_layers: {layer_name: [(u, v), ...]} with one UV per face CORNER,
    flattened in face order (Blender loop UVs). face_materials: one slot
    index per face. attributes: {domain: {name: [value, ...]}} for
    domain in point/face/corner, length-checked.
    """

    def __init__(self, name, vertices, faces, uv_layers=None,
                 face_materials=None, material_slots=None, attributes=None):
        self.name = _name(name, "mesh name")
        self.vertices = [_vec3(v, "vertex") for v in vertices]
        if not self.vertices:
            raise _err("E_EMPTY_MESH", f"mesh {name!r} has no vertices", "vertices",
                       "pass at least 3 vertices, e.g. box_mesh('Cube')")
        self.faces = []
        for face in faces:
            face = tuple(int(i) for i in face)
            if len(face) < 3:
                raise _err("E_BAD_FACE", f"face {face} has fewer than 3 corners",
                           "faces", "each face needs >= 3 vertex indices")
            if len(set(face)) != len(face):
                raise _err("E_BAD_FACE", f"face {face} repeats a vertex index",
                           "faces", "use each vertex once per face")
            for i in face:
                if not 0 <= i < len(self.vertices):
                    raise _err("E_BAD_FACE",
                               f"face {face} index {i} outside 0..{len(self.vertices) - 1}",
                               "faces", "indices are zero-based into vertices")
            self.faces.append(face)
        if not self.faces:
            raise _err("E_EMPTY_MESH", f"mesh {name!r} has no faces", "faces",
                       "pass at least one face")
        self.material_slots = [s if isinstance(s, MaterialSlot) else MaterialSlot(s)
                               for s in (material_slots or [MaterialSlot()])]
        if face_materials is None:
            face_materials = [0] * len(self.faces)
        if len(face_materials) != len(self.faces):
            raise _err("E_BAD_FACE_MATERIALS",
                       f"face_materials has {len(face_materials)} entries for "
                       f"{len(self.faces)} faces", "face_materials",
                       "one slot index per face")
        self.face_materials = []
        for idx in face_materials:
            idx = int(idx)
            if not 0 <= idx < len(self.material_slots):
                raise _err("E_BAD_SLOT",
                           f"face material index {idx} outside 0..{len(self.material_slots) - 1}",
                           "face_materials", "add the slot first with add_slot()")
            self.face_materials.append(idx)
        self.uv_layers = {}
        self.active_uv = None
        for layer, uvs in (uv_layers or {}).items():
            self.add_uv_layer(layer, uvs)
        self.attributes = {d: {} for d in ATTRIBUTE_DOMAINS}
        for domain, attrs in (attributes or {}).items():
            for attr_name, values in attrs.items():
                self.add_attribute(domain, attr_name, values)

    # -- counts / geometry -------------------------------------------------
    @property
    def corner_count(self):
        return sum(len(f) for f in self.faces)

    def bounds(self):
        lo = tuple(min(v[i] for v in self.vertices) for i in range(3))
        hi = tuple(max(v[i] for v in self.vertices) for i in range(3))
        return lo, hi

    def face_normal(self, face_index):
        """Newell's method over the whole polygon (pole-safe for spheres)."""
        face = self.faces[face_index]
        nx = ny = nz = 0.0
        for k, vi in enumerate(face):
            p = self.vertices[vi]
            q = self.vertices[face[(k + 1) % len(face)]]
            nx += (p[1] - q[1]) * (p[2] + q[2])
            ny += (p[2] - q[2]) * (p[0] + q[0])
            nz += (p[0] - q[0]) * (p[1] + q[1])
        return _normalize((nx, ny, nz))

    def triangulate(self):
        """Fan triangulation -> [(face_index, (a, b, c)), ...]."""
        tris = []
        for fi, face in enumerate(self.faces):
            for k in range(1, len(face) - 1):
                tris.append((fi, (face[0], face[k], face[k + 1])))
        return tris

    def expanded(self):
        """Draw-order expansion: positions/normals/uvs/slot per tri corner.

        This is the ONLY place vertices get duplicated; the stored mesh
        stays indexed. uvs is None when the mesh has no UV layer.
        """
        positions, normals, uvs, slots = [], [], [], []
        layer = self.uv_layers.get(self.active_uv) if self.active_uv else None
        corner_start = []
        start = 0
        for face in self.faces:
            corner_start.append(start)
            start += len(face)
        for fi, tri in self.triangulate():
            if _tri_area2([self.vertices[vi] for vi in tri]) < 1e-14:
                continue  # degenerate (e.g. sphere pole fan)
            normal = self.face_normal(fi)
            face = self.faces[fi]
            for vi in tri:
                positions.append(self.vertices[vi])
                normals.append(normal)
                slots.append(self.face_materials[fi])
                if layer is not None:
                    uvs.append(layer[corner_start[fi] + face.index(vi)])
        return {"positions": positions, "normals": normals,
                "uvs": uvs if layer is not None else None, "slots": slots}

    # -- UV ----------------------------------------------------------------
    def add_uv_layer(self, name, uvs):
        """uvs: one (u, v) per corner, or one per vertex (broadcast)."""
        name = _name(name, "UV layer name")
        pairs = []
        for uv in uvs:
            try:
                u, v = float(uv[0]), float(uv[1])
            except (TypeError, ValueError, IndexError):
                raise _err("E_BAD_UV", f"UV {uv!r} is not a (u, v) pair", "uvs",
                           "use e.g. uvs=[(0, 0), (1, 0), (1, 1), (0, 1)]") from None
            if not (math.isfinite(u) and math.isfinite(v)):
                raise _err("E_BAD_UV", f"UV {uv!r} is not finite", "uvs",
                           "UVs are finite numbers, usually 0..1")
            pairs.append((u, v))
        if len(pairs) == len(self.vertices) and len(pairs) != self.corner_count:
            pairs = [pairs[vi] for face in self.faces for vi in face]
        if len(pairs) != self.corner_count:
            raise _err("E_BAD_UV",
                       f"UV layer {name!r} has {len(pairs)} UVs; need "
                       f"{self.corner_count} (one per corner) or "
                       f"{len(self.vertices)} (one per vertex)", "uvs",
                       "box_mesh()/plane_mesh() already carry a UVMap layer")
        self.uv_layers[name] = pairs
        if self.active_uv is None:
            self.active_uv = name
        return name

    def uv_for_face(self, face_index, layer=None):
        layer = layer or self.active_uv
        if layer is None or layer not in self.uv_layers:
            raise _err("E_NO_UV", f"mesh {self.name!r} has no UV layer {layer!r}",
                       "uv layer", f"available: {sorted(self.uv_layers) or 'none'}; "
                       "add one with add_uv_layer()")
        start = sum(len(f) for f in self.faces[:face_index])
        return self.uv_layers[layer][start:start + len(self.faces[face_index])]

    # -- attributes ----------------------------------------------------------
    def _domain_length(self, domain):
        return {"point": len(self.vertices), "face": len(self.faces),
                "corner": self.corner_count}[domain]

    def add_attribute(self, domain, name, values):
        if domain not in ATTRIBUTE_DOMAINS:
            raise _err("E_BAD_ATTRIBUTE_DOMAIN",
                       f"attribute domain must be one of {ATTRIBUTE_DOMAINS}, got {domain!r}",
                       "domain", "use 'point', 'face' or 'corner'")
        name = _name(name, "attribute name")
        values = list(values)
        need = self._domain_length(domain)
        if len(values) != need:
            raise _err("E_BAD_ATTRIBUTE",
                       f"{domain} attribute {name!r} has {len(values)} values, need {need}",
                       "values", f"one value per {domain}")
        self.attributes[domain][name] = values
        return name

    def get_attribute(self, domain, name):
        try:
            return self.attributes[domain][name]
        except KeyError:
            raise _err("E_NO_ATTRIBUTE", f"no {domain} attribute {name!r} on {self.name!r}",
                       "attribute",
                       f"available: { {d: sorted(a) for d, a in self.attributes.items()} }") from None

    # -- slots (data side) ---------------------------------------------------
    def add_slot(self, material=None, color=None, name=None, texture=None):
        self.material_slots.append(MaterialSlot(
            material, color=color, name=name, texture=texture))
        return len(self.material_slots) - 1

    def remove_slot(self, index):
        if len(self.material_slots) <= 1:
            raise _err("E_LAST_SLOT", "a mesh keeps at least one material slot",
                       "slot", "assign a different material instead of removing the last slot")
        if not 0 <= index < len(self.material_slots):
            raise _err("E_BAD_SLOT", f"slot {index} outside 0..{len(self.material_slots) - 1}",
                       "slot", "check mesh.material_slots")
        del self.material_slots[index]
        self.face_materials = [0 if s == index else s - 1 if s > index else s
                               for s in self.face_materials]

    def assign_faces(self, face_indices, slot):
        if not 0 <= slot < len(self.material_slots):
            raise _err("E_BAD_SLOT", f"slot {slot} outside 0..{len(self.material_slots) - 1}",
                       "slot", "add it first with add_slot()")
        for fi in face_indices:
            if not 0 <= fi < len(self.faces):
                raise _err("E_BAD_FACE", f"face {fi} outside 0..{len(self.faces) - 1}",
                           "faces", "faces are zero-based")
            self.face_materials[fi] = slot

    def copy(self, name=None):
        return IndexedMesh(
            name or self.name, list(self.vertices), list(self.faces),
            uv_layers={k: list(v) for k, v in self.uv_layers.items()},
            face_materials=list(self.face_materials),
            material_slots=[s.copy() for s in self.material_slots],
            attributes=copy.deepcopy(self.attributes))

    def to_dict(self):
        return {
            "name": self.name,
            "vertices": [list(v) for v in self.vertices],
            "faces": [list(f) for f in self.faces],
            "face_materials": list(self.face_materials),
            "material_slots": [s.to_dict() for s in self.material_slots],
            "uv_layers": {k: [list(uv) for uv in v]
                          for k, v in self.uv_layers.items()},
            "active_uv": self.active_uv,
            "attributes": copy.deepcopy(self.attributes),
        }

    @classmethod
    def from_dict(cls, d):
        mesh = cls(d["name"], d["vertices"], d["faces"],
                   uv_layers=d.get("uv_layers") or {},
                   face_materials=d.get("face_materials"),
                   material_slots=[MaterialSlot.from_dict(s)
                                   for s in d.get("material_slots") or [{}]],
                   attributes=d.get("attributes") or {})
        if d.get("active_uv") in mesh.uv_layers:
            mesh.active_uv = d["active_uv"]
        return mesh

    def __repr__(self):
        return (f"IndexedMesh({self.name!r}, {len(self.vertices)} verts, "
                f"{len(self.faces)} faces, {len(self.material_slots)} slots, "
                f"uv={sorted(self.uv_layers)})")


# --------------------------------------------------------------------------
# Indexed primitives with UVMap (base at z=0, like scene_easy shapes)
# --------------------------------------------------------------------------
def box_mesh(name="Box", size=(1, 1, 1), material=None, color=None, texture=None):
    """24 verts / 6 quad faces (split corners: per-face UV + flat normals)."""
    w, d, h = _vec3(size, "box size")
    if min(w, d, h) <= 0:
        raise _err("E_BAD_SIZE", f"box size must be positive, got {size!r}",
                   "size", "use e.g. size=(1, 1, 1)")
    x, y = w / 2, d / 2
    # (corner offsets, face) per side: bottom, top, front(-y), back(+y), left, right
    # outward winding on every face (face 1 is the top, +z)
    quads = [
        [(-x, -y, 0), (-x, y, 0), (x, y, 0), (x, -y, 0)],          # bottom -z
        [(-x, -y, h), (x, -y, h), (x, y, h), (-x, y, h)],          # top +z
        [(-x, -y, 0), (x, -y, 0), (x, -y, h), (-x, -y, h)],        # front -y
        [(x, y, 0), (-x, y, 0), (-x, y, h), (x, y, h)],            # back +y
        [(-x, y, 0), (-x, -y, 0), (-x, -y, h), (-x, y, h)],        # left -x
        [(x, -y, 0), (x, y, 0), (x, y, h), (x, -y, h)],            # right +x
    ]
    vertices = [v for quad in quads for v in quad]
    faces = [tuple(range(i * 4, i * 4 + 4)) for i in range(6)]
    uvs = [(0, 0), (1, 0), (1, 1), (0, 1)] * 6
    return IndexedMesh(name, vertices, faces, uv_layers={"UVMap": uvs},
                       material_slots=[MaterialSlot(material, color=color, texture=texture)])


def plane_mesh(name="Plane", size=(2, 2), material=None, color=None, texture=None):
    w, d = float(size[0]), float(size[1])
    if w <= 0 or d <= 0:
        raise _err("E_BAD_SIZE", f"plane size must be positive, got {size!r}",
                   "size", "use e.g. size=(2, 2)")
    x, y = w / 2, d / 2
    return IndexedMesh(
        name, [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)], [(0, 1, 2, 3)],
        uv_layers={"UVMap": [(0, 0), (1, 0), (1, 1), (0, 1)]},
        material_slots=[MaterialSlot(material, color=color, texture=texture)])


def cylinder_mesh(name="Cylinder", radius=0.5, height=1.0, sides=24,
                  material=None, color=None, texture=None):
    if radius <= 0 or height <= 0 or sides < 3:
        raise _err("E_BAD_SIZE", "cylinder needs radius>0, height>0, sides>=3",
                   "cylinder", "use e.g. cylinder_mesh(radius=0.5, height=2, sides=24)")
    ring = [(radius * math.cos(math.tau * i / sides),
             radius * math.sin(math.tau * i / sides)) for i in range(sides)]
    vertices = [(x, y, 0) for x, y in ring] + [(x, y, height) for x, y in ring]
    faces, uvs = [], []
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((i, j, sides + j, sides + i))
        uvs += [(i / sides, 0), ((i + 1) / sides, 0),
                ((i + 1) / sides, 1), (i / sides, 1)]
    faces.append(tuple(reversed(range(sides))))            # bottom cap (ngon)
    uvs += [(0.5 + x / (2 * radius), 0.5 + y / (2 * radius))
            for x, y in reversed(ring)]
    faces.append(tuple(range(sides, 2 * sides)))           # top cap (ngon)
    uvs += [(0.5 + x / (2 * radius), 0.5 + y / (2 * radius)) for x, y in ring]
    return IndexedMesh(name, vertices, faces, uv_layers={"UVMap": uvs},
                       material_slots=[MaterialSlot(material, color=color, texture=texture)])


def sphere_mesh(name="Sphere", radius=0.5, segments=24, rings=16,
                material=None, color=None, texture=None):
    """Lat/long sphere, base at z=0, UV u=longitude, v=latitude."""
    if radius <= 0 or segments < 3 or rings < 2:
        raise _err("E_BAD_SIZE", "sphere needs radius>0, segments>=3, rings>=2",
                   "sphere", "use e.g. sphere_mesh(radius=0.6)")
    vertices, uvs_grid = [], []
    for r in range(rings + 1):
        phi = -math.pi / 2 + math.pi * r / rings
        for s in range(segments + 1):
            theta = math.tau * s / segments
            vertices.append((radius * math.cos(phi) * math.cos(theta),
                             radius * math.cos(phi) * math.sin(theta),
                             radius + radius * math.sin(phi)))
            uvs_grid.append((s / segments, r / rings))
    faces, uvs = [], []
    stride = segments + 1
    for r in range(rings):
        for s in range(segments):
            a = r * stride + s
            faces.append((a, a + 1, a + 1 + stride, a + stride))
            uvs += [uvs_grid[a], uvs_grid[a + 1],
                    uvs_grid[a + 1 + stride], uvs_grid[a + stride]]
    return IndexedMesh(name, vertices, faces, uv_layers={"UVMap": uvs},
                       material_slots=[MaterialSlot(material, color=color, texture=texture)])


# --------------------------------------------------------------------------
# Objects + collections
# --------------------------------------------------------------------------
def _modifiers_from_dicts(items):
    if not items:
        return []
    from .modifiers import Modifier
    return [Modifier.from_dict(d) for d in items]


class SceneObject:
    """A named node: MESH (mesh data by name), EMPTY, or CAMERA.

    material_slots holds per-object slot overrides (None = use the mesh
    data slot); a slot with link='object' wins over the data slot.
    instance_collection on an EMPTY makes it a collection instance.
    """

    def __init__(self, name, type="EMPTY", mesh=None, transform=None,
                 parent=None, hide_render=False, casts_shadow=True,
                 material_slots=None, instance_collection=None,
                 camera=None, props=None, modifiers=None, library=None,
                 is_override=False):
        self.name = _name(name, "object name")
        if type not in OBJECT_TYPES:
            raise _err("E_BAD_OBJECT_TYPE",
                       f"object type must be one of {OBJECT_TYPES}, got {type!r}",
                       "type", "use 'MESH', 'EMPTY' or 'CAMERA'")
        self.type = type
        self.mesh = mesh
        self.transform = transform or Transform()
        self.parent = parent
        self.hide_render = bool(hide_render)
        self.casts_shadow = bool(casts_shadow)
        self.material_slots = list(material_slots or [])
        self.instance_collection = instance_collection
        self.camera = dict(camera or {})   # fov / target for CAMERA objects
        self.props = dict(props or {})
        self.modifiers = list(modifiers or [])  # modifiers.Modifier stack
        self.library = dict(library) if library else None  # linked source
        self.is_override = bool(is_override)

    def to_dict(self):
        return {"name": self.name, "type": self.type, "mesh": self.mesh,
                "parent": self.parent, "transform": self.transform.to_dict(),
                "hide_render": self.hide_render,
                "casts_shadow": self.casts_shadow,
                "material_slots": [s.to_dict() if s else None
                                   for s in self.material_slots],
                "instance_collection": self.instance_collection,
                "camera": copy.deepcopy(self.camera),
                "props": copy.deepcopy(self.props),
                "modifiers": [m.to_dict() for m in self.modifiers],
                "library": copy.deepcopy(self.library),
                "is_override": self.is_override}

    @classmethod
    def from_dict(cls, d):
        return cls(d["name"], d.get("type", "EMPTY"), mesh=d.get("mesh"),
                   transform=Transform.from_dict(d.get("transform") or {}),
                   parent=d.get("parent"),
                   hide_render=d.get("hide_render", False),
                   casts_shadow=d.get("casts_shadow", True),
                   material_slots=[MaterialSlot.from_dict(s) if s else None
                                   for s in d.get("material_slots") or []],
                   instance_collection=d.get("instance_collection"),
                   camera=d.get("camera") or {}, props=d.get("props") or {},
                   modifiers=_modifiers_from_dicts(d.get("modifiers")),
                   library=d.get("library"),
                   is_override=d.get("is_override", False))

    def __repr__(self):
        return f"SceneObject({self.name!r}, {self.type})"


class SceneCollection:
    """Named group: objects (linkable to many) + nested child collections."""

    def __init__(self, name, parent=None, hide_render=False,
                 color_tag=None, exclude=False, holdout=False,
                 indirect_only=False, library=None):
        self.name = _name(name, "collection name")
        self.parent = parent
        self.hide_render = bool(hide_render)
        self.objects = []      # object names, insertion order, no dupes
        self.children = []     # child collection names
        # Blender view-layer flags: exclude = not evaluated at all,
        # holdout = renders as a matte occluder, indirect_only = rays
        # only (excluded from the camera pass this rasterizer draws)
        self.color_tag = color_tag
        self.exclude = bool(exclude)
        self.holdout = bool(holdout)
        self.indirect_only = bool(indirect_only)
        self.library = dict(library) if library else None

    def to_dict(self):
        return {"name": self.name, "parent": self.parent,
                "hide_render": self.hide_render,
                "objects": list(self.objects), "children": list(self.children),
                "color_tag": self.color_tag, "exclude": self.exclude,
                "holdout": self.holdout, "indirect_only": self.indirect_only,
                "library": copy.deepcopy(self.library)}

    @classmethod
    def from_dict(cls, d):
        col = cls(d["name"], d.get("parent"), d.get("hide_render", False),
                  color_tag=d.get("color_tag"), exclude=d.get("exclude", False),
                  holdout=d.get("holdout", False),
                  indirect_only=d.get("indirect_only", False),
                  library=d.get("library"))
        col.objects = list(d.get("objects") or [])
        col.children = list(d.get("children") or [])
        return col

    def __repr__(self):
        return f"SceneCollection({self.name!r}, {len(self.objects)} objects)"


class EvaluatedObject:
    """One renderable result of evaluate(): world matrix + effective slots."""

    __slots__ = ("name", "source", "mesh", "matrix", "slots", "casts_shadow", "holdout")

    def __init__(self, name, source, mesh, matrix, slots, casts_shadow,
                 holdout=False):
        self.name = name
        self.source = source
        self.mesh = mesh
        self.matrix = matrix
        self.slots = slots
        self.casts_shadow = casts_shadow
        self.holdout = holdout

    @property
    def location(self):
        return (self.matrix[0][3], self.matrix[1][3], self.matrix[2][3])

    def __repr__(self):
        return f"EvaluatedObject({self.name!r} from {self.source!r})"


class SceneGraph:
    """The whole scene: objects + meshes + collections + camera + lighting."""

    def __init__(self, name="Scene", lighting="noon"):
        self.name = _name(name, "scene name")
        if lighting not in LIGHTING_PRESETS:
            raise _err("E_UNKNOWN_LIGHTING", f"unknown lighting {lighting!r}",
                       "lighting", f"use one of: {', '.join(sorted(LIGHTING_PRESETS))}")
        self.lighting = lighting
        self.objects = {}       # name -> SceneObject, insertion ordered
        self.meshes = {}        # name -> IndexedMesh
        self.collections = {ROOT_COLLECTION: SceneCollection(ROOT_COLLECTION)}
        self.active_camera = None
        self.libraries = {}     # link name -> {path, collection, objects...}
        self._modifier_cache = {}

    # -- lookup ------------------------------------------------------------
    def get(self, name):
        try:
            return self.objects[name]
        except KeyError:
            raise _err("E_NO_OBJECT", f"no object named {name!r}", "object",
                       f"objects: {sorted(self.objects) or 'none yet'}; "
                       "add one with add_box()/add_empty()/add_object()") from None

    def get_collection(self, name):
        try:
            return self.collections[name]
        except KeyError:
            raise _err("E_NO_COLLECTION", f"no collection named {name!r}", "collection",
                       f"collections: {sorted(self.collections)}; "
                       "create one with create_collection()") from None

    def get_mesh(self, name):
        try:
            return self.meshes[name]
        except KeyError:
            raise _err("E_NO_MESH", f"no mesh data named {name!r}", "mesh",
                       f"meshes: {sorted(self.meshes) or 'none yet'}") from None

    def __contains__(self, name):
        return name in self.objects

    def __len__(self):
        return len(self.objects)

    # -- adding --------------------------------------------------------------
    def add_mesh_data(self, mesh):
        mesh.name = _unique(mesh.name, self.meshes)
        self.meshes[mesh.name] = mesh
        return mesh

    def add_object(self, name, type="EMPTY", mesh=None, at=(0, 0, 0),
                   rotate=(0, 0, 0), scale=1.0, pivot=(0, 0, 0), parent=None,
                   collection=None, hide_render=False, casts_shadow=True,
                   instance_collection=None, camera=None, props=None):
        """Add a named object. A taken name auto-renames Blender-style
        (Cube.001) and emits DuplicateNameWarning; it never overwrites."""
        name = _unique_warn(_name(name, "object name"), self.objects, "object")
        mesh_name = None
        if mesh is not None:
            if isinstance(mesh, IndexedMesh):
                mesh_name = self.add_mesh_data(mesh).name
            else:
                mesh_name = self.get_mesh(mesh).name
            if type == "EMPTY":
                type = "MESH"
        if parent is not None:
            self.get(parent)
        if instance_collection is not None:
            self.get_collection(instance_collection)
        obj = SceneObject(name, type, mesh=mesh_name,
                          transform=Transform(at, rotate, scale, pivot),
                          parent=parent, hide_render=hide_render,
                          casts_shadow=casts_shadow,
                          instance_collection=instance_collection,
                          camera=camera, props=props)
        self.objects[name] = obj
        self.link_object(name, collection or ROOT_COLLECTION)
        if type == "CAMERA" and self.active_camera is None:
            self.active_camera = name
        return obj

    def add_empty(self, name="Empty", **kw):
        return self.add_object(name, "EMPTY", **kw)

    def add_camera(self, name="Camera", at=(5, -7, 3), target=(0, 0, 0.7),
                   fov=40, **kw):
        cam = {"fov": float(fov),
               "target": list(_vec3(target, "camera target")) if target else None}
        return self.add_object(name, "CAMERA", at=at, camera=cam, **kw)

    def _add_primitive(self, mesh, kw):
        name = kw.pop("name", None) or mesh.name
        return self.add_object(name, "MESH", mesh=mesh, **kw)

    def add_box(self, name="Cube", size=(1, 1, 1), color=None, material=None, texture=None, **kw):
        return self._add_primitive(
            box_mesh(name, size, material=material, color=color, texture=texture),
            dict(kw, name=name))

    def add_plane(self, name="Plane", size=(2, 2), color=None, material=None, texture=None, **kw):
        return self._add_primitive(
            plane_mesh(name, size, material=material, color=color, texture=texture),
            dict(kw, name=name))

    def add_cylinder(self, name="Cylinder", radius=0.5, height=1.0, sides=24,
                     color=None, material=None, texture=None, **kw):
        return self._add_primitive(
            cylinder_mesh(name, radius, height, sides,
                          material=material, color=color, texture=texture),
            dict(kw, name=name))

    def add_sphere(self, name="Sphere", radius=0.5, segments=24, rings=16,
                   color=None, material=None, texture=None, **kw):
        return self._add_primitive(
            sphere_mesh(name, radius, segments=segments, rings=rings,
                        material=material, color=color, texture=texture),
            dict(kw, name=name))

    # -- hierarchy -----------------------------------------------------------
    def children_of(self, name):
        self.get(name)
        return [o.name for o in self.objects.values() if o.parent == name]

    def roots(self):
        return [o.name for o in self.objects.values() if o.parent is None]

    def descendants(self, name):
        out, stack = [], list(reversed(self.children_of(name)))
        while stack:
            cur = stack.pop()
            out.append(cur)
            stack.extend(reversed(self.children_of(cur)))
        return out

    def traverse(self):
        """Preorder [(depth, name), ...] over the whole hierarchy."""
        out = []

        def walk(name, depth):
            out.append((depth, name))
            for child in self.children_of(name):
                walk(child, depth + 1)

        for root in self.roots():
            walk(root, 0)
        return out

    def world_matrix(self, name):
        obj = self.get(name)
        matrix = obj.transform.matrix()
        seen = {name}
        while obj.parent is not None:
            if obj.parent in seen:
                raise _err("E_PARENT_CYCLE", f"parent cycle at {obj.parent!r}",
                           "parent", "unparent one object in the cycle")
            seen.add(obj.parent)
            obj = self.get(obj.parent)
            matrix = _mat_mul(obj.transform.matrix(), matrix)
        return matrix

    def world_location(self, name):
        m = self.world_matrix(name)
        return (m[0][3], m[1][3], m[2][3])

    def set_parent(self, child, parent, keep_world=False):
        obj = self.get(child)
        if parent is not None:
            self.get(parent)
            if parent == child or parent in self.descendants(child):
                raise _err("E_PARENT_CYCLE",
                           f"cannot parent {child!r} under {parent!r}: cycle",
                           "parent", "pick a parent outside the child's subtree")
        if keep_world:
            world = self.world_matrix(child)
            parent_world = (self.world_matrix(parent) if parent else _IDENTITY)
            local = _mat_mul(_mat_inverse(parent_world), world)
            obj.transform = Transform.from_matrix(local)  # pivot folds in, resets to 0
        obj.parent = parent
        return obj

    def unparent(self, child, keep_world=True):
        return self.set_parent(child, None, keep_world=keep_world)

    def apply_transform(self, name, single_user=False):
        """Bake the local transform into the mesh; reset to identity."""
        obj = self.get(name)
        if obj.type != "MESH" or obj.mesh is None:
            raise _err("E_NOT_MESH", f"{name!r} has no mesh to bake into",
                       "object", "apply_transform works on MESH objects")
        users = [o.name for o in self.objects.values() if o.mesh == obj.mesh]
        mesh = self.get_mesh(obj.mesh)
        if len(users) > 1:
            if not single_user:
                raise _err("E_SHARED_MESH",
                           f"mesh {obj.mesh!r} is shared by {users}; baking would "
                           "change all of them", "mesh",
                           "pass single_user=True to copy the mesh first, or "
                           "duplicate(linked=False)")
            mesh = self.add_mesh_data(mesh.copy())
            obj.mesh = mesh.name
        matrix = obj.transform.matrix()
        normal_m = _normal_matrix(matrix)
        # Vertices bake exactly. Face normals are computed from winding,
        # so a mirrored (negative-determinant) transform must reverse
        # each face or every normal flips inward; corner UVs/attributes
        # reverse with their face. Stored normal attributes bake through
        # the inverse-transpose (correct under non-uniform scale: a plain
        # matrix multiply would skew them toward the stretched axis).
        mesh.vertices = [_mat_point(matrix, v) for v in mesh.vertices]
        for domain in ("point", "corner"):
            for attr_name, values in mesh.attributes[domain].items():
                if attr_name.lower() in ("normal", "normals", "n"):
                    mesh.attributes[domain][attr_name] = [
                        _normalize(_apply3(normal_m, v)) for v in values]
        if _det3(matrix) < 0:
            mesh.faces = [tuple(reversed(face)) for face in mesh.faces]
            spans, start = [], 0
            for face in mesh.faces:
                spans.append((start, start + len(face)))
                start += len(face)
            for layer in mesh.uv_layers.values():
                for lo, hi in spans:
                    layer[lo:hi] = reversed(layer[lo:hi])
            for values in mesh.attributes["corner"].values():
                for lo, hi in spans:
                    values[lo:hi] = reversed(values[lo:hi])
        obj.transform = Transform()
        self._modifier_cache.pop(name, None)
        return obj

    def world_face_normals(self, name):
        """Per-face world normals via the inverse-transpose normal matrix.

        Correct under non-uniform scale (and mirroring): transforming a
        normal by the model matrix itself skews it toward the stretched
        axis, which is the classic squashed-object shading bug. Matches
        the normals build_core() writes for the renderer.
        """
        obj = self.get(name)
        if obj.type != "MESH" or obj.mesh is None:
            raise _err("E_NOT_MESH", f"{name!r} has no mesh normals",
                       "object", "world_face_normals works on MESH objects")
        mesh = self.evaluated_mesh(name)
        normal_m = _normal_matrix(self.world_matrix(name))
        return [_normalize(_apply3(normal_m, mesh.face_normal(i)))
                for i in range(len(mesh.faces))]

    # -- rename / duplicate / delete ------------------------------------------
    def rename(self, old, new):
        obj = self.get(old)
        new = _name(new, "object name")
        if new != old and new in self.objects:
            raise _err("E_NAME_TAKEN", f"object name {new!r} is already used",
                       "name", "pick another name or rename the other object first")
        self.objects = {(new if k == old else k): v
                        for k, v in self.objects.items()}
        obj.name = new
        for other in self.objects.values():
            if other.parent == old:
                other.parent = new
        for col in self.collections.values():
            col.objects = [new if n == old else n for n in col.objects]
        if self.active_camera == old:
            self.active_camera = new
        return obj

    def rename_collection(self, old, new):
        col = self.get_collection(old)
        if old == ROOT_COLLECTION:
            raise _err("E_ROOT_COLLECTION", "the root collection cannot be renamed",
                       "collection", "create a child collection instead")
        new = _name(new, "collection name")
        if new != old and new in self.collections:
            raise _err("E_NAME_TAKEN", f"collection name {new!r} is already used",
                       "name", "pick another name")
        self.collections = {(new if k == old else k): v
                            for k, v in self.collections.items()}
        col.name = new
        for other in self.collections.values():
            if other.parent == old:
                other.parent = new
            other.children = [new if n == old else n for n in other.children]
        for obj in self.objects.values():
            if obj.instance_collection == old:
                obj.instance_collection = new
        return col

    def duplicate(self, name, new_name=None, linked=False, children=False,
                  at_offset=(0, 0, 0)):
        """Copy an object. linked=True shares mesh data; else mesh copies.

        Without new_name the copy auto-names Name.001 (no warning). An
        explicit new_name that is taken warns DuplicateNameWarning and
        auto-renames -- it must never overwrite the existing object.
        """
        src = self.get(name)
        offset = _vec3(at_offset, "at_offset")
        if new_name is not None:
            new_name = _unique_warn(_name(new_name, "object name"),
                                    self.objects, "object")
        mapping = {}

        def copy_one(src_name, parent_name):
            s = self.get(src_name)
            target = (new_name if src_name == name and new_name
                      else _unique(s.name, self.objects))
            mesh_name = s.mesh
            if s.mesh is not None and not linked:
                mesh_name = self.add_mesh_data(
                    self.get_mesh(s.mesh).copy()).name
            obj = SceneObject(
                target, s.type, mesh=mesh_name,
                transform=s.transform.copy(), parent=parent_name,
                hide_render=s.hide_render, casts_shadow=s.casts_shadow,
                material_slots=[slot.copy() if slot else None
                                for slot in s.material_slots],
                instance_collection=s.instance_collection,
                camera=copy.deepcopy(s.camera), props=copy.deepcopy(s.props),
                modifiers=[m.copy() for m in s.modifiers],
                library=copy.deepcopy(s.library),
                is_override=s.is_override)
            if src_name == name:
                loc = obj.transform.location
                obj.transform.location = tuple(loc[i] + offset[i] for i in range(3))
            self.objects[target] = obj
            mapping[src_name] = target
            for col in self.collections.values():
                if src_name in col.objects:
                    col.objects.append(target)
            if children:
                for child in self.children_of(src_name):
                    copy_one(child, target)
            return obj

        return copy_one(name, src.parent)

    def delete(self, name, children="orphan"):
        """children: 'orphan' (unparent, keep world), 'reparent', 'delete'."""
        obj = self.get(name)
        if children not in ("orphan", "reparent", "delete"):
            raise _err("E_BAD_DELETE_MODE",
                       f"children must be orphan/reparent/delete, got {children!r}",
                       "children", "use children='orphan' to keep the subtree")
        kids = self.children_of(name)
        if children == "delete":
            for kid in kids:
                self.delete(kid, children="delete")
        elif children == "reparent":
            for kid in kids:
                self.set_parent(kid, obj.parent, keep_world=True)
        else:
            for kid in kids:
                self.unparent(kid, keep_world=True)
        for col in self.collections.values():
            if name in col.objects:
                col.objects.remove(name)
        del self.objects[name]
        self._modifier_cache.pop(name, None)
        if self.active_camera == name:
            self.active_camera = None
        return name

    def delete_collection(self, name, delete_objects=False):
        col = self.get_collection(name)
        if name == ROOT_COLLECTION:
            raise _err("E_ROOT_COLLECTION", "the root collection cannot be deleted",
                       "collection", "delete its child collections instead")
        for child in list(col.children):
            self.delete_collection(child, delete_objects=delete_objects)
        if delete_objects:
            for obj_name in list(col.objects):
                if obj_name in self.objects:
                    self.delete(obj_name, children="delete")
        if col.parent and col.parent in self.collections:
            parent = self.collections[col.parent]
            if name in parent.children:
                parent.children.remove(name)
        del self.collections[name]
        return name

    # -- collections -----------------------------------------------------------
    def create_collection(self, name, parent=ROOT_COLLECTION,
                          hide_render=False, color_tag=None, exclude=False,
                          holdout=False, indirect_only=False):
        name = _unique_warn(_name(name, "collection name"),
                            self.collections, "collection")
        col = SceneCollection(name, parent=None, hide_render=hide_render,
                              color_tag=color_tag, exclude=exclude,
                              holdout=holdout, indirect_only=indirect_only)
        self.collections[name] = col
        if parent is not None:
            self.set_collection_parent(name, parent)
        return col

    def set_collection_parent(self, name, parent):
        col = self.get_collection(name)
        if name == ROOT_COLLECTION:
            raise _err("E_ROOT_COLLECTION", "the root collection has no parent",
                       "collection", "nest other collections under it instead")
        if parent is not None:
            self.get_collection(parent)
            cursor = parent
            while cursor is not None:
                if cursor == name:
                    raise _err("E_COLLECTION_CYCLE",
                               f"nesting {name!r} under {parent!r} makes a cycle",
                               "collection", "pick a parent outside its subtree")
                cursor = self.collections[cursor].parent
        if col.parent and col.parent in self.collections:
            old = self.collections[col.parent]
            if name in old.children:
                old.children.remove(name)
        col.parent = parent
        if parent is not None:
            self.collections[parent].children.append(name)
        return col

    def link_object(self, object_name, collection_name):
        """Link one object into a collection (many collections allowed)."""
        self.get(object_name)
        col = self.get_collection(collection_name)
        if object_name not in col.objects:
            col.objects.append(object_name)
        return col

    def unlink_object(self, object_name, collection_name):
        col = self.get_collection(collection_name)
        if object_name in col.objects:
            col.objects.remove(object_name)
        return col

    def collections_of(self, object_name):
        self.get(object_name)
        return [c.name for c in self.collections.values()
                if object_name in c.objects]

    def collection_objects(self, name, recursive=True):
        col = self.get_collection(name)
        out = list(col.objects)
        if recursive:
            for child in col.children:
                for obj_name in self.collection_objects(child, recursive=True):
                    if obj_name not in out:
                        out.append(obj_name)
        return out

    def hide_collection(self, name, hide=True):
        col = self.get_collection(name)
        col.hide_render = bool(hide)
        return col

    def show_collection(self, name):
        return self.hide_collection(name, hide=False)

    def instance_collection(self, name, of_collection, at=(0, 0, 0),
                            rotate=(0, 0, 0), scale=1.0, **kw):
        """Place a live instance of a whole collection (EMPTY node).
        kw collection= links the instance node itself into a collection."""
        self.get_collection(of_collection)
        return self.add_object(name, "EMPTY", at=at, rotate=rotate, scale=scale,
                               instance_collection=of_collection, **kw)

    # -- visibility --------------------------------------------------------------
    def _collection_visible(self, name):
        cursor = name
        while cursor is not None:
            col = self.collections.get(cursor)
            if col is None or col.hide_render or col.exclude \
                    or col.indirect_only:
                return False
            cursor = col.parent
        return True

    def is_visible(self, name):
        obj = self.get(name)
        cursor = obj
        while cursor is not None:
            if cursor.hide_render:
                return False
            cursor = self.objects.get(cursor.parent) if cursor.parent else None
        linked = self.collections_of(name)
        return any(self._collection_visible(c) for c in linked)

    def set_hide_render(self, name, hide=True):
        obj = self.get(name)
        obj.hide_render = bool(hide)
        return obj

    # -- material slots ------------------------------------------------------------
    def _mesh_of(self, object_name):
        obj = self.get(object_name)
        if obj.type != "MESH" or obj.mesh is None:
            raise _err("E_NOT_MESH", f"{object_name!r} is a {obj.type}, not a MESH",
                       "object", "material slots live on MESH objects")
        return obj, self.get_mesh(obj.mesh)

    def effective_slots(self, object_name):
        """Resolved slots: object-linked override wins over data slot."""
        obj, mesh = self._mesh_of(object_name)
        out = []
        for i, data_slot in enumerate(mesh.material_slots):
            override = (obj.material_slots[i]
                        if i < len(obj.material_slots) else None)
            if override is not None and override.link == "object":
                out.append(override)
            else:
                out.append(data_slot)
        return out

    def add_slot(self, object_name, material=None, color=None, name=None,
                 link="data", texture=None):
        """Append a slot. link='data' edits shared mesh; 'object' is per-object."""
        obj, mesh = self._mesh_of(object_name)
        if link not in SLOT_LINKS:
            raise _err("E_BAD_SLOT_LINK", f"link must be one of {SLOT_LINKS}",
                       "link", "use link='data' or link='object'")
        if link == "object":
            # slot position is shared (face indices), material is not:
            # data side gets a default placeholder, object side the real one
            index = mesh.add_slot()
            while len(obj.material_slots) < len(mesh.material_slots):
                obj.material_slots.append(None)
            obj.material_slots[index] = MaterialSlot(
                material, color=color, link="object", name=name,
                texture=texture)
        else:
            index = mesh.add_slot(material, color=color, name=name,
                                  texture=texture)
            while len(obj.material_slots) < len(mesh.material_slots):
                obj.material_slots.append(None)
        return index

    def remove_slot(self, object_name, index):
        obj, mesh = self._mesh_of(object_name)
        mesh.remove_slot(index)   # remaps face_materials
        if index < len(obj.material_slots):
            del obj.material_slots[index]
        return index

    def set_slot_material(self, object_name, index, material=None, color=None,
                          name=None, link=None, texture=None):
        obj, mesh = self._mesh_of(object_name)
        if not 0 <= index < len(mesh.material_slots):
            raise _err("E_BAD_SLOT",
                       f"slot {index} outside 0..{len(mesh.material_slots) - 1}",
                       "slot", "add it first with add_slot()")
        current_link = link or self.effective_slots(object_name)[index].link
        slot = MaterialSlot(material, color=color, link=current_link,
                            name=name, texture=texture)
        if current_link == "object":
            while len(obj.material_slots) <= index:
                obj.material_slots.append(None)
            obj.material_slots[index] = slot
        else:
            mesh.material_slots[index] = slot
        return slot

    def set_slot_link(self, object_name, index, link):
        """Switch a slot between data (shared) and object (per-object)."""
        obj, mesh = self._mesh_of(object_name)
        if link not in SLOT_LINKS:
            raise _err("E_BAD_SLOT_LINK", f"link must be one of {SLOT_LINKS}",
                       "link", "use link='data' or link='object'")
        if not 0 <= index < len(mesh.material_slots):
            raise _err("E_BAD_SLOT",
                       f"slot {index} outside 0..{len(mesh.material_slots) - 1}",
                       "slot", "check effective_slots()")
        while len(obj.material_slots) <= index:
            obj.material_slots.append(None)
        if link == "object":
            current = self.effective_slots(object_name)[index]
            override = current.copy()
            override.link = "object"
            obj.material_slots[index] = override
        else:
            obj.material_slots[index] = None
        return self.effective_slots(object_name)[index]

    def assign_faces(self, object_name, face_indices, slot):
        _, mesh = self._mesh_of(object_name)
        mesh.assign_faces(face_indices, slot)
        return mesh

    # -- modifiers (wave19 A01) ----------------------------------------------
    def _modifier_ctx(self, object_name):
        """Reference resolver for modifiers, in object_name's local space."""
        world = self.world_matrix(object_name)
        inverse = _mat_inverse(world)

        def relative(name):
            if name == object_name:
                raise _err("E_MODIFIER_CYCLE",
                           f"modifier on {object_name!r} references itself",
                           "object", "reference a different object")
            return _mat_mul(inverse, self.world_matrix(name))

        def mesh_of(name):
            obj = self.get(name)
            if obj.type != "MESH" or obj.mesh is None:
                raise _err("E_NOT_MESH",
                           f"modifier target {name!r} is a {obj.type}",
                           "object", "reference a MESH object")
            base = self.get_mesh(obj.mesh)  # base mesh: no stack recursion
            matrix = relative(name)
            return IndexedMesh(
                base.name, [_mat_point(matrix, v) for v in base.vertices],
                list(base.faces),
                uv_layers={k: list(v) for k, v in base.uv_layers.items()}
                or None,
                face_materials=list(base.face_materials),
                material_slots=[s.copy() for s in base.material_slots])

        return {"origin_of": lambda n: _mat_point(relative(n), (0, 0, 0)),
                "matrix_of": relative, "mesh_of": mesh_of}

    def add_modifier(self, object_name, type, name=None, index=None,
                     **params):
        """Append (or insert at index) a modifier; returns the Modifier.

        g.add_modifier("Pillar", "array", count=8, offset=(1.2, 0, 0))
        """
        from .modifiers import Modifier
        obj = self.get(object_name)
        if obj.type != "MESH":
            raise _err("E_NOT_MESH",
                       f"modifiers need a MESH, {object_name!r} is {obj.type}",
                       "object", "add modifiers to a mesh object")
        modifier = Modifier(type, name=name, **params)
        modifier.name = _unique(modifier.name,
                                {m.name for m in obj.modifiers})
        if index is None:
            obj.modifiers.append(modifier)
        else:
            obj.modifiers.insert(index, modifier)
        self._modifier_cache.pop(object_name, None)
        return modifier

    def modifiers_of(self, object_name):
        return list(self.get(object_name).modifiers)

    def _find_modifier(self, object_name, modifier):
        obj = self.get(object_name)
        if isinstance(modifier, int):
            try:
                return obj, modifier, obj.modifiers[modifier]
            except IndexError:
                raise _err("E_NO_MODIFIER",
                           f"{object_name!r} has {len(obj.modifiers)} "
                           f"modifiers, no index {modifier}", "modifier",
                           "check modifiers_of()") from None
        for i, mod in enumerate(obj.modifiers):
            if mod.name == modifier:
                return obj, i, mod
        raise _err("E_NO_MODIFIER",
                   f"{object_name!r} has no modifier {modifier!r}",
                   "modifier",
                   f"stack: {[m.name for m in obj.modifiers] or 'empty'}")

    def set_modifier(self, object_name, modifier, show_render=None,
                     show_viewport=None, **params):
        """Edit params/toggles of one stack entry (validated as a whole)."""
        from .modifiers import Modifier
        obj, index, mod = self._find_modifier(object_name, modifier)
        merged = {**mod.params, **params}
        fresh = Modifier(mod.type, name=mod.name, **merged)
        mod.params = fresh.params
        if show_render is not None:
            mod.show_render = bool(show_render)
        if show_viewport is not None:
            mod.show_viewport = bool(show_viewport)
        self._modifier_cache.pop(object_name, None)
        return mod

    def remove_modifier(self, object_name, modifier):
        obj, index, mod = self._find_modifier(object_name, modifier)
        del obj.modifiers[index]
        self._modifier_cache.pop(object_name, None)
        return mod

    def move_modifier(self, object_name, modifier, to_index):
        obj, index, mod = self._find_modifier(object_name, modifier)
        del obj.modifiers[index]
        obj.modifiers.insert(max(0, min(to_index, len(obj.modifiers))), mod)
        self._modifier_cache.pop(object_name, None)
        return mod

    def evaluated_mesh(self, object_name, for_render=True):
        """Base mesh with the modifier stack applied (cached, real geometry).

        The cache key covers the base vertices and every stack entry, so
        editing either re-evaluates; clear_modifier_cache() forces it.
        """
        obj, mesh = self._mesh_of(object_name)
        if not obj.modifiers:
            return mesh
        from .modifiers import apply_modifier_stack
        refs = tuple(
            (key, mod.params.get(key),
             self.world_matrix(mod.params[key])
             if mod.params.get(key) in self.objects else None)
            for mod in obj.modifiers
            for key in ("object", "target", "mirror_object", "object_offset")
            if mod.params.get(key))
        key = (for_render, id(mesh), len(mesh.vertices), len(mesh.faces),
               round(sum(sum(v) for v in mesh.vertices), 6),
               tuple(str(m.to_dict()) for m in obj.modifiers), refs,
               self.world_matrix(object_name))
        cached = self._modifier_cache.get(object_name)
        if cached and cached[0] == key:
            return cached[1]
        out = apply_modifier_stack(mesh, obj.modifiers,
                                   self._modifier_ctx(object_name),
                                   for_render=for_render)
        self._modifier_cache[object_name] = (key, out)
        return out

    def clear_modifier_cache(self):
        self._modifier_cache.clear()

    def apply_modifier(self, object_name, modifier=None, single_user=False):
        """Bake one modifier (default: first enabled) into the mesh data.

        Modifiers above it stay in the stack (Blender applies top-down;
        applying a lower one bakes everything up to it)."""
        obj, mesh = self._mesh_of(object_name)
        if not obj.modifiers:
            raise _err("E_NO_MODIFIER", f"{object_name!r} stack is empty",
                       "modifier", "add_modifier() first")
        if modifier is None:
            index = next((i for i, m in enumerate(obj.modifiers)
                          if m.show_render), 0)
        else:
            _, index, _ = self._find_modifier(object_name, modifier)
        users = [o.name for o in self.objects.values() if o.mesh == obj.mesh]
        if len(users) > 1 and not single_user:
            raise _err("E_SHARED_MESH",
                       f"mesh {obj.mesh!r} is shared by {users}; applying "
                       "would change all of them", "mesh",
                       "pass single_user=True to copy the mesh first")
        from .modifiers import apply_modifier_stack
        baked = apply_modifier_stack(mesh, obj.modifiers[:index + 1],
                                     self._modifier_ctx(object_name))
        baked.name = mesh.name
        if len(users) > 1:
            baked.name = _unique(mesh.name, self.meshes)
            self.meshes[baked.name] = baked
            obj.mesh = baked.name
        else:
            self.meshes[mesh.name] = baked
        del obj.modifiers[:index + 1]
        self._modifier_cache.pop(object_name, None)
        return obj

    def apply_all_modifiers(self, object_name, single_user=False):
        obj = self.get(object_name)
        while obj.modifiers:
            self.apply_modifier(object_name, modifier=0,
                                single_user=single_user)
            single_user = False
        return obj

    # -- advanced objects ------------------------------------------------------
    def find_objects(self, pattern=None, type=None, collection=None,
                     visible=None, has_modifiers=None):
        """Query objects by name glob / type / collection / visibility."""
        import fnmatch
        names = list(self.objects)
        if pattern:
            names = [n for n in names if fnmatch.fnmatch(n, pattern)]
        if type:
            names = [n for n in names if self.objects[n].type == type]
        if collection:
            inside = set(self.collection_objects(collection))
            names = [n for n in names if n in inside]
        if visible is not None:
            names = [n for n in names if self.is_visible(n) == visible]
        if has_modifiers is not None:
            names = [n for n in names
                     if bool(self.objects[n].modifiers) == has_modifiers]
        return names

    def object_bounds(self, object_name, evaluated=True):
        """World-space (lo, hi) of the evaluated mesh."""
        obj = self.get(object_name)
        if obj.type != "MESH" or obj.mesh is None:
            loc = self.world_location(object_name)
            return loc, loc
        mesh = self.evaluated_mesh(object_name) if evaluated \
            else self.get_mesh(obj.mesh)
        matrix = self.world_matrix(object_name)
        points = [_mat_point(matrix, v) for v in mesh.vertices]
        return (tuple(min(p[i] for p in points) for i in range(3)),
                tuple(max(p[i] for p in points) for i in range(3)))

    def origin_set(self, object_name, mode="geometry_to_origin"):
        """Blender Origin: geometry_to_origin / origin_to_geometry /
        origin_to_center_of_mass (vertex centroid). Keeps world place."""
        obj, mesh = self._mesh_of(object_name)
        lo, hi = mesh.bounds()
        centre = tuple((lo[i] + hi[i]) / 2 for i in range(3))
        if mode == "origin_to_center_of_mass":
            centre = tuple(sum(v[i] for v in mesh.vertices)
                           / len(mesh.vertices) for i in range(3))
        elif mode not in ("geometry_to_origin", "origin_to_geometry"):
            raise _err("E_BAD_ORIGIN_MODE", f"unknown origin mode {mode!r}",
                       "mode", "use geometry_to_origin, origin_to_geometry "
                       "or origin_to_center_of_mass")
        users = [o.name for o in self.objects.values() if o.mesh == obj.mesh]
        if len(users) > 1:
            mesh = self.add_mesh_data(mesh.copy())
            obj.mesh = mesh.name
        if mode == "geometry_to_origin":
            # Geometry recentres on the origin and the pivot resets to
            # zero, so the object origin IS the geometry centre (with a
            # stale pivot the centre sat at location - R@S@pivot).
            # Location moves by R@S@(centre-pivot): world place exact.
            delta = tuple(centre[i] - obj.transform.pivot[i]
                          for i in range(3))
            shift = tuple(-c for c in centre)
            mesh.vertices = [tuple(v[i] + shift[i] for i in range(3))
                             for v in mesh.vertices]
            loc = obj.transform.location
            obj.transform.location = tuple(
                loc[i] + _mat_dir(obj.transform.matrix(), delta)[i]
                for i in range(3))
            obj.transform.pivot = (0.0, 0.0, 0.0)
        else:  # origin moves to geometry centre; geometry stays in world
            # matrix = T(loc) @ R @ S @ T(-pivot): changing pivot alone
            # would shift the geometry by -R@S@(centre-pivot), so move
            # the location by the same amount to keep world place exact
            # (wave21: origin_to_geometry previously shifted the mesh).
            delta = tuple(centre[i] - obj.transform.pivot[i]
                          for i in range(3))
            loc = obj.transform.location
            obj.transform.location = tuple(
                loc[i] + _mat_dir(obj.transform.matrix(), delta)[i]
                for i in range(3))
            obj.transform.pivot = centre
        self._modifier_cache.pop(object_name, None)
        return obj

    # -- advanced collections + linking ---------------------------------------
    def set_collection_flags(self, name, hide_render=None, exclude=None,
                             holdout=None, indirect_only=None,
                             color_tag=None):
        col = self.get_collection(name)
        for attr, value in (("hide_render", hide_render),
                            ("exclude", exclude), ("holdout", holdout),
                            ("indirect_only", indirect_only)):
            if value is not None:
                setattr(col, attr, bool(value))
        if color_tag is not None:
            col.color_tag = color_tag
        return col

    def move_to_collection(self, object_name, collection_name):
        """Link into one collection and unlink from every other."""
        self.get(object_name)
        self.get_collection(collection_name)
        for col in self.collections.values():
            if object_name in col.objects and col.name != collection_name:
                col.objects.remove(object_name)
        return self.link_object(object_name, collection_name)

    def link_objects(self, object_names, collection_name):
        for name in object_names:
            self.link_object(name, collection_name)
        return self.get_collection(collection_name)

    def duplicate_collection(self, name, new_name=None, linked=False):
        """Copy a collection tree. linked=True shares the same objects
        (Blender linked duplicate); else objects+meshes are copied."""
        src = self.get_collection(name)
        if name == ROOT_COLLECTION:
            raise _err("E_ROOT_COLLECTION", "cannot duplicate the root",
                       "collection", "duplicate a child collection")
        # no new_name = auto .001 (no warning); explicit taken name warns
        created = self.create_collection(
            new_name if new_name is not None
            else _unique(name, self.collections),
                                         parent=src.parent,
                                         hide_render=src.hide_render)
        created.color_tag = src.color_tag
        for obj_name in src.objects:
            if linked:
                self.link_object(obj_name, created.name)
            else:
                copy_obj = self.duplicate(obj_name)
                self.move_to_collection(copy_obj.name, created.name)
        for child in src.children:
            child_copy = self.duplicate_collection(child, linked=linked)
            self.set_collection_parent(child_copy.name, created.name)
        return created

    def collection_bounds(self, name):
        points = []
        for obj_name in self.collection_objects(name):
            lo, hi = self.object_bounds(obj_name)
            points += [lo, hi]
        if not points:
            raise _err("E_EMPTY_COLLECTION",
                       f"collection {name!r} has no objects", "collection",
                       "link objects into it first")
        return (tuple(min(p[i] for p in points) for i in range(3)),
                tuple(max(p[i] for p in points) for i in range(3)))

    def make_collection_instance_real(self, object_name):
        """Expand a collection instance into real duplicated objects."""
        obj = self.get(object_name)
        if not obj.instance_collection:
            raise _err("E_NOT_INSTANCE",
                       f"{object_name!r} is not a collection instance",
                       "object", "instance_collection() creates one")
        made = []
        for src_name in self.collection_objects(obj.instance_collection):
            src = self.objects[src_name]
            if src.type != "MESH":
                continue
            dup = self.duplicate(src_name)
            world = _mat_mul(self.world_matrix(object_name),
                             self.world_matrix(src_name))
            dup.parent = None
            dup.transform = Transform.from_matrix(world)
            made.append(dup.name)
        return made

    def link_collection(self, source, collection=None, name=None,
                        parent_collection=ROOT_COLLECTION):
        """Link a collection from another SceneGraph or .scene.json file.

        Linked objects/meshes are embedded copies tagged with their
        library source (so the scene still renders if the file moves);
        they are read-only by convention until make_override()/make_local().
        Returns the new local collection. relink_library() re-reads the
        source and re-applies overrides."""
        if isinstance(source, SceneGraph):
            src_graph, path = source, None
        else:
            path = str(source)
            src_graph = SceneGraph.load(path)
        collection = collection or next(
            (c for c in src_graph.collections if c != ROOT_COLLECTION),
            ROOT_COLLECTION)
        src_col = src_graph.get_collection(collection)
        link_name = _unique(name or collection, self.libraries)
        local = self.create_collection(name or collection,
                                       parent=parent_collection)
        local.library = {"library": link_name, "source_collection": collection,
                         "path": path}
        mapping = {}
        for src_name in src_graph.collection_objects(collection):
            src = src_graph.objects[src_name]
            mesh_name = None
            if src.mesh is not None:
                mesh_name = self.add_mesh_data(
                    src_graph.get_mesh(src.mesh).copy()).name
            new = self.add_object(
                src_name, src.type, mesh=mesh_name,
                at=src.transform.location, rotate=src.transform.rotation,
                scale=src.transform.scale, pivot=src.transform.pivot,
                collection=local.name, hide_render=src.hide_render,
                casts_shadow=src.casts_shadow,
                instance_collection=None, camera=copy.deepcopy(src.camera),
                props=copy.deepcopy(src.props))
            new.material_slots = [s.copy() if s else None
                                  for s in src.material_slots]
            new.modifiers = [m.copy() for m in src.modifiers]
            new.library = {"library": link_name, "source_object": src_name,
                           "source_collection": collection, "path": path}
            mapping[src_name] = new.name
        for src_name, new_name in mapping.items():
            parent = src_graph.objects[src_name].parent
            if parent in mapping:
                self.objects[new_name].parent = mapping[parent]
        self.libraries[link_name] = {
            "path": path, "source_collection": collection,
            "local_collection": local.name, "objects": mapping,
            "source_scene": src_graph.name}
        return local

    def make_override(self, object_name):
        """Library override: this linked object may now diverge locally
        (transform / hide / material slots / modifier toggles)."""
        obj = self.get(object_name)
        if not obj.library:
            raise _err("E_NOT_LINKED", f"{object_name!r} is not linked",
                       "object", "only linked objects need an override")
        obj.is_override = True
        return obj

    def make_local(self, name):
        """Detach a linked collection (or one object) from its library."""
        if name in self.collections and self.collections[name].library:
            col = self.collections[name]
            for obj_name in self.collection_objects(name):
                obj = self.objects[obj_name]
                obj.library = None
                obj.is_override = False
            link = col.library.get("library")
            col.library = None
            self.libraries.pop(link, None)
            return col
        obj = self.get(name)
        obj.library = None
        obj.is_override = False
        return obj

    def relink_library(self, link_name, source=None):
        """Re-read a linked collection from its source, keeping overrides
        (transform/hide/material colour of is_override objects)."""
        entry = self.libraries.get(link_name)
        if entry is None:
            raise _err("E_NO_LIBRARY", f"no library link {link_name!r}",
                       "library", f"links: {sorted(self.libraries)}")
        source = source or entry.get("path")
        if source is None:
            raise _err("E_NO_LIBRARY_PATH",
                       f"library {link_name!r} was linked from memory",
                       "library", "pass source=<graph or .scene.json path>")
        overrides = {}
        for src_name, local_name in entry["objects"].items():
            obj = self.objects.get(local_name)
            if obj is not None and obj.is_override:
                overrides[src_name] = {
                    "transform": obj.transform.copy(),
                    "hide_render": obj.hide_render,
                    "slots": [s.copy() if s else None
                              for s in obj.material_slots],
                    "modifiers": [m.copy() for m in obj.modifiers]}
        local_collection = entry["local_collection"]
        parent = self.collections[local_collection].parent
        self.unlink_library(link_name)
        local = self.link_collection(source, entry["source_collection"],
                                     name=link_name,
                                     parent_collection=parent
                                     or ROOT_COLLECTION)
        if local.name != local_collection:
            self.rename_collection(local.name, local_collection)
        for src_name, saved in overrides.items():
            new_name = self.libraries[link_name]["objects"].get(src_name)
            if new_name:
                obj = self.objects[new_name]
                obj.is_override = True
                obj.transform = saved["transform"]
                obj.hide_render = saved["hide_render"]
                obj.material_slots = saved["slots"]
                obj.modifiers = saved["modifiers"]
        return self.collections[local_collection]

    def unlink_library(self, link_name, make_local=False):
        entry = self.libraries.get(link_name)
        if entry is None:
            raise _err("E_NO_LIBRARY", f"no library link {link_name!r}",
                       "library", f"links: {sorted(self.libraries)}")
        if make_local:
            return self.make_local(entry["local_collection"])
        for local_name in list(entry["objects"].values()):
            if local_name in self.objects:
                self.delete(local_name, children="orphan")
        if entry["local_collection"] in self.collections:
            self.delete_collection(entry["local_collection"])
        self.libraries.pop(link_name, None)
        return link_name

    def library_status(self):
        out = {}
        for link, entry in self.libraries.items():
            path = entry.get("path")
            out[link] = {
                "path": path,
                "source_collection": entry.get("source_collection"),
                "local_collection": entry.get("local_collection"),
                "objects": len(entry.get("objects") or {}),
                "file_exists": bool(path and os.path.isfile(path)),
                "overrides": sum(
                    1 for n in (entry.get("objects") or {}).values()
                    if n in self.objects and self.objects[n].is_override)}
        return out

    # -- evaluate + build ------------------------------------------------------------
    def evaluate(self):
        """Visible MESH objects (+ collection instances) with world matrices.

        Instance expansion respects each source object's hide_render and
        nested collection hiding, but not the source collection's own
        scene visibility (that is the point of instancing a hidden set).
        """
        out = []

        def emit(obj, matrix, prefix):
            mesh = self.evaluated_mesh(obj.name)
            slots = self.effective_slots(obj.name)
            while len(slots) < len(mesh.material_slots):
                slots.append(mesh.material_slots[len(slots)])
            holdout = any(self.collections[c].holdout
                          for c in self.collections_of(obj.name)
                          if c in self.collections)
            out.append(EvaluatedObject(
                prefix + obj.name, obj.name, mesh, matrix,
                slots, obj.casts_shadow, holdout=holdout))

        def expand_collection(col_name, base_matrix, prefix, stack):
            if col_name in stack:
                raise _err("E_INSTANCE_CYCLE",
                           f"collection instance cycle: {' -> '.join(stack + [col_name])}",
                           "instance_collection",
                           "remove the instance that loops back")
            if len(stack) >= 8:
                raise _err("E_INSTANCE_DEPTH", "collection instances nest over 8 deep",
                           "instance_collection", "flatten one level")
            col = self.get_collection(col_name)
            for obj_name in col.objects:
                obj = self.objects.get(obj_name)
                if obj is None or obj.hide_render or obj_name in operands:
                    continue
                matrix = _mat_mul(base_matrix, self.world_matrix(obj_name))
                if obj.type == "MESH" and obj.mesh:
                    emit(obj, matrix, prefix)
                if obj.instance_collection:
                    expand_collection(obj.instance_collection, matrix,
                                      prefix + obj.name + "/", stack + [col_name])
            for child in col.children:
                if not self.collections[child].hide_render:
                    expand_collection(child, base_matrix, prefix,
                                      stack + [col_name])

        operands = {m.params.get("object")
                    for o in self.objects.values() for m in o.modifiers
                    if m.type == "boolean" and m.show_render
                    and m.params.get("hide_operand")}
        for name in self.roots():
            for node in [name] + self.descendants(name):
                obj = self.objects[node]
                if node in operands or not self.is_visible(node):
                    continue
                if obj.type == "MESH" and obj.mesh:
                    emit(obj, self.world_matrix(node), "")
                if obj.instance_collection:
                    expand_collection(obj.instance_collection,
                                      self.world_matrix(node),
                                      node + "/", [])
        # instance expansion can repeat a directly-visible object once per
        # instance (intended); direct duplicates cannot occur (one node once)
        return out

    def build_core(self, ground="sage", ground_size=24.0, camera=None):
        """-> (real ashen_core Scene, Camera). World transforms are baked
        into expanded triangles grouped by material slot, so parent
        rotation/scale and per-face slots render exactly. The active UV
        layer and slot albedo textures go to core and render in GL."""
        from . import scene_easy as _se

        preset = LIGHTING_PRESETS[self.lighting]
        sun = _se.Sun(preset["direction"], preset["power"], preset["color"])
        scene = _se.Scene(sun=sun, ambient=preset["ambient"], fog=preset["fog"],
                          horizon=preset["horizon"], zenith=preset["zenith"])
        mesh_cls = _core_mesh_class()
        # ground auto-added by default (top z=0); ground=None removes it
        scene.ground_auto_added = ground is not None
        if ground is not None:
            ground_mesh = box_mesh("Ground", (ground_size, ground_size, 0.2),
                                   material="matte", color=ground)
            self._add_evaluated(scene, mesh_cls, EvaluatedObject(
                "Ground", "Ground", ground_mesh,
                Transform(location=(0, 0, -0.2)).matrix(),
                ground_mesh.material_slots, False))
        for evaluated in self.evaluate():
            self._add_evaluated(scene, mesh_cls, evaluated)
        return scene, self._build_camera(camera)

    def _add_evaluated(self, scene, mesh_cls, evaluated):
        import numpy as np

        mesh = evaluated.mesh
        layer = mesh.uv_layers.get(mesh.active_uv) if mesh.active_uv else None
        corner_start, start = [], 0
        for face in mesh.faces:
            corner_start.append(start)
            start += len(face)
        by_slot = {}
        for face_index, tri in mesh.triangulate():
            by_slot.setdefault(mesh.face_materials[face_index], []).append(
                (face_index, tri))
        for slot_index, tris in sorted(by_slot.items()):
            positions, normals, uvs = [], [], []
            mirror = _det3(evaluated.matrix) < 0
            for face_index, tri in tris:
                if mirror:
                    # mirrored transform flips winding; reversing keeps
                    # the geometric normal outward (= inverse-transpose
                    # normal), instead of shading the inside of the mesh
                    tri = tuple(reversed(tri))
                world = [_mat_point(evaluated.matrix, mesh.vertices[vi])
                         for vi in tri]
                if _tri_area2(world) < 1e-14:
                    continue  # degenerate (e.g. sphere pole fan)
                u = tuple(world[1][i] - world[0][i] for i in range(3))
                v = tuple(world[2][i] - world[0][i] for i in range(3))
                face_normal = _normalize((
                    u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0]))
                positions.extend(world)
                normals.extend([face_normal] * 3)
                if layer is not None:
                    face = mesh.faces[face_index]
                    uvs.extend(layer[corner_start[face_index] + face.index(vi)]
                               for vi in tri)
            if not positions:
                continue
            core_mesh = mesh_cls(
                np.asarray(positions, dtype="f4"),
                np.asarray(normals, dtype="f4"),
                np.asarray(uvs, dtype="f4") if layer is not None else None)
            slot = evaluated.slots[slot_index]
            if getattr(evaluated, "holdout", False):
                material = make_material({"color": "#000000",
                                          "roughness": 1.0})
            else:
                material = make_material(
                    {k: v for k, v in slot.material.items() if k != "name"},
                    texture=slot.texture)
            scene.add(core_mesh, material, (0, 0, 0),
                      casts_shadow=evaluated.casts_shadow)

    def _build_camera(self, camera=None):
        from . import scene_easy as _se

        name = camera or self.active_camera
        if name is None:
            return make_camera("hero")
        obj = self.get(name)
        if obj.type != "CAMERA":
            raise _err("E_NOT_CAMERA", f"{name!r} is a {obj.type}, not a CAMERA",
                       "camera", "add one with add_camera() or pass camera=None")
        eye = self.world_location(name)
        target = obj.camera.get("target")
        if not target:
            forward = _mat_dir(self.world_matrix(name), (0, 1, 0))
            target = tuple(eye[i] + forward[i] for i in range(3))
        return _se.Camera.look_at(eye, tuple(target),
                                  obj.camera.get("fov", 40))


    # -- film / easy organisation -------------------------------------------
    def bounds(self, names=None):
        """World bounds {min,max,center,size} for names (default: meshes)."""
        names = list(names) if names else [n for n, o in self.objects.items()
                                           if o.type == "MESH"]
        if not names:
            raise _err("E_EMPTY_SCENE", "no mesh objects to bound", "bounds",
                       "add a mesh first, e.g. add_box('Crate')")
        pts = []
        for name in names:
            lo, hi = self.object_bounds(name); pts += [lo, hi]
        lo = [min(p[i] for p in pts) for i in range(3)]
        hi = [max(p[i] for p in pts) for i in range(3)]
        return {"min": lo, "max": hi,
                "center": [(lo[i] + hi[i]) / 2 for i in range(3)],
                "size": [hi[i] - lo[i] for i in range(3)], "objects": names}

    def frame_camera(self, names=None, aspect="16:9", lens_mm=35,
                     margin=0.12, view="hero", camera="Camera"):
        """Create/aim active camera so named objects fit the frame."""
        plan = frame_bounds(self.bounds(names), aspect=aspect,
                            lens_mm=lens_mm, margin=margin, view=view)
        cam = make_camera(view=view, target=tuple(plan["target"]),
                          distance=plan["distance"], fov=plan["fov"])
        if camera in self.objects:
            obj = self.get(camera)
            obj.transform.location = tuple(cam.eye)
            obj.camera.update(target=list(plan["target"]), fov=plan["fov"],
                              lens_mm=lens_mm, aspect=str(aspect))
        else:
            obj = self.add_camera(camera, at=tuple(cam.eye),
                                  target=tuple(plan["target"]),
                                  fov=plan["fov"])
            obj.camera.update(lens_mm=lens_mm, aspect=str(aspect))
        self.active_camera = camera
        return plan

    def add_shot_camera(self, name="Camera", size="medium",
                        subject_height=1.8, at=(0, 0, 0), aspect="16:9",
                        lens_mm=None, move="still", seconds=4.0, fps=24):
        """Camera from film words + stored move path in camera props.

            g.add_shot_camera("CU", "close_up", subject_height=1.8,
                              move="push", seconds=3)
        Path survives save/load (plain JSON in obj.camera['path']).
        """
        plan = shot_plan(size, subject_height=subject_height, aspect=aspect,
                         lens_mm=lens_mm, at=at)
        cam = make_camera(view=plan["view"], target=tuple(plan["target"]),
                          distance=plan["distance"], fov=plan["fov"])
        obj = self.add_camera(name, at=tuple(cam.eye),
                              target=tuple(plan["target"]), fov=plan["fov"])
        obj.camera.update(shot=plan["shot"], lens_mm=plan["lens_mm"],
                          aspect=str(aspect), move=move, seconds=float(seconds),
                          fps=fps, path=camera_path(
                              move, eye=tuple(cam.eye),
                              target=tuple(plan["target"]), seconds=seconds,
                              fps=fps, fov=plan["fov"]))
        self.active_camera = name
        return obj

    def camera_rig(self, name="Rig", target=(0, 0, 0.7), distance=8.0,
                   height=3.0, fov=40):
        """EMPTY rig at target + CAMERA child: rotate rig = orbit shot."""
        rig = self.add_empty(name, at=tuple(target))
        cam_name = name + "_Camera"
        cam = self.add_camera(cam_name, at=(target[0] + distance * 0.55,
                                            target[1] - distance,
                                            target[2] + height),
                              target=tuple(target), fov=fov)
        self.set_parent(cam_name, name, keep_world=True)
        self.active_camera = cam_name
        return rig

    def look_at(self, name, target=(0, 0, 0.7)):
        """Aim a CAMERA (or rotate any object) at a world point/name."""
        obj = self.get(name)
        if isinstance(target, str):
            target = self.world_location(target)
        target = _vec3(target, "look_at target")
        if obj.type == "CAMERA":
            obj.camera["target"] = list(target)
            return obj
        loc = self.world_location(name)
        d = [target[i] - loc[i] for i in range(3)]
        yaw = math.degrees(math.atan2(d[0], d[1])) if d[0] or d[1] else 0.0
        pitch = -math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]) or 1.0))
        obj.transform.rotation = (pitch, 0.0, -yaw)
        return obj

    def group(self, collection, names, parent=None):
        """Put names in a collection (created if needed). Returns it."""
        if collection not in self.collections:
            self.create_collection(collection)
        for name in names:
            self.link_object(name, collection)
        if parent:
            for name in names:
                self.set_parent(name, parent, keep_world=True)
        return self.get_collection(collection)

    def isolate(self, names, hide=True):
        """Hide everything except names (+cameras); isolate([]) unhides all."""
        keep = set(names or [])
        for obj in self.objects.values():
            obj.hide_render = bool(hide and keep and obj.name not in keep
                                   and obj.type != "CAMERA")
        return sorted(keep)

    def stats(self):
        """Counts an agent can budget with: types, tris, slots, cameras."""
        by_type = {}
        for o in self.objects.values():
            by_type[o.type] = by_type.get(o.type, 0) + 1
        tris = sum(len(m.triangulate()) for m in self.meshes.values())
        return {"objects": len(self.objects), "by_type": by_type,
                "meshes": len(self.meshes), "triangles": tris,
                "vertices": sum(len(m.vertices) for m in self.meshes.values()),
                "collections": len(self.collections),
                "cameras": [n for n, o in self.objects.items()
                            if o.type == "CAMERA"],
                "active_camera": self.active_camera,
                "evaluated": len(self.evaluate())}

    def rename_pattern(self, pattern, template="{name}_{i:02d}"):
        """Rename glob matches in order; returns {old: new}."""
        out = {}
        for i, old in enumerate(self.find_objects(pattern=pattern), 1):
            new = template.format(name=old, i=i)
            if new != old and new not in self.objects:
                self.rename(old, new); out[old] = new
        return out

    def duplicate_row(self, name, count=3, spacing=2.0, axis="x"):
        """Linked duplicates in a row (shared mesh = light RAM)."""
        made = []
        loc = self.get(name).transform.location
        for i in range(1, count):
            dup = self.duplicate(name, linked=True)
            off = list(loc); off["xyz".index(axis)] += spacing * i
            dup.transform.location = tuple(off); made.append(dup.name)
        return made

    # -- describe / check ------------------------------------------------------------
    def describe(self):
        try:
            evaluated = len(self.evaluate())
        except Exception:
            evaluated = -1  # broken stack/ref: check() names the issue
        return {
            "name": self.name, "lighting": self.lighting,
            "objects": len(self.objects),
            "meshes": len(self.meshes),
            "collections": len(self.collections),
            "vertices": sum(len(m.vertices) for m in self.meshes.values()),
            "faces": sum(len(m.faces) for m in self.meshes.values()),
            "material_slots": sum(len(m.material_slots)
                                  for m in self.meshes.values()),
            "uv_layers": sum(len(m.uv_layers) for m in self.meshes.values()),
            "hidden_objects": sum(1 for o in self.objects.values()
                                  if o.hide_render),
            "hidden_collections": sum(1 for c in self.collections.values()
                                      if c.hide_render),
            "active_camera": self.active_camera,
            "modifiers": sum(len(o.modifiers) for o in self.objects.values()),
            "libraries": len(self.libraries),
            "linked_objects": sum(1 for o in self.objects.values()
                                  if o.library),
            "evaluated": evaluated,
            "hierarchy": [name for _, name in self.traverse()],
        }

    def check(self):
        issues = []

        def issue(code, what, where, fix):
            issues.append({"code": code, "what": what, "where": where, "fix": fix})

        for obj in self.objects.values():
            if obj.parent is not None and obj.parent not in self.objects:
                issue("E_ORPHAN_PARENT", f"{obj.name} parent {obj.parent!r} missing",
                      obj.name, "set_parent() to an existing object or None")
            if obj.type == "MESH" and obj.mesh not in self.meshes:
                issue("E_MISSING_MESH", f"{obj.name} mesh {obj.mesh!r} missing",
                      obj.name, "assign existing mesh data")
            if obj.instance_collection and \
                    obj.instance_collection not in self.collections:
                issue("E_MISSING_COLLECTION",
                      f"{obj.name} instances missing {obj.instance_collection!r}",
                      obj.name, "create the collection or clear the instance")
            if not self.collections_of(obj.name):
                issue("E_UNLINKED_OBJECT", f"{obj.name} is in no collection "
                      "(will not render)", obj.name,
                      "link_object() it into a collection")
        for col in self.collections.values():
            for obj_name in col.objects:
                if obj_name not in self.objects:
                    issue("E_MISSING_OBJECT",
                          f"collection {col.name} links missing {obj_name!r}",
                          col.name, "unlink_object() it")
        for obj in self.objects.values():
            for mod in obj.modifiers:
                for key in ("object", "target", "mirror_object",
                            "object_offset"):
                    ref = mod.params.get(key)
                    if ref and ref not in self.objects:
                        issue("E_MODIFIER_REF",
                              f"{obj.name} modifier {mod.name!r} references "
                              f"missing object {ref!r}", obj.name,
                              "add that object or clear the reference")
        if self.active_camera and self.active_camera not in self.objects:
            issue("E_MISSING_CAMERA", f"active camera {self.active_camera!r} missing",
                  "active_camera", "add_camera() or set active_camera=None")
        return {"ok": not issues, "issues": issues,
                "counts": {k: v for k, v in self.describe().items()
                           if isinstance(v, int)}}

    # -- save / load ------------------------------------------------------------------
    def to_dict(self):
        return {
            "format": SCENE_FORMAT, "version": SCENE_VERSION,
            "name": self.name, "lighting": self.lighting,
            "active_camera": self.active_camera,
            "meshes": [m.to_dict() for m in self.meshes.values()],
            "objects": [o.to_dict() for o in self.objects.values()],
            "collections": [c.to_dict() for c in self.collections.values()],
            "libraries": copy.deepcopy(self.libraries),
        }

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise _err("E_BAD_SCENE", f"scene data must be a dict, got {type(data).__name__}",
                       "scene", "load a file written by SceneGraph.save()")
        version = data.get("version")
        if version == 1:
            data = _migrate_v1(data)
            version = SCENE_VERSION
        if version != SCENE_VERSION:
            raise _err("E_SCENE_VERSION",
                       f"scene version {version!r} is not supported "
                       f"(this build reads 1..{SCENE_VERSION})", "version",
                       "re-save the scene with a matching ashen_easy, or "
                       "migrate it forward first")
        if data.get("format") not in (None, SCENE_FORMAT):
            raise _err("E_BAD_SCENE", f"format {data.get('format')!r} is not {SCENE_FORMAT!r}",
                       "format", "load a file written by SceneGraph.save()")
        graph = cls(data.get("name", "Scene"), data.get("lighting", "noon"))
        graph.meshes = {}
        for mesh_data in data.get("meshes") or []:
            mesh = IndexedMesh.from_dict(mesh_data)
            if mesh.name in graph.meshes:
                raise _err("E_DUPLICATE_MESH", f"duplicate mesh {mesh.name!r} in file",
                           "meshes", "mesh names must be unique")
            graph.meshes[mesh.name] = mesh
        graph.collections = {}
        for col_data in data.get("collections") or []:
            col = SceneCollection.from_dict(col_data)
            graph.collections[col.name] = col
        if ROOT_COLLECTION not in graph.collections:
            graph.collections = {ROOT_COLLECTION: SceneCollection(ROOT_COLLECTION),
                                 **graph.collections}
        graph.objects = {}
        for obj_data in data.get("objects") or []:
            obj = SceneObject.from_dict(obj_data)
            if obj.name in graph.objects:
                raise _err("E_DUPLICATE_OBJECT",
                           f"duplicate object {obj.name!r} in file", "objects",
                           "object names must be unique")
            graph.objects[obj.name] = obj
        graph.active_camera = data.get("active_camera")
        graph.libraries = copy.deepcopy(data.get("libraries") or {})
        problems = [i for i in graph.check()["issues"]
                    if i["code"] != "E_UNLINKED_OBJECT"]
        if problems:
            first = problems[0]
            raise _err(first["code"], f"saved scene is broken: {first['what']}",
                       first["where"], first["fix"])
        return graph

    def dumps(self):
        return json.dumps(self.to_dict(), indent=1, sort_keys=False) + "\n"

    @classmethod
    def loads(cls, text):
        try:
            data = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise _err("E_BAD_SCENE_JSON", f"scene JSON does not parse ({exc})",
                       "scene", "load a file written by SceneGraph.save()") from exc
        return cls.from_dict(data)

    def save(self, path):
        """Atomic save: write temp file in same folder, then replace."""
        path = str(path)
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(self.dumps())
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path):
        path = str(path)
        if not os.path.isfile(path):
            raise _err("E_NO_SCENE_FILE", f"no scene file at {path!r}", "path",
                       "save one first with graph.save(path), or fix the path")
        with open(path, encoding="utf-8") as handle:
            return cls.loads(handle.read())

    def save_autosave(self, path):
        return self.save(str(path) + ".autosave")

    @classmethod
    def recover(cls, path):
        """Load the autosave beside `path` if one exists, else `path`."""
        autosave = str(path) + ".autosave"
        if os.path.isfile(autosave):
            return cls.load(autosave)
        return cls.load(path)

    @staticmethod
    def has_recovery(path):
        return os.path.isfile(str(path) + ".autosave")

    @staticmethod
    def clear_autosave(path):
        autosave = str(path) + ".autosave"
        if os.path.isfile(autosave):
            os.remove(autosave)
            return True
        return False


def _migrate_v1(data):
    """v1: {version:1, objects:[{name, location, mesh:{vertices, faces,
    material}}]} -> v2 with root collection + one data slot per mesh."""
    meshes, objects, root_objects = [], [], []
    for entry in data.get("objects") or []:
        name = entry.get("name", "Object")
        mesh_data = entry.get("mesh")
        mesh_name = None
        if mesh_data:
            mesh_name = mesh_data.get("name", name)
            material = mesh_data.get("material")
            slot = MaterialSlot(material) if material else MaterialSlot()
            meshes.append(IndexedMesh(
                mesh_name, mesh_data["vertices"], mesh_data["faces"],
                material_slots=[slot]).to_dict())
        objects.append({
            "name": name, "type": "MESH" if mesh_data else "EMPTY",
            "mesh": mesh_name, "parent": entry.get("parent"),
            "transform": {"location": entry.get("location", [0, 0, 0]),
                          "rotation": entry.get("rotation", [0, 0, 0]),
                          "scale": entry.get("scale", [1, 1, 1]),
                          "pivot": [0, 0, 0]},
            "hide_render": entry.get("hide_render", False),
            "casts_shadow": True, "material_slots": [],
            "instance_collection": None, "camera": {}, "props": {}})
        root_objects.append(name)
    return {"format": SCENE_FORMAT, "version": SCENE_VERSION,
            "name": data.get("name", "Scene"),
            "lighting": data.get("lighting", "noon"),
            "active_camera": None, "meshes": meshes, "objects": objects,
            "collections": [{"name": ROOT_COLLECTION, "parent": None,
                             "hide_render": False, "objects": root_objects,
                             "children": []}]}


def _core_mesh_class():
    """Mesh from the SAME module object as scene_easy.Scene, so isinstance
    checks in core Scene.add pass whichever import path loaded the core
    (installed ashen_core vs the _ashen_core_real file fallback)."""
    import sys

    from . import scene_easy

    module = sys.modules.get(scene_easy.Scene.__module__)
    if module is not None and hasattr(module, "Mesh"):
        return module.Mesh
    raise _err("E_NO_CORE", "could not import the real ashen_core Mesh",
               "ashen_core", "install Ashen Core or keep contrib/ inside the repo")
