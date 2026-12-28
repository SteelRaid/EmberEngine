"""Easy 3D model import/export for Ashen — one call, auto-detected format.

    from formats import load_model, save_model, supported_formats
    model = load_model("hero.glb")          # or .obj/.stl/.ply/.dae/...
    print(model.vertex_count, model.face_count)
    save_model(model, "hero.obj")
    mesh = model.to_ashen_mesh()            # ashen_core Mesh (needs numpy)

Honest capability split (see ``supported_formats()`` / ``FORMATS``):

* Native pure-Python (stdlib only, tested): import AND export OBJ, STL
  (ascii+binary), PLY (ascii+binary), glTF 2.0 JSON, GLB, DAE/Collada
  (mesh + normals/UVs + skin weights), X3D (IndexedFaceSet + normals/UVs),
  3DS (mesh chunks), USDA, USDZ containing USDA, Alembic Ogawa (.abc),
  FBX (binary 7.x + ASCII subset, ``fbx_io.py``), OFF/NOFF/STOFF, BVH
  (skeleton + motion, no mesh faces). That is 14 native import and 14
  native export formats.
* External library required: USDC binary (and USDZ containing USDC),
  HDF5-flavour Alembic, Blend. If ``pxr`` / ``trimesh`` happen to be
  installed they are used for import; otherwise
  :class:`FormatUnavailable` is raised with an install hint and the
  correct verb (import vs export). Nothing is silently faked: USDC and
  Blend export have no tested writer here even when a reader library is
  present, and say so. FBX/Alembic interop with the Autodesk/Alembic
  SDKs is unverified in this environment (neither installed); the
  native subsets round-trip through our own reader/writer in tests.

USD depth (``usd_abc.py``): USDA hierarchy + xformOps composed to world
space, ``.timeSamples`` interpolation, variant sets, faceVarying
normals/UVs, geometric prims; ``load_model(path, time=..., variants=...)``.
Composition arcs / UsdShade networks / skel are reported, not evaluated.
Alembic depth: Ogawa container, object hierarchy, time samplings,
PolyMesh P/faceIndices/faceCounts/N/uv, .xform chain; HDF5 refused.
FBX depth: geometry/normals/UVs/materials, Model hierarchy transforms,
skin clusters, Lcl animation curves; blend shapes/constraints not kept.
glTF depth: sparse accessors, morph targets + weights, materials with
per-face assignment, COLOR_0, skins + animations round-trip; Draco /
texture image decoding are not native (image URIs counted in metadata).

Faces are always triangulated (fan) on import. Normals/UVs are per-vertex
when the source provides them, else empty. Skinning/animation: glTF/GLB
JOINTS_0/WEIGHTS_0, skins (joint hierarchy + inverse bind matrices) and
animations (times/values/interpolation) are decoded into
``Model.joint_indices`` / ``joint_weights`` / ``skins`` / ``animations``
and written back on glTF/GLB and FBX export; BVH skeleton+motion
round-trips; DAE skin weights are decoded (top-4 per vertex) and written
back as a Collada controller. DAE animation graphs are detected in
``metadata`` but not preserved -- that limit is stated, not hidden. STL
and plain OFF carry geometry only (NOFF/STOFF carry normals or UVs
respectively); those losses are inherent to the formats.
"""
from __future__ import annotations

import base64
import json
import math
import re
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

__all__ = ["Model", "FormatInfo", "FormatUnavailable", "FORMATS",
           "load_model", "save_model", "detect_format", "supported_formats",
           "format_info", "fidelity_report"]


class FormatUnavailable(RuntimeError):
    """Format needs an external library that is not installed."""


@dataclass
class _StandaloneMesh:
    """Duck-typed positions/normals/uvs holder, only when no ashen_core
    copy exists anywhere reachable. Module-level (not per-call) so its
    identity is stable: type(a) is type(b) across conversions."""
    positions: Any
    normals: Any
    uvs: Any = None


def _ashen_mesh_class():
    """Return the ONE real ashen_core.scene.Mesh class, or None.

    Identity matters: core scene.py checks isinstance(mesh, Mesh), so a
    re-executed copy of scene.py under another module name produces a
    Mesh class that core itself rejects. Therefore: reuse
    sys.modules["ashen_core.scene"] if loaded; else import it normally;
    else (ashen_core/__init__ pulls the moderngl renderer, which may be
    absent while scene.py itself only needs numpy) load the located
    scene.py *as* "ashen_core.scene" and register it, so a later real
    ``import ashen_core`` reuses this exact class instead of making a
    second copy. The in-repo core copy (../../Ashen Core/src) is found
    even when it is not on sys.path.
    """
    import sys
    mod = sys.modules.get("ashen_core.scene")
    if mod is not None and hasattr(mod, "Mesh"):
        return mod.Mesh
    try:
        from ashen_core.scene import Mesh
        return Mesh
    except ImportError:
        pass
    import importlib.util
    here = Path(__file__).resolve()
    roots = [Path(entry or ".") for entry in sys.path]
    roots += [here.parents[2] / "Ashen Core" / "src",   # fork layout
              here.parents[1] / "Ashen Core" / "src",
              here.parent]
    for root in roots:
        scene_py = root / "ashen_core" / "scene.py"
        if scene_py.exists():
            spec = importlib.util.spec_from_file_location(
                "ashen_core.scene", scene_py)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod   # register before exec: identity
            try:
                spec.loader.exec_module(mod)
            except Exception:
                del sys.modules[spec.name]
                raise
            return mod.Mesh
    return None


@dataclass
class Model:
    vertices: list = field(default_factory=list)   # [(x,y,z), ...]
    faces: list = field(default_factory=list)      # [(i,j,k), ...] triangulated
    normals: list = field(default_factory=list)    # per-vertex or []
    uvs: list = field(default_factory=list)        # per-vertex (u,v) or []
    name: str = ""
    format: str = ""
    kind: str = "mesh"                             # "mesh" | "skeleton" (BVH)
    metadata: dict = field(default_factory=dict)
    skeleton: list = field(default_factory=list)   # BVH joints
    motion: dict = field(default_factory=dict)     # BVH frames
    joint_indices: list = field(default_factory=list)  # per-vertex (j0..j3)
    joint_weights: list = field(default_factory=list)  # per-vertex (w0..w3)
    skins: list = field(default_factory=list)      # [{joints, joint_nodes,
    #   skeleton, inverse_bind_matrices}] (glTF/DAE)
    animations: list = field(default_factory=list)  # [{name, channels:
    #   [{target_joint|target_name, path, times, values, interpolation}]}]
    materials: list = field(default_factory=list)   # [{name, base_color
    #   [r,g,b,a], metallic, roughness, emissive?, alpha_mode?, ...}]
    face_materials: list = field(default_factory=list)  # per-face index|None
    colors: list = field(default_factory=list)      # per-vertex RGBA or []
    morph_targets: list = field(default_factory=list)  # [{name, positions
    #   (deltas), normals (deltas)}] (glTF)
    morph_weights: list = field(default_factory=list)
    # Custom named attributes (Blender Store Named Attribute lite):
    # name -> one value per vertex ("point") or per face ("face").
    attributes: dict = field(default_factory=dict)
    attribute_domains: dict = field(default_factory=dict)  # name -> domain

    @property
    def vertex_count(self): return len(self.vertices)
    @property
    def face_count(self): return len(self.faces)

    def bounds(self):
        if not self.vertices:
            return None
        xs, ys, zs = zip(*self.vertices)
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    # -- custom named attributes --------------------------------------
    def set_attribute(self, name, values, domain="point"):
        """Store a custom attribute: one value per vertex/face.

        ``values`` is a list with exactly ``vertex_count`` entries
        (domain="point", the default) or ``face_count`` entries
        (domain="face"), or a single scalar broadcast to all of them.
        Returns self, so calls chain. Wrong lengths/domains raise with
        the expected count in the message instead of silently truncating.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"attribute name must be a non-empty string, "
                             f"got {name!r}. Example: "
                             "model.set_attribute('heat', [0.1, 0.9, ...])")
        if domain not in ("point", "face"):
            raise ValueError(f"attribute domain must be 'point' or 'face', "
                             f"got {domain!r}. Example: domain='face' for "
                             "one value per face.")
        want = self.vertex_count if domain == "point" else self.face_count
        if isinstance(values, (list, tuple)):
            vals = list(values)
            if len(vals) != want:
                raise ValueError(
                    f"attribute '{name}' ({domain}) needs {want} values "
                    f"(one per {'vertex' if domain == 'point' else 'face'}), "
                    f"got {len(vals)}. Pass a list of {want} or one scalar "
                    "to broadcast.")
        else:
            vals = [values] * want
        self.attributes[name] = vals
        self.attribute_domains[name] = domain
        return self

    def attribute(self, name, default=None):
        """Values of a custom attribute (list), or ``default`` if absent."""
        vals = self.attributes.get(name)
        return list(vals) if vals is not None else default

    def attribute_names(self, domain=None):
        """Sorted custom attribute names, optionally for one domain."""
        return sorted(n for n in self.attributes
                      if domain is None
                      or self.attribute_domains.get(n, "point") == domain)

    def drop_attribute(self, name):
        """Remove a custom attribute if present. Returns self."""
        self.attributes.pop(name, None)
        self.attribute_domains.pop(name, None)
        return self

    def computed_normals(self):
        """Area-weighted per-vertex normals (for sources without any)."""
        _w = _wave21_rust()
        if _w is not None and len(self.faces) >= _w.MIN_FACES:
            try:
                return _w.computed_normals(self.vertices, self.faces)
            except Exception:
                pass  # Python loop below: identical result/errors
        acc = [[0.0, 0.0, 0.0] for _ in self.vertices]
        for a, b, c in self.faces:
            pa, pb, pc = self.vertices[a], self.vertices[b], self.vertices[c]
            u = [pb[i] - pa[i] for i in range(3)]
            v = [pc[i] - pa[i] for i in range(3)]
            n = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
            for idx in (a, b, c):
                for i in range(3):
                    acc[idx][i] += n[i]
        out = []
        for n in acc:
            ln = math.sqrt(sum(x*x for x in n)) or 1.0
            out.append(tuple(x/ln for x in n))
        return out

    def to_ashen_mesh(self):
        """Convert to ashen_core.scene.Mesh (expanded triangles + normals).

        Imports numpy / ashen_core lazily; raises ImportError with a hint
        if they are not on sys.path. Skeleton (BVH) models have no faces
        and raise ValueError.
        """
        if not self.faces:
            raise ValueError(f"{self.format or 'model'} has no mesh faces "
                             "(skeleton-only models cannot become a Mesh)")
        try:
            import numpy as np
        except ImportError as e:
            raise ImportError("to_ashen_mesh needs numpy: pip install numpy") from e
        normals = self.normals if len(self.normals) == len(self.vertices) \
            else self.computed_normals()
        uvs = self.uvs if len(self.uvs) == len(self.vertices) else None
        _w = _wave21_rust()
        if _w is not None and len(self.faces) >= _w.MIN_FACES:
            try:
                _pos, _nor, _uv = _w.pack_expanded(
                    self.vertices, normals, uvs, self.faces)
                args = (np.frombuffer(_pos, dtype="f4").reshape(-1, 3).copy(),
                        np.frombuffer(_nor, dtype="f4").reshape(-1, 3).copy(),
                        np.frombuffer(_uv, dtype="f4").reshape(-1, 2).copy()
                        if _uv is not None else None)
                Mesh = _ashen_mesh_class()
                if Mesh is not None:
                    return Mesh(*args)
                return _StandaloneMesh(*args)
            except Exception:
                pass  # Python expansion below: identical arrays/errors
        pos, nor, uv = [], [], []
        for a, b, c in self.faces:
            for idx in (a, b, c):
                pos.append(self.vertices[idx]); nor.append(normals[idx])
                if uvs is not None:
                    uv.append(uvs[idx])
        args = (np.asarray(pos, dtype="f4"), np.asarray(nor, dtype="f4"),
                np.asarray(uv, dtype="f4") if uvs is not None else None)
        Mesh = _ashen_mesh_class()
        if Mesh is not None:
            return Mesh(*args)   # the real core class: isinstance-safe
        return _StandaloneMesh(*args)


@dataclass(frozen=True)
class FormatInfo:
    name: str
    extensions: tuple
    can_import: bool
    can_export: bool
    status: str          # "native" | "native-basic" | "external"
    library: str = ""    # external lib that unlocks it, if any
    install_hint: str = ""
    notes: str = ""


def _fi(name, exts, imp, exp, status, lib="", hint="", notes=""):
    return FormatInfo(name, tuple(exts), imp, exp, status, lib, hint, notes)


FORMATS: dict[str, FormatInfo] = {f.extensions[0]: f for f in [
    _fi("glTF", ["gltf"], True, True, "native", notes="2.0 JSON, embedded/external (percent-decoded URI) buffers, node TRS/matrix, sparse accessors, morph targets, materials+face assignment, COLOR_0, skin/animation, strip/fan primitives, alphaCutoff+emissive-strength export, 4-byte aligned views; Draco not native"),
    _fi("GLB (binary glTF)", ["glb"], True, True, "native", notes="same depth as glTF"),
    _fi("Wavefront OBJ", ["obj"], True, True, "native", notes="v/vt/vn/f, quads+ngons fan-triangulated, negative indices, continuations/BOM/homogeneous w, mtllib/usemtl materials+face assignment (export writes sibling .mtl), vertex colours (RGB extension; alpha not carried)"),
    _fi("STL", ["stl"], True, True, "native", notes="ascii + binary import; both exportable (binary default)"),
    _fi("PLY", ["ply"], True, True, "native", notes="ascii + binary LE/BE import; ascii/binary-LE export"),
    _fi("Collada DAE", ["dae"], True, True, "native-basic", notes="mesh triangles/polylist, normals/UVs, skin weights, visual_scene node transforms, effect materials+face assignment; animation graph detected in metadata, not preserved"),
    _fi("3D Studio 3DS", ["3ds"], True, True, "native-basic", notes="vertex/face chunks only; no materials/animation/UVs; <=65535 verts/faces on export"),
    _fi("X3D", ["x3d"], True, True, "native-basic", notes="XML IndexedFaceSet + Coordinate/Normal/TextureCoordinate"),
    _fi("USD ASCII", ["usda", "usd"], True, True, "native-basic",
        notes="hierarchy+xformOps world space, timeSamples, variants, faceVarying, geometric prims, GeomSubset face materials (usd_abc.py); export: stage metadata, extent, subdivisionScheme=none, displayColor/Opacity, UsdPreviewSurface; composition arcs/skel reported not evaluated; binary .usd (USDC) needs pxr"),
    _fi("USDZ", ["usdz"], True, True, "native-basic",
        notes="stored zip containing .usda, root first, 64-byte aligned entries (same USD depth); .usdc inside needs pxr"),
    _fi("BVH motion capture", ["bvh"], True, True, "native-basic",
        notes="skeleton hierarchy + motion frames round-trip; kind='skeleton', no faces"),
    _fi("OFF", ["off"], True, True, "native", notes="OFF geometry; NOFF normals / STOFF UVs on import and export"),
    _fi("FBX", ["fbx"], True, True, "native-basic",
        notes="binary 7.x + ASCII subset (fbx_io.py): mesh/normals/UVs/materials, Model transforms, skin clusters, Lcl animation; no blend shapes/constraints; SDK interop unverified here"),
    _fi("Alembic", ["abc"], True, True, "native-basic",
        notes="Ogawa container native (usd_abc.py): hierarchy, time samplings, PolyMesh P/N/uv, .xform chain; HDF5 flavour refused (needs alembic lib/abcconvert); SDK interop unverified here"),
    _fi("USD binary (USDC)", ["usdc"], True, False, "external", "pxr (usd-core)",
        "pip install usd-core",
        "import via pxr when installed; no tested USDC writer here, export USDA/USDZ instead"),
    _fi("Blender", ["blend"], True, False, "external", "trimesh + blender",
        "install Blender and export glTF/OBJ, or pip install trimesh with blender on PATH",
        "import only via trimesh+blender when present; no Blend writer here"),
]}
_EXT_TO_KEY = {ext: key for key, f in FORMATS.items() for ext in f.extensions}


def supported_formats() -> list[FormatInfo]:
    return list(FORMATS.values())


def format_info(path_or_ext) -> FormatInfo | None:
    ext = str(path_or_ext).rsplit(".", 1)[-1].lower().lstrip(".")
    key = _EXT_TO_KEY.get(ext)
    return FORMATS[key] if key else None


def detect_format(path, data: bytes | None = None) -> str:
    """Extension first, magic-byte sniff overrides for known signatures."""
    p = Path(path)
    ext = p.suffix.lower().lstrip(".")
    if data is None and p.exists():
        with open(p, "rb") as fh:
            data = fh.read(512)
    if data:
        head = data[:512]
        if head[:4] == b"glTF":
            return "glb"
        if head.startswith(b"Kaydara FBX Binary") or b"FBXHeaderExtension" in head:
            return "fbx"
        if head.startswith(b"BLENDER"):
            return "blend"
        if head.startswith(b"ply\n") or head.startswith(b"ply\r"):
            return "ply"
        if head.lstrip().startswith(b"HIERARCHY"):
            return "bvh"
        if head[:8] == b"PXR-USDC":
            return "usdc"
        if head[:4] == b"PK\x03\x04" and ext in ("usdz", "zip", ""):
            return "usdz"
        if head[:8] == b"\x89HDF\r\n\x1a\n" and ext in ("abc", ""):
            return "abc"
        if head[:5] == b"Ogawa":
            return "abc"
    if ext in _EXT_TO_KEY:
        return _EXT_TO_KEY[ext]
    raise FormatUnavailable(
        f"unknown 3D format for {p.name!r}; known extensions: "
        + ", ".join(sorted(_EXT_TO_KEY)))


def _fan(face):
    return [(face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1)]


def _sibling(name):
    """Load a sibling module (usd_abc / fbx_io) from this file's folder.

    formats.py is often loaded standalone via spec_from_file_location, so
    a plain ``import usd_abc`` may fail; load by path and register under
    a stable name so identity is shared across calls.
    """
    import sys
    key = f"ashen_easy_{name}"
    if key in sys.modules:
        return sys.modules[key]
    try:
        return __import__(name)
    except ImportError:
        pass
    import importlib.util
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- OBJ
def _parse_mtl(text):
    """MTL material library (Blender OBJ export writes Kd/Ks/Ke/Ns/d/
    illum/map_Kd).  Roughness from Ns via sqrt(2/(Ns+2)) unless the
    PBR extension Pr is present; Pm is metallic when present."""
    mats, cur = {}, None
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        tag, rest = parts[0], parts[1:]
        if tag == "newmtl":
            cur = {"name": " ".join(rest), "base_color": [1, 1, 1, 1],
                   "metallic": 0.0, "roughness": 1.0, "emissive": [0, 0, 0]}
            mats[cur["name"]] = cur
        elif cur is None or not rest:
            continue
        elif tag == "Kd" and len(rest) >= 3:
            cur["base_color"][:3] = [float(x) for x in rest[:3]]
        elif tag == "Ke" and len(rest) >= 3:
            cur["emissive"] = [float(x) for x in rest[:3]]
        elif tag == "d":
            cur["base_color"][3] = float(rest[0])
        elif tag == "Tr":
            cur["base_color"][3] = 1.0 - float(rest[0])
        elif tag == "Ns":
            ns = float(rest[0])
            cur["roughness"] = min(1.0, math.sqrt(2.0 / (ns + 2.0)))
            cur["shininess"] = ns
        elif tag == "Pr":
            cur["roughness"] = float(rest[0])
        elif tag == "Pm":
            cur["metallic"] = float(rest[0])
        elif tag == "map_Kd":
            cur["base_color_texture"] = rest[-1]
    return mats


def _load_obj(path, data):
    _w = _wave21_rust()
    if _w is not None and len(data) >= _w.MIN_BYTES:
        try:
            (_verts, _faces, _norms, _uvs, _colors, _groups,
             _mat_names, _face_mats, _mtllib, _src) = _w.parse_obj(data)
            _mtl_defs = {}
            if _mtllib:
                _cands = ([_mtllib] + _mtllib.split()
                          if len(_mtllib.split()) > 1 else [_mtllib])
                for _cand in _cands:
                    _sibling_path = Path(path).parent / _cand
                    if _sibling_path.exists():
                        _mtl_defs.update(_parse_mtl(
                            _sibling_path.read_text(
                                encoding="utf-8-sig", errors="replace")))
                        if _cand == _mtllib:
                            break
            _materials = [_mtl_defs.get(_name) or {
                "name": _name, "base_color": [1, 1, 1, 1],
                "metallic": 0.0, "roughness": 1.0, "mtl_missing": True}
                for _name in _mat_names]
            return Model(_verts, _faces, _norms, _uvs,
                         name=Path(path).stem, format="obj",
                         metadata={"groups": _groups,
                                   "materials": [_m["name"]
                                                 for _m in _materials],
                                   "mtllib": _mtllib,
                                   "source_vertices": _src},
                         materials=_materials,
                         face_materials=_face_mats if _materials else [],
                         colors=_colors)
        except Exception:
            pass  # Python parser below: identical result/errors
    verts, norms, uvs, faces = [], [], [], []
    vert_colors, groups = [], []
    materials, mat_index, face_mats = [], {}, []
    mtl_defs, mtllib, current_mat = {}, None, None
    # OBJ indexes v/vt/vn independently; expand to unified vertices.
    unified, vmap = [], {}
    out_n, out_uv, out_c = [], [], []
    def unified_idx(v, t, n):
        key = (v, t, n)
        if key not in vmap:
            vmap[key] = len(unified)
            unified.append(verts[v])
            out_n.append(norms[n] if n is not None and n < len(norms) else None)
            out_uv.append(uvs[t] if t is not None and t < len(uvs) else None)
            out_c.append(vert_colors[v] if v < len(vert_colors) else None)
        return vmap[key]
    def resolve(tok, count):
        i = int(tok)
        return i - 1 if i > 0 else count + i
    # Permissive (wave16): BOM, CRLF, tab/space runs, and backslash
    # line continuations (spec-permitted) are all accepted.
    text = data.decode("utf-8-sig", "replace").replace("\\\r\n", " ") \
        .replace("\\\n", " ")
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        tag, rest = parts[0], parts[1:]
        if tag == "v":
            xyz = [float(x) for x in rest[:3]]
            if len(rest) == 4:      # homogeneous w (default 1)
                w = float(rest[3]) or 1.0
                xyz = [c / w for c in xyz]
            verts.append(tuple(xyz))
            # Blender vertex-colour OBJ extension: v x y z r g b [a]
            if len(rest) >= 6:
                while len(vert_colors) < len(verts) - 1:
                    vert_colors.append((1.0, 1.0, 1.0, 1.0))
                vert_colors.append(tuple(float(x) for x in rest[3:6])
                                   + (float(rest[6]) if len(rest) >= 7
                                      else 1.0,))
        elif tag == "vn":
            norms.append(tuple(float(x) for x in rest[:3]))
        elif tag == "vt":
            uvs.append(tuple(float(x) for x in rest[:2]))
        elif tag in ("o", "g") and rest:
            groups.append(" ".join(rest))
        elif tag == "mtllib" and rest:
            # spec allows several libraries on one line; a filename
            # with spaces is tried whole first, then per token.
            mtllib = " ".join(rest)
            candidates = [mtllib] + rest if len(rest) > 1 else [mtllib]
            for cand in candidates:
                sibling = Path(path).parent / cand
                if sibling.exists():
                    mtl_defs.update(_parse_mtl(sibling.read_text(
                        encoding="utf-8-sig", errors="replace")))
                    if cand == mtllib:
                        break
        elif tag == "usemtl" and not rest:
            current_mat = None      # bare usemtl clears the material
        elif tag == "usemtl" and rest:
            name = " ".join(rest)
            if name not in mat_index:
                mat_index[name] = len(materials)
                materials.append(mtl_defs.get(name) or {
                    "name": name, "base_color": [1, 1, 1, 1],
                    "metallic": 0.0, "roughness": 1.0,
                    "mtl_missing": True})
            current_mat = mat_index[name]
        elif tag == "f":
            corners = []
            for tok in rest:
                bits = tok.split("/")
                v = resolve(bits[0], len(verts))
                t = resolve(bits[1], len(uvs)) if len(bits) > 1 and bits[1] else None
                n = resolve(bits[2], len(norms)) if len(bits) > 2 and bits[2] else None
                corners.append(unified_idx(v, t, n))
            tris = _fan(corners)
            faces.extend(tris)
            face_mats.extend([current_mat] * len(tris))
    if not unified or not faces:
        raise ValueError(f"no mesh faces found in OBJ {path}")
    return Model(unified, faces,
                 out_n if all(x is not None for x in out_n) else [],
                 out_uv if all(x is not None for x in out_uv) else [],
                 name=Path(path).stem, format="obj",
                 metadata={"groups": groups,
                           "materials": [m["name"] for m in materials],
                           "mtllib": mtllib,
                           "source_vertices": len(verts)},
                 materials=materials,
                 face_materials=face_mats if materials else [],
                 colors=out_c if out_c and all(
                     c is not None for c in out_c) else [])


def _save_obj(model, path):
    """OBJ + sibling .mtl when materials exist (wave16: previously
    materials/face assignment/vertex colours were silently dropped).
    Faces keep their original order; usemtl is emitted on change."""
    path = Path(path)
    has_uv, has_n = len(model.uvs) == len(model.vertices), \
        len(model.normals) == len(model.vertices)
    has_c = len(model.colors) == len(model.vertices)
    has_mats = bool(model.materials) and \
        len(model.face_materials) == len(model.faces)
    lines = ["# Ashen export: " + (model.name or "model").replace("\n", " ")]
    if has_mats:
        lines.append(f"mtllib {path.stem}.mtl")
    if model.name:
        lines.append("o " + model.name.replace("\n", " "))
    _w = _wave21_rust()
    if _w is not None and len(model.faces) >= _w.MIN_FACES:
        try:
            _body = _w.pack_obj(
                model.vertices, model.normals, model.uvs, model.colors,
                model.faces,
                model.face_materials if has_mats else [],
                [(m.get("name") or f"material_{i}")
                 for i, m in enumerate(model.materials)]
                if has_mats else [])
            Path(path).write_bytes(
                ("\n".join(lines) + "\n").encode() + _body)
            if not has_mats:
                return
            lines = None  # mtl block below still runs
        except Exception:
            pass  # Python writer below: identical bytes/errors
    if lines is not None:
        for i, (x, y, z) in enumerate(model.vertices):
            line = f"v {x:.9g} {y:.9g} {z:.9g}"
            if has_c:
                r, g, b = (list(model.colors[i]) + [1, 1, 1])[:3]
                line += f" {r:.9g} {g:.9g} {b:.9g}"
            lines.append(line)
        lines += [f"vt {u:.9g} {v:.9g}" for u, v in model.uvs]
        lines += [f"vn {x:.9g} {y:.9g} {z:.9g}"
                  for x, y, z in model.normals]
        current = object()          # sentinel: force first usemtl
        for fi, (a, b, c) in enumerate(model.faces):
            if has_mats and model.face_materials[fi] != current:
                current = model.face_materials[fi]
                lines.append("usemtl " + (model.materials[current].get(
                    "name") or f"material_{current}")
                    if current is not None else "usemtl")
            toks = []
            for i in (a, b, c):
                tok = str(i + 1)
                if has_uv and has_n:
                    tok += f"/{i+1}/{i+1}"
                elif has_uv:
                    tok += f"/{i+1}"
                elif has_n:
                    tok += f"//{i+1}"
                toks.append(tok)
            lines.append("f " + " ".join(toks))
        path.write_text("\n".join(lines) + "\n")
    if has_mats:
        mtl = ["# Ashen MTL export"]
        for mi, mat in enumerate(model.materials):
            bc = (list(mat.get("base_color", [1, 1, 1, 1])) + [1])[:4]
            rough = min(1.0, max(0.0, float(mat.get("roughness", 1.0))))
            mtl.append(f"newmtl {mat.get('name') or f'material_{mi}'}")
            mtl.append(f"Kd {bc[0]:.9g} {bc[1]:.9g} {bc[2]:.9g}")
            em = (list(mat.get("emissive", [0, 0, 0])) + [0, 0, 0])[:3]
            mtl.append(f"Ke {em[0]:.9g} {em[1]:.9g} {em[2]:.9g}")
            mtl.append(f"d {bc[3]:.9g}")
            # Ns is the classic inverse of our roughness mapping;
            # Pr/Pm (PBR extension) carry the exact values.
            mtl.append(f"Ns {max(0.0, 2.0 / max(rough, 1e-6) ** 2 - 2.0):.9g}")
            mtl.append(f"Pr {rough:.9g}")
            mtl.append(f"Pm {float(mat.get('metallic', 0.0)):.9g}")
            mtl.append("illum 2")
            if mat.get("base_color_texture"):
                mtl.append(f"map_Kd {mat['base_color_texture']}")
            mtl.append("")
        (path.parent / f"{path.stem}.mtl").write_text("\n".join(mtl))


# ---------------------------------------------------------------- STL
_WAVE16_RUST = None  # None=untried, False=unavailable, else bridge module


def _wave16_rust():
    """Optional wave16 PyO3 bridge for binary STL load/save.

    Returns the ``wave16_rust_formats`` module when its Rust extension
    is built and enabled, else None (pure-Python loops below run,
    unchanged). Results are value/byte-identical either way; see
    wave16_rust_formats.py. ``ASHEN_WAVE16_RUST=0`` forces Python.
    """
    global _WAVE16_RUST
    if _WAVE16_RUST is None:
        try:
            try:
                from . import wave16_rust_formats as _w
            except ImportError:
                try:
                    import wave16_rust_formats as _w
                except ImportError:
                    # formats.py loaded standalone (no package): the
                    # bridge sits beside this file.
                    import importlib.util
                    _spec = importlib.util.spec_from_file_location(
                        "wave16_rust_formats",
                        Path(__file__).resolve().with_name(
                            "wave16_rust_formats.py"))
                    _w = importlib.util.module_from_spec(_spec)
                    _spec.loader.exec_module(_w)
            _WAVE16_RUST = _w if _w.available() else False
        except Exception:
            _WAVE16_RUST = False
    return _WAVE16_RUST or None


_WAVE21_RUST = None  # None=untried, False=unavailable, else bridge


def _wave21_rust():
    """Optional wave21 PyO3 bridge (OBJ/PLY/OFF/ascii-STL load+save,
    computed_normals, expanded packing). None -> Python loops below,
    unchanged; results are value/byte-identical either way.
    ``ASHEN_WAVE21_RUST=0`` forces Python."""
    global _WAVE21_RUST
    if _WAVE21_RUST is None:
        try:
            try:
                from . import wave21_rust_hot as _w
            except ImportError:
                try:
                    import wave21_rust_hot as _w
                except ImportError:
                    import importlib.util
                    _spec = importlib.util.spec_from_file_location(
                        "wave21_rust_hot",
                        Path(__file__).resolve().with_name(
                            "wave21_rust_hot.py"))
                    _w = importlib.util.module_from_spec(_spec)
                    _spec.loader.exec_module(_w)
            _WAVE21_RUST = _w if _w.available() else False
        except Exception:
            _WAVE21_RUST = False
    return _WAVE21_RUST or None


def _load_stl(path, data):
    verts, faces = [], []
    is_binary = len(data) >= 84 and 84 + 50 * struct.unpack_from("<I", data, 80)[0] == len(data)
    if is_binary:
        count = struct.unpack_from("<I", data, 80)[0]
        _w = _wave16_rust()
        if _w is not None and count >= _w.MIN_FACES:
            try:
                verts, faces = _w.parse_binary_stl(data)
                return Model(verts, faces, name=Path(path).stem,
                             format="stl", metadata={"binary": True})
            except Exception:
                pass  # Python loop below: identical result/errors
        off = 84
        for _ in range(count):
            vals = struct.unpack_from("<12fH", data, off); off += 50
            base = len(verts)
            verts += [tuple(vals[3:6]), tuple(vals[6:9]), tuple(vals[9:12])]
            faces.append((base, base + 1, base + 2))
    else:
        _w = _wave21_rust()
        if _w is not None and len(data) >= _w.MIN_BYTES:
            try:
                verts, faces = _w.parse_ascii_stl(data)
            except Exception:
                verts, faces = [], []  # Python loop below re-runs
            if faces:
                return Model(verts, faces, name=Path(path).stem,
                             format="stl", metadata={"binary": False})
        tri = []
        for line in data.decode("utf-8", "replace").splitlines():
            p = line.split()
            if len(p) == 4 and p[0] == "vertex":
                tri.append(tuple(float(x) for x in p[1:4]))
                if len(tri) == 3:
                    base = len(verts); verts += tri
                    faces.append((base, base + 1, base + 2)); tri = []
    if not faces:
        raise ValueError(f"no triangles found in STL {path}")
    return Model(verts, faces, name=Path(path).stem, format="stl",
                 metadata={"binary": bool(is_binary)})


def _face_normal(model, face):
    a, b, c = (model.vertices[i] for i in face)
    u = [b[i] - a[i] for i in range(3)]; v = [c[i] - a[i] for i in range(3)]
    n = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
    ln = math.sqrt(sum(x*x for x in n)) or 1.0
    return tuple(x/ln for x in n)


def _save_stl(model, path, binary=True):
    if binary:
        _w = _wave16_rust()
        try:
            _nfaces = len(model.faces)
        except TypeError:
            _nfaces = 0
        if _w is not None and _nfaces >= _w.MIN_FACES:
            try:
                _blob = _w.pack_binary_stl(model.vertices, model.faces)
            except Exception:
                _blob = None  # Python writer below: identical bytes/errors
            if _blob is not None:
                Path(path).write_bytes(_blob)
                return
        with open(path, "wb") as fh:
            fh.write(b"Ashen binary STL".ljust(80, b"\0"))
            fh.write(struct.pack("<I", len(model.faces)))
            for face in model.faces:
                fh.write(struct.pack("<3f", *_face_normal(model, face)))
                for i in face:
                    fh.write(struct.pack("<3f", *model.vertices[i]))
                fh.write(struct.pack("<H", 0))
    else:
        _w = _wave21_rust()
        if _w is not None and len(model.faces) >= _w.MIN_FACES:
            try:
                Path(path).write_bytes(_w.pack_ascii_stl(
                    model.vertices, model.faces,
                    (model.name or "ashen").replace("\n", " ")))
                return
            except Exception:
                pass  # Python writer below: identical bytes/errors
        out = ["solid " + (model.name or "ashen").replace("\n", " ")]
        for face in model.faces:
            n = _face_normal(model, face)
            out.append(f" facet normal {n[0]:.9g} {n[1]:.9g} {n[2]:.9g}")
            out.append("  outer loop")
            out += [f"   vertex {model.vertices[i][0]:.9g} "
                    f"{model.vertices[i][1]:.9g} {model.vertices[i][2]:.9g}"
                    for i in face]
            out += ["  endloop", " endfacet"]
        out.append("endsolid " + (model.name or "ashen").replace("\n", " "))
        Path(path).write_text("\n".join(out) + "\n")


# ---------------------------------------------------------------- PLY
_PLY_TYPES = {"char": "b", "uchar": "B", "short": "h", "ushort": "H",
              "int": "i", "uint": "I", "float": "f", "double": "d",
              "int8": "b", "uint8": "B", "int16": "h", "uint16": "H",
              "int32": "i", "uint32": "I", "float32": "f", "float64": "d"}


def _load_ply(path, data):
    _w = _wave21_rust()
    if _w is not None and len(data) >= _w.MIN_BYTES:
        try:
            _verts, _faces, _norms, _uvs, _colors, _fmt = \
                _w.parse_ply(data)
            return Model(_verts, _faces, _norms, _uvs,
                         name=Path(path).stem, format="ply",
                         metadata={"ply_format": _fmt}, colors=_colors)
        except Exception:
            pass  # Python parser below: identical result/errors
    header_end = data.find(b"end_header")
    if header_end < 0:
        raise ValueError(f"bad PLY header in {path}")
    nl = data.find(b"\n", header_end)
    header = data[:header_end].decode("ascii", "replace")
    body = data[nl + 1:]
    fmt, elements, current = "ascii", [], None
    for line in header.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            current = {"name": p[1], "count": int(p[2]), "props": []}
            elements.append(current)
        elif p[0] == "property" and current is not None:
            if p[1] == "list":
                current["props"].append(("list", p[2], p[3], p[4]))
            else:
                current["props"].append(("scalar", p[1], p[2]))
    verts, norms, uvs, faces, colors = [], [], [], [], []
    endian = "<" if "little" in fmt else ">"
    offset = 0
    text_lines = iter(body.decode("ascii", "replace").splitlines()) \
        if fmt == "ascii" else None
    for el in elements:
        for _ in range(el["count"]):
            row = {}
            if fmt == "ascii":
                line = next(text_lines)
                while not line.strip():
                    line = next(text_lines)
                toks = line.split(); ti = 0
                for prop in el["props"]:
                    if prop[0] == "list":
                        n = int(toks[ti]); ti += 1
                        row[prop[3]] = [int(float(t)) for t in toks[ti:ti+n]]
                        ti += n
                    else:
                        row[prop[2]] = float(toks[ti]); ti += 1
            else:
                for prop in el["props"]:
                    if prop[0] == "list":
                        ct = _PLY_TYPES[prop[1]]
                        n = struct.unpack_from(endian + ct, body, offset)[0]
                        offset += struct.calcsize(ct)
                        it = _PLY_TYPES[prop[2]]
                        row[prop[3]] = list(struct.unpack_from(
                            endian + it * n, body, offset))
                        offset += struct.calcsize(it) * n
                    else:
                        t = _PLY_TYPES[prop[1]]
                        row[prop[2]] = struct.unpack_from(endian + t, body, offset)[0]
                        offset += struct.calcsize(t)
            if el["name"] == "vertex":
                verts.append((row["x"], row["y"], row["z"]))
                if "nx" in row:
                    norms.append((row["nx"], row["ny"], row["nz"]))
                uv = (row.get("u", row.get("s")), row.get("v", row.get("t")))
                if uv[0] is not None:
                    uvs.append(uv)
                rgb = [row.get(k) for k in ("red", "green", "blue")]
                if all(c is not None for c in rgb):
                    # uchar colours are 0-255; float colours already 0-1
                    scale = 1.0 / 255.0 if max(rgb) > 1.0 else 1.0
                    alpha = row.get("alpha", 255.0 if scale < 1 else 1.0)
                    colors.append(tuple(c * scale for c in rgb)
                                  + (alpha * scale,))
            elif el["name"] == "face":
                idx = row.get("vertex_indices") or row.get("vertex_index") or []
                faces.extend(_fan([int(i) for i in idx]))
    if not verts or not faces:
        raise ValueError(f"no mesh in PLY {path}")
    return Model(verts, faces,
                 norms if len(norms) == len(verts) else [],
                 uvs if len(uvs) == len(verts) else [],
                 name=Path(path).stem, format="ply",
                 metadata={"ply_format": fmt},
                 colors=colors if len(colors) == len(verts) else [])


def _save_ply(model, path, binary=False):
    has_n = len(model.normals) == len(model.vertices)
    has_uv = len(model.uvs) == len(model.vertices)
    props = "property float x\nproperty float y\nproperty float z\n"
    if has_n:
        props += "property float nx\nproperty float ny\nproperty float nz\n"
    if has_uv:
        props += "property float u\nproperty float v\n"
    header = ("ply\nformat {fmt} 1.0\ncomment Ashen export\n"
              f"element vertex {len(model.vertices)}\n{props}"
              f"element face {len(model.faces)}\n"
              "property list uchar int vertex_indices\nend_header\n")
    _w = _wave21_rust()
    if _w is not None and len(model.faces) >= _w.MIN_FACES:
        try:
            _body = _w.pack_ply(model.vertices, model.normals,
                                model.uvs, model.faces, binary)
            _fmt = "binary_little_endian" if binary else "ascii"
            Path(path).write_bytes(
                header.format(fmt=_fmt).encode() + _body)
            return
        except Exception:
            pass  # Python writer below: identical bytes/errors
    if binary:
        with open(path, "wb") as fh:
            fh.write(header.format(fmt="binary_little_endian").encode())
            for i, v in enumerate(model.vertices):
                vals = list(v) + (list(model.normals[i]) if has_n else []) \
                    + (list(model.uvs[i]) if has_uv else [])
                fh.write(struct.pack("<" + "f" * len(vals), *vals))
            for face in model.faces:
                fh.write(struct.pack("<B3i", 3, *face))
    else:
        lines = [header.format(fmt="ascii").rstrip("\n")]
        for i, v in enumerate(model.vertices):
            vals = list(v) + (list(model.normals[i]) if has_n else []) \
                + (list(model.uvs[i]) if has_uv else [])
            lines.append(" ".join(f"{x:.9g}" for x in vals))
        lines += [f"3 {a} {b} {c}" for a, b, c in model.faces]
        Path(path).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- glTF / GLB
_COMP = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2),
         5125: ("I", 4), 5126: ("f", 4)}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _gltf_buffers(doc, path, bin_chunk):
    bufs = []
    for buf in doc.get("buffers", []):
        uri = buf.get("uri", "")
        if not uri:
            bufs.append(bin_chunk or b"")
        elif uri.startswith("data:"):
            bufs.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            from urllib.parse import unquote
            bufs.append((Path(path).parent / unquote(uri)).read_bytes())
    return bufs


def _accessor(doc, bufs, idx):
    acc = doc["accessors"][idx]
    fmt, size = _COMP[acc["componentType"]]
    ncomp = _NCOMP[acc["type"]]
    norm_div = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}.get(
        acc["componentType"]) if acc.get("normalized") else None

    def convert(vals):
        if norm_div:
            vals = tuple(max(v / norm_div, -1.0) for v in vals)
        return vals[0] if ncomp == 1 else tuple(vals)

    if "bufferView" in acc:
        view = doc["bufferViews"][acc["bufferView"]]
        stride = view.get("byteStride") or size * ncomp
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        raw = bufs[view["buffer"]]
        out = [convert(struct.unpack_from("<" + fmt * ncomp, raw,
                                           start + i * stride))
               for i in range(acc["count"])]
    else:  # sparse-only accessor: base is all zeroes
        zero = (0,) * ncomp
        out = [convert(zero) for _ in range(acc["count"])]
    sparse = acc.get("sparse")
    if sparse:
        idx_view = doc["bufferViews"][sparse["indices"]["bufferView"]]
        ifmt, isize = _COMP[sparse["indices"]["componentType"]]
        iraw = bufs[idx_view["buffer"]]
        istart = idx_view.get("byteOffset", 0) + \
            sparse["indices"].get("byteOffset", 0)
        val_view = doc["bufferViews"][sparse["values"]["bufferView"]]
        vraw = bufs[val_view["buffer"]]
        vstart = val_view.get("byteOffset", 0) + \
            sparse["values"].get("byteOffset", 0)
        for k in range(sparse["count"]):
            at = struct.unpack_from("<" + ifmt, iraw, istart + k * isize)[0]
            out[at] = convert(struct.unpack_from(
                "<" + fmt * ncomp, vraw, vstart + k * size * ncomp))
    return out


def _mat_mul(a, b):
    return [sum(a[r*4+k] * b[k*4+c] for k in range(4))
            for r in range(4) for c in range(4)]  # row-major


def _node_matrix(node):
    if "matrix" in node:  # glTF column-major -> row-major
        m = node["matrix"]
        return [m[c*4+r] for r in range(4) for c in range(4)]
    t = node.get("translation", [0, 0, 0])
    s = node.get("scale", [1, 1, 1])
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    r = [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
         2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
         2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    return [r[0]*s[0], r[1]*s[1], r[2]*s[2], t[0],
            r[3]*s[0], r[4]*s[1], r[5]*s[2], t[1],
            r[6]*s[0], r[7]*s[1], r[8]*s[2], t[2],
            0, 0, 0, 1]


def _apply(mat, p):
    return tuple(mat[r*4]*p[0] + mat[r*4+1]*p[1] + mat[r*4+2]*p[2] + mat[r*4+3]
                 for r in range(3))


def _prim_triangles(idx, mode):
    """Index list -> triangles for glTF modes 4 (list), 5 (strip,
    alternating winding), 6 (fan)."""
    if mode == 5:
        out = []
        for i in range(len(idx) - 2):
            a, b, c = idx[i], idx[i + 1], idx[i + 2]
            if a == b or b == c or a == c:
                continue            # degenerate strip connector
            out.append((a, b, c) if i % 2 == 0 else (b, a, c))
        return out
    if mode == 6:
        return [(idx[0], idx[i], idx[i + 1])
                for i in range(1, len(idx) - 1)]
    return [(idx[i], idx[i + 1], idx[i + 2])
            for i in range(0, len(idx) - 2, 3)]


def _load_gltf_doc(doc, path, bin_chunk, fmt):
    bufs = _gltf_buffers(doc, path, bin_chunk)
    verts, norms, uvs, faces = [], [], [], []
    joint_idx, joint_w, colors, face_mats = [], [], [], []
    morph_targets, morph_weights = [], []
    skipped = 0
    # materials: PBR factors preserved; texture images are counted, not
    # decoded (no image codec in stdlib path here)
    materials = []
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        materials.append({
            "name": mat.get("name", ""),
            "base_color": list(pbr.get("baseColorFactor", [1, 1, 1, 1])),
            "metallic": pbr.get("metallicFactor", 1.0),
            "roughness": pbr.get("roughnessFactor", 1.0),
            "emissive": list(mat.get("emissiveFactor", [0, 0, 0])),
            "alpha_mode": mat.get("alphaMode", "OPAQUE"),
            "alpha_cutoff": mat.get("alphaCutoff", 0.5),
            # Blender exports KHR_materials_emissive_strength when
            # emission strength != 1; keep the multiplier, not just RGB.
            "emissive_strength": (mat.get("extensions") or {}).get(
                "KHR_materials_emissive_strength", {}).get(
                "emissiveStrength", 1.0),
            "double_sided": bool(mat.get("doubleSided", False)),
            "has_base_color_texture": "baseColorTexture" in pbr,
        })
    # node world matrices (scene graph; fall back to all mesh nodes)
    world = {}
    def walk(idx, parent):
        node = doc["nodes"][idx]
        world[idx] = _mat_mul(parent, _node_matrix(node))
        for child in node.get("children", []):
            walk(child, world[idx])
    identity = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]
    scenes = doc.get("scenes") or []
    roots = scenes[doc.get("scene", 0)]["nodes"] if scenes else \
        list(range(len(doc.get("nodes", []))))
    for r in roots:
        if r not in world:
            walk(r, identity)
    if scenes:
        # Spec: only nodes reachable from the default scene render;
        # unreferenced mesh nodes are library data, not the model.
        mesh_nodes = [(i, doc["nodes"][i]) for i in sorted(world)
                      if "mesh" in doc["nodes"][i]]
    else:
        mesh_nodes = [(i, n) for i, n in enumerate(doc.get("nodes", []))
                      if "mesh" in n]
    if not mesh_nodes:
        mesh_nodes = [(None, {"mesh": i})
                      for i in range(len(doc.get("meshes", [])))]
    prim_cache = {}
    for node_idx, node in mesh_nodes:
        mat = world.get(node_idx, identity)
        for prim in doc["meshes"][node["mesh"]].get("primitives", []):
            if prim.get("mode", 4) not in (4, 5, 6):
                skipped += 1; continue   # points/lines: no faces
            attrs = prim["attributes"]
            pos = _accessor(doc, bufs, attrs["POSITION"])
            # multi-material primitives share attribute accessors:
            # reuse the already-appended vertices instead of duplicating
            cache_key = (node_idx, tuple(sorted(attrs.items())))
            cached_base = prim_cache.get(cache_key)
            if cached_base is not None:
                if "indices" in prim:
                    idx = _accessor(doc, bufs, prim["indices"])
                else:
                    idx = list(range(len(pos)))
                new_faces = [(cached_base+a, cached_base+b, cached_base+c)
                             for a, b, c in _prim_triangles(
                                 idx, prim.get("mode", 4))]
                faces += new_faces
                face_mats += [prim.get("material")] * len(new_faces)
                continue
            base = len(verts)
            prim_cache[cache_key] = base
            verts += [_apply(mat, p) for p in pos]
            if "NORMAL" in attrs:
                raw_n = _accessor(doc, bufs, attrs["NORMAL"])
                # inverse-transpose of upper 3x3 (correct under
                # non-uniform scale, unlike applying the matrix itself)
                a = [[mat[r*4+c] for c in range(3)] for r in range(3)]
                det = (a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])
                       - a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
                       + a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0])) or 1.0
                cof = [[(a[(r+1) % 3][(c+1) % 3]*a[(r+2) % 3][(c+2) % 3]
                         - a[(r+1) % 3][(c+2) % 3]*a[(r+2) % 3][(c+1) % 3])
                        / det for c in range(3)] for r in range(3)]
                for n in raw_n:
                    v = tuple(sum(cof[r][c]*n[c] for c in range(3))
                              for r in range(3))
                    ln = math.sqrt(sum(x*x for x in v)) or 1.0
                    norms.append(tuple(c/ln for c in v))
            if "TEXCOORD_0" in attrs:
                uvs += [tuple(v) for v in _accessor(doc, bufs, attrs["TEXCOORD_0"])]
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                joint_idx += [tuple(int(x) for x in j) for j in
                              _accessor(doc, bufs, attrs["JOINTS_0"])]
                joint_w += [tuple(float(x) for x in w) for w in
                            _accessor(doc, bufs, attrs["WEIGHTS_0"])]
            if "COLOR_0" in attrs:
                for c in _accessor(doc, bufs, attrs["COLOR_0"]):
                    c = tuple(float(x) for x in c)
                    colors.append(c if len(c) == 4 else c + (1.0,))
            # morph targets: deltas kept per merged-vertex order; only
            # the first mesh's targets are representable in one Model,
            # extras are counted in metadata (stated, not hidden)
            for ti, target in enumerate(prim.get("targets", [])):
                while len(morph_targets) <= ti:
                    morph_targets.append({"name": "", "positions": [],
                                          "normals": []})
                mt = morph_targets[ti]
                if len(mt["positions"]) == base and "POSITION" in target:
                    mt["positions"] += [tuple(v) for v in _accessor(
                        doc, bufs, target["POSITION"])]
                if len(mt["normals"]) == base and "NORMAL" in target:
                    mt["normals"] += [tuple(v) for v in _accessor(
                        doc, bufs, target["NORMAL"])]
            mesh_doc = doc["meshes"][node["mesh"]]
            if not morph_weights:
                names = (mesh_doc.get("extras") or {}).get("targetNames", [])
                for ti, mt in enumerate(morph_targets):
                    if ti < len(names):
                        mt["name"] = names[ti]
                morph_weights = list(node.get("weights")
                                     or mesh_doc.get("weights") or [])
            if "indices" in prim:
                idx = _accessor(doc, bufs, prim["indices"])
            else:
                idx = list(range(len(pos)))
            new_faces = [(base+a, base+b, base+c)
                         for a, b, c in _prim_triangles(
                             idx, prim.get("mode", 4))]
            faces += new_faces
            face_mats += [prim.get("material")] * len(new_faces)
    if not verts or not faces:
        raise ValueError(f"no triangle mesh in {fmt} {path}")
    # --- skins: joint names/hierarchy (parent as joint-order index or
    # None), local TRS/matrix, inverse bind matrices (column-major raw).
    nodes = doc.get("nodes", [])
    parent_of = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent_of[c] = i
    skins = []
    for skin in doc.get("skins", []):
        joints = skin.get("joints", [])
        order = {node_i: k for k, node_i in enumerate(joints)}
        joint_nodes = []
        for node_i in joints:
            n = nodes[node_i] if node_i < len(nodes) else {}
            joint_nodes.append({
                "name": n.get("name", f"joint_{node_i}"),
                "parent": order.get(parent_of.get(node_i)),
                "translation": list(n.get("translation", [0, 0, 0])),
                "rotation": list(n.get("rotation", [0, 0, 0, 1])),
                "scale": list(n.get("scale", [1, 1, 1])),
                **({"matrix": list(n["matrix"])} if "matrix" in n else {}),
            })
        ibm = []
        if "inverseBindMatrices" in skin:
            ibm = [tuple(float(x) for x in m) for m in
                   _accessor(doc, bufs, skin["inverseBindMatrices"])]
        skins.append({"joints": [j["name"] for j in joint_nodes],
                      "joint_nodes": joint_nodes,
                      "skeleton": order.get(skin.get("skeleton")),
                      "inverse_bind_matrices": ibm})
    # --- animations: decoded times/values per channel. Target is the
    # joint-order index when the node is a skin joint, else its name.
    joint_order = {}
    if skins:
        for k, node_i in enumerate(doc["skins"][0].get("joints", [])):
            joint_order[node_i] = k
    animations = []
    for anim in doc.get("animations", []):
        channels = []
        for ch in anim.get("channels", []):
            sampler = anim["samplers"][ch["sampler"]]
            target = ch.get("target", {})
            node_i = target.get("node")
            values = _accessor(doc, bufs, sampler["output"])
            channels.append({
                "target_joint": joint_order.get(node_i),
                "target_name": (nodes[node_i].get("name", "")
                                if node_i is not None and node_i < len(nodes)
                                else ""),
                "path": target.get("path", ""),
                "times": [float(t) for t in
                          _accessor(doc, bufs, sampler["input"])],
                "values": [tuple(v) if isinstance(v, tuple) else (v,)
                           for v in values],
                "interpolation": sampler.get("interpolation", "LINEAR"),
            })
        animations.append({"name": anim.get("name", ""), "channels": channels})
    has_skin = len(joint_idx) == len(verts) and len(joint_w) == len(verts)
    return Model(verts, faces,
                 norms if len(norms) == len(verts) else [],
                 uvs if len(uvs) == len(verts) else [],
                 name=Path(path).stem, format=fmt,
                 metadata={"meshes": len(doc.get("meshes", [])),
                           "materials": len(doc.get("materials", [])),
                           "images": len(doc.get("images", [])),
                           "morph_targets": len(morph_targets),
                           "skipped_non_triangle_primitives": skipped,
                           "generator": doc.get("asset", {}).get("generator", ""),
                           "skins": len(skins), "animations": len(animations),
                           "has_skinning": bool(has_skin and skins),
                           "has_animation": bool(animations)},
                 joint_indices=joint_idx if has_skin else [],
                 joint_weights=joint_w if has_skin else [],
                 skins=skins, animations=animations,
                 materials=materials,
                 face_materials=face_mats if any(
                     m is not None for m in face_mats) else [],
                 colors=colors if len(colors) == len(verts) else [],
                 morph_targets=[mt for mt in morph_targets
                                if len(mt["positions"]) == len(verts)],
                 morph_weights=morph_weights)

def _load_gltf(path, data):
    return _load_gltf_doc(json.loads(data.decode("utf-8")), path, None, "gltf")


def _load_glb(path, data):
    if data[:4] != b"glTF" or len(data) < 20:
        raise ValueError(f"bad GLB header in {path}")
    _ver, _len = struct.unpack_from("<II", data, 4)
    off, doc, bin_chunk = 12, None, b""
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<I4s", data, off); off += 8
        chunk = data[off:off+clen]; off += clen
        if ctype == b"JSON":
            doc = json.loads(chunk.decode("utf-8"))
        elif ctype == b"BIN\x00":
            bin_chunk = chunk
    if doc is None:
        raise ValueError(f"GLB without JSON chunk: {path}")
    return _load_gltf_doc(doc, path, bin_chunk, "glb")


def _gltf_doc_and_buffer(model):
    """glTF doc + binary blob; preserves UVs, skinning and animations."""
    normals = model.normals if len(model.normals) == len(model.vertices) \
        else model.computed_normals()
    has_uv = len(model.uvs) == len(model.vertices)
    has_skin = (len(model.joint_indices) == len(model.vertices)
                and len(model.joint_weights) == len(model.vertices)
                and bool(model.skins))
    chunks, views, accessors = [], [], []
    def add(blob, comp, count, typ, minmax=None):
        # glTF: accessor offsets must be aligned to component size;
        # pad every view to 4 bytes (e.g. odd-count ubyte JOINTS_0
        # would otherwise misalign the following float accessor).
        pad = (-sum(len(c) for c in chunks)) % 4
        if pad:
            chunks.append(b"\0" * pad)
        off = sum(len(c) for c in chunks)
        chunks.append(blob)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(blob)})
        acc = {"bufferView": len(views) - 1, "componentType": comp,
               "count": count, "type": typ}
        if minmax:
            acc["min"], acc["max"] = minmax
        accessors.append(acc)
        return len(accessors) - 1
    xs = [v[0] for v in model.vertices]; ys = [v[1] for v in model.vertices]
    zs = [v[2] for v in model.vertices]
    attrs = {"POSITION": add(
        b"".join(struct.pack("<3f", *v) for v in model.vertices), 5126,
        len(model.vertices), "VEC3",
        ([min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]))}
    attrs["NORMAL"] = add(b"".join(struct.pack("<3f", *n) for n in normals),
                          5126, len(normals), "VEC3")
    if has_uv:
        attrs["TEXCOORD_0"] = add(
            b"".join(struct.pack("<2f", *uv) for uv in model.uvs),
            5126, len(model.uvs), "VEC2")
    if has_skin:
        max_joint = max((max(j) for j in model.joint_indices), default=0)
        if max_joint > 255:
            attrs["JOINTS_0"] = add(b"".join(
                struct.pack("<4H", *j) for j in model.joint_indices),
                5123, len(model.joint_indices), "VEC4")
        else:
            attrs["JOINTS_0"] = add(b"".join(
                struct.pack("<4B", *j) for j in model.joint_indices),
                5121, len(model.joint_indices), "VEC4")
        attrs["WEIGHTS_0"] = add(b"".join(
            struct.pack("<4f", *w) for w in model.joint_weights),
            5126, len(model.joint_weights), "VEC4")
    if len(model.colors) == len(model.vertices):
        attrs["COLOR_0"] = add(
            b"".join(struct.pack("<4f", *(tuple(c) + (1.0,))[:4])
                     for c in model.colors),
            5126, len(model.colors), "VEC4")
    # one primitive per material slot (face_materials), else single prim
    prims = []
    slots = []
    if model.materials and len(model.face_materials) == len(model.faces):
        for m in model.face_materials:
            if m not in slots:
                slots.append(m)
    else:
        slots = [None]
    for slot in slots:
        slot_faces = [f for f, m in zip(model.faces,
                                        model.face_materials or
                                        [None] * len(model.faces))
                      if m == slot] if slot is not None or \
            (model.materials and model.face_materials) else model.faces
        if not slot_faces:
            continue
        idx_acc = add(b"".join(struct.pack("<I", i)
                               for f in slot_faces for i in f),
                      5125, len(slot_faces) * 3, "SCALAR")
        prim = {"attributes": attrs, "indices": idx_acc, "mode": 4}
        if slot is not None:
            prim["material"] = slot
        prims.append(prim)
    # morph targets (deltas) on every primitive, weights on the mesh
    valid_morphs = [mt for mt in model.morph_targets
                    if len(mt.get("positions", [])) == len(model.vertices)]
    if valid_morphs:
        for prim in prims:
            prim["targets"] = []
            for mt in valid_morphs:
                target = {"POSITION": add(
                    b"".join(struct.pack("<3f", *p) for p in mt["positions"]),
                    5126, len(mt["positions"]), "VEC3")}
                if len(mt.get("normals", [])) == len(model.vertices):
                    target["NORMAL"] = add(
                        b"".join(struct.pack("<3f", *n) for n in mt["normals"]),
                        5126, len(mt["normals"]), "VEC3")
                prim["targets"].append(target)
    nodes = [{"mesh": 0, "name": model.name or "model"}]
    mesh_doc = {"primitives": prims}
    if valid_morphs:
        mesh_doc["weights"] = list(model.morph_weights) or \
            [0.0] * len(valid_morphs)
        mesh_doc["extras"] = {"targetNames":
                              [mt.get("name", "") for mt in valid_morphs]}
    doc = {
        "asset": {"version": "2.0", "generator": "Ashen formats.py"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "meshes": [mesh_doc],
        "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": 0}],  # filled below
    }
    if model.materials:
        doc["materials"] = [{
            "name": mat.get("name", ""),
            "pbrMetallicRoughness": {
                "baseColorFactor": list(mat.get("base_color",
                                                [1, 1, 1, 1])),
                "metallicFactor": mat.get("metallic", 0.0),
                "roughnessFactor": mat.get("roughness", 1.0)},
            **({"emissiveFactor": list(mat["emissive"])}
               if mat.get("emissive") and any(mat["emissive"]) else {}),
            **({"alphaMode": mat["alpha_mode"]}
               if mat.get("alpha_mode") not in (None, "OPAQUE") else {}),
            **({"alphaCutoff": float(mat["alpha_cutoff"])}
               if mat.get("alpha_mode") == "MASK"
               and mat.get("alpha_cutoff") is not None else {}),
            **({"doubleSided": True} if mat.get("double_sided") else {}),
            **({"extensions": {"KHR_materials_emissive_strength":
                               {"emissiveStrength":
                                float(mat["emissive_strength"])}}}
               if mat.get("emissive_strength") not in (None, 1.0) else {}),
        } for mat in model.materials]
        if any(m.get("emissive_strength") not in (None, 1.0)
               for m in model.materials):
            doc["extensionsUsed"] = ["KHR_materials_emissive_strength"]
    joint_node_start = None
    if has_skin:
        skin = model.skins[0]
        joint_nodes = skin.get("joint_nodes") or [
            {"name": n, "parent": None} for n in skin.get("joints", [])]
        joint_node_start = len(nodes)
        for jn in joint_nodes:
            node = {"name": jn.get("name", "joint")}
            if "matrix" in jn:
                node["matrix"] = list(jn["matrix"])
            else:
                if list(jn.get("translation", [0, 0, 0])) != [0, 0, 0]:
                    node["translation"] = list(jn["translation"])
                if list(jn.get("rotation", [0, 0, 0, 1])) != [0, 0, 0, 1]:
                    node["rotation"] = list(jn["rotation"])
                if list(jn.get("scale", [1, 1, 1])) != [1, 1, 1]:
                    node["scale"] = list(jn["scale"])
            nodes.append(node)
        roots = []
        for k, jn in enumerate(joint_nodes):
            parent = jn.get("parent")
            if parent is None or not (0 <= parent < len(joint_nodes)):
                roots.append(joint_node_start + k)
            else:
                nodes[joint_node_start + parent].setdefault(
                    "children", []).append(joint_node_start + k)
        doc["scenes"][0]["nodes"] += roots
        out_skin = {"joints": [joint_node_start + k
                               for k in range(len(joint_nodes))]}
        if skin.get("skeleton") is not None:
            out_skin["skeleton"] = joint_node_start + skin["skeleton"]
        elif roots:
            out_skin["skeleton"] = roots[0]
        ibm = skin.get("inverse_bind_matrices") or []
        if ibm:
            out_skin["inverseBindMatrices"] = add(
                b"".join(struct.pack("<16f", *m) for m in ibm),
                5126, len(ibm), "MAT4")
        doc["skins"] = [out_skin]
        nodes[0]["skin"] = 0
    if model.animations:
        path_type = {"translation": "VEC3", "scale": "VEC3",
                     "rotation": "VEC4", "weights": "SCALAR"}
        out_anims = []
        for anim in model.animations:
            channels, samplers = [], []
            for ch in anim.get("channels", []):
                times = ch.get("times", []); values = ch.get("values", [])
                if not times or not values:
                    continue
                t_acc = add(b"".join(struct.pack("<f", t) for t in times),
                            5126, len(times), "SCALAR",
                            ([min(times)], [max(times)]))
                typ = path_type.get(ch.get("path", ""), "VEC3")
                ncomp = _NCOMP[typ]
                flat = []
                for v in values:
                    flat += list(v)[:ncomp] + [0.0] * max(0, ncomp - len(v))
                v_acc = add(struct.pack("<%df" % len(flat), *flat),
                            5126, len(values), typ)
                if ch.get("target_joint") is not None and joint_node_start:
                    node_i = joint_node_start + ch["target_joint"]
                elif ch.get("target_name"):
                    node_i = next((i for i, n in enumerate(nodes)
                                   if n.get("name") == ch["target_name"]), 0)
                else:
                    node_i = 0
                samplers.append({"input": t_acc, "output": v_acc,
                                 "interpolation": ch.get("interpolation",
                                                         "LINEAR")})
                channels.append({"sampler": len(samplers) - 1,
                                 "target": {"node": node_i,
                                            "path": ch.get("path", "")}})
            if channels:
                out_anims.append({"name": anim.get("name", ""),
                                  "channels": channels, "samplers": samplers})
        if out_anims:
            doc["animations"] = out_anims
    blob = b"".join(chunks)
    doc["buffers"][0]["byteLength"] = len(blob)
    return doc, blob

def _save_gltf(model, path):
    doc, blob = _gltf_doc_and_buffer(model)
    doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + \
        base64.b64encode(blob).decode()
    Path(path).write_text(json.dumps(doc, indent=1))


def _save_glb(model, path):
    doc, blob = _gltf_doc_and_buffer(model)
    js = json.dumps(doc).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    blob += b"\0" * ((4 - len(blob) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON")); fh.write(js)
        fh.write(struct.pack("<I4s", len(blob), b"BIN\x00")); fh.write(blob)


# ---------------------------------------------------------------- BVH
def _load_bvh(path, data):
    text = data.decode("utf-8", "replace")
    hier, _, motion_text = text.partition("MOTION")
    joints, stack, positions = [], [], []
    tokens = re.findall(r"[{}]|[^\s{}]+", hier)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("ROOT", "JOINT"):
            name = tokens[i+1]; i += 2
            joint = {"name": name, "parent": stack[-1]["name"] if stack else None,
                     "offset": (0, 0, 0), "channels": [], "end_site": False}
            joints.append(joint); stack.append(joint)
        elif tok == "End":
            joint = {"name": (stack[-1]["name"] + "_end") if stack else "end",
                     "parent": stack[-1]["name"] if stack else None,
                     "offset": (0, 0, 0), "channels": [], "end_site": True}
            joints.append(joint); stack.append(joint); i += 2  # End Site
        elif tok == "OFFSET":
            stack[-1]["offset"] = tuple(float(tokens[i+k]) for k in (1, 2, 3))
            i += 4
        elif tok == "CHANNELS":
            n = int(tokens[i+1])
            stack[-1]["channels"] = tokens[i+2:i+2+n]; i += 2 + n
        elif tok == "}":
            if stack:
                stack.pop()
            i += 1
        else:
            i += 1
    # rest-pose world positions by accumulating offsets up the parent chain
    by_name, world = {}, {}
    for j in joints:
        parent = world.get(j["parent"], (0.0, 0.0, 0.0))
        world[j["name"]] = tuple(parent[k] + j["offset"][k] for k in range(3))
        by_name[j["name"]] = j
        positions.append(world[j["name"]])
    frames, frame_time, rows = 0, 0.0, []
    for line in motion_text.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "Frames:":
            frames = int(p[1])
        elif p[0] == "Frame" and len(p) > 2:
            frame_time = float(p[2])
        else:
            try:
                rows.append([float(x) for x in p])
            except ValueError:
                pass
    if not joints:
        raise ValueError(f"no joints in BVH {path}")
    return Model(positions, [], name=Path(path).stem, format="bvh",
                 kind="skeleton", skeleton=joints,
                 motion={"frames": frames or len(rows),
                         "frame_time": frame_time, "data": rows},
                 metadata={"joint_count": len(joints),
                           "channel_count": sum(len(j["channels"]) for j in joints)})


def _save_bvh(model, path):
    """Write skeleton hierarchy + motion back out (BVH round-trip)."""
    if not model.skeleton:
        raise ValueError("cannot export BVH: model has no skeleton")
    children = {}
    roots = []
    for j in model.skeleton:
        if j.get("parent") is None:
            roots.append(j)
        else:
            children.setdefault(j["parent"], []).append(j)
    lines = ["HIERARCHY"]
    def emit(joint, depth, is_root):
        pad = "  " * depth
        off = joint.get("offset", (0, 0, 0))
        if joint.get("end_site"):
            lines.append(f"{pad}End Site")
            lines.append(f"{pad}{{")
            lines.append(f"{pad}  OFFSET {off[0]:.9g} {off[1]:.9g} {off[2]:.9g}")
            lines.append(f"{pad}}}")
            return
        lines.append(f"{pad}{'ROOT' if is_root else 'JOINT'} {joint['name']}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {off[0]:.9g} {off[1]:.9g} {off[2]:.9g}")
        channels = joint.get("channels", [])
        if channels:
            lines.append(f"{pad}  CHANNELS {len(channels)} "
                         + " ".join(channels))
        for child in children.get(joint["name"], []):
            emit(child, depth + 1, False)
        lines.append(f"{pad}}}")
    for root in roots:
        emit(root, 0, True)
    rows = model.motion.get("data", [])
    lines.append("MOTION")
    lines.append(f"Frames: {model.motion.get('frames', len(rows))}")
    lines.append(f"Frame Time: {model.motion.get('frame_time', 0.0):.9g}")
    lines += [" ".join(f"{v:.9g}" for v in row) for row in rows]
    Path(path).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- DAE / X3D
def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _load_dae(path, data):
    root = ET.fromstring(data)
    sources, source_stride = {}, {}
    for el in root.iter():
        if _local(el.tag) == "source":
            for child in el:
                if _local(child.tag) == "float_array":
                    sources[el.get("id")] = [float(x) for x in (child.text or "").split()]
                elif _local(child.tag) == "Name_array":
                    sources[el.get("id")] = (child.text or "").split()
            for acc in el.iter():
                if _local(acc.tag) == "accessor":
                    source_stride[el.get("id")] = int(acc.get("stride", 3))
    def tuples(src_id, width):
        flat = sources.get(src_id, [])
        if not flat or not isinstance(flat[0], float):
            return []
        return [tuple(flat[i:i+width]) for i in range(0, len(flat) - width + 1, width)]
    # --- materials: effect phong/blinn/lambert -> material -> symbol.
    # Blender Collada writes library_effects + library_materials and
    # binds them per instance_geometry; all of it was ignored before.
    effects = {}
    for eff in root.iter():
        if _local(eff.tag) != "effect":
            continue
        mat = {"name": eff.get("id", ""), "base_color": [1, 1, 1, 1],
               "metallic": 0.0, "roughness": 1.0, "emissive": [0, 0, 0]}
        for el in eff.iter():
            tag = _local(el.tag)
            if tag in ("diffuse", "emission", "shininess", "transparency"):
                col = next((c for c in el if _local(c.tag) == "color"), None)
                flt = next((c for c in el if _local(c.tag) == "float"), None)
                if tag == "diffuse" and col is not None:
                    vals = [float(x) for x in (col.text or "").split()]
                    mat["base_color"] = (vals + [1.0])[:4]
                elif tag == "emission" and col is not None:
                    mat["emissive"] = [float(x) for x in
                                       (col.text or "").split()][:3]
                elif tag == "shininess" and flt is not None:
                    ns = float(flt.text)
                    mat["roughness"] = min(1.0, math.sqrt(2.0 / (ns + 2.0)))
                elif tag == "transparency" and flt is not None:
                    mat["base_color"][3] = float(flt.text)
        effects[eff.get("id")] = mat
    materials, mat_index = [], {}
    def material_for(mat_id, display_name=None):
        if mat_id not in mat_index:
            mat_index[mat_id] = len(materials)
            mat = dict(effects.get(mat_id) or {
                "name": mat_id, "base_color": [1, 1, 1, 1],
                "metallic": 0.0, "roughness": 1.0})
            if display_name:
                mat["name"] = display_name
            materials.append(mat)
        return mat_index[mat_id]
    mat_effect, mat_names = {}, {}
    for el in root.iter():
        if _local(el.tag) == "material":
            mat_names[el.get("id")] = el.get("name") or el.get("id")
            inst = next((c for c in el
                         if _local(c.tag) == "instance_effect"), None)
            if inst is not None:
                mat_effect[el.get("id")] = inst.get("url", "").lstrip("#")
    # --- visual_scene node transforms + instance_geometry bindings.
    # Node <matrix> is row-major; vertices/normals must land in world
    # space (previously the raw local geometry was returned).
    identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    instances = []          # (geometry_id, world_matrix, {symbol: mat_id})
    def walk_node(node, parent):
        local = identity
        for c in node:
            if _local(c.tag) == "matrix":
                vals = [float(x) for x in (c.text or "").split()]
                if len(vals) == 16:
                    local = vals
        world = _mat_mul(parent, local)
        for c in node:
            if _local(c.tag) == "node":
                walk_node(c, world)
            elif _local(c.tag) == "instance_geometry":
                symbols = {}
                for im in c.iter():
                    if _local(im.tag) == "instance_material":
                        symbols[im.get("symbol")] = \
                            im.get("target", "").lstrip("#")
                instances.append((c.get("url", "").lstrip("#"), world,
                                  symbols))
    for el in root.iter():
        if _local(el.tag) == "visual_scene":
            for c in el:
                if _local(c.tag) == "node":
                    walk_node(c, identity)
    meshes_by_geom = {}
    for geom in root.iter():
        if _local(geom.tag) == "geometry":
            mesh = next((c for c in geom if _local(c.tag) == "mesh"), None)
            if mesh is not None:
                meshes_by_geom[geom.get("id")] = mesh
    if not instances:
        instances = [(gid, identity, {}) for gid in meshes_by_geom]
    verts, faces, norms, uvs = [], [], [], []
    face_mats = []
    unified, vmap = [], {}
    out_n, out_uv = [], []
    for inst_i, (geom_id, world, symbols) in enumerate(instances):
        geom = meshes_by_geom.get(geom_id)
        if geom is None:
            continue
        pos_id = None
        for el in geom:
            if _local(el.tag) == "vertices":
                for inp in el:
                    if inp.get("semantic") == "POSITION":
                        pos_id = inp.get("source", "").lstrip("#")
        positions = tuples(pos_id, 3)
        if not positions:
            continue
        # inverse-transpose for normals under this instance matrix
        a = [[world[r*4+c] for c in range(3)] for r in range(3)]
        det = (a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])
               - a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
               + a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0])) or 1.0
        cof = [[(a[(r+1) % 3][(c+1) % 3]*a[(r+2) % 3][(c+2) % 3]
                 - a[(r+1) % 3][(c+2) % 3]*a[(r+2) % 3][(c+1) % 3])
                / det for c in range(3)] for r in range(3)]
        def xform_normal(n, cof=cof):
            v = tuple(sum(cof[r][c]*n[c] for c in range(3)) for r in range(3))
            ln = math.sqrt(sum(x*x for x in v)) or 1.0
            return tuple(x/ln for x in v)
        for el in geom:
            if _local(el.tag) not in ("triangles", "polylist", "polygons"):
                continue
            symbol = el.get("material")
            mat_id = symbols.get(symbol, symbol)
            face_mat = material_for(mat_effect.get(mat_id, mat_id),
                                    mat_names.get(mat_id)) \
                if mat_id else None
            inputs = [c for c in el if _local(c.tag) == "input"]
            stride = max((int(c.get("offset", 0)) for c in inputs), default=0) + 1
            offsets, srcs = {}, {}
            for c in inputs:
                sem = c.get("semantic")
                if sem not in offsets:
                    offsets[sem] = int(c.get("offset", 0))
                    srcs[sem] = c.get("source", "").lstrip("#")
            normal_list = tuples(srcs.get("NORMAL"), 3)
            uv_list = tuples(srcs.get("TEXCOORD"), 2)
            p_el = next((c for c in el if _local(c.tag) == "p"), None)
            if p_el is None:
                continue
            idx = [int(x) for x in (p_el.text or "").split()]
            corners = []
            for at in range(0, len(idx) - stride + 1, stride):
                pi = idx[at + offsets.get("VERTEX", 0)]
                ni = idx[at + offsets["NORMAL"]] if "NORMAL" in offsets else None
                ti = idx[at + offsets["TEXCOORD"]] if "TEXCOORD" in offsets else None
                key = (inst_i, pi, ni, ti)
                if key not in vmap:
                    vmap[key] = len(unified)
                    unified.append(_apply(world, positions[pi]))
                    out_n.append(xform_normal(normal_list[ni])
                                 if ni is not None and ni < len(normal_list)
                                 else None)
                    out_uv.append(uv_list[ti] if ti is not None
                                  and ti < len(uv_list) else None)
                corners.append(vmap[key])
            before = len(faces)
            if _local(el.tag) == "polylist":
                vc = next((c for c in el if _local(c.tag) == "vcount"), None)
                counts = [int(x) for x in (vc.text or "").split()] if vc is not None else []
                at = 0
                for n in counts:
                    faces.extend(_fan(corners[at:at+n])); at += n
            else:
                faces += [tuple(corners[i:i+3])
                          for i in range(0, len(corners) - 2, 3)]
            face_mats.extend([face_mat] * (len(faces) - before))
    verts = unified
    if not verts or not faces:
        raise ValueError(f"no mesh geometry in DAE {path}")
    # --- skin controller: joint names + per-vertex weights (top-4).
    # NOTE: weights index the source geometry's vertices; after corner
    # expansion they are mapped through each unified vertex's pos index
    # only when there is a single geometry (the common case). With
    # several geometries the mapping is ambiguous and skin is reported
    # in metadata instead of guessed.
    joint_idx, joint_w, skins = [], [], []
    has_controller = any(_local(e.tag) == "skin" for e in root.iter())
    has_animation = any(_local(e.tag) == "animation" for e in root.iter())
    pos_of_unified = [k[1] for k in sorted(vmap, key=vmap.get)]
    single_geom = len({k[0] for k in vmap}) == 1
    for skin_el in root.iter():
        if _local(skin_el.tag) != "skin" or not single_geom:
            continue
        joint_names, weight_vals, vcount, vlist = [], [], [], []
        for el in skin_el.iter():
            tag = _local(el.tag)
            if tag == "joints":
                for inp in el:
                    if inp.get("semantic") == "JOINT":
                        src = inp.get("source", "").lstrip("#")
                        val = sources.get(src, [])
                        joint_names = [str(x) for x in val]
            elif tag == "vertex_weights":
                for inp in el:
                    if inp.get("semantic") == "WEIGHT":
                        src = inp.get("source", "").lstrip("#")
                        weight_vals = sources.get(src, [])
                for child in el:
                    if _local(child.tag) == "vcount":
                        vcount = [int(x) for x in (child.text or "").split()]
                    elif _local(child.tag) == "v":
                        vlist = [int(x) for x in (child.text or "").split()]
        if not joint_names or not vcount:
            continue
        per_source = []
        at = 0
        for n in vcount:
            pairs = [(vlist[at + 2*i], weight_vals[vlist[at + 2*i + 1]]
                      if vlist[at + 2*i + 1] < len(weight_vals) else 0.0)
                     for i in range(n)]
            at += 2 * n
            pairs.sort(key=lambda p: -p[1])
            top = pairs[:4]
            total = sum(w for _, w in top) or 1.0
            per_source.append((
                tuple(j for j, _ in top) + (0,) * (4 - len(top)),
                tuple(w / total for _, w in top) + (0.0,) * (4 - len(top))))
        if per_source and max(pos_of_unified) < len(per_source):
            joint_idx = [per_source[pi][0] for pi in pos_of_unified]
            joint_w = [per_source[pi][1] for pi in pos_of_unified]
            skins = [{"joints": joint_names,
                      "joint_nodes": [{"name": n, "parent": None}
                                      for n in joint_names],
                      "skeleton": 0 if joint_names else None,
                      "inverse_bind_matrices": []}]
        break
    return Model(verts, faces,
                 out_n if out_n and all(x is not None for x in out_n) else [],
                 out_uv if out_uv and all(x is not None for x in out_uv) else [],
                 name=Path(path).stem, format="dae",
                 metadata={"has_skinning": bool(skins),
                           "has_animation": has_animation,
                           "animation_preserved": False if has_animation else None,
                           "skin_controller_present": has_controller},
                 joint_indices=joint_idx, joint_weights=joint_w, skins=skins,
                 materials=materials,
                 face_materials=face_mats if materials else [])


def _save_dae(model, path):
    from xml.sax.saxutils import escape as xesc, quoteattr
    has_n = len(model.normals) == len(model.vertices)
    has_uv = len(model.uvs) == len(model.vertices)
    has_skin = (len(model.joint_indices) == len(model.vertices)
                and len(model.joint_weights) == len(model.vertices)
                and bool(model.skins))
    def source(sid, vals, params):
        flat = " ".join(f"{c:.9g}" for v in vals for c in v)
        ps = "".join(f'<param name="{p}" type="float"/>' for p in params)
        return (f'<source id="{sid}"><float_array id="{sid}-array" '
                f'count="{len(vals)*len(params)}">{flat}</float_array>'
                f'<technique_common><accessor source="#{sid}-array" '
                f'count="{len(vals)}" stride="{len(params)}">{ps}'
                f'</accessor></technique_common></source>')
    sources = [source("pos", model.vertices, "XYZ")]
    inputs = ['<input semantic="VERTEX" source="#verts" offset="0"/>']
    offset = 1
    if has_n:
        sources.append(source("nor", model.normals, "XYZ"))
        inputs.append(f'<input semantic="NORMAL" source="#nor" offset="{offset}"/>')
        offset += 1
    if has_uv:
        sources.append(source("uv", model.uvs, "ST"))
        inputs.append(f'<input semantic="TEXCOORD" source="#uv" offset="{offset}" set="0"/>')
        offset += 1
    idx = " ".join(" ".join(str(i) for _ in range(offset))
                   for f in model.faces for i in f)
    controller = ""
    visual = ('<library_visual_scenes><visual_scene id="scene">'
              '<node id="model-node"><instance_geometry url="#mesh"/>'
              '</node></visual_scene></library_visual_scenes>')
    if has_skin:
        joint_names = model.skins[0].get("joints", [])
        weight_vals, vcount, vlist = [], [], []
        for joints, weights in zip(model.joint_indices, model.joint_weights):
            pairs = [(j, w) for j, w in zip(joints, weights) if w > 0] or [(0, 1.0)]
            vcount.append(len(pairs))
            for j, w in pairs:
                vlist += [j, len(weight_vals)]; weight_vals.append(w)
        names = " ".join(joint_names)
        wflat = " ".join(f"{w:.9g}" for w in weight_vals)
        controller = f"""
 <library_controllers><controller id="skin"><skin source="#mesh">
  <bind_shape_matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</bind_shape_matrix>
  <source id="joints"><Name_array id="joints-array" count="{len(joint_names)}">{xesc(names)}</Name_array>
   <technique_common><accessor source="#joints-array" count="{len(joint_names)}" stride="1">
    <param name="JOINT" type="name"/></accessor></technique_common></source>
  <source id="weights"><float_array id="weights-array" count="{len(weight_vals)}">{wflat}</float_array>
   <technique_common><accessor source="#weights-array" count="{len(weight_vals)}" stride="1">
    <param name="WEIGHT" type="float"/></accessor></technique_common></source>
  <joints><input semantic="JOINT" source="#joints"/></joints>
  <vertex_weights count="{len(model.vertices)}">
   <input semantic="JOINT" source="#joints" offset="0"/>
   <input semantic="WEIGHT" source="#weights" offset="1"/>
   <vcount>{" ".join(str(n) for n in vcount)}</vcount>
   <v>{" ".join(str(n) for n in vlist)}</v>
  </vertex_weights>
 </skin></controller></library_controllers>"""
        joint_nodes = "".join(
            f'<node id={quoteattr(n)} name={quoteattr(n)} type="JOINT"/>'
            for n in joint_names)
        visual = ('<library_visual_scenes><visual_scene id="scene">'
                  f'{joint_nodes}<node id="model-node">'
                  '<instance_controller url="#skin">'
                  f'<skeleton>#{xesc(joint_names[0]) if joint_names else ""}</skeleton>'
                  '</instance_controller></node>'
                  '</visual_scene></library_visual_scenes>')
    Path(path).write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
 <asset><unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>
 <library_geometries><geometry id="mesh" name={quoteattr(model.name or 'model')}><mesh>
  {''.join(sources)}
  <vertices id="verts"><input semantic="POSITION" source="#pos"/></vertices>
  <triangles count="{len(model.faces)}">{''.join(inputs)}
   <p>{idx}</p></triangles>
 </mesh></geometry></library_geometries>{controller}
 {visual}
 <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>
""")

def _load_x3d(path, data):
    root = ET.fromstring(data)
    verts, faces, norms, uvs = [], [], [], []
    def nums(text):
        return [float(x) for x in re.split(r"[\s,]+", (text or "").strip()) if x]
    for el in root.iter():
        if _local(el.tag) not in ("IndexedFaceSet", "IndexedTriangleSet"):
            continue
        coord = next((c for c in el.iter() if _local(c.tag) == "Coordinate"), None)
        if coord is None:
            continue
        flat = nums(coord.get("point"))
        base = len(verts)
        verts += [tuple(flat[i:i+3]) for i in range(0, len(flat) - 2, 3)]
        n_el = next((c for c in el.iter() if _local(c.tag) == "Normal"), None)
        if n_el is not None:
            nf = nums(n_el.get("vector"))
            norms += [tuple(nf[i:i+3]) for i in range(0, len(nf) - 2, 3)]
        t_el = next((c for c in el.iter()
                     if _local(c.tag) == "TextureCoordinate"), None)
        if t_el is not None:
            tf = nums(t_el.get("point"))
            uvs += [tuple(tf[i:i+2]) for i in range(0, len(tf) - 1, 2)]
        if _local(el.tag) == "IndexedTriangleSet":
            raw = [int(float(x)) for x in
                   re.split(r"[\s,]+", el.get("index", "").strip()) if x]
            faces += [(base+raw[i], base+raw[i+1], base+raw[i+2])
                      for i in range(0, len(raw) - 2, 3)]
            continue
        raw = [int(float(x)) for x in
               re.split(r"[\s,]+", el.get("coordIndex", "").strip()) if x]
        poly = []
        for i in raw:
            if i == -1:
                if len(poly) >= 3:
                    faces.extend(_fan([base + j for j in poly]))
                poly = []
            else:
                poly.append(i)
        if len(poly) >= 3:
            faces.extend(_fan([base + j for j in poly]))
    if not verts or not faces:
        raise ValueError(f"no IndexedFaceSet mesh in X3D {path}")
    return Model(verts, faces,
                 norms if len(norms) == len(verts) else [],
                 uvs if len(uvs) == len(verts) else [],
                 name=Path(path).stem, format="x3d")


def _save_x3d(model, path):
    pts = " ".join(f"{c:.9g}" for v in model.vertices for c in v)
    idx = " ".join(f"{a} {b} {c} -1" for a, b, c in model.faces)
    extra = ""
    if len(model.normals) == len(model.vertices):
        vec = " ".join(f"{c:.9g}" for n in model.normals for c in n)
        extra += f'<Normal vector="{vec}"/>'
    if len(model.uvs) == len(model.vertices):
        tp = " ".join(f"{c:.9g}" for uv in model.uvs for c in uv)
        extra += f'<TextureCoordinate point="{tp}"/>'
    Path(path).write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3"><Scene>
<Shape><IndexedFaceSet coordIndex="{idx}">
<Coordinate point="{pts}"/>{extra}</IndexedFaceSet></Shape>
</Scene></X3D>
""")

# ---------------------------------------------------------------- 3DS
def _load_3ds(path, data):
    verts, faces = [], []
    def walk(start, end, base_holder):
        off = start
        while off + 6 <= end:
            cid, clen = struct.unpack_from("<HI", data, off)
            if clen < 6 or off + clen > end + 6:
                break
            body = off + 6
            if cid in (0x4D4D, 0x3D3D, 0x4100):
                walk(body, off + clen, base_holder)
            elif cid == 0x4000:  # object name (NUL-terminated), then sub-chunks
                name_end = data.index(b"\0", body) + 1
                base_holder[0] = len(verts)
                walk(name_end, off + clen, base_holder)
            elif cid == 0x4110:
                n = struct.unpack_from("<H", data, body)[0]
                for i in range(n):
                    verts.append(struct.unpack_from("<3f", data, body + 2 + i*12))
            elif cid == 0x4120:
                n = struct.unpack_from("<H", data, body)[0]
                for i in range(n):
                    a, b, c, _flags = struct.unpack_from("<4H", data, body + 2 + i*8)
                    base = base_holder[0]
                    faces.append((base+a, base+b, base+c))
            off += clen
    walk(0, len(data), [0])
    if not verts or not faces:
        raise ValueError(f"no mesh chunks in 3DS {path}")
    return Model(verts, faces, name=Path(path).stem, format="3ds")



def _save_3ds(model, path):
    if len(model.vertices) > 65535 or len(model.faces) > 65535:
        raise ValueError("3DS export limit: <=65535 vertices and faces "
                         f"(got {len(model.vertices)}/{len(model.faces)}); "
                         "use glTF/GLB for larger meshes")
    def chunk(cid, body):
        return struct.pack("<HI", cid, 6 + len(body)) + body
    verts = struct.pack("<H", len(model.vertices)) + b"".join(
        struct.pack("<3f", *v) for v in model.vertices)
    faces = struct.pack("<H", len(model.faces)) + b"".join(
        struct.pack("<4H", a, b, c, 0) for a, b, c in model.faces)
    mesh = chunk(0x4100, chunk(0x4110, verts) + chunk(0x4120, faces))
    name = (model.name or "model").encode("ascii", "replace")[:63] + b"\0"
    data = chunk(0x4D4D, chunk(0x3D3D, chunk(0x4000, name + mesh)))
    Path(path).write_bytes(data)


# ---------------------------------------------------------------- USDA / USDZ
def _parse_usda(text, name, fmt):
    def all_numbers(pattern):
        return [[float(x) for x in re.findall(
            r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", m.group(1))]
            for m in re.finditer(pattern + r"\s*=\s*\[(.*?)\]", text, re.S)]
    points_list = all_numbers(r"point3f\[\]\s*points")
    counts_list = all_numbers(r"int\[\]\s*faceVertexCounts")
    idx_list = all_numbers(r"int\[\]\s*faceVertexIndices")
    normals_list = all_numbers(r"normal3f\[\]\s*normals")
    st_list = all_numbers(r"float2\[\]\s*primvars:st")
    verts, faces, norms, uvs = [], [], [], []
    for mi, flat in enumerate(points_list):
        base = len(verts)
        verts += [tuple(flat[i:i+3]) for i in range(0, len(flat) - 2, 3)]
        if mi < len(normals_list):
            nf = normals_list[mi]
            norms += [tuple(nf[i:i+3]) for i in range(0, len(nf) - 2, 3)]
        if mi < len(st_list):
            tf = st_list[mi]
            uvs += [tuple(tf[i:i+2]) for i in range(0, len(tf) - 1, 2)]
        idx = [int(x) for x in idx_list[mi]] if mi < len(idx_list) else []
        counts = [int(x) for x in counts_list[mi]] if mi < len(counts_list) else []
        if counts:
            at = 0
            for n in counts:
                faces.extend(_fan([base + j for j in idx[at:at+n]])); at += n
        else:
            faces += [(base+idx[i], base+idx[i+1], base+idx[i+2])
                      for i in range(0, len(idx) - 2, 3)]
    if not verts or not faces:
        raise ValueError("no basic Mesh points/indices in USDA text")
    if all(n == (0.0, 0.0, 0.0) for n in norms):
        norms = []
    if all(u == (0.0, 0.0) for u in uvs):
        uvs = []
    return Model(verts, faces, norms, uvs,
                 name=name, format=fmt,
                 metadata={"meshes": len(points_list),
                           "has_skel_animation": "SkelAnimation" in text,
                           "has_skinning": "skel:" in text})


def _model_from_usd_entries(entries, name, fmt, stage_meta):
    """Merge evaluated USD prims (world space) into one Model."""
    verts, faces, norms, uvs, colors = [], [], [], [], []
    materials, mat_index, face_mats = [], {}, []
    prim_paths, invisible, padded = [], 0, []
    for entry in entries:
        prim_paths.append(entry["path"])
        if not entry.get("visible", True):
            invisible += 1
            continue
        base = len(verts)
        verts += [tuple(v) for v in entry["vertices"]]
        entry_faces = [(base + a, base + b, base + c)
                       for a, b, c in entry["faces"]]
        faces += entry_faces
        # pad prims lacking normals/UVs (geometric prims) with zeroes
        # so other prims' data is not dropped; flagged in metadata
        if len(entry.get("normals") or []) == len(entry["vertices"]):
            norms += [tuple(n) for n in entry["normals"]]
        else:
            norms += [(0.0, 0.0, 0.0)] * len(entry["vertices"])
            padded.append(entry["path"] + ":normals")
        if len(entry.get("uvs") or []) == len(entry["vertices"]):
            uvs += [tuple(u) for u in entry["uvs"]]
        else:
            uvs += [(0.0, 0.0)] * len(entry["vertices"])
            padded.append(entry["path"] + ":uvs")
        if len(entry.get("colors") or []) == len(entry["vertices"]):
            colors += [tuple(c) + (1.0,) if len(c) == 3 else tuple(c)
                       for c in entry["colors"]]
        else:
            colors += [(1.0, 1.0, 1.0, 1.0)] * len(entry["vertices"])
            if entry.get("colors"):
                padded.append(entry["path"] + ":colors")
        if entry.get("subset_materials"):
            local_to_global = []
            for sm in entry["subset_materials"]:
                bnd = sm["binding"]
                if bnd not in mat_index:
                    mat_index[bnd] = len(materials)
                    materials.append(sm.get("material") or {
                        "name": bnd.rsplit("/", 1)[-1],
                        "base_color": [1, 1, 1, 1], "metallic": 0.0,
                        "roughness": 1.0, "usd_binding": bnd})
                local_to_global.append(mat_index[bnd])
            # mesh-level binding (if any) is the fallback for faces
            # in no subset.
            fallback = None
            binding0 = entry.get("material_binding")
            if binding0:
                if binding0 not in mat_index:
                    mat_index[binding0] = len(materials)
                    materials.append(entry.get("material") or {
                        "name": binding0.rsplit("/", 1)[-1],
                        "base_color": [1, 1, 1, 1], "metallic": 0.0,
                        "roughness": 1.0, "usd_binding": binding0})
                fallback = mat_index[binding0]
            face_mats += [local_to_global[i] if i is not None else fallback
                          for i in entry["face_material_indices"]]
            continue
        binding = entry.get("material_binding")
        if binding:
            if binding not in mat_index:
                mat_index[binding] = len(materials)
                # UsdPreviewSurface values when the Shader prim was
                # present; white default only for a bare binding.
                materials.append(entry.get("material") or {
                    "name": binding.rsplit("/", 1)[-1],
                    "base_color": [1, 1, 1, 1],
                    "metallic": 0.0, "roughness": 1.0,
                    "usd_binding": binding})
            face_mats += [mat_index[binding]] * len(entry_faces)
        else:
            face_mats += [None] * len(entry_faces)
    if not verts or not faces:
        raise ValueError("no visible Mesh/geometric prims in USDA layer "
                         f"(prims seen: {prim_paths})")
    if all(n == (0.0, 0.0, 0.0) for n in norms):
        norms = []
    if all(u == (0.0, 0.0) for u in uvs):
        uvs = []
    return Model(verts, faces, norms, uvs,
                 name=name, format=fmt,
                 metadata={"prims": prim_paths, "invisible_prims": invisible,
                           "padded_attributes": padded,
                           "stage_metadata": stage_meta,
                           "has_skinning": False},
                 materials=materials,
                 face_materials=face_mats if materials else [],
                 colors=colors if colors and not all(
                     c == (1.0, 1.0, 1.0, 1.0) for c in colors) else [])


def _load_usda(path, data, time=None, variants=None):
    if data[:8] == b"PXR-USDC":
        raise _external_error("usdc")
    text = data.decode("utf-8", "replace")
    try:
        usd = _sibling("usd_abc")
        stage = usd.parse_usda(text)
    except (ValueError, KeyError, IndexError):
        # last-resort flat regex parse for layers the parser rejects
        return _parse_usda(text, Path(path).stem, "usda")
    entries = stage.evaluate(time=time, variants=variants)
    model = _model_from_usd_entries(entries, Path(path).stem, "usda",
                                    dict(stage.metadata))
    model.metadata["has_skel_animation"] = "SkelAnimation" in text
    model.metadata["has_skinning"] = "skel:" in text
    return model


def _load_usdz(path, data, time=None, variants=None):
    import io
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        usda = [n for n in names if n.lower().endswith((".usda", ".usd"))]
        for entry in usda:
            blob = zf.read(entry)
            if blob[:8] == b"PXR-USDC":
                continue
            model = _load_usda(path, blob, time=time, variants=variants)
            model.format = "usdz"
            model.metadata["usdz_entries"] = names
            return model
    raise _external_error("usdc", extra=f"USDZ {Path(path).name} contains "
                          "binary USDC, not USDA")


def _usd_ident(name, fallback):
    ident = re.sub(r"[^A-Za-z0-9_]", "_", name or fallback)
    return ("_" + ident) if ident[:1].isdigit() else ident


def _usda_text(model):
    """Spec-conformant USDA (wave16): stage metadata, extent,
    subdivisionScheme="none" (USD default is catmullClark, which
    would smooth the mesh in a real USD renderer), displayColor,
    UsdPreviewSurface materials and GeomSubset face assignment.
    Previously materials/colours were dropped on USDA export."""
    prim = _usd_ident(model.name, "model")
    def fmt(v):
        return "(" + ", ".join(f"{c:.9g}" for c in v) + ")"
    pts = ", ".join(fmt(v) for v in model.vertices)
    idx = ", ".join(str(i) for f in model.faces for i in f)
    counts = ", ".join("3" for _ in model.faces)
    lo, hi = model.bounds() or ((0, 0, 0), (0, 0, 0))
    has_mats = bool(model.materials) and \
        len(model.face_materials) == len(model.faces)
    mat_idents, seen = [], {}
    for mi, mat in enumerate(model.materials if has_mats else []):
        ident = _usd_ident(mat.get("name"), f"material_{mi}")
        if ident in seen:
            ident = f"{ident}_{mi}"
        seen[ident] = mi
        mat_idents.append(ident)
    body = [f'    float3[] extent = [{fmt(lo)}, {fmt(hi)}]']
    if has_mats and len(set(model.face_materials)) == 1 and \
            model.face_materials[0] is not None:
        body.append(f"    rel material:binding = "
                    f"</{prim}/Materials/{mat_idents[model.face_materials[0]]}>")
    body.append(f"    point3f[] points = [{pts}]")
    if len(model.normals) == len(model.vertices):
        nor = ", ".join(fmt(n) for n in model.normals)
        body.append(f'    normal3f[] normals = [{nor}] '
                    f'(interpolation = "vertex")')
    if len(model.uvs) == len(model.vertices):
        st = ", ".join(fmt(u) for u in model.uvs)
        body.append(f'    float2[] primvars:st = [{st}] '
                    f'(interpolation = "vertex")')
    if len(model.colors) == len(model.vertices):
        col = ", ".join(fmt((list(c) + [1, 1, 1])[:3])
                        for c in model.colors)
        body.append(f'    color3f[] primvars:displayColor = [{col}] '
                    f'(interpolation = "vertex")')
        alpha = [float(c[3]) if len(c) > 3 else 1.0 for c in model.colors]
        if any(a != 1.0 for a in alpha):
            body.append("    float[] primvars:displayOpacity = ["
                        + ", ".join(f"{a:.9g}" for a in alpha)
                        + '] (interpolation = "vertex")')
    body.append(f"    int[] faceVertexCounts = [{counts}]")
    body.append(f"    int[] faceVertexIndices = [{idx}]")
    body.append('    uniform token subdivisionScheme = "none"')
    if any(m.get("double_sided") for m in model.materials):
        body.append("    uniform bool doubleSided = 1")
    if has_mats and len(set(model.face_materials)) > 1:
        for mi, ident in enumerate(mat_idents):
            faces_i = [fi for fi, fm in enumerate(model.face_materials)
                       if fm == mi]
            if not faces_i:
                continue
            body += [f'    def GeomSubset "{ident}_faces" {{',
                     '        uniform token elementType = "face"',
                     "        int[] indices = ["
                     + ", ".join(str(i) for i in faces_i) + "]",
                     f"        rel material:binding = "
                     f"</{prim}/Materials/{ident}>",
                     "    }"]
    materials_text = ""
    if has_mats:
        blocks = []
        for mi, mat in enumerate(model.materials):
            bc = (list(mat.get("base_color", [1, 1, 1, 1])) + [1])[:4]
            em = (list(mat.get("emissive", [0, 0, 0])) + [0, 0, 0])[:3]
            blocks.append(f"""        def Material "{mat_idents[mi]}"
        {{
            token outputs:surface.connect = </{prim}/Materials/{mat_idents[mi]}/Shader.outputs:surface>
            def Shader "Shader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = {fmt(bc[:3])}
                color3f inputs:emissiveColor = {fmt(em)}
                float inputs:metallic = {float(mat.get('metallic', 0.0)):.9g}
                float inputs:roughness = {float(mat.get('roughness', 1.0)):.9g}
                float inputs:opacity = {bc[3]:.9g}
                token outputs:surface
            }}
        }}""")
        materials_text = ('    def Scope "Materials"\n    {\n'
                          + "\n".join(blocks) + "\n    }\n")
    return f"""#usda 1.0
(
    defaultPrim = "{prim}"
    metersPerUnit = 1
    upAxis = "Y"
)
def Mesh "{prim}" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{{
{chr(10).join(body)}
{materials_text}}}
"""


def _save_usda(model, path):
    Path(path).write_text(_usda_text(model))


def _save_usdz(model, path):
    """USDZ: stored (uncompressed) zip, root layer first, each entry's
    data offset aligned to 64 bytes (USDZ spec requirement; plain
    zipfile output is not aligned and strict USD readers reject it)."""
    import binascii
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", model.name or "model") or "model"
    entries = [(f"{stem}.usda", _usda_text(model).encode())]
    out, central = bytearray(), []
    for name, blob in entries:
        name_b = name.encode()
        crc = binascii.crc32(blob) & 0xFFFFFFFF
        # local header 30 + name + extra; pad extra so data % 64 == 0
        base = len(out) + 30 + len(name_b)
        pad = (-base) % 64
        extra = b""
        if pad:
            if pad < 4:             # extra field needs 4-byte header
                pad += 64
            extra = struct.pack("<HH", 0xFFFF, pad - 4) + b"\0" * (pad - 4)
        offset = len(out)
        out += struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, 0, 0, 0,
                           crc, len(blob), len(blob), len(name_b),
                           len(extra)) + name_b + extra + blob
        central.append((name_b, crc, len(blob), offset))
    cd_start = len(out)
    for name_b, crc, size, offset in central:
        out += struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0, 0,
                           0, 0, crc, size, size, len(name_b), 0, 0, 0, 0,
                           0, offset) + name_b
    out += struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, len(central),
                       len(central), len(out) - cd_start, cd_start, 0)
    Path(path).write_bytes(bytes(out))


# ---------------------------------------------------------------- OFF
def _load_off(path, data):
    _w = _wave21_rust()
    if _w is not None and len(data) >= _w.MIN_BYTES:
        try:
            _verts, _faces, _norms, _uvs, _kind = _w.parse_off(data)
            return Model(_verts, _faces, _norms, _uvs,
                         name=Path(path).stem, format="off",
                         metadata={"off_variant": _kind})
        except Exception:
            pass  # Python parser below: identical result/errors
    lines = [ln.strip() for ln in data.decode("utf-8", "replace").splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError(f"bad OFF header in {path}")
    header = lines[0].split()
    kind = header[0].upper()
    if kind not in ("OFF", "NOFF", "STOFF", "CNOFF", "COFF"):
        raise ValueError(f"bad OFF header in {path}")
    rest = header[1:] + (lines[1].split() if len(lines) > 1 else [])
    nv, nf = int(rest[0]), int(rest[1])
    first = 1 if len(header) > 1 else 2
    width = {"OFF": 3, "COFF": 6, "NOFF": 6, "STOFF": 5, "CNOFF": 9}[kind]
    verts, norms, uvs = [], [], []
    for i in range(nv):
        vals = [float(x) for x in lines[first+i].split()[:width]]
        verts.append(tuple(vals[:3]))
        if kind in ("NOFF", "CNOFF"):
            norms.append(tuple(vals[3:6]))
        elif kind == "STOFF":
            uvs.append(tuple(vals[3:5]))
    faces = []
    for i in range(nf):
        p = lines[first+nv+i].split()
        faces.extend(_fan([int(x) for x in p[1:1+int(p[0])]]))
    return Model(verts, faces,
                 norms if len(norms) == len(verts) else [],
                 uvs if len(uvs) == len(verts) else [],
                 name=Path(path).stem, format="off",
                 metadata={"off_variant": kind})


def _save_off(model, path):
    # NOFF carries normals, STOFF carries UVs; plain OFF is geometry
    # only. Normals win when both exist (stated in FORMATS notes).
    has_n = len(model.normals) == len(model.vertices)
    has_uv = len(model.uvs) == len(model.vertices)
    kind = "NOFF" if has_n else ("STOFF" if has_uv else "OFF")
    _w = _wave21_rust()
    if _w is not None and len(model.faces) >= _w.MIN_FACES:
        try:
            _body = _w.pack_off(model.vertices, model.normals,
                                model.uvs, model.faces, kind)
            Path(path).write_bytes(
                f"{kind}\n{len(model.vertices)} "
                f"{len(model.faces)} 0\n".encode() + _body)
            return
        except Exception:
            pass  # Python writer below: identical bytes/errors
    lines = [kind, f"{len(model.vertices)} {len(model.faces)} 0"]
    for i, (x, y, z) in enumerate(model.vertices):
        line = f"{x:.9g} {y:.9g} {z:.9g}"
        if kind == "NOFF":
            line += " " + " ".join(f"{c:.9g}" for c in model.normals[i])
        elif kind == "STOFF":
            line += " " + " ".join(f"{c:.9g}" for c in model.uvs[i])
        lines.append(line)
    lines += [f"3 {a} {b} {c}" for a, b, c in model.faces]
    Path(path).write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- Alembic / FBX
def _load_abc(path, data, time=None):
    usd = _sibling("usd_abc")
    flavour = usd.detect_abc_flavour(data)
    if flavour == "hdf5":
        raise FormatUnavailable(
            "HDF5-flavour Alembic import needs an external library "
            "(alembic); install: pip install alembic, or convert with "
            "abcconvert to Ogawa .abc / USDA / glTF")
    archive = usd.read_abc(data)
    mesh = archive.mesh_at(time=time)
    verts, faces = mesh["vertices"], mesh["faces"]
    norms, uvs = mesh.get("normals") or [], mesh.get("uvs") or []
    # faceVarying N/uv (per-corner) expand to per-vertex like USD
    n_corners = sum(3 for _ in faces)
    if (len(norms) == n_corners and len(norms) != len(verts)) or \
            (len(uvs) == n_corners and len(uvs) != len(verts)):
        new_v, new_f, new_n, new_uv = [], [], [], []
        corner = 0
        for face in faces:
            ids = []
            for vi in face:
                ids.append(len(new_v)); new_v.append(verts[vi])
                if len(norms) == n_corners:
                    new_n.append(norms[corner])
                elif len(norms) == len(verts):
                    new_n.append(norms[vi])
                if len(uvs) == n_corners:
                    new_uv.append(uvs[corner])
                elif len(uvs) == len(verts):
                    new_uv.append(uvs[vi])
                corner += 1
            new_f.append(tuple(ids))
        verts, faces, norms, uvs = new_v, new_f, new_n, new_uv
    return Model([tuple(v) for v in verts], [tuple(f) for f in faces],
                 [tuple(n) for n in norms] if len(norms) == len(verts) else [],
                 [tuple(u) for u in uvs] if len(uvs) == len(verts) else [],
                 name=Path(path).stem, format="abc",
                 metadata={"abc_objects": archive.objects(),
                           "abc_metadata": archive.metadata,
                           "time_samplings": len(archive.time_samplings),
                           "sample_index": mesh.get("sample_index")})


def _save_abc(model, path):
    usd = _sibling("usd_abc")
    children = [
        {"name": "P", "kind": "array", "pod": "float32", "extent": 3,
         "samples": [[tuple(v) for v in model.vertices]]},
        {"name": "faceIndices", "kind": "array", "pod": "int32",
         "samples": [[i for f in model.faces for i in f]]},
        {"name": "faceCounts", "kind": "array", "pod": "int32",
         "samples": [[3] * len(model.faces)]},
    ]
    if len(model.normals) == len(model.vertices):
        children.append({"name": "N", "kind": "array", "pod": "float32",
                         "extent": 3,
                         "samples": [[tuple(n) for n in model.normals]]})
    if len(model.uvs) == len(model.vertices):
        children.append({"name": "uv", "kind": "compound", "children": [
            {"name": "vals", "kind": "array", "pod": "float32", "extent": 2,
             "samples": [[tuple(u) for u in model.uvs]]},
            {"name": "indices", "kind": "array", "pod": "int32",
             "samples": [list(range(len(model.vertices)))]}]})
    usd.write_abc(path, [{
        "name": re.sub(r"[^A-Za-z0-9_]", "_", model.name or "model"),
        "metadata": {"schema": "AbcGeom_PolyMesh_v1"},
        "properties": [{"name": ".geom", "kind": "compound",
                        "children": children}],
    }], metadata={"creator": "Ashen formats.py (Ogawa subset)"})


def _load_fbx(path, data):
    fbx = _sibling("fbx_io")
    try:
        scene = fbx.read_fbx(data)
    except fbx.FbxError as e:
        raise ValueError(f"FBX import failed for {Path(path).name}: {e}; "
                         "native subset covers binary 7.x/ASCII mesh, "
                         "skin and Lcl animation") from e
    return Model(scene["vertices"], scene["faces"], scene["normals"],
                 scene["uvs"], name=Path(path).stem, format="fbx",
                 metadata=scene["metadata"],
                 joint_indices=scene["joint_indices"],
                 joint_weights=scene["joint_weights"],
                 skins=scene["skins"], animations=scene["animations"],
                 materials=scene["materials"],
                 face_materials=scene["face_materials"],
                 colors=scene.get("colors") or [])


def _save_fbx(model, path, ascii=False):
    fbx = _sibling("fbx_io")
    fbx.write_fbx({
        "name": model.name or "model", "vertices": model.vertices,
        "faces": model.faces, "normals": model.normals, "uvs": model.uvs,
        "materials": model.materials, "face_materials": model.face_materials,
        "joint_indices": model.joint_indices,
        "joint_weights": model.joint_weights, "skins": model.skins,
        "animations": model.animations,
    }, path, ascii=ascii)


# ---------------------------------------------------------------- external
def _external_error(key, extra="", verb="import"):
    info = FORMATS[key]
    return FormatUnavailable(
        f"{info.name} {verb} needs an external library ({info.library}); "
        f"install: {info.install_hint}. {extra}".strip())


def _load_external(path, key):
    """Use trimesh / pxr / alembic if genuinely installed; else honest error."""
    if key in ("usdc", "usdz"):
        try:
            from pxr import Usd, UsdGeom  # noqa: F401
        except ImportError:
            raise _external_error(key)
        stage = Usd.Stage.Open(str(path))
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                verts = [tuple(p) for p in mesh.GetPointsAttr().Get()]
                counts = list(mesh.GetFaceVertexCountsAttr().Get())
                idx = list(mesh.GetFaceVertexIndicesAttr().Get())
                faces, at = [], 0
                for n in counts:
                    faces.extend(_fan(idx[at:at+n])); at += n
                return Model(verts, faces, name=Path(path).stem, format=key,
                             metadata={"via": "pxr"})
        raise ValueError(f"no Mesh prim in {path}")
    if key == "abc":  # unreachable via load_model (native Ogawa); HDF5 only
        raise FormatUnavailable(
            "HDF5-flavour Alembic import needs an external library "
            "(alembic); install: pip install alembic, or convert with "
            "abcconvert to Ogawa .abc / USDA / glTF")
    try:
        import trimesh
    except ImportError:
        raise _external_error(key)
    loaded = trimesh.load(str(path), force="mesh")
    verts = [tuple(map(float, v)) for v in loaded.vertices]
    faces = [tuple(map(int, f)) for f in loaded.faces]
    return Model(verts, faces, name=Path(path).stem, format=key,
                 metadata={"via": "trimesh"})


_LOADERS = {"obj": _load_obj, "stl": _load_stl, "ply": _load_ply,
            "gltf": _load_gltf, "glb": _load_glb, "bvh": _load_bvh,
            "dae": _load_dae, "x3d": _load_x3d, "3ds": _load_3ds,
            "usda": _load_usda, "usdz": _load_usdz, "off": _load_off,
            "abc": _load_abc, "fbx": _load_fbx}
_SAVERS = {"obj": _save_obj, "stl": _save_stl, "ply": _save_ply,
           "gltf": _save_gltf, "glb": _save_glb, "dae": _save_dae,
           "x3d": _save_x3d, "usda": _save_usda, "usdz": _save_usdz,
           "off": _save_off, "3ds": _save_3ds, "bvh": _save_bvh,
           "abc": _save_abc, "fbx": _save_fbx}


def fidelity_report(before: Model, after: Model) -> dict:
    """Measured round-trip fidelity between two Models (wave16 API).

    Order-independent geometry (bounds/area/signed volume/centroid)
    plus, when vertex counts match, per-vertex max errors for
    positions/normals/UVs/colours; material factor deltas matched by
    index; face-material agreement.  Nothing is estimated: a channel
    present before and absent after reports ``None`` error and
    ``preserved=False`` rather than a flattering zero."""
    def area(m):
        total = 0.0
        for a, b, c in m.faces:
            pa, pb, pc = m.vertices[a], m.vertices[b], m.vertices[c]
            u = [pb[i] - pa[i] for i in range(3)]
            v = [pc[i] - pa[i] for i in range(3)]
            total += 0.5 * math.sqrt((u[1]*v[2]-u[2]*v[1])**2
                                     + (u[2]*v[0]-u[0]*v[2])**2
                                     + (u[0]*v[1]-u[1]*v[0])**2)
        return total
    def volume(m):
        return sum(
            (m.vertices[a][0] * (m.vertices[b][1]*m.vertices[c][2]
                                 - m.vertices[b][2]*m.vertices[c][1])
             - m.vertices[a][1] * (m.vertices[b][0]*m.vertices[c][2]
                                   - m.vertices[b][2]*m.vertices[c][0])
             + m.vertices[a][2] * (m.vertices[b][0]*m.vertices[c][1]
                                   - m.vertices[b][1]*m.vertices[c][0]))
            / 6.0 for a, b, c in m.faces)
    def centroid(m):
        if not m.vertices:
            return None
        return [sum(v[i] for v in m.vertices) / len(m.vertices)
                for i in range(3)]
    # Vertex correspondence by nearest position (greedy): vertex
    # order legitimately changes across formats (OBJ corner
    # expansion, glTF per-material primitives), so index-order
    # comparison would report a permutation as geometry loss, and
    # sorted-tuple comparison flips on near-duplicate coordinates.
    perm = None
    if before.vertex_count == after.vertex_count and \
            0 < before.vertex_count <= 2000:
        pairs = sorted(
            (sum((a - b) ** 2 for a, b in zip(p, q)), i, j)
            for i, p in enumerate(before.vertices)
            for j, q in enumerate(after.vertices))
        perm = [None] * before.vertex_count
        used = set()
        for _d, i, j in pairs:
            if perm[i] is None and j not in used:
                perm[i] = j
                used.add(j)
                if len(used) == before.vertex_count:
                    break
    def max_err(xs, ys):
        if not xs:
            return {"preserved": None, "max_error": None}
        if len(xs) != len(ys):
            return {"preserved": False, "max_error": None,
                    "before": len(xs), "after": len(ys)}
        if perm is not None and len(xs) == before.vertex_count:
            ys = [ys[perm[i]] for i in range(len(xs))]
        else:
            xs, ys = sorted(map(tuple, xs)), sorted(map(tuple, ys))
        err = max((max(abs(float(a) - float(b))
                       for a, b in zip(x, y)) for x, y in zip(xs, ys)),
                  default=0.0)
        return {"preserved": True, "max_error": err}
    same_v = before.vertex_count == after.vertex_count
    mats = []
    for i, mat in enumerate(before.materials):
        if i >= len(after.materials):
            mats.append({"index": i, "preserved": False})
            continue
        other = after.materials[i]
        mats.append({
            "index": i, "preserved": True,
            "name_before": mat.get("name"), "name_after": other.get("name"),
            "base_color_max_error": max(
                abs(float(a) - float(b)) for a, b in zip(
                    (list(mat.get("base_color", [1,1,1,1])) + [1])[:4],
                    (list(other.get("base_color", [1,1,1,1])) + [1])[:4])),
            "metallic_error": abs(float(mat.get("metallic", 0))
                                  - float(other.get("metallic", 0))),
            "roughness_error": abs(float(mat.get("roughness", 1))
                                   - float(other.get("roughness", 1)))})
    fm = None
    if before.face_materials:
        # Multiset agreement: glTF groups faces into per-material
        # primitives, so face order legitimately changes while the
        # assignment itself is preserved.
        from collections import Counter
        both = Counter(before.face_materials) & Counter(
            after.face_materials)
        fm = sum(both.values()) / len(before.face_materials)
    return {
        "vertices_before": before.vertex_count,
        "vertices_after": after.vertex_count,
        "faces_before": before.face_count, "faces_after": after.face_count,
        "bounds_before": before.bounds(), "bounds_after": after.bounds(),
        "area_before": area(before), "area_after": area(after),
        "area_error": abs(area(before) - area(after)),
        "volume_before": volume(before), "volume_after": volume(after),
        "volume_error": abs(volume(before) - volume(after)),
        "centroid_error": (max(abs(a - b) for a, b in zip(
            centroid(before), centroid(after)))
            if before.vertices and after.vertices else None),
        "positions": max_err(before.vertices, after.vertices)
        if same_v else {"preserved": False, "max_error": None,
                        "note": "vertex count differs (expansion)"},
        "normals": max_err(before.normals, after.normals),
        "uvs": max_err(before.uvs, after.uvs),
        "colors": max_err(before.colors, after.colors),
        "materials": mats,
        "face_material_agreement": fm,
    }


def load_model(path, time=None, variants=None) -> Model:
    """Load any supported 3D model; format auto-detected (ext + magic).

    ``time`` selects USD timeSamples / Alembic sample; ``variants`` is a
    USD variant override {prim_path_or_name: {set: selection}}.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"model file not found: {p}")
    data = p.read_bytes()
    key = detect_format(p, data)
    if key in ("usda", "usdz"):
        return _LOADERS[key](p, data, time=time, variants=variants)
    if key == "abc":
        return _load_abc(p, data, time=time)
    if key in _LOADERS:
        return _LOADERS[key](p, data)
    return _load_external(p, key)


def save_model(model: Model, path, **options) -> Path:
    """Export by extension. Options: stl binary=True, ply binary=False,
    fbx ascii=False (binary 7400 default)."""
    p = Path(path)
    ext = p.suffix.lower().lstrip(".")
    key = _EXT_TO_KEY.get(ext)
    if key is None:
        raise FormatUnavailable(f"unknown export extension {ext!r}; "
                                f"exportable: {sorted(_SAVERS)}")
    if key in _SAVERS:
        if key == "bvh":
            _SAVERS[key](model, p)
            return p
        if not model.faces:
            raise ValueError("cannot export a skeleton-only model as a mesh; "
                             "export .bvh to keep skeleton+motion")
        kwargs = {k: v for k, v in options.items()
                  if (k == "binary" and key in ("stl", "ply"))
                  or (k == "ascii" and key == "fbx")}
        _SAVERS[key](model, p, **kwargs)
        return p
    info = FORMATS[key]
    raise FormatUnavailable(
        f"{info.name} export is not supported here ({info.notes}); "
        f"hint: {info.install_hint}")
