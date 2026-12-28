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
  (skeleton + motion, no mesh faces). That core set is joined by a breadth wave (3MF, AMF, VRML97/X3DV,
  DXF mesh, VTK, Gmsh, Abaqus, Nastran, SMF, Medit, Irrlicht,
  DirectX .x text, LightWave LWO/LWS, MD2, MD3, SMD, Maya ASCII
  subset, PMD, URDF, and XYZ/PTS/PCD/LAS/TRC point clouds), plus
  .gz/.zip wrappers and an honest external catalogue (STEP, IGES,
  3DM, SKP, MAX, MB, C4D, HIP, ZPR, PMX, E57, LAZ, X3DB, NanoVDB)
  that refuses with a conversion hint instead of faking a parse.
  Counts: see self_test() / supported_formats().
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
           "format_info", "fidelity_report", "format_matrix",
           "validate_model", "weld_vertices", "inspect_model",
           "convert_model", "load_model_bytes", "save_model_bytes",
           "self_test"]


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
    if data:
        # Strong text signatures override a wrong/unknown extension too
        # (a .gltf saved as .txt, a .usda saved as .obj, ...).  OBJ is
        # the weakest signature, so it only wins for unknown/no ext.
        try:
            text = data[:8192].decode("utf-8", "ignore").lstrip("\ufeff \t\r\n")
        except Exception:
            text = ""
        low = text.lower()
        if text.startswith("#usda"):
            return "usda"
        if low.startswith("{") and '"asset"' in low and \
                ('"meshes"' in low or '"nodes"' in low):
            return "gltf"
        if "<collada" in low:
            return "dae"
        if "<x3d" in low:
            return "x3d"
        if low.startswith("solid") and "facet" in low:
            return "stl"
        if low.startswith("off") and ext not in _EXT_TO_KEY:
            return "off"
        if ext not in _EXT_TO_KEY:
            lines = [ln.strip() for ln in text.splitlines()[:60] if ln.strip()]
            if lines and any(ln.startswith("v ") for ln in lines) and \
                    any(ln.startswith("f ") for ln in lines):
                return "obj"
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
    has_mats = bool(model.materials)
    face_mats = model.face_materials if \
        len(model.face_materials) == len(model.faces) else \
        ([0] * len(model.faces) if has_mats else [])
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
                face_mats if has_mats else [],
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
            if has_mats and face_mats[fi] != current:
                current = face_mats[fi]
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
    def _tex_ref(info):
        """Texture-slot dict -> image uri/name (never decoded/faked)."""
        if not isinstance(info, dict) or "index" not in info:
            return None
        texs = doc.get("textures", [])
        if not (0 <= info["index"] < len(texs)):
            return None
        src = texs[info["index"]].get("source")
        imgs = doc.get("images", [])
        if src is None or not (0 <= src < len(imgs)):
            return None
        img = imgs[src]
        return img.get("uri") or img.get("name") or (
            f"bufferView:{img.get('mimeType', 'image')}"
            if "bufferView" in img else None)
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        _tex = {k: _tex_ref(v) for k, v in (
            ("base_color_texture", pbr.get("baseColorTexture")),
            ("metallic_roughness_texture",
             pbr.get("metallicRoughnessTexture")),
            ("normal_texture", mat.get("normalTexture")),
            ("emissive_texture", mat.get("emissiveTexture")),
            ("occlusion_texture", mat.get("occlusionTexture")))}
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
            **{k: v for k, v in _tex.items() if v},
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
        # Texture references (uri/path strings) are preserved as real
        # glTF images+textures+sampler; image bytes are not embedded
        # or invented -- an external uri stays external, a data: uri
        # stays a data: uri.  bufferView: refs cannot be re-emitted
        # without the source bytes, so they are skipped, not faked.
        _img_index, _images, _textures = {}, [], []
        def _tex_slot(mat, key):
            uri = mat.get(key)
            if isinstance(uri, dict):
                uri = uri.get("uri")
            if not uri or not isinstance(uri, str) or \
                    uri.startswith("bufferView:"):
                return None
            if uri not in _img_index:
                _img_index[uri] = len(_textures)
                _images.append({"uri": uri,
                                "name": Path(uri.split("?")[0]).stem
                                or "texture"})
                _textures.append({"source": len(_images) - 1,
                                  "sampler": 0})
            return {"index": _img_index[uri], "texCoord": 0}
        def _pbr(mat):
            pbr = {"baseColorFactor": list(mat.get("base_color",
                                                   [1, 1, 1, 1])),
                   "metallicFactor": mat.get("metallic", 0.0),
                   "roughnessFactor": mat.get("roughness", 1.0)}
            for key, slot in (("base_color_texture", "baseColorTexture"),
                              ("metallic_roughness_texture",
                               "metallicRoughnessTexture")):
                ref = _tex_slot(mat, key)
                if ref:
                    pbr[slot] = ref
            return pbr
        def _extra_tex(mat):
            out = {}
            for key, slot in (("normal_texture", "normalTexture"),
                              ("emissive_texture", "emissiveTexture"),
                              ("occlusion_texture", "occlusionTexture")):
                ref = _tex_slot(mat, key)
                if ref:
                    out[slot] = ref
            return out
        doc["materials"] = [{
            "name": mat.get("name", ""),
            "pbrMetallicRoughness": _pbr(mat),
            **_extra_tex(mat),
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
        if _images:
            doc["images"] = _images
            doc["textures"] = _textures
            doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987,
                                "wrapS": 10497, "wrapT": 10497}]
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
    has_mats = bool(model.materials)
    face_mats = model.face_materials if \
        len(model.face_materials) == len(model.faces) else \
        ([0] * len(model.faces) if has_mats else [])
    mat_idents, seen = [], {}
    for mi, mat in enumerate(model.materials if has_mats else []):
        ident = _usd_ident(mat.get("name"), f"material_{mi}")
        if ident in seen:
            ident = f"{ident}_{mi}"
        seen[ident] = mi
        mat_idents.append(ident)
    body = [f'    float3[] extent = [{fmt(lo)}, {fmt(hi)}]']
    if has_mats and face_mats and len(set(face_mats)) == 1 and \
            face_mats[0] is not None:
        body.append(f"    rel material:binding = "
                    f"</{prim}/Materials/{mat_idents[face_mats[0]]}>")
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
    if has_mats and len(set(face_mats)) > 1:
        for mi, ident in enumerate(mat_idents):
            faces_i = [fi for fi, fm in enumerate(face_mats)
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
            tex_uri = mat.get("base_color_texture")
            if isinstance(tex_uri, dict):
                tex_uri = tex_uri.get("uri")
            # UsdUVTexture + PrimvarReader: real USD shading network;
            # the image file itself stays external (never invented).
            diffuse = (f"color3f inputs:diffuseColor.connect = "
                       f"</{prim}/Materials/{mat_idents[mi]}/Tex.outputs:rgb>"
                       if tex_uri else
                       f"color3f inputs:diffuseColor = {fmt(bc[:3])}")
            tex_block = f"""
            def Shader "Tex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{tex_uri}@
                float2 inputs:st.connect = </{prim}/Materials/{mat_idents[mi]}/Reader.outputs:result>
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float3 outputs:rgb
            }}
            def Shader "Reader"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                token inputs:varname = "st"
                float2 outputs:result
            }}""" if tex_uri else ""
            blocks.append(f"""        def Material "{mat_idents[mi]}"
        {{
            token outputs:surface.connect = </{prim}/Materials/{mat_idents[mi]}/Shader.outputs:surface>
            def Shader "Shader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                {diffuse}
                color3f inputs:emissiveColor = {fmt(em)}
                float inputs:metallic = {float(mat.get('metallic', 0.0)):.9g}
                float inputs:roughness = {float(mat.get('roughness', 1.0)):.9g}
                float inputs:opacity = {bc[3]:.9g}
                token outputs:surface
            }}{tex_block}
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
    if key != "blend":
        # Catalogued external formats (STEP/SKP/PMX/...): nothing here
        # reads them, and a generic trimesh attempt would only produce
        # a confusing failure. Refuse with the conversion hint.
        raise _external_error(key)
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
    if p.suffix.lower() == ".gz" and len(p.suffixes) >= 2:
        import gzip
        import tempfile
        inner = p.name[:-3]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / inner
            target.write_bytes(gzip.decompress(p.read_bytes()))
            model = load_model(target, time=time, variants=variants)
            model.metadata["gzip_wrapper"] = p.name
            return model
    if p.suffix.lower() == ".zip":
        import tempfile
        with zipfile.ZipFile(p) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            known = [n for n in names
                     if Path(n).suffix.lower().lstrip(".") in _EXT_TO_KEY
                     and Path(n).suffix.lower() not in (".mtl",)]
            if known:
                with tempfile.TemporaryDirectory() as tmp:
                    zf.extractall(tmp)
                    model = load_model(Path(tmp) / known[0],
                                       time=time, variants=variants)
                    model.metadata["zip_wrapper"] = p.name
                    model.metadata["zip_entries"] = names
                    return model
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
    if p.suffix.lower() == ".gz" and len(p.suffixes) >= 2:
        import gzip
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            inner = Path(tmp) / p.name[:-3]
            save_model(model, inner, **options)
            p.write_bytes(gzip.compress(inner.read_bytes()))
            return p
    ext = p.suffix.lower().lstrip(".")
    key = _EXT_TO_KEY.get(ext)
    if key is None:
        raise FormatUnavailable(f"unknown export extension {ext!r}; "
                                f"exportable: {sorted(_SAVERS)}")
    if key in _SAVERS:
        if key == "bvh":
            _SAVERS[key](model, p)
            return p
        if not model.faces and key not in _POINT_KEYS and key != "vtk":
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


# ======================================================================
# Breadth wave: more native formats (stdlib only, honest subsets).
# Each loader/saver below is a real parser/writer for the named subset;
# anything outside it is reported in metadata or raised, never faked.
# Registration happens in _register_breadth_formats() at the end, which
# mutates FORMATS/_EXT_TO_KEY/_LOADERS/_SAVERS in place so load_model,
# save_model, detect_format and format_info all see the new formats.
# ======================================================================
def _xml_root(data, what):
    try:
        return ET.fromstring(data)
    except ET.ParseError as e:
        raise ValueError(f"bad {what} XML: {e}") from e


def _kids(el, name):
    return [c for c in el if _local(c.tag) == name]


def _kid(el, name):
    return next((c for c in el if _local(c.tag) == name), None)


def _desc(el, name):
    return [c for c in el.iter() if _local(c.tag) == name]


def _hex_color(text):
    """'#RRGGBB' / '#RRGGBBAA' -> [r,g,b,a] floats, or None."""
    if not text:
        return None
    t = text.strip().lstrip("#")
    if len(t) not in (6, 8):
        return None
    try:
        vals = [int(t[i:i + 2], 16) / 255.0 for i in range(0, len(t), 2)]
    except ValueError:
        return None
    return vals + [1.0] * (4 - len(vals))


def _color_hex(rgba):
    vals = (list(rgba) + [1.0])[:4]
    return "#" + "".join(f"{max(0, min(255, round(float(c) * 255))):02X}"
                         for c in vals)


def _esc(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _merge_into(dst, src, matrix=None):
    """Append src Model geometry into dst lists; matrix is 4x4 row-major
    row-vector (world = [x y z 1] @ M) or None. Returns face offset."""
    base = len(dst["vertices"])
    for v in src.vertices:
        if matrix is None:
            dst["vertices"].append(tuple(v))
        else:
            x, y, z = v
            dst["vertices"].append(tuple(
                x * matrix[a] + y * matrix[4 + a] + z * matrix[8 + a]
                + matrix[12 + a] for a in range(3)))
    dst["faces"] += [(base + a, base + b, base + c) for a, b, c in src.faces]
    if len(src.normals) == len(src.vertices):
        dst["normals"] += list(src.normals)
    if len(src.uvs) == len(src.vertices):
        dst["uvs"] += list(src.uvs)
    if len(src.colors) == len(src.vertices):
        dst["colors"] += list(src.colors)
    return base


def _merged_model(parts, path, fmt, metadata=None):
    dst = {"vertices": [], "faces": [], "normals": [], "uvs": [],
           "colors": []}
    for src, matrix in parts:
        _merge_into(dst, src, matrix)
    n = len(dst["vertices"])
    return Model(dst["vertices"], dst["faces"],
                 dst["normals"] if len(dst["normals"]) == n else [],
                 dst["uvs"] if len(dst["uvs"]) == n else [],
                 name=Path(path).stem, format=fmt, metadata=metadata or {},
                 colors=dst["colors"] if len(dst["colors"]) == n else [])


def _rpy_matrix(xyz, rpy, scale=(1.0, 1.0, 1.0)):
    """URDF-style fixed-axis roll/pitch/yaw + translation + scale -> 4x4
    row-major row-vector matrix."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    # R = Rz(y) @ Ry(p) @ Rx(r), column-vector; store transposed rows.
    rot = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
           [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
           [-sp, cp * sr, cp * cr]]
    m = [0.0] * 16
    for i in range(3):
        for j in range(3):
            m[i * 4 + j] = rot[j][i] * scale[i]
    m[12], m[13], m[14], m[15] = xyz[0], xyz[1], xyz[2], 1.0
    return tuple(m)


# ------------------------------------------------------------------ 3MF
def _load_3mf(path, data):
    import io
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise ValueError(f"bad 3MF (not an OPC zip): {e}") from e
    names = zf.namelist()
    model_name = next((n for n in names
                       if n.lower().endswith(".model")), None)
    if model_name is None:
        raise ValueError(f"no 3D/*.model part in 3MF {path}: {names}")
    root = _xml_root(zf.read(model_name), "3MF")
    unit = root.get("unit", "millimeter")
    materials, mat_by_id = [], {}
    for bm in _desc(root, "basematerials"):
        pid = bm.get("id")
        for i, base in enumerate(_kids(bm, "base")):
            mat_by_id[(pid, i)] = len(materials)
            materials.append({
                "name": base.get("name", f"material{len(materials)}"),
                "base_color": _hex_color(base.get("displaycolor"))
                or [1, 1, 1, 1], "metallic": 0.0, "roughness": 1.0})
    objects = {}
    for obj in _desc(root, "object"):
        mesh = _kid(obj, "mesh")
        if mesh is None:
            comps = _kid(obj, "components")
            objects[obj.get("id")] = ("components", comps, obj)
            continue
        verts = []
        v_el = _kid(mesh, "vertices")
        if v_el is not None:
            for v in _kids(v_el, "vertex"):
                verts.append((float(v.get("x", 0)), float(v.get("y", 0)),
                              float(v.get("z", 0))))
        faces, face_mats = [], []
        t_el = _kid(mesh, "triangles")
        if t_el is not None:
            for t in _kids(t_el, "triangle"):
                faces.append((int(t.get("v1")), int(t.get("v2")),
                              int(t.get("v3"))))
                pid, p1 = t.get("pid", obj.get("pid")), t.get("p1")
                if p1 is None:
                    p1 = obj.get("pindex")
                face_mats.append(mat_by_id.get((pid, int(p1)))
                                 if pid is not None and p1 is not None
                                 else None)
        objects[obj.get("id")] = ("mesh", Model(
            verts, faces, name=obj.get("name", ""), format="3mf",
            materials=materials, face_materials=face_mats), obj)

    def resolve(oid, matrix, depth=0):
        if depth > 16 or oid not in objects:
            return []
        kind, payload, _obj = objects[oid]
        if kind == "mesh":
            return [(payload, matrix)]
        out = []
        if payload is not None:
            for comp in _kids(payload, "component"):
                sub = _3mf_transform(comp.get("transform"))
                out += resolve(comp.get("objectid"),
                               _mat_mul(matrix, sub) if matrix and sub
                               else (sub or matrix), depth + 1)
        return out

    parts = []
    build = _kid(root, "build")
    if build is not None:
        for item in _kids(build, "item"):
            parts += resolve(item.get("objectid"),
                             _3mf_transform(item.get("transform")))
    if not parts:  # no build section: take every mesh object as-is
        parts = [(payload, None) for kind, payload, _o in objects.values()
                 if kind == "mesh"]
    if not parts:
        raise ValueError(f"no mesh objects in 3MF {path}")
    model = _merged_model(parts, path, "3mf",
                          {"unit": unit, "objects": len(objects),
                           "part": model_name})
    # face materials survive the merge only if every part carried them
    fm = []
    for src, _m in parts:
        fm += (list(src.face_materials)
               if len(src.face_materials) == len(src.faces)
               else [None] * len(src.faces))
    if materials and any(v is not None for v in fm):
        model.materials = materials
        model.face_materials = fm
    return model


def _3mf_transform(text):
    """3MF transform: 12 numbers, row-vector 3x4 (m00 m01 m02 m10 ...)."""
    if not text:
        return None
    vals = [float(x) for x in text.split()]
    if len(vals) != 12:
        return None
    return tuple(vals[0:3] + [0.0] + vals[3:6] + [0.0] + vals[6:9]
                 + [0.0] + vals[9:12] + [1.0])


def _save_3mf(model, path):
    mats = model.materials or [{"name": "material",
                                 "base_color": [1, 1, 1, 1]}]
    bases = "".join(
        f'<base name="{_esc(m.get("name", "material"))}" '
        f'displaycolor="{_color_hex(m.get("base_color", [1, 1, 1, 1]))}"/>'
        for m in mats)
    verts = "".join(f'<vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>'
                    for x, y, z in model.vertices)
    tris = []
    for i, (a, b, c) in enumerate(model.faces):
        mi = (model.face_materials[i]
              if i < len(model.face_materials) else None)
        pid = f' pid="2" p1="{mi}"' if mi is not None else ' pid="2" p1="0"'
        tris.append(f'<triangle v1="{a}" v2="{b}" v3="{c}"{pid}/>')
    doc = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<model unit="millimeter" xml:lang="en-US" '
           'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
           f'<resources><basematerials id="2">{bases}</basematerials>'
           f'<object id="1" type="model" name="{_esc(model.name or "model")}">'
           f'<mesh><vertices>{verts}</vertices>'
           f'<triangles>{"".join(tris)}</triangles></mesh></object>'
           '</resources><build><item objectid="1"/></build></model>')
    content_types = ('<?xml version="1.0" encoding="UTF-8"?>'
                     '<Types xmlns="http://schemas.openxmlformats.org/'
                     'package/2006/content-types">'
                     '<Default Extension="rels" ContentType="application/'
                     'vnd.openxmlformats-package.relationships+xml"/>'
                     '<Default Extension="model" ContentType="application/'
                     'vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/'
            'package/2006/relationships"><Relationship Target='
            '"/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft'
            '.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", doc)


# ------------------------------------------------------------------ AMF
def _load_amf(path, data):
    if data[:2] == b"PK":  # compressed AMF: zip holding one .amf
        import io
        zf = zipfile.ZipFile(io.BytesIO(data))
        name = next((n for n in zf.namelist()
                     if n.lower().endswith(".amf")), None)
        if name is None:
            raise ValueError(f"no .amf inside compressed AMF {path}")
        data = zf.read(name)
    root = _xml_root(data, "AMF")
    materials, mat_by_id = [], {}
    for mat in _desc(root, "material"):
        color = _kid(mat, "color")
        rgba = [1.0, 1.0, 1.0, 1.0]
        if color is not None:
            for i, ch in enumerate("rgba"):
                el = _kid(color, ch)
                if el is not None and el.text:
                    rgba[i] = float(el.text)
        mat_by_id[mat.get("id")] = len(materials)
        materials.append({"name": f"material{mat.get('id')}",
                          "base_color": rgba, "metallic": 0.0,
                          "roughness": 1.0})
    parts, face_mats = [], []
    for obj in _desc(root, "object"):
        mesh = _kid(obj, "mesh")
        if mesh is None:
            continue
        verts = []
        v_el = _kid(mesh, "vertices")
        if v_el is not None:
            for v in _kids(v_el, "vertex"):
                coord = _kid(v, "coordinates")
                if coord is None:
                    continue
                verts.append(tuple(float((_kid(coord, ax).text or 0))
                                   if _kid(coord, ax) is not None else 0.0
                                   for ax in "xyz"))
        faces = []
        for vol in _kids(mesh, "volume"):
            mi = mat_by_id.get(vol.get("materialid"))
            for t in _kids(vol, "triangle"):
                faces.append(tuple(int(_kid(t, f"v{i}").text)
                                   for i in (1, 2, 3)))
                face_mats.append(mi)
        parts.append((Model(verts, faces, format="amf"), None))
    if not parts:
        raise ValueError(f"no mesh objects in AMF {path}")
    model = _merged_model(parts, path, "amf",
                          {"unit": root.get("unit", "millimeter")})
    if materials and any(v is not None for v in face_mats):
        model.materials, model.face_materials = materials, face_mats
    return model


def _save_amf(model, path):
    mats = model.materials or [{"name": "material",
                                 "base_color": [1, 1, 1, 1]}]
    mat_xml = "".join(
        f'<material id="{i + 1}"><color>'
        + "".join(f"<{ch}>{c:.6g}</{ch}>" for ch, c in
                  zip("rgba", (list(m.get("base_color", [1, 1, 1, 1]))
                               + [1])[:4]))
        + "</color></material>" for i, m in enumerate(mats))
    verts = "".join(
        f"<vertex><coordinates><x>{x:.9g}</x><y>{y:.9g}</y>"
        f"<z>{z:.9g}</z></coordinates></vertex>"
        for x, y, z in model.vertices)
    by_mat = {}
    for i, face in enumerate(model.faces):
        mi = (model.face_materials[i]
              if i < len(model.face_materials) else None)
        by_mat.setdefault(mi or 0, []).append(face)
    vols = "".join(
        f'<volume materialid="{mi + 1}">'
        + "".join(f"<triangle><v1>{a}</v1><v2>{b}</v2><v3>{c}</v3>"
                  "</triangle>" for a, b, c in faces) + "</volume>"
        for mi, faces in sorted(by_mat.items()))
    Path(path).write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<amf unit="millimeter" version="1.1">{mat_xml}'
        f'<object id="0"><mesh><vertices>{verts}</vertices>{vols}'
        "</mesh></object></amf>\n")


# ------------------------------------------------------- VRML97 / X3DV
_VRML_TOKEN = re.compile(r'"[^"]*"|[{}[\],]|[^\s{}[\],]+')


def _vrml_parse(text):
    """Parse VRML node tree -> nested (type, {field: value}) where values
    are numbers, strings, lists, or child nodes."""
    tokens = _VRML_TOKEN.findall(
        re.sub(r"#[^\n]*", "", text))
    pos = [0]

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        tok = peek()
        pos[0] += 1
        return tok

    def value():
        tok = peek()
        if tok == "[":
            take()
            out = []
            while peek() not in ("]", None):
                if peek() == ",":
                    take()
                    continue
                out.append(value())
            take()
            return out
        if tok is None:
            return None
        # node: TypeName { ... } or DEF name TypeName { ... } / USE name
        save = pos[0]
        name = None
        if tok == "DEF":
            take(); name = take(); tok = peek()
        if tok == "USE":
            take()
            return ("USE", take())
        if tok and (tok[0].isalpha() or tok[0] == "_") and \
                pos[0] + 1 < len(tokens) and tokens[pos[0] + 1] == "{":
            node_type = take(); take()  # type, {
            fields = {}
            while peek() not in ("}", None):
                field = take()
                if field in ("IS",):
                    take(); continue
                if peek() == "IS":
                    take(); take(); continue
                fields[field] = value()
            take()  # }
            return (node_type, fields, name)
        pos[0] = save
        tok = take()
        if tok is None:
            return None
        if tok.startswith('"'):
            return tok[1:-1]
        try:
            return float(tok) if any(c in tok for c in ".eE") \
                and not tok.lstrip("+-").isdigit() else int(tok)
        except ValueError:
            return tok  # TRUE/FALSE/enum

    roots = []
    while peek() is not None:
        if peek() in ("}", "]", ","):
            take(); continue
        roots.append(value())
    return roots


def _load_wrl(path, data):
    text = data.decode("utf-8", "replace")
    roots = _vrml_parse(text)
    defs = {}

    def collect(node):
        if isinstance(node, tuple) and len(node) == 3:
            if node[2]:
                defs[node[2]] = node
            for v in node[1].values():
                collect(v)
        elif isinstance(node, list):
            for v in node:
                collect(v)
    for r in roots:
        collect(r)
    parts = []

    def nums(v):
        if isinstance(v, list):
            out = []
            for item in v:
                out += nums(item)
            return out
        return [float(v)] if isinstance(v, (int, float)) else []

    def walk(node, matrix):
        if isinstance(node, list):
            for v in node:
                walk(v, matrix)
            return
        if not (isinstance(node, tuple) and len(node) >= 2):
            return
        if node[0] == "USE":
            target = defs.get(node[1])
            if target is not None:
                walk(target, matrix)
            return
        node_type, fields = node[0], node[1]
        if node_type == "Transform":
            t = (nums(fields.get("translation")) + [0, 0, 0])[:3]
            s = (nums(fields.get("scale")) + [1, 1, 1])[:3]
            rot = nums(fields.get("rotation"))
            local = _rpy_matrix(t, (0, 0, 0), tuple(s))
            if len(rot) == 4 and rot[3]:
                ax, ay, az, ang = rot
                ln = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
                ax, ay, az = ax / ln, ay / ln, az / ln
                c, sn, ic = math.cos(ang), math.sin(ang), 1 - math.cos(ang)
                # Rodrigues, column-vector, stored transposed (row-vector)
                r = [[c + ax * ax * ic, ax * ay * ic - az * sn,
                      ax * az * ic + ay * sn],
                     [ay * ax * ic + az * sn, c + ay * ay * ic,
                      ay * az * ic - ax * sn],
                     [az * ax * ic - ay * sn, az * ay * ic + ax * sn,
                      c + az * az * ic]]
                rot_m = [0.0] * 16
                for i in range(3):
                    for j in range(3):
                        rot_m[i * 4 + j] = r[j][i]
                rot_m[15] = 1.0
                local = _mat_mul(tuple(rot_m), local)
            matrix = _mat_mul(matrix, local) if matrix else local
        if node_type in ("IndexedFaceSet", "IndexedTriangleSet"):
            coord = fields.get("coord")
            if isinstance(coord, tuple) and coord[0] == "USE":
                coord = defs.get(coord[1])
            if isinstance(coord, tuple):
                flat = nums(coord[1].get("point"))
                verts = [tuple(flat[i:i + 3])
                         for i in range(0, len(flat) - 2, 3)]
                faces = []
                if node_type == "IndexedTriangleSet":
                    idx = [int(x) for x in nums(fields.get("index"))]
                    faces = [(idx[i], idx[i + 1], idx[i + 2])
                             for i in range(0, len(idx) - 2, 3)]
                else:
                    poly = []
                    for i in (int(x) for x in
                              nums(fields.get("coordIndex"))):
                        if i == -1:
                            if len(poly) >= 3:
                                faces.extend(_fan(poly))
                            poly = []
                        else:
                            poly.append(i)
                    if len(poly) >= 3:
                        faces.extend(_fan(poly))
                norms, uvs = [], []
                for field, width, sink in (("normal", 3, norms),
                                           ("texCoord", 2, uvs)):
                    sub = fields.get(field)
                    if isinstance(sub, tuple) and sub[0] == "USE":
                        sub = defs.get(sub[1])
                    if isinstance(sub, tuple):
                        flat2 = nums(sub[1].get(
                            "vector" if field == "normal" else "point"))
                        sink += [tuple(flat2[i:i + width])
                                 for i in range(0, len(flat2) - width + 1,
                                                width)]
                parts.append((Model(
                    verts, faces,
                    norms if len(norms) == len(verts) else [],
                    uvs if len(uvs) == len(verts) else [],
                    format="wrl"), matrix))
        for v in fields.values():
            walk(v, matrix)

    for r in roots:
        walk(r, None)
    if not parts:
        raise ValueError(f"no IndexedFaceSet mesh in VRML {path} "
                         "(only IndexedFaceSet/TriangleSet geometry "
                         "is native; primitives/extrusions are not)")
    return _merged_model(parts, path, "wrl",
                         {"vrml_version": text.splitlines()[0][:40]
                          if text.splitlines() else ""})


def _save_wrl(model, path):
    pts = ", ".join(f"{x:.9g} {y:.9g} {z:.9g}"
                    for x, y, z in model.vertices)
    idx = ", ".join(f"{a}, {b}, {c}, -1" for a, b, c in model.faces)
    extra = ""
    if len(model.normals) == len(model.vertices):
        extra += (" normal Normal { vector ["
                  + ", ".join(f"{a:.9g} {b:.9g} {c:.9g}"
                              for a, b, c in model.normals) + "] }")
    if len(model.uvs) == len(model.vertices):
        extra += (" texCoord TextureCoordinate { point ["
                  + ", ".join(f"{u:.9g} {v:.9g}" for u, v in model.uvs)
                  + "] }")
    color = ""
    if model.materials:
        rgba = (list(model.materials[0].get("base_color", [1, 1, 1, 1]))
                + [1])[:4]
        color = (f"appearance Appearance {{ material Material "
                 f"{{ diffuseColor {rgba[0]:.6g} {rgba[1]:.6g} "
                 f"{rgba[2]:.6g} }} }} ")
    Path(path).write_text(
        "#VRML V2.0 utf8\n"
        f"Shape {{ {color}geometry IndexedFaceSet {{ "
        f"coord Coordinate {{ point [{pts}] }} coordIndex [{idx}]"
        f"{extra} }} }}\n")


# ------------------------------------------------------------------ DXF
def _load_dxf(path, data):
    text = data.decode("utf-8", "replace")
    lines = [ln.strip() for ln in text.splitlines()]
    pairs = [(lines[i], lines[i + 1] if i + 1 < len(lines) else "")
             for i in range(0, len(lines) - 1, 2)]
    verts, faces, index = [], [], {}

    def vert_id(p):
        key = tuple(round(c, 9) for c in p)
        if key not in index:
            index[key] = len(verts)
            verts.append(tuple(p))
        return index[key]

    entities = {}
    i = 0
    polyface = None  # (vertex list, face index tuples)
    counts = {}
    while i < len(pairs):
        code, val = pairs[i]
        if code != "0":
            i += 1
            continue
        kind = val.upper()
        counts[kind] = counts.get(kind, 0) + 1
        i += 1
        groups = {}
        while i < len(pairs) and pairs[i][0] != "0":
            groups.setdefault(pairs[i][0], []).append(pairs[i][1])
            i += 1
        entities.setdefault(kind, []).append(groups)
        if kind == "3DFACE":
            pts = []
            for n in range(4):
                try:
                    pts.append(tuple(float(groups[str(base + n)][0])
                                     for base in (10, 20, 30)))
                except (KeyError, ValueError):
                    break
            if len(pts) >= 3:
                ids = [vert_id(p) for p in pts]
                if len(ids) == 4 and ids[3] != ids[2]:
                    faces.extend(_fan(ids))
                else:
                    faces.append(tuple(ids[:3]))
        elif kind == "POLYLINE":
            flags = int(float(groups.get("70", ["0"])[0]))
            polyface = ([], []) if flags & 64 else None
        elif kind == "VERTEX" and polyface is not None:
            flags = int(float(groups.get("70", ["0"])[0]))
            if flags & 128:  # polyface face record: indices in 71..74
                idx = [int(float(groups[str(c)][0])) for c in
                       ("71", "72", "73", "74") if c in groups]
                idx = [abs(v) - 1 for v in idx if v]
                if len(idx) >= 3:
                    polyface[1].append(idx)
            elif flags & 64:
                polyface[0].append(tuple(
                    float(groups.get(str(b), ["0"])[0]) for b in (10, 20, 30)))
        elif kind == "SEQEND" and polyface is not None:
            base = len(verts)
            verts += polyface[0]
            for idx in polyface[1]:
                faces.extend(_fan([base + j for j in idx]))
            polyface = None
    if not faces:
        raise ValueError(f"no 3DFACE/polyface mesh in DXF {path}; "
                         f"entities seen: {sorted(counts)} (curves/"
                         "solids/blocks are not native DXF mesh)")
    return Model(verts, faces, name=Path(path).stem, format="dxf",
                 metadata={"entities": counts})


def _save_dxf(model, path):
    out = ["0", "SECTION", "2", "ENTITIES"]
    for a, b, c in model.faces:
        out += ["0", "3DFACE", "8", "0"]
        for n, idx in enumerate((a, b, c, c)):
            x, y, z = model.vertices[idx]
            out += [str(10 + n), f"{x:.9g}", str(20 + n), f"{y:.9g}",
                    str(30 + n), f"{z:.9g}"]
    out += ["0", "ENDSEC", "0", "EOF"]
    Path(path).write_text("\n".join(out) + "\n")


# ------------------------------------------------------------------ VTK
def _load_vtk(path, data):
    head = data[:4096].decode("latin-1")
    lines = head.splitlines()
    if not lines or not lines[0].startswith("# vtk DataFile"):
        raise ValueError(f"not a legacy VTK file: {path}")
    binary = any(ln.strip().upper() == "BINARY" for ln in lines[:4])
    dataset = next((ln.split()[-1].upper() for ln in lines
                    if ln.strip().upper().startswith("DATASET")), "")
    if dataset not in ("POLYDATA", "UNSTRUCTURED_GRID"):
        raise ValueError(f"VTK DATASET {dataset or '?'} not native "
                         "(POLYDATA/UNSTRUCTURED_GRID only)")
    # Tokenise: header keywords are text even in binary files; numeric
    # payloads in binary files are big-endian. Walk with a byte cursor.
    text = data.decode("latin-1")
    verts, faces, norms, colors = [], [], [], []
    pos = 0
    token_re = re.compile(r"\S+")

    def next_token():
        nonlocal pos
        m = token_re.search(text, pos)
        if not m:
            return None
        pos = m.end()
        return m.group(0)

    def read_numbers(count, fmt):
        nonlocal pos
        if binary:
            # payload starts after the newline ending the keyword line
            nl = data.find(b"\n", pos)
            start = nl + 1
            size = struct.calcsize(">" + fmt)
            vals = struct.unpack(">" + str(count) + fmt,
                                 data[start:start + count * size])
            pos = start + count * size
            return list(vals)
        return [float(next_token()) for _ in range(count)]

    cell_types = []
    while True:
        tok = next_token()
        if tok is None:
            break
        up = tok.upper()
        if up == "POINTS":
            n = int(next_token()); dtype = next_token().lower()
            fmt = {"float": "f", "double": "d", "int": "i"}.get(dtype, "f")
            flat = read_numbers(n * 3, fmt)
            verts = [tuple(flat[i:i + 3]) for i in range(0, n * 3, 3)]
        elif up in ("POLYGONS", "TRIANGLE_STRIPS", "CELLS"):
            n = int(next_token()); total = int(next_token())
            flat = [int(v) for v in read_numbers(total, "i")]
            at = 0
            for _ in range(n):
                k = flat[at]; cell = flat[at + 1:at + 1 + k]
                at += 1 + k
                if up == "TRIANGLE_STRIPS":
                    for j in range(len(cell) - 2):
                        tri = (cell[j], cell[j + 1], cell[j + 2])
                        faces.append(tri if j % 2 == 0
                                     else (tri[1], tri[0], tri[2]))
                elif up == "POLYGONS":
                    if k >= 3:
                        faces.extend(_fan(cell))
                else:
                    cell_types.append(cell)
        elif up == "CELL_TYPES":
            n = int(next_token())
            types = [int(v) for v in read_numbers(n, "i")]
            for cell, t in zip(cell_types, types):
                if t == 5 and len(cell) == 3:      # VTK_TRIANGLE
                    faces.append(tuple(cell))
                elif t == 9 and len(cell) >= 4:    # VTK_QUAD
                    faces.extend(_fan(cell))
                elif t == 10 and len(cell) == 4:   # VTK_TETRA -> 4 faces
                    a, b, c, d = cell
                    faces += [(a, c, b), (a, b, d), (b, c, d), (c, a, d)]
        elif up == "NORMALS":
            next_token(); dtype = next_token().lower()
            fmt = "d" if dtype == "double" else "f"
            flat = read_numbers(len(verts) * 3, fmt)
            norms = [tuple(flat[i:i + 3])
                     for i in range(0, len(flat) - 2, 3)]
        elif up == "COLOR_SCALARS":
            next_token(); ncomp = int(next_token())
            flat = read_numbers(len(verts) * ncomp, "f")
            colors = [tuple(flat[i:i + ncomp]) + (1.0,) * (4 - ncomp)
                      for i in range(0, len(flat) - ncomp + 1, ncomp)]
        elif up in ("SCALARS", "VECTORS", "TENSORS", "FIELD",
                    "TEXTURE_COORDINATES", "LOOKUP_TABLE"):
            # skip one attribute block we do not model, honestly counted
            if up == "LOOKUP_TABLE":
                next_token()
                read_numbers(len(verts) * 4, "f")
            elif up == "SCALARS":
                next_token(); next_token()
                # optional numComp then LOOKUP_TABLE line follows; the
                # table itself is consumed by its own branch above
            elif up in ("VECTORS", "TEXTURE_COORDINATES"):
                next_token(); dtype = next_token().lower()
                width = 3 if up == "VECTORS" else 2
                read_numbers(len(verts) * width,
                             "d" if dtype == "double" else "f")
    if not verts:
        raise ValueError(f"no POINTS in VTK {path}")
    return Model(verts, faces,
                 norms if len(norms) == len(verts) else [], [],
                 name=Path(path).stem, format="vtk",
                 kind="mesh" if faces else "points",
                 metadata={"dataset": dataset, "binary": binary},
                 colors=colors if len(colors) == len(verts) else [])


def _save_vtk(model, path):
    lines = ["# vtk DataFile Version 3.0", model.name or "ashen",
             "ASCII", "DATASET POLYDATA", f"POINTS {len(model.vertices)} float"]
    lines += [f"{x:.9g} {y:.9g} {z:.9g}" for x, y, z in model.vertices]
    if model.faces:
        lines.append(f"POLYGONS {len(model.faces)} {len(model.faces) * 4}")
        lines += [f"3 {a} {b} {c}" for a, b, c in model.faces]
    if len(model.normals) == len(model.vertices) and model.vertices:
        lines += ["POINT_DATA " + str(len(model.vertices)),
                  "NORMALS normals float"]
        lines += [f"{a:.9g} {b:.9g} {c:.9g}" for a, b, c in model.normals]
    Path(path).write_text("\n".join(lines) + "\n")


# ------------------------------------------------- Gmsh / Abaqus / Nastran
def _load_msh(path, data):
    text = data.decode("utf-8", "replace")
    version = 2.2
    m = re.search(r"\$MeshFormat\s+([\d.]+)", text)
    if m:
        version = float(m.group(1))
    verts, faces = [], []
    if version >= 4.0:
        node_map = {}
        sec = re.search(r"\$Nodes(.*?)(\$EndNodes)", text, re.S)
        if sec:
            toks = sec.group(1).split()
            # numEntityBlocks numNodes minTag maxTag, then per block:
            # entityDim entityTag parametric numNodes, tags, coords
            it = iter(toks)
            blocks = int(next(it)); next(it); next(it); next(it)
            for _ in range(blocks):
                next(it); next(it); parametric = int(next(it))
                count = int(next(it))
                tags = [int(next(it)) for _ in range(count)]
                for tag in tags:
                    xyz = tuple(float(next(it)) for _ in range(3))
                    if parametric:
                        for _ in range(3):
                            next(it)
                    node_map[tag] = len(verts)
                    verts.append(xyz)
        sec = re.search(r"\$Elements(.*?)(\$EndElements)", text, re.S)
        if sec:
            toks = sec.group(1).split()
            it = iter(toks)
            blocks = int(next(it)); next(it); next(it); next(it)
            widths = {2: 3, 3: 4, 4: 4}  # tri, quad, tet
            for _ in range(blocks):
                next(it); next(it); etype = int(next(it))
                count = int(next(it))
                width = widths.get(etype)
                for _ in range(count):
                    next(it)  # element tag
                    if width is None:
                        raise ValueError(
                            f"Gmsh element type {etype} not native "
                            "(2=tri, 3=quad, 4=tet only)")
                    ids = [node_map[int(next(it))] for _ in range(width)]
                    if etype == 4:
                        a, b, c, d = ids
                        faces += [(a, c, b), (a, b, d), (b, c, d),
                                  (c, a, d)]
                    else:
                        faces.extend(_fan(ids))
    else:
        sec = re.search(r"\$Nodes(.*?)(\$EndNodes)", text, re.S)
        node_map = {}
        if sec:
            rows = [ln.split() for ln in sec.group(1).strip().splitlines()
                    if ln.split()]
            for row in rows[1:]:
                node_map[int(row[0])] = len(verts)
                verts.append(tuple(float(x) for x in row[1:4]))
        sec = re.search(r"\$Elements(.*?)(\$EndElements)", text, re.S)
        if sec:
            rows = [ln.split() for ln in sec.group(1).strip().splitlines()
                    if ln.split()]
            for row in rows[1:]:
                etype, ntags = int(row[1]), int(row[2])
                ids = [node_map[int(x)] for x in row[3 + ntags:]]
                if etype == 2 and len(ids) >= 3:
                    faces.append(tuple(ids[:3]))
                elif etype == 3 and len(ids) >= 4:
                    faces.extend(_fan(ids[:4]))
                elif etype == 4 and len(ids) >= 4:
                    a, b, c, d = ids[:4]
                    faces += [(a, c, b), (a, b, d), (b, c, d), (c, a, d)]
    if not verts:
        raise ValueError(f"no nodes in Gmsh {path}")
    return Model(verts, faces, name=Path(path).stem, format="msh",
                 kind="mesh" if faces else "points",
                 metadata={"msh_version": version})


def _save_msh(model, path):
    out = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes",
           str(len(model.vertices))]
    out += [f"{i + 1} {x:.9g} {y:.9g} {z:.9g}"
            for i, (x, y, z) in enumerate(model.vertices)]
    out += ["$EndNodes", "$Elements", str(len(model.faces))]
    out += [f"{i + 1} 2 2 1 1 {a + 1} {b + 1} {c + 1}"
            for i, (a, b, c) in enumerate(model.faces)]
    out.append("$EndElements")
    Path(path).write_text("\n".join(out) + "\n")


def _load_inp(path, data):
    text = data.decode("utf-8", "replace")
    verts, node_map, faces, skipped = [], {}, [], {}
    mode, etype = None, ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            head = line[1:].split(",")[0].strip().upper()
            mode = head if head in ("NODE", "ELEMENT") else None
            m = re.search(r"TYPE\s*=\s*([A-Za-z0-9]+)", line, re.I)
            etype = m.group(1).upper() if m else ""
            continue
        parts = [p.strip() for p in line.split(",") if p.strip() != ""]
        if mode == "NODE" and len(parts) >= 4:
            node_map[int(float(parts[0]))] = len(verts)
            verts.append(tuple(float(x) for x in parts[1:4]))
        elif mode == "ELEMENT" and len(parts) >= 4:
            ids = [node_map[int(float(x))] for x in parts[1:]
                   if int(float(x)) in node_map]
            if etype.startswith("C3D4") and len(ids) == 4:
                a, b, c, d = ids
                faces += [(a, c, b), (a, b, d), (b, c, d), (c, a, d)]
            elif len(ids) == 3:
                faces.append(tuple(ids))
            elif len(ids) == 4:
                faces.extend(_fan(ids))
            else:
                skipped[etype] = skipped.get(etype, 0) + 1
    if not verts:
        raise ValueError(f"no *NODE entries in Abaqus {path}")
    return Model(verts, faces, name=Path(path).stem, format="inp",
                 kind="mesh" if faces else "points",
                 metadata={"skipped_element_types": skipped})


def _save_inp(model, path):
    out = ["*Heading", model.name or "ashen", "*Node"]
    out += [f"{i + 1}, {x:.9g}, {y:.9g}, {z:.9g}"
            for i, (x, y, z) in enumerate(model.vertices)]
    out.append("*Element, type=S3")
    out += [f"{i + 1}, {a + 1}, {b + 1}, {c + 1}"
            for i, (a, b, c) in enumerate(model.faces)]
    Path(path).write_text("\n".join(out) + "\n")


def _load_bdf(path, data):
    text = data.decode("utf-8", "replace")
    verts, node_map, faces = [], {}, []
    pending = []
    for raw in text.splitlines():
        line = raw.split("$")[0].rstrip()
        if not line.strip():
            continue
        if "," in line:
            fields = [f.strip() for f in line.split(",")]
        else:  # fixed 8-char fields (small-field format)
            fields = [line[i:i + 8].strip()
                      for i in range(0, min(len(line), 80), 8)]
        card = fields[0].upper().rstrip("*")
        if card == "GRID" and len(fields) >= 6:
            # GRID, ID, CP, X1, X2, X3
            node_map[int(float(fields[1]))] = len(verts)
            verts.append(tuple(float(fields[i]) for i in (3, 4, 5)))
        elif card in ("CTRIA3", "CQUAD4"):
            pending.append((card, fields))
    for card, fields in pending:
        # CTRIA3, EID, PID, G1, G2, G3 ; CQUAD4 adds G4
        ids = [node_map[int(float(fields[i]))]
               for i in range(3, 6 if card == "CTRIA3" else 7)
               if i < len(fields) and fields[i]]
        if len(ids) >= 3:
            faces.extend(_fan(ids))
    if not verts:
        raise ValueError(f"no GRID cards in Nastran {path}")
    return Model(verts, faces, name=Path(path).stem, format="bdf",
                 kind="mesh" if faces else "points")


def _save_bdf(model, path):
    out = ["$ Ashen Nastran export", "BEGIN BULK"]
    out += [f"GRID,{i + 1},,{x:.9g},{y:.9g},{z:.9g}"
            for i, (x, y, z) in enumerate(model.vertices)]
    out += [f"CTRIA3,{i + 1},1,{a + 1},{b + 1},{c + 1}"
            for i, (a, b, c) in enumerate(model.faces)]
    out.append("ENDDATA")
    Path(path).write_text("\n".join(out) + "\n")


# ------------------------------------------------------- SMF / Medit / Irr
def _load_smf(path, data):
    verts, faces, norms = [], [], []
    for line in data.decode("utf-8", "replace").splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0] == "v" and len(parts) >= 4:
            verts.append(tuple(float(x) for x in parts[1:4]))
        elif parts[0] == "vn" and len(parts) >= 4:
            norms.append(tuple(float(x) for x in parts[1:4]))
        elif parts[0] == "f" and len(parts) >= 4:
            faces.extend(_fan([int(x) - 1 for x in parts[1:]]))
    if not verts:
        raise ValueError(f"no vertices in SMF {path}")
    return Model(verts, faces,
                 norms if len(norms) == len(verts) else [], [],
                 name=Path(path).stem, format="smf")


def _save_smf(model, path):
    out = [f"# {model.name or 'ashen'}"]
    out += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in model.vertices]
    if len(model.normals) == len(model.vertices):
        out += [f"vn {a:.9g} {b:.9g} {c:.9g}"
                for a, b, c in model.normals]
    out += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in model.faces]
    Path(path).write_text("\n".join(out) + "\n")


def _load_mesh_medit(path, data):
    text = data.decode("utf-8", "replace")
    verts, faces = [], []
    section, remaining = None, 0
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        head = parts[0].lower()
        if head in ("vertices", "triangles", "quadrilaterals",
                    "tetrahedra", "edges"):
            section, remaining = head, None
            continue
        if head in ("end", "dimension", "meshversionformatted"):
            section = None
            continue
        if section and remaining is None:
            remaining = int(float(parts[0]))
            continue
        if section == "vertices" and remaining:
            verts.append(tuple(float(x) for x in parts[:3]))
            remaining -= 1
        elif section in ("triangles", "quadrilaterals", "tetrahedra") \
                and remaining:
            width = {"triangles": 3, "quadrilaterals": 4,
                     "tetrahedra": 4}[section]
            ids = [int(x) - 1 for x in parts[:width]]
            if section == "tetrahedra":
                a, b, c, d = ids
                faces += [(a, c, b), (a, b, d), (b, c, d), (c, a, d)]
            else:
                faces.extend(_fan(ids))
            remaining -= 1
    if not verts:
        raise ValueError(f"no Vertices in Medit mesh {path}")
    return Model(verts, faces, name=Path(path).stem, format="mesh",
                 kind="mesh" if faces else "points")


def _save_mesh_medit(model, path):
    out = ["MeshVersionFormatted", "1", "Dimension", "3", "Vertices",
           str(len(model.vertices))]
    out += [f"{x:.9g} {y:.9g} {z:.9g} 0" for x, y, z in model.vertices]
    out += ["Triangles", str(len(model.faces))]
    out += [f"{a + 1} {b + 1} {c + 1} 0" for a, b, c in model.faces]
    out.append("End")
    Path(path).write_text("\n".join(out) + "\n")


def _load_irrmesh(path, data):
    root = _xml_root(data, "Irrlicht mesh")
    parts = []
    for buf in _desc(root, "buffer"):
        v_el = _kid(buf, "vertices")
        i_el = _kid(buf, "indices")
        if v_el is None or i_el is None:
            continue
        vtype = v_el.get("type", "standard")
        width = {"standard": 8, "2tcoords": 10, "tangents": 14}.get(
            vtype, 8)
        flat = [float(x) for x in (v_el.text or "").split()]
        verts, norms, uvs = [], [], []
        for i in range(0, len(flat) - width + 1, width):
            rec = flat[i:i + width]
            verts.append(tuple(rec[0:3]))
            norms.append(tuple(rec[3:6]))
            uvs.append(tuple(rec[6:8]))
        idx = [int(x) for x in (i_el.text or "").split()]
        faces = [(idx[i], idx[i + 1], idx[i + 2])
                 for i in range(0, len(idx) - 2, 3)]
        parts.append((Model(verts, faces, norms, uvs,
                            format="irrmesh"), None))
    if not parts:
        raise ValueError(f"no buffers in Irrlicht mesh {path}")
    return _merged_model(parts, path, "irrmesh")


def _save_irrmesh(model, path):
    norms = (model.normals if len(model.normals) == len(model.vertices)
             else model.computed_normals())
    uvs = (model.uvs if len(model.uvs) == len(model.vertices)
           else [(0.0, 0.0)] * len(model.vertices))
    recs = " ".join(
        f"{x:.9g} {y:.9g} {z:.9g} {a:.9g} {b:.9g} {c:.9g} "
        f"{u:.9g} {v:.9g}"
        for (x, y, z), (a, b, c), (u, v)
        in zip(model.vertices, norms, uvs))
    idx = " ".join(str(i) for face in model.faces for i in face)
    Path(path).write_text(
        '<?xml version="1.0"?>\n<mesh><buffer><material type="solid"/>'
        f'<vertices type="standard">{recs}</vertices>'
        f"<indices>{idx}</indices></buffer></mesh>\n")


# ---------------------------------------------------------- DirectX .x
def _load_x(path, data):
    text = data.decode("utf-8", "replace")
    if not text.startswith("xof "):
        raise ValueError(f"not a DirectX .x file: {path}")
    if " txt " not in text[:16] and "txt" not in text[:16]:
        raise FormatUnavailable(
            "binary/compressed DirectX .x is not native; re-export as "
            "text .x (xof 0303txt) or convert to glTF/OBJ")
    verts, faces, norms, uvs = [], [], [], []

    def block(name, start=0):
        m = re.search(r"\b" + name + r"\b[^{]*\{", text[start:])
        if not m:
            return None
        at = start + m.end()
        depth = 1
        i = at
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        return text[at:i - 1]

    def numbers(body):
        return [float(x) for x in re.findall(
            r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", body or "")]

    mesh = block("Mesh")
    if mesh is None:
        raise ValueError(f"no Mesh template in DirectX .x {path}")
    # strip nested templates so their numbers do not pollute the mesh
    outer = re.sub(r"\b\w+\s*(?:\w+\s*)?\{[^{}]*\}", "", mesh)
    nums = numbers(outer)
    if not nums:
        raise ValueError(f"empty Mesh in DirectX .x {path}")
    n = int(nums[0])
    flat = nums[1:1 + n * 3]
    verts = [tuple(flat[i:i + 3]) for i in range(0, len(flat) - 2, 3)]
    rest = nums[1 + n * 3:]
    if rest:
        nf = int(rest[0])
        at = 1
        for _ in range(nf):
            if at >= len(rest):
                break
            k = int(rest[at])
            cell = [int(v) for v in rest[at + 1:at + 1 + k]]
            at += 1 + k
            if len(cell) >= 3:
                faces.extend(_fan(cell))
    for name, width, sink in (("MeshNormals", 3, norms),
                              ("MeshTextureCoords", 2, uvs)):
        body = block(name)
        if body:
            vals = numbers(body)
            if vals:
                count = int(vals[0])
                flat = vals[1:1 + count * width]
                sink += [tuple(flat[i:i + width])
                         for i in range(0, len(flat) - width + 1, width)]
    return Model(verts, faces,
                 norms if len(norms) == len(verts) else [],
                 uvs if len(uvs) == len(verts) else [],
                 name=Path(path).stem, format="x")


def _save_x(model, path):
    norms = (model.normals if len(model.normals) == len(model.vertices)
             else model.computed_normals())
    uvs = (model.uvs if len(model.uvs) == len(model.vertices)
           else [(0.0, 0.0)] * len(model.vertices))
    out = ["xof 0303txt 0032", "Mesh {",
           f" {len(model.vertices)};",
           ";,\n".join(f" {x:.9g};{y:.9g};{z:.9g}"
                       for x, y, z in model.vertices) + ";;",
           f" {len(model.faces)};",
           ";,\n".join(f" 3;{a},{b},{c}" for a, b, c in model.faces) + ";;",
           " MeshNormals {", f"  {len(norms)};",
           ";,\n".join(f"  {a:.9g};{b:.9g};{c:.9g}"
                       for a, b, c in norms) + ";;",
           f"  {len(model.faces)};",
           ";,\n".join(f"  3;{a},{b},{c}" for a, b, c in model.faces)
           + ";;", " }",
           " MeshTextureCoords {", f"  {len(uvs)};",
           ";,\n".join(f"  {u:.9g};{v:.9g}" for u, v in uvs) + ";;",
           " }", "}"]
    Path(path).write_text("\n".join(out) + "\n")


# ------------------------------------------------------------- LightWave
def _load_lwo(path, data):
    if data[:4] != b"FORM" or data[8:12] not in (b"LWO2", b"LWOB"):
        raise ValueError(f"not a LightWave object (FORM LWO2/LWOB): {path}")
    lwo2 = data[8:12] == b"LWO2"
    verts, faces, uvs = [], [], []
    layers, surfaces = 0, []
    pos = 12
    layer_base = 0
    pending_uv = {}
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        pos += 8 + size + (size & 1)
        if cid == b"LAYR":
            layers += 1
            layer_base = len(verts)
        elif cid == b"PNTS":
            flat = struct.unpack(">" + "f" * (len(body) // 4),
                                 body[:len(body) // 4 * 4])
            verts += [tuple(flat[i:i + 3])
                      for i in range(0, len(flat) - 2, 3)]
        elif cid == b"POLS" and body[:4] == b"FACE":
            at = 4
            while at + 2 <= len(body):
                count = struct.unpack(">H", body[at:at + 2])[0] & 0x03FF
                at += 2
                ids = []
                for _ in range(count):
                    if at >= len(body):
                        break
                    if body[at] == 0xFF:  # VX: 4-byte index
                        ids.append(struct.unpack(
                            ">I", body[at:at + 4])[0] & 0x00FFFFFF)
                        at += 4
                    else:
                        ids.append(struct.unpack(
                            ">H", body[at:at + 2])[0])
                        at += 2
                if len(ids) >= 3:
                    faces.extend(_fan([layer_base + i for i in ids]))
        elif cid == b"VMAP" and body[:4] == b"TXUV":
            at = 4
            dim = struct.unpack(">H", body[at:at + 2])[0]
            at += 2
            end = body.find(b"\x00", at)
            at = end + 1 + ((end - at + 1) & 1)
            while at < len(body):
                if body[at] == 0xFF:
                    idx = struct.unpack(">I", body[at:at + 4])[0] \
                        & 0x00FFFFFF
                    at += 4
                else:
                    idx = struct.unpack(">H", body[at:at + 2])[0]
                    at += 2
                vals = struct.unpack(">" + "f" * dim,
                                     body[at:at + 4 * dim])
                at += 4 * dim
                if dim >= 2:
                    pending_uv[layer_base + idx] = (vals[0], vals[1])
        elif cid == b"SURF":
            end = body.find(b"\x00")
            surfaces.append(body[:end].decode("latin-1"))
    if pending_uv and len(pending_uv) == len(verts):
        uvs = [pending_uv[i] for i in range(len(verts))]
    if not verts:
        raise ValueError(f"no PNTS points in LightWave {path}")
    return Model(verts, faces, [], uvs, name=Path(path).stem,
                 format="lwo", kind="mesh" if faces else "points",
                 metadata={"layers": layers, "surfaces": surfaces,
                           "lwo2": lwo2})


def _save_lwo(model, path):
    def chunk(cid, body):
        return cid + struct.pack(">I", len(body)) + body + \
            (b"\x00" if len(body) & 1 else b"")

    def vx(i):
        return struct.pack(">I", i | 0xFF000000) if i >= 0xFF00 \
            else struct.pack(">H", i)

    pnts = b"".join(struct.pack(">3f", *v) for v in model.vertices)
    pols = b"FACE" + b"".join(
        struct.pack(">H", 3) + vx(a) + vx(b) + vx(c)
        for a, b, c in model.faces)
    layr = struct.pack(">HH3f", 0, 0, 0.0, 0.0, 0.0) + b"Layer\x00\x00"
    body = b"LWO2" + chunk(b"LAYR", layr) + chunk(b"PNTS", pnts)
    if model.faces:
        body += chunk(b"POLS", pols)
    if len(model.uvs) == len(model.vertices) and model.vertices:
        name = b"UV\x00\x00"
        vmap = b"TXUV" + struct.pack(">H", 2) + name + b"".join(
            vx(i) + struct.pack(">2f", *uv)
            for i, uv in enumerate(model.uvs))
        body += chunk(b"VMAP", vmap)
    Path(path).write_bytes(b"FORM" + struct.pack(">I", len(body)) + body)


# --------------------------------------------------------- Quake MD2/MD3
def _load_md2(path, data):
    if len(data) < 68 or data[:4] != b"IDP2":
        raise ValueError(f"not a Quake II MD2: {path}")
    (version, skin_w, skin_h, frame_size, n_skins, n_verts, n_st,
     n_tris, _glcmds, n_frames, ofs_skins, ofs_st, ofs_tris, _ofs_frames,
     _ofs_gl, _ofs_end) = struct.unpack("<16i", data[4:68])
    if version != 8:
        raise ValueError(f"MD2 version {version}, expected 8")
    uvs_st = []
    for i in range(n_st):
        s, t = struct.unpack_from("<2h", data, ofs_st + i * 4)
        uvs_st.append((s / skin_w if skin_w else 0.0,
                       t / skin_h if skin_h else 0.0))
    tris, st_idx = [], []
    for i in range(n_tris):
        v = struct.unpack_from("<3H3H", data, ofs_tris + i * 12)
        tris.append(tuple(v[:3]))
        st_idx.append(tuple(v[3:]))
    skins = [data[ofs_skins + i * 64:ofs_skins + i * 64 + 64]
             .split(b"\x00")[0].decode("latin-1") for i in range(n_skins)]
    # Expand corners: MD2 UVs are per-corner, Model UVs are per-vertex.
    verts, uvs, faces = [], [], []
    corner = {}
    frame_verts = []
    for f in range(n_frames):
        base = _ofs_frames + f * frame_size
        scale = struct.unpack_from("<3f", data, base)
        trans = struct.unpack_from("<3f", data, base + 12)
        name = data[base + 24:base + 40].split(b"\x00")[0].decode("latin-1")
        pts = []
        for i in range(n_verts):
            bx, by, bz, _ni = data[base + 40 + i * 4:base + 44 + i * 4]
            pts.append((bx * scale[0] + trans[0],
                        by * scale[1] + trans[1],
                        bz * scale[2] + trans[2]))
        frame_verts.append((name, pts))
    if not frame_verts:
        raise ValueError(f"no frames in MD2 {path}")
    first = frame_verts[0][1]
    for tri, st in zip(tris, st_idx):
        face = []
        for vi, si in zip(tri, st):
            key = (vi, si)
            if key not in corner:
                corner[key] = len(verts)
                verts.append(first[vi])
                uvs.append(uvs_st[si] if si < len(uvs_st) else (0, 0))
            face.append(corner[key])
        faces.append(tuple(face))
    morphs = []
    for name, pts in frame_verts[1:]:
        deltas = []
        for (vi, _si) in sorted(corner, key=lambda k: corner[k]):
            deltas.append(tuple(pts[vi][a] - first[vi][a]
                                for a in range(3)))
        morphs.append({"name": name, "positions": deltas, "normals": []})
    return Model(verts, faces, [], uvs, name=Path(path).stem,
                 format="md2", morph_targets=morphs,
                 metadata={"skins": skins, "frames": n_frames,
                           "frame_names": [n for n, _ in frame_verts],
                           "note": "frame 0 is the mesh; later frames "
                                   "are morph_targets (deltas)"})


def _save_md2(model, path):
    verts = model.vertices
    if len(verts) > 65535 or len(model.faces) > 65535:
        raise ValueError("MD2 holds at most 65535 verts/tris")
    uvs = (model.uvs if len(model.uvs) == len(verts)
           else [(0.0, 0.0)] * len(verts))
    skin_w = skin_h = 256
    frames = [(model.name or "frame0", verts)] + [
        (mt.get("name", f"frame{i + 1}"),
         [tuple(v[a] + d[a] for a in range(3))
          for v, d in zip(verts, mt["positions"])])
        for i, mt in enumerate(model.morph_targets)
        if len(mt.get("positions", [])) == len(verts)]
    frame_size = 40 + len(verts) * 4
    header_size = 68
    ofs_skins = header_size
    ofs_st = ofs_skins
    ofs_tris = ofs_st + len(verts) * 4
    ofs_frames = ofs_tris + len(model.faces) * 12
    ofs_end = ofs_frames + len(frames) * frame_size
    out = bytearray()
    out += b"IDP2" + struct.pack(
        "<16i", 8, skin_w, skin_h, frame_size, 0, len(verts), len(verts),
        len(model.faces), 0, len(frames), ofs_skins, ofs_st, ofs_tris,
        ofs_frames, ofs_end, ofs_end)
    for u, v in uvs:
        out += struct.pack("<2h", round(u * skin_w), round(v * skin_h))
    for a, b, c in model.faces:
        out += struct.pack("<3H3H", a, b, c, a, b, c)
    for name, pts in frames:
        lo = [min(p[a] for p in pts) for a in range(3)] if pts else [0] * 3
        hi = [max(p[a] for p in pts) for a in range(3)] if pts else [0] * 3
        scale = [(hi[a] - lo[a]) / 255.0 or 1.0 for a in range(3)]
        out += struct.pack("<3f3f", *scale, *lo)
        out += name.encode("latin-1", "replace")[:15].ljust(16, b"\x00")
        for p in pts:
            out += bytes([max(0, min(255, round((p[a] - lo[a])
                                                / scale[a])))
                          for a in range(3)] + [0])
    Path(path).write_bytes(bytes(out))


def _load_md3(path, data):
    if len(data) < 108 or data[:4] != b"IDP3":
        raise ValueError(f"not a Quake III MD3: {path}")
    (_ver, _name, _flags, n_frames, _tags, n_surfaces, _skins,
     ofs_frames, _ofs_tags, ofs_surfaces, _ofs_end) = struct.unpack_from(
        "<i64s6i3i", data, 4)
    frame_names = []
    for i in range(n_frames):
        at = ofs_frames + i * 56
        frame_names.append(data[at + 40:at + 56].split(b"\x00")[0]
                           .decode("latin-1"))
    parts, at = [], ofs_surfaces
    for _ in range(n_surfaces):
        if data[at:at + 4] != b"IDP3":
            raise ValueError(f"bad MD3 surface magic at {at} in {path}")
        (s_name, _sflags, s_frames, _shaders, s_verts, s_tris,
         ofs_tris, _ofs_shaders, ofs_st, ofs_xyzn, ofs_end) = \
            struct.unpack_from("<64s10i", data, at + 4)
        uvs = [struct.unpack_from("<2f", data, at + ofs_st + i * 8)
               for i in range(s_verts)]
        verts = []
        for i in range(s_verts):
            x, y, z, _n = struct.unpack_from("<3hH", data,
                                             at + ofs_xyzn + i * 8)
            verts.append((x / 64.0, y / 64.0, z / 64.0))
        faces = [struct.unpack_from("<3i", data, at + ofs_tris + i * 12)
                 for i in range(s_tris)]
        parts.append((Model(verts, faces, [], uvs, format="md3",
                            name=s_name.split(b"\x00")[0]
                            .decode("latin-1")), None))
        at += ofs_end
    if not parts:
        raise ValueError(f"no surfaces in MD3 {path}")
    model = _merged_model(parts, path, "md3",
                          {"frames": n_frames,
                           "frame_names": frame_names,
                           "surfaces": len(parts),
                           "note": "frame 0 geometry; tags/shaders "
                                   "counted, not modelled"})
    return model


def _save_md3(model, path):
    verts, faces = model.vertices, model.faces
    uvs = (model.uvs if len(model.uvs) == len(verts)
           else [(0.0, 0.0)] * len(verts))
    name = (model.name or "model").encode("latin-1", "replace")[:63]
    # surface: header 108, tris, shaders(0), st, xyzn
    s_ofs_tris = 108
    s_ofs_shaders = s_ofs_tris + len(faces) * 12
    s_ofs_st = s_ofs_shaders
    s_ofs_xyzn = s_ofs_st + len(verts) * 8
    s_ofs_end = s_ofs_xyzn + len(verts) * 8
    # MD3 surface header is 108 bytes: ident, name[64], then 10 ints
    # (flags, numFrames, numShaders, numVerts, numTriangles,
    #  ofsTriangles, ofsShaders, ofsSt, ofsXyzn, ofsEnd).
    surface = bytearray()
    surface += b"IDP3" + name.ljust(64, b"\x00")
    surface += struct.pack("<10i", 0, 1, 0, len(verts), len(faces),
                           s_ofs_tris, s_ofs_shaders, s_ofs_st,
                           s_ofs_xyzn, s_ofs_end)
    for a, b, c in faces:
        surface += struct.pack("<3i", a, b, c)
    for u, v in uvs:
        surface += struct.pack("<2f", u, v)
    for x, y, z in verts:
        surface += struct.pack(
            "<3hH", max(-32768, min(32767, round(x * 64))),
            max(-32768, min(32767, round(y * 64))),
            max(-32768, min(32767, round(z * 64))), 0)
    ofs_frames = 108
    ofs_tags = ofs_frames + 56
    ofs_surfaces = ofs_tags
    out = bytearray()
    out += b"IDP3" + struct.pack("<i", 15) + name.ljust(64, b"\x00")
    out += struct.pack("<6i", 0, 1, 0, 1, 0, ofs_frames)
    out += struct.pack("<3i", ofs_tags, ofs_surfaces,
                       ofs_surfaces + len(surface))
    # frame: bounds(6f) localOrigin(3f) radius(f) name[16] = 56
    lo = [min((v[a] for v in verts), default=0) for a in range(3)]
    hi = [max((v[a] for v in verts), default=0) for a in range(3)]
    out += struct.pack("<10f", *lo, *hi, 0, 0, 0,
                       max(hi[a] - lo[a] for a in range(3)) / 2 or 1.0)
    out += b"frame0".ljust(16, b"\x00")
    out += surface
    Path(path).write_bytes(bytes(out))


# ------------------------------------------------------------ Valve SMD
def _load_smd(path, data):
    text = data.decode("utf-8", "replace")
    section = None
    bones, verts, faces, norms, uvs = {}, [], [], [], []
    joint_idx, joint_w, materials, face_mats = [], [], [], []
    corner = {}
    tri = []
    time_now = 0
    skeleton = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line in ("nodes", "skeleton", "triangles", "vertexanimation",
                    "end"):
            section = None if line == "end" else line
            continue
        if section == "nodes":
            m = re.match(r'(\d+)\s+"([^"]*)"\s+(-?\d+)', line)
            if m:
                bones[int(m.group(1))] = {"name": m.group(2),
                                          "parent": int(m.group(3))}
        elif section == "skeleton":
            if line.startswith("time"):
                time_now = int(line.split()[1])
            else:
                p = line.split()
                if len(p) >= 7:
                    skeleton.setdefault(time_now, {})[int(p[0])] = \
                        [float(x) for x in p[1:7]]
        elif section == "triangles":
            if not tri and not re.match(r"^-?\d+\s", line):
                mat_name = line.strip('"')
                if mat_name not in [m["name"] for m in materials]:
                    materials.append({"name": mat_name,
                                      "base_color": [1, 1, 1, 1],
                                      "metallic": 0.0, "roughness": 1.0})
                tri_mat = next(i for i, m in enumerate(materials)
                               if m["name"] == mat_name)
                tri = [tri_mat]
                continue
            p = line.split()
            if len(p) < 9:
                continue
            bone = int(p[0])
            pos = tuple(float(x) for x in p[1:4])
            norm = tuple(float(x) for x in p[4:7])
            uv = tuple(float(x) for x in p[7:9])
            links = [(bone, 1.0)]
            if len(p) >= 10:
                n_links = int(p[9])
                links = [(int(p[10 + 2 * i]), float(p[11 + 2 * i]))
                         for i in range(n_links)
                         if 11 + 2 * i < len(p)] or links
            key = (pos, norm, uv, tuple(links))
            if key not in corner:
                corner[key] = len(verts)
                verts.append(pos); norms.append(norm); uvs.append(uv)
                total = sum(w for _b, w in links) or 1.0
                top = sorted(links, key=lambda kv: -kv[1])[:4]
                joint_idx.append(tuple([b for b, _w in top]
                                       + [0] * (4 - len(top))))
                joint_w.append(tuple([w / total for _b, w in top]
                                     + [0.0] * (4 - len(top))))
            tri.append(corner[key])
            if len(tri) == 4:
                faces.append(tuple(tri[1:]))
                face_mats.append(tri[0])
                tri = []
    if not faces:
        raise ValueError(f"no triangles in SMD {path}")
    joints = [bones[i]["name"] for i in sorted(bones)]
    return Model(verts, faces, norms, uvs, name=Path(path).stem,
                 format="smd", joint_indices=joint_idx,
                 joint_weights=joint_w, materials=materials,
                 face_materials=face_mats,
                 skins=[{"joints": joints,
                         "joint_nodes": [bones[i]["parent"]
                                         for i in sorted(bones)],
                         "skeleton": None,
                         "inverse_bind_matrices": []}] if joints else [],
                 metadata={"bones": len(bones),
                           "skeleton_frames": len(skeleton)})


def _save_smd(model, path):
    norms = (model.normals if len(model.normals) == len(model.vertices)
             else model.computed_normals())
    uvs = (model.uvs if len(model.uvs) == len(model.vertices)
           else [(0.0, 0.0)] * len(model.vertices))
    joints = []
    if model.skins:
        joints = list(model.skins[0].get("joints") or [])
    if not joints:
        joints = ["root"]
    out = ["version 1", "nodes"]
    out += [f'{i} "{name}" -1' for i, name in enumerate(joints)]
    out += ["end", "skeleton", "time 0"]
    out += [f"{i} 0 0 0 0 0 0" for i in range(len(joints))]
    out += ["end", "triangles"]
    for fi, face in enumerate(model.faces):
        mi = (model.face_materials[fi]
              if fi < len(model.face_materials) else None)
        mat = (model.materials[mi]["name"]
               if mi is not None and mi < len(model.materials)
               else "material")
        out.append(str(mat))
        for idx in face:
            x, y, z = model.vertices[idx]
            a, b, c = norms[idx]
            u, v = uvs[idx]
            if idx < len(model.joint_indices):
                links = [(j, w) for j, w in zip(
                    model.joint_indices[idx], model.joint_weights[idx])
                    if w > 0] or [(0, 1.0)]
            else:
                links = [(0, 1.0)]
            link_text = " ".join(f"{j} {w:.6g}" for j, w in links)
            out.append(f"{links[0][0]} {x:.9g} {y:.9g} {z:.9g} "
                       f"{a:.9g} {b:.9g} {c:.9g} {u:.9g} {v:.9g} "
                       f"{len(links)} {link_text}")
    out.append("end")
    Path(path).write_text("\n".join(out) + "\n")


# ------------------------------------------------------------- Maya .ma
def _load_ma(path, data):
    text = data.decode("utf-8", "replace")
    verts, faces = [], []
    # setAttr ".vt[0:7]" -type "float3" x y z ... ;
    for m in re.finditer(r'setAttr\s+"\.vt(?:\[\d+:\d+\])?"[^;]*?;'
                         r'|setAttr\s+"[^"]*\.vt(?:\[\d+:\d+\])?"[^;]*?;',
                         text, re.S):
        nums = [float(x) for x in re.findall(
            r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?",
            m.group(0).split('"float3"')[-1])]
        verts = [tuple(nums[i:i + 3])
                 for i in range(0, len(nums) - 2, 3)]
    for m in re.finditer(r'"polyFaces"\s+([^;]*);', text, re.S):
        toks = m.group(1).split()
        i = 0
        while i < len(toks):
            if toks[i] == "f" and i + 1 < len(toks):
                k = int(toks[i + 1])
                ids = [int(toks[i + 2 + j]) for j in range(k)]
                faces.extend(_fan(ids))
                i += 2 + k
            elif toks[i] in ("h", "mc", "mu", "mh"):
                # hole/uv records: skip their counts conservatively
                if i + 1 < len(toks) and toks[i + 1].lstrip("-").isdigit():
                    i += 2 + int(toks[i + 1])
                else:
                    i += 1
            else:
                i += 1
    if not verts or not faces:
        raise ValueError(f"no mesh .vt/.fc data in Maya ASCII {path} "
                         "(subset: poly mesh vertices + faces; UVs/"
                         "normals/materials not read)")
    return Model(verts, faces, name=Path(path).stem, format="ma",
                 metadata={"note": "Maya ASCII poly subset: .vt/.fc only"})


def _save_ma(model, path):
    name = re.sub(r"[^A-Za-z0-9_]", "_", model.name or "model")
    vt = " ".join(f"{x:.9g} {y:.9g} {z:.9g}"
                  for x, y, z in model.vertices)
    fc = " ".join(f"f 3 {a} {b} {c}" for a, b, c in model.faces)
    Path(path).write_text(
        "//Maya ASCII 2024 scene\n"
        f'createNode transform -n "{name}";\n'
        f'createNode mesh -n "{name}Shape" -p "{name}";\n'
        f'\tsetAttr ".vt[0:{len(model.vertices) - 1}]" '
        f'-type "float3" {vt};\n'
        f'\tsetAttr ".fc[0:{len(model.faces) - 1}]" '
        f'-type "polyFaces" {fc};\n')


# ------------------------------------------------------------------ PMD
def _load_pmd(path, data):
    if len(data) < 283 or data[:3] != b"Pmd":
        raise ValueError(f"not an MMD PMD file: {path}")
    name = data[11:31].split(b"\x00")[0].decode("shift_jis", "replace")
    at = 283
    n_verts = struct.unpack_from("<I", data, at)[0]; at += 4
    verts, norms, uvs, joint_idx, joint_w = [], [], [], [], []
    for _ in range(n_verts):
        x, y, z, a, b, c, u, v, b0, b1, w, _edge = struct.unpack_from(
            "<3f3f2f2HBb", data, at)
        at += 38
        verts.append((x, y, z)); norms.append((a, b, c)); uvs.append((u, v))
        joint_idx.append((b0, b1, 0, 0))
        joint_w.append((w / 100.0, 1.0 - w / 100.0, 0.0, 0.0))
    n_idx = struct.unpack_from("<I", data, at)[0]; at += 4
    idx = struct.unpack_from("<" + "H" * n_idx, data, at)
    at += 2 * n_idx
    faces = [(idx[i], idx[i + 1], idx[i + 2])
             for i in range(0, n_idx - 2, 3)]
    materials, face_mats = [], []
    if at + 4 <= len(data):
        n_mat = struct.unpack_from("<I", data, at)[0]; at += 4
        face_at = 0
        for mi in range(n_mat):
            if at + 70 > len(data):
                break
            r, g, b, alpha = struct.unpack_from("<4f", data, at)
            count = struct.unpack_from("<I", data, at + 64)[0]
            tex = data[at + 48:at + 68].split(b"\x00")[0] \
                .decode("shift_jis", "replace")
            materials.append({"name": tex or f"material{mi}",
                              "base_color": [r, g, b, alpha],
                              "metallic": 0.0, "roughness": 1.0})
            for _ in range(count // 3):
                if face_at < len(faces):
                    face_mats.append(mi)
                    face_at += 1
            at += 70
    return Model(verts, faces, norms, uvs, name=name or Path(path).stem,
                 format="pmd", joint_indices=joint_idx,
                 joint_weights=joint_w, materials=materials,
                 face_materials=face_mats,
                 metadata={"note": "PMD geometry/skin/materials; bones/"
                                   "morphs/IK counted by format, not read"})


def _save_pmd(model, path):
    if len(model.vertices) > 65535:
        raise ValueError("PMD holds at most 65535 vertices")
    norms = (model.normals if len(model.normals) == len(model.vertices)
             else model.computed_normals())
    uvs = (model.uvs if len(model.uvs) == len(model.vertices)
           else [(0.0, 0.0)] * len(model.vertices))
    out = bytearray()
    out += b"Pmd" + struct.pack("<f", 1.0)
    out += (model.name or "model").encode("shift_jis", "replace")[:19] \
        .ljust(20, b"\x00")
    out += b"Ashen PMD export".ljust(256, b"\x00")
    out += struct.pack("<I", len(model.vertices))
    for i, (x, y, z) in enumerate(model.vertices):
        b0, b1, w = 0, 0, 100
        if i < len(model.joint_indices):
            b0 = model.joint_indices[i][0]
            b1 = model.joint_indices[i][1] \
                if len(model.joint_indices[i]) > 1 else b0
            w = round(100 * model.joint_weights[i][0])
        out += struct.pack("<3f3f2f2HBb", x, y, z, *norms[i], *uvs[i],
                           b0, b1, w, 0)
    out += struct.pack("<I", len(model.faces) * 3)
    for face in model.faces:
        out += struct.pack("<3H", *face)
    mats = model.materials or [{"name": "", "base_color": [1, 1, 1, 1]}]
    out += struct.pack("<I", len(mats))
    for mi, mat in enumerate(mats):
        rgba = (list(mat.get("base_color", [1, 1, 1, 1])) + [1])[:4]
        count = sum(1 for i in range(len(model.faces))
                    if (model.face_materials[i]
                        if i < len(model.face_materials) else 0) == mi) * 3
        out += struct.pack("<4f", *rgba)
        out += struct.pack("<f3f3f", 5.0, 0, 0, 0, 0, 0, 0)
        out += struct.pack("<2B", 0, 0)
        out += struct.pack("<I", count)
        out += str(mat.get("name", "")).encode("shift_jis", "replace")[:19] \
            .ljust(20, b"\x00")
    # bone count 0, IK count 0 (minimal valid tail for our reader)
    out += struct.pack("<HH", 0, 0)
    Path(path).write_bytes(bytes(out))


# ------------------------------------------------- URDF / LWS references
def _load_urdf(path, data):
    root = _xml_root(data, "URDF")
    parts, missing = [], []
    for visual in _desc(root, "visual") + _desc(root, "collision"):
        geom = _kid(visual, "geometry")
        if geom is None:
            continue
        origin = _kid(visual, "origin")
        xyz = [float(x) for x in (origin.get("xyz", "0 0 0").split()
                                  if origin is not None else [])] or [0, 0, 0]
        rpy = [float(x) for x in (origin.get("rpy", "0 0 0").split()
                                  if origin is not None else [])] or [0, 0, 0]
        mesh_el = _kid(geom, "mesh")
        if mesh_el is not None:
            filename = mesh_el.get("filename", "")
            scale = [float(x) for x in
                     mesh_el.get("scale", "1 1 1").split()]
            if len(scale) == 1:
                scale = scale * 3
            rel = re.sub(r"^package://[^/]+/", "", filename)
            target = Path(path).parent / rel
            if not target.is_file():
                target = Path(path).parent / Path(rel).name
            if not target.is_file():
                missing.append(filename)
                continue
            sub = load_model(target)
            parts.append((sub, _rpy_matrix(xyz, rpy, tuple(scale))))
            continue
        # primitive geometry: box/cylinder/sphere as real triangulated mesh
        prim = None
        box = _kid(geom, "box")
        cyl = _kid(geom, "cylinder")
        sph = _kid(geom, "sphere")
        if box is not None:
            sx, sy, sz = [float(x) / 2 for x in
                          box.get("size", "1 1 1").split()]
            v = [(x, y, z) for z in (-sz, sz) for y in (-sy, sy)
                 for x in (-sx, sx)]
            # reorder to a standard cube corner set
            v = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz),
                 (-sx, sy, -sz), (-sx, -sy, sz), (sx, -sy, sz),
                 (sx, sy, sz), (-sx, sy, sz)]
            f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5),
                 (0, 5, 4), (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3),
                 (1, 2, 6), (1, 6, 5)]
            prim = Model(v, f, format="urdf")
        elif cyl is not None or sph is not None:
            if cyl is not None:
                radius = float(cyl.get("radius", 0.5))
                length = float(cyl.get("length", 1.0))
                seg, rings = 24, [(-length / 2, radius),
                                  (length / 2, radius)]
            else:
                radius = float(sph.get("radius", 0.5))
                seg = 24
                rings = [(radius * math.cos(math.pi * i / 12),
                          radius * math.sin(math.pi * i / 12))
                         for i in range(13)]
            v, f = [], []
            for z, r in rings:
                for i in range(seg):
                    ang = 2 * math.pi * i / seg
                    v.append((r * math.cos(ang), r * math.sin(ang), z))
            for ring in range(len(rings) - 1):
                for i in range(seg):
                    a = ring * seg + i
                    b = ring * seg + (i + 1) % seg
                    f += [(a, b, b + seg), (a, b + seg, a + seg)]
            prim = Model(v, f, format="urdf")
        if prim is not None:
            parts.append((prim, _rpy_matrix(xyz, rpy)))
    if not parts:
        raise ValueError(f"no resolvable geometry in URDF {path}; "
                         f"missing mesh files: {missing}")
    return _merged_model(parts, path, "urdf",
                         {"robot": root.get("name", ""),
                          "missing_meshes": missing,
                          "note": "visual+collision geometry merged; "
                                  "joints/dynamics not modelled"})


def _save_urdf(model, path):
    p = Path(path)
    mesh_name = p.stem + ".obj"
    save_model(model, p.parent / mesh_name)
    name = _esc(model.name or p.stem)
    p.write_text(
        '<?xml version="1.0"?>\n'
        f'<robot name="{name}"><link name="base_link"><visual>'
        f'<geometry><mesh filename="{_esc(mesh_name)}"/></geometry>'
        "</visual></link></robot>\n")


def _load_lws(path, data):
    text = data.decode("utf-8", "replace")
    parts, missing = [], []
    for m in re.finditer(r"LoadObjectLayer\s+\d+\s+(\S+)|LoadObject\s+(\S+)",
                         text):
        rel = (m.group(1) or m.group(2)).strip('"')
        target = Path(path).parent / rel
        if not target.is_file():
            target = Path(path).parent / Path(rel).name
        if target.is_file():
            parts.append((load_model(target), None))
        else:
            missing.append(rel)
    if not parts:
        raise ValueError(f"no resolvable LoadObject in LightWave scene "
                         f"{path}; missing: {missing}")
    return _merged_model(parts, path, "lws",
                         {"missing_objects": missing,
                          "note": "object geometry merged at identity; "
                                  "scene animation/channels not modelled"})


# ------------------------------------------------------------ point clouds
def _points_model(verts, path, fmt, colors=None, norms=None, meta=None):
    n = len(verts)
    return Model(verts, [],
                 norms if norms and len(norms) == n else [], [],
                 name=Path(path).stem, format=fmt, kind="points",
                 metadata=meta or {},
                 colors=colors if colors and len(colors) == n else [])


def _load_xyz(path, data):
    verts, colors = [], []
    for line in data.decode("utf-8", "replace").splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 3:
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue
        verts.append(tuple(vals[:3]))
        if len(vals) >= 6:
            rgb = vals[3:6]
            if max(rgb) > 1.0:
                rgb = [c / 255.0 for c in rgb]
            colors.append(tuple(rgb) + (1.0,))
    if not verts:
        raise ValueError(f"no points in XYZ {path}")
    return _points_model(verts, path, "xyz", colors)


def _save_xyz(model, path):
    lines = []
    for i, (x, y, z) in enumerate(model.vertices):
        line = f"{x:.9g} {y:.9g} {z:.9g}"
        if i < len(model.colors):
            line += " " + " ".join(f"{c:.6g}"
                                   for c in model.colors[i][:3])
        lines.append(line)
    Path(path).write_text("\n".join(lines) + "\n")


def _load_pts(path, data):
    lines = [ln for ln in data.decode("utf-8", "replace").splitlines()
             if ln.strip()]
    verts, colors = [], []
    start = 0
    if lines and len(lines[0].split()) == 1:
        try:
            int(lines[0].split()[0])
            start = 1
        except ValueError:
            pass
    for line in lines[start:]:
        parts = line.replace(",", " ").split()
        if len(parts) < 3:
            continue
        vals = [float(x) for x in parts]
        verts.append(tuple(vals[:3]))
        if len(vals) >= 7:  # x y z intensity r g b
            colors.append(tuple(c / 255.0 if c > 1 else c
                                for c in vals[4:7]) + (1.0,))
    if not verts:
        raise ValueError(f"no points in PTS {path}")
    return _points_model(verts, path, "pts", colors)


def _save_pts(model, path):
    lines = [str(len(model.vertices))]
    for i, (x, y, z) in enumerate(model.vertices):
        rgb = model.colors[i][:3] if i < len(model.colors) else (1, 1, 1)
        lines.append(f"{x:.9g} {y:.9g} {z:.9g} 0 "
                     + " ".join(str(round(c * 255)) for c in rgb))
    Path(path).write_text("\n".join(lines) + "\n")


def _load_pcd(path, data):
    header = {}
    offset = 0
    for line in data.split(b"\n"):
        offset += len(line) + 1
        text = line.decode("latin-1").strip()
        if not text or text.startswith("#"):
            continue
        key, _, rest = text.partition(" ")
        header[key.upper()] = rest.strip()
        if key.upper() == "DATA":
            break
    fields = header.get("FIELDS", "x y z").split()
    sizes = [int(x) for x in header.get("SIZE", "4 4 4").split()]
    types = header.get("TYPE", "F F F").split()
    counts = [int(x) for x in header.get("COUNT", "1 1 1").split()]
    n = int(header.get("POINTS", header.get("WIDTH", "0")))
    mode = header.get("DATA", "ascii").lower()
    if mode == "binary_compressed":
        raise FormatUnavailable(
            "PCD binary_compressed (LZF) is not native; convert to "
            "ascii/binary PCD or PLY with PCL")
    fmt_chars = {"F": {4: "f", 8: "d"}, "I": {1: "b", 2: "h", 4: "i",
                                              8: "q"},
                 "U": {1: "B", 2: "H", 4: "I", 8: "Q"}}
    record = []
    for f, size, typ, count in zip(fields, sizes, types, counts):
        record.append((f, fmt_chars[typ.upper()][size], count, size))
    verts, colors, norms = [], [], []
    if mode == "binary":
        stride = sum(size * count for _f, _c, count, size in record)
        for i in range(n):
            at = offset + i * stride
            row = {}
            for f, ch, count, size in record:
                vals = struct.unpack_from("<" + ch * count, data, at)
                at += size * count
                row[f] = vals[0] if count == 1 else vals
            verts.append((row.get("x", 0), row.get("y", 0),
                          row.get("z", 0)))
            if "rgb" in row or "rgba" in row:
                packed = row.get("rgb", row.get("rgba"))
                bits = struct.unpack("<I", struct.pack("<f", packed))[0] \
                    if isinstance(packed, float) else int(packed)
                colors.append((((bits >> 16) & 255) / 255.0,
                               ((bits >> 8) & 255) / 255.0,
                               (bits & 255) / 255.0, 1.0))
            if "normal_x" in row:
                norms.append((row["normal_x"], row["normal_y"],
                              row["normal_z"]))
    else:
        rows = data[offset:].decode("utf-8", "replace").splitlines()
        for line in rows[:n] if n else rows:
            parts = line.split()
            if len(parts) < 3:
                continue
            row = {}
            at = 0
            for f, _ch, count, _size in record:
                vals = [float(x) for x in parts[at:at + count]]
                at += count
                row[f] = vals[0] if count == 1 else vals
            verts.append((row.get("x", 0), row.get("y", 0),
                          row.get("z", 0)))
            if "normal_x" in row:
                norms.append((row["normal_x"], row["normal_y"],
                              row["normal_z"]))
    if not verts:
        raise ValueError(f"no points in PCD {path}")
    return _points_model(verts, path, "pcd", colors, norms,
                         {"fields": fields, "data": mode})


def _save_pcd(model, path):
    has_color = len(model.colors) == len(model.vertices) \
        and bool(model.vertices)
    fields = "x y z rgb" if has_color else "x y z"
    n = len(model.vertices)
    head = (f"# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
            f"FIELDS {fields}\nSIZE {'4 ' * len(fields.split())}\n"
            f"TYPE {'F ' * len(fields.split())}\n"
            f"COUNT {'1 ' * len(fields.split())}\nWIDTH {n}\nHEIGHT 1\n"
            f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA ascii\n")
    lines = []
    for i, (x, y, z) in enumerate(model.vertices):
        line = f"{x:.9g} {y:.9g} {z:.9g}"
        if has_color:
            r, g, b = [round(c * 255) for c in model.colors[i][:3]]
            packed = struct.unpack("<f", struct.pack(
                "<I", (r << 16) | (g << 8) | b))[0]
            line += f" {packed:.9g}"
        lines.append(line)
    Path(path).write_text(head + "\n".join(lines) + "\n")


def _load_las(path, data):
    if len(data) < 227 or data[:4] != b"LASF":
        raise ValueError(f"not a LAS file: {path}")
    major, minor = data[24], data[25]
    header_size = struct.unpack_from("<H", data, 94)[0]
    offset = struct.unpack_from("<I", data, 96)[0]
    point_format = data[104] & 0x3F
    record_len = struct.unpack_from("<H", data, 105)[0]
    if major == 1 and minor >= 4:
        n = struct.unpack_from("<Q", data, 247)[0] \
            if len(data) >= 255 else 0
    else:
        n = struct.unpack_from("<I", data, 107)[0]
    scales = struct.unpack_from("<3d", data, 131)
    offsets = struct.unpack_from("<3d", data, 155)
    rgb_at = {2: 20, 3: 28, 5: 28, 7: 30, 8: 30, 10: 30}.get(point_format)
    verts, colors = [], []
    for i in range(n):
        at = offset + i * record_len
        if at + 12 > len(data):
            break
        xi, yi, zi = struct.unpack_from("<3i", data, at)
        verts.append((xi * scales[0] + offsets[0],
                      yi * scales[1] + offsets[1],
                      zi * scales[2] + offsets[2]))
        if rgb_at is not None and at + rgb_at + 6 <= len(data):
            r, g, b = struct.unpack_from("<3H", data, at + rgb_at)
            colors.append((r / 65535.0, g / 65535.0, b / 65535.0, 1.0))
    if not verts:
        raise ValueError(f"no points in LAS {path}")
    return _points_model(verts, path, "las", colors,
                         meta={"las_version": f"{major}.{minor}",
                               "point_format": point_format,
                               "header_size": header_size})


def _save_las(model, path):
    has_color = len(model.colors) == len(model.vertices) \
        and bool(model.vertices)
    point_format = 2 if has_color else 0
    record_len = 26 if has_color else 20
    scale = 0.001
    lo = [min((v[a] for v in model.vertices), default=0.0)
          for a in range(3)]
    hi = [max((v[a] for v in model.vertices), default=0.0)
          for a in range(3)]
    header = bytearray(227)
    header[0:4] = b"LASF"
    header[24], header[25] = 1, 2
    header[26:58] = b"Ashen".ljust(32, b"\x00")
    header[58:90] = b"ashen_easy formats".ljust(32, b"\x00")
    struct.pack_into("<HH", header, 90, 1, 2026)
    struct.pack_into("<H", header, 94, 227)
    struct.pack_into("<I", header, 96, 227)
    struct.pack_into("<I", header, 100, 0)
    header[104] = point_format
    struct.pack_into("<H", header, 105, record_len)
    struct.pack_into("<I", header, 107, len(model.vertices))
    struct.pack_into("<15I", header, 111, len(model.vertices),
                     *([0] * 14))
    struct.pack_into("<3d", header, 131, scale, scale, scale)
    struct.pack_into("<3d", header, 155, *lo)
    struct.pack_into("<6d", header, 179, hi[0], lo[0], hi[1], lo[1],
                     hi[2], lo[2])
    out = bytearray(header)
    for i, v in enumerate(model.vertices):
        out += struct.pack("<3iHBBbBH", *[
            round((v[a] - lo[a]) / scale) for a in range(3)],
            0, 0, 0, 0, 0, 0)[:20]
        if has_color:
            out += struct.pack("<3H", *[round(c * 65535)
                                        for c in model.colors[i][:3]])
    Path(path).write_bytes(bytes(out))


def _load_trc(path, data):
    lines = data.decode("utf-8", "replace").splitlines()
    markers, frames = [], []
    seen_header = False
    for line in lines:
        parts = line.split("\t") if "\t" in line else line.split()
        if parts and parts[0] == "Frame#":
            markers = [p for p in parts[2:] if p]
            seen_header = True
        elif seen_header and parts and parts[0].isdigit() \
                and len(parts) >= 5:
            vals = [float(x) for x in parts[2:]]
            frames.append([tuple(vals[i:i + 3])
                           for i in range(0, len(vals) - 2, 3)])
    if not frames:
        raise ValueError(f"no marker frames in TRC {path}")
    return _points_model(frames[0], path, "trc",
                         meta={"markers": markers,
                               "frames": len(frames),
                               "note": "frame 0 points; later frames "
                                       "counted, not modelled"})


def _save_trc(model, path):
    names = [f"M{i + 1}" for i in range(len(model.vertices))]
    out = ["PathFileType\t4\t(X/Y/Z)\t" + (model.name or "ashen"),
           "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\t"
           "OrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
           f"60\t60\t1\t{len(names)}\tm\t60\t1\t1",
           "Frame#\tTime\t" + "\t".join(names),
           "\t\t" + "\t".join(f"X{i + 1}\tY{i + 1}\tZ{i + 1}"
                              for i in range(len(names))),
           "1\t0.0\t" + "\t".join(f"{c:.9g}" for v in model.vertices
                                  for c in v)]
    Path(path).write_text("\n".join(out) + "\n")


# ------------------------------------------------- registry + easy API
_POINT_KEYS = {"xyz", "pts", "pcd", "las", "trc"}


def _register(key, name, exts, imp, exp, status, loader=None, saver=None,
              lib="", hint="", notes=""):
    FORMATS[key] = _fi(name, exts, imp, exp, status, lib, hint, notes)
    for ext in exts:
        _EXT_TO_KEY[ext] = key
    if loader is not None:
        _LOADERS[key] = loader
    if saver is not None:
        _SAVERS[key] = saver


def _register_breadth_formats():
    if "3mf" in FORMATS:
        return
    # aliases onto existing native loaders
    _EXT_TO_KEY["vrm"] = "glb"       # VRM is binary glTF + extension
    _EXT_TO_KEY["noff"] = "off"
    _EXT_TO_KEY["stoff"] = "off"
    _EXT_TO_KEY["coff"] = "off"
    native = [
        ("3mf", "3D Manufacturing Format", ["3mf"], _load_3mf, _save_3mf,
         "OPC zip, mesh objects, components, build-item transforms, "
         "basematerials + per-triangle material; slices/textures not read"),
        ("amf", "Additive Manufacturing File", ["amf"], _load_amf,
         _save_amf, "XML (plain or zipped) objects/volumes/material "
         "colours; curved triangles/constellations not read"),
        ("wrl", "VRML97 / X3D classic", ["wrl", "vrml", "x3dv"],
         _load_wrl, _save_wrl,
         "IndexedFaceSet/TriangleSet, DEF/USE, nested Transform "
         "translation/rotation/scale, normals/UVs; primitives, "
         "extrusions, PROTOs and scripts are not native"),
        ("dxf", "AutoCAD DXF (mesh)", ["dxf"], _load_dxf, _save_dxf,
         "ASCII 3DFACE + POLYLINE polyface mesh import, 3DFACE export; "
         "curves/solids/blocks/materials not native"),
        ("vtk", "VTK legacy", ["vtk"], _load_vtk, _save_vtk,
         "POLYDATA + UNSTRUCTURED_GRID (tri/quad/tet), ASCII + binary "
         "(big-endian payloads), point normals/colours; other datasets "
         "and field data not native"),
        ("msh", "Gmsh MSH", ["msh"], _load_msh, _save_msh,
         "MSH 2.x + 4.x ASCII nodes, tri/quad/tet elements; binary MSH "
         "and higher-order elements not native"),
        ("inp", "Abaqus input", ["inp"], _load_inp, _save_inp,
         "*NODE + *ELEMENT tri/quad/C3D4-tet; other element types "
         "counted in metadata, steps/materials not read"),
        ("bdf", "Nastran bulk data", ["bdf", "nas"], _load_bdf,
         _save_bdf, "GRID + CTRIA3/CQUAD4, free and 8-char fixed field; "
         "loads/constraints/materials not read"),
        ("smf", "Simple Mesh Format", ["smf"], _load_smf, _save_smf,
         "v/vn/f"),
        ("mesh", "Medit mesh", ["mesh"], _load_mesh_medit,
         _save_mesh_medit, "Vertices/Triangles/Quadrilaterals/"
         "Tetrahedra (tet -> surface faces)"),
        ("irrmesh", "Irrlicht mesh", ["irrmesh", "irr"], _load_irrmesh,
         _save_irrmesh, "XML buffers: standard/2tcoords/tangents "
         "vertices + indices; materials not read"),
        ("x", "DirectX X", ["x"], _load_x, _save_x,
         "text (xof txt) Mesh + MeshNormals + MeshTextureCoords; "
         "binary/compressed .x and skinning templates not native"),
        ("lwo", "LightWave object", ["lwo"], _load_lwo, _save_lwo,
         "LWO2/LWOB PNTS/POLS FACE/VMAP TXUV, layers merged; surfaces "
         "listed in metadata, subdivision/weight maps not read"),
        ("md2", "Quake II model", ["md2"], _load_md2, _save_md2,
         "skins listed, per-corner UVs expanded, frame 0 mesh + later "
         "frames as morph targets; 8-bit frame quantisation is inherent"),
        ("md3", "Quake III model", ["md3"], _load_md3, _save_md3,
         "surfaces merged, UVs, frame names; tags/shaders counted, "
         "later frames not modelled; 1/64-unit quantisation inherent"),
        ("smd", "Valve SMD", ["smd"], _load_smd, _save_smd,
         "nodes/skeleton counted, triangles with material, normals, "
         "UVs and multi-link skin weights"),
        ("ma", "Maya ASCII", ["ma"], _load_ma, _save_ma,
         "poly mesh .vt/.fc subset only; UVs/normals/materials/"
         "animation not read, .mb binary is external"),
        ("pmd", "MMD PMD", ["pmd"], _load_pmd, _save_pmd,
         "geometry/normals/UVs/2-bone skin/materials; bones/morphs/IK "
         "not read; PMX is external"),
        ("urdf", "URDF robot description", ["urdf"], _load_urdf,
         _save_urdf, "visual+collision mesh files resolved beside the "
         ".urdf (package:// stripped), origin xyz/rpy/scale, box/"
         "cylinder/sphere primitives triangulated; joints/dynamics "
         "not modelled; export writes a sibling .obj"),
        ("lws", "LightWave scene", ["lws"], _load_lws, None,
         "LoadObject/LoadObjectLayer geometry merged at identity; "
         "scene animation/channels not modelled, no writer"),
        ("xyz", "XYZ point cloud", ["xyz"], _load_xyz, _save_xyz,
         "x y z [r g b], kind='points'"),
        ("pts", "PTS point cloud", ["pts"], _load_pts, _save_pts,
         "count header, x y z intensity r g b, kind='points'"),
        ("pcd", "PCL point cloud", ["pcd"], _load_pcd, _save_pcd,
         "ascii + binary fields x/y/z/rgb/normal_*; "
         "binary_compressed (LZF) not native"),
        ("las", "LAS point cloud", ["las"], _load_las, _save_las,
         "LAS 1.2/1.4 scaled xyz + RGB point formats; LAZ compression "
         "and waveforms not native"),
        ("trc", "TRC motion capture", ["trc"], _load_trc, _save_trc,
         "marker frame 0 as points; later frames counted in metadata"),
    ]
    for key, name, exts, loader, saver, notes in native:
        _register(key, name, exts, True, saver is not None,
                  "native-basic", loader, saver, notes=notes)
    # Honest external catalogue: known formats with no native reader/
    # writer here. can_import=False means nothing in this module reads
    # it even with the hint installed -- convert in the named tool.
    external = [
        ("step", "STEP CAD", ["step", "stp"], "pythonocc-core / cascadio",
         "pip install cascadio (STEP->GLB) or pythonocc-core; or export "
         "glTF/OBJ/STL from the CAD tool",
         "B-rep CAD: no native tessellation here"),
        ("iges", "IGES CAD", ["iges", "igs"], "pythonocc-core",
         "export STEP/glTF/STL from the CAD tool",
         "B-rep/surface CAD: no native tessellation here"),
        ("sat", "ACIS SAT", ["sat"], "ACIS kernel",
         "export STEP/glTF/STL from the CAD tool", "proprietary B-rep"),
        ("xt", "Parasolid", ["x_t", "x_b"], "Parasolid kernel",
         "export STEP/glTF/STL from the CAD tool", "proprietary B-rep"),
        ("3dm", "Rhino 3DM", ["3dm"], "rhino3dm",
         "pip install rhino3dm, or export glTF/OBJ from Rhino",
         "OpenNURBS B-rep/mesh: no native reader here"),
        ("skp", "SketchUp", ["skp"], "SketchUp SDK",
         "export glTF/OBJ/DAE from SketchUp", "proprietary format"),
        ("max", "3ds Max scene", ["max"], "3ds Max",
         "export FBX/glTF from 3ds Max", "proprietary scene format"),
        ("mb", "Maya binary", ["mb"], "Maya",
         "save as Maya ASCII (.ma, native subset) or export FBX/glTF",
         "proprietary binary; .ma subset is native"),
        ("c4d", "Cinema 4D scene", ["c4d"], "Cinema 4D",
         "export FBX/glTF/OBJ from Cinema 4D", "proprietary scene"),
        ("hip", "Houdini scene", ["hip", "hipnc"], "Houdini",
         "export Alembic/USD/FBX from Houdini", "proprietary scene"),
        ("zpr", "ZBrush project", ["zpr", "ztl"], "ZBrush",
         "export OBJ/glTF from ZBrush", "proprietary sculpt format"),
        ("pmx", "MMD PMX", ["pmx"], "MMD tools",
         "convert PMX->PMD (native) or glTF with an MMD tool",
         "variable-width indices/bones/morphs: no native reader here"),
        ("e57", "E57 point cloud", ["e57"], "pye57",
         "pip install pye57, or convert to LAS/PLY/PCD",
         "ASTM E57 scans: no native reader here"),
        ("laz", "LAZ point cloud", ["laz"], "laspy + lazrs",
         "pip install laspy[lazrs], or decompress to LAS (native)",
         "compressed LAS: no native decompressor here"),
        ("x3db", "X3D binary", ["x3db"], "X3D tooling",
         "convert to .x3d (native) or .wrl (native)",
         "Fast Infoset encoding: no native reader here"),
        ("nvdb", "NanoVDB", ["nvdb"], "NanoVDB/OpenVDB",
         "convert to .vdb (see vdb_io.py) with OpenVDB tools",
         "GPU volume format: no native reader here"),
    ]
    for key, name, exts, lib, hint, notes in external:
        _register(key, name, exts, False, False, "external",
                  lib=lib, hint=hint, notes=notes)


_register_breadth_formats()


def format_matrix() -> dict:
    """One-glance capability table: {ext: {name,status,import,export}}."""
    return {ext: {"name": f.name, "status": f.status,
                  "import": f.can_import, "export": f.can_export,
                  "notes": f.notes}
            for f in FORMATS.values() for ext in f.extensions}


def validate_model(model: Model) -> dict:
    """Structural check an agent can trust: index range, NaN/Inf,
    degenerate faces, channel lengths, duplicate vertices."""
    issues = []
    n = len(model.vertices)
    for i, v in enumerate(model.vertices):
        if len(v) != 3 or not all(math.isfinite(float(c)) for c in v):
            issues.append(f"vertex {i} not finite xyz: {v!r}")
            break
    bad_index = [f for f in model.faces
                 if len(f) != 3 or any(not 0 <= j < n for j in f)]
    if bad_index:
        issues.append(f"{len(bad_index)} faces with out-of-range indices")
    degenerate = 0
    for a, b, c in model.faces:
        if a == b or b == c or a == c:
            degenerate += 1
            continue
        if all(0 <= j < n for j in (a, b, c)):
            pa, pb, pc = model.vertices[a], model.vertices[b], \
                model.vertices[c]
            u = [pb[i] - pa[i] for i in range(3)]
            v = [pc[i] - pa[i] for i in range(3)]
            cross = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                     u[0] * v[1] - u[1] * v[0])
            if sum(x * x for x in cross) == 0.0:
                degenerate += 1
    for channel in ("normals", "uvs", "colors", "joint_indices",
                    "joint_weights"):
        vals = getattr(model, channel)
        if vals and len(vals) != n:
            issues.append(f"{channel} has {len(vals)} entries for "
                          f"{n} vertices")
    if model.face_materials and \
            len(model.face_materials) != len(model.faces):
        issues.append(f"face_materials has {len(model.face_materials)} "
                      f"entries for {len(model.faces)} faces")
    seen = {}
    duplicates = 0
    for v in model.vertices:
        key = tuple(v)
        duplicates += key in seen
        seen[key] = True
    return {"ok": not issues, "issues": issues, "vertices": n,
            "faces": len(model.faces), "degenerate_faces": degenerate,
            "duplicate_vertices": duplicates, "kind": model.kind,
            "bounds": model.bounds()}


def weld_vertices(model: Model, tolerance: float = 0.0) -> Model:
    """Merge duplicate vertices (exact, or within ``tolerance`` grid),
    remapping faces and every per-vertex channel. Returns a new Model;
    degenerate faces created by welding are dropped and counted in
    metadata['welded']."""
    index, verts, remap = {}, [], []
    for v in model.vertices:
        if tolerance > 0:
            key = tuple(round(c / tolerance) for c in v)
        else:
            key = tuple(v)
        if key not in index:
            index[key] = len(verts)
            verts.append(tuple(v))
        remap.append(index[key])
    keep = [remap.index(i) for i in range(len(verts))]
    faces, dropped = [], 0
    for a, b, c in model.faces:
        face = (remap[a], remap[b], remap[c])
        if len(set(face)) < 3:
            dropped += 1
        else:
            faces.append(face)
    out = Model(verts, faces, name=model.name, format=model.format,
                kind=model.kind, metadata=dict(model.metadata),
                materials=list(model.materials),
                face_materials=list(model.face_materials)
                if len(model.face_materials) == len(model.faces) else [])
    if len(model.face_materials) == len(model.faces) and dropped:
        kept = [i for i, (a, b, c) in enumerate(model.faces)
                if len({remap[a], remap[b], remap[c]}) == 3]
        out.face_materials = [model.face_materials[i] for i in kept]
    for channel in ("normals", "uvs", "colors", "joint_indices",
                    "joint_weights"):
        vals = getattr(model, channel)
        if len(vals) == len(model.vertices):
            setattr(out, channel, [vals[i] for i in keep])
    out.metadata["welded"] = {"before": len(model.vertices),
                              "after": len(verts),
                              "dropped_faces": dropped}
    return out


def inspect_model(path) -> dict:
    """Load and summarise in one call (counts, bounds, channels,
    materials, validation) -- the cheap 'what is this file?' answer."""
    model = load_model(path)
    return {"path": str(path), "format": model.format,
            "name": model.name, "kind": model.kind,
            "vertices": model.vertex_count, "faces": model.face_count,
            "bounds": model.bounds(),
            "normals": len(model.normals), "uvs": len(model.uvs),
            "colors": len(model.colors),
            "materials": [m.get("name") for m in model.materials],
            "skins": len(model.skins),
            "animations": len(model.animations),
            "morph_targets": len(model.morph_targets),
            "metadata": model.metadata,
            "validation": validate_model(model)}


def convert_model(source, dest, **options) -> dict:
    """load + save + measured fidelity report in one call."""
    model = load_model(source)
    save_model(model, dest, **options)
    back = load_model(dest)
    return {"source": str(source), "dest": str(dest),
            "from_format": model.format, "to_format": back.format,
            "fidelity": fidelity_report(model, back)}


def load_model_bytes(data: bytes, extension: str) -> Model:
    """Load from memory (agents/pipelines). Sibling files (OBJ .mtl,
    glTF external buffers, URDF meshes) cannot resolve from bytes --
    use load_model(path) for those."""
    import tempfile
    ext = extension.lower().lstrip(".")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / f"model.{ext}"
        p.write_bytes(data)
        return load_model(p)


def save_model_bytes(model: Model, extension: str, **options) -> bytes:
    """Serialise to memory. Formats that write siblings (OBJ .mtl,
    URDF .obj) return only the main file's bytes."""
    import tempfile
    ext = extension.lower().lstrip(".")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / f"model.{ext}"
        save_model(model, p, **options)
        return p.read_bytes()


def self_test() -> dict:
    """Proof: round-trip a cube + point cloud through every breadth
    format, check external catalogue honesty, bytes/convert/validate/
    weld APIs. Returns counts; raises on any failure."""
    import tempfile
    cube_v = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
              (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    cube_f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5),
              (0, 5, 4), (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3),
              (1, 2, 6), (1, 6, 5)]
    cube = Model(list(cube_v), list(cube_f), name="cube")
    cube.normals = cube.computed_normals()
    cube.uvs = [(i / 7, (7 - i) / 7) for i in range(8)]
    cube.materials = [{"name": "red", "base_color": [1, 0, 0, 1],
                       "metallic": 0.0, "roughness": 0.5},
                      {"name": "blue", "base_color": [0, 0, 1, 1],
                       "metallic": 0.0, "roughness": 0.5}]
    cube.face_materials = [i % 2 for i in range(12)]
    mesh_exts = ["3mf", "amf", "wrl", "dxf", "vtk", "msh", "inp", "bdf",
                 "smf", "mesh", "irrmesh", "x", "lwo", "md2", "md3",
                 "smd", "ma", "pmd", "urdf"]
    point_exts = ["xyz", "pts", "pcd", "las", "trc"]
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for ext in mesh_exts:
            p = Path(tmp) / f"cube.{ext}"
            save_model(cube, p)
            back = load_model(p)
            lo, hi = back.bounds()
            tol = 0.02 if ext in ("md2", "md3", "las") else 1e-4
            assert back.face_count == 12, (ext, back.face_count)
            assert all(abs(a) < tol for a in lo), (ext, lo)
            assert all(abs(a - 1) < tol for a in hi), (ext, hi)
            results[ext] = {"vertices": back.vertex_count,
                            "faces": back.face_count,
                            "materials": len(back.materials)}
        # LWS import-only: scene referencing the cube.lwo just written
        scene = Path(tmp) / "scene.lws"
        scene.write_text("LWSC\nLoadObjectLayer 1 cube.lwo\n")
        assert load_model(scene).face_count == 12
        results["lws"] = {"faces": 12}
        points = Model([(0, 0, 0), (1, 2, 3), (-1, 0.5, 2)], [],
                       name="cloud", kind="points",
                       colors=[(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)])
        for ext in point_exts:
            p = Path(tmp) / f"cloud.{ext}"
            save_model(points, p)
            back = load_model(p)
            assert back.kind == "points" and back.vertex_count == 3, \
                (ext, back.kind, back.vertex_count)
            assert abs(back.vertices[1][1] - 2) < 0.01, (ext, back.vertices)
            results[ext] = {"points": back.vertex_count}
        # gzip + zip wrappers
        gz = Path(tmp) / "cube.obj.gz"
        save_model(cube, gz)
        assert load_model(gz).face_count == 12
        results["obj.gz"] = {"faces": 12}
        # bytes + convert + inspect + validate + weld
        assert load_model_bytes(save_model_bytes(cube, "3mf"),
                                "3mf").face_count == 12
        conv = convert_model(Path(tmp) / "cube.3mf",
                             Path(tmp) / "cube_out.glb")
        assert conv["fidelity"]["faces_after"] == 12
        info = inspect_model(Path(tmp) / "cube.wrl")
        assert info["validation"]["ok"], info
        welded = weld_vertices(load_model(Path(tmp) / "cube.smd"))
        assert welded.vertex_count == 8, welded.vertex_count

        # foreign-style fixtures (hand-written, not our writer's output)
        wrl = Path(tmp) / "foreign.wrl"
        wrl.write_text("#VRML V2.0 utf8\nTransform { translation 10 0 0 "
                       "children [ Shape { geometry IndexedFaceSet { "
                       "coord Coordinate { point [0 0 0, 1 0 0, 0 1 0] } "
                       "coordIndex [0, 1, 2, -1] } } ] }\n")
        m = load_model(wrl)
        assert m.face_count == 1 and m.bounds()[0][0] == 10, m.bounds()
        dxf = Path(tmp) / "foreign.dxf"
        dxf.write_text("0\nSECTION\n2\nENTITIES\n0\nPOLYLINE\n70\n64\n"
                       "0\nVERTEX\n70\n64\n10\n0\n20\n0\n30\n0\n"
                       "0\nVERTEX\n70\n64\n10\n1\n20\n0\n30\n0\n"
                       "0\nVERTEX\n70\n64\n10\n0\n20\n1\n30\n0\n"
                       "0\nVERTEX\n70\n128\n71\n1\n72\n2\n73\n3\n"
                       "0\nSEQEND\n0\nENDSEC\n0\nEOF\n")
        assert load_model(dxf).face_count == 1
        msh4 = Path(tmp) / "foreign.msh"
        msh4.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
                        "$Nodes\n1 3 1 3\n2 1 0 3\n1\n2\n3\n"
                        "0 0 0\n1 0 0\n0 1 0\n$EndNodes\n"
                        "$Elements\n1 1 1 1\n2 1 2 1\n1 1 2 3\n"
                        "$EndElements\n")
        assert load_model(msh4).face_count == 1
        vtkb = Path(tmp) / "foreign.vtk"
        vtkb.write_bytes(
            b"# vtk DataFile Version 3.0\ntri\nBINARY\n"
            b"DATASET POLYDATA\nPOINTS 3 float\n"
            + struct.pack(">9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
            + b"\nPOLYGONS 1 4\n" + struct.pack(">4i", 3, 0, 1, 2))
        assert load_model(vtkb).face_count == 1
        bdf_fixed = Path(tmp) / "foreign.bdf"
        def card(*fields):
            return "".join(str(f).ljust(8) if i == 0
                           else str(f).rjust(8)
                           for i, f in enumerate(fields)) + "\n"
        bdf_fixed.write_text(
            card("GRID", 1, "", "0.", "0.", "0.")
            + card("GRID", 2, "", "1.", "0.", "0.")
            + card("GRID", 3, "", "0.", "1.", "0.")
            + card("CTRIA3", 1, 1, 1, 2, 3))
        assert load_model(bdf_fixed).face_count == 1, \
            load_model(bdf_fixed).vertices
        results["foreign_fixtures"] = {"wrl_transform": 1,
                                       "dxf_polyface": 1, "gmsh4": 1,
                                       "vtk_binary": 1, "bdf_fixed": 1}
        # external catalogue: honest refusal, with hint
        for ext in ("step", "skp", "pmx", "e57", "laz"):
            p = Path(tmp) / f"x.{ext}"
            p.write_bytes(b"not a real file")
            try:
                load_model(p)
                raise AssertionError(f"{ext} should refuse")
            except FormatUnavailable as e:
                assert format_info(ext).install_hint in str(e) or \
                    "export" in str(e) or "convert" in str(e) \
                    or "pip install" in str(e), (ext, e)
            results[ext] = {"external": True}
    native = [f for f in supported_formats() if f.status != "external"]
    external = [f for f in supported_formats() if f.status == "external"]
    return {"ok": True, "roundtrips": results,
            "native_import": sum(f.can_import for f in native),
            "native_export": sum(f.can_export for f in native),
            "external_catalogued": len(external),
            "extensions": len(format_matrix())}
