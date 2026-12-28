"""Native FBX subset for Ashen — binary + ASCII, stdlib only.

Honest scope (no Autodesk SDK, no assimp/Blender in this environment, so
interop with them is *unverified*; our own round-trip is fully tested):

* Reader: FBX binary 7.x node tree (32-bit offsets < 7500, 64-bit
  >= 7500; typed properties incl. zlib-compressed arrays) and FBX ASCII
  (``Node: props { children }`` grammar).  Extracts Geometry meshes
  (Vertices / PolygonVertexIndex with the ``~index`` polygon terminator),
  LayerElementNormal / LayerElementUV / LayerElementMaterial in
  ByPolygonVertex / ByVertice / ByPolygon / AllSame mapping with Direct
  or IndexToDirect reference, Model hierarchy transforms from
  Connections + Properties70 Lcl Translation/Rotation(XYZ euler
  degrees)/Scaling, skin Deformer/Cluster weights (top-4, normalised),
  Material diffuse colour, and AnimationStack/CurveNode/Curve channels
  for Lcl Translation/Rotation/Scaling (FBX time = 1/46186158000 s).
  Cameras/lights/other node types are counted in metadata, not faked.
* Writer: FBX 7400 binary (default) or ASCII from the same node tree:
  geometry, normals, UVs, one Model (plus joint LimbNodes + Skin
  clusters when skinning is present), materials, animation curves.
  Blend shapes, constraints, NURBS, textures-as-files and FBX 6.x are
  NOT written; animation import covers the three Lcl paths only.

    from ashen_easy.fbx_io import read_fbx, write_fbx
    scene = read_fbx("hero.fbx")      # dict: vertices/faces/normals/uvs/
                                      # joint_*/skins/animations/materials
    write_fbx(scene_dict, "out.fbx")  # or ascii=True
"""
from __future__ import annotations

import math
import re
import struct
import zlib
from pathlib import Path

__all__ = ["FbxError", "read_fbx", "write_fbx", "parse_fbx_tree",
           "FBX_TIME_PER_SECOND"]

FBX_TIME_PER_SECOND = 46186158000
_MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"


class FbxError(ValueError):
    pass


# ------------------------------------------------------------------ tree
class Node:
    __slots__ = ("name", "props", "children")

    def __init__(self, name, props=None, children=None):
        self.name = name
        self.props = list(props or [])
        self.children = list(children or [])

    def child(self, name):
        return next((c for c in self.children if c.name == name), None)

    def find_all(self, name):
        return [c for c in self.children if c.name == name]

    def __repr__(self):
        return f"Node({self.name!r}, {self.props!r}, {len(self.children)} ch)"


# ------------------------------------------------------------- binary in
_SCALAR = {"Y": ("<h", 2), "C": ("<B", 1), "I": ("<i", 4), "F": ("<f", 4),
           "D": ("<d", 8), "L": ("<q", 8)}
_ARRAY = {"f": ("f", 4), "d": ("d", 8), "l": ("q", 8), "i": ("i", 4),
          "b": ("B", 1)}


def _read_binary(data):
    if not data.startswith(_MAGIC):
        raise FbxError("not FBX binary (bad magic)")
    version = struct.unpack_from("<I", data, len(_MAGIC))[0]
    wide = version >= 7500
    isz = 8 if wide else 4
    ifmt = "<Q" if wide else "<I"
    sentinel = 25 if wide else 13

    def read_prop(off):
        t = chr(data[off]); off += 1
        if t in _SCALAR:
            fmt, size = _SCALAR[t]
            v = struct.unpack_from(fmt, data, off)[0]
            return (bool(v) if t == "C" else v), off + size
        if t in _ARRAY:
            count, encoding, clen = struct.unpack_from("<III", data, off)
            off += 12
            raw = data[off:off + clen]; off += clen
            if encoding == 1:
                raw = zlib.decompress(raw)
            elif encoding != 0:
                raise FbxError(f"unknown FBX array encoding {encoding}")
            fmt, size = _ARRAY[t]
            vals = list(struct.unpack(f"<{count}{fmt}", raw[:count * size]))
            return vals, off
        if t in ("S", "R"):
            n = struct.unpack_from("<I", data, off)[0]; off += 4
            raw = data[off:off + n]; off += n
            return (raw.decode("utf-8", "replace") if t == "S" else raw), off
        raise FbxError(f"unknown FBX property type {t!r} at {off - 1}")

    def read_node(off):
        end = struct.unpack_from(ifmt, data, off)[0]
        nprops = struct.unpack_from(ifmt, data, off + isz)[0]
        off += 3 * isz
        name_len = data[off]; off += 1
        name = data[off:off + name_len].decode("utf-8", "replace")
        off += name_len
        props = []
        for _ in range(nprops):
            v, off = read_prop(off)
            props.append(v)
        children = []
        while off < end - sentinel:
            child, off = read_node(off)
            if child is None:
                break
            children.append(child)
        return Node(name, props, children), end

    roots, off = [], len(_MAGIC) + 4
    while off + sentinel <= len(data):
        if data[off:off + sentinel] == b"\0" * sentinel:
            break
        node, off = read_node(off)
        roots.append(node)
    return roots, version


# -------------------------------------------------------------- ascii in
_ASCII_TOKEN = re.compile(r"""
    (?P<ws>\s+)|(?P<comment>;[^\n]*)
  | (?P<string>"(?:[^"\\]|\\.)*")
  | (?P<number>-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<punct>.)""", re.X)


def _read_ascii(text):
    toks = [(m.lastgroup, m.group()) for m in _ASCII_TOKEN.finditer(text)
            if m.lastgroup not in ("ws", "comment")]
    pos = [0]

    def peek(ahead=0):
        j = pos[0] + ahead
        return toks[j] if j < len(toks) else (None, None)

    def value():
        kind, tok = peek(); pos[0] += 1
        if kind == "string":
            return tok[1:-1].replace('\\"', '"')
        if kind == "number":
            return float(tok) if any(c in tok for c in ".eE") else int(tok)
        if tok == "*":                      # *count { a: ... } array
            value()                         # count (advisory)
            node = Node("__array__")
            if peek()[1] == "{":
                pos[0] += 1
                while peek()[1] not in ("}", None):
                    if peek()[0] == "ident" and peek(1)[1] == ":":
                        pos[0] += 2
                        vals = [value()]
                        while peek()[1] == ",":
                            pos[0] += 1
                            vals.append(value())
                        node.props = vals
                    else:
                        pos[0] += 1
                pos[0] += 1                 # }
            return node.props
        return tok                          # bare ident value (e.g. Y)

    def parse_block():
        nodes = []
        while peek()[1] not in ("}", None):
            if peek()[0] != "ident" or peek(1)[1] != ":":
                pos[0] += 1
                continue
            name = peek()[1]; pos[0] += 2
            props = []
            while peek()[1] not in ("{", "}", None) and \
                    not (peek()[0] == "ident" and peek(1)[1] == ":"):
                if peek()[1] == ",":
                    pos[0] += 1
                    continue
                props.append(value())
            children = []
            if peek()[1] == "{":
                pos[0] += 1
                children = parse_block()
                if peek()[1] == "}":
                    pos[0] += 1
            nodes.append(Node(name, props, children))
        return nodes

    roots = parse_block()
    version = 7400
    for r in roots:
        if r.name == "FBXHeaderExtension":
            v = r.child("FBXVersion")
            if v and v.props:
                version = int(v.props[0])
    return roots, version


def parse_fbx_tree(source):
    """(roots, version, flavour) from a path or bytes."""
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) \
        and Path(source).exists() else bytes(source)
    if data.startswith(_MAGIC):
        roots, version = _read_binary(data)
        return roots, version, "binary"
    text = data.decode("utf-8", "replace")
    if "FBXHeaderExtension" in text or re.search(r"^\s*[A-Za-z_]+:", text, re.M):
        roots, version = _read_ascii(text)
        return roots, version, "ascii"
    raise FbxError("not an FBX file (neither binary magic nor ASCII nodes)")


# ------------------------------------------------------------------ math
def _mat_mul(a, b):
    return [sum(a[r * 4 + k] * b[k * 4 + c] for k in range(4))
            for r in range(4) for c in range(4)]


_IDENT = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def _apply(m, p):
    return tuple(m[r * 4] * p[0] + m[r * 4 + 1] * p[1]
                 + m[r * 4 + 2] * p[2] + m[r * 4 + 3] for r in range(3))


def _apply_normal(m, n):
    """Inverse-transpose normal transform (vertices were world-moved
    but normals passed raw, wrong for any rotated Blender FBX model)."""
    a = [[m[r * 4 + c] for c in range(3)] for r in range(3)]
    det = (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
           - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
           + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])) or 1.0
    cof = [[(a[(r + 1) % 3][(c + 1) % 3] * a[(r + 2) % 3][(c + 2) % 3]
             - a[(r + 1) % 3][(c + 2) % 3] * a[(r + 2) % 3][(c + 1) % 3])
            / det for c in range(3)] for r in range(3)]
    v = tuple(sum(cof[r][c] * n[c] for c in range(3)) for r in range(3))
    ln = math.sqrt(sum(x * x for x in v)) or 1.0
    return tuple(x / ln for x in v)


def _trs(t, rot_deg, s):
    ax, ay, az = (math.radians(v) for v in rot_deg)
    cx, sx, cy, sy, cz, sz = (math.cos(ax), math.sin(ax), math.cos(ay),
                              math.sin(ay), math.cos(az), math.sin(az))
    rx = [1, 0, 0, 0, 0, cx, -sx, 0, 0, sx, cx, 0, 0, 0, 0, 1]
    ry = [cy, 0, sy, 0, 0, 1, 0, 0, -sy, 0, cy, 0, 0, 0, 0, 1]
    rz = [cz, -sz, 0, 0, sz, cz, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    sc = [s[0], 0, 0, 0, 0, s[1], 0, 0, 0, 0, s[2], 0, 0, 0, 0, 1]
    tr = [1, 0, 0, t[0], 0, 1, 0, t[1], 0, 0, 1, t[2], 0, 0, 0, 1]
    # FBX default rotation order XYZ: R = Rz * Ry * Rx applied... SDK
    # composes Euler XYZ as X then Y then Z intrinsic; matrix = Rz*Ry*Rx.
    return _mat_mul(tr, _mat_mul(rz, _mat_mul(ry, _mat_mul(rx, sc))))


def _props70(node):
    """Properties70 -> {name: [values]}."""
    out = {}
    p70 = node.child("Properties70") if node else None
    if p70:
        for p in p70.find_all("P"):
            if p.props:
                out[str(p.props[0])] = list(p.props[4:])
    return out


def _obj_name(raw):
    # "Geometry::Hero\x00\x01Geometry" (binary) / "Geometry::Hero" (ascii)
    s = str(raw).split("\x00")[0]
    return s.split("::", 1)[1] if "::" in s else s


def _layer_values(geom, layer_name, data_name, index_name, width):
    """Return (mapping, resolver) where resolver(corner, vert, poly)
    gives a tuple or None."""
    layer = geom.child(layer_name)
    if layer is None:
        return None, None
    mapping_node = layer.child("MappingInformationType")
    ref_node = layer.child("ReferenceInformationType")
    mapping = str(mapping_node.props[0]) if mapping_node and mapping_node.props \
        else "ByPolygonVertex"
    ref = str(ref_node.props[0]) if ref_node and ref_node.props else "Direct"
    data_node = layer.child(data_name)
    if data_node is None or not data_node.props:
        return mapping, None
    flat = data_node.props[0]
    if not isinstance(flat, list):
        return mapping, None
    values = [tuple(flat[i:i + width])
              for i in range(0, len(flat) - width + 1, width)]
    index = None
    if ref == "IndexToDirect":
        idx_node = layer.child(index_name)
        if idx_node is not None and idx_node.props and \
                isinstance(idx_node.props[0], list):
            index = idx_node.props[0]

    def resolve(corner, vert, poly):
        if mapping == "ByPolygonVertex":
            i = corner
        elif mapping in ("ByVertice", "ByVertex"):
            i = vert
        elif mapping == "ByPolygon":
            i = poly
        elif mapping == "AllSame":
            i = 0
        else:
            return None
        if index is not None:
            if i >= len(index):
                return None
            i = index[i]
        return values[i] if 0 <= i < len(values) else None

    return mapping, resolve


# ---------------------------------------------------------------- reader
def read_fbx(source):
    """Parse FBX into a plain scene dict (see module docstring)."""
    roots, version, flavour = parse_fbx_tree(source)
    top = {r.name: r for r in roots}
    objects = top.get("Objects")
    if objects is None:
        raise FbxError("FBX has no Objects section")
    by_id = {}
    counts = {}
    for obj in objects.children:
        counts[obj.name] = counts.get(obj.name, 0) + 1
        if obj.props and isinstance(obj.props[0], int):
            by_id[obj.props[0]] = obj
    # connections: child id -> [(parent id, prop or None)]
    parents = {}
    conns = []
    conn_root = top.get("Connections")
    if conn_root:
        for c in conn_root.find_all("C"):
            if len(c.props) >= 3:
                kind, child, parent = str(c.props[0]), c.props[1], c.props[2]
                prop = str(c.props[3]) if len(c.props) > 3 else None
                conns.append((kind, child, parent, prop))
                parents.setdefault(child, []).append((parent, prop))

    def world_matrix(model_id, seen=()):
        node = by_id.get(model_id)
        if node is None or node.name != "Model" or model_id in seen:
            return list(_IDENT)
        p = _props70(node)
        t = (p.get("Lcl Translation") or [0, 0, 0])[:3]
        r = (p.get("Lcl Rotation") or [0, 0, 0])[:3]
        s = (p.get("Lcl Scaling") or [1, 1, 1])[:3]
        local = _trs([float(v) for v in t], [float(v) for v in r],
                     [float(v) for v in s])
        for parent_id, _prop in parents.get(model_id, []):
            if parent_id in by_id and by_id[parent_id].name == "Model":
                return _mat_mul(world_matrix(parent_id, seen + (model_id,)),
                                local)
        return local

    # materials (id -> dict), order = Objects order
    materials, mat_index = [], {}
    for obj in objects.find_all("Material"):
        p = _props70(obj)
        diffuse = p.get("DiffuseColor") or p.get("Diffuse") or [0.8, 0.8, 0.8]
        mat_index[obj.props[0]] = len(materials)
        shininess = p.get("Shininess") or p.get("ShininessExponent")
        transparency = p.get("TransparencyFactor") or [0.0]
        emissive = p.get("EmissiveColor") or p.get("Emissive") or [0, 0, 0]
        materials.append({
            "name": _obj_name(obj.props[1]) if len(obj.props) > 1 else "mat",
            "base_color": [float(diffuse[0]), float(diffuse[1]),
                           float(diffuse[2]),
                           1.0 - float(transparency[0])],
            "metallic": 0.0,
            "roughness": (min(1.0, math.sqrt(
                2.0 / (float(shininess[0]) + 2.0)))
                if shininess else 1.0),
            "emissive": [float(emissive[i]) for i in range(3)],
        })

    verts, faces, normals, uvs, colors = [], [], [], [], []
    face_materials, joint_idx, joint_w = [], [], []
    skins, geom_names = [], []
    # skin clusters per geometry id: [(joint_name, {vert: weight})]
    clusters_by_geom = {}
    for obj in objects.find_all("Deformer"):
        if len(obj.props) < 3 or str(obj.props[2]) != "Cluster":
            continue
        idx_node, w_node = obj.child("Indexes"), obj.child("Weights")
        if idx_node is None or w_node is None:
            continue
        idxs = idx_node.props[0] if idx_node.props else []
        ws = w_node.props[0] if w_node.props else []
        joint_name = ""
        for kind, child, parent, _prop in conns:
            if parent == obj.props[0] and child in by_id and \
                    by_id[child].name == "Model":
                joint_name = _obj_name(by_id[child].props[1]) \
                    if len(by_id[child].props) > 1 else ""
        # cluster -> skin deformer -> geometry
        geom_id = None
        for parent_id, _ in parents.get(obj.props[0], []):
            for gp, _ in parents.get(parent_id, []):
                if gp in by_id and by_id[gp].name == "Geometry":
                    geom_id = gp
        if geom_id is not None:
            clusters_by_geom.setdefault(geom_id, []).append(
                (joint_name or f"joint_{len(clusters_by_geom.get(geom_id, []))}",
                 {int(i): float(w) for i, w in zip(idxs, ws)}))

    for geom in objects.find_all("Geometry"):
        if len(geom.props) < 3 or str(geom.props[2]) != "Mesh":
            continue
        v_node = geom.child("Vertices")
        p_node = geom.child("PolygonVertexIndex")
        if v_node is None or p_node is None:
            continue
        flat = v_node.props[0]
        positions = [tuple(flat[i:i + 3]) for i in range(0, len(flat) - 2, 3)]
        polys, poly = [], []
        for raw in p_node.props[0]:
            if raw < 0:
                poly.append(~raw)
                polys.append(poly); poly = []
            else:
                poly.append(raw)
        if poly:
            polys.append(poly)
        _m, n_resolve = _layer_values(geom, "LayerElementNormal", "Normals",
                                      "NormalsIndex", 3)
        _m, uv_resolve = _layer_values(geom, "LayerElementUV", "UV",
                                       "UVIndex", 2)
        _m, col_resolve = _layer_values(geom, "LayerElementColor",
                                        "Colors", "ColorIndex", 4)
        mat_mapping, mat_resolve = _layer_values(
            geom, "LayerElementMaterial", "Materials", "MaterialsIndex", 1)
        # material ids connected to the owning model, in connection order
        model_id = next((pid for pid, _ in parents.get(geom.props[0], [])
                         if pid in by_id and by_id[pid].name == "Model"), None)
        world = world_matrix(model_id) if model_id else list(_IDENT)
        model_mats = [mat_index[cid] for kind, cid, pid, _ in conns
                      if pid == model_id and cid in mat_index]
        clusters = clusters_by_geom.get(geom.props[0], [])
        if clusters and not skins:
            skins.append({"joints": [n for n, _ in clusters],
                          "joint_nodes": [{"name": n, "parent": None}
                                          for n, _ in clusters],
                          "skeleton": 0, "inverse_bind_matrices": []})
        unified, vmap = {}, {}
        corner = 0
        for pi, poly in enumerate(polys):
            corner_ids = []
            for vi in poly:
                n = n_resolve(corner, vi, pi) if n_resolve else None
                uv = uv_resolve(corner, vi, pi) if uv_resolve else None
                col = col_resolve(corner, vi, pi) if col_resolve else None
                key = (id(geom), vi, n, uv, col)
                if key not in vmap:
                    vmap[key] = len(verts)
                    verts.append(_apply(world, positions[vi]))
                    normals.append(_apply_normal(world, n) if n else None)
                    uvs.append(tuple(uv) if uv else None)
                    colors.append(tuple(col) if col else None)
                    if clusters:
                        pairs = sorted(((j, wmap.get(vi, 0.0))
                                        for j, (_n, wmap) in
                                        enumerate(clusters)),
                                       key=lambda p: -p[1])[:4]
                        total = sum(w for _, w in pairs) or 1.0
                        joint_idx.append(tuple(j for j, _ in pairs)
                                         + (0,) * (4 - len(pairs)))
                        joint_w.append(tuple(w / total for _, w in pairs)
                                       + (0.0,) * (4 - len(pairs)))
                corner_ids.append(vmap[key])
                corner += 1
            mat_i = None
            if mat_resolve is not None:
                got = mat_resolve(0, 0, pi)
                if got is not None and model_mats:
                    slot = int(got[0])
                    mat_i = model_mats[slot] if 0 <= slot < len(model_mats) \
                        else None
            elif len(model_mats) == 1:
                mat_i = model_mats[0]
            for k in range(1, len(corner_ids) - 1):
                faces.append((corner_ids[0], corner_ids[k], corner_ids[k + 1]))
                face_materials.append(mat_i)
        geom_names.append(_obj_name(geom.props[1])
                          if len(geom.props) > 1 else "mesh")

    if not faces:
        raise FbxError("no Mesh geometry in FBX (cameras/lights/curves only?)")

    animations = _read_animations(objects, by_id, conns)
    has_n = all(n is not None for n in normals) and bool(normals)
    has_uv = all(u is not None for u in uvs) and bool(uvs)
    has_col = all(c is not None for c in colors) and bool(colors)
    return {
        "vertices": verts, "faces": faces,
        "normals": normals if has_n else [],
        "uvs": uvs if has_uv else [],
        "colors": colors if has_col else [],
        "materials": materials,
        "face_materials": face_materials if any(
            m is not None for m in face_materials) else [],
        "joint_indices": joint_idx, "joint_weights": joint_w,
        "skins": skins, "animations": animations,
        "name": geom_names[0] if geom_names else "fbx",
        "metadata": {"fbx_version": version, "fbx_flavour": flavour,
                     "object_counts": counts,
                     "geometries": geom_names,
                     "global_settings": _props70(top.get("GlobalSettings")),
                     "has_skinning": bool(skins),
                     "has_animation": bool(animations)},
    }


def _read_animations(objects, by_id, conns):
    # curve -> (curvenode, axis prop); curvenode -> (model, Lcl path)
    curve_target = {}
    node_target = {}
    for kind, child, parent, prop in conns:
        if kind != "OP":
            continue
        if child in by_id and parent in by_id:
            if by_id[child].name == "AnimationCurve":
                curve_target[child] = (parent, prop)
            elif by_id[child].name == "AnimationCurveNode":
                node_target[child] = (parent, prop)
    grouped = {}
    for curve in objects.find_all("AnimationCurve"):
        target = curve_target.get(curve.props[0])
        if not target:
            continue
        node_id, axis = target
        model_path = node_target.get(node_id)
        if not model_path:
            continue
        model_id, path = model_path
        if path not in ("Lcl Translation", "Lcl Rotation", "Lcl Scaling"):
            continue
        kt, kv = curve.child("KeyTime"), curve.child("KeyValueFloat")
        if kt is None or kv is None or not kt.props or not kv.props:
            continue
        times = [t / FBX_TIME_PER_SECOND for t in kt.props[0]]
        values = [float(v) for v in kv.props[0]]
        model = by_id.get(model_id)
        name = _obj_name(model.props[1]) if model and len(model.props) > 1 \
            else ""
        key = (name, path)
        entry = grouped.setdefault(key, {"times": times, "axes": {}})
        entry["axes"][axis] = values
    animations = []
    path_map = {"Lcl Translation": "translation", "Lcl Rotation": "rotation",
                "Lcl Scaling": "scale"}
    for (name, path), entry in grouped.items():
        axes = entry["axes"]
        n = len(entry["times"])
        values = [tuple(axes.get(f"d|{a}", [0.0] * n)[i] if i <
                         len(axes.get(f"d|{a}", [])) else 0.0
                         for a in "XYZ") for i in range(n)]
        animations.append({"name": "fbx_animation", "channels": [{
            "target_joint": None, "target_name": name,
            "path": path_map[path], "times": entry["times"],
            "values": values, "interpolation": "LINEAR"}]})
    if animations:  # merge channels into one animation
        merged = {"name": "fbx_animation",
                  "channels": [c for a in animations for c in a["channels"]]}
        return [merged]
    return []


# ---------------------------------------------------------------- writer
def _p70(entries):
    return Node("Properties70", [], [
        Node("P", [name, typ, label, flags, *vals])
        for name, typ, label, flags, vals in entries])


def _scene_tree(scene):
    name = scene.get("name") or "model"
    verts, faces = scene["vertices"], scene["faces"]
    normals, uvs = scene.get("normals") or [], scene.get("uvs") or []
    materials = scene.get("materials") or []
    face_mats = scene.get("face_materials") or []
    next_id = [1000]

    def nid():
        next_id[0] += 1
        return next_id[0]

    geo_id, model_id = nid(), nid()
    mat_ids = [nid() for _ in materials]
    objects, connections = [], []

    geo_children = [
        Node("Vertices", [[float(c) for v in verts for c in v]]),
        Node("PolygonVertexIndex",
             [[i if k < 2 else ~i for f in faces for k, i in enumerate(f)]]),
        Node("GeometryVersion", [124]),
    ]
    layer_elems = []
    if len(normals) == len(verts):
        geo_children.append(Node("LayerElementNormal", [], [
            Node("Version", [101]),
            Node("Name", [""]),
            Node("MappingInformationType", ["ByPolygonVertex"]),
            Node("ReferenceInformationType", ["IndexToDirect"]),
            Node("Normals", [[float(c) for n in normals for c in n]]),
            Node("NormalsIndex", [[i for f in faces for i in f]]),
        ]))
        layer_elems.append(("LayerElementNormal", 0))
    if len(uvs) == len(verts):
        geo_children.append(Node("LayerElementUV", [], [
            Node("Version", [101]),
            Node("Name", ["UVMap"]),
            Node("MappingInformationType", ["ByPolygonVertex"]),
            Node("ReferenceInformationType", ["IndexToDirect"]),
            Node("UV", [[float(c) for uv in uvs for c in uv]]),
            Node("UVIndex", [[i for f in faces for i in f]]),
        ]))
        layer_elems.append(("LayerElementUV", 0))
    if materials:
        geo_children.append(Node("LayerElementMaterial", [], [
            Node("Version", [101]),
            Node("Name", [""]),
            Node("MappingInformationType", ["ByPolygon"]),
            Node("ReferenceInformationType", ["IndexToDirect"]),
            Node("Materials", [[(face_mats[i] if i < len(face_mats)
                                  and face_mats[i] is not None else 0)
                                 for i in range(len(faces))]]),
        ]))
        layer_elems.append(("LayerElementMaterial", 0))
    geo_children.append(Node("Layer", [0], [
        Node("Version", [100]),
        *[Node("LayerElement", [], [Node("Type", [t]),
                                    Node("TypedIndex", [i])])
          for t, i in layer_elems],
    ]))
    objects.append(Node("Geometry", [geo_id, f"Geometry::{name}", "Mesh"],
                        geo_children))
    objects.append(Node("Model", [model_id, f"Model::{name}", "Mesh"], [
        Node("Version", [232]),
        _p70([("Lcl Translation", "Lcl Translation", "", "A", [0.0, 0.0, 0.0]),
              ("Lcl Rotation", "Lcl Rotation", "", "A", [0.0, 0.0, 0.0]),
              ("Lcl Scaling", "Lcl Scaling", "", "A", [1.0, 1.0, 1.0])]),
        Node("Shading", [True]), Node("Culling", ["CullingOff"]),
    ]))
    connections += [("OO", geo_id, model_id), ("OO", model_id, 0)]
    for mat, mid in zip(materials, mat_ids):
        bc = (mat.get("base_color") or [0.8, 0.8, 0.8, 1.0])[:3]
        objects.append(Node("Material",
                            [mid, f"Material::{mat.get('name', 'mat')}", ""], [
            Node("Version", [102]), Node("ShadingModel", ["phong"]),
            Node("MultiLayer", [0]),
            _p70([("DiffuseColor", "Color", "", "A",
                   [float(bc[0]), float(bc[1]), float(bc[2])])]),
        ]))
        connections.append(("OO", mid, model_id))

    # skin: joint LimbNode models + Skin/Cluster deformers
    skins = scene.get("skins") or []
    jidx, jw = scene.get("joint_indices") or [], scene.get("joint_weights") or []
    if skins and len(jidx) == len(verts) and len(jw) == len(verts):
        skin_id = nid()
        objects.append(Node("Deformer", [skin_id, "Deformer::Skin", "Skin"],
                            [Node("Version", [101]),
                             Node("Link_DeformAcuracy", [50.0])]))
        connections.append(("OO", skin_id, geo_id))
        for j, joint_name in enumerate(skins[0].get("joints", [])):
            joint_id, cluster_id = nid(), nid()
            idxs = [v for v in range(len(verts))
                    if j in jidx[v] and jw[v][jidx[v].index(j)] > 0]
            objects.append(Node("Model",
                                [joint_id, f"Model::{joint_name}", "LimbNode"],
                                [Node("Version", [232]),
                                 _p70([("Lcl Translation", "Lcl Translation",
                                        "", "A", [0.0, 0.0, 0.0])])]))
            objects.append(Node("Deformer",
                                [cluster_id, f"Deformer::{joint_name}",
                                 "Cluster"], [
                Node("Version", [100]),
                Node("Indexes", [idxs]),
                Node("Weights", [[float(jw[v][jidx[v].index(j)])
                                   for v in idxs]]),
            ]))
            connections += [("OO", joint_id, 0), ("OO", cluster_id, skin_id),
                            ("OO", joint_id, cluster_id)]

    # animation: one stack/layer, curve node per channel, curve per axis
    animations = scene.get("animations") or []
    channels = [c for a in animations for c in a.get("channels", [])
                if c.get("path") in ("translation", "rotation", "scale")]
    if channels:
        stack_id, layer_id = nid(), nid()
        objects.append(Node("AnimationStack",
                            [stack_id, "AnimStack::Take 001", ""], []))
        objects.append(Node("AnimationLayer",
                            [layer_id, "AnimLayer::BaseLayer", ""], []))
        connections.append(("OO", layer_id, stack_id))
        path_map = {"translation": "Lcl Translation",
                    "rotation": "Lcl Rotation", "scale": "Lcl Scaling"}
        for ch in channels:
            node_id = nid()
            objects.append(Node("AnimationCurveNode",
                                [node_id, "AnimCurveNode::T", ""], [
                _p70([(f"d|{a}", "Number", "", "A", [0.0]) for a in "XYZ"])]))
            connections += [("OO", node_id, layer_id),
                            ("OP", node_id, model_id, path_map[ch["path"]])]
            for axis_i, axis in enumerate("XYZ"):
                curve_id = nid()
                times = [int(round(t * FBX_TIME_PER_SECOND))
                         for t in ch["times"]]
                vals = [float(v[axis_i]) if len(v) > axis_i else 0.0
                        for v in ch["values"]]
                objects.append(Node("AnimationCurve",
                                    [curve_id, "AnimCurve::", ""], [
                    Node("Default", [0.0]),
                    Node("KeyVer", [4009]),
                    Node("KeyTime", [times]),
                    Node("KeyValueFloat", [vals]),
                ]))
                connections.append(("OP", curve_id, node_id, f"d|{axis}"))

    header = Node("FBXHeaderExtension", [], [
        Node("FBXHeaderVersion", [1003]), Node("FBXVersion", [7400]),
        Node("Creator", ["Ashen fbx_io (native subset)"]),
    ])
    definitions = Node("Definitions", [], [
        Node("Version", [100]), Node("Count", [len(objects) + 1])])
    return [header,
            Node("GlobalSettings", [], [Node("Version", [1000])]),
            definitions,
            Node("Objects", [], objects),
            Node("Connections", [], [
                Node("C", list(c)) for c in connections])]


def _write_binary(roots):
    def prop_bytes(v):
        if isinstance(v, bool):
            return b"C" + struct.pack("<B", int(v))
        if isinstance(v, int):
            return b"L" + struct.pack("<q", v) if abs(v) > 2**31 - 1 \
                else b"I" + struct.pack("<i", v)
        if isinstance(v, float):
            return b"D" + struct.pack("<d", v)
        if isinstance(v, str):
            raw = v.encode()
            # binary form: "Class::Name" -> "Name\x00\x01Class"
            if "::" in v:
                cls, nm = v.split("::", 1)
                raw = f"{nm}\x00\x01{cls}".encode()
            return b"S" + struct.pack("<I", len(raw)) + raw
        if isinstance(v, list):
            if v and all(isinstance(x, int) for x in v):
                fmt, tag = "i", b"i"
                if any(abs(x) > 2**31 - 1 for x in v):
                    fmt, tag = "q", b"l"
            else:
                fmt, tag = "d", b"d"
            raw = struct.pack(f"<{len(v)}{fmt}", *v) if v else b""
            return tag + struct.pack("<III", len(v), 0, len(raw)) + raw
        raise FbxError(f"cannot write FBX property {v!r}")

    def node_bytes(node, start):
        name = node.name.encode()
        props = b"".join(prop_bytes(p) for p in node.props)
        head_len = 13 + len(name)
        body = b""
        at = start + head_len + len(props)
        for child in node.children:
            blob = node_bytes(child, at)
            body += blob; at += len(blob)
        if node.children:
            body += b"\0" * 13
        end = start + head_len + len(props) + len(body)
        head = struct.pack("<III", end, len(node.props), len(props)) \
            + bytes([len(name)]) + name
        return head + props + body

    out = bytearray(_MAGIC + struct.pack("<I", 7400))
    for root in roots:
        out += node_bytes(root, len(out))
    out += b"\0" * 13
    return bytes(out)


def _write_ascii(roots):
    lines = ["; FBX 7.4.0 project file",
             "; Written by Ashen fbx_io (native subset)", ""]

    def fmt(v):
        if isinstance(v, bool):
            return "Y" if v else "N"
        if isinstance(v, float):
            return repr(v)
        if isinstance(v, str):
            return '"' + v.replace('"', '\\"') + '"'
        return str(v)

    def emit(node, depth):
        pad = "\t" * depth
        props = [p for p in node.props if not isinstance(p, list)]
        arrays = [p for p in node.props if isinstance(p, list)]
        head = pad + node.name + ":"
        if props:
            head += " " + ", ".join(fmt(p) for p in props)
        if arrays:
            arr = arrays[0]
            head += f" *{len(arr)} {{"
            lines.append(head)
            vals = ",".join(repr(v) if isinstance(v, float) else str(v)
                            for v in arr)
            lines.append(pad + "\ta: " + vals)
            lines.append(pad + "}")
            return
        if node.children:
            lines.append(head + " {")
            for c in node.children:
                emit(c, depth + 1)
            lines.append(pad + "}")
        else:
            lines.append(head)

    for root in roots:
        emit(root, 0)
        lines.append("")
    return ("\n".join(lines) + "\n").encode()


def write_fbx(scene, path=None, ascii=False):
    """Write a scene dict as FBX 7400 binary (or ASCII); returns bytes."""
    roots = _scene_tree(scene)
    data = _write_ascii(roots) if ascii else _write_binary(roots)
    if path is not None:
        Path(path).write_bytes(data)
    return data
