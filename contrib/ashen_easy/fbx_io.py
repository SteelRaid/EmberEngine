"""Native FBX subset for Ashen — binary + ASCII, stdlib only.

Honest scope (no Autodesk SDK or Blender here; wave33 verified
bidirectional interop with the real assimp 5.3 CLI -- Ember binary and
ASCII FBX import in assimp with geometry/normals/UVs/colours/materials
intact, and assimp-written binary 7500 + ASCII FBX import natively.
Wave34: skin/animation also import in assimp (Bones/Animations > 0)
after writing the full cluster/bind-pose/take structure assimp's own
FBX exporter emits (NodeAttribute Skeleton, joint hierarchy, cluster
Transform/TransformLink, Pose BindPose, stack LocalStart/LocalStop,
curve KeyAttr*, channels targeted at joints not the mesh).
That is assimp interop, NOT Autodesk SDK / Blender verification):

* Reader: FBX binary 7.x node tree (32-bit offsets < 7500, 64-bit
  >= 7500; typed properties incl. zlib-compressed arrays) and FBX ASCII
  (``Node: props { children }`` grammar).  Extracts Geometry meshes
  (Vertices / PolygonVertexIndex with the ``~index`` polygon terminator),
  LayerElementNormal / LayerElementUV / LayerElementMaterial in
  ByPolygonVertex / ByVertice / ByPolygon / AllSame mapping with Direct
  or IndexToDirect reference, Model hierarchy transforms from
  Connections + Properties70 Lcl Translation/Rotation(XYZ euler
  degrees)/Scaling, skin Deformer/Cluster weights (top-4, normalised),
  Material diffuse/emissive colour+factor, ReflectionFactor as
  metallic, Blender Shininess=(1-roughness)^2*100 inverted to
  roughness, texture connections (DiffuseColor etc. -> *_texture
  relative path), cameras (Model+NodeAttribute: FOV/clip/focal,
  world matrix converted from FBX +X-forward to -Z-forward) and
  lights (point/directional/spot/area, colour/intensity/position),
  and AnimationStack/CurveNode/Curve channels for Lcl
  Translation/Rotation/Scaling (FBX time = 1/46186158000 s, take
  LocalStart subtracted so t=0 is the first key).  Skin joint
  parents come from Model connections; a root joint's non-joint
  ancestor transform (e.g. Blender's -90deg rig Null) is folded
  into its local TRS and its animation channels, and inverse bind
  matrices are inverse(Cluster TransformLink) stored column-major
  (the glTF/evaluate_pose convention), so animated poses evaluate
  in the same world space as the imported vertices.
* Writer: FBX 7400 binary (default) or ASCII from the same node tree:
  geometry, normals, UVs, one Model (plus joint LimbNodes + Skin
  clusters when skinning is present), materials, Texture/Video
  objects with embedded Content bytes in binary (ASCII carries the
  relative filename only), animation curves (CUBICSPLINE key values
  only, tangents/STEP not encoded). Wave37 verified textured +
  animated + skinned round-trips against assimp 5.3 in both
  directions, incl. assimp's embedded "*0" texture, Opacity/
  Reflectivity material props and its 1000x KeyTime exporter quirk.
  Blend shapes, constraints, NURBS and FBX 6.x are NOT written;
  animation import covers the three Lcl paths only.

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


class _Long(int):
    """FBX int64 property. Object/connection IDs and KeyTime values MUST
    be written as binary type 'L' (array 'l'): assimp's FBX DOM rejects
    int32 ('I') IDs ("failed to parse ID, expected L(ong)", wave33).
    Plain ints stay 'I' (Version, TypedIndex, ...)."""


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
        try:
            roots, version = _read_binary(data)
        except (IndexError, struct.error, zlib.error,
                RecursionError) as e:
            # Wave38: truncated binary FBX leaked bare IndexError.
            raise FbxError(
                f"truncated/corrupt binary FBX ({len(data)} bytes): "
                f"{type(e).__name__}: {e}") from e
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


def _transpose(m):
    return [m[c * 4 + r] for r in range(4) for c in range(4)]


def _mat_inverse(m):
    """General 4x4 inverse (Gauss-Jordan); identity if singular."""
    a = [[float(m[r * 4 + c]) for c in range(4)]
         + [1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return list(_IDENT)
        a[col], a[piv] = a[piv], a[col]
        d = a[col][col]
        a[col] = [v / d for v in a[col]]
        for r in range(4):
            if r != col and a[r][col]:
                f = a[r][col]
                a[r] = [v - f * w for v, w in zip(a[r], a[col])]
    return [a[r][4 + c] for r in range(4) for c in range(4)]


def _quat_to_euler_deg(q):
    """Quaternion (x,y,z,w) -> FBX Lcl Rotation euler degrees, XYZ
    order matching _trs (R = Rz*Ry*Rx)."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    r = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    # R = Rz Ry Rx  =>  r[2][0] = -sin(ay)
    ay = math.asin(max(-1.0, min(1.0, -r[2][0])))
    if abs(math.cos(ay)) > 1e-8:
        ax = math.atan2(r[2][1], r[2][2])
        az = math.atan2(r[1][0], r[0][0])
    else:  # gimbal lock: fold into Z
        ax = 0.0
        az = math.atan2(-r[0][1], r[1][1])
    return [math.degrees(ax), math.degrees(ay), math.degrees(az)]


def _euler_deg_to_quat(e):
    ax, ay, az = (math.radians(float(v)) / 2 for v in e)
    qx = (math.sin(ax), 0.0, 0.0, math.cos(ax))
    qy = (0.0, math.sin(ay), 0.0, math.cos(ay))
    qz = (0.0, 0.0, math.sin(az), math.cos(az))

    def mul(a, b):
        return (a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
                a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
                a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2])
    return mul(qz, mul(qy, qx))


def _quat_mul(a, b):
    """Quaternion multiply, xyzw order (apply b, then a)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def _decompose(m):
    """Row-major affine matrix -> (translation, quat xyzw, scale)."""
    t = [m[3], m[7], m[11]]
    scale = [math.sqrt(sum(m[r * 4 + c] ** 2 for r in range(3))) or 1.0
             for c in range(3)]
    r = [[m[row * 4 + c] / scale[c] for c in range(3)] for row in range(3)]
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        k = math.sqrt(trace + 1.0) * 2
        q = ((r[2][1] - r[1][2]) / k, (r[0][2] - r[2][0]) / k,
             (r[1][0] - r[0][1]) / k, 0.25 * k)
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        k = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2
        q = (0.25 * k, (r[0][1] + r[1][0]) / k,
             (r[0][2] + r[2][0]) / k, (r[2][1] - r[1][2]) / k)
    elif r[1][1] > r[2][2]:
        k = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2
        q = ((r[0][1] + r[1][0]) / k, 0.25 * k,
             (r[1][2] + r[2][1]) / k, (r[0][2] - r[2][0]) / k)
    else:
        k = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2
        q = ((r[0][2] + r[2][0]) / k, (r[1][2] + r[2][1]) / k,
             0.25 * k, (r[1][0] - r[0][1]) / k)
    n = math.sqrt(sum(v * v for v in q)) or 1.0
    return t, tuple(v / n for v in q), scale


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
        emissive_factor = p.get("EmissiveFactor") or [1.0]
        # ReflectionFactor is Blender's metallic; assimp writes
        # Reflectivity instead (wave37 measured: assimp FBX with
        # Reflectivity=0 read back metallic=1.0 without this).
        reflection = p.get("ReflectionFactor") or p.get("Reflectivity") \
            or [1.0]  # FBX default; Blender omits metallic=1
        if shininess and 0.0 <= float(shininess[0]) <= 100.0:
            # Blender FBX: Shininess = (1 - roughness)^2 * 100 exactly
            roughness = 1.0 - math.sqrt(float(shininess[0]) / 100.0)
        elif shininess:
            # >100 cannot be Blender's scale; assimp writes
            # Shininess = (1 - roughness)^2 * 1000 (wave37: GLB
            # roughness 0.35 -> assimp FBX Shininess 422.5).
            roughness = max(0.0, min(1.0, 1.0 - math.sqrt(
                float(shininess[0]) / 1000.0)))
        else:
            roughness = 1.0
        # Opacity is authoritative when present: assimp writes
        # TransparencyFactor=1.0 unconditionally plus Opacity=alpha
        # (wave37: alpha 0.5/1.0 both read as 0.0 without this).
        opacity = p.get("Opacity")
        alpha = float(opacity[0]) if opacity else \
            1.0 - float(transparency[0])
        materials.append({
            "name": _obj_name(obj.props[1]) if len(obj.props) > 1 else "mat",
            "base_color": [float(diffuse[0]), float(diffuse[1]),
                           float(diffuse[2]),
                           max(0.0, min(1.0, alpha))],
            "metallic": max(0.0, min(1.0, float(reflection[0]))),
            "roughness": max(0.0, min(1.0, roughness)),
            "emissive": [float(emissive[i]) * float(emissive_factor[0])
                         for i in range(3)],
        })
    # texture connections: OP Texture -> Material "<prop>"
    _tex_key = {"DiffuseColor": "base_color_texture",
                "Diffuse": "base_color_texture",
                "EmissiveColor": "emissive_texture",
                "NormalMap": "normal_texture",
                "Bump": "normal_texture",
                "ShininessExponent": "roughness_texture",
                "ReflectionColor": "metallic_texture"}
    # Embedded textures: Texture -(OO)-> Video with a Content blob
    # (assimp/Blender "embed media"). Wave37: without this the reader
    # returned the bogus assimp ref "*0" as a filename and the image
    # bytes were lost on every re-export.
    images = []
    video_of_texture = {}
    for kind, child, parent, _prop in conns:
        if kind == "OO" and child in by_id and parent in by_id and \
                by_id[child].name == "Video" and \
                by_id[parent].name == "Texture":
            video_of_texture[parent] = by_id[child]
    def _image_mime(data):
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return "image/png", ".png"
        if data[:3] == b"\xff\xd8\xff":
            return "image/jpeg", ".jpg"
        if data[:4] in (b"GIF8",):
            return "image/gif", ".gif"
        if data[:2] == b"BM":
            return "image/bmp", ".bmp"
        return "", ""
    for kind, child, parent, prop in conns:
        if kind != "OP" or parent not in mat_index or \
                child not in by_id or by_id[child].name != "Texture":
            continue
        key = _tex_key.get(prop or "")
        if not key:
            continue
        tex = by_id[child]
        rel = tex.child("RelativeFilename")
        fn = tex.child("FileName")
        path = (rel.props[0] if rel and rel.props else
                fn.props[0] if fn and fn.props else "")
        path = str(path).replace("\\", "/")
        video = video_of_texture.get(child)
        content = video.child("Content") if video is not None else None
        data = content.props[0] if content is not None and \
            content.props and isinstance(content.props[0],
                                         (bytes, bytearray)) else None
        mat = materials[mat_index[parent]]
        if data:
            mime, ext = _image_mime(bytes(data))
            name = ""
            if video is not None:
                for tag in ("RelativeFilename", "Filename", "FileName"):
                    node = video.child(tag)
                    if node is not None and node.props and \
                            str(node.props[0]) not in ("", "*0"):
                        name = str(node.props[0]).replace("\\", "/")
                        break
            if not name or name.startswith("*"):
                name = path if path and not path.startswith("*") else \
                    f"embedded_{len(images)}"
            if ext and "." not in name.rsplit("/", 1)[-1]:
                name += ext
            mat[key] = name
            mat[key.replace("_texture", "_image")] = len(images)
            images.append({"name": name.rsplit("/", 1)[-1].rsplit(".", 1)[0],
                           "mime": mime, "uri": None,
                           "data": bytes(data)})
        elif path and not path.startswith("*"):
            mat[key] = path
        elif video is not None and any(
                (video.child(tag) is not None
                 and video.child(tag).props
                 and str(video.child(tag).props[0])
                 not in ("",) and not str(
                     video.child(tag).props[0]).startswith("*"))
                for tag in ("RelativeFilename", "Filename",
                            "FileName")):
            # Wave38: assimp ASCII FBX writes Texture FileName "*0"
            # but the real name on the Video node ("checker", no
            # extension, no Content) -- it was dropped entirely.
            for tag in ("RelativeFilename", "Filename", "FileName"):
                node = video.child(tag)
                if node is not None and node.props and \
                        str(node.props[0]) and \
                        not str(node.props[0]).startswith("*"):
                    mat[key] = str(node.props[0]).replace("\\", "/")
                    break
        else:
            continue  # "*N" embedded ref with no Content: not a file
        if key == "base_color_texture":
            mat["has_base_color_texture"] = True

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
        joint_name, joint_id = "", None
        for kind, child, parent, _prop in conns:
            if parent == obj.props[0] and child in by_id and \
                    by_id[child].name == "Model":
                joint_id = child
                joint_name = _obj_name(by_id[child].props[1]) \
                    if len(by_id[child].props) > 1 else ""
        # cluster -> skin deformer -> geometry
        geom_id = None
        for parent_id, _ in parents.get(obj.props[0], []):
            for gp, _ in parents.get(parent_id, []):
                if gp in by_id and by_id[gp].name == "Geometry":
                    geom_id = gp
        if geom_id is not None:
            def _mat16(node_name):
                n = obj.child(node_name)
                if n is not None and n.props and \
                        isinstance(n.props[0], list) and len(n.props[0]) == 16:
                    return [float(v) for v in n.props[0]]
                return None
            clusters_by_geom.setdefault(geom_id, []).append({
                "name": joint_name or
                f"joint_{len(clusters_by_geom.get(geom_id, []))}",
                "joint_id": joint_id,
                "weights": {int(i): float(w) for i, w in zip(idxs, ws)},
                # FBX matrices are stored transposed vs our row-major
                # convention (translation in elements 12..14).
                "transform": _mat16("Transform"),
                "transform_link": _mat16("TransformLink"),
            })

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
            order = {c["joint_id"]: j for j, c in enumerate(clusters)}
            joint_nodes, ibm = [], []
            joint_ancestors = {}
            for j, c in enumerate(clusters):
                node = by_id.get(c["joint_id"])
                p = _props70(node) if node else {}
                parent = None
                ancestor = None
                for parent_id, _ in parents.get(c["joint_id"], []):
                    if parent_id in order:
                        parent = order[parent_id]
                    elif parent_id in by_id and \
                            by_id[parent_id].name == "Model":
                        ancestor = world_matrix(parent_id)
                t = [float(v) for v in
                     (p.get("Lcl Translation") or [0, 0, 0])[:3]]
                q = _euler_deg_to_quat(
                    (p.get("Lcl Rotation") or [0, 0, 0])[:3])
                sc = [float(v) for v in
                      (p.get("Lcl Scaling") or [1, 1, 1])[:3]]
                if parent is None and ancestor is not None and \
                        ancestor != list(_IDENT):
                    # Fold the non-joint ancestor (Blender rig Null,
                    # -90deg X) into the root joint: vertices are
                    # world-space, so the joint chain must be too.
                    # Without this, bind pose is exact but every
                    # animated pose misses the conjugation by the
                    # ancestor rotation (measured RMS 0.26 m).
                    joint_ancestors[j] = ancestor
                    _at, aq, asc = _decompose(ancestor)
                    t = list(_apply(ancestor, t))
                    q = _quat_mul(aq, q)
                    sc = [sc[i] * asc[i] for i in range(3)]
                joint_nodes.append({
                    "name": c["name"], "parent": parent,
                    "translation": t, "rotation": list(q), "scale": sc,
                })
                if c["transform_link"] is not None:
                    # TransformLink = joint bind world matrix (stored
                    # transposed); IBM = its inverse, column-major.
                    inv = _mat_inverse(_transpose(c["transform_link"]))
                    ibm.append(tuple(_transpose(inv)))
                else:
                    ibm.append(None)  # filled from joint chain below
            if any(v is None for v in ibm):
                worlds = [None] * len(joint_nodes)

                def _jw(j, seen=()):
                    if worlds[j] is None:
                        jn = joint_nodes[j]
                        local = _trs(
                            jn["translation"],
                            _quat_to_euler_deg(jn["rotation"]),
                            jn["scale"])
                        par = jn["parent"]
                        worlds[j] = (_mat_mul(_jw(par, seen + (j,)), local)
                                     if par is not None and
                                     par not in seen else local)
                    return worlds[j]

                for j in range(len(joint_nodes)):
                    if ibm[j] is None:
                        ibm[j] = tuple(_transpose(
                            _mat_inverse(_jw(j))))
            roots_j = [j for j, jn in enumerate(joint_nodes)
                       if jn["parent"] is None]
            skins.append({"joints": [c["name"] for c in clusters],
                          "joint_nodes": joint_nodes,
                          "skeleton": roots_j[0] if roots_j else 0,
                          "inverse_bind_matrices": ibm,
                          "joint_ancestors": joint_ancestors})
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
                        pairs = sorted(((j, c["weights"].get(vi, 0.0))
                                        for j, c in enumerate(clusters)),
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

    cameras, lights = _read_cameras_lights(objects, by_id, conns,
                                           parents, world_matrix)
    animations = _read_animations(
        objects, by_id, conns,
        skins[0]["joints"] if skins else [],
        skins[0].get("joint_ancestors") if skins else None)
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
        "cameras": cameras, "lights": lights, "images": images,
        "name": geom_names[0] if geom_names else "fbx",
        "metadata": {"fbx_version": version, "fbx_flavour": flavour,
                     "object_counts": counts,
                     "geometries": geom_names,
                     "global_settings": _props70(top.get("GlobalSettings")),
                     "has_skinning": bool(skins),
                     "has_animation": bool(animations),
                     "cameras": len(cameras), "lights": len(lights)},
    }


def _read_cameras_lights(objects, by_id, conns, parents, world_matrix):
    """Camera/Light Models + their NodeAttributes.

    FBX camera forward is the model +X axis (up +Y); converted to the
    glTF convention (forward -Z, up +Y, right +X) so world_matrix
    columns are [right, up, -forward].  FBX light travel direction
    is the model -Y axis (verified against the same Blender asset
    exported to USD: DistantLight -Z == FBX -Y)."""
    attr_of = {}
    for kind, child, parent, _prop in conns:
        if kind == "OO" and child in by_id and \
                by_id[child].name == "NodeAttribute":
            attr_of[parent] = by_id[child]
    cameras, lights = [], []
    for obj in objects.find_all("Model"):
        if len(obj.props) < 3:
            continue
        kind = str(obj.props[2])
        if kind not in ("Camera", "Light"):
            continue
        name = _obj_name(obj.props[1])
        attr = attr_of.get(obj.props[0])
        p = _props70(attr) if attr else {}
        world = world_matrix(obj.props[0])
        pos = (world[3], world[7], world[11])
        col = [[world[r * 4 + c] for r in range(3)] for c in range(3)]
        if kind == "Camera":
            # columns [right=col2, up=col1, -forward=-col0]
            wm = [col[2][0], col[1][0], -col[0][0], pos[0],
                  col[2][1], col[1][1], -col[0][1], pos[1],
                  col[2][2], col[1][2], -col[0][2], pos[2],
                  0, 0, 0, 1]
            fov_y = p.get("FieldOfViewY") or p.get("FieldOfView")
            fov_x = p.get("FieldOfViewX")
            aspect = None
            if p.get("AspectWidth") and p.get("AspectHeight"):
                aspect = float(p["AspectWidth"][0]) / \
                    float(p["AspectHeight"][0])
            elif fov_x and fov_y:
                aspect = (math.tan(math.radians(float(fov_x[0])) / 2) /
                          math.tan(math.radians(float(fov_y[0])) / 2))
            proj = p.get("CameraProjectionType") or [0]
            cameras.append({
                "name": name,
                "type": "orthographic" if int(proj[0]) == 1
                        else "perspective",
                "yfov": math.radians(float(fov_y[0])) if fov_y else None,
                "xfov": math.radians(float(fov_x[0])) if fov_x else None,
                "aspect": aspect,
                "znear": float(p["NearPlane"][0])
                         if p.get("NearPlane") else None,
                "zfar": float(p["FarPlane"][0])
                        if p.get("FarPlane") else None,
                "focal_length": float(p["FocalLength"][0])
                                if p.get("FocalLength") else None,
                "world_matrix": wm, "position": pos,
                "forward": tuple(col[0]), "up": tuple(col[1]),
            })
        else:
            ltype = int((p.get("LightType") or [0])[0])
            color = p.get("Color") or [1, 1, 1]
            direction = tuple(-v for v in col[1])
            lights.append({
                "name": name,
                "type": {0: "point", 1: "directional", 2: "spot",
                         3: "area", 4: "volume"}.get(ltype, "point"),
                "color": [float(color[i]) for i in range(3)],
                "intensity": float((p.get("Intensity") or [1.0])[0]),
                "position": pos, "world_matrix": world,
                "direction": direction,
                "inner_cone": math.radians(float(p["InnerAngle"][0]))
                              if p.get("InnerAngle") else None,
                "outer_cone": math.radians(float(p["OuterAngle"][0]))
                              if p.get("OuterAngle") else None,
            })
    return cameras, lights


def _read_animations(objects, by_id, conns, joint_names=(),
                     joint_ancestors=None):
    # curve -> (curvenode, axis prop); curvenode -> (model, Lcl path);
    # curvenode -> layer -> stack gives the animation (take) name.
    curve_target = {}
    node_target = {}
    layer_of_node, stack_of_layer = {}, {}
    for kind, child, parent, prop in conns:
        if child not in by_id or parent not in by_id:
            continue
        if kind == "OP":
            if by_id[child].name == "AnimationCurve":
                curve_target[child] = (parent, prop)
            elif by_id[child].name == "AnimationCurveNode":
                node_target[child] = (parent, prop)
        elif kind == "OO":
            if by_id[child].name == "AnimationCurveNode" and \
                    by_id[parent].name == "AnimationLayer":
                layer_of_node[child] = parent
            elif by_id[child].name == "AnimationLayer" and \
                    by_id[parent].name == "AnimationStack":
                stack_of_layer[child] = parent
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
        if path == "Lcl Scale":  # assimp's spelling on OP connections
            path = "Lcl Scaling"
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
        stack_id = stack_of_layer.get(layer_of_node.get(node_id))
        stack = by_id.get(stack_id)
        stack_name = _obj_name(stack.props[1]) \
            if stack and len(stack.props) > 1 else "fbx_animation"
        if stack is not None:
            sprops = _props70(stack)
            start = sprops.get("LocalStart")
            stop = sprops.get("LocalStop")
            if start and stop and times:
                # assimp's FBX exporter writes KeyTime 1000x too large
                # (ms ticks x FBX unit) while LocalStop is correct
                # seconds (wave37: 1s anim, keys at 0/500/1000s,
                # LocalStop=1s). Rescale only when keys overshoot the
                # stack span by ~1000x; correct files are untouched.
                span = (float(stop[0]) - float(start[0])) / \
                    FBX_TIME_PER_SECOND
                raw_span = max(times) - float(start[0]) / \
                    FBX_TIME_PER_SECOND
                if span > 0 and raw_span > span * 100 and \
                        abs(raw_span / span - 1000.0) < 10.0:
                    base = float(start[0]) / FBX_TIME_PER_SECOND
                    times = [base + (t - base) / 1000.0 for t in times]
            if start:
                offset = float(start[0]) / FBX_TIME_PER_SECOND
                times = [t - offset for t in times]
        key = (stack_name, name, path)
        entry = grouped.setdefault(key, {"times": times, "axes": {}})
        entry["axes"][axis] = values
    path_map = {"Lcl Translation": "translation", "Lcl Rotation": "rotation",
                "Lcl Scaling": "scale"}
    by_stack = {}
    for (stack_name, name, path), entry in grouped.items():
        axes = entry["axes"]
        n = len(entry["times"])
        values = [tuple(axes.get(f"d|{a}", [0.0] * n)[i] if i <
                         len(axes.get(f"d|{a}", [])) else 0.0
                         for a in "XYZ") for i in range(n)]
        if path == "Lcl Rotation":
            # Model convention is quaternion xyzw, FBX is euler degrees
            values = [_euler_deg_to_quat(v) for v in values]
        target_joint = (list(joint_names).index(name)
                        if name in joint_names else None)
        ancestor = (joint_ancestors or {}).get(target_joint)
        if ancestor is not None:
            _at, aq, asc = _decompose(ancestor)
            if path == "Lcl Translation":
                values = [_apply(ancestor, v) for v in values]
            elif path == "Lcl Rotation":
                values = [_quat_mul(aq, v) for v in values]
            elif path == "Lcl Scaling":
                values = [tuple(v[i] * asc[i] for i in range(3))
                          for v in values]
        by_stack.setdefault(stack_name, []).append({
            "target_joint": target_joint,
            "target_name": name,
            "path": path_map[path], "times": entry["times"],
            "values": values, "interpolation": "LINEAR"})
    return [{"name": stack_name, "channels": channels}
            for stack_name, channels in by_stack.items()]


# ---------------------------------------------------------------- writer
def _p70(entries):
    return Node("Properties70", [], [
        Node("P", [name, typ, label, flags, *vals])
        for name, typ, label, flags, vals in entries])


def _scene_tree(scene, ascii=False):
    name = scene.get("name") or "model"
    verts, faces = scene["vertices"], scene["faces"]
    normals, uvs = scene.get("normals") or [], scene.get("uvs") or []
    colors = scene.get("colors") or []
    materials = scene.get("materials") or []
    face_mats = scene.get("face_materials") or []
    next_id = [1000]

    def nid():
        next_id[0] += 1
        return _Long(next_id[0])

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
        geo_children.append(Node("LayerElementNormal", [0], [
            Node("Version", [101]),
            Node("Name", [""]),
            Node("MappingInformationType", ["ByPolygonVertex"]),
            Node("ReferenceInformationType", ["IndexToDirect"]),
            Node("Normals", [[float(c) for n in normals for c in n]]),
            Node("NormalsIndex", [[i for f in faces for i in f]]),
        ]))
        layer_elems.append(("LayerElementNormal", 0))
    if len(uvs) == len(verts):
        geo_children.append(Node("LayerElementUV", [0], [
            Node("Version", [101]),
            Node("Name", ["UVMap"]),
            Node("MappingInformationType", ["ByPolygonVertex"]),
            Node("ReferenceInformationType", ["IndexToDirect"]),
            Node("UV", [[float(c) for uv in uvs for c in uv]]),
            Node("UVIndex", [[i for f in faces for i in f]]),
        ]))
        layer_elems.append(("LayerElementUV", 0))
    if len(colors) == len(verts):
        geo_children.append(Node("LayerElementColor", [0], [
            Node("Version", [101]),
            Node("Name", ["COLOR_0"]),
            Node("MappingInformationType", ["ByPolygonVertex"]),
            Node("ReferenceInformationType", ["IndexToDirect"]),
            Node("Colors", [[float(c) for col in colors
                             for c in (list(col) + [1.0])[:4]]]),
            Node("ColorIndex", [[i for f in faces for i in f]]),
        ]))
        layer_elems.append(("LayerElementColor", 0))
    if materials:
        geo_children.append(Node("LayerElementMaterial", [0], [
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
    connections += [("OO", geo_id, model_id), ("OO", model_id, _Long(0))]
    for mat, mid in zip(materials, mat_ids):
        bc = (mat.get("base_color") or [0.8, 0.8, 0.8, 1.0])[:3]
        objects.append(Node("Material",
                            [mid, f"Material::{mat.get('name', 'mat')}", ""], [
            Node("Version", [102]), Node("ShadingModel", ["phong"]),
            Node("MultiLayer", [0]),
            _p70([("DiffuseColor", "Color", "", "A",
                   [float(bc[0]), float(bc[1]), float(bc[2])]),
                  ("EmissiveColor", "Color", "", "A",
                   [float(v) for v in
                    (list(mat.get("emissive") or [0, 0, 0]) + [0, 0, 0])[:3]]),
                  ("EmissiveFactor", "Number", "", "A", [1.0]),
                  ("ReflectionFactor", "Number", "", "A",
                   [float(mat.get("metallic", 0.0))]),
                  # assimp reads Reflectivity/Opacity/ShininessExponent
                  # (wave37: without them assimp read our FBX back as
                  # metallic 0, alpha 1, roughness 1). Shininess keeps
                  # Blender's x100 scale; the exponent uses assimp's
                  # x100 scale (assimp glTF roughness = 1-sqrt(s)/10).
                  ("Reflectivity", "double", "Number", "",
                   [float(mat.get("metallic", 0.0))]),
                  ("Shininess", "Number", "", "A",
                   [(1.0 - float(mat.get("roughness", 1.0))) ** 2 * 100.0]),
                  ("ShininessExponent", "Number", "", "A",
                   [(1.0 - float(mat.get("roughness", 1.0))) ** 2 * 100.0]),
                  ("Opacity", "double", "Number", "",
                   [float((list(mat.get("base_color")
                                 or [0, 0, 0, 1]) + [1])[3])]),
                  ("TransparencyFactor", "Number", "", "A",
                   [1.0 - float((list(mat.get("base_color")
                                       or [0, 0, 0, 1]) + [1])[3])])]),
        ]))
        connections.append(("OO", mid, model_id))
    # textures: Texture + Video per material slot (wave37: previously
    # dropped entirely). Embedded image bytes go in Video Content
    # (binary only; ASCII FBX carries the relative filename).
    _tex_prop = {"base_color_texture": "DiffuseColor",
                 "emissive_texture": "EmissiveColor",
                 "normal_texture": "NormalMap",
                 "roughness_texture": "ShininessExponent",
                 "metallic_texture": "ReflectionColor"}
    _images = scene.get("images") or []
    for mat, mid in zip(materials, mat_ids):
        for key, prop in _tex_prop.items():
            img = None
            idx = mat.get(key.replace("_texture", "_image"))
            if isinstance(idx, int) and 0 <= idx < len(_images):
                img = _images[idx]
            uri = mat.get(key)
            if isinstance(uri, dict):
                uri = uri.get("uri")
            if img is None and isinstance(uri, str):
                img = next((im for im in _images
                            if im.get("name") and
                            uri.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                            == im["name"]), None)
            data = img.get("data") if img else None
            if not data and (not isinstance(uri, str) or not uri
                             or uri.startswith("*")
                             or uri.startswith("bufferView:")):
                continue
            fname = uri if isinstance(uri, str) and uri and \
                not uri.startswith("*") else ""
            if fname and "." not in fname.rsplit("/", 1)[-1] and data:
                fname += ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" \
                    else ".jpg" if data[:3] == b"\xff\xd8\xff" else ""
            if not fname:
                fname = (img.get("name") or "texture") + \
                    (".png" if data[:8] == b"\x89PNG\r\n\x1a\n"
                     else ".jpg" if data[:3] == b"\xff\xd8\xff" else "")
            tex_id, vid_id = nid(), nid()
            vid_children = [Node("Type", ["Clip"])]
            if data and not ascii:
                vid_children.append(Node("Content", [bytes(data)]))
            vid_children += [
                _p70([("Path", "KString", "XRefUrl", "", [fname])]),
                Node("UseMipMap", [0]),
                Node("Filename", [fname]),
                Node("RelativeFilename", [fname]),
            ]
            objects.append(Node("Video", [vid_id, "Video::", "Clip"],
                                vid_children))
            objects.append(Node("Texture", [tex_id, "Texture::", ""], [
                Node("Type", ["TextureVideoClip"]),
                Node("Version", [202]),
                Node("TextureName", ["Texture::"]),
                _p70([("Translation", "Vector", "", "A", [0.0, 0.0, 0.0]),
                      ("Rotation", "Vector", "", "A", [0.0, 0.0, 0.0]),
                      ("Scaling", "Vector", "", "A", [1.0, 1.0, 1.0]),
                      ("CurrentTextureBlendMode", "enum", "", "", [0]),
                      ("UseMaterial", "bool", "", "", [1])]),
                Node("FileName", [fname]),
                Node("RelativeFilename", [fname]),
                Node("ModelUVTranslation", [0.0, 0.0]),
                Node("ModelUVScaling", [1.0, 1.0]),
                Node("Texture_Alpha_Source", ["None"]),
                Node("Cropping", [0, 0, 0, 0]),  # 4 values: assimp drops the texture with 3 (wave37)
            ]))
            connections += [("OO", vid_id, tex_id),
                            ("OP", tex_id, mid, prop)]

    # skin: joint LimbNode hierarchy + NodeAttribute Skeleton +
    # Skin/Cluster deformers with Transform/TransformLink + BindPose.
    # (Wave33 wrote flattened joints and bare clusters; assimp then
    # reported Bones=0. This mirrors assimp's own FBX exporter.)
    skins = scene.get("skins") or []
    jidx, jw = scene.get("joint_indices") or [], scene.get("joint_weights") or []
    joint_ids = {}          # joint index -> Model id
    joint_names = []
    if skins and len(jidx) == len(verts) and len(jw) == len(verts):
        skin = skins[0]
        joint_names = list(skin.get("joints") or [])
        joint_nodes = skin.get("joint_nodes") or \
            [{"name": n, "parent": None} for n in joint_names]
        ibm_raw = skin.get("inverse_bind_matrices") or []
        # local + world bind matrices (row-major internal convention)
        local_mats, world_mats = [], []
        for j, jn in enumerate(joint_nodes):
            if "matrix" in jn:  # glTF column-major
                m = jn["matrix"]
                local = [float(m[c * 4 + r]) for r in range(4)
                         for c in range(4)]
                t = [local[3], local[7], local[11]]
                s_ = [math.sqrt(sum(local[r * 4 + c] ** 2 for r in range(3)))
                      or 1.0 for c in range(3)]
                rot_m = [[local[r * 4 + c] / s_[c] for c in range(3)]
                         for r in range(3)]
                # rotation matrix -> euler via quaternion-free extraction
                ay = math.asin(max(-1.0, min(1.0, -rot_m[2][0])))
                if abs(math.cos(ay)) > 1e-8:
                    eul = [math.degrees(math.atan2(rot_m[2][1], rot_m[2][2])),
                           math.degrees(ay),
                           math.degrees(math.atan2(rot_m[1][0], rot_m[0][0]))]
                else:
                    eul = [0.0, math.degrees(ay),
                           math.degrees(math.atan2(-rot_m[0][1], rot_m[1][1]))]
            else:
                t = [float(v) for v in (jn.get("translation")
                                        or [0, 0, 0])[:3]]
                s_ = [float(v) for v in (jn.get("scale") or [1, 1, 1])[:3]]
                eul = _quat_to_euler_deg(jn.get("rotation")
                                         or [0, 0, 0, 1])
                local = _trs(t, eul, s_)
            local_mats.append((t, eul, s_, local))
        def _world(j, seen=()):
            if world_mats[j] is not None:
                return world_mats[j]
            parent = joint_nodes[j].get("parent")
            if parent is not None and 0 <= parent < len(joint_nodes) \
                    and parent not in seen and parent != j:
                world_mats[j] = _mat_mul(_world(parent, seen + (j,)),
                                         local_mats[j][3])
            else:
                world_mats[j] = local_mats[j][3]
            return world_mats[j]
        world_mats = [None] * len(joint_nodes)
        for j in range(len(joint_nodes)):
            _world(j)
        skin_id = nid()
        objects.append(Node("Deformer", [skin_id, "Deformer::Skin", "Skin"],
                            [Node("Version", [101]),
                             Node("Link_DeformAcuracy", [50.0]),
                             Node("SkinningType", ["Linear"])]))
        connections.append(("OO", skin_id, geo_id))
        for j, joint_name in enumerate(joint_names):
            joint_id, attr_id, cluster_id = nid(), nid(), nid()
            joint_ids[j] = joint_id
            t, eul, s_, _local = local_mats[j]
            objects.append(Node("Model",
                                [joint_id, f"Model::{joint_name}", "LimbNode"],
                                [Node("Version", [232]),
                                 _p70([("RotationActive", "bool", "", "",
                                        [1]),
                                       ("DefaultAttributeIndex", "int",
                                        "Integer", "", [0]),
                                       ("InheritType", "enum", "", "", [1]),
                                       ("Lcl Translation", "Lcl Translation",
                                        "", "A", t),
                                       ("Lcl Rotation", "Lcl Rotation",
                                        "", "A", eul),
                                       ("Lcl Scaling", "Lcl Scaling",
                                        "", "A", s_)]),
                                 Node("Shading", [True]),
                                 Node("Culling", ["CullingOff"])]))
            objects.append(Node("NodeAttribute",
                                [attr_id, "NodeAttribute::", "LimbNode"],
                                [Node("TypeFlags", ["Skeleton"]),
                                 _p70([("Color", "ColorRGB", "Color", "",
                                        [0.8, 0.8, 0.8]),
                                       ("Size", "double", "Number", "",
                                        [33.3333]),
                                       ("LimbLength", "double", "Number",
                                        "H", [1.0])])]))
            idxs = [v for v in range(len(verts))
                    if j in jidx[v] and jw[v][jidx[v].index(j)] > 0]
            if j < len(ibm_raw) and len(ibm_raw[j]) == 16:
                # stored column-major raw == FBX Transform as-is
                transform = [float(v) for v in ibm_raw[j]]
            else:
                transform = _transpose(_mat_inverse(world_mats[j]))
            objects.append(Node("Deformer",
                                [cluster_id, "SubDeformer::", "Cluster"], [
                Node("Version", [100]),
                Node("UserData", ["", ""]),
                Node("Indexes", [idxs]),
                Node("Weights", [[float(jw[v][jidx[v].index(j)])
                                   for v in idxs]]),
                Node("Transform", [transform]),
                Node("TransformLink", [_transpose(world_mats[j])]),
            ]))
            parent = joint_nodes[j].get("parent") \
                if j < len(joint_nodes) else None
            # parent joint id may not exist yet if joints are unordered;
            # resolved in a second pass below via joint_ids
            connections += [("OO", attr_id, joint_id),
                            ("OO", cluster_id, skin_id),
                            ("OO", joint_id, cluster_id)]
            if parent is None or not (0 <= parent < len(joint_names)):
                connections.append(("OO", joint_id, _Long(0)))
        for j, jn in enumerate(joint_nodes):
            parent = jn.get("parent")
            if parent is not None and 0 <= parent < len(joint_names) \
                    and j in joint_ids and parent in joint_ids:
                connections.append(("OO", joint_ids[j], joint_ids[parent]))
        # Pose BindPose: mesh model + every joint at its bind matrix
        pose_id = nid()
        pose_nodes = [Node("PoseNode", [], [
            Node("Node", [model_id]),
            Node("Matrix", [[float(v) for v in _IDENT]])])]
        for j in range(len(joint_names)):
            pose_nodes.append(Node("PoseNode", [], [
                Node("Node", [joint_ids[j]]),
                Node("Matrix", [_transpose(world_mats[j])])]))
        objects.append(Node("Pose", [pose_id, "Pose::BindPose", "BindPose"],
                            [Node("Type", ["BindPose"]),
                             Node("Version", [100]),
                             Node("NbPoseNodes", [len(pose_nodes)]),
                             *pose_nodes]))

    # animation: one stack+layer per animation, curve node per channel
    # targeted at the JOINT model (wave33 targeted the mesh model and
    # assimp reported Animations=0), curve per axis with KeyAttr*.
    animations = scene.get("animations") or []
    takes = []
    anim_stop = 0
    for anim in animations:
        channels = [c for c in anim.get("channels", [])
                    if c.get("path") in ("translation", "rotation", "scale")
                    and c.get("times")]
        if not channels:
            continue
        anim_name = anim.get("name") or "Take 001"
        t_start = min(min(c["times"]) for c in channels)
        t_stop = max(max(c["times"]) for c in channels)
        anim_stop = max(anim_stop,
                        round(t_stop * FBX_TIME_PER_SECOND))
        k_start = _Long(round(t_start * FBX_TIME_PER_SECOND))
        k_stop = _Long(round(t_stop * FBX_TIME_PER_SECOND))
        stack_id, layer_id = nid(), nid()
        objects.append(Node("AnimationStack",
                            [stack_id, f"AnimStack::{anim_name}", ""], [
            _p70([("Description", "KString", "", "", [""]),
                  ("LocalStart", "KTime", "Time", "", [k_start]),
                  ("LocalStop", "KTime", "Time", "", [k_stop]),
                  ("ReferenceStart", "KTime", "Time", "", [k_start]),
                  ("ReferenceStop", "KTime", "Time", "", [k_stop])])]))
        objects.append(Node("AnimationLayer",
                            [layer_id, "AnimLayer::BaseLayer", ""], [
            _p70([("Weight", "Number", "", "A", [100.0]),
                  ("Mute", "bool", "", "", [0]),
                  ("Solo", "bool", "", "", [0]),
                  ("Lock", "bool", "", "", [0]),
                  ("Color", "ColorRGB", "Color", "", [0.8, 0.8, 0.8]),
                  ("BlendMode", "enum", "", "", [0])])]))
        connections.append(("OO", layer_id, stack_id))
        takes.append((anim_name, k_start, k_stop))
        path_map = {"translation": "Lcl Translation",
                    "rotation": "Lcl Rotation", "scale": "Lcl Scaling"}
        node_name = {"translation": "T", "rotation": "R", "scale": "S"}
        for ch in channels:
            target_id = model_id
            tj = ch.get("target_joint")
            if tj is not None and tj in joint_ids:
                target_id = joint_ids[tj]
            elif ch.get("target_name") in joint_names:
                target_id = joint_ids[joint_names.index(ch["target_name"])]
            default = 1.0 if ch["path"] == "scale" else 0.0
            node_id = nid()
            objects.append(Node(
                "AnimationCurveNode",
                [node_id, f"AnimCurveNode::{node_name[ch['path']]}", ""], [
                    _p70([(f"d|{a}", "Number", "", "A", [default])
                          for a in "XYZ"])]))
            connections += [("OO", node_id, layer_id),
                            ("OP", node_id, target_id, path_map[ch["path"]])]
            ch_values = ch["values"]
            if ch.get("interpolation") == "CUBICSPLINE" and \
                    len(ch_values) == 3 * len(ch["times"]):
                # glTF cubic keys are (in-tangent, value, out-tangent)
                # triples; FBX curves here carry key values only
                # (tangents lost, stated in module docstring).
                ch_values = ch_values[1::3]
            if ch["path"] == "rotation":
                vals3 = [_quat_to_euler_deg(v) if len(v) == 4
                         else [float(x) for x in v[:3]]
                         for v in ch_values]
            else:
                vals3 = [[float(v[i]) if len(v) > i else default
                          for i in range(3)] for v in ch_values]
            for axis_i, axis in enumerate("XYZ"):
                curve_id = nid()
                times = [_Long(round(t * FBX_TIME_PER_SECOND))
                         for t in ch["times"]]
                vals = [float(v[axis_i]) for v in vals3]
                objects.append(Node("AnimationCurve",
                                    [curve_id, "AnimCurve::", ""], [
                    Node("Default", [vals[0] if vals else default]),
                    Node("KeyVer", [4009]),
                    Node("KeyTime", [times]),
                    Node("KeyValueFloat", [vals]),
                    Node("KeyAttrFlags", [[0]]),
                    Node("KeyAttrDataFloat", [[0.0, 0.0, 0.0, 0.0]]),
                    Node("KeyAttrRefCount", [[len(times)]]),
                ]))
                connections.append(("OP", curve_id, node_id, f"d|{axis}"))

    header = Node("FBXHeaderExtension", [], [
        Node("FBXHeaderVersion", [1003]), Node("FBXVersion", [7400]),
        Node("Creator", ["Ashen fbx_io (native subset)"]),
    ])
    # Definitions with per-class ObjectType counts (assimp/SDK read
    # these; wave33 wrote only Version+Count)
    type_counts = {"GlobalSettings": 1}
    for o in objects:
        type_counts[o.name] = type_counts.get(o.name, 0) + 1
    definitions = Node("Definitions", [], [
        Node("Version", [100]), Node("Count", [len(objects) + 1]),
        *[Node("ObjectType", [t], [Node("Count", [n])])
          for t, n in type_counts.items()]])
    roots = [header,
             Node("GlobalSettings", [], [Node("Version", [1000]),
                  _p70([("UpAxis", "int", "Integer", "", [1]),
                        ("UpAxisSign", "int", "Integer", "", [1]),
                        ("FrontAxis", "int", "Integer", "", [2]),
                        ("FrontAxisSign", "int", "Integer", "", [1]),
                        ("CoordAxis", "int", "Integer", "", [0]),
                        ("CoordAxisSign", "int", "Integer", "", [1]),
                        ("UnitScaleFactor", "double", "Number", "", [1.0]),
                        ("OriginalUnitScaleFactor", "double", "Number", "",
                         [1.0]),
                        ("TimeMode", "enum", "", "", [11]),
                        ("TimeSpanStart", "KTime", "Time", "",
                         [_Long(0)]),
                        ("TimeSpanStop", "KTime", "Time", "",
                         [_Long(anim_stop)])])]),
             definitions,
             Node("Objects", [], objects),
             Node("Connections", [], [
                 Node("C", list(c)) for c in connections])]
    if takes:
        roots.append(Node("Takes", [], [
            Node("Current", [takes[0][0]]),
            *[Node("Take", [t_name], [
                Node("FileName", [t_name.replace(" ", "_") + ".tak"]),
                Node("LocalTime", [k0, k1]),
                Node("ReferenceTime", [k0, k1])])
              for t_name, k0, k1 in takes]]))
    return roots


def _write_binary(roots):
    def prop_bytes(v):
        if isinstance(v, bool):
            return b"C" + struct.pack("<B", int(v))
        if isinstance(v, int):
            return b"L" + struct.pack("<q", v) if isinstance(v, _Long) \
                or abs(v) > 2**31 - 1 else b"I" + struct.pack("<i", v)
        if isinstance(v, float):
            return b"D" + struct.pack("<d", v)
        if isinstance(v, (bytes, bytearray)):
            return b"R" + struct.pack("<I", len(v)) + bytes(v)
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
                if any(isinstance(x, _Long) or abs(x) > 2**31 - 1
                       for x in v):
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
    roots = _scene_tree(scene, ascii=ascii)
    data = _write_ascii(roots) if ascii else _write_binary(roots)
    if path is not None:
        Path(path).write_bytes(data)
    return data
