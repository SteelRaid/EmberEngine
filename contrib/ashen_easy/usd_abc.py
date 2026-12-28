"""Wave8: USD (USDA) hierarchy/time-samples/variants + Alembic Ogawa subset.

Pure Python, stdlib only.  Honest scope:

* USD: USDA *text* layers only (no USDC binary -- that still needs pxr).
  Nested ``def``/``over`` prims, layer metadata, ``xformOp:*`` local
  transforms composed to world space (``xformOpOrder`` honoured),
  ``.timeSamples`` on points / xform ops / scalars (linear interpolation,
  clamped at the ends, matching USD's default), and variant sets:
  ``variantSet "look" = { "red" { over ... } }`` with the selection taken
  from prim metadata ``variants = { string look = "red" }`` or a caller
  override.  Mesh evaluation returns world-space triangulated geometry.
  References/payloads/inherits/specializes composition arcs and
  subdivision are NOT evaluated (material *binding* path and
  subdivisionScheme are reported per mesh); such prims/properties are
  parsed and reported, never silently treated as geometry.
  faceVarying normals/primvars:st (incl. :indices, incl. time-sampled
  indices as Blender writes them) expand to per-corner vertices;
  Cube/Sphere/Cylinder/Cone/Capsule/Plane prims tessellate;
  rotateXYZ/ZYX/... and orient quaternions compose.  Wave34:
  ``stage.scene_extras()`` extracts UsdGeom cameras (focal/aperture
  FOV, clipping, world matrix), UsdLux lights, and UsdSkel
  (Skeleton joints/bindTransforms/restTransforms + SkelAnimation
  translations/rotations/scales timeSamples -> skins/animations in
  the glTF convention: joint parents from joint paths, root joint
  folded with its ancestor world transform, inverse bind =
  inverse(ancestor * bindTransform) column-major, times in seconds
  from timeCodesPerSecond with startTimeCode subtracted); mesh
  entries carry primvars:skel:jointIndices/jointWeights expanded to
  the evaluated vertices.
* Alembic: the Ogawa container + Alembic meta-schema subset -- archive
  header/metadata/time-samplings/indexed-metadata, object hierarchy,
  compound/scalar/array properties (POD types, extent, homogeneous flag,
  changed-index sample mapping), and PolyMesh-style ``.geom`` extraction
  (``P`` / ``faceIndices`` / ``faceCounts``, optional ``N``).  Reader and
  writer.  HDF5-flavour .abc is detected and refused plainly.  Sample
  16-byte SpookyHash prefixes are skipped on read and written as zeroes;
  interop with the C++ Alembic SDK is therefore *unverified* here (no
  alembic/pxr installed), while our own round-trip is fully tested.
  mesh_at applies the .xform chain (matrix / translate-rotate-scale
  subset) and reads .geom uv ({vals,indices} or plain array);
  Camera/Curves/full XformOp stacks are exposed as generic properties,
  not interpreted.

    from usd_abc import parse_usda, build_usda, write_abc, read_abc
    stage = parse_usda(open("shot.usda").read())
    meshes = stage.evaluate(time=12.5, variants={"/World/Hero": {"look": "red"}})
    arc = read_abc("cache.abc"); print(arc.objects(), arc.mesh_at(1.0))
"""
from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["UsdPrim", "UsdStage", "parse_usda", "build_usda",
           "OgawaError", "AlembicArchive", "read_abc", "write_abc",
           "detect_abc_flavour"]


# ------------------------------------------------------------------ math
def _mat_mul(a, b):
    return [sum(a[r * 4 + k] * b[k * 4 + c] for k in range(4))
            for r in range(4) for c in range(4)]  # row-major, col vectors


_IDENT = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def _apply(m, p):
    return tuple(m[r * 4] * p[0] + m[r * 4 + 1] * p[1]
                 + m[r * 4 + 2] * p[2] + m[r * 4 + 3] for r in range(3))


def _apply_normal(m, n):
    """Normal through inverse-transpose of m's upper 3x3, renormalised.

    Vertices were world-transformed on import but normals were passed
    through raw, so any rotated prim (the usual Blender USD export)
    carried wrong normals.  Cofactor matrix / det == inverse-transpose.
    """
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


def _translate(t):
    return [1, 0, 0, t[0], 0, 1, 0, t[1], 0, 0, 1, t[2], 0, 0, 0, 1]


def _scale(s):
    return [s[0], 0, 0, 0, 0, s[1], 0, 0, 0, 0, s[2], 0, 0, 0, 0, 1]


def _rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "X":
        return [1, 0, 0, 0, 0, c, -s, 0, 0, s, c, 0, 0, 0, 0, 1]
    if axis == "Y":
        return [c, 0, s, 0, 0, 1, 0, 0, -s, 0, c, 0, 0, 0, 0, 1]
    return [c, -s, 0, 0, s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def _transpose(m):
    return [m[c * 4 + r] for r in range(4) for c in range(4)]


def _mat_inverse(m):
    """Gauss-Jordan inverse of a row-major 4x4 (identity if singular)."""
    a = [[float(m[r * 4 + c]) for c in range(4)] +
         [1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-15:
            return list(_IDENT)
        a[col], a[piv] = a[piv], a[col]
        div = a[col][col]
        a[col] = [x / div for x in a[col]]
        for r in range(4):
            if r != col and a[r][col]:
                f = a[r][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col])]
    return [a[r][4 + c] for r in range(4) for c in range(4)]


def _usd_matrix(v):
    """USD matrix4d value (row tuples, translation last row) ->
    internal row-major matrix (translation in last column)."""
    rows = [tuple(float(x) for x in r) for r in v]
    return [rows[c][r] for r in range(4) for c in range(4)]


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def _decompose(m):
    """Row-major affine -> (translation, quat xyzw, scale)."""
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


# ------------------------------------------------------------------ USDA
_TOKEN_RE = re.compile(r"""
    (?P<ws>\s+)
  | (?P<comment>\#[^\n]*)
  | (?P<string>"(?:[^"\\]|\\.)*")
  | (?P<asset>@[^@]*@)
  | (?P<path></[^>]*>)
  | (?P<number>-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_:.\-]*)
  | (?P<punct>.)
""", re.X)


def _tokenize(text):
    toks = []
    for m in _TOKEN_RE.finditer(text):
        kind = m.lastgroup
        if kind in ("ws", "comment"):
            continue
        toks.append((kind, m.group()))
    return toks


@dataclass
class UsdPrim:
    name: str
    type: str = ""
    specifier: str = "def"          # def | over | class
    properties: dict = field(default_factory=dict)       # name -> value
    time_samples: dict = field(default_factory=dict)     # name -> {t: value}
    children: list = field(default_factory=list)
    variant_sets: dict = field(default_factory=dict)     # set -> {sel: [prims]}
    metadata: dict = field(default_factory=dict)         # raw-ish parsed
    path: str = ""
    property_metadata: dict = field(default_factory=dict)  # name -> meta

    def child(self, name):
        return next((c for c in self.children if c.name == name), None)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


class _Parser:
    def __init__(self, text):
        if text[:8] == "PXR-USDC":
            raise ValueError("binary USDC layer: needs pxr (usd-core); "
                             "convert with usdcat to .usda first")
        self.toks = _tokenize(text)
        self.i = 0

    def peek(self, ahead=0):
        j = self.i + ahead
        return self.toks[j] if j < len(self.toks) else (None, None)

    def next(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expect(self, val):
        kind, got = self.next()
        if got != val:
            raise ValueError(f"USDA parse: expected {val!r}, got {got!r} "
                             f"at token {self.i}")
        return got

    # -- values ------------------------------------------------------
    def value(self):
        kind, tok = self.next()
        if tok == "[":
            out = []
            while self.peek()[1] != "]":
                out.append(self.value())
                if self.peek()[1] == ",":
                    self.next()
            self.expect("]")
            return out
        if tok == "(":
            out = []
            while self.peek()[1] != ")":
                out.append(self.value())
                if self.peek()[1] == ",":
                    self.next()
            self.expect(")")
            return tuple(out)
        if tok == "{":
            out = {}
            while self.peek()[1] != "}":
                k = self.value()
                # dict entries:  key = value   or   type key = value
                if self.peek()[1] not in ("=", ":") and self.peek()[0] == "ident":
                    k = self.next()[1]
                if self.peek()[1] not in ("=", ":"):
                    raise ValueError("USDA dict entry missing = or :")
                self.next()
                out[k] = self.value()
                if self.peek()[1] == ",":
                    self.next()
            self.expect("}")
            return out
        if kind == "number":
            return float(tok) if any(c in tok for c in ".eE") else int(tok)
        if kind == "string":
            return tok[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        if kind in ("asset", "path"):
            return tok
        if tok == "true":
            return True
        if tok == "false":
            return False
        if tok == "None":
            return None
        return tok  # bare token value

    def metadata_parens(self):
        """Consume '( ... )' prim/layer metadata; return parsed dict.

        Handles the entries evaluation needs (variantSets, variants,
        defaultPrim, time codes, upAxis...); other entries are kept as
        parsed values where the grammar allows, else skipped by balance.
        """
        self.expect("(")
        meta = {}
        while self.peek()[1] != ")":
            kind, key = self.next()
            if key in ("customData", "dictionary"):
                if self.peek()[1] == "=":
                    self.next()
                if self.peek()[1] == "{":
                    self.value()
                continue
            if self.peek()[1] == "=":
                self.next()
                meta[key] = self.value()
            # bare flags / unrecognised entries: ignore token
        self.expect(")")
        return meta

    # -- prims -------------------------------------------------------
    def prim(self, parent_path):
        spec = self.next()[1]                      # def/over/class
        type_name = ""
        if self.peek()[0] == "ident":
            type_name = self.next()[1]
        kind, name_tok = self.next()
        if kind != "string":
            raise ValueError(f"USDA parse: prim name must be quoted, "
                             f"got {name_tok!r}")
        prim = UsdPrim(name=name_tok[1:-1], type=type_name, specifier=spec)
        prim.path = parent_path + "/" + prim.name
        if self.peek()[1] == "(":
            prim.metadata = self.metadata_parens()
        self.expect("{")
        self.body(prim)
        self.expect("}")
        return prim

    def body(self, prim):
        while self.peek()[1] not in ("}", None):
            kind, tok = self.peek()
            if tok in ("def", "over", "class"):
                prim.children.append(self.prim(prim.path))
            elif tok == "variantSet":
                self.next()
                set_name = self.next()[1][1:-1]
                self.expect("=")
                self.expect("{")
                sels = {}
                while self.peek()[1] != "}":
                    sel = self.next()[1][1:-1]     # "red"
                    if self.peek()[1] == "(":
                        self.metadata_parens()
                    self.expect("{")
                    holder = UsdPrim(name=sel, path=prim.path)
                    self.body(holder)
                    self.expect("}")
                    sels[sel] = holder
                self.expect("}")
                prim.variant_sets[set_name] = sels
            elif tok == "rel":
                self.next()
                rel_name = self.next()[1]
                if self.peek()[1] == "=":
                    self.next()
                    prim.properties[rel_name] = self.value()
                elif self.peek()[1] == "(":
                    self.metadata_parens()
            else:
                self.property(prim)

    def property(self, prim):
        # [uniform|custom|varying]* type name [.timeSamples] [= value] [(meta)]
        words = []
        while self.peek()[0] == "ident":
            words.append(self.next()[1])
            if self.peek()[1] == "[":      # type[] array suffix
                self.next(); self.expect("]")
            if self.peek()[1] in ("=", "("):
                break
            # name may be last ident before '=' / '(' / next statement;
            # stop once we have type+name and next isn't a qualifier chain
            if len(words) >= 2 and self.peek()[0] == "ident" \
                    and words[-1] not in ("uniform", "custom", "varying"):
                # could be 'token[] xformOpOrder' style already complete;
                # a further ident means this property had no value.
                break
        if not words:
            self.next()  # stray punctuation: skip, never loop forever
            return
        name = words[-1]
        if name.endswith(".timeSamples"):
            name = name[: -len(".timeSamples")]
            self.expect("=")
            samples = self.value()
            if not isinstance(samples, dict):
                raise ValueError(f"timeSamples for {name} must be a dict")
            prim.time_samples[name] = {float(t): v for t, v in samples.items()}
        elif self.peek()[1] == "=":
            self.next()
            prim.properties[name] = self.value()
        if self.peek()[1] == "(":
            prim.property_metadata[name] = self.metadata_parens()


_GEOMETRIC_PRIMS = ("Cube", "Sphere", "Cylinder", "Cone", "Capsule", "Plane")


def _geometric_prim(prim, time, at):
    """Tessellate a UsdGeom geometric prim (local space).

    Honours size/radius/height/axis properties (time-sampled too);
    segment counts are fixed and modest -- this is an evaluation
    convenience, not a subdivision surface.
    """
    def prop(name, default):
        v = at(prim, name, time)
        return float(v) if v is not None else default

    axis = str(prim.properties.get("axis") or "Y").upper()
    if prim.type == "Cube":
        s = prop("size", 2.0) / 2.0
        verts = [(x, y, z) for z in (-s, s) for y in (-s, s)
                 for x in (-s, s)]
        faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5),
                 (0, 5, 4), (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3),
                 (1, 2, 6), (1, 6, 5)]
        return verts, faces
    if prim.type == "Plane":
        w, ln = prop("width", 2.0) / 2.0, prop("length", 2.0) / 2.0
        if axis == "X":
            verts = [(0, -w, -ln), (0, w, -ln), (0, w, ln), (0, -w, ln)]
        elif axis == "Z":
            verts = [(-w, -ln, 0), (w, -ln, 0), (w, ln, 0), (-w, ln, 0)]
        else:
            verts = [(-w, 0, -ln), (w, 0, -ln), (w, 0, ln), (-w, 0, ln)]
        return verts, [(0, 1, 2), (0, 2, 3)]
    # lathe family around the axis: profile = [(radius, along), ...]
    seg = 24
    if prim.type == "Sphere":
        r = prop("radius", 1.0)
        profile = [(r * math.sin(a), r * math.cos(a))
                   for a in (math.pi * i / 12 for i in range(13))]
    elif prim.type == "Cylinder":
        r, h = prop("radius", 1.0), prop("height", 2.0) / 2.0
        profile = [(0.0, -h), (r, -h), (r, h), (0.0, h)]
    elif prim.type == "Cone":
        r, h = prop("radius", 1.0), prop("height", 2.0) / 2.0
        profile = [(0.0, -h), (r, -h), (0.0, h)]
    else:  # Capsule: cylinder + hemispherical caps, total height prop
        r, h = prop("radius", 0.5), prop("height", 1.0) / 2.0
        profile = [(r * math.sin(a), -h - r * math.cos(a))
                   for a in (math.pi * i / 12 for i in range(7))]
        profile += [(r * math.cos(a), h + r * math.sin(a))
                    for a in (math.pi * i / 12 for i in range(7))]
    verts, faces = [], []
    for radius, along in profile:
        for j in range(seg):
            a = 2 * math.pi * j / seg
            ring = (radius * math.cos(a), radius * math.sin(a))
            if axis == "X":
                verts.append((along, ring[0], ring[1]))
            elif axis == "Z":
                verts.append((ring[0], ring[1], along))
            else:
                verts.append((ring[0], along, ring[1]))
    for i in range(len(profile) - 1):
        for j in range(seg):
            a, b = i * seg + j, i * seg + (j + 1) % seg
            c, d = a + seg, b + seg
            faces += [(a, c, b), (b, c, d)]
    return verts, faces


@dataclass
class UsdStage:
    roots: list
    metadata: dict = field(default_factory=dict)

    def prims(self):
        for r in self.roots:
            yield from r.walk()

    def get(self, path):
        return next((p for p in self.prims() if p.path == path), None)

    @property
    def time_range(self):
        return (self.metadata.get("startTimeCode"),
                self.metadata.get("endTimeCode"))

    # -- evaluation --------------------------------------------------
    def _selected_variants(self, prim, overrides):
        sel = {}
        meta_vars = prim.metadata.get("variants") or {}
        if isinstance(meta_vars, dict):
            sel.update(meta_vars)
        for key in (prim.path, prim.name):
            if overrides and key in overrides:
                sel.update(overrides[key])
        return sel

    def _apply_variants(self, prim, overrides):
        """Return an effective copy: selected variant overs merged in."""
        eff = UsdPrim(prim.name, prim.type, prim.specifier,
                      dict(prim.properties),
                      {k: dict(v) for k, v in prim.time_samples.items()},
                      [], prim.variant_sets, prim.metadata, prim.path,
                      dict(prim.property_metadata))
        eff.children = [self._apply_variants(c, overrides)
                        for c in prim.children]
        for set_name, choice in self._selected_variants(prim, overrides).items():
            holder = prim.variant_sets.get(set_name, {}).get(choice)
            if holder is None:
                continue
            eff.properties.update(holder.properties)
            for k, v in holder.time_samples.items():
                eff.time_samples[k] = dict(v)
            for vc in holder.children:      # over/def inside the variant
                if vc.name == prim.name:    # over of the prim itself
                    eff.properties.update(vc.properties)
                    for k, v in vc.time_samples.items():
                        eff.time_samples[k] = dict(v)
                    continue
                existing = eff.child(vc.name)
                if existing is None:
                    eff.children.append(self._apply_variants(vc, overrides))
                else:
                    existing.properties.update(vc.properties)
                    for k, v in vc.time_samples.items():
                        existing.time_samples[k] = dict(v)
                    for gc in vc.children:
                        if existing.child(gc.name) is None:
                            existing.children.append(
                                self._apply_variants(gc, overrides))
        return eff

    @staticmethod
    def _at(prim, name, time):
        """Property value at time: timeSamples (linear, clamped) win."""
        samples = prim.time_samples.get(name)
        if samples:
            times = sorted(samples)
            if time is None or time <= times[0]:
                return samples[times[0]]
            if time >= times[-1]:
                return samples[times[-1]]
            for a, b in zip(times, times[1:]):
                if a <= time <= b:
                    va, vb = samples[a], samples[b]
                    f = 0.0 if b == a else (time - a) / (b - a)
                    return _lerp(va, vb, f)
        return prim.properties.get(name)

    def _local_matrix(self, prim, time):
        order = prim.properties.get("xformOpOrder")
        ops = [k for k in list(prim.properties) + list(prim.time_samples)
               if k.startswith("xformOp:")]
        if not order:
            rank = {"xformOp:translate": 0, "xformOp:rotateXYZ": 1,
                    "xformOp:rotateX": 1, "xformOp:rotateY": 1,
                    "xformOp:rotateZ": 1, "xformOp:scale": 2,
                    "xformOp:transform": 0}
            order = sorted(set(ops), key=lambda k: rank.get(k, 3))
        m = list(_IDENT)
        for op in order:
            if op == "!resetXformStack!":
                m = list(_IDENT)
                continue
            v = self._at(prim, op, time)
            if v is None:
                continue
            if op == "xformOp:translate":
                m = _mat_mul(m, _translate(v))
            elif op == "xformOp:scale":
                m = _mat_mul(m, _scale(v))
            elif op.startswith("xformOp:rotate") and len(op) == 17:
                # rotateXYZ: USD matrix is Rz*Ry*Rx (X rotation applied
                # first to column vectors); verified against pxr on a
                # Blender camera Xform (wave34).  The old Rx*Ry*Rz
                # order transposed multi-axis rotations.
                for axis, deg in reversed(list(zip(op[-3:], v))):
                    m = _mat_mul(m, _rot(axis, deg))
            elif op in ("xformOp:rotateX", "xformOp:rotateY", "xformOp:rotateZ"):
                m = _mat_mul(m, _rot(op[-1], float(v)))
            elif op == "xformOp:orient":
                # quatf/quatd (w, x, y, z) in USD text form
                w, x, y, z = (float(c) for c in v)
                ln = math.sqrt(w*w + x*x + y*y + z*z) or 1.0
                w, x, y, z = w/ln, x/ln, y/ln, z/ln
                m = _mat_mul(m, [
                    1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 0,
                    2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 0,
                    2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), 0,
                    0, 0, 0, 1])
            elif op == "xformOp:transform":
                # USD matrix4d: row-major, translation in last row.
                rows = [tuple(r) for r in v]
                gm = [rows[c][r] for r in range(4) for c in range(4)]
                m = _mat_mul(m, gm)
            # unknown xformOp:* ignored (reported via prim properties)
        return m

    def evaluate(self, time=None, variants=None):
        """World-space meshes at `time` with variant selections applied.

        Returns [{path, type, vertices, faces, normals, uvs, visible}];
        invisible prims are included with visible=False, not dropped.
        """
        out = []
        # UsdPreviewSurface values (Blender USD export: Material prim with
        # a Shader child carrying inputs:diffuseColor/roughness/...).
        # Binding alone used to yield a white default material.
        by_path = {q.path: q for r in self.roots for q in r.walk()}

        def preview_surface(binding):
            mat = by_path.get(binding or "")
            if mat is None:
                return None
            for sh in [mat] + list(mat.walk()):
                props = sh.properties
                if not any(k.startswith("inputs:") for k in props):
                    continue
                def vec(name, default):
                    v = props.get("inputs:" + name)
                    return [float(x) for x in v] if v is not None else default
                diffuse = vec("diffuseColor", [1, 1, 1])
                opacity = props.get("inputs:opacity", 1.0)
                # Follow .connect to UsdUVTexture nodes so texture
                # references survive import (file stays external).
                tex = {}
                for inp, key in (("diffuseColor", "base_color_texture"),
                                 ("emissiveColor", "emissive_texture"),
                                 ("roughness", "roughness_texture"),
                                 ("metallic", "metallic_texture"),
                                 ("normal", "normal_texture")):
                    conn = str(props.get(f"inputs:{inp}.connect", ""))
                    target = conn.strip("<>").split(".outputs")[0]
                    node = by_path.get(target)
                    if node is not None:
                        f = node.properties.get("inputs:file")
                        if f:
                            tex[key] = str(f).strip("@")
                if "base_color_texture" not in tex:
                    for node in mat.walk():
                        if node.properties.get("info:id") == "UsdUVTexture":
                            f = node.properties.get("inputs:file")
                            if f:
                                tex["base_color_texture"] = str(f).strip("@")
                            break
                return {"name": mat.name, **tex,
                        "has_base_color_texture":
                            "base_color_texture" in tex,
                        "base_color": diffuse[:3] + [float(opacity)],
                        "metallic": float(props.get("inputs:metallic", 0.0)),
                        "roughness": float(props.get("inputs:roughness", 1.0)),
                        "emissive": vec("emissiveColor", [0, 0, 0])[:3],
                        "usd_binding": binding,
                        "shader": props.get("info:id", "")}
            return None

        def visit(prim, parent_m, parent_visible):
            world = _mat_mul(parent_m, self._local_matrix(prim, time))
            vis = parent_visible and \
                self._at(prim, "visibility", time) != "invisible"
            if prim.type == "Mesh":
                pts = self._at(prim, "points", time) or []
                counts = prim.properties.get("faceVertexCounts") or []
                idx = prim.properties.get("faceVertexIndices") or []
                polys, at = [], 0
                if counts:
                    for n in counts:
                        polys.append(list(idx[at:at + n])); at += n
                else:
                    polys = [list(idx[i:i + 3])
                             for i in range(0, len(idx) - 2, 3)]
                normals = [tuple(n) for n in
                           (self._at(prim, "normals", time) or [])]
                # primvars:st may be indexed (primvars:st:indices) and
                # faceVarying (one value per face corner, the usual
                # Blender/Houdini export) or vertex-interpolated.
                st = [tuple(u) for u in
                      (self._at(prim, "primvars:st", time) or [])]
                st_idx = self._at(prim, "primvars:st:indices", time)
                if st_idx:
                    st = [st[i] for i in st_idx if 0 <= i < len(st)]
                n_corners = sum(len(p) for p in polys)
                _disp = prim.properties.get("primvars:displayColor") or []
                _disp_idx = self._at(
                    prim, "primvars:displayColor:indices", time)
                _disp_n = len(_disp_idx) if _disp_idx else len(_disp)
                face_varying = (len(normals) == n_corners
                                and len(normals) != len(pts)) or \
                               (len(st) == n_corners and len(st) != len(pts)) or \
                               (_disp_n == n_corners and _disp_n != len(pts))
                binding = prim.properties.get("material:binding") or ""
                binding = str(binding).strip("<>") or None
                display = [tuple(float(c) for c in v) for v in
                           (prim.properties.get("primvars:displayColor")
                            or [])]
                d_idx = self._at(prim, "primvars:displayColor:indices",
                                 time)
                if d_idx:
                    display = [display[i] for i in d_idx
                               if 0 <= i < len(display)]
                _op = prim.properties.get("primvars:displayOpacity") or []
                _op_idx = self._at(
                    prim, "primvars:displayOpacity:indices", time)
                if _op_idx:
                    _op = [_op[i] for i in _op_idx if 0 <= i < len(_op)]
                if _op and len(_op) == len(display):
                    display = [tuple(c[:3]) + (float(_op[i]),)
                               for i, c in enumerate(display)]
                # UsdSkel binding primvars (vertex interpolation,
                # elementSize influences per vertex; Blender = 3)
                j_idx_flat = self._at(
                    prim, "primvars:skel:jointIndices", time) or []
                j_w_flat = self._at(
                    prim, "primvars:skel:jointWeights", time) or []
                j_elem = int(prim.property_metadata.get(
                    "primvars:skel:jointIndices", {}).get(
                        "elementSize", 0) or 0)
                if not j_elem and pts and j_idx_flat:
                    j_elem = max(1, len(j_idx_flat) // len(pts))
                joint_src = []
                if j_idx_flat and j_elem:
                    for vi in range(len(pts)):
                        pairs = sorted(
                            ((int(j_idx_flat[vi * j_elem + k]),
                              float(j_w_flat[vi * j_elem + k])
                              if vi * j_elem + k < len(j_w_flat) else 0.0)
                             for k in range(j_elem)
                             if vi * j_elem + k < len(j_idx_flat)),
                            key=lambda q: -q[1])[:4]
                        total = sum(w for _, w in pairs) or 1.0
                        joint_src.append((
                            tuple(j for j, _ in pairs)
                            + (0,) * (4 - len(pairs)),
                            tuple(w / total for _, w in pairs)
                            + (0.0,) * (4 - len(pairs))))
                entry = {
                    "path": prim.path, "type": prim.type, "visible": vis,
                    "material_binding": binding,
                    "material": preview_surface(binding),
                    "subdivision_scheme":
                        prim.properties.get("subdivisionScheme"),
                    "world_matrix": world,
                }
                tri_poly = []       # output triangle -> source polygon
                if face_varying:
                    # expand to one vertex per face corner so per-corner
                    # normals/UVs survive in a per-vertex model
                    verts, faces, out_n, out_uv, out_c = [], [], [], [], []
                    out_ji, out_jw = [], []
                    corner = 0
                    for pi_, poly in enumerate(polys):
                        ids = []
                        for vi in poly:
                            ids.append(len(verts))
                            verts.append(_apply(world, tuple(pts[vi])))
                            if len(normals) == n_corners:
                                out_n.append(_apply_normal(
                                    world, normals[corner]))
                            elif len(normals) == len(pts):
                                out_n.append(_apply_normal(
                                    world, normals[vi]))
                            if len(st) == n_corners:
                                out_uv.append(st[corner])
                            elif len(st) == len(pts):
                                out_uv.append(st[vi])
                            if len(display) == n_corners:
                                out_c.append(display[corner])
                            elif len(display) == len(pts):
                                out_c.append(display[vi])
                            if joint_src:
                                out_ji.append(joint_src[vi][0])
                                out_jw.append(joint_src[vi][1])
                            corner += 1
                        faces += [(ids[0], ids[i], ids[i + 1])
                                  for i in range(1, len(ids) - 1)]
                        tri_poly += [pi_] * max(0, len(ids) - 2)
                    entry.update(vertices=verts, faces=faces,
                                 normals=out_n, uvs=out_uv, colors=out_c,
                                 face_varying=True,
                                 joint_indices=out_ji,
                                 joint_weights=out_jw)
                else:
                    faces = []
                    for pi_, poly in enumerate(polys):
                        faces += [(poly[0], poly[i], poly[i + 1])
                                  for i in range(1, len(poly) - 1)]
                        tri_poly += [pi_] * max(0, len(poly) - 2)
                    entry.update(
                        vertices=[_apply(world, tuple(p)) for p in pts],
                        faces=faces,
                        normals=[_apply_normal(world, n) for n in normals],
                        uvs=st, colors=display, face_varying=False,
                        joint_indices=[j for j, _ in joint_src],
                        joint_weights=[w for _, w in joint_src])
                # GeomSubset children (per-face material assignment,
                # the Blender/Houdini multi-material USD layout).
                subset_mats, face_mat_idx = [], [None] * len(entry["faces"])
                for child in prim.children:
                    if child.type != "GeomSubset":
                        continue
                    if str(child.properties.get(
                            "elementType", "face")).strip('"') != "face":
                        continue
                    sb = str(child.properties.get(
                        "material:binding") or "").strip("<>") or None
                    if sb is None:
                        continue
                    local = len(subset_mats)
                    subset_mats.append({"binding": sb,
                                        "material": preview_surface(sb)})
                    for poly_i in child.properties.get("indices") or []:
                        for ti, tp in enumerate(tri_poly):
                            if tp == int(poly_i):
                                face_mat_idx[ti] = local
                if subset_mats:
                    entry["subset_materials"] = subset_mats
                    entry["face_material_indices"] = face_mat_idx
                out.append(entry)
            elif prim.type in _GEOMETRIC_PRIMS:
                verts, faces = _geometric_prim(prim, time, self._at)
                out.append({
                    "path": prim.path, "type": prim.type, "visible": vis,
                    "vertices": [_apply(world, v) for v in verts],
                    "faces": faces, "normals": [], "uvs": [],
                    "material_binding": str(
                        prim.properties.get("material:binding") or ""
                    ).strip("<>") or None,
                    "subdivision_scheme": None, "world_matrix": world,
                    "face_varying": False,
                })
            for c in prim.children:
                visit(c, world, vis)

        for root in self.roots:
            visit(self._apply_variants(root, variants), list(_IDENT), True)
        return out


    def scene_extras(self, time=None, variants=None):
        """Cameras, lights, UsdSkel skins + animations (wave34).

        Returns {cameras, lights, skins, animations} in the same
        conventions as the glTF/FBX loaders (world-space cameras with
        -Z forward, joint parents as indices, quaternion xyzw,
        inverse bind matrices column-major, animation times in
        seconds).  A root joint is folded with the Skeleton prim's
        ancestor world transform (Blender exports the rig under a
        -90deg X root), exactly as in fbx_io."""
        cameras, lights, skins, animations = [], [], [], []
        tcps = float(self.metadata.get("timeCodesPerSecond")
                     or self.metadata.get("framesPerSecond") or 24)
        start = float(self.metadata.get("startTimeCode") or 0)
        by_path = {}

        def visit(prim, parent_m):
            world = _mat_mul(parent_m, self._local_matrix(prim, time))
            by_path[prim.path] = (prim, world)
            pos = (world[3], world[7], world[11])
            col = [[world[r * 4 + c] for r in range(3)] for c in range(3)]
            if prim.type == "Camera":
                focal = float(prim.properties.get("focalLength") or 50.0)
                vap = float(prim.properties.get("verticalAperture")
                            or 20.955)
                hap = float(prim.properties.get("horizontalAperture")
                            or 36.0)
                clip = prim.properties.get("clippingRange") or (None, None)
                cameras.append({
                    "name": prim.name, "path": prim.path,
                    "type": str(prim.properties.get("projection")
                                or "perspective"),
                    "yfov": 2 * math.atan(vap / (2 * focal)),
                    "xfov": 2 * math.atan(hap / (2 * focal)),
                    "aspect": hap / vap if vap else None,
                    "znear": float(clip[0]) if clip[0] is not None else None,
                    "zfar": float(clip[1]) if clip[1] is not None else None,
                    "focal_length": focal,
                    "world_matrix": world, "position": pos,
                    "forward": tuple(-v for v in col[2]),
                    "up": tuple(col[1])})
            elif prim.type.endswith("Light"):
                color = prim.properties.get("inputs:color") or (1, 1, 1)
                lights.append({
                    "name": prim.name, "path": prim.path,
                    "type": {"SphereLight": "point",
                             "DistantLight": "directional",
                             "RectLight": "area", "DiskLight": "area",
                             "CylinderLight": "area",
                             "DomeLight": "dome"}.get(
                                 prim.type, prim.type),
                    "color": [float(color[i]) for i in range(3)],
                    "intensity": float(
                        prim.properties.get("inputs:intensity") or 1.0),
                    "position": pos, "world_matrix": world,
                    "direction": tuple(-v for v in col[2])})
            for c in prim.children:
                visit(c, world)

        for root in self.roots:
            visit(self._apply_variants(root, variants), list(_IDENT))

        for path, (prim, world) in by_path.items():
            if prim.type != "Skeleton":
                continue
            joint_paths = [str(j) for j in
                           prim.properties.get("joints") or []]
            if not joint_paths:
                continue
            index_of = {jp: i for i, jp in enumerate(joint_paths)}
            bind = prim.properties.get("bindTransforms") or []
            rest = prim.properties.get("restTransforms") or []
            ancestor = world
            _at, aq, asc = _decompose(ancestor)
            joint_nodes, ibm = [], []
            for i, jp in enumerate(joint_paths):
                parent_path = jp.rsplit("/", 1)[0] if "/" in jp else ""
                parent = index_of.get(parent_path)
                if i < len(rest):
                    t, q, sc = _decompose(_usd_matrix(rest[i]))
                else:
                    t, q, sc = [0, 0, 0], (0, 0, 0, 1), [1, 1, 1]
                if parent is None and ancestor != list(_IDENT):
                    t = list(_apply(ancestor, t))
                    q = _quat_mul(aq, q)
                    sc = [sc[k] * asc[k] for k in range(3)]
                joint_nodes.append({
                    "name": jp.rsplit("/", 1)[-1], "parent": parent,
                    "translation": [float(v) for v in t],
                    "rotation": [float(v) for v in q],
                    "scale": [float(v) for v in sc]})
                if i < len(bind):
                    world_bind = _mat_mul(ancestor, _usd_matrix(bind[i]))
                    ibm.append(tuple(_transpose(
                        _mat_inverse(world_bind))))
                else:
                    ibm.append(tuple(float(v) for v in _IDENT))
            skins.append({
                "joints": [jn["name"] for jn in joint_nodes],
                "joint_paths": joint_paths,
                "joint_nodes": joint_nodes,
                "skeleton": next(
                    (i for i, jn in enumerate(joint_nodes)
                     if jn["parent"] is None), 0),
                "inverse_bind_matrices": ibm,
                "skeleton_path": path})
            # SkelAnimation (rel skel:animationSource, else any child)
            anim_prim = None
            src = str(prim.properties.get("skel:animationSource")
                      or "").strip("<>")
            if src in by_path:
                anim_prim = by_path[src][0]
            else:
                anim_prim = next(
                    (c for c in prim.children
                     if c.type == "SkelAnimation"), None)
            if anim_prim is None:
                continue
            channels = []
            for prop, path_name in (("translations", "translation"),
                                    ("rotations", "rotation"),
                                    ("scales", "scale")):
                samples = anim_prim.time_samples.get(prop)
                if samples:
                    codes = sorted(samples)
                    per_code = [samples[c] for c in codes]
                elif anim_prim.properties.get(prop):
                    codes = [start]
                    per_code = [anim_prim.properties[prop]]
                else:
                    continue
                times = [(c - start) / tcps for c in codes]
                for j in range(len(joint_paths)):
                    values = []
                    for vals in per_code:
                        v = vals[j] if j < len(vals) else \
                            ((1, 0, 0, 0) if prop == "rotations"
                             else (0, 0, 0))
                        if prop == "rotations":
                            # quatf (w,x,y,z) -> xyzw
                            v = (float(v[1]), float(v[2]), float(v[3]),
                                 float(v[0]))
                        else:
                            v = tuple(float(x) for x in v[:3])
                        if joint_nodes[j]["parent"] is None and \
                                ancestor != list(_IDENT):
                            if prop == "translations":
                                v = _apply(ancestor, v)
                            elif prop == "rotations":
                                v = _quat_mul(aq, v)
                            else:
                                v = tuple(v[k] * asc[k] for k in range(3))
                        values.append(v)
                    channels.append({
                        "target_joint": j,
                        "target_name": joint_nodes[j]["name"],
                        "path": path_name, "times": times,
                        "values": values, "interpolation": "LINEAR"})
            if channels:
                animations.append({"name": anim_prim.name,
                                   "channels": channels})
        return {"cameras": cameras, "lights": lights, "skins": skins,
                "animations": animations}


def _lerp(a, b, f):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a + (b - a) * f
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) \
            and len(a) == len(b):
        out = [_lerp(x, y, f) for x, y in zip(a, b)]
        return tuple(out) if isinstance(a, tuple) else out
    return a if f < 0.5 else b   # non-interpolatable: nearest-ish hold


def parse_usda(text):
    """Parse USDA text (or a path to a .usda file) into a UsdStage."""
    if isinstance(text, (str, Path)) and "\n" not in str(text) \
            and Path(text).exists():
        text = Path(text).read_text()
    p = _Parser(text)
    metadata = {}
    if p.peek()[1] == "(":
        metadata = p.metadata_parens()
    roots = []
    while p.peek()[1] is not None:
        if p.peek()[1] in ("def", "over", "class"):
            roots.append(p.prim(""))
        else:
            p.next()
    if not roots:
        raise ValueError("no prims in USDA layer")
    return UsdStage(roots, metadata)


def _fmt_val(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return f"{v:.9g}"
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, tuple):
        return "(" + ", ".join(_fmt_val(x) for x in v) + ")"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt_val(x) for x in v) + "]"
    raise ValueError(f"cannot write USDA value {v!r}")


def build_usda(spec, metadata=None):
    """Write USDA from a nested dict spec (round-trips through parse_usda).

    spec: {name, type, translate/rotateXYZ/scale, points, counts, indices,
           normals, uvs, visibility, time_samples:{prop:{t:value}},
           variant_sets:{set:{sel:{properties..., children:[...]}}},
           variants:{set:sel}, children:[spec...]}
    """
    lines = ["#usda 1.0"]
    if metadata:
        lines.append("(")
        for k, v in metadata.items():
            lines.append(f"    {k} = {_fmt_val(v)}")
        lines.append(")")

    def emit(node, depth, specifier="def"):
        pad = "    " * depth
        meta = []
        if node.get("variant_sets"):
            meta.append("variantSets = ["
                        + ", ".join(f'"{s}"' for s in node["variant_sets"])
                        + "]")
        if node.get("variants"):
            inner = ", ".join(f'string {k} = "{v}"'
                              for k, v in node["variants"].items())
            meta.append("variants = { " + inner + " }")
        head = f'{pad}{specifier} {node.get("type", "Xform")} "{node["name"]}"'
        if meta:
            head += " (\n" + "".join(f"{pad}    {m}\n" for m in meta) + pad + ")"
        lines.append(head + " {")
        ip = pad + "    "
        order = []
        for op, key, typ in (("xformOp:translate", "translate", "double3"),
                             ("xformOp:rotateXYZ", "rotateXYZ", "float3"),
                             ("xformOp:scale", "scale", "float3")):
            if key in node:
                lines.append(f"{ip}{typ} {op} = {_fmt_val(tuple(node[key]))}")
                order.append(op)
        for op in (node.get("time_samples") or {}):
            if op.startswith("xformOp:") and op not in order:
                order.insert(0, op)
        if order:
            lines.append(f"{ip}uniform token[] xformOpOrder = "
                         + _fmt_val(order))
        if "visibility" in node:
            lines.append(f'{ip}token visibility = "{node["visibility"]}"')
        if "points" in node:
            pts = [tuple(p) for p in node["points"]]
            lines.append(f"{ip}point3f[] points = {_fmt_val(pts)}")
        if "normals" in node:
            lines.append(f"{ip}normal3f[] normals = "
                         + _fmt_val([tuple(n) for n in node["normals"]]))
        if "uvs" in node:
            lines.append(f"{ip}float2[] primvars:st = "
                         + _fmt_val([tuple(u) for u in node["uvs"]])
                         + ' (interpolation = "vertex")')
        if "counts" in node:
            lines.append(f"{ip}int[] faceVertexCounts = "
                         + _fmt_val(list(node["counts"])))
        if "indices" in node:
            lines.append(f"{ip}int[] faceVertexIndices = "
                         + _fmt_val(list(node["indices"])))
        for prop, samples in (node.get("time_samples") or {}).items():
            typ = {"points": "point3f[]", "xformOp:translate": "double3",
                   "xformOp:scale": "float3"}.get(prop, "double")
            body = ", ".join(
                f"{t}: {_fmt_val([tuple(x) for x in v] if prop == 'points' else tuple(v) if isinstance(v, (list, tuple)) else v)}"
                for t, v in sorted(samples.items()))
            lines.append(f"{ip}{typ} {prop}.timeSamples = {{ {body} }}")
        for set_name, sels in (node.get("variant_sets") or {}).items():
            lines.append(f'{ip}variantSet "{set_name}" = {{')
            for sel, content in sels.items():
                lines.append(f'{ip}    "{sel}" {{')
                for child in content.get("children", []):
                    emit(child, depth + 2, child.get("specifier", "over"))
                if any(content.get(k) is not None for k in
                       ("points", "visibility", "time_samples")):
                    over = {"name": node["name"],
                            "type": node.get("type", "Mesh"),
                            **{k: content[k] for k in
                               ("points", "visibility", "time_samples")
                               if k in content}}
                    emit(over, depth + 2, "over")
                lines.append(f"{ip}    }}")
            lines.append(f"{ip}}}")
        for child in node.get("children", []):
            emit(child, depth + 1, child.get("specifier", "def"))
        lines.append(pad + "}")

    emit(spec, 0)
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ Ogawa
class OgawaError(ValueError):
    pass


_DATA_BIT = 1 << 63
_POD = {0: ("B", 1), 1: ("B", 1), 2: ("b", 1), 3: ("H", 2), 4: ("h", 2),
        5: ("I", 4), 6: ("i", 4), 7: ("Q", 8), 8: ("q", 8),
        9: ("e", 2), 10: ("f", 4), 11: ("d", 8), 12: (None, 1),
        13: (None, 4)}
_POD_BY_NAME = {"bool": 0, "uint8": 1, "int8": 2, "uint16": 3, "int16": 4,
                "uint32": 5, "int32": 6, "uint64": 7, "int64": 8,
                "float16": 9, "float32": 10, "float64": 11, "string": 12}


def detect_abc_flavour(data):
    if data[:5] == b"Ogawa":
        return "ogawa"
    if data[:8] == b"\x89HDF\r\n\x1a\n":
        return "hdf5"
    return "unknown"


class _Ogawa:
    """Random-access Ogawa container: groups + byte-stream data."""

    def __init__(self, data):
        self.data = data
        flavour = detect_abc_flavour(data)
        if flavour == "hdf5":
            raise OgawaError("HDF5-flavour Alembic: not supported by the "
                             "Ogawa subset; convert with abcconvert or "
                             "install the alembic library")
        if flavour != "ogawa" or len(data) < 16:
            raise OgawaError("not an Ogawa Alembic file (bad magic)")
        self.frozen = data[5] == 0xFF
        self.version = (data[6], data[7])
        self.root_offset = struct.unpack_from("<Q", data, 8)[0]

    def _u64(self, off):
        if off < 0 or off + 8 > len(self.data):
            raise OgawaError(f"Ogawa offset {off} out of bounds "
                             f"(file is {len(self.data)} bytes)")
        return struct.unpack_from("<Q", self.data, off)[0]

    def group_children(self, offset):
        """Child offsets of the group at `offset` (data-bit stripped
        separately via is_data())."""
        if offset & _DATA_BIT:
            raise OgawaError("expected Ogawa group, found data offset")
        n = self._u64(offset)
        if n > 1_000_000 or offset + 8 + 8 * n > len(self.data):
            raise OgawaError(f"Ogawa group at {offset} claims {n} "
                             "children: truncated or corrupt")
        return [self._u64(offset + 8 + 8 * i) for i in range(n)]

    def data_bytes(self, offset):
        if not offset & _DATA_BIT:
            raise OgawaError("expected Ogawa data, found group offset")
        off = offset & ~_DATA_BIT
        n = self._u64(off)
        if off + 8 + n > len(self.data):
            raise OgawaError(f"Ogawa data at {off} claims {n} bytes: "
                             "truncated or corrupt")
        return self.data[off + 8: off + 8 + n]

    @staticmethod
    def is_data(offset):
        return bool(offset & _DATA_BIT)


def _parse_metadata(text):
    out = {}
    for entry in text.split(";"):
        if "=" in entry:
            k, v = entry.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _fmt_metadata(meta):
    return ";".join(f"{k}={v}" for k, v in meta.items())


@dataclass
class AbcProperty:
    name: str
    kind: str                    # compound | scalar | array
    pod: int = 0
    extent: int = 1
    homogeneous: bool = False
    time_sampling_index: int | None = None
    next_sample_index: int = 0
    first_changed: int = 0
    last_changed: int = 0
    metadata: dict = field(default_factory=dict)
    children: list = field(default_factory=list)   # compound only
    _samples: list = field(default_factory=list)   # raw stored samples
    _dims: list = field(default_factory=list)

    def child(self, name):
        return next((c for c in self.children if c.name == name), None)

    def _stored_index(self, index):
        if not 0 <= index < max(self.next_sample_index, 1):
            raise IndexError(f"sample {index} out of range "
                             f"(next_sample_index={self.next_sample_index})")
        if index < self.first_changed:
            return 0
        if self.first_changed == self.last_changed == 0:
            return 0
        if index >= self.last_changed:
            return self.last_changed - self.first_changed + 1
        return index - self.first_changed + 1

    @property
    def sample_count(self):
        return self.next_sample_index

    def sample(self, index=0):
        """Decoded sample: scalar -> tuple/scalar; array -> list of
        tuples (extent>1) or flat list (extent==1)."""
        if self.kind == "compound":
            raise TypeError("compound property has no samples")
        raw = self._samples[self._stored_index(index)]
        fmt, size = _POD[self.pod]
        if fmt is None:      # string pod: NUL-separated in sample data
            return raw.split(b"\0")[0].decode("utf-8", "replace")
        count = len(raw) // size
        vals = list(struct.unpack(f"<{count}{fmt}", raw[:count * size]))
        if self.extent > 1:
            return [tuple(vals[i:i + self.extent])
                    for i in range(0, len(vals) - self.extent + 1,
                                   self.extent)]
        return vals[0] if self.kind == "scalar" and len(vals) == 1 else vals


@dataclass
class AbcObject:
    name: str
    metadata: dict = field(default_factory=dict)
    properties: AbcProperty | None = None     # compound root (.geom etc.)
    children: list = field(default_factory=list)
    path: str = ""

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


@dataclass
class AlembicArchive:
    root: AbcObject
    metadata: dict
    time_samplings: list        # [{max_sample, time_per_cycle, samples}]
    archive_version: int
    file_version: int
    frozen: bool = True

    def objects(self):
        return [o.path or "/" for o in self.root.walk()]

    def get(self, path):
        return next((o for o in self.root.walk() if o.path == path), None)

    def _sample_index(self, prop, time):
        if time is None or prop.time_sampling_index is None \
                or prop.time_sampling_index >= len(self.time_samplings):
            return 0
        ts = self.time_samplings[prop.time_sampling_index]
        times = ts["samples"]
        if not times:
            return 0
        tpc = ts.get("time_per_cycle", 0.0)
        if tpc and tpc > 0 and len(times) == 1:
            # uniform/cyclic sampling: samples[0] is start time,
            # one sample per time_per_cycle (Blender 24fps export)
            idx = int(round((time - times[0]) / tpc))
        else:  # acyclic: explicit sample times
            idx = min(range(len(times)),
                      key=lambda i: abs(times[i] - time))
        return max(0, min(idx, max(prop.sample_count - 1, 0)))

    def _xform_matrix(self, obj, time):
        """World matrix from .xform compounds up the object chain.

        Subset: a ``matrix`` array prop (extent 16, row-major with
        translation in the last row, Alembic convention) or scalar/array
        ``translate``/``rotate``(deg XYZ)/``scale`` props inside .xform.
        Full AbcGeom XformOp stacks are exposed as generic properties,
        not interpreted -- stated, not faked.
        """
        chain = []
        node = obj
        # walk() has no parent links; rebuild ancestry by path prefix
        parts = [p for p in obj.path.split("/") if p]
        for depth in range(len(parts), 0, -1):
            anc = self.get("/" + "/".join(parts[:depth]))
            if anc is not None:
                chain.append(anc)
        world = list(_IDENT)
        for anc in reversed(chain):
            xf = anc.properties.child(".xform") if anc.properties else None
            if xf is None:
                continue
            local = list(_IDENT)
            mat = xf.child("matrix") or xf.child(".vals")
            if mat is not None:
                # AbcGeom Xform: .vals holds the op values; a single
                # matrix op (Blender export) is 16 doubles, row-major
                # with translation in the last row.
                vals = mat.sample(self._sample_index(mat, time))
                flat = [c for v in vals for c in
                        (v if isinstance(v, tuple) else (v,))]
                if len(flat) >= 16:
                    rows = [flat[i * 4:(i + 1) * 4] for i in range(4)]
                    local = [rows[c][r] for r in range(4) for c in range(4)]
            else:
                def vec(name, default):
                    p = xf.child(name)
                    if p is None:
                        return default
                    v = p.sample(self._sample_index(p, time))
                    if isinstance(v, list) and v and \
                            isinstance(v[0], tuple):
                        v = v[0]
                    return tuple(v) if isinstance(v, (list, tuple)) \
                        else default
                local = _mat_mul(_translate(vec("translate", (0, 0, 0))),
                                 _mat_mul(
                                     _rot("Z", vec("rotate", (0, 0, 0))[2]),
                                     _mat_mul(
                                         _rot("Y", vec("rotate", (0, 0, 0))[1]),
                                         _mat_mul(
                                             _rot("X", vec("rotate",
                                                           (0, 0, 0))[0]),
                                             _scale(vec("scale",
                                                        (1, 1, 1)))))))
            world = _mat_mul(world, local)
        return world

    def mesh_at(self, time=None, path=None):
        """First (or named) PolyMesh-style object as triangulated mesh.

        Vertices are world-space (.xform chain applied); UVs come from
        the .geom ``uv`` compound ({vals, indices}) or a plain ``uv``
        array prop when present.
        """
        for obj in self.root.walk():
            if path and obj.path != path:
                continue
            geom = obj.properties.child(".geom") if obj.properties else None
            if geom is None or geom.child("P") is None:
                continue
            p_prop = geom.child("P")
            world = self._xform_matrix(obj, time)
            verts = [_apply(world, tuple(v)) for v in
                     p_prop.sample(self._sample_index(p_prop, time))]
            # Blender/Alembic writes .faceIndices/.faceCounts (dot
            # prefix); Ashen's own writer used the bare names.
            idx_prop = geom.child(".faceIndices") or \
                geom.child("faceIndices")
            cnt_prop = geom.child(".faceCounts") or \
                geom.child("faceCounts")
            faces, corner_src = [], []
            if idx_prop is not None and cnt_prop is not None:
                idx = idx_prop.sample(self._sample_index(idx_prop, time))
                counts = cnt_prop.sample(self._sample_index(cnt_prop, time))
                at = 0
                for n in counts:
                    poly = idx[at:at + n]
                    for i in range(1, len(poly) - 1):
                        faces.append((poly[0], poly[i], poly[i + 1]))
                        # source polygon-corner index per tri corner,
                        # so faceVarying channels survive quad fans
                        corner_src += [at, at + i, at + i + 1]
                    at += n
            normals = []
            if geom.child("N") is not None:
                n_prop = geom.child("N")
                if n_prop.kind == "compound":
                    # Real Alembic/Blender indexed normals: N/{vals,indices}
                    vals_p = n_prop.child(".vals") or n_prop.child("vals")
                    idx_p = n_prop.child(".indices") or n_prop.child("indices")
                    if vals_p is not None:
                        vals = [tuple(v) for v in vals_p.sample(
                            self._sample_index(vals_p, time))]
                        if idx_p is not None:
                            idxs = idx_p.sample(
                                self._sample_index(idx_p, time))
                            normals = [vals[i] for i in idxs
                                       if 0 <= i < len(vals)]
                        else:
                            normals = vals
                else:
                    normals = [tuple(v) for v in
                               n_prop.sample(self._sample_index(n_prop, time))]
                normals = [_apply_normal(world, n) for n in normals]
            # vertex colours: .arbGeomParams Cf/Cd (rgba/rgb geom
            # param, .vals/.indices or plain array; fvr = per-corner)
            colors = []
            arb = geom.child(".arbGeomParams") or \
                geom.child("arbGeomParams")
            if arb is not None:
                for param in arb.children:
                    if param.metadata.get("interpretation") not in \
                            ("rgba", "rgb") and param.name not in \
                            ("Cf", "Cd", "color", "Color"):
                        continue
                    if param.kind == "compound":
                        vals_p = param.child(".vals") or param.child("vals")
                        idx_p = param.child(".indices") or \
                            param.child("indices")
                        if vals_p is None:
                            continue
                        vals = [tuple(v) for v in vals_p.sample(
                            self._sample_index(vals_p, time))]
                        idxs = idx_p.sample(
                            self._sample_index(idx_p, time)) \
                            if idx_p is not None else []
                        colors = [vals[i] for i in idxs
                                  if 0 <= i < len(vals)] if idxs else vals
                    else:
                        colors = [tuple(v) for v in param.sample(
                            self._sample_index(param, time))]
                    colors = [c if len(c) == 4 else c + (1.0,)
                              for c in colors]
                    break
            uvs = []
            uv_prop = geom.child("uv") or geom.child(".uv")
            if uv_prop is not None and uv_prop.kind == "compound":
                vals_p = uv_prop.child(".vals") or uv_prop.child("vals")
                idx_p = uv_prop.child(".indices") or uv_prop.child("indices")
                if vals_p is not None:
                    vals = [tuple(v) for v in
                            vals_p.sample(self._sample_index(vals_p, time))]
                    if idx_p is not None:
                        idxs = idx_p.sample(self._sample_index(idx_p, time))
                        uvs = [vals[i] for i in idxs if 0 <= i < len(vals)]
                    else:
                        uvs = vals
            elif uv_prop is not None:
                uvs = [tuple(v) for v in
                       uv_prop.sample(self._sample_index(uv_prop, time))]
            # faceVarying channels are per polygon corner; remap
            # through the fan to per-triangle-corner
            def _remap(ch):
                if corner_src and len(ch) == max(corner_src) + 1 \
                        and len(ch) != len(corner_src):
                    return [ch[i] for i in corner_src]
                return ch
            normals, uvs, colors = _remap(normals), _remap(uvs), \
                _remap(colors)
            return {"path": obj.path, "vertices": verts, "faces": faces,
                    "normals": normals, "uvs": uvs, "colors": colors,
                    "world_matrix": world,
                    "sample_index": self._sample_index(p_prop, time)}
        raise OgawaError("no PolyMesh-style .geom/P object in archive"
                         + (f" at {path}" if path else ""))

    def meshes_at(self, time=None):
        """Every PolyMesh object (hierarchy scenes keep all meshes)."""
        out = []
        for obj in self.root.walk():
            geom = obj.properties.child(".geom") if obj.properties \
                else None
            if geom is not None and geom.child("P") is not None:
                out.append(self.mesh_at(time=time, path=obj.path))
        return out


def _decode_prop_headers(blob, indexed_meta):
    props, at = [], 0
    while at < len(blob):
        info = struct.unpack_from("<I", blob, at)[0]
        at += 4
        kind = {0: "compound", 1: "scalar", 2: "array"}[info & 0x3]
        hint = (info >> 2) & 0x3
        if hint > 2:
            raise OgawaError(f"bad property size hint {hint}")
        isize = (1, 2, 4)[hint]
        ifmt = {1: "B", 2: "H", 4: "I"}[isize]

        def read_int():
            nonlocal at
            v = struct.unpack_from("<" + ifmt, blob, at)[0]
            at += isize
            return v

        prop = AbcProperty(name="", kind=kind, pod=(info >> 4) & 0xF,
                           extent=(info >> 12) & 0xFF or 1,
                           homogeneous=bool(info & 0x0400))
        if kind != "compound":
            prop.next_sample_index = read_int()
            if info & 0x0200:
                prop.first_changed = read_int()
                prop.last_changed = read_int()
            elif info & 0x0800:
                prop.first_changed = prop.last_changed = 0
            else:
                prop.first_changed = 1
                prop.last_changed = max(prop.next_sample_index - 1, 0)
            if info & 0x0100:
                prop.time_sampling_index = read_int()
        name_len = read_int()
        prop.name = blob[at:at + name_len].decode("utf-8", "replace")
        at += name_len
        meta_index = (info >> 20) & 0xFF
        if meta_index == 0xFF:
            meta_len = read_int()
            prop.metadata = _parse_metadata(
                blob[at:at + meta_len].decode("utf-8", "replace"))
            at += meta_len
        elif meta_index < len(indexed_meta):
            prop.metadata = _parse_metadata(indexed_meta[meta_index])
        props.append(prop)
    return props


def read_abc(source):
    """Read an Ogawa .abc (path or bytes) into an AlembicArchive."""
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) \
        and Path(source).exists() else bytes(source)
    og = _Ogawa(data)
    root_children = og.group_children(og.root_offset)
    if len(root_children) < 6:
        raise OgawaError(f"Alembic root group has {len(root_children)} "
                         "children, expected >= 6")
    archive_version = struct.unpack("<i", og.data_bytes(root_children[0])[:4])[0]
    file_version = struct.unpack("<i", og.data_bytes(root_children[1])[:4])[0]
    metadata = _parse_metadata(
        og.data_bytes(root_children[3]).decode("utf-8", "replace"))
    # time samplings (child 4): repeated packed records
    blob, at, samplings = og.data_bytes(root_children[4]), 0, []
    while at + 16 <= len(blob):
        max_sample, tpc, n = struct.unpack_from("<IdI", blob, at)
        at += 16
        samples = list(struct.unpack_from(f"<{n}d", blob, at))
        at += 8 * n
        samplings.append({"max_sample": max_sample,
                          "time_per_cycle": tpc, "samples": samples})
    # indexed metadata (child 5): u8 length + string, repeated.
    # Index 0 is the implicit empty metadata (Alembic
    # ReadIndexedMetaData prepends it); stored entries start at 1.
    blob, at, indexed = og.data_bytes(root_children[5]), 0, [""]
    while at < len(blob):
        n = blob[at]
        at += 1
        indexed.append(blob[at:at + n].decode("utf-8", "replace"))
        at += n

    def read_compound(offset, seen):
        if offset == 0:
            # empty compound (e.g. arbGeomParams with no params):
            # real Ogawa writes a 0 group offset sentinel
            return AbcProperty(name="", kind="compound")
        if offset in seen:
            raise OgawaError("cycle in Ogawa property groups")
        seen = seen | {offset}
        children = og.group_children(offset)
        if not children:
            return AbcProperty(name="", kind="compound")
        headers = _decode_prop_headers(og.data_bytes(children[-1]), indexed)
        if len(headers) != len(children) - 1:
            raise OgawaError("compound property header/child count mismatch")
        for prop, child_off in zip(headers, children[:-1]):
            if prop.kind == "compound":
                sub = read_compound(child_off, seen)
                prop.children = sub.children
            else:
                sample_offs = og.group_children(child_off) \
                    if child_off else []

                def _data(off):
                    # offset 0 (data-bit set) = empty data sentinel,
                    # e.g. array dims derived from data size
                    if not og.is_data(off) or (off & ~_DATA_BIT) == 0:
                        return b""
                    return og.data_bytes(off)

                if prop.kind == "array":
                    pairs = list(zip(sample_offs[::2], sample_offs[1::2]))
                    for data_off, dims_off in pairs:
                        raw = _data(data_off)
                        prop._samples.append(raw[16:] if len(raw) >= 16
                                             else raw)
                        dims_raw = _data(dims_off)
                        prop._dims.append(
                            list(struct.unpack(
                                f"<{len(dims_raw) // 8}Q", dims_raw)))
                else:
                    for data_off in sample_offs:
                        raw = _data(data_off)
                        prop._samples.append(raw[16:] if len(raw) >= 16
                                             else raw)
        return AbcProperty(name="", kind="compound", children=headers)

    def read_object(offset, name, meta, path, seen):
        if offset in seen:
            raise OgawaError("cycle in Ogawa object groups")
        seen = seen | {offset}
        children = og.group_children(offset)
        if len(children) < 2:
            raise OgawaError(f"object group at {offset} has "
                             f"{len(children)} children, expected >= 2")
        obj = AbcObject(name=name, metadata=meta, path=path)
        obj.properties = read_compound(children[0], seen)
        # Child headers (last child): name + metadata index/inline,
        # then a 32-byte trailer (properties hash + children hash,
        # SpookyHash digests) in real Ogawa files -- ReadObjectHeaders
        # in Alembic's AbcCoreOgawa skips the last 32 bytes. Files
        # written by older Ashen versions have no trailer; try the
        # real layout first, then the legacy one.
        raw_blob = og.data_bytes(children[-1])

        def parse_headers(blob):
            at, out = 0, []
            while at < len(blob):
                if at + 4 > len(blob):
                    return None
                name_len = struct.unpack_from("<I", blob, at)[0]
                at += 4
                if name_len == 0 or at + name_len + 1 > len(blob):
                    return None
                cname = blob[at:at + name_len].decode("utf-8", "replace")
                at += name_len
                meta_index = blob[at]
                at += 1
                if meta_index == 0xFF:
                    if at + 4 > len(blob):
                        return None
                    meta_len = struct.unpack_from("<I", blob, at)[0]
                    at += 4
                    if at + meta_len > len(blob):
                        return None
                    cmeta = _parse_metadata(
                        blob[at:at + meta_len].decode("utf-8", "replace"))
                    at += meta_len
                elif meta_index < len(indexed):
                    cmeta = _parse_metadata(indexed[meta_index])
                else:
                    cmeta = {}
                out.append((cname, cmeta))
            return out

        headers = None
        if len(raw_blob) > 32:
            headers = parse_headers(raw_blob[:-32])
        if headers is None or len(headers) != len(children) - 2:
            headers = parse_headers(raw_blob)
        if headers is None:
            # no children: blob is just the 32 hash bytes
            headers = [] if len(children) == 2 else None
        if headers is None:
            raise OgawaError("unparseable Ogawa object headers")
        child_offs = children[1:-1]
        if len(headers) != len(child_offs):
            raise OgawaError("object header/child count mismatch")
        for (cname, cmeta), coff in zip(headers, child_offs):
            obj.children.append(read_object(
                coff, cname, cmeta, path + "/" + cname, seen))
        return obj

    root = read_object(root_children[2], "", metadata, "", frozenset())
    return AlembicArchive(root, metadata, samplings, archive_version,
                          file_version, frozen=og.frozen)


# -- Ogawa writer ------------------------------------------------------
class _Node:
    """Group (children=_Node list) or Data (payload=bytes)."""

    def __init__(self, children=None, payload=None):
        self.children = children
        self.payload = payload
        self.offset = 0

    @property
    def is_data(self):
        return self.payload is not None

    @property
    def size(self):
        return 8 + (len(self.payload) if self.is_data
                    else 8 * len(self.children))


def _serialize_ogawa(root_group):
    order = []

    def collect(node):
        for c in node.children or []:
            collect(c)
        order.append(node)

    collect(root_group)
    pos = 16
    for node in order:
        node.offset = pos
        pos += node.size
    out = bytearray(pos)
    out[0:5] = b"Ogawa"
    out[5] = 0xFF
    out[6], out[7] = 0, 1
    struct.pack_into("<Q", out, 8, root_group.offset)
    for node in order:
        if node.is_data:
            struct.pack_into("<Q", out, node.offset, len(node.payload))
            out[node.offset + 8: node.offset + 8 + len(node.payload)] = \
                node.payload
        else:
            struct.pack_into("<Q", out, node.offset, len(node.children))
            for i, c in enumerate(node.children):
                struct.pack_into("<Q", out, node.offset + 8 + 8 * i,
                                 c.offset | (_DATA_BIT if c.is_data else 0))
    return bytes(out)


def _encode_prop_header(prop, indexed_meta):
    kind_code = {"compound": 0, "scalar": 1, "array": 2}[prop.kind]
    # size hint: smallest int width holding every header integer
    ints = [len(prop.name.encode())]
    if prop.kind != "compound":
        ints += [prop.next_sample_index, prop.first_changed,
                 prop.last_changed]
        if prop.time_sampling_index is not None:
            ints.append(prop.time_sampling_index)
    meta_str = _fmt_metadata(prop.metadata)
    if meta_str in indexed_meta:
        meta_index = indexed_meta.index(meta_str)
    else:
        meta_index = 0xFF
        ints.append(len(meta_str.encode()))
    hint = 0 if max(ints) <= 0xFF else 1 if max(ints) <= 0xFFFF else 2
    isize, ifmt = ((1, "B"), (2, "H"), (4, "I"))[hint]
    info = kind_code | (hint << 2) | (prop.pod << 4) \
        | ((prop.extent & 0xFF) << 12) | (meta_index << 20)
    if prop.homogeneous:
        info |= 0x0400
    body = b""
    if prop.kind != "compound":
        if prop.time_sampling_index is not None:
            info |= 0x0100
        constant = prop.first_changed == 0 and prop.last_changed == 0
        default = prop.first_changed == 1 and \
            prop.last_changed == max(prop.next_sample_index - 1, 0)
        if constant:
            info |= 0x0800
        elif not default:
            info |= 0x0200
        body += struct.pack("<" + ifmt, prop.next_sample_index)
        if info & 0x0200:
            body += struct.pack("<" + ifmt, prop.first_changed)
            body += struct.pack("<" + ifmt, prop.last_changed)
        if info & 0x0100:
            body += struct.pack("<" + ifmt, prop.time_sampling_index)
    name = prop.name.encode()
    body += struct.pack("<" + ifmt, len(name)) + name
    if meta_index == 0xFF:
        mb = meta_str.encode()
        body += struct.pack("<" + ifmt, len(mb)) + mb
    return struct.pack("<I", info) + body


def _sample_bytes(prop, sample):
    fmt, _size = _POD[prop.pod]
    if fmt is None:
        return str(sample).encode() + b"\0"
    if isinstance(sample, (list, tuple)):
        flat = []
        for v in sample:
            flat += list(v) if isinstance(v, (list, tuple)) else [v]
    else:
        flat = [sample]
    return struct.pack(f"<{len(flat)}{fmt}", *flat)


def write_abc(path, objects, metadata=None, time_samplings=None):
    """Write an Ogawa .abc from an object spec; returns bytes written.

    objects: [{name, metadata:{}, properties:[prop...], children:[...]}]
    prop:    {name, kind: compound|scalar|array, pod: 'float32'|...,
              extent, homogeneous, time_sampling_index, metadata,
              samples:[...] (stored samples; see first/last_changed),
              first_changed, last_changed, next_sample_index,
              children:[prop...] for compound}
    A mesh object is just properties=[{name:'.geom', kind:'compound',
    children:[P array float32 extent3, faceIndices/faceCounts int32]}].
    """
    metadata = metadata or {}
    time_samplings = time_samplings or []
    indexed_meta = []

    def to_prop(spec):
        prop = AbcProperty(
            name=spec["name"], kind=spec.get("kind", "array"),
            pod=_POD_BY_NAME[spec.get("pod", "float32")],
            extent=spec.get("extent", 1),
            homogeneous=spec.get("homogeneous", False),
            time_sampling_index=spec.get("time_sampling_index"),
            metadata=spec.get("metadata", {}))
        samples = spec.get("samples", [])
        prop._samples = [_sample_bytes(prop, s) for s in samples]
        prop.next_sample_index = spec.get("next_sample_index", len(samples))
        if "first_changed" in spec:
            prop.first_changed = spec["first_changed"]
            prop.last_changed = spec.get("last_changed", prop.first_changed)
        elif len(samples) == 1 and prop.next_sample_index > 1:
            prop.first_changed = prop.last_changed = 0   # constant
        else:
            prop.first_changed = 1 if prop.next_sample_index > 1 else 0
            prop.last_changed = max(prop.next_sample_index - 1, 0)
            if prop.next_sample_index <= 1:
                prop.first_changed = prop.last_changed = 0
        prop.children = [to_prop(c) for c in spec.get("children", [])]
        return prop

    def compound_node(props):
        child_nodes, headers = [], b""
        for prop in props:
            headers += _encode_prop_header(prop, indexed_meta)
            if prop.kind == "compound":
                child_nodes.append(compound_node(prop.children))
            elif prop.kind == "array":
                nodes = []
                for raw in prop._samples:
                    nodes.append(_Node(payload=b"\0" * 16 + raw))
                    fmt, size = _POD[prop.pod]
                    count = len(raw) // (size * prop.extent) \
                        if fmt else 1
                    nodes.append(_Node(payload=struct.pack("<Q", count)))
                child_nodes.append(_Node(children=nodes))
            else:
                child_nodes.append(_Node(children=[
                    _Node(payload=b"\0" * 16 + raw)
                    for raw in prop._samples]))
        return _Node(children=child_nodes + [_Node(payload=headers)])

    def object_node(spec):
        props = [to_prop(p) for p in spec.get("properties", [])]
        children = spec.get("children", [])
        headers = b""
        for child in children:
            name = child["name"].encode()
            meta = _fmt_metadata(child.get("metadata", {})).encode()
            headers += struct.pack("<I", len(name)) + name + b"\xff" \
                + struct.pack("<I", len(meta)) + meta
        # Real Ogawa object-header data ends with 32 hash bytes
        # (properties + children SpookyHash digests). We write zeroes:
        # Alembic readers skip them on read, but dedup/change hashes
        # are therefore not meaningful -- stated, not faked.
        headers += b"\0" * 32
        return _Node(children=[compound_node(props)]
                     + [object_node(c) for c in children]
                     + [_Node(payload=headers)])

    root_obj = {"name": "", "properties": [], "children": objects}
    ts_blob = b""
    for ts in time_samplings:
        samples = ts.get("samples", [])
        ts_blob += struct.pack("<IdI", ts.get("max_sample",
                                               max(len(samples) - 1, 0)),
                               ts.get("time_per_cycle", 0.0), len(samples))
        ts_blob += struct.pack(f"<{len(samples)}d", *samples)
    indexed_blob = b"".join(bytes([len(m.encode())]) + m.encode()
                             for m in indexed_meta)
    root_group = _Node(children=[
        _Node(payload=struct.pack("<i", 0)),          # archive version
        _Node(payload=struct.pack("<i", 10800)),      # file version 1.8.0
        object_node(root_obj),
        _Node(payload=_fmt_metadata(metadata).encode()),
        _Node(payload=ts_blob),
        _Node(payload=indexed_blob),
    ])
    data = _serialize_ogawa(root_group)
    if path is not None:
        Path(path).write_bytes(data)
    return data
