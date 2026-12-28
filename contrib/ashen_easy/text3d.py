"""Real 3D text objects for Ashen: font glyphs extruded into meshes.

Blender-style text, made for an AI agent -- one call, real letters::

    from text3d import text_object, text_mesh, find_font

    title = text_object("ASHEN", size=1.4, depth=0.35, bevel=0.03,
                        at=(0, 0, 1.2), color=None)   # Z-up, metres
    mesh = title.mesh            # TextMesh: vertices/faces/uvs/groups
    print(title.bounds(), title.info["width"], mesh.face_count)
    core_mesh = title.to_ashen_mesh()   # real ashen_core Mesh, renderable
    title.save_obj("ashen.obj")
    letters = title.glyphs       # one mesh per character (animate apart)

    mesh = text_mesh("O8%", depth=0.2)  # shortcut: just the merged mesh

How it works (no placeholder, no slab): the font file's own glyph
outlines are parsed (TrueType ``glyf`` natively, stdlib only -- cmap,
hmtx advances, kern pairs, composite glyphs), quadratic/cubic curves
are flattened, contours are classified into outers and holes (the
counter of ``O``/``A``/``8`` is a real hole), caps are ear-clipped
with holes bridged in, and side walls + optional round bevel rings
close the solid.  Winding is outward (positive signed volume), front
face toward -Y like ``ashen_core.geometry.prism``.

Conventions: metres, Z-up.  ``size`` is the font em size (Blender
style), so cap height is ~0.7*size; ``info["cap_height"]`` reports
the measured value.  ``at`` is the alignment anchor: x per ``align``,
y = centre of the extrusion, z = baseline of the first line.

Honest limits: OpenType shaping is not done (no ligatures, no
complex-script reordering, GPOS kerning not read -- the classic
``kern`` table is).  CFF-flavoured .otf fonts need ``fontTools``
installed (used only to read outlines); .ttf needs nothing.  Bevel
expands the outline outward from the true glyph face (Blender
style), so caps always keep the real letter shape.
"""
from __future__ import annotations

import difflib
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "TextError", "Font", "TextMesh", "TextObject",
    "find_font", "load_font", "available_fonts",
    "text_object", "text_mesh", "cheat_sheet",
]


class TextError(ValueError):
    """A mistake with the fix written into the message."""


# ------------------------------------------------------------------ helpers
def _num(value, name, lo=None, strict_lo=False):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise TextError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(value):
        raise TextError(f"{name} must be finite, got {value!r}")
    if lo is not None and (value <= lo if strict_lo else value < lo):
        raise TextError(f"{name} must be {'>' if strict_lo else '>='} {lo}, "
                        f"got {value}")
    return value


def _vec3(value, name="at"):
    try:
        parts = [float(v) for v in value]
    except (TypeError, ValueError) as exc:
        raise TextError(f"{name} must be (x, y, z) numbers, got {value!r}") from exc
    if len(parts) == 2:
        parts.append(0.0)
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        raise TextError(f"{name} must be (x, y, z) finite numbers, got {value!r}")
    return tuple(parts)


def _signed_area(poly):
    return 0.5 * sum(x1 * z2 - x2 * z1
                     for (x1, z1), (x2, z2) in zip(poly, poly[1:] + poly[:1]))


def _point_in_poly(pt, poly):
    x, z = pt
    inside = False
    for (x1, z1), (x2, z2) in zip(poly, poly[1:] + poly[:1]):
        if (z1 > z) != (z2 > z):
            if x < (x2 - x1) * (z - z1) / (z2 - z1) + x1:
                inside = not inside
    return inside


# ------------------------------------------------------------------ fonts
_FONT_DIRS = [
    "/usr/share/fonts", "/usr/local/share/fonts", "~/.fonts",
    "~/.local/share/fonts", "/Library/Fonts", "~/Library/Fonts",
    r"C:\Windows\Fonts",
]
_DEFAULT_FONTS = ("DejaVuSans-Bold", "LiberationSans-Bold", "Arial Bold",
                  "DejaVuSans", "LiberationSans-Regular", "Arial",
                  "NotoSans-Bold", "NotoSans-Regular")


def _font_files():
    out = []
    for d in _FONT_DIRS:
        base = Path(os.path.expandvars(os.path.expanduser(d)))
        if base.is_dir():
            for ext in ("*.ttf", "*.otf", "*.ttc"):
                out.extend(sorted(base.rglob(ext)))
    return out


def _norm(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def available_fonts(limit=200):
    """Sorted font file stems found on this machine (for picking one)."""
    return sorted({p.stem for p in _font_files()})[:limit]


def find_font(font=None):
    """Resolve ``font`` (path, file stem or family name) to a Path.

    ``None`` picks a bold sans if present.  Raises TextError listing
    near matches when a named font is not installed.
    """
    if font is not None:
        p = Path(os.path.expandvars(os.path.expanduser(str(font))))
        if p.is_file():
            return p
    files = _font_files()
    if not files:
        raise TextError("no fonts found in " + ", ".join(_FONT_DIRS) +
                        "; pass font='/path/to/font.ttf'")
    if font is None:
        for want in _DEFAULT_FONTS:
            for p in files:
                if _norm(p.stem) == _norm(want):
                    return p
        return files[0]
    want = _norm(font)
    exact = [p for p in files if _norm(p.stem) == want]
    if exact:
        return exact[0]
    contains = [p for p in files if want in _norm(p.stem)]
    if contains:
        contains.sort(key=lambda p: len(p.stem))
        return contains[0]
    near = difflib.get_close_matches(str(font),
                                     [p.stem for p in files], n=5, cutoff=0.4)
    raise TextError(f"font {font!r} not found"
                    + (f"; close matches: {near}" if near else "")
                    + "; pass a path like font='/usr/share/fonts/.../X.ttf' "
                      "or see available_fonts()")


class _Reader:
    def __init__(self, data, base=0):
        self.d, self.base = data, base

    def u8(self, o): return self.d[self.base + o]
    def i8(self, o): return struct.unpack_from(">b", self.d, self.base + o)[0]
    def u16(self, o): return struct.unpack_from(">H", self.d, self.base + o)[0]
    def i16(self, o): return struct.unpack_from(">h", self.d, self.base + o)[0]
    def u32(self, o): return struct.unpack_from(">I", self.d, self.base + o)[0]
    def i32(self, o): return struct.unpack_from(">i", self.d, self.base + o)[0]
    def tag(self, o): return self.d[self.base + o:self.base + o + 4].decode("latin1")


class Font:
    """A parsed font: glyph outlines in em units (y up, baseline 0).

    ``glyph(char)`` -> (advance_em, contours) where contours are lists
    of segments: ("M", p) ("L", p) ("Q", ctrl, p) ("C", c1, c2, p),
    points in em units.  Results are cached; parsing is lazy per glyph.
    """

    _cache = {}

    def __init__(self, path):
        self.path = Path(path)
        data = self.path.read_bytes()
        if len(data) < 12:
            raise TextError(f"{self.path} is too small to be a font file")
        base = 0
        if data[:4] == b"ttcf":                      # collection: first face
            base = struct.unpack_from(">I", data, 12)[0]
        r = _Reader(data, base)
        self._r, self._data, self._base = r, data, base
        sfnt = r.tag(0)
        self.flavour = "cff" if sfnt == "OTTO" else "truetype"
        num = r.u16(4)
        self._tables = {}
        for i in range(num):
            o = 12 + 16 * i
            self._tables[r.tag(o)] = (r.u32(o + 8), r.u32(o + 12))
        for need in ("head", "hhea", "hmtx", "maxp", "cmap"):
            if need not in self._tables:
                raise TextError(f"{self.path.name} has no {need!r} table; "
                                "not a usable TrueType/OpenType font")
        head = self._tables["head"][0]
        self.units_per_em = r.u16(head + 18) or 1000
        self._loc_format = r.i16(head + 50)
        hhea = self._tables["hhea"][0]
        self.ascender = r.i16(hhea + 4) / self.units_per_em
        self.descender = r.i16(hhea + 6) / self.units_per_em
        self.line_gap = r.i16(hhea + 8) / self.units_per_em
        self._n_hmetrics = r.u16(hhea + 34)
        self.num_glyphs = r.u16(self._tables["maxp"][0] + 4)
        self.cap_height = self._cap_height()
        self.family, self.style = self._names()
        self._cmap = self._parse_cmap()
        self._kern = self._parse_kern()
        self._glyph_cache = {}
        self._ft = None                              # fontTools, CFF only
        if self.flavour == "cff" or "glyf" not in self._tables:
            self._load_fonttools()

    # -- metadata ------------------------------------------------------
    def _cap_height(self):
        if "OS/2" in self._tables:
            o, length = self._tables["OS/2"]
            if length >= 90 and self._r.u16(o) >= 2:
                cap = self._r.i16(o + 88)
                if cap > 0:
                    return cap / self.units_per_em
        return 0.7

    def _names(self):
        family = style = ""
        if "name" in self._tables:
            r, o = self._r, self._tables["name"][0]
            count, storage = r.u16(o + 2), o + r.u16(o + 4)
            best = {}
            for i in range(count):
                rec = o + 6 + 12 * i
                platform, _enc, _lang, nid = (r.u16(rec), r.u16(rec + 2),
                                              r.u16(rec + 4), r.u16(rec + 6))
                length, off = r.u16(rec + 8), storage + r.u16(rec + 10)
                raw = self._data[off:off + length]
                try:
                    text = raw.decode("utf-16-be" if platform in (0, 3)
                                      else "mac-roman")
                except Exception:
                    continue
                if nid in (1, 2) and (nid not in best or platform == 3):
                    best[nid] = text.strip("\x00").strip()
            family, style = best.get(1, ""), best.get(2, "")
        return family or self.path.stem, style

    def __repr__(self):
        return (f"Font({self.family!r} {self.style!r}, "
                f"{self.num_glyphs} glyphs, {self.path.name})")

    # -- cmap ----------------------------------------------------------
    def _parse_cmap(self):
        r, o = self._r, self._tables["cmap"][0]
        subtables = []
        for i in range(r.u16(o + 2)):
            rec = o + 4 + 8 * i
            platform, encoding, off = r.u16(rec), r.u16(rec + 2), r.u32(rec + 4)
            fmt = r.u16(o + off)
            score = {(3, 10): 5, (0, 6): 5, (0, 4): 4, (3, 1): 3,
                     (0, 3): 3, (0, 1): 2}.get((platform, encoding), 1)
            if fmt == 12:
                score += 2
            subtables.append((score, o + off, fmt))
        subtables.sort(reverse=True)
        mapping = {}
        for _score, sub, fmt in subtables:
            if fmt == 12:
                for i in range(r.u32(sub + 12)):
                    g = sub + 16 + 12 * i
                    start, end, gid = r.u32(g), r.u32(g + 4), r.u32(g + 8)
                    for cp in range(start, min(end, start + 0x110000) + 1):
                        mapping[cp] = gid + (cp - start)
                break
            if fmt == 4:
                seg_x2 = r.u16(sub + 6)
                seg = seg_x2 // 2
                ends = sub + 14
                starts = ends + seg_x2 + 2
                deltas = starts + seg_x2
                range_offs = deltas + seg_x2
                for i in range(seg):
                    end, start = r.u16(ends + 2 * i), r.u16(starts + 2 * i)
                    delta, ro = r.i16(deltas + 2 * i), r.u16(range_offs + 2 * i)
                    for cp in range(start, end + 1):
                        if ro == 0:
                            gid = (cp + delta) & 0xFFFF
                        else:
                            at = range_offs + 2 * i + ro + 2 * (cp - start)
                            gid = r.u16(at)
                            if gid:
                                gid = (gid + delta) & 0xFFFF
                        if gid:
                            mapping[cp] = gid
                break
            if fmt == 6:
                first, count = r.u16(sub + 6), r.u16(sub + 8)
                for i in range(count):
                    gid = r.u16(sub + 10 + 2 * i)
                    if gid:
                        mapping[first + i] = gid
                break
        return mapping

    def glyph_id(self, char):
        return self._cmap.get(ord(char), 0)

    def has_char(self, char):
        return ord(char) in self._cmap

    # -- advances / kerning ---------------------------------------------
    def advance(self, gid):
        """Advance width of glyph ``gid`` in em units."""
        r, o = self._r, self._tables["hmtx"][0]
        idx = min(gid, self._n_hmetrics - 1)
        return r.u16(o + 4 * idx) / self.units_per_em

    def _parse_kern(self):
        pairs = {}
        if "kern" not in self._tables:
            return pairs
        r, o = self._r, self._tables["kern"][0]
        try:
            pos = o + 4
            for _ in range(r.u16(o + 2)):
                length, coverage = r.u16(pos + 2), r.u16(pos + 4)
                if coverage & 0xFF == 0:             # format 0
                    for i in range(r.u16(pos + 6)):
                        rec = pos + 14 + 6 * i
                        pairs[(r.u16(rec), r.u16(rec + 2))] = \
                            r.i16(rec + 4) / self.units_per_em
                pos += length
        except Exception:
            return {}
        return pairs

    def kern(self, left_gid, right_gid):
        """Kern adjustment in em units (0 when the font has no pair)."""
        return self._kern.get((left_gid, right_gid), 0.0)

    # -- outlines --------------------------------------------------------
    def _load_fonttools(self):
        try:
            from fontTools.ttLib import TTFont
        except ImportError as exc:
            raise TextError(
                f"{self.path.name} is a CFF/OpenType font; reading it "
                "needs fontTools (pip install fonttools), or pass a "
                ".ttf font instead") from exc
        self._ft = TTFont(str(self.path), lazy=True)

    def glyph(self, char):
        """(advance_em, [contour segments], gid, missing_bool)."""
        gid = self.glyph_id(char)
        return self.glyph_by_id(gid) + (gid, gid == 0 and char != "\x00")

    def glyph_by_id(self, gid):
        if gid in self._glyph_cache:
            return self._glyph_cache[gid]
        if self._ft is not None:
            contours = self._glyph_cff(gid)
        else:
            contours = self._glyph_glyf(gid, depth=0)
        result = (self.advance(gid), contours)
        self._glyph_cache[gid] = result
        return result

    def _glyph_offset(self, gid):
        r, o = self._r, self._tables["loca"][0]
        if self._loc_format == 0:
            start, end = r.u16(o + 2 * gid) * 2, r.u16(o + 2 * gid + 2) * 2
        else:
            start, end = r.u32(o + 4 * gid), r.u32(o + 4 * gid + 4)
        return start, end

    def _glyph_glyf(self, gid, depth):
        if depth > 4 or gid >= self.num_glyphs:
            return []
        start, end = self._glyph_offset(gid)
        if start == end:
            return []                                # space etc.
        r = self._r
        o = self._tables["glyf"][0] + start
        n_contours = r.i16(o)
        upem = self.units_per_em
        if n_contours < 0:                           # composite glyph
            contours, pos = [], o + 10
            while True:
                flags, comp = r.u16(pos), r.u16(pos + 2)
                pos += 4
                if flags & 0x0001:                   # args are words
                    a1, a2 = r.i16(pos), r.i16(pos + 2)
                    pos += 4
                else:
                    a1, a2 = r.i8(pos), r.i8(pos + 1)
                    pos += 2
                dx, dy = (a1 / upem, a2 / upem) if flags & 0x0002 else (0.0, 0.0)
                sx = sy = 1.0
                s01 = s10 = 0.0
                if flags & 0x0008:
                    sx = sy = r.i16(pos) / 16384.0
                    pos += 2
                elif flags & 0x0040:
                    sx, sy = r.i16(pos) / 16384.0, r.i16(pos + 2) / 16384.0
                    pos += 4
                elif flags & 0x0080:
                    sx = r.i16(pos) / 16384.0
                    s01 = r.i16(pos + 2) / 16384.0
                    s10 = r.i16(pos + 4) / 16384.0
                    sy = r.i16(pos + 6) / 16384.0
                    pos += 8

                def xf(p, sx=sx, sy=sy, s01=s01, s10=s10, dx=dx, dy=dy):
                    return (sx * p[0] + s01 * p[1] + dx,
                            s10 * p[0] + sy * p[1] + dy)

                for contour in self._glyph_glyf(comp, depth + 1):
                    contours.append([
                        (seg[0],) + tuple(xf(p) for p in seg[1:])
                        for seg in contour])
                if not flags & 0x0020:
                    break
            return contours
        # simple glyph
        ends = [r.u16(o + 10 + 2 * i) for i in range(n_contours)]
        pos = o + 10 + 2 * n_contours
        pos += 2 + r.u16(pos)                        # skip instructions
        total = ends[-1] + 1 if ends else 0
        flags = []
        while len(flags) < total:
            f = r.u8(pos)
            pos += 1
            flags.append(f)
            if f & 0x08:
                flags.extend([f] * r.u8(pos))
                pos += 1
        xs, x = [], 0
        for f in flags:
            if f & 0x02:
                d = r.u8(pos)
                pos += 1
                x += d if f & 0x10 else -d
            elif not f & 0x10:
                x += r.i16(pos)
                pos += 2
            xs.append(x / upem)
        ys, y = [], 0
        for f in flags:
            if f & 0x04:
                d = r.u8(pos)
                pos += 1
                y += d if f & 0x20 else -d
            elif not f & 0x20:
                y += r.i16(pos)
                pos += 2
            ys.append(y / upem)
        contours, first = [], 0
        for last in ends:
            pts = [(xs[i], ys[i], bool(flags[i] & 0x01))
                   for i in range(first, last + 1)]
            contours.append(_quad_contour(pts))
            first = last + 1
        return contours

    def _glyph_cff(self, gid):
        glyph_set = self._ft.getGlyphSet()
        name = self._ft.getGlyphOrder()[gid]
        pen = _RecordingPen()
        glyph_set[name].draw(pen)
        upem = self.units_per_em
        contours = []
        for contour in pen.contours:
            contours.append([
                (seg[0],) + tuple((p[0] / upem, p[1] / upem) for p in seg[1:])
                for seg in contour])
        return contours


class _RecordingPen:
    """Minimal fontTools pen: records M/L/Q/C segments per contour."""

    def __init__(self):
        self.contours, self._cur, self._start = [], None, None

    def moveTo(self, p):
        self._cur, self._start = [("M", p)], p

    def lineTo(self, p):
        self._cur.append(("L", p))

    def curveTo(self, c1, c2, p):
        self._cur.append(("C", c1, c2, p))

    def qCurveTo(self, *pts):
        pts = list(pts)
        end = pts.pop()
        if end is None:                              # implied start point
            end = self._start
        for i, ctrl in enumerate(pts):
            nxt = end if i == len(pts) - 1 else (
                (ctrl[0] + pts[i + 1][0]) / 2, (ctrl[1] + pts[i + 1][1]) / 2)
            self._cur.append(("Q", ctrl, nxt))

    def closePath(self):
        if self._cur:
            self.contours.append(self._cur)
            self._cur = None

    endPath = closePath


def _quad_contour(pts):
    """TrueType points [(x, y, on_curve)] -> M/L/Q segment contour."""
    if not pts:
        return []
    # rotate so we start on-curve (insert implied midpoint if needed)
    if pts[0][2]:
        start, rest = pts[0], pts[1:]
    elif pts[-1][2]:
        start, rest = pts[-1], pts[:-1]
    else:
        mid = ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2, True)
        start, rest = mid, pts
    segs = [("M", (start[0], start[1]))]
    i = 0
    while i < len(rest):
        p = rest[i]
        if p[2]:
            segs.append(("L", (p[0], p[1])))
            i += 1
        else:
            nxt = rest[i + 1] if i + 1 < len(rest) else start
            if nxt[2]:
                segs.append(("Q", (p[0], p[1]), (nxt[0], nxt[1])))
                i += 2
            else:
                mid = ((p[0] + nxt[0]) / 2, (p[1] + nxt[1]) / 2)
                segs.append(("Q", (p[0], p[1]), mid))
                i += 1
    return segs


def load_font(font=None):
    """Load (and cache) a font by path/name; ``None`` = default bold sans."""
    path = find_font(font)
    key = (str(path), path.stat().st_mtime_ns)
    if key not in Font._cache:
        Font._cache[key] = Font(path)
    return Font._cache[key]


# ------------------------------------------------------------------ mesh
@dataclass
class TextMesh:
    """Triangle mesh: vertices [(x,y,z)], faces [(i,j,k)], per-vertex
    uvs, and ``groups`` mapping part name -> face indices (front /
    back / side / bevel, for multi-material assignment)."""
    vertices: tuple
    faces: tuple
    uvs: tuple = ()
    groups: dict = field(default_factory=dict)
    name: str = "text"

    @property
    def vertex_count(self): return len(self.vertices)

    @property
    def face_count(self): return len(self.faces)

    def bounds(self):
        xs, ys, zs = zip(*self.vertices)
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))

    def signed_volume(self):
        total = 0.0
        for a, b, c in (tuple(self.vertices[i] for i in f) for f in self.faces):
            total += (a[0] * (b[1] * c[2] - b[2] * c[1])
                      - a[1] * (b[0] * c[2] - b[2] * c[0])
                      + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        return total

    def merged(self, other, name=None):
        off = len(self.vertices)
        groups = dict(self.groups)
        for k, idxs in other.groups.items():
            groups[k] = groups.get(k, ()) + tuple(len(self.faces) + i
                                                  for i in idxs)
        return TextMesh(
            self.vertices + other.vertices,
            self.faces + tuple(tuple(i + off for i in f) for f in other.faces),
            (self.uvs + other.uvs) if self.uvs and other.uvs else (),
            groups, name or self.name)

    def to_mesh_data(self):
        """curves.MeshData (same vertices/faces, validated)."""
        from .curves import MeshData
        return MeshData(self.vertices, self.faces, name=self.name)

    def to_ashen_mesh(self):
        """Real ashen_core Mesh (lazy import, like curves.MeshData)."""
        import sys
        for cand in (Path(__file__).resolve().parents[2] / "Ashen Core" / "src",):
            if cand.is_dir() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
        from ashen_core.geometry import triangles
        return triangles(list(self.vertices), list(self.faces),
                         list(self.uvs) if self.uvs else None)

    def save_obj(self, path):
        lines = [f"# Ashen text3d {self.name!r} "
                 f"{self.vertex_count} verts {self.face_count} faces"]
        lines += [f"v {x:.6g} {y:.6g} {z:.6g}" for x, y, z in self.vertices]
        if self.uvs:
            lines += [f"vt {u:.6g} {v:.6g}" for u, v in self.uvs]
        grouped = self.groups or {"all": tuple(range(len(self.faces)))}
        for part, idxs in grouped.items():
            lines.append(f"g {part}")
            for f in (self.faces[i] for i in idxs):
                idx = [f"{i + 1}/{i + 1}" if self.uvs else str(i + 1) for i in f]
                lines.append("f " + " ".join(idx))
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(path)


# ------------------------------------------------------- contour geometry
def _flatten(contour, resolution):
    """Segment contour -> polygon [(x, z)] (font y becomes z)."""
    poly, cur = [], None
    for seg in contour:
        kind = seg[0]
        if kind == "M":
            cur = seg[1]
            poly.append(cur)
        elif kind == "L":
            poly.append(seg[1])
            cur = seg[1]
        elif kind in ("Q", "C"):
            ctrl = seg[1:-1]
            end = seg[-1]
            approx = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                         for a, b in zip([cur, *ctrl], [*ctrl, end]))
            steps = max(2, min(24, int(math.ceil(approx * resolution))))
            for i in range(1, steps + 1):
                t = i / steps
                if kind == "Q":
                    (cx, cz), (ex, ez) = ctrl[0], end
                    mt = 1 - t
                    poly.append((mt * mt * cur[0] + 2 * mt * t * cx + t * t * ex,
                                 mt * mt * cur[1] + 2 * mt * t * cz + t * t * ez))
                else:
                    (ax, az), (bx, bz), (ex, ez) = ctrl[0], ctrl[1], end
                    mt = 1 - t
                    poly.append((
                        mt**3 * cur[0] + 3 * mt * mt * t * ax
                        + 3 * mt * t * t * bx + t**3 * ex,
                        mt**3 * cur[1] + 3 * mt * mt * t * az
                        + 3 * mt * t * t * bz + t**3 * ez))
            cur = end
    return _clean(poly)


def _clean(poly):
    out = []
    for p in poly:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-9:
            out.append((float(p[0]), float(p[1])))
    while len(out) > 1 and math.hypot(out[0][0] - out[-1][0],
                                      out[0][1] - out[-1][1]) <= 1e-9:
        out.pop()
    changed = True
    while changed and len(out) > 3:                  # drop collinear points
        changed = False
        kept = []
        for i, p in enumerate(out):
            a, b = out[i - 1], out[(i + 1) % len(out)]
            cross = ((p[0] - a[0]) * (b[1] - p[1])
                     - (p[1] - a[1]) * (b[0] - p[0]))
            dot = ((p[0] - a[0]) * (b[0] - p[0])
                   + (p[1] - a[1]) * (b[1] - p[1]))
            if abs(cross) < 1e-12 and dot >= 0:
                changed = True
                continue
            kept.append(p)
        out = kept
    return out


def _classify(polys):
    """[(outer_ccw, [hole_cw, ...]), ...] by containment depth."""
    polys = [p for p in polys if len(p) >= 3 and abs(_signed_area(p)) > 1e-12]
    outers, holes = [], []
    for poly in polys:
        depth = sum(1 for other in polys
                    if other is not poly and _point_in_poly(poly[0], other))
        if depth % 2 == 0:
            outers.append([poly if _signed_area(poly) > 0 else poly[::-1], []])
        else:
            holes.append(poly if _signed_area(poly) < 0 else poly[::-1])
    for hole in holes:
        hosts = [r for r in outers if _point_in_poly(hole[0], r[0])]
        if hosts:
            min(hosts, key=lambda r: abs(_signed_area(r[0])))[1].append(hole)
    return [(o, h) for o, h in outers]


def _offset(poly, dist):
    """Miter-offset a polygon; +dist expands material, -dist insets it.

    Works for CCW outers and CW holes alike (edge outward normal is
    (dz, -dx) for both, pointing away from the material).
    """
    if dist == 0:
        return list(poly)
    n = len(poly)
    normals = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        dx, dz = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dz) or 1.0
        normals.append((dz / length, -dx / length))
    out = []
    for i in range(n):
        n1, n2 = normals[i - 1], normals[i]
        mx, mz = n1[0] + n2[0], n1[1] + n2[1]
        denom = 1.0 + n1[0] * n2[0] + n1[1] * n2[1]
        if denom < 0.25:                             # sharp corner: clamp
            scale = dist * 2.0 / max(math.hypot(mx, mz), 1e-9)
            out.append((poly[i][0] + mx * scale, poly[i][1] + mz * scale))
        else:
            out.append((poly[i][0] + mx * dist / denom,
                        poly[i][1] + mz * dist / denom))
    return _clean(out)


def _remove_loops(poly):
    """Remove self-intersection loops from an offset polygon.

    Insetting a glyph contour crosses itself at tight concave
    corners; splitting at each crossing and keeping the loop with
    the larger area of the original orientation yields the clean
    inset contour (the discarded loop is the collapsed notch).
    """
    poly = list(poly)
    sign = 1.0 if _signed_area(poly) >= 0 else -1.0
    for _ in range(64):
        hit = None
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c, d = poly[j], poly[(j + 1) % n]
                if _seg_intersect(a, b, c, d):
                    hit = (i, j)
                    break
            if hit:
                break
        if not hit:
            return _clean(poly)
        i, j = hit
        a, b = poly[i], poly[(i + 1) % n]
        c, d = poly[j], poly[(j + 1) % n]
        den = ((b[0] - a[0]) * (d[1] - c[1])
               - (b[1] - a[1]) * (d[0] - c[0])) or 1e-18
        t = ((c[0] - a[0]) * (d[1] - c[1])
             - (c[1] - a[1]) * (d[0] - c[0])) / den
        x = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        loop1 = [x] + poly[i + 1:j + 1]
        loop2 = [x] + poly[j + 1:] + poly[:i + 1]
        keep = max((loop1, loop2),
                   key=lambda lp: sign * _signed_area(lp))
        if len(keep) < 3:
            return _clean(poly)
        poly = keep
    return _clean(poly)


def _seg_intersect(a, b, c, d):
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    d1, d2 = cross(c, d, a), cross(c, d, b)
    d3, d4 = cross(a, b, c), cross(a, b, d)
    return d1 * d2 < 0 and d3 * d4 < 0


def _bridge_holes(outer, holes):
    """Merge holes into one CCW polygon with bridge edges (earcut style).

    Each hole bridges from its rightmost point to the nearest *outer*
    vertex whose segment crosses no contour edge and no earlier bridge
    and whose midpoint lies in material (inside outer, outside holes).
    """
    poly = list(outer)
    bridges = []
    remaining = sorted((list(h) for h in holes),
                       key=lambda h: -max(p[0] for p in h))
    for hole in remaining:
        m_idx = max(range(len(hole)), key=lambda i: (hole[i][0], hole[i][1]))
        hole = hole[m_idx:] + hole[:m_idx]           # starts at rightmost pt
        m = hole[0]
        candidates = sorted(range(len(poly)),
                            key=lambda i: (poly[i][0] - m[0]) ** 2
                            + (poly[i][1] - m[1]) ** 2)
        best = None
        outer_pts = set(outer)
        used_targets = {b for _a, b in bridges}
        candidates.sort(key=lambda i: poly[i] in used_targets)
        for i in candidates:
            p = poly[i]
            if p not in outer_pts:
                continue                             # bridge to outer only
            mid = ((p[0] + m[0]) / 2, (p[1] + m[1]) / 2)
            if not _point_in_poly(mid, outer):
                continue
            if any(_point_in_poly(mid, h) for h in remaining):
                continue
            blocked = any(_seg_intersect(m, p, a, b) for a, b in bridges)
            if not blocked:
                for ring in [outer, *remaining]:
                    for a, b in zip(ring, ring[1:] + ring[:1]):
                        if a in (m, p) or b in (m, p):
                            continue
                        if _seg_intersect(m, p, a, b):
                            blocked = True
                            break
                    if blocked:
                        break
            if not blocked:
                best = i
                break
        if best is None:
            raise TextError("could not triangulate a glyph hole; try a "
                            "lower resolution or a different font")
        bridges.append((m, poly[best]))
        poly = poly[:best + 1] + hole + [m, poly[best]] + poly[best + 1:]
    return poly


def _ear_clip(poly):
    """Triangulate a CCW polygon (may contain bridge duplicates).

    Only reflex vertices can block an ear, so containment is tested
    against the reflex set only -- O(n * reflex) instead of O(n^3).
    """
    n = len(poly)
    prev_i = [(i - 1) % n for i in range(n)]
    next_i = [(i + 1) % n for i in range(n)]
    alive = [True] * n

    def cross(a, b, c):
        return ((b[0] - a[0]) * (c[1] - a[1])
                - (b[1] - a[1]) * (c[0] - a[0]))

    def reflex(i):
        return cross(poly[prev_i[i]], poly[i], poly[next_i[i]]) < -1e-12

    is_reflex = [reflex(i) for i in range(n)]
    reflex_set = {i for i in range(n) if is_reflex[i]}

    def in_tri(pt, a, b, c):
        if pt == a or pt == b or pt == c:
            return False
        return (cross(a, b, pt) >= -1e-10 and cross(b, c, pt) >= -1e-10
                and cross(c, a, pt) >= -1e-10)

    tris, remaining, current = [], n, 0
    guard = 0
    while remaining > 3:
        guard += 1
        if guard > 50 * n + 50:
            raise TextError("glyph triangulation stalled; try a lower "
                            "resolution or a different font")
        clipped = False
        i = current
        for _ in range(remaining):
            i0, i2 = prev_i[i], next_i[i]
            a, b, c = poly[i0], poly[i], poly[i2]
            area2 = cross(a, b, c)
            if area2 > 1e-12 and not any(
                    j not in (i0, i, i2) and in_tri(poly[j], a, b, c)
                    for j in reflex_set):
                tris.append((i0, i, i2))
                clipped = True
            elif area2 <= 1e-12 and area2 >= -1e-12:
                dot = ((b[0] - a[0]) * (c[0] - b[0])
                       + (b[1] - a[1]) * (c[1] - b[1]))
                clipped = dot >= 0                   # collinear/bridge pt
            if clipped:
                next_i[i0], prev_i[i2] = i2, i0
                alive[i] = False
                reflex_set.discard(i)
                for j in (i0, i2):
                    if reflex(j):
                        reflex_set.add(j)
                    else:
                        reflex_set.discard(j)
                remaining -= 1
                current = i2
                break
            i = next_i[i]
        if not clipped:
            raise TextError("glyph triangulation failed (self-intersecting "
                            "outline?); try a lower resolution/bevel")
    last = [i for i in range(n) if alive[i]]
    if len(last) == 3:
        a, b, c = (poly[i] for i in last)
        if cross(a, b, c) > 1e-12:
            tris.append(tuple(last))
    return tris


def _extrude_glyph(shapes, depth, bevel, bevel_segments, uv_box):
    """shapes: [(outer, [holes])] in world XZ. -> (verts, faces, uvs, groups).

    Rings along Y: front cap (inset by bevel) ... bevel rings ...
    straight walls ... back cap.  Front faces -Y.
    """
    half = depth / 2.0
    # Bevel expands outward (Blender style): caps keep the true glyph
    # outline, the straight wall sits bevel wider.  Expanding never
    # collapses a stroke the way insetting the face would.
    rings = []                                       # (y, offset, part)
    if bevel > 0:
        for i in range(bevel_segments, -1, -1):
            ang = (i / bevel_segments) * math.pi / 2
            rings.append((-(half + bevel * math.sin(ang)),
                          bevel * math.cos(ang), "bevel"))
        for i in range(0, bevel_segments + 1):
            ang = (i / bevel_segments) * math.pi / 2
            rings.append(((half + bevel * math.sin(ang)),
                          bevel * math.cos(ang), "bevel"))
    else:
        rings = [(-half, 0.0, "side"), (half, 0.0, "side")]

    verts, faces, uvs = [], [], []
    groups = {}
    (ux0, uz0), (ux1, uz1) = uv_box
    span_x, span_z = max(ux1 - ux0, 1e-9), max(uz1 - uz0, 1e-9)

    def add_vert(x, y, z):
        verts.append((x, y, z))
        uvs.append(((x - ux0) / span_x, (z - uz0) / span_z))
        return len(verts) - 1

    def record(part, tri):
        groups.setdefault(part, []).append(len(faces))
        faces.append(tri)

    for outer, holes in shapes:
        contours = [outer, *holes]
        # ring vertex indices per contour
        ring_idx = []
        for y, off, _part in rings:
            per_contour = []
            for contour in contours:
                shifted = _offset(contour, off) if off else contour
                if len(shifted) < 3:
                    raise TextError(
                        f"bevel {bevel:g} collapses a glyph stroke; "
                        f"use bevel <= {bevel / 2:g} or a bolder font")
                if off and abs(_signed_area(shifted)) < \
                        0.05 * abs(_signed_area(contour)):
                    raise TextError(
                        f"bevel {bevel:g} is wider than half a glyph "
                        f"stroke; use bevel <= {bevel / 2:g}")
                per_contour.append([add_vert(x, y, z) for x, z in shifted])
            ring_idx.append(per_contour)
        # caps: triangulate the (possibly inset, loop-cleaned) face
        # contours with their own vertices -- inset cleanup may drop
        # collapsed notch points the wall rings still carry.
        for ring_no, part, flip in ((0, "front", False),
                                    (len(rings) - 1, "back", True)):
            y, off, _ = rings[ring_no]
            face_outer = _remove_loops(_offset(outer, off)) if off else outer
            face_holes = [_remove_loops(_offset(h, off)) if off else h
                          for h in holes]
            face_holes = [h for h in face_holes if len(h) >= 3]
            if len(face_outer) < 3:
                raise TextError(
                    f"bevel {bevel:g} collapses a glyph; "
                    f"use bevel <= {bevel / 2:g}")
            merged = _bridge_holes(face_outer, face_holes) if face_holes \
                else list(face_outer)
            cap_ids = {}
            for pt in merged:
                key = (round(pt[0], 9), round(pt[1], 9))
                if key not in cap_ids:
                    cap_ids[key] = add_vert(pt[0], y, pt[1])
            for tri in _ear_clip(merged):
                ids = [cap_ids[(round(merged[i][0], 9),
                                round(merged[i][1], 9))] for i in tri]
                if len(set(ids)) == 3:
                    record(part, tuple(ids[::-1]) if flip else tuple(ids))
        # walls between consecutive rings.  Offset rings may have a
        # different point count after cleaning; only stitch when counts
        # match, else stitch original-count rings (bevel=0 always does).
        for r in range(len(rings) - 1):
            # straight band (equal offsets) = side wall; sloped = bevel
            part = "side" if abs(rings[r][1] - rings[r + 1][1]) < 1e-12 \
                else "bevel"
            for ci, contour in enumerate(contours):
                a_ring, b_ring = ring_idx[r][ci], ring_idx[r + 1][ci]
                if len(a_ring) != len(b_ring):
                    raise TextError(
                        f"bevel {bevel:g} collapses part of a glyph; "
                        f"use bevel <= {bevel / 2:g}")
                n = len(a_ring)
                for i in range(n):
                    j = (i + 1) % n
                    record(part, (a_ring[i], b_ring[j], a_ring[j]))
                    record(part, (a_ring[i], b_ring[i], b_ring[j]))
    return verts, faces, uvs, {k: tuple(v) for k, v in groups.items()}


# ------------------------------------------------------------------ object
@dataclass
class TextObject:
    """A laid-out 3D text: merged mesh + per-glyph meshes + metrics."""
    text: str
    font: Font
    mesh: TextMesh
    glyphs: list                 # [{char, mesh, advance, origin, missing}]
    info: dict

    def bounds(self):
        return self.mesh.bounds()

    @property
    def width(self): return self.info["width"]

    @property
    def height(self): return self.info["height"]

    def to_ashen_mesh(self):
        return self.mesh.to_ashen_mesh()

    def save_obj(self, path):
        return self.mesh.save_obj(path)

    def describe(self):
        (x0, y0, z0), (x1, y1, z1) = self.bounds()
        return {
            "text": self.text, "font": f"{self.font.family} {self.font.style}".strip(),
            "font_path": str(self.font.path),
            "vertices": self.mesh.vertex_count, "faces": self.mesh.face_count,
            "glyphs": len(self.glyphs), "missing": self.info["missing"],
            "width": round(x1 - x0, 4), "depth": round(y1 - y0, 4),
            "height": round(z1 - z0, 4),
            "cap_height": round(self.info["cap_height"], 4),
            "signed_volume": round(self.mesh.signed_volume(), 5),
            "groups": {k: len(v) for k, v in self.mesh.groups.items()},
        }


def text_object(text, size=1.0, depth=0.2, font=None, align="center",
                at=(0, 0, 0), bevel=0.0, bevel_segments=2,
                letter_spacing=0.0, word_spacing=0.0, line_spacing=1.0,
                shear=0.0, resolution=36, missing="notdef", name=None):
    """Build a real extruded text object.  See module docstring.

    ``size`` em height in metres, ``depth`` straight extrusion along Y
    (bevel adds on both faces), ``resolution`` curve flattening density
    (segments per em of curve), ``missing``: "notdef" | "skip" | "error"
    for characters the font lacks.
    """
    if not isinstance(text, str) or not text.strip():
        raise TextError("text_object needs non-empty text, e.g. "
                        "text_object('ASHEN', size=1.4, depth=0.35)")
    size = _num(size, "size", 0.0, strict_lo=True)
    depth = _num(depth, "depth", 0.0, strict_lo=True)
    bevel = _num(bevel, "bevel", 0.0)
    if bevel > 0.25 * size:
        raise TextError(f"bevel {bevel:g} is huge for size {size:g}; "
                        f"use bevel <= {0.1 * size:g}")
    if isinstance(bevel_segments, bool) or int(bevel_segments) != bevel_segments \
            or bevel_segments < 1:
        raise TextError(f"bevel_segments must be a whole number >= 1, "
                        f"got {bevel_segments!r}")
    letter_spacing = _num(letter_spacing, "letter_spacing")
    word_spacing = _num(word_spacing, "word_spacing")
    line_spacing = _num(line_spacing, "line_spacing", 0.0, strict_lo=True)
    shear = _num(shear, "shear")
    resolution = _num(resolution, "resolution", 1.0)
    align = str(align).strip().lower()
    if align not in ("left", "center", "right"):
        near = difflib.get_close_matches(align, ("left", "center", "right"), n=1)
        raise TextError(f"align must be 'left', 'center' or 'right', got "
                        f"{align!r}" + (f"; did you mean {near[0]!r}?" if near else ""))
    if missing not in ("notdef", "skip", "error"):
        raise TextError("missing must be 'notdef', 'skip' or 'error', "
                        f"got {missing!r}")
    at = _vec3(at)
    fnt = font if isinstance(font, Font) else load_font(font)

    lines = text.split("\n")
    line_height = (fnt.ascender - fnt.descender + fnt.line_gap) \
        * size * line_spacing

    # layout pass: per line, list of (char, gid, x_cursor_em)
    laid_out, line_widths, missing_chars = [], [], []
    for line in lines:
        items, cursor, prev_gid = [], 0.0, None
        for ch in line:
            advance, _c, gid, is_missing = fnt.glyph(ch)
            if is_missing:
                if ch not in missing_chars:
                    missing_chars.append(ch)
                if missing == "error":
                    raise TextError(f"font {fnt.family!r} has no glyph for "
                                    f"{ch!r}; pick another font or "
                                    "missing='notdef'")
                if missing == "skip":
                    prev_gid = None
                    continue
            if prev_gid is not None:
                cursor += fnt.kern(prev_gid, gid)
            items.append((ch, gid, cursor, advance, is_missing))
            cursor += advance + letter_spacing / size
            if ch == " ":
                cursor += word_spacing / size
            prev_gid = gid
        width_em = cursor - (letter_spacing / size if items else 0.0)
        laid_out.append(items)
        line_widths.append(max(width_em, 0.0) * size)
    width = max(line_widths, default=0.0)

    # UV box spans the whole text block
    uv_box = ((at[0] - width / 2, at[2] - (len(lines) - 1) * line_height
               + fnt.descender * size),
              (at[0] + width / 2, at[2] + fnt.ascender * size))

    glyphs, merged = [], None
    for li, items in enumerate(laid_out):
        baseline_z = at[2] - li * line_height
        if align == "left":
            x0 = at[0]
        elif align == "right":
            x0 = at[0] - line_widths[li]
        else:
            x0 = at[0] - line_widths[li] / 2
        for ch, gid, cursor_em, advance, is_missing in items:
            _adv, contours = fnt.glyph_by_id(gid)
            if not contours:                         # space: no mesh
                glyphs.append({"char": ch, "mesh": None, "advance": advance * size,
                               "origin": (x0 + cursor_em * size, at[1], baseline_z),
                               "missing": is_missing})
                continue
            polys = []
            for contour in contours:
                poly = _flatten(contour, resolution)
                polys.append([(x0 + (cursor_em + px + shear * pz) * size,
                               baseline_z + pz * size) for px, pz in poly])
            shapes = _classify(polys)
            if not shapes:
                glyphs.append({"char": ch, "mesh": None, "advance": advance * size,
                               "origin": (x0 + cursor_em * size, at[1], baseline_z),
                               "missing": is_missing})
                continue
            verts, faces, uvs, groups = _extrude_glyph(
                shapes, depth, bevel, int(bevel_segments), uv_box)
            verts = tuple((x, y + at[1], z) for x, y, z in verts)
            gmesh = TextMesh(verts, tuple(faces), tuple(uvs), groups,
                             name=f"text-{ch!r}")
            glyphs.append({"char": ch, "mesh": gmesh, "advance": advance * size,
                           "origin": (x0 + cursor_em * size, at[1], baseline_z),
                           "missing": is_missing})
            merged = gmesh if merged is None else merged.merged(gmesh)
    if merged is None:
        raise TextError(f"text {text!r} produced no glyph meshes "
                        "(only spaces?); give it visible characters")
    merged.name = name or f"text-{text.splitlines()[0][:24]!r}"
    (bx0, _by0, bz0), (bx1, _by1, bz1) = merged.bounds()
    info = {
        "width": bx1 - bx0, "height": bz1 - bz0,
        "advance_width": width, "line_widths": line_widths,
        "line_height": line_height, "cap_height": fnt.cap_height * size,
        "ascender": fnt.ascender * size, "descender": fnt.descender * size,
        "missing": missing_chars, "size": size, "depth": depth,
        "bevel": bevel, "align": align,
    }
    return TextObject(text=text, font=fnt, mesh=merged, glyphs=glyphs, info=info)


def text_mesh(text, **kwargs):
    """Shortcut: just the merged TextMesh for ``text``."""
    return text_object(text, **kwargs).mesh


def cheat_sheet():
    return (
        "text3d -- real extruded font glyphs (Z-up, metres)\n"
        "  from text3d import text_object, text_mesh, find_font, available_fonts\n"
        "  t = text_object('ASHEN', size=1.4, depth=0.35, bevel=0.03,\n"
        "                  font='DejaVuSans-Bold', align='center', at=(0,0,1))\n"
        "  t.mesh / t.glyphs[i]['mesh'] / t.bounds() / t.describe()\n"
        "  t.to_ashen_mesh()  t.save_obj('title.obj')  t.mesh.groups\n"
        "  size=em height (cap ~0.7*size); depth along Y, front faces -Y;\n"
        "  letter/word/line spacing, shear (fake italic), resolution,\n"
        "  missing='notdef'|'skip'|'error'.  Scene: EasyScene.add('text',\n"
        "  text='ASHEN', size=1.4, depth=0.35, color='gold', at=(0,0,1))\n"
        "  breadth: measure_text wrap_text fit_font_size layout_text\n"
        "    text_along_arc/path, glyph_svg_path/text_svg, save_stl/ply\n"
    )


# ================================================================ breadth
# Layout breadth: measure/wrap/fit, text on arc/path, SVG outlines,
# STL/PLY export.  Measurement uses the font's real advances + kern.

def _font_of(font):
    return font if isinstance(font, Font) else load_font(font)


def measure_text(text, font=None, size=1.0, letter_spacing=0.0,
                 word_spacing=0.0):
    """Advance width/height of text in metres, without building a mesh.

    Multi-line: width = widest line.  Uses real hmtx advances and the
    kern table, matching text_object's layout.
    """
    fnt = _font_of(font)
    size = _num(size, "size", lo=0, strict_lo=True)
    lines = str(text).split("\n")
    widths = []
    for line in lines:
        w, prev = 0.0, None
        for ch in line:
            gid = fnt.glyph_id(ch)
            if prev is not None:
                w += fnt.kern(prev, gid)
            w += fnt.advance(gid) + letter_spacing / size
            if ch == " ":
                w += word_spacing / size
            prev = gid
        if line:
            w -= letter_spacing / size
        widths.append(w * size)
    line_h = (fnt.ascender - fnt.descender + fnt.line_gap) * size
    return {"width": max(widths or [0.0]), "line_widths": widths,
            "height": line_h * len(lines), "line_height": line_h,
            "cap_height": fnt.cap_height * size, "lines": len(lines)}


def wrap_text(text, max_width, font=None, size=1.0, letter_spacing=0.0):
    """Word-wrap to ``max_width`` metres at ``size`` -> list of lines.

    Words longer than the line are hard-split by character (never
    silently overflow).  Existing newlines are preserved as breaks.
    """
    max_width = _num(max_width, "max_width", lo=0, strict_lo=True)
    fnt = _font_of(font)
    def width(s):
        return measure_text(s, fnt, size, letter_spacing)["width"]
    out = []
    for para in str(text).split("\n"):
        words, line = para.split(), ""
        for word in words:
            while width(word) > max_width and len(word) > 1:
                cut = max(1, next((i for i in range(1, len(word))
                                   if width(word[:i + 1]) > max_width),
                                  len(word) - 1))
                if line:
                    out.append(line); line = ""
                out.append(word[:cut]); word = word[cut:]
            trial = f"{line} {word}".strip()
            if line and width(trial) > max_width:
                out.append(line); line = word
            else:
                line = trial
        out.append(line)
    return out


def fit_font_size(text, max_width, font=None, max_height=None,
                  letter_spacing=0.0):
    """Largest em size (m) fitting text in max_width (and max_height)."""
    max_width = _num(max_width, "max_width", lo=0, strict_lo=True)
    fnt = _font_of(font)
    unit = measure_text(text, fnt, 1.0, letter_spacing)
    if unit["width"] <= 0:
        raise TextError("fit_font_size: text has zero width (only spaces?)")
    size = max_width / unit["width"]
    if max_height is not None:
        max_height = _num(max_height, "max_height", lo=0, strict_lo=True)
        size = min(size, max_height / unit["height"])
    return size


def layout_text(text, font=None, size=1.0, align="left", line_spacing=1.0,
                letter_spacing=0.0, max_width=None):
    """Per-line layout dicts: text, width, x_offset, baseline_z.

    With ``max_width`` the text is wrapped first.  Feed lines back into
    text_object one by one for per-line materials/animation.
    """
    if align not in ("left", "center", "right"):
        raise TextError(f"align must be left/center/right, got {align!r}")
    fnt = _font_of(font)
    lines = wrap_text(text, max_width, fnt, size, letter_spacing) \
        if max_width else str(text).split("\n")
    widths = [measure_text(l, fnt, size, letter_spacing)["width"]
              for l in lines]
    widest = max(widths or [0.0])
    line_h = (fnt.ascender - fnt.descender + fnt.line_gap) * size \
        * _num(line_spacing, "line_spacing", lo=0, strict_lo=True)
    out = []
    for i, (line, w) in enumerate(zip(lines, widths)):
        x = {"left": 0.0, "center": (widest - w) / 2,
             "right": widest - w}[align]
        out.append({"text": line, "width": w, "x_offset": x,
                    "baseline_z": -i * line_h, "index": i})
    return {"lines": out, "width": widest,
            "height": line_h * len(lines), "line_height": line_h}


def missing_characters(text, font=None):
    """Sorted unique characters the font has no glyph for."""
    fnt = _font_of(font)
    return sorted({ch for ch in str(text)
                   if ch not in " \n\t" and not fnt.has_char(ch)})


def font_info(font=None):
    """Font metrics summary: glyphs, em metrics, kern pairs, file."""
    fnt = _font_of(font)
    return {"path": str(fnt.path), "name": fnt.path.name,
            "units_per_em": fnt.units_per_em, "glyphs": fnt.num_glyphs,
            "ascender": fnt.ascender, "descender": fnt.descender,
            "line_gap": fnt.line_gap, "cap_height": fnt.cap_height,
            "kern_pairs": len(getattr(fnt, "_kern", {}) or {})}


def transform_text_mesh(mesh, translate=(0, 0, 0), rotate_z=0.0,
                        rotate_x=0.0, rotate_y=0.0, scale=1.0,
                        pivot=(0, 0, 0)):
    """Move/rotate (degrees XYZ)/scale a TextMesh about a pivot."""
    if not isinstance(mesh, TextMesh):
        raise TextError(f"transform_text_mesh needs a TextMesh, got {mesh!r}")
    t, piv = _vec3(translate, "translate"), _vec3(pivot, "pivot")
    sc = (float(scale),) * 3 if isinstance(scale, (int, float)) \
        else _vec3(scale, "scale")
    if any(s == 0 for s in sc):
        raise TextError("transform_text_mesh scale must be non-zero")
    rx, ry, rz = (math.radians(a) for a in (rotate_x, rotate_y, rotate_z))
    verts = []
    for v in mesh.vertices:
        x, y, z = ((v[i] - piv[i]) * sc[i] for i in range(3))
        y, z = y * math.cos(rx) - z * math.sin(rx), \
            y * math.sin(rx) + z * math.cos(rx)
        x, z = x * math.cos(ry) + z * math.sin(ry), \
            -x * math.sin(ry) + z * math.cos(ry)
        x, y = x * math.cos(rz) - y * math.sin(rz), \
            x * math.sin(rz) + y * math.cos(rz)
        verts.append((piv[0] + x + t[0], piv[1] + y + t[1],
                      piv[2] + z + t[2]))
    faces = [tuple(reversed(f)) if sc[0] * sc[1] * sc[2] < 0 else f
             for f in mesh.faces]
    return TextMesh(tuple(verts), tuple(faces), mesh.uvs,
                    dict(mesh.groups), mesh.name)


def _glyph_meshes(text, kwargs):
    obj = text_object(text, **kwargs)
    return obj, [g for g in obj.glyphs if g["mesh"] is not None]


def text_along_arc(text, radius=3.0, center=(0, 0, 0), start_degrees=90.0,
                   direction=-1, **kwargs):
    """Text curved around a circle (badges/logos): one glyph per step.

    Each glyph is rotated in the ground (XY) plane about ``center``
    so the string follows the arc, letters upright in Z.  Returns a
    merged TextMesh.  ``direction`` -1 reads left-to-right over the top.
    """
    radius = _num(radius, "radius", lo=0, strict_lo=True)
    cx, cy, cz = _vec3(center, "center")
    kwargs.setdefault("align", "left")
    kwargs.setdefault("at", (0, 0, 0))
    obj, glyphs = _glyph_meshes(text, kwargs)
    total = obj.info["advance_width"]
    merged = None
    for g in glyphs:
        ox = g["origin"][0]
        frac = (ox + g["advance"] / 2) / total if total else 0.5
        ang = math.radians(start_degrees) + direction * \
            (frac - 0.5) * total / radius
        # glyph local centre -> arc position, rotate about Z (ground arc)
        local_cx = ox + g["advance"] / 2
        moved = transform_text_mesh(g["mesh"], translate=(-local_cx, 0, 0))
        deg = math.degrees(ang) - 90.0
        moved = transform_text_mesh(moved, rotate_z=deg)
        px, py = cx + radius * math.cos(ang), cy + radius * math.sin(ang)
        moved = transform_text_mesh(moved, translate=(px, py, cz))
        merged = moved if merged is None else merged.merged(moved)
    if merged is None:
        raise TextError("text_along_arc: no visible glyphs")
    merged.name = f"text-arc-{text[:16]!r}"
    return merged


def text_along_path(text, path, upright=True, **kwargs):
    """Text following a ground polyline path, glyph by glyph.

    Each glyph sits at its advance distance along the path, rotated to
    the path direction.  Path must be at least the text width long.
    """
    pts = [_vec3(p, "path point") for p in path]
    if len(pts) < 2:
        raise TextError("text_along_path needs a path of >= 2 points")
    kwargs.setdefault("align", "left")
    kwargs.setdefault("at", (0, 0, 0))
    obj, glyphs = _glyph_meshes(text, kwargs)
    dists = [0.0]
    for a, b in zip(pts, pts[1:]):
        dists.append(dists[-1] + math.dist(a, b))
    if dists[-1] < obj.info["advance_width"] - 1e-9:
        raise TextError(f"path is {dists[-1]:.3g} m but text is "
                        f"{obj.info['advance_width']:.3g} m wide; lengthen "
                        "the path or shrink size=")
    import bisect
    merged = None
    for g in glyphs:
        d = g["origin"][0] + g["advance"] / 2
        j = min(max(bisect.bisect_right(dists, d), 1), len(pts) - 1)
        span = dists[j] - dists[j - 1] or 1.0
        f = (d - dists[j - 1]) / span
        pos = tuple(pts[j - 1][k] + f * (pts[j][k] - pts[j - 1][k])
                    for k in range(3))
        yaw = math.degrees(math.atan2(pts[j][1] - pts[j - 1][1],
                                      pts[j][0] - pts[j - 1][0]))
        local_cx = g["origin"][0] + g["advance"] / 2
        moved = transform_text_mesh(g["mesh"], translate=(-local_cx, 0, 0))
        moved = transform_text_mesh(moved, rotate_z=yaw)
        moved = transform_text_mesh(moved, translate=pos)
        merged = moved if merged is None else merged.merged(moved)
    if merged is None:
        raise TextError("text_along_path: no visible glyphs")
    merged.name = f"text-path-{text[:16]!r}"
    return merged


def glyph_svg_path(char, font=None, size=100.0):
    """SVG path data for one glyph outline (y-down SVG convention)."""
    if len(str(char)) != 1:
        raise TextError(f"glyph_svg_path takes one character, got {char!r}")
    fnt = _font_of(font)
    _adv, contours, _gid, _missing = fnt.glyph(char)
    size = _num(size, "size", lo=0, strict_lo=True)
    parts = []
    for contour in contours:
        for seg in contour:
            kind, pts = seg[0], seg[1:]
            def xy(p):
                return f"{p[0] * size:.3f},{-p[1] * size:.3f}"
            if kind == "M":
                parts.append(f"M{xy(pts[0])}")
            elif kind == "L":
                parts.append(f"L{xy(pts[0])}")
            elif kind == "Q":
                parts.append(f"Q{xy(pts[0])} {xy(pts[1])}")
            elif kind == "C":
                parts.append(f"C{xy(pts[0])} {xy(pts[1])} {xy(pts[2])}")
        parts.append("Z")
    return " ".join(parts)


def text_svg(text, font=None, size=100.0, fill="#111111"):
    """Standalone SVG document of the text outlines (vector, no font
    needed to view -- glyphs are real paths)."""
    fnt = _font_of(font)
    size = _num(size, "size", lo=0, strict_lo=True)
    paths, x = [], 0.0
    for line_i, line in enumerate(str(text).split("\n")):
        x, prev = 0.0, None
        y = size * (0.8 + line_i * 1.25)
        for ch in line:
            gid = fnt.glyph_id(ch)
            if prev is not None:
                x += fnt.kern(prev, gid) * size
            if ch != " ":
                d = glyph_svg_path(ch, fnt, size)
                if d:
                    paths.append(f'<path transform="translate({x:.2f},{y:.2f})" '
                                 f'd="{d}"/>')
            x += fnt.advance(gid) * size
            prev = gid
    m = measure_text(text, fnt, size)
    w, h = max(m["width"], 1), size * (1.1 + 1.25 * (m["lines"] - 1))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.1f} '
            f'{h:.1f}" width="{w:.0f}" height="{h:.0f}">'
            f'<g fill="{fill}" fill-rule="evenodd">'
            + "".join(paths) + "</g></svg>")


def save_stl(mesh, path):
    """ASCII STL export of a TextMesh (3D-printable title letters)."""
    if not isinstance(mesh, TextMesh):
        raise TextError(f"save_stl needs a TextMesh, got {mesh!r}")
    lines = [f"solid {mesh.name}"]
    for face in mesh.faces:
        a, b, c = (mesh.vertices[i] for i in face)
        u = tuple(b[i] - a[i] for i in range(3))
        v = tuple(c[i] - a[i] for i in range(3))
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
             u[0] * v[1] - u[1] * v[0])
        ln = math.sqrt(sum(x * x for x in n)) or 1.0
        lines.append(f" facet normal {n[0]/ln:.6g} {n[1]/ln:.6g} {n[2]/ln:.6g}")
        lines.append("  outer loop")
        for p in (a, b, c):
            lines.append(f"   vertex {p[0]:.6g} {p[1]:.6g} {p[2]:.6g}")
        lines += ["  endloop", " endfacet"]
    lines.append(f"endsolid {mesh.name}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def save_ply(mesh, path):
    """ASCII PLY export of a TextMesh (vertices + faces)."""
    if not isinstance(mesh, TextMesh):
        raise TextError(f"save_ply needs a TextMesh, got {mesh!r}")
    lines = ["ply", "format ascii 1.0", f"element vertex {mesh.vertex_count}",
             "property float x", "property float y", "property float z",
             f"element face {mesh.face_count}",
             "property list uchar int vertex_indices", "end_header"]
    lines += [f"{x:.6g} {y:.6g} {z:.6g}" for x, y, z in mesh.vertices]
    lines += [f"3 {a} {b} {c}" for a, b, c in mesh.faces]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def breadth_selftest():
    """Embedded proof with the default font (real glyphs, real widths)."""
    import tempfile, os
    checks = []
    def ok(name, cond):
        checks.append(name)
        if not cond:
            raise TextError(f"breadth_selftest failed: {name}")
    m = measure_text("ASHEN", size=1.0)
    obj = text_object("ASHEN", size=1.0, depth=0.2)
    ok("measure_matches_object",
       abs(m["width"] - obj.info["advance_width"]) < 0.05)
    ok("measure_scales", abs(measure_text("ASHEN", size=2)["width"]
                             - 2 * m["width"]) < 1e-9)
    wrapped = wrap_text("the quick brown fox jumps over", max_width=1.2,
                        size=0.5)
    ok("wrap", len(wrapped) > 1 and all(
        measure_text(l, size=0.5)["width"] <= 1.2 + 1e-9 for l in wrapped))
    size = fit_font_size("ASHEN", max_width=3.0)
    ok("fit", abs(measure_text("ASHEN", size=size)["width"] - 3.0) < 1e-6)
    lay = layout_text("AB\nABCD", size=1.0, align="center")
    ok("layout", lay["lines"][0]["x_offset"] > 0
       and lay["lines"][1]["baseline_z"] < 0)
    ok("missing", missing_characters("ABC") == [])
    info = font_info()
    ok("font_info", info["glyphs"] > 100 and info["cap_height"] > 0)
    moved = transform_text_mesh(obj.mesh, translate=(5, 0, 0), rotate_z=90)
    ok("transform", moved.bounds()[0][0] > 3)
    arc = text_along_arc("ASHEN", radius=3.0, size=0.8, depth=0.15)
    lo, hi = arc.bounds()
    ok("arc", arc.face_count > 100 and hi[1] > 2.0 and lo[1] < 3.2)
    path = text_along_path("GO", [(0, 0, 0), (4, 0, 0), (4, 4, 0)],
                           size=0.8, depth=0.15)
    ok("path", path.face_count > 50 and path.bounds()[1][0] > 0.5)
    ok("svg_path", glyph_svg_path("O").startswith("M")
       and glyph_svg_path("O").count("Z") >= 2)   # outer + counter hole
    svg = text_svg("Hi", size=50)
    ok("svg", svg.startswith("<svg") and svg.count("<path") == 2)
    with tempfile.TemporaryDirectory() as td:
        stl = save_stl(obj.mesh, os.path.join(td, "t.stl"))
        ply = save_ply(obj.mesh, os.path.join(td, "t.ply"))
        ok("stl", Path(stl).read_text().count("facet normal")
           == obj.mesh.face_count)
        ok("ply", "end_header" in Path(ply).read_text())
    return {"module": "text3d", "checks": len(checks), "passed": checks}


__all__ += ["measure_text", "wrap_text", "fit_font_size", "layout_text",
            "missing_characters", "font_info", "transform_text_mesh",
            "text_along_arc", "text_along_path", "glyph_svg_path",
            "text_svg", "save_stl", "save_ply", "breadth_selftest"]
