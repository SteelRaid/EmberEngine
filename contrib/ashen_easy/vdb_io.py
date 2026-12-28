"""OpenVDB (.vdb) read/write for Ashen -- real format, honest subset.

No pyopenvdb on this machine, so this is a clean-room implementation of
the documented/on-disk OpenVDB layout (file version 224, 5-4-3 tree:
root -> 32^3 internal -> 16^3 internal -> 8^3 leaf), written from the
format description, not copied code.  Files it writes follow that layout
(magic, grid descriptors with real byte offsets, metadata, AffineMap
transform, topology pass then leaf-buffer pass) so OpenVDB-based tools
(Blender/Houdini) are expected to open them; that cross-tool open is NOT
verified here (no Blender/OpenVDB binary available) and is not claimed.

    from vdb_io import VDBGrid, write_vdb, read_vdb, grid_from_dense

    density = VDBGrid("density", {(0, 0, 0): 1.0, (1, 0, 0): 0.5},
                      voxel_size=0.1, origin=(0, 0, 0),
                      grid_class="fog volume")
    write_vdb("smoke.vdb", [density], compression="active_mask")
    grids = read_vdb("smoke.vdb")          # {"density": VDBGrid}
    assert grids["density"].voxels[(0, 0, 0)] == 1.0
    dense, bbox_min = grids["density"].to_dense()   # numpy (nz, ny, nx)

Supported, for real:
  * write + read: float / double / vec3s / vec3d / int32 grids,
    multiple grids per file, negative voxel coordinates, sparse
    (only active voxels stored), background value, grid class
    (level set / fog volume / unknown), name + custom metadata
    (str/bool/int/float/vec3), voxel size + origin (AffineMap).
  * compression on write: "none", "active_mask" (inactive values
    omitted when <= 2 distinct, per-node indicator byte 0-6), "zip"
    (zlib buffers, i64 size prefix, negative = stored raw), and
    "zip+active_mask".  Half-float storage on write (``half=True``,
    float/vec3s only) and on read.
  * read: file versions 220-225, the compressions above, tiles at
    root/internal level (expanded to active voxels), transforms
    AffineMap / ScaleMap / UniformScaleMap / TranslationMap /
    ScaleTranslateMap / UniformScaleTranslateMap / UnitaryMap /
    UnitaryAndTranslationMap (all reduced to a 4x4 matrix),
    generic metadata (unknown types kept as raw bytes).

Honest limits -- these raise :class:`UnsupportedVDBError`, never a
silent misread: Blosc compression (no blosc library here), point-data
/ point-index grids, bool/mask grids, instanced grids (instance
parent != 0), NonlinearFrustumMap transforms, file versions outside
220-225, non-5-4-3 trees.  Inactive (non-active) voxel values inside
leaf/internal nodes are reconstructed on read but only *active*
voxels are exposed in ``VDBGrid.voxels``; writing stores exactly the
voxels given, active.  Delayed-load metadata, if present in a file,
is parsed as raw bytes and ignored (trees are read in full anyway).
"""
from __future__ import annotations

import math
import struct
import uuid
import zlib
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "VDBGrid", "VDBError", "UnsupportedVDBError", "write_vdb", "read_vdb",
    "read_vdb_header", "grid_from_dense", "grid_from_volume",
    "COMPRESS_NONE", "COMPRESS_ZIP", "COMPRESS_ACTIVE_MASK",
    "COMPRESS_BLOSC", "FILE_VERSION",
]

MAGIC = b" VDB\x00\x00\x00\x00"          # 0x56444220 as i64 LE
FILE_VERSION = 224                        # multipass IO, widely readable
_LIBRARY = (10, 0)
COMPRESS_NONE, COMPRESS_ZIP = 0, 0x1
COMPRESS_ACTIVE_MASK, COMPRESS_BLOSC = 0x2, 0x4
_COMPRESSIONS = {
    "none": COMPRESS_NONE, "zip": COMPRESS_ZIP,
    "active_mask": COMPRESS_ACTIVE_MASK,
    "zip+active_mask": COMPRESS_ZIP | COMPRESS_ACTIVE_MASK,
    "active_mask+zip": COMPRESS_ZIP | COMPRESS_ACTIVE_MASK,
}
# value type -> (struct fmt per voxel, components, tree type name)
_TYPES = {
    "float": ("f", 1), "double": ("d", 1), "int32": ("i", 1),
    "int64": ("q", 1), "vec3s": ("3f", 3), "vec3d": ("3d", 3),
    "vec3i": ("3i", 3),
}
_HALFABLE = {"float", "vec3s", "double", "vec3d"}
_CLASSES = {"level set", "fog volume", "unknown"}
_MAX_VOXELS = 4_000_000     # shot-scale guard, keeps RAM honest


class VDBError(Exception):
    """Malformed / truncated .vdb data."""


class UnsupportedVDBError(VDBError):
    """A real .vdb feature this module does not implement (named)."""


def _is_vec(value_type):
    return _TYPES[value_type][1] == 3


def _zero(value_type):
    return (0.0, 0.0, 0.0) if _is_vec(value_type) else 0.0


def _coerce(value, value_type, what="value"):
    if _is_vec(value_type):
        try:
            out = tuple(float(v) for v in value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{what} must be three numbers") from exc
        if len(out) != 3 or not all(math.isfinite(v) for v in out):
            raise ValueError(f"{what} must be three finite numbers")
        return out
    out = float(value) if value_type in ("float", "double") else int(value)
    if isinstance(out, float) and not math.isfinite(out):
        raise ValueError(f"{what} must be finite")
    return out


def _neg(value):
    return tuple(-v for v in value) if isinstance(value, tuple) else -value


# ------------------------------------------------------------------- grid
@dataclass
class VDBGrid:
    """One sparse grid: ``voxels`` maps (i, j, k) index -> active value.

    World position of voxel (i, j, k) is ``origin + voxel_size*(i,j,k)``
    (index = voxel centre, the OpenVDB convention) unless ``matrix``
    (4x4 row-major, row-vector convention ``world = [i j k 1] @ M``)
    was read from a file, in which case it wins.
    """
    name: str = "density"
    voxels: dict = field(default_factory=dict)
    value_type: str = "float"
    voxel_size: float = 1.0
    origin: tuple = (0.0, 0.0, 0.0)
    background: object = None          # None -> 0 / (0,0,0)
    grid_class: str = "unknown"
    metadata: dict = field(default_factory=dict)
    matrix: tuple = None               # 16 floats, row-major, or None

    def __post_init__(self):
        if self.value_type not in _TYPES:
            raise ValueError(
                f"value_type must be one of {sorted(_TYPES)}, "
                f"got {self.value_type!r}")
        if not str(self.name):
            raise ValueError("grid name must not be empty")
        self.name = str(self.name)
        if self.grid_class not in _CLASSES:
            raise ValueError(f"grid_class must be one of {sorted(_CLASSES)}")
        self.voxel_size = float(self.voxel_size)
        if not math.isfinite(self.voxel_size) or self.voxel_size <= 0:
            raise ValueError("voxel_size must be positive")
        self.origin = tuple(float(v) for v in self.origin)
        if len(self.origin) != 3:
            raise ValueError("origin must be three numbers")
        self.background = _coerce(
            _zero(self.value_type) if self.background is None
            else self.background, self.value_type, "background")
        clean = {}
        for coord, value in dict(self.voxels).items():
            i, j, k = (int(c) for c in coord)
            if not all(-2**31 <= c < 2**31 for c in (i, j, k)):
                raise ValueError(f"voxel coord {coord} outside int32")
            clean[(i, j, k)] = _coerce(value, self.value_type)
        if len(clean) > _MAX_VOXELS:
            raise ValueError(f"{len(clean)} voxels over cap {_MAX_VOXELS}")
        self.voxels = clean
        if self.matrix is not None:
            self.matrix = tuple(float(v) for v in self.matrix)
            if len(self.matrix) != 16:
                raise ValueError("matrix must be 16 floats")

    def __len__(self):
        return len(self.voxels)

    def __repr__(self):
        return (f"VDBGrid({self.name!r}, {self.value_type}, "
                f"active={len(self.voxels)}, bbox={self.bbox()}, "
                f"voxel_size={self.voxel_size:g}, class={self.grid_class!r})")

    def bbox(self):
        """((imin,jmin,kmin), (imax,jmax,kmax)) inclusive, or None."""
        if not self.voxels:
            return None
        lo = tuple(min(c[a] for c in self.voxels) for a in range(3))
        hi = tuple(max(c[a] for c in self.voxels) for a in range(3))
        return lo, hi

    def transform_matrix(self):
        if self.matrix is not None:
            return self.matrix
        s, (ox, oy, oz) = self.voxel_size, self.origin
        return (s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, ox, oy, oz, 1.0)

    def index_to_world(self, coord):
        i, j, k = (float(c) for c in coord)
        m = self.transform_matrix()
        return tuple(i * m[a] + j * m[4 + a] + k * m[8 + a] + m[12 + a]
                     for a in range(3))

    def get(self, coord, default=None):
        return self.voxels.get(tuple(int(c) for c in coord),
                               self.background if default is None else default)

    def set(self, coord, value):
        i, j, k = (int(c) for c in coord)
        self.voxels[(i, j, k)] = _coerce(value, self.value_type)
        return self

    def to_dense(self):
        """(numpy array (nz, ny, nx[, 3]), bbox_min) of active values.

        Inactive cells hold the background value.  Empty grid ->
        shape (0, 0, 0) array and bbox_min (0, 0, 0).
        """
        import numpy as np
        box = self.bbox()
        if box is None:
            shape = (0, 0, 0, 3) if _is_vec(self.value_type) else (0, 0, 0)
            return np.zeros(shape, dtype=np.float64), (0, 0, 0)
        lo, hi = box
        nx, ny, nz = (hi[a] - lo[a] + 1 for a in range(3))
        if nx * ny * nz > 64_000_000:
            raise ValueError(f"dense bbox {nx}x{ny}x{nz} too large; "
                             "crop or use .voxels directly")
        dtype = np.float64 if self.value_type in ("double", "vec3d") \
            else np.float32 if self.value_type in ("float", "vec3s") \
            else np.int64
        shape = (nz, ny, nx, 3) if _is_vec(self.value_type) else (nz, ny, nx)
        arr = np.empty(shape, dtype=dtype)
        arr[...] = self.background
        for (i, j, k), v in self.voxels.items():
            arr[k - lo[2], j - lo[1], i - lo[0]] = v
        return arr, lo


def grid_from_dense(array, name="density", voxel_size=1.0,
                    origin=(0.0, 0.0, 0.0), threshold=0.0,
                    grid_class="fog volume", value_type="float",
                    bbox_min=(0, 0, 0)):
    """Sparse grid from a dense (nz, ny, nx) [or (...,3)] array.

    Scalar cells with ``abs(v) > threshold`` become active; vector
    cells whose length exceeds ``threshold``.  ``bbox_min`` is the
    index coordinate of array cell [0, 0, 0].
    """
    import numpy as np
    arr = np.asarray(array, dtype=np.float64)
    vec = _is_vec(value_type)
    if arr.ndim != (4 if vec else 3) or (vec and arr.shape[-1] != 3):
        raise ValueError(f"array shape {arr.shape} does not fit {value_type}")
    mag = np.linalg.norm(arr, axis=-1) if vec else np.abs(arr)
    ks, js, is_ = np.nonzero(mag > float(threshold))
    if len(is_) > _MAX_VOXELS:
        raise ValueError(f"{len(is_)} active voxels over cap {_MAX_VOXELS}")
    voxels = {}
    for i, j, k in zip(is_.tolist(), js.tolist(), ks.tolist()):
        coord = (i + bbox_min[0], j + bbox_min[1], k + bbox_min[2])
        voxels[coord] = tuple(arr[k, j, i]) if vec else float(arr[k, j, i])
    return VDBGrid(name, voxels, value_type=value_type,
                   voxel_size=voxel_size, origin=origin,
                   grid_class=grid_class)


def grid_from_volume(volume, name="density", threshold=0.01,
                     field="density"):
    """Grid from a volumes.Volume (density or temperature field).

    Voxel (i, j, k) sits at the volume's cell centre, so origin is
    shifted half a cell; anisotropic cells use the x cell size and
    the y/z scale is baked into the transform matrix instead.
    """
    nx, ny, nz = volume.resolution
    data = getattr(volume, field)
    voxels = {}
    for k in range(nz):
        for j in range(ny):
            base = (k * ny + j) * nx
            for i in range(nx):
                v = data[base + i]
                if abs(v) > threshold:
                    voxels[(i, j, k)] = float(v)
    cx, cy, cz = volume.cell
    ox, oy, oz = volume.origin
    matrix = (cx, 0, 0, 0, 0, cy, 0, 0, 0, 0, cz, 0,
              ox + cx / 2, oy + cy / 2, oz + cz / 2, 1.0)
    return VDBGrid(name, voxels, voxel_size=cx, origin=volume.origin,
                   grid_class="fog volume", matrix=matrix)


# ------------------------------------------------------------- byte layer
class _Writer:
    def __init__(self):
        self.buf = bytearray()

    def raw(self, data):
        self.buf += data

    def u8(self, v): self.buf += struct.pack("<B", v)
    def u32(self, v): self.buf += struct.pack("<I", v)
    def i32(self, v): self.buf += struct.pack("<i", v)
    def u64(self, v): self.buf += struct.pack("<Q", v)
    def f64(self, v): self.buf += struct.pack("<d", v)

    def string(self, s):
        data = str(s).encode("utf-8")
        self.u32(len(data))
        self.buf += data

    def patch_u64(self, pos, v):
        self.buf[pos:pos + 8] = struct.pack("<Q", v)

    @property
    def pos(self):
        return len(self.buf)


class _Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, n, what="data"):
        if n < 0 or self.pos + n > len(self.data):
            raise VDBError(
                f"truncated .vdb: wanted {n} bytes of {what} at "
                f"{self.pos}, file is {len(self.data)} bytes")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt, what="value"):
        return struct.unpack("<" + fmt, self.take(struct.calcsize(fmt), what))

    def u8(self): return self.unpack("B")[0]
    def u32(self): return self.unpack("I")[0]
    def i32(self): return self.unpack("i")[0]
    def u64(self): return self.unpack("Q")[0]
    def f64(self): return self.unpack("d")[0]

    def string(self):
        n = self.u32()
        if n > 1_000_000:
            raise VDBError(f"implausible string length {n} at {self.pos}")
        return self.take(n, "string").decode("utf-8", "replace")


# --------------------------------------------------------------- metadata
_META_FMT = {  # type name -> struct fmt of the value payload
    "bool": "B", "int32": "i", "int64": "q", "float": "f", "double": "d",
    "half": "e", "vec2i": "2i", "vec2s": "2f", "vec2d": "2d",
    "vec3i": "3i", "vec3s": "3f", "vec3d": "3d",
    "vec4i": "4i", "vec4s": "4f", "vec4d": "4d",
    "mat4s": "16f", "mat4d": "16d",
}


def _write_metadata(w, meta):
    items = sorted(meta.items())
    w.u32(len(items))
    for name, value in items:
        w.string(name)
        if isinstance(value, bool):
            w.string("bool"); w.u32(1); w.u8(1 if value else 0)
        elif isinstance(value, str):
            w.string("string"); w.string(value)
        elif isinstance(value, int):
            w.string("int64"); w.u32(8); w.raw(struct.pack("<q", value))
        elif isinstance(value, float):
            w.string("double"); w.u32(8); w.f64(value)
        elif isinstance(value, (tuple, list)) and len(value) == 3:
            w.string("vec3d"); w.u32(24)
            for v in value:
                w.f64(float(v))
        elif isinstance(value, (tuple, list)) and len(value) == 3 and \
                all(isinstance(v, int) for v in value):
            w.string("vec3i"); w.u32(12)
            for v in value:
                w.i32(v)
        else:
            raise ValueError(f"metadata {name!r}: unsupported value "
                             f"{value!r} (str/bool/int/float/vec3 only)")


def _read_metadata(r):
    count = r.u32()
    if count > 100_000:
        raise VDBError(f"implausible metadata count {count}")
    meta = {}
    for _ in range(count):
        name, type_name = r.string(), r.string()
        size = r.u32()
        payload = r.take(size, f"metadata {name!r}")
        if type_name == "string":
            meta[name] = payload.decode("utf-8", "replace")
        elif type_name in _META_FMT and \
                struct.calcsize(_META_FMT[type_name]) == size:
            vals = struct.unpack("<" + _META_FMT[type_name], payload)
            meta[name] = bool(vals[0]) if type_name == "bool" else \
                vals[0] if len(vals) == 1 else vals
        else:  # unknown / delayed-load etc: keep raw, stay in sync
            meta[name] = payload
    return meta


# --------------------------------------------------------- value buffers
def _pack_values(values, value_type, half):
    if half:
        fmt = "e" * (3 if _is_vec(value_type) else 1)
    else:
        fmt = _TYPES[value_type][0]
    if _is_vec(value_type):
        flat = [c for v in values for c in v]
    else:
        flat = list(values)
    return struct.pack(f"<{len(flat)}{fmt[-1]}", *flat) if flat else b""


def _unpack_values(data, count, value_type, half):
    if half:
        comp, ch = (3 if _is_vec(value_type) else 1), "e"
    else:
        comp, ch = _TYPES[value_type][1], _TYPES[value_type][0][-1]
    flat = struct.unpack(f"<{count * comp}{ch}", data)
    if comp == 3:
        return [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]
    return list(flat)


def _value_size(value_type, half):
    comp = _TYPES[value_type][1]
    return comp * (2 if half else struct.calcsize(_TYPES[value_type][0][-1]))


def _mask_words(bits, total):
    words = [0] * (total // 64)
    for b in bits:
        words[b >> 6] |= 1 << (b & 63)
    return words


def _write_mask(w, bits, total):
    for word in _mask_words(bits, total):
        w.u64(word)


def _read_mask(r, total):
    bits = []
    for wi in range(total // 64):
        word = r.u64()
        while word:
            low = word & -word
            bits.append(wi * 64 + low.bit_length() - 1)
            word ^= low
    return bits


def _write_buffer(w, values, active_bits, child_bits, background,
                  value_type, half, compression):
    """One node value buffer, with per-node indicator byte (v>=222).

    ``values`` is the full slot array; ``active_bits`` the value mask;
    ``child_bits`` slots that are child pointers (internal nodes,
    excluded from inactive-value analysis).  Mirrors OpenVDB's
    mask-compression metadata codes 0-6.
    """
    total = len(values)
    if not (compression & COMPRESS_ACTIVE_MASK):
        w.u8(6)  # NO_MASK_AND_ALL_VALS
        payload = _pack_values(values, value_type, half)
        _write_payload(w, payload, compression)
        return
    active = set(active_bits)
    children = set(child_bits)
    inactive_vals = []
    for idx in range(total):
        if idx in active or idx in children:
            continue
        v = values[idx]
        if v not in inactive_vals:
            inactive_vals.append(v)
            if len(inactive_vals) > 2:
                break
    bg, neg_bg = background, _neg(background)
    code, stored, selection = 6, [], None
    if len(inactive_vals) <= 1:
        v0 = inactive_vals[0] if inactive_vals else bg
        if v0 == bg:
            code = 0
        elif v0 == neg_bg:
            code = 1
        else:
            code, stored = 2, [v0]
    elif len(inactive_vals) == 2:
        a, b = inactive_vals
        if a != bg and b != bg:
            code, stored = 5, [a, b]
            selection = [i for i in range(total)
                         if i not in active and i not in children
                         and values[i] == b]
        elif b == bg and a == neg_bg:
            code = 3
            selection = [i for i in range(total)
                         if i not in active and i not in children
                         and values[i] == bg]
        elif b == bg:
            code, stored = 4, [a]
            selection = [i for i in range(total)
                         if i not in active and i not in children
                         and values[i] == bg]
        elif a == bg and b == neg_bg:
            code = 3
            selection = [i for i in range(total)
                         if i not in active and i not in children
                         and values[i] == bg]
        elif a == bg:
            code, stored = 4, [b]
            selection = [i for i in range(total)
                         if i not in active and i not in children
                         and values[i] == bg]
    w.u8(code)
    for v in stored:  # inactive values stored at full precision
        w.raw(_pack_values([v], value_type, False))
    if selection is not None:
        _write_mask(w, selection, total)
    kept = values if code == 6 else [values[i] for i in sorted(active)]
    _write_payload(w, _pack_values(kept, value_type, half), compression)


def _write_payload(w, payload, compression):
    if compression & COMPRESS_ZIP:
        if not payload:
            w.raw(struct.pack("<q", 0))
            return
        zipped = zlib.compress(payload)
        if len(zipped) < len(payload):
            w.raw(struct.pack("<q", len(zipped)))
            w.raw(zipped)
            return
        w.raw(struct.pack("<q", -len(payload)))
    w.raw(payload)


def _read_payload(r, nbytes, compression, what="value buffer"):
    if compression & COMPRESS_BLOSC:
        raise UnsupportedVDBError(
            "Blosc-compressed .vdb (no blosc library here); "
            "re-export with zip or no compression")
    if compression & COMPRESS_ZIP:
        size = r.unpack("q")[0]
        if size == 0 and nbytes == 0:
            return b""
        if size < 0:
            if -size != nbytes:
                raise VDBError(f"{what}: raw size {-size} != {nbytes}")
            return r.take(nbytes, what)
        if size > 512_000_000:
            raise VDBError(f"{what}: implausible zip size {size}")
        try:
            out = zlib.decompress(r.take(size, what))
        except zlib.error as exc:
            raise VDBError(f"{what}: zlib failed: {exc}") from exc
        if len(out) != nbytes:
            raise VDBError(f"{what}: unzipped {len(out)} != {nbytes}")
        return out
    return r.take(nbytes, what)


def _read_buffer(r, total, active_bits, background, value_type, half,
                 compression, file_version):
    """Inverse of _write_buffer; returns full slot list."""
    code = r.u8() if file_version >= 222 else 6
    if code > 6:
        raise VDBError(f"bad node mask-compression code {code}")
    bg, neg_bg = background, _neg(background)
    inactive0 = bg if code == 0 else neg_bg
    inactive1 = bg
    if code in (2, 4, 5):
        size = _value_size(value_type, False)
        inactive0 = _unpack_values(r.take(size, "inactive value"),
                                   1, value_type, False)[0]
        if code == 5:
            inactive1 = _unpack_values(r.take(size, "inactive value"),
                                       1, value_type, False)[0]
    selection = set()
    if code in (3, 4, 5):
        selection = set(_read_mask(r, total))
    mask_compressed = bool(compression & COMPRESS_ACTIVE_MASK) \
        and code != 6 and file_version >= 222
    count = len(active_bits) if mask_compressed else total
    data = _read_payload(r, count * _value_size(value_type, half),
                         compression)
    kept = _unpack_values(data, count, value_type, half)
    if not mask_compressed:
        return kept
    out = [None] * total
    for idx, v in zip(sorted(active_bits), kept):
        out[idx] = v
    for idx in range(total):
        if out[idx] is None:
            out[idx] = inactive1 if idx in selection else inactive0
    return out


# ------------------------------------------------------------------ write
def _tree_of(grid):
    """Group voxels: {(root origin): {(upper bit): {(lower bit):
    {leaf bit: value}}}} plus per-node active-bit sets."""
    roots = {}
    for (i, j, k), v in grid.voxels.items():
        root = (i & ~4095, j & ~4095, k & ~4095)
        upper = ((i >> 7) & 31) << 10 | ((j >> 7) & 31) << 5 | ((k >> 7) & 31)
        lower = ((i >> 3) & 15) << 8 | ((j >> 3) & 15) << 4 | ((k >> 3) & 15)
        leaf = (i & 7) << 6 | (j & 7) << 3 | (k & 7)
        roots.setdefault(root, {}).setdefault(upper, {}) \
            .setdefault(lower, {})[leaf] = v
    return roots


def _write_tree(w, grid, half, compression):
    roots = _tree_of(grid)
    bg = grid.background
    zero = _zero(grid.value_type)
    w.u32(1)                       # buffer count (multipass IO)
    w.raw(_pack_values([bg], grid.value_type, False))
    w.u32(0)                       # root tiles: none written
    w.u32(len(roots))
    leaves = []                    # (origin, {leaf bit: value}) DFS order
    for root in sorted(roots):
        uppers = roots[root]
        for c in root:
            w.i32(c)
        _write_mask(w, sorted(uppers), 32768)      # child mask
        _write_mask(w, [], 32768)                  # value (tile) mask
        _write_buffer(w, [zero] * 32768, [], sorted(uppers), bg,
                      grid.value_type, half, compression)
        for upper in sorted(uppers):
            lowers = uppers[upper]
            _write_mask(w, sorted(lowers), 4096)
            _write_mask(w, [], 4096)
            _write_buffer(w, [zero] * 4096, [], sorted(lowers), bg,
                          grid.value_type, half, compression)
            ux, uy, uz = upper >> 10, (upper >> 5) & 31, upper & 31
            for lower in sorted(lowers):
                leaf = lowers[lower]
                _write_mask(w, sorted(leaf), 512)  # leaf value mask
                lx, ly, lz = lower >> 8, (lower >> 4) & 15, lower & 15
                origin = (root[0] + ux * 128 + lx * 8,
                          root[1] + uy * 128 + ly * 8,
                          root[2] + uz * 128 + lz * 8)
                leaves.append((origin, leaf))
    for _origin, leaf in leaves:                   # buffer pass
        _write_mask(w, sorted(leaf), 512)
        values = [leaf.get(b, bg) for b in range(512)]
        _write_buffer(w, values, sorted(leaf), [], bg,
                      grid.value_type, half, compression)


def write_vdb(path, grids, compression="active_mask", half=False,
              file_metadata=None):
    """Write one grid or a list of grids to ``path`` (.vdb).

    ``compression``: "none" | "active_mask" | "zip" | "zip+active_mask"
    (active_mask is the OpenVDB default flavour and much smaller).
    Returns the path.  Byte offsets in grid descriptors are real.
    """
    if isinstance(grids, VDBGrid):
        grids = [grids]
    grids = list(grids)
    if not grids:
        raise ValueError("write_vdb needs at least one grid")
    if compression not in _COMPRESSIONS:
        raise ValueError(f"compression must be one of "
                         f"{sorted(_COMPRESSIONS)}, got {compression!r}")
    flags = _COMPRESSIONS[compression]
    names = [g.name for g in grids]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate grid names {names}")
    for g in grids:
        if half and g.value_type not in _HALFABLE:
            raise ValueError(f"half=True needs float/vec3 grid, "
                             f"{g.name!r} is {g.value_type}")
    w = _Writer()
    w.raw(MAGIC)
    w.u32(FILE_VERSION)
    w.u32(_LIBRARY[0]); w.u32(_LIBRARY[1])
    w.u8(1)                        # grid offsets are present
    w.string(str(uuid.uuid4()))
    _write_metadata(w, dict(file_metadata or {}))
    w.u32(len(grids))
    for grid in grids:
        tree_type = f"Tree_{grid.value_type}_5_4_3" + \
            ("_HalfFloat" if half else "")
        w.string(grid.name)
        w.string(tree_type)
        w.u32(0)                   # instance parent: none
        desc_pos = w.pos
        w.u64(0); w.u64(0); w.u64(0)   # descriptor pos, data start/end
        w.patch_u64(desc_pos, w.pos)
        data_start = w.pos
        w.patch_u64(desc_pos + 8, data_start)
        w.u32(flags)
        meta = dict(grid.metadata)
        meta.setdefault("class", grid.grid_class)
        meta.setdefault("name", grid.name)
        meta.setdefault("file_compression",
                        {0: "none", 1: "zip", 2: "active mask",
                         3: "zip + active mask"}[flags])
        meta.setdefault("is_saved_as_half_float", bool(half))
        meta.setdefault("creator", "ashen_easy vdb_io")
        box = grid.bbox()
        if box is not None:
            meta.setdefault("file_bbox_min", box[0])
            meta.setdefault("file_bbox_max", box[1])
        # vec3i bbox must not go through the vec3d branch:
        bbox_meta = {k: meta.pop(k) for k in
                     ("file_bbox_min", "file_bbox_max") if k in meta}
        items = sorted(meta.items())
        w.u32(len(items) + len(bbox_meta))
        for name, value in items:
            _write_metadata_entry(w, name, value)
        for name in sorted(bbox_meta):
            w.string(name); w.string("vec3i"); w.u32(12)
            for c in bbox_meta[name]:
                w.i32(int(c))
        w.string("AffineMap")
        for v in grid.transform_matrix():
            w.f64(float(v))
        _write_tree(w, grid, half, flags)
        w.patch_u64(desc_pos + 16, w.pos)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(w.buf))
    return path


def _write_metadata_entry(w, name, value):
    single = _Writer()
    _write_metadata(single, {name: value})
    w.raw(bytes(single.buf)[4:])   # strip the count


# ------------------------------------------------------------------- read
def _read_transform(r):
    """Return 4x4 row-major matrix (row-vector convention)."""
    kind = r.string()

    def mat(scale=(1, 1, 1), trans=(0, 0, 0), linear=None):
        if linear is None:
            linear = (scale[0], 0, 0, 0, scale[1], 0, 0, 0, scale[2])
        return (linear[0], linear[1], linear[2], 0,
                linear[3], linear[4], linear[5], 0,
                linear[6], linear[7], linear[8], 0,
                trans[0], trans[1], trans[2], 1.0)

    if kind == "AffineMap":
        return tuple(r.f64() for _ in range(16))
    if kind in ("UniformScaleMap", "ScaleMap"):
        scale = tuple(r.f64() for _ in range(3))
        return mat(scale=scale)
    if kind == "TranslationMap":
        return mat(trans=tuple(r.f64() for _ in range(3)))
    if kind in ("ScaleTranslateMap", "UniformScaleTranslateMap"):
        scale = tuple(r.f64() for _ in range(3))
        trans = tuple(r.f64() for _ in range(3))
        return mat(scale=scale, trans=trans)
    if kind == "UnitaryMap":
        return mat(linear=tuple(r.f64() for _ in range(9)))
    if kind == "UnitaryAndTranslationMap":
        linear = tuple(r.f64() for _ in range(9))
        trans = tuple(r.f64() for _ in range(3))
        return mat(trans=trans, linear=linear)
    raise UnsupportedVDBError(
        f"transform map {kind!r} not supported (frustum/compound maps "
        "need a full OpenVDB); grid data not read")


def _read_tree(r, value_type, half, compression, file_version):
    buffer_count = r.u32()
    if buffer_count != 1:
        raise UnsupportedVDBError(
            f"tree with {buffer_count} buffers (point data?) not supported")
    size = _value_size(value_type, False)
    background = _unpack_values(r.take(size, "background"), 1,
                                value_type, False)[0]
    voxels = {}
    num_tiles = r.u32()
    if num_tiles > 1_000_000:
        raise VDBError(f"implausible root tile count {num_tiles}")
    for _ in range(num_tiles):
        origin = tuple(r.i32() for _ in range(3))
        value = _unpack_values(r.take(size, "root tile"), 1,
                               value_type, False)[0]
        active = r.u8()
        if active:
            raise UnsupportedVDBError(
                "active root tile spans 4096^3 voxels; "
                "refusing to expand it")
        del origin, value
    num_roots = r.u32()
    if num_roots > 1_000_000:
        raise VDBError(f"implausible root node count {num_roots}")
    leaves = []                    # (origin, active bits)
    for _ in range(num_roots):
        root = tuple(r.i32() for _ in range(3))
        child_bits = _read_mask(r, 32768)
        tile_bits = _read_mask(r, 32768)
        values = _read_buffer(r, 32768, tile_bits, background,
                              value_type, half, compression, file_version)
        for bit in tile_bits:      # internal tile: 128^3 active voxels
            ux, uy, uz = bit >> 10, (bit >> 5) & 31, bit & 31
            base = (root[0] + ux * 128, root[1] + uy * 128,
                    root[2] + uz * 128)
            _expand_tile(voxels, base, 128, values[bit])
        for upper in child_bits:
            lower_bits = _read_mask(r, 4096)
            tile2_bits = _read_mask(r, 4096)
            values2 = _read_buffer(r, 4096, tile2_bits, background,
                                   value_type, half, compression,
                                   file_version)
            ux, uy, uz = upper >> 10, (upper >> 5) & 31, upper & 31
            ubase = (root[0] + ux * 128, root[1] + uy * 128,
                     root[2] + uz * 128)
            for bit in tile2_bits:  # leaf tile: 8^3 active voxels
                lx, ly, lz = bit >> 8, (bit >> 4) & 15, bit & 15
                base = (ubase[0] + lx * 8, ubase[1] + ly * 8,
                        ubase[2] + lz * 8)
                _expand_tile(voxels, base, 8, values2[bit])
            for lower in lower_bits:
                leaf_bits = _read_mask(r, 512)
                lx, ly, lz = lower >> 8, (lower >> 4) & 15, lower & 15
                origin = (ubase[0] + lx * 8, ubase[1] + ly * 8,
                          ubase[2] + lz * 8)
                leaves.append((origin, leaf_bits))
    for origin, _bits in leaves:   # buffer pass, same DFS order
        active_bits = _read_mask(r, 512)
        values = _read_buffer(r, 512, active_bits, background,
                              value_type, half, compression, file_version)
        for bit in active_bits:
            coord = (origin[0] + (bit >> 6), origin[1] + ((bit >> 3) & 7),
                     origin[2] + (bit & 7))
            voxels[coord] = values[bit]
            if len(voxels) > _MAX_VOXELS:
                raise VDBError(f"grid over {_MAX_VOXELS} active voxels; "
                               "refusing (RAM guard)")
    return background, voxels


def _expand_tile(voxels, base, span, value):
    if len(voxels) + span ** 3 > _MAX_VOXELS:
        raise UnsupportedVDBError(
            f"active tile at {base} spans {span}^3 voxels; expanding "
            f"would exceed {_MAX_VOXELS} (RAM guard)")
    for i in range(span):
        for j in range(span):
            for k in range(span):
                voxels[(base[0] + i, base[1] + j, base[2] + k)] = value


def _parse_header(r):
    magic = r.take(8, "magic")
    if magic != MAGIC:
        raise VDBError(f"not a .vdb file (magic {magic!r})")
    version = r.u32()
    if not 220 <= version <= 225:
        raise UnsupportedVDBError(
            f"file version {version} outside supported 220-225")
    library = (r.u32(), r.u32())
    has_offsets = r.u8()
    file_uuid = r.string()
    file_meta = _read_metadata(r)
    grid_count = r.u32()
    if grid_count > 10_000:
        raise VDBError(f"implausible grid count {grid_count}")
    return {"file_version": version, "library_version": library,
            "has_grid_offsets": bool(has_offsets), "uuid": file_uuid,
            "metadata": file_meta, "grid_count": grid_count}


def read_vdb_header(path):
    """Header + grid names/types without reading voxel data.

    Grid descriptors are walked using their byte offsets when present;
    without offsets only the first grid's name/type is reachable this
    way and the rest are reported as unknown (honest, not guessed).
    """
    data = Path(path).read_bytes()
    r = _Reader(data)
    header = _parse_header(r)
    grids = []
    for _ in range(header["grid_count"]):
        if r.pos >= len(data):
            break
        name, tree_type = r.string(), r.string()
        instance_parent = r.u32()
        desc_pos, start, end = r.u64(), r.u64(), r.u64()
        grids.append({"name": name, "tree_type": tree_type,
                      "instance_parent": instance_parent,
                      "descriptor_offset": desc_pos,
                      "data_start": start, "data_end": end})
        if end > r.pos and end <= len(data):
            r.pos = end
        else:
            break
    header["grids"] = grids
    header["file_size"] = len(data)
    return header


def read_vdb(path):
    """Read all grids -> {name: VDBGrid}.  See module docstring for
    the supported subset; unsupported features raise, naming them."""
    data = Path(path).read_bytes()
    r = _Reader(data)
    header = _parse_header(r)
    version = header["file_version"]
    grids = {}
    for _ in range(header["grid_count"]):
        name, tree_type = r.string(), r.string()
        instance_parent = r.u32()
        if instance_parent:
            raise UnsupportedVDBError(
                f"grid {name!r} is an instance of grid "
                f"{instance_parent}; instanced grids not supported")
        _desc, _start, _end = r.u64(), r.u64(), r.u64()
        half = tree_type.endswith("_HalfFloat")
        core = tree_type[:-len("_HalfFloat")] if half else tree_type
        parts = core.split("_")
        if len(parts) != 5 or parts[0] != "Tree" or parts[2:] != ["5", "4", "3"]:
            raise UnsupportedVDBError(
                f"grid {name!r} tree type {tree_type!r} is not a "
                "supported Tree_<type>_5_4_3 grid")
        value_type = parts[1]
        if value_type not in _TYPES:
            raise UnsupportedVDBError(
                f"grid {name!r} value type {value_type!r} not supported "
                f"(supported: {sorted(_TYPES)})")
        compression = r.u32()
        if compression & COMPRESS_BLOSC:
            raise UnsupportedVDBError(
                f"grid {name!r} is Blosc-compressed (no blosc library "
                "here); re-export with zip or no compression")
        if compression & ~0x7:
            raise VDBError(f"grid {name!r}: unknown compression "
                           f"flags {compression:#x}")
        meta = _read_metadata(r)
        matrix = _read_transform(r)
        background, voxels = _read_tree(r, value_type, half, compression,
                                       version)
        grid_class = meta.get("class", "unknown")
        if grid_class not in _CLASSES:
            grid_class = "unknown"
        # voxel size / origin recovered from the matrix when axis-aligned
        voxel_size = math.sqrt(matrix[0] ** 2 + matrix[1] ** 2 +
                               matrix[2] ** 2) or 1.0
        grids[name] = VDBGrid(
            name, voxels, value_type=value_type, voxel_size=voxel_size,
            origin=(matrix[12], matrix[13], matrix[14]),
            background=background, grid_class=grid_class,
            metadata={k: v for k, v in meta.items()
                      if k not in ("class", "name")},
            matrix=matrix)
    return grids
