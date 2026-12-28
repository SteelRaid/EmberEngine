"""OpenVDB (.vdb) read/write for Ashen -- real format, honest subset.

No pyopenvdb on this machine, so this is a clean-room implementation of
the documented/on-disk OpenVDB layout (file version 224, 5-4-3 tree:
root -> 32^3 internal -> 16^3 internal -> 8^3 leaf), written from the
format description, not copied code.  Files it writes follow that layout
(magic, grid descriptors with real byte offsets, metadata, AffineMap
transform, topology pass then leaf-buffer pass) so OpenVDB-based tools
(Blender/Houdini) are expected to open them. Wave26 verified the
reverse direction against real third-party files (Houdini-written
OpenVDB sample models, Blosc + active-mask + half-float): magic,
fixed 36-byte UUID, transform-map layouts (scale maps store cached
inverses) and Blosc1 payloads are now read as OpenVDB writes them;
pre-wave26 ashen files (reversed magic, length-prefixed UUID) still
read via compat paths. Cross-tool open of ashen-written files in
Blender/Houdini is still NOT verified and is not claimed.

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

Blosc1 payloads are decompressed in-module (byte-shuffle, split
streams, LZ4/LZ4HC via python-lz4 or liblz4, Snappy via libsnappy,
zlib); Blosc bit-shuffle and blosclz/zstd codecs raise honestly.
Honest limits -- these raise :class:`UnsupportedVDBError`, never a
silent misread: point-data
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
from array import array
import uuid
import zlib
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "VDBGrid", "VDBError", "UnsupportedVDBError", "write_vdb", "read_vdb",
    "read_vdb_header", "grid_from_dense", "grid_from_volume",
    "COMPRESS_NONE", "COMPRESS_ZIP", "COMPRESS_ACTIVE_MASK",
    "COMPRESS_BLOSC", "FILE_VERSION",
    "grid_stats", "prune", "crop", "shift", "scale_values",
    "merge_grids", "csg", "dilate", "erode", "sample", "gradient",
    "make_sphere_sdf", "make_box_sdf", "make_density_sphere",
    "to_points", "grid_from_points", "write_vdb_sequence",
    "read_vdb_sequence", "vdb_info", "validate_vdb", "self_test",
    "grids_from_volume", "volume_from_grids", "save_volume_vdb",
    "load_volume_vdb", "external_lib_hint", "EXTERNAL_LIB_HINT",
]

MAGIC = b" BDV\x00\x00\x00\x00"          # 0x56444220 as i64 LE (verified vs real OpenVDB file wave26)
_LEGACY_MAGIC = b" VDB\x00\x00\x00\x00"  # pre-wave26 writer bug; read-only compat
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
_MAX_VOXELS = 8_000_000     # RAM guard (real fire.vdb density is 4.46M)


class VDBError(Exception):
    """Malformed / truncated .vdb data."""


EXTERNAL_LIB_HINT = (
    "external lib hint: install pyopenvdb (`pip install pyopenvdb`, "
    "or your distro/conda OpenVDB package) or open/re-export the file "
    "in Blender/Houdini (zip or no compression, Tree_*_5_4_3 grids); "
    "this module never fakes an unsupported grid")


def external_lib_hint(feature="this .vdb feature"):
    """Actionable hint for a feature needing a real OpenVDB library."""
    return f"{feature}: {EXTERNAL_LIB_HINT}"


class UnsupportedVDBError(VDBError):
    """A real .vdb feature this module does not implement (named).

    Every message carries the external-lib hint so an agent/user knows
    the real fix instead of retrying blindly."""

    def __init__(self, message="unsupported .vdb feature"):
        if "pyopenvdb" not in str(message):
            message = f"{message}; {EXTERNAL_LIB_HINT}"
        super().__init__(message)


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
            if not all(math.isfinite(v) for v in self.matrix):
                raise ValueError("matrix must be finite")
            m = self.matrix
            det = (m[0] * (m[5] * m[10] - m[6] * m[9])
                   - m[1] * (m[4] * m[10] - m[6] * m[8])
                   + m[2] * (m[4] * m[9] - m[5] * m[8]))
            if abs(det) < 1e-18:
                raise ValueError("transform matrix is singular (det~0)")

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

    def world_to_index(self, world):
        """Inverse of index_to_world (exact for affine transforms)."""
        m = self.transform_matrix()
        # Solve [i j k] @ A = world - t, A = rows m[0:3],m[4:7],m[8:11].
        a = ((m[0], m[1], m[2]), (m[4], m[5], m[6]), (m[8], m[9], m[10]))
        b = tuple(float(world[d]) - m[12 + d] for d in range(3))
        # Cramer's rule on A^T x = b  (x = index, row-vector convention).
        at = tuple(tuple(a[r][c] for r in range(3)) for c in range(3))
        det = (at[0][0] * (at[1][1] * at[2][2] - at[1][2] * at[2][1])
               - at[0][1] * (at[1][0] * at[2][2] - at[1][2] * at[2][0])
               + at[0][2] * (at[1][0] * at[2][1] - at[1][1] * at[2][0]))
        if abs(det) < 1e-18:
            raise ValueError("transform matrix is singular (det~0)")
        out = []
        for c in range(3):
            cols = [list(at[r]) for r in range(3)]
            for r in range(3):
                cols[r][c] = b[r]
            d = (cols[0][0] * (cols[1][1] * cols[2][2]
                               - cols[1][2] * cols[2][1])
                 - cols[0][1] * (cols[1][0] * cols[2][2]
                                 - cols[1][2] * cols[2][0])
                 + cols[0][2] * (cols[1][0] * cols[2][1]
                                 - cols[1][1] * cols[2][0]))
            out.append(d / det)
        return tuple(out)

    def with_transform(self, voxel_size=None, origin=None, matrix=None):
        """Copy with a new transform; voxels/values untouched."""
        return VDBGrid(
            self.name, dict(self.voxels), value_type=self.value_type,
            voxel_size=self.voxel_size if voxel_size is None else voxel_size,
            origin=self.origin if origin is None else origin,
            background=self.background, grid_class=self.grid_class,
            metadata=dict(self.metadata), matrix=matrix)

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
    meta = {"ember_resolution": tuple(int(r) for r in volume.resolution),
            "ember_size": tuple(float(s) for s in volume.size),
            "ember_origin": tuple(float(o) for o in volume.origin),
            "ember_ambient": float(volume.ambient),
            "ember_field": str(field)}
    return VDBGrid(name, voxels, voxel_size=cx, origin=volume.origin,
                   grid_class="fog volume", metadata=meta, matrix=matrix)


def grids_from_volume(volume, threshold=0.01):
    """[density, temperature] grids for a volumes.Volume (one file).

    Temperature is stored only where density exceeds ``threshold``
    (elsewhere it is ambient/background by definition), with
    background=ambient so a reader sees kelvin, not 0, in empty cells.
    Both grids share the exact same transform matrix."""
    density = grid_from_volume(volume, "density", threshold, "density")
    nx, ny, nz = volume.resolution
    temp_voxels = {}
    for k in range(nz):
        for j in range(ny):
            base = (k * ny + j) * nx
            for i in range(nx):
                if abs(volume.density[base + i]) > threshold:
                    temp_voxels[(i, j, k)] = float(
                        volume.temperature[base + i])
    temperature = VDBGrid(
        "temperature", temp_voxels, voxel_size=density.voxel_size,
        origin=density.origin, background=float(volume.ambient),
        grid_class="fog volume",
        metadata=dict(density.metadata, ember_field="temperature"),
        matrix=density.matrix)
    return [density, temperature]


def volume_from_grids(grids):
    """Rebuild a volumes.Volume from density (+temperature) grids.

    ``grids`` is a {name: VDBGrid} dict (as read_vdb returns) or a
    list.  Resolution/size/origin come from ember_* metadata when
    present, else from the density bbox + transform.  Missing
    temperature grid -> ambient everywhere (stated, not invented
    heat); missing density grid raises."""
    if isinstance(grids, dict):
        by_name = dict(grids)
    else:
        by_name = {g.name: g for g in grids}
    if "density" not in by_name:
        raise VDBError(
            f"no 'density' grid in {sorted(by_name)}; cannot rebuild "
            f"a volume; {EXTERNAL_LIB_HINT}")
    density = by_name["density"]
    temperature = by_name.get("temperature")
    meta = density.metadata or {}
    res = meta.get("ember_resolution")
    if res is None:
        box = density.bbox()
        if box is None:
            raise VDBError("density grid is empty and carries no "
                           "ember_resolution metadata")
        lo, hi = box
        if any(lo[a] != 0 for a in range(3)):
            raise VDBError(
                f"density bbox starts at {lo}, not (0,0,0), and no "
                "ember_resolution metadata; crop/shift first")
        res = tuple(hi[a] + 1 for a in range(3))
    res = tuple(int(r) for r in res)
    m = density.transform_matrix()
    cell = tuple(math.sqrt(m[a * 4] ** 2 + m[a * 4 + 1] ** 2
                           + m[a * 4 + 2] ** 2) for a in range(3))
    size = meta.get("ember_size") or tuple(res[a] * cell[a]
                                           for a in range(3))
    origin = meta.get("ember_origin") or tuple(
        m[12 + a] - cell[a] / 2 for a in range(3))
    ambient = float(meta.get("ember_ambient", 293.15))
    from volumes import Volume  # lazy: volumes does not import vdb_io
    vol = Volume(size=tuple(float(s) for s in size), resolution=res,
                 origin=tuple(float(o) for o in origin), ambient=ambient)
    for (i, j, k), v in density.voxels.items():
        if 0 <= i < res[0] and 0 <= j < res[1] and 0 <= k < res[2]:
            vol.density[vol.index(i, j, k)] = float(v)
    if temperature is not None:
        for (i, j, k), v in temperature.voxels.items():
            if 0 <= i < res[0] and 0 <= j < res[1] and 0 <= k < res[2]:
                vol.temperature[vol.index(i, j, k)] = float(v)
    return vol


def save_volume_vdb(path, volume, compression="zip+active_mask",
                    threshold=0.01):
    """Write density+temperature of a Volume to one .vdb; returns path."""
    return write_vdb(path, grids_from_volume(volume, threshold),
                     compression=compression)


def load_volume_vdb(path):
    """Read a .vdb written by save_volume_vdb (or any density[/temperature]
    file) back into a volumes.Volume."""
    return volume_from_grids(read_vdb(path))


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


def _lz4_block_decompress(data, size):
    try:
        import lz4.block
        out = lz4.block.decompress(data, uncompressed_size=size)
        if len(out) != size:
            raise VDBError(f"LZ4 block gave {len(out)}, expected {size}")
        return out
    except ImportError:
        pass
    import ctypes
    for name in ("liblz4.so.1", "liblz4.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise UnsupportedVDBError(
            "Blosc/LZ4 .vdb needs python-lz4 or liblz4 (neither found)")
    out = ctypes.create_string_buffer(size)
    n = lib.LZ4_decompress_safe(data, out, len(data), size)
    if n != size:
        raise VDBError(f"LZ4 block decompressed to {n}, expected {size}")
    return out.raw


def _snappy_decompress(data, size):
    import ctypes
    for name in ("libsnappy.so.1", "libsnappy.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise UnsupportedVDBError(
            "Blosc/Snappy .vdb needs libsnappy (not found)")
    out = ctypes.create_string_buffer(size)
    out_len = ctypes.c_size_t(size)
    rc = lib.snappy_raw_uncompress(data, len(data), out,
                                   ctypes.byref(out_len))
    if rc != 0 or out_len.value != size:
        raise VDBError("Snappy block decompression failed")
    return out.raw


def _blosc_decompress(data, expected):
    """Blosc1 chunk -> raw bytes (wave26, for real external .vdb).

    Header: version, versionlz, flags, typesize, nbytes, blocksize,
    cbytes. Flags: 0x1 byte-shuffle, 0x2 memcpyed (stored raw),
    0x4 bit-shuffle, 0x10 dont-split, codec = flags>>5
    (0 blosclz, 1 lz4, 2 snappy, 3 zlib, 4 zstd, 5 lz4hc).
    Non-memcpyed: int32 bstarts[nblocks], then per block one stream
    (dont-split) or typesize streams, each int32 csize + codec data;
    shuffle is undone per block. Bit-shuffle / blosclz / zstd raise
    UnsupportedVDBError honestly rather than misreading."""
    if len(data) < 16:
        raise VDBError("truncated Blosc chunk")
    _ver, _verlz, flags, typesize = data[0], data[1], data[2], data[3]
    nbytes, blocksize, cbytes = struct.unpack_from("<iii", data, 4)
    if nbytes != expected:
        raise VDBError(f"Blosc nbytes {nbytes} != expected {expected}")
    if cbytes != len(data):
        raise VDBError(f"Blosc cbytes {cbytes} != payload {len(data)}")
    if flags & 0x2:  # memcpyed: raw bytes follow the header
        return data[16:16 + nbytes]
    if flags & 0x4:
        raise UnsupportedVDBError("Blosc bit-shuffle .vdb not supported")
    codec = (flags >> 5) & 0x7
    if blocksize <= 0:
        raise VDBError(f"bad Blosc blocksize {blocksize}")
    nblocks = (nbytes + blocksize - 1) // blocksize
    if len(data) < 16 + 4 * nblocks:
        raise VDBError("truncated Blosc bstarts")
    bstarts = struct.unpack_from(f"<{nblocks}i", data, 16)
    out = bytearray()
    for b in range(nblocks):
        blen = min(blocksize, nbytes - b * blocksize)
        pos = bstarts[b]
        # Blosc does not split a trailing block <= typesize (wave26:
        # 998-byte chunk = 996 split + 2 raw single-stream).
        streams = 1 if (flags & 0x10 or blen <= typesize) \
            else max(1, typesize)
        block = bytearray()
        for _ in range(streams):
            if pos + 4 > len(data):
                raise VDBError("truncated Blosc stream size")
            csize = struct.unpack_from("<i", data, pos)[0]
            pos += 4
            chunk = data[pos:pos + csize]
            if len(chunk) != csize or csize < 0:
                raise VDBError("truncated Blosc stream")
            pos += csize
            # Stream uncompressed size: whole block, or one byte plane.
            if streams == 1:
                usize = blen
            else:
                usize = blen // typesize + (1 if len(block) < blen % typesize
                                            else 0)
            if csize == usize and codec == 0:
                block += chunk
            elif codec in (1, 5):  # lz4 / lz4hc (same block format)
                # A stored-raw stream has csize == usize and is not
                # valid LZ4 in general; Blosc marks those by csize
                # covering the raw bytes only when incompressible --
                # try LZ4 first, fall back to raw on exact size.
                try:
                    block += _lz4_block_decompress(chunk, usize)
                except Exception:
                    if csize == usize:
                        block += chunk
                    else:
                        raise
            elif codec == 2:
                block += _snappy_decompress(chunk, usize)
            elif codec == 3:
                block += zlib.decompress(chunk)
            else:
                raise UnsupportedVDBError(
                    f"Blosc codec {codec} .vdb not supported "
                    "(blosclz/zstd need a real Blosc library)")
        if len(block) != blen:
            raise VDBError(f"Blosc block {b}: {len(block)} != {blen}")
        if flags & 0x1 and typesize > 1:  # undo byte shuffle
            nfull = blen // typesize
            un = bytearray(blen)
            for j in range(typesize):
                plane = block[j * nfull:(j + 1) * nfull]
                un[j:nfull * typesize:typesize] = plane
            un[nfull * typesize:] = block[nfull * typesize:]
            block = un
        out += block
    if len(out) != nbytes:
        raise VDBError(f"Blosc decompressed {len(out)} != {nbytes}")
    return bytes(out)


def _read_payload(r, nbytes, compression, what="value buffer",
                  empty_written=True):
    if compression & COMPRESS_BLOSC:
        if nbytes == 0 and not empty_written:
            # Half-float buffers: OpenVDB HalfWriter returns early on
            # count<1, writing no size prefix (verified smoke.vdb).
            # Full-precision buffers DO write size+16B empty Blosc
            # chunk (verified smoke2.vdb/fire.vdb wave26) -- reading
            # nothing there desyncs every following node.
            return b""
        size = r.unpack("q")[0]
        if size < 0:
            if -size != nbytes:
                raise VDBError(f"{what}: raw size {-size} != {nbytes}")
            return r.take(nbytes, what)
        if size > 512_000_000:
            raise VDBError(f"{what}: implausible blosc size {size}")
        return _blosc_decompress(r.take(size, what), nbytes)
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
                         compression,
                         empty_written=not (half
                                            and value_type in _HALFABLE))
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
    w.raw(str(uuid.uuid4()).encode())  # fixed 36-byte UUID (real OpenVDB layout, wave26)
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
def _read_transform(r, kind=None):
    """Return 4x4 row-major matrix (row-vector convention).

    Layouts are the real OpenVDB serialisations (verified wave26 vs a
    Houdini-written file + OpenVDB Maps.h): scale maps also store
    voxelSize/inverse/inverse-squared/inverse-twice caches (15 doubles
    ScaleMap, 18 ScaleTranslateMap: translation first), UnitaryMap
    stores a full AffineMap matrix, compound maps ("A:B") store the
    acceleration AffineMap then each sub-map. Pre-wave26 code read
    only scale+translation and desynced on real files."""
    if kind is None:
        kind = r.string()

    def mat(scale=(1, 1, 1), trans=(0, 0, 0), linear=None):
        if linear is None:
            linear = (scale[0], 0, 0, 0, scale[1], 0, 0, 0, scale[2])
        return (linear[0], linear[1], linear[2], 0,
                linear[3], linear[4], linear[5], 0,
                linear[6], linear[7], linear[8], 0,
                trans[0], trans[1], trans[2], 1.0)

    def vec3():
        return tuple(r.f64() for _ in range(3))

    if ":" in kind:  # CompoundMap: affine cache, then sub-maps
        matrix = tuple(r.f64() for _ in range(16))
        for sub in kind.split(":"):
            _read_transform(r, sub)
        return matrix
    if kind in ("AffineMap", "UnitaryMap"):
        return tuple(r.f64() for _ in range(16))
    if kind in ("UniformScaleMap", "ScaleMap"):
        scale = vec3()
        for _ in range(4):
            vec3()  # voxelSize, invScale, invScaleSqr, invTwiceScale
        return mat(scale=scale)
    if kind == "TranslationMap":
        return mat(trans=vec3())
    if kind in ("ScaleTranslateMap", "UniformScaleTranslateMap"):
        trans, scale = vec3(), vec3()
        for _ in range(4):
            vec3()  # voxelSize, invScale, invScaleSqr, invTwiceScale
        return mat(scale=scale, trans=trans)
    raise UnsupportedVDBError(
        f"transform map {kind!r} not supported (frustum maps "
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
                # array('H'), not list of ints: topology pass holds
                # every leaf's bits while the voxel dict grows in the
                # buffer pass (wave26 RSS: ~150 MB saved on fire.vdb).
                leaves.append((origin, array("H", leaf_bits)))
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
    if magic not in (MAGIC, _LEGACY_MAGIC):
        raise VDBError(f"not a .vdb file (magic {magic!r})")
    version = r.u32()
    if not 220 <= version <= 225:
        raise UnsupportedVDBError(
            f"file version {version} outside supported 220-225")
    library = (r.u32(), r.u32())
    has_offsets = r.u8()
    # Real OpenVDB: fixed 36-byte UUID, no length prefix (verified vs
    # Houdini-written smoke.vdb, wave26). Pre-wave26 ashen files used a
    # length-prefixed string; accept both, distinguished by UUID shape.
    peek = r.data[r.pos:r.pos + 36]
    if len(peek) == 36 and peek[8:9] == b"-" and peek[13:14] == b"-" \
            and peek[18:19] == b"-" and peek[23:24] == b"-":
        file_uuid = r.take(36, "uuid").decode("utf-8", "replace")
    else:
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


def read_vdb(path, only=None):
    """Read grids -> {name: VDBGrid}.  See module docstring for
    the supported subset; unsupported features raise, naming them.

    ``only`` (iterable of grid names) reads just those grids, skipping
    the others via descriptor byte offsets -- for multi-grid external
    files (fire.vdb density+temperature = 8.6M voxels) this keeps peak
    RAM at one sparse dict instead of all of them (wave26)."""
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
        if only is not None and name not in only:
            if not (r.pos < _end <= len(data)):
                raise UnsupportedVDBError(
                    f"selective read of {sorted(only)} needs grid "
                    f"offsets; {name!r} end {_end} unusable")
            r.pos = _end
            continue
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
        # Trusted construction: _read_tree already produced int-coord
        # keys and coerced values; VDBGrid.__post_init__ would copy
        # the whole sparse dict (doubling peak RAM on external files).
        grid = object.__new__(VDBGrid)
        grid.name = name
        grid.voxels = voxels
        grid.value_type = value_type
        grid.voxel_size = voxel_size
        grid.origin = (matrix[12], matrix[13], matrix[14])
        grid.background = _coerce(background, value_type, "background")
        grid.grid_class = grid_class
        grid.metadata = {
            k: (f"<{len(v)}-byte blob omitted>" if isinstance(v, bytes)
                and len(v) > 1_000_000 else v)
            for k, v in meta.items() if k not in ("class", "name")}
        grid.matrix = tuple(float(v) for v in matrix)
        grids[name] = grid
    return grids


# ======================================================================
# Breadth wave: grid operations, analytic SDFs, sequences, inspection.
# All pure-Python on the sparse voxel dict; no new file-format claims.
# ======================================================================
def _clone(grid, voxels, name=None, value_type=None, grid_class=None,
           background=None):
    return VDBGrid(name or grid.name, voxels,
                   value_type=value_type or grid.value_type,
                   voxel_size=grid.voxel_size, origin=grid.origin,
                   background=grid.background if background is None
                   else background,
                   grid_class=grid_class or grid.grid_class,
                   metadata=dict(grid.metadata), matrix=grid.matrix)


def grid_stats(grid: VDBGrid) -> dict:
    """Active count, bbox (index + world), min/max/mean of values
    (per-component for vec grids)."""
    box = grid.bbox()
    out = {"name": grid.name, "value_type": grid.value_type,
           "grid_class": grid.grid_class, "active": len(grid.voxels),
           "bbox": box, "voxel_size": grid.voxel_size,
           "origin": grid.origin, "background": grid.background}
    if box:
        out["world_bbox"] = (grid.index_to_world(box[0]),
                             grid.index_to_world(box[1]))
    if grid.voxels:
        if _is_vec(grid.value_type):
            comps = list(zip(*grid.voxels.values()))
            out["min"] = tuple(min(c) for c in comps)
            out["max"] = tuple(max(c) for c in comps)
            out["mean"] = tuple(sum(c) / len(c) for c in comps)
        else:
            vals = list(grid.voxels.values())
            out["min"], out["max"] = min(vals), max(vals)
            out["mean"] = sum(vals) / len(vals)
    return out


def prune(grid: VDBGrid, threshold: float = 0.0) -> VDBGrid:
    """Drop active voxels whose magnitude is <= threshold (or equal to
    the background when threshold is None-ish 0 and background != 0:
    background-valued voxels carry no information)."""
    keep = {}
    for coord, value in grid.voxels.items():
        mag = math.sqrt(sum(c * c for c in value)) \
            if isinstance(value, tuple) else abs(value)
        if mag > threshold and value != grid.background:
            keep[coord] = value
    return _clone(grid, keep)


def crop(grid: VDBGrid, lo, hi) -> VDBGrid:
    """Keep voxels inside inclusive index bbox [lo, hi]."""
    lo = tuple(int(c) for c in lo)
    hi = tuple(int(c) for c in hi)
    return _clone(grid, {c: v for c, v in grid.voxels.items()
                         if all(lo[a] <= c[a] <= hi[a]
                                for a in range(3))})


def shift(grid: VDBGrid, delta) -> VDBGrid:
    """Translate voxel indices by an integer delta (world moves too,
    origin unchanged -- this is an index-space move)."""
    d = tuple(int(c) for c in delta)
    return _clone(grid, {(c[0] + d[0], c[1] + d[1], c[2] + d[2]): v
                         for c, v in grid.voxels.items()})


def scale_values(grid: VDBGrid, factor: float) -> VDBGrid:
    if _is_vec(grid.value_type):
        voxels = {c: tuple(x * factor for x in v)
                  for c, v in grid.voxels.items()}
    else:
        voxels = {c: v * factor for c, v in grid.voxels.items()}
    bg = grid.background
    bg = tuple(x * factor for x in bg) if isinstance(bg, tuple) \
        else bg * factor
    return _clone(grid, voxels, background=bg)


def merge_grids(a: VDBGrid, b: VDBGrid, mode: str = "add") -> VDBGrid:
    """Combine two same-type grids voxelwise: add / max / min /
    replace (b wins). Missing voxels read as background."""
    if a.value_type != b.value_type:
        raise ValueError(f"cannot merge {a.value_type} with "
                         f"{b.value_type}")
    if mode not in ("add", "max", "min", "replace"):
        raise ValueError(f"mode must be add/max/min/replace, got {mode!r}")
    out = {}
    for coord in set(a.voxels) | set(b.voxels):
        va = a.voxels.get(coord, a.background)
        vb = b.voxels.get(coord, b.background)
        if mode == "replace":
            out[coord] = vb if coord in b.voxels else va
        elif isinstance(va, tuple):
            if mode == "add":
                out[coord] = tuple(x + y for x, y in zip(va, vb))
            elif mode == "max":
                out[coord] = va if sum(x * x for x in va) >= \
                    sum(y * y for y in vb) else vb
            else:
                out[coord] = va if sum(x * x for x in va) <= \
                    sum(y * y for y in vb) else vb
        elif mode == "add":
            out[coord] = va + vb
        elif mode == "max":
            out[coord] = max(va, vb)
        else:
            out[coord] = min(va, vb)
    return _clone(a, out)


def csg(a: VDBGrid, b: VDBGrid, op: str = "union") -> VDBGrid:
    """Level-set CSG on scalar SDF grids: union=min, intersection=max,
    difference=max(a, -b). Voxels missing from one side read as that
    grid's background (for SDFs, set background to +bandwidth)."""
    if _is_vec(a.value_type) or _is_vec(b.value_type):
        raise ValueError("CSG needs scalar SDF grids")
    if op not in ("union", "intersection", "difference"):
        raise ValueError(f"op must be union/intersection/difference, "
                         f"got {op!r}")
    out = {}
    for coord in set(a.voxels) | set(b.voxels):
        va = a.voxels.get(coord, a.background)
        vb = b.voxels.get(coord, b.background)
        out[coord] = {"union": min(va, vb),
                      "intersection": max(va, vb),
                      "difference": max(va, -vb)}[op]
    return _clone(a, out, grid_class="level set")


def dilate(grid: VDBGrid, iterations: int = 1) -> VDBGrid:
    """Grow the active set by 6-neighbour steps; new voxels take the
    nearest existing value (max-magnitude neighbour)."""
    voxels = dict(grid.voxels)
    for _ in range(int(iterations)):
        added = {}
        for (i, j, k), value in voxels.items():
            for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                      (0, 0, 1), (0, 0, -1)):
                coord = (i + d[0], j + d[1], k + d[2])
                if coord not in voxels and coord not in added:
                    added[coord] = value
        voxels.update(added)
    return _clone(grid, voxels)


def erode(grid: VDBGrid, iterations: int = 1) -> VDBGrid:
    """Shrink the active set: drop voxels with any inactive
    6-neighbour, per iteration."""
    voxels = dict(grid.voxels)
    for _ in range(int(iterations)):
        voxels = {c: v for c, v in voxels.items()
                  if all((c[0] + d[0], c[1] + d[1], c[2] + d[2]) in voxels
                         for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                   (0, -1, 0), (0, 0, 1), (0, 0, -1)))}
    return _clone(grid, voxels)


def sample(grid: VDBGrid, index_coord) -> object:
    """Trilinear sample at fractional index coordinates; inactive
    corners read as background. Vec grids interpolate per component."""
    base = [math.floor(c) for c in index_coord]
    frac = [index_coord[a] - base[a] for a in range(3)]
    total = None
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((frac[0] if dx else 1 - frac[0])
                     * (frac[1] if dy else 1 - frac[1])
                     * (frac[2] if dz else 1 - frac[2]))
                if w == 0:
                    continue
                value = grid.voxels.get(
                    (base[0] + dx, base[1] + dy, base[2] + dz),
                    grid.background)
                if isinstance(value, tuple):
                    total = tuple(w * c for c in value) if total is None \
                        else tuple(t + w * c
                                   for t, c in zip(total, value))
                else:
                    total = w * value if total is None else total + w * value
    return grid.background if total is None else total


def gradient(grid: VDBGrid) -> VDBGrid:
    """Central-difference gradient of a scalar grid -> vec3s grid, in
    world units (divided by voxel_size)."""
    if _is_vec(grid.value_type):
        raise ValueError("gradient needs a scalar grid")
    h = grid.voxel_size
    out = {}
    for i, j, k in grid.voxels:
        grad = []
        for axis, d in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            plus = grid.voxels.get((i + d[0], j + d[1], k + d[2]),
                                   grid.background)
            minus = grid.voxels.get((i - d[0], j - d[1], k - d[2]),
                                    grid.background)
            grad.append((plus - minus) / (2 * h))
        out[(i, j, k)] = tuple(grad)
    return _clone(grid, out, name=grid.name + "_gradient",
                  value_type="vec3s", grid_class="unknown",
                  background=(0.0, 0.0, 0.0))


def make_sphere_sdf(radius: float = 1.0, center=(0.0, 0.0, 0.0),
                    voxel_size: float = 0.1, bandwidth: float | None = None,
                    name: str = "surface") -> VDBGrid:
    """Analytic sphere level set (negative inside, background
    +bandwidth -- the OpenVDB level-set convention)."""
    bw = bandwidth if bandwidth is not None else 3 * voxel_size
    c = tuple(float(x) for x in center)
    return _sdf_box(name, c, radius + bw, voxel_size, bw,
                    lambda w: math.sqrt(sum((w[a] - c[a]) ** 2
                                            for a in range(3))) - radius)


def _sdf_box(name, center, half_extent, voxel_size, bandwidth, sdf):
    lo = [math.floor((center[a] - half_extent) / voxel_size)
          for a in range(3)]
    hi = [math.ceil((center[a] + half_extent) / voxel_size)
          for a in range(3)]
    voxels = {}
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            for k in range(lo[2], hi[2] + 1):
                d = sdf((i * voxel_size, j * voxel_size, k * voxel_size))
                if abs(d) <= bandwidth:
                    voxels[(i, j, k)] = d
    return VDBGrid(name, voxels, voxel_size=voxel_size,
                   background=bandwidth, grid_class="level set")


def make_box_sdf(half_extents=(0.5, 0.5, 0.5), center=(0.0, 0.0, 0.0),
                 voxel_size: float = 0.1, bandwidth: float | None = None,
                 name: str = "surface") -> VDBGrid:
    """Analytic axis-aligned box level set (negative inside)."""
    bw = bandwidth if bandwidth is not None else 3 * voxel_size
    c = tuple(float(x) for x in center)
    h = tuple(float(x) for x in half_extents)

    def sdf(w):
        q = [abs(w[a] - c[a]) - h[a] for a in range(3)]
        outside = math.sqrt(sum(max(x, 0.0) ** 2 for x in q))
        inside = min(max(q), 0.0)
        return outside + inside
    return _sdf_box(name, c, max(h) + bw, voxel_size, bw, sdf)


def make_density_sphere(radius: float = 1.0, center=(0.0, 0.0, 0.0),
                        voxel_size: float = 0.1, density: float = 1.0,
                        falloff: float = 0.2,
                        name: str = "density") -> VDBGrid:
    """Fog-volume sphere: full density inside, smoothstep falloff
    across ``falloff`` world units at the rim."""
    c = tuple(float(x) for x in center)
    reach = radius + falloff
    lo = [math.floor((c[a] - reach) / voxel_size) for a in range(3)]
    hi = [math.ceil((c[a] + reach) / voxel_size) for a in range(3)]
    voxels = {}
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            for k in range(lo[2], hi[2] + 1):
                w = (i * voxel_size, j * voxel_size, k * voxel_size)
                d = math.sqrt(sum((w[a] - c[a]) ** 2 for a in range(3)))
                if d >= reach:
                    continue
                t = 1.0 if d <= radius else 1.0 - (d - radius) / falloff
                voxels[(i, j, k)] = density * t * t * (3 - 2 * t)
    return VDBGrid(name, voxels, voxel_size=voxel_size,
                   grid_class="fog volume")


def to_points(grid: VDBGrid):
    """[(world_xyz, value), ...] for active voxels, sorted by index."""
    return [(grid.index_to_world(coord), grid.voxels[coord])
            for coord in sorted(grid.voxels)]


def grid_from_points(points, name="density", voxel_size=1.0,
                     origin=(0.0, 0.0, 0.0), value_type="float",
                     grid_class="fog volume"):
    """Snap world points [(xyz, value), ...] (or bare xyz = value 1)
    to voxel indices; collisions keep the max-magnitude value."""
    voxels = {}
    for item in points:
        if len(item) == 2 and isinstance(item[0], (tuple, list)):
            xyz, value = item
        else:
            xyz, value = item, 1.0
        coord = tuple(round((float(xyz[a]) - origin[a]) / voxel_size)
                      for a in range(3))
        value = _coerce(value, value_type)
        old = voxels.get(coord)
        if old is None or abs(value if not isinstance(value, tuple)
                               else math.sqrt(sum(c * c for c in value))) \
                >= abs(old if not isinstance(old, tuple)
                       else math.sqrt(sum(c * c for c in old))):
            voxels[coord] = value
    return VDBGrid(name, voxels, value_type=value_type,
                   voxel_size=voxel_size, origin=origin,
                   grid_class=grid_class)


def _sequence_path(pattern, frame):
    if "#" in pattern:
        hashes = len(pattern) - len(pattern.replace("#", ""))
        return pattern.replace("#" * hashes, str(frame).zfill(hashes))
    if "{frame" in pattern:
        return pattern.format(frame=frame)
    raise ValueError("sequence pattern needs #### or {frame}, "
                     f"got {pattern!r}")


def write_vdb_sequence(pattern, frames, **write_kw):
    """Write {frame: [grids]} or [(frame, [grids]), ...] to a #### /
    {frame} pattern. Returns the list of paths written."""
    items = frames.items() if isinstance(frames, dict) else frames
    written = []
    for frame, grids in items:
        path = _sequence_path(str(pattern), int(frame))
        write_vdb(path, grids, **write_kw)
        written.append(path)
    return written


def read_vdb_sequence(pattern, frames):
    """{frame: {name: VDBGrid}} for the given frame numbers."""
    return {int(f): read_vdb(_sequence_path(str(pattern), int(f)))
            for f in frames}


def vdb_info(path) -> dict:
    """Header + per-grid stats in one call (reads voxel data)."""
    header = read_vdb_header(path)
    grids = read_vdb(path)
    return {"path": str(path), "file_version": header["file_version"],
            "file_size": header["file_size"],
            "grids": {name: grid_stats(g) for name, g in grids.items()}}


def validate_vdb(path) -> dict:
    """Structural check: header parses, grids read, stats sane.
    Returns {ok, issues, grids:[names]} instead of raising."""
    issues = []
    try:
        header = read_vdb_header(path)
    except Exception as e:
        return {"ok": False, "issues": [f"{type(e).__name__}: {e}"],
                "grids": []}
    try:
        grids = read_vdb(path)
    except Exception as e:
        return {"ok": False, "issues": [f"{type(e).__name__}: {e}"],
                "grids": [g["name"] for g in header["grids"]]}
    if len(grids) != header["grid_count"]:
        issues.append(f"header says {header['grid_count']} grids, "
                      f"read {len(grids)}")
    for name, grid in grids.items():
        if grid.voxel_size <= 0:
            issues.append(f"grid {name}: voxel_size {grid.voxel_size}")
    return {"ok": not issues, "issues": issues,
            "grids": sorted(grids),
            "active": {n: len(g.voxels) for n, g in grids.items()}}


def self_test() -> dict:
    """Proof: SDF makers, CSG, ops, sampling, gradient, points,
    sequence IO and validate/info on a real written file."""
    import tempfile
    sphere = make_sphere_sdf(1.0, voxel_size=0.1)
    box = make_box_sdf((0.6, 0.6, 0.6), voxel_size=0.1)
    assert sphere.grid_class == "level set" and len(sphere.voxels) > 100
    # narrow band: centre is inactive (background), just inside the
    # surface is negative, on the surface is ~0
    assert sample(sphere, (0, 0, 0)) == sphere.background
    assert sample(sphere, (9, 0, 0)) < 0
    assert abs(sample(sphere, (10, 0, 0))) < 0.05
    union = csg(sphere, box, "union")
    inter = csg(sphere, box, "intersection")
    assert len(union.voxels) >= len(inter.voxels) > 0
    # same active coords, different values: union takes the nearer
    # surface, intersection the farther
    assert union.voxels[(10, 0, 0)] < inter.voxels[(10, 0, 0)]
    fog = make_density_sphere(0.5, voxel_size=0.1)
    assert fog.grid_class == "fog volume"
    assert grid_stats(fog)["max"] <= 1.0
    assert len(prune(fog, 0.5).voxels) < len(fog.voxels)
    assert len(crop(fog, (-2, -2, -2), (2, 2, 2)).voxels) <= \
        len(fog.voxels)
    assert shift(fog, (10, 0, 0)).bbox()[0][0] == fog.bbox()[0][0] + 10
    assert abs(grid_stats(scale_values(fog, 2.0))["max"]
               - 2 * grid_stats(fog)["max"]) < 1e-9
    merged = merge_grids(fog, fog, "add")
    assert abs(grid_stats(merged)["max"]
               - 2 * grid_stats(fog)["max"]) < 1e-9
    assert len(dilate(fog).voxels) > len(fog.voxels) > \
        len(erode(fog).voxels)
    grad = gradient(sphere)
    assert grad.value_type == "vec3s" and len(grad.voxels) == \
        len(sphere.voxels)
    pts = to_points(fog)
    back = grid_from_points(pts, voxel_size=fog.voxel_size)
    assert set(back.voxels) == set(fog.voxels)
    with tempfile.TemporaryDirectory() as tmp:
        pattern = str(Path(tmp) / "smoke.####.vdb")
        written = write_vdb_sequence(
            pattern, {1: [fog], 2: [scale_values(fog, 0.5)]})
        assert len(written) == 2 and all(Path(p).is_file()
                                         for p in written)
        seq = read_vdb_sequence(pattern, [1, 2])
        assert set(seq[1]["density"].voxels) == set(fog.voxels)
        info = vdb_info(written[0])
        assert info["grids"]["density"]["active"] == len(fog.voxels)
        verdict = validate_vdb(written[0])
        assert verdict["ok"], verdict
        bad = Path(tmp) / "bad.vdb"
        bad.write_bytes(b"not a vdb")
        assert validate_vdb(bad)["ok"] is False
    return {"ok": True, "sphere_voxels": len(sphere.voxels),
            "box_voxels": len(box.voxels), "fog_voxels": len(fog.voxels),
            "union_voxels": len(union.voxels),
            "intersection_voxels": len(inter.voxels)}
