"""Wave21 PyO3 bridge: more Rust hot paths behind the unchanged API.

Wave16 wired binary STL; scatter/instancing pack36 and core vertex
packing were already Rust. The remaining pure-Python loops on large
models were OBJ / PLY (ascii+binary) / OFF / ascii-STL load+save,
``Model.computed_normals``, ``Model.to_ashen_mesh`` expanded-triangle
packing, and ``instancing._morton_order``. This wires all of them to
the ``wave21_rust_hot/`` crate; signatures, Model shapes and output
bytes are identical, only the loop moves. (Instancing frustum masks
are wired in instancing.py to the existing rust_scatter kernel.)

Build once::

    cd wave21_rust_hot && ./build.sh   # cargo + copy .so beside here

Fallback: unbuilt / wrong platform / ``ASHEN_WAVE21_RUST=0`` ->
``available()`` is False and the Python loops run unchanged. Any
input the Rust kernel does not handle exactly raises there and the
caller falls back to Python, reproducing its result/exception.
``status()`` reports per-kernel call counts so tests can prove the
wiring engages instead of silently falling back.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

__all__ = ["available", "status", "MIN_BYTES", "MIN_FACES", "MIN_MORTON",
           "parse_obj", "pack_obj", "parse_ply", "pack_ply",
           "parse_off", "pack_off", "parse_ascii_stl", "pack_ascii_stl",
           "computed_normals", "pack_expanded", "morton_order",
           "fmt_g9_list"]

# Below these sizes the Python loop is already ~ms and the bridge
# conversion is not worth it; callers check the thresholds.
MIN_BYTES = 32768    # parse_obj/ply/off/ascii_stl input size
MIN_FACES = 1024     # pack_*/computed_normals/pack_expanded
MIN_MORTON = 8192    # instancing._morton_order centres

_EXT = None
_EXT_PATH = None
_TRIED = False
_CALLS = {}


def _disabled() -> bool:
    return os.environ.get("ASHEN_WAVE21_RUST", "1").lower() in (
        "0", "off", "no", "false")


def _candidates():
    env = os.environ.get("ASHEN_WAVE21_RUST_LIB")
    if env:
        yield Path(env)
        return
    here = Path(__file__).resolve().parent
    for name in ("_wave21_rust_hot.abi3.so", "_wave21_rust_hot.so",
                 "_wave21_rust_hot.pyd"):
        yield here / name
    for name in ("lib_wave21_rust_hot.so", "lib_wave21_rust_hot.dylib",
                 "_wave21_rust_hot.dll"):
        yield here / "wave21_rust_hot" / "target" / "release" / name


def _load():
    global _EXT, _EXT_PATH, _TRIED
    if _TRIED:
        return _EXT
    _TRIED = True
    if _disabled():
        return None
    for path in _candidates():
        if not path.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location(
                "_wave21_rust_hot", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if mod.version() != 1:
                continue
        except Exception:
            continue
        _EXT, _EXT_PATH = mod, str(path)
        return mod
    return None


def available() -> bool:
    """True when the wave21 Rust kernels are loaded."""
    return _load() is not None


def status() -> dict:
    ext = _load()
    return {"available": ext is not None, "path": _EXT_PATH,
            "version": ext.version() if ext else None,
            "disabled_by_env": _disabled(),
            "min_bytes": MIN_BYTES, "min_faces": MIN_FACES,
            "min_morton": MIN_MORTON, "calls": dict(_CALLS)}


def _ext():
    ext = _load()
    if ext is None:
        raise RuntimeError(
            "wave21_rust_hot not built: cd wave21_rust_hot && "
            "./build.sh (or unset ASHEN_WAVE21_RUST=0)")
    return ext


def _call(name, *args):
    out = getattr(_ext(), name)(*args)
    _CALLS[name] = _CALLS.get(name, 0) + 1
    return out


def parse_obj(data: bytes):
    return _call("parse_obj", data)


def pack_obj(vertices, normals, uvs, colors, faces, face_mats, mat_names):
    return _call("pack_obj", vertices, normals, uvs, colors, faces,
                 face_mats, mat_names)


def parse_ply(data: bytes):
    return _call("parse_ply", data)


def pack_ply(vertices, normals, uvs, faces, binary):
    return _call("pack_ply", vertices, normals, uvs, faces, binary)


def parse_off(data: bytes):
    return _call("parse_off", data)


def pack_off(vertices, normals, uvs, faces, kind):
    return _call("pack_off", vertices, normals, uvs, faces, kind)


def parse_ascii_stl(data: bytes):
    return _call("parse_ascii_stl", data)


# CPython 3.12+ sum() is Neumaier-compensated; kernels mirror it.
_COMPENSATED_SUM = sys.version_info >= (3, 12)


def pack_ascii_stl(vertices, faces, name):
    return _call("pack_ascii_stl", vertices, faces, name,
                 _COMPENSATED_SUM)


def computed_normals(vertices, faces):
    return _call("computed_normals", vertices, faces, _COMPENSATED_SUM)


def pack_expanded(vertices, normals, uvs, faces):
    return _call("pack_expanded", vertices, normals, uvs, faces)


def morton_order(centres_f64_bytes: bytes) -> bytes:
    return _call("morton_order", centres_f64_bytes)


def fmt_g9_list(xs):
    return _call("fmt_g9_list", xs)
