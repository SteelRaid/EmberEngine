"""Wave16 PyO3 bridge: binary STL load/save for ``formats.py``.

The one formats/instancing/scatter hot path that was not Rust-wired:
scatter (``rust_scatter``) and instancing pack36 already run in Rust,
but ``formats.load_model``/``save_model`` for binary STL were pure
Python ``struct`` loops. This wires them to a PyO3 extension
(``wave16_rust_formats/`` crate) behind the *unchanged* easy API:
``load_model("x.stl")`` / ``save_model(model, "x.stl")`` signatures,
Model shapes and output bytes are identical; only the loop moves.

PyO3, not ctypes: Model stores lists of tuples, and converting those
to/from numpy buffers for a ctypes kernel costs more than the kernel
saves (see the crate README for the measured numbers). PyO3 reads and
builds the Python lists directly in Rust.

Build once::

    cd wave16_rust_formats && ./build.sh   # cargo + copy .so beside here

Fallback: unbuilt / wrong platform / ``ASHEN_WAVE16_RUST=0`` ->
``available()`` is False and formats.py keeps its Python loops.
``ASHEN_WAVE16_RUST_LIB=/path/to.so`` loads a specific build.
``status()`` reports what is active, including how many calls the
Rust path actually served (so tests can prove wiring, not fallback).
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

__all__ = ["available", "status", "parse_binary_stl", "pack_binary_stl",
           "MIN_FACES"]

# Below this many triangles the Python loop is already sub-ms and the
# bridge call is not worth it; formats.py checks this threshold.
MIN_FACES = 256

_EXT = None
_EXT_PATH = None
_TRIED = False
_CALLS = {"parse_binary_stl": 0, "pack_binary_stl": 0}


def _disabled() -> bool:
    return os.environ.get("ASHEN_WAVE16_RUST", "1").lower() in (
        "0", "off", "no", "false")


def _candidates():
    env = os.environ.get("ASHEN_WAVE16_RUST_LIB")
    if env:
        yield Path(env)
        return
    here = Path(__file__).resolve().parent
    for name in ("_wave16_rust_formats.abi3.so",
                 "_wave16_rust_formats.so",
                 "_wave16_rust_formats.pyd"):
        yield here / name
    for name in ("lib_wave16_rust_formats.so",
                 "lib_wave16_rust_formats.dylib",
                 "_wave16_rust_formats.dll"):
        yield here / "wave16_rust_formats" / "target" / "release" / name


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
                "_wave16_rust_formats", path)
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
    """True when the Rust binary-STL kernels are loaded."""
    return _load() is not None


def status() -> dict:
    ext = _load()
    return {"available": ext is not None, "path": _EXT_PATH,
            "version": ext.version() if ext else None,
            "disabled_by_env": _disabled(),
            "min_faces": MIN_FACES, "calls": dict(_CALLS)}


def _ext():
    ext = _load()
    if ext is None:
        raise RuntimeError(
            "wave16_rust_formats not built: cd wave16_rust_formats && "
            "./build.sh (or unset ASHEN_WAVE16_RUST=0)")
    return ext


def parse_binary_stl(data: bytes):
    """Binary STL bytes -> (vertices, faces), Model-shaped lists of
    tuples, value-identical to formats.py's Python loader."""
    out = _ext().parse_binary_stl(data)
    _CALLS["parse_binary_stl"] += 1
    return out


def pack_binary_stl(vertices, faces) -> bytes:
    """Model vertices/faces -> binary STL bytes, byte-identical to
    formats.py's Python writer (f64 face normals, same op order)."""
    out = _ext().pack_binary_stl(vertices, faces)
    _CALLS["pack_binary_stl"] += 1
    return out
