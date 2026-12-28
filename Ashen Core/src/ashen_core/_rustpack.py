"""Lazy ctypes loader for the optional Rust pack library (wave34).

Shared by geometry._expanded and Texture.transform_uvs. Imported
only on the first large operation (callers gate on size), so small
scenes pay neither the import nor the library's RSS -- the wave33
RAM leg depends on that. Same env contract as renderer packing:
ASHEN_RUST_PACK=0 forces NumPy, =1 requires the library,
ASHEN_RUST_PACK_LIB points at a specific build. An older library
without the wave34 symbols is treated as absent in auto mode.
"""
import ctypes
import os
from pathlib import Path

_LIB = None
_TRIED = False


def lib():
    global _LIB, _TRIED
    mode = os.environ.get("ASHEN_RUST_PACK", "auto")
    if mode == "0":
        return None
    if not _TRIED:
        _TRIED = True
        here = Path(__file__).resolve()
        names = ("libashen_rust_pack.so", "libashen_rust_pack.dylib",
                 "ashen_rust_pack.dll")
        env_lib = os.environ.get("ASHEN_RUST_PACK_LIB", "")
        if env_lib:
            candidates = [Path(env_lib)]
        else:
            roots = [here.parent,
                     here.parents[3] / "contrib" / "ashen_easy"
                     / "rust_pack" / "target" / "release"]
            candidates = [root / name for root in roots for name in names]
        for cand in candidates:
            if not cand.is_file():
                continue
            try:
                loaded = ctypes.CDLL(str(cand))
                expand = loaded.ashen_expand_indexed
                transform = loaded.ashen_transform_uvs
                transform_f32 = loaded.ashen_transform_uvs_f32
            except (OSError, AttributeError):
                continue
            expand.restype = ctypes.c_int
            expand.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                               ctypes.c_void_p, ctypes.c_size_t,
                               ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_void_p, ctypes.c_void_p]
            transform.restype = ctypes.c_int
            transform.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.c_void_p, ctypes.c_int,
                                  ctypes.c_void_p]
            transform_f32.restype = ctypes.c_int
            transform_f32.argtypes = transform.argtypes
            _LIB = loaded
            break
    if _LIB is None and mode == "1":
        raise RuntimeError(
            "ASHEN_RUST_PACK=1 but libashen_rust_pack with "
            "ashen_expand_indexed/ashen_transform_uvs not found; "
            "build it with cargo build --release in "
            "contrib/ashen_easy/rust_pack or set ASHEN_RUST_PACK_LIB")
    return _LIB
