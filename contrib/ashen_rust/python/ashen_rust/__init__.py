"""ashen_rust — easy Python face of the Rust core.

Agents never touch PyO3 directly. If the compiled extension is missing
(fresh clone, no maturin build yet) everything still works via the
pure-Python twin in ashen_easy.benchmark — just slower. `HAVE_RUST`
says which path is live; never claim Rust speed when it is False.
"""
from __future__ import annotations

try:
    from . import _core

    HAVE_RUST = True
except ImportError:  # extension not built yet
    _core = None
    HAVE_RUST = False

__all__ = ["HAVE_RUST", "pack_scene", "version"]


def version() -> str:
    return _core.version() if HAVE_RUST else "python-fallback"


def pack_scene(scene):
    """Drop-in for ashen_easy.benchmark.fast_geometry(scene).

    Returns (vertices float32 Nx13 | None, casters float32 Mx3 | None).
    Rust path packs per instance via pack_flat; scene-level single-call
    + zero-copy numpy buffers is step 2 (see ../README.md plan).
    """
    if not HAVE_RUST:
        from ashen_easy.benchmark import fast_geometry

        return fast_geometry(scene)
    import numpy as np

    if not scene.objects:
        return None, None
    v_chunks, c_chunks = [], []
    for item in scene.objects:
        mat = item.material
        attrs = [*mat.linear_rgb(), mat.roughness, mat.metallic,
                 mat.grain, mat.reflection]
        v, c = _core.pack_flat(
            np.asarray(item.mesh.positions, dtype="f8").ravel().tolist(),
            np.asarray(item.mesh.normals, dtype="f8").ravel().tolist(),
            np.asarray(item.transform, dtype="f8").ravel().tolist(),
            np.asarray(item.position, dtype="f8").ravel().tolist(),
            [float(a) for a in attrs],
            bool(item.casts_shadow),
        )
        v_chunks.append(np.asarray(v, dtype="f4").reshape(-1, 13))
        if c:
            c_chunks.append(np.asarray(c, dtype="f4").reshape(-1, 3))
    return (np.concatenate(v_chunks) if v_chunks else None,
            np.concatenate(c_chunks) if c_chunks else None)
