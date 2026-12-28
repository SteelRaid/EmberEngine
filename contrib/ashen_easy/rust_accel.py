"""Rust hot-loop acceleration for physics / cloth / soft / hair / liquid / image ops.

The Python API is unchanged: ``physics.World.step``, ``cloth.Cloth.step``,
``soft_hair.SoftBody.step``, ``soft_hair.Hair.step`` and
``liquid.Liquid.step`` call into the Rust solver core
(``rust_core/src/lib.rs``, zero-dependency cdylib loaded via ctypes)
when it is available, and fall back to the exact pure-Python/numpy
solver when it is not. Wave26 (core v4) adds compositor image
blur/resize kernels (``image_blur``/``image_resize``, bit-identical
to the fallback; ``status()["image"]``).  Nothing else about the modules changes --
same classes, same arguments, same return values, same determinism
(physics/cloth/soft/hair mirror the Python operation order and are
bit-identical; liquid agrees to
solver tolerance because pair/CG reduction order differs from numpy).

Build (once, needs cargo)::

    cd rust_core && cargo build --release
    cp target/release/libashen_rust_core.so ..   # or .dylib / .dll

A prebuilt ``libashen_rust_core.so`` (Linux x86-64) sits beside this
file; on other platforms build it as above -- until then everything
simply runs on the Python solver.  Set ``ASHEN_RUST=0`` to force the
Python solver (used by the equivalence tests/benchmark), or
``ASHEN_RUST_LIB=/path/to/lib`` to point at a specific build.

Parameter changes mid-simulation are live: cloth/soft constraint
rest length + compliance, alive/tearing and plastic state are synced
into the cached buffers on every step, and every scalar (gravity,
wind, damping, pressure, ...) is read fresh on every call, so
``cloth.set_compliance(...)`` / ``cloth.wind = ...`` take effect on
the next step on the Rust path exactly as on the Python path.  Only
constraint *topology* (which particles are linked, face list) is
cached after the first Rust step; rebuild the object to change that.

Check what is active::

    import rust_accel; rust_accel.status()
    # {'available': True, 'path': '.../libashen_rust_core.so', 'version': 4, 'image': True}
"""
from __future__ import annotations

import ctypes
import math
import os
from array import array
from pathlib import Path

__all__ = ["available", "status", "physics_step", "cloth_step",
           "soft_step", "hair_step", "sph_step", "flip_step",
           "image_available", "image_blur", "image_resize"]

_HERE = Path(__file__).resolve().parent
_LIB = None
_LIB_PATH = None
_VERSION = None
_TRIED = False
# Wave25 measured crossover: marshalling a tiny world costs more than
# the Python solver (1 ball x60 = 0.70x, 3 balls ~1.0x, 10 balls
# 1.97x, ABBA median). Below this many body-substeps per call the
# identical Python solver runs instead, so no op is slower for Rust
# being present. See proof_wave25_speed_rust.py.
PHYSICS_MIN_BODY_SUBSTEPS = 8


def _candidates():
    env = os.environ.get("ASHEN_RUST_LIB")
    if env:                      # explicit build: use only that one
        yield Path(env)
        return
    for name in ("libashen_rust_core.so", "libashen_rust_core.dylib",
                 "ashen_rust_core.dll"):
        yield _HERE / name
        yield _HERE / "rust_core" / "target" / "release" / name


def _load():
    global _LIB, _LIB_PATH, _VERSION, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("ASHEN_RUST", "1").lower() in ("0", "off", "no", "false"):
        return None
    for path in _candidates():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            lib.ashen_rust_version.restype = ctypes.c_int
            version = lib.ashen_rust_version()
            if version not in (2, 3, 4):  # v2 cloth, v3 +soft/hair, v4 +image
                continue
            for fn in ("ashen_physics_step", "ashen_copy_events",
                       "ashen_cloth_step", "ashen_sph_step",
                       "ashen_flip_step"):
                getattr(lib, fn)  # raises if a symbol is missing
            if version >= 3:
                for fn in ("ashen_soft_step", "ashen_hair_step"):
                    getattr(lib, fn)
            if version >= 4:
                for fn in ("ashen_image_blur", "ashen_image_resize"):
                    getattr(lib, fn)
            vp, ll = ctypes.c_void_p, ctypes.c_longlong
            lib.ashen_physics_step.argtypes = [vp, ll, vp, ll, vp]
            lib.ashen_physics_step.restype = ll
            lib.ashen_copy_events.argtypes = [vp, ll]
            lib.ashen_copy_events.restype = ll
            lib.ashen_cloth_step.argtypes = [vp, vp, vp, vp, ll,
                                             vp, vp, vp, vp, ll,
                                             vp, ll, vp, ll, vp]
            lib.ashen_cloth_step.restype = ll
            lib.ashen_sph_step.argtypes = [vp, vp, vp, ll, vp, ll, vp, vp]
            lib.ashen_sph_step.restype = None
            lib.ashen_flip_step.argtypes = [vp, vp, ll, vp, ll, ll, ll,
                                            vp, ll, vp]
            lib.ashen_flip_step.restype = ctypes.c_double
            if version >= 3:
                lib.ashen_soft_step.argtypes = [vp, vp, ll, vp, vp, vp, ll,
                                                vp, ll, vp, vp, vp, ll, vp]
                lib.ashen_soft_step.restype = ll
                lib.ashen_hair_step.argtypes = [vp, vp, vp, ll, ll, vp, vp]
                lib.ashen_hair_step.restype = ll
            if version >= 4:
                lib.ashen_image_blur.argtypes = [vp, vp, ll, ll, ll,
                                                 vp, ll, ll]
                lib.ashen_image_blur.restype = ll
                lib.ashen_image_resize.argtypes = [vp, vp, ll, ll, ll,
                                                   ll, ll, ll]
                lib.ashen_image_resize.restype = ll
            _LIB, _LIB_PATH, _VERSION = lib, str(path), version
            return lib
        except (OSError, AttributeError):
            continue
    return None


def available():
    """True when the Rust core is loaded and will be used."""
    return _load() is not None


def status():
    lib = _load()
    return {"available": lib is not None, "path": _LIB_PATH,
            "version": _VERSION if lib else None,
            "disabled_by_env": os.environ.get("ASHEN_RUST", "1").lower()
            in ("0", "off", "no", "false"),
            "image": bool(lib) and (_VERSION or 0) >= 4}


def _ptr(buf):
    """Address of an array('d'/'i') or bytearray buffer (never null)."""
    if isinstance(buf, bytearray):
        # writable view (not a copy): Rust writes con_alive back here
        return (ctypes.c_ubyte * max(1, len(buf))).from_buffer(
            buf if buf else bytearray(b"\0"))
    # c_void_p, not a plain int: ctypes would truncate an int to 32 bits
    return ctypes.c_void_p(buf.buffer_info()[0])


def _dbuf(values):
    buf = array("d", values)
    if not buf:
        buf = array("d", [0.0])
    return buf


# ---------------------------------------------------------------- physics
def physics_step(world, dt, substeps):
    """Rust World.step body.  Returns raw events
    [(body_idx, other_code, normal, impact, point), ...] where
    other_code >= 0 is a body index and < 0 a collider index (-1-k),
    or None when Rust is unavailable (caller runs the Python solver).
    Bodies are mutated in place exactly as the Python solver mutates
    them."""
    bodies = world.bodies
    if len(bodies) * substeps < PHYSICS_MIN_BODY_SUBSTEPS:
        return None            # tiny world: Python solver is faster
    lib = _load()
    if lib is None:
        return None
    flat = []
    extend = flat.extend
    for b in bodies:
        extend((*b.position, *b.velocity, *b.rotation,
                *b.angular_velocity, *b.half_extents, b.radius,
                b.mass, b.bounciness, b.friction, b.drag,
                b.gravity_scale, 1.0 if b.shape == "box" else 0.0,
                1.0 if b.sleeping else 0.0, 0.0))
    coll = []
    for c in world.colliders:
        kind = type(c).__name__
        if kind == "Plane":
            coll.extend((0.0, *c.normal, 0.0, 0.0, 0.0, c.offset))
        elif kind == "StaticSphere":
            coll.extend((1.0, *c.center, 0.0, 0.0, 0.0, c.radius))
        elif kind == "StaticBox":
            coll.extend((2.0, *c.center, *c.half_extents, 0.0))
        else:                       # unknown collider: Python raises
            return None
    body_buf = _dbuf(flat)
    coll_buf = _dbuf(coll)
    params = _dbuf([*world.gravity, world.rest_speed, world.sleep_speed,
                    dt, float(substeps)])
    count = lib.ashen_physics_step(
        _ptr(body_buf), len(bodies), _ptr(coll_buf), len(world.colliders),
        _ptr(params))
    events = []
    if count:
        ev_buf = array("d", [0.0]) * (count * 10)
        lib.ashen_copy_events(_ptr(ev_buf), count)
        for k in range(count):
            o = k * 10
            events.append((int(ev_buf[o]), int(ev_buf[o + 1]),
                           (ev_buf[o + 2], ev_buf[o + 3], ev_buf[o + 4]),
                           ev_buf[o + 5],
                           (ev_buf[o + 6], ev_buf[o + 7], ev_buf[o + 8])))
    for i, b in enumerate(bodies):
        o = i * 24
        b.position = (body_buf[o], body_buf[o + 1], body_buf[o + 2])
        b.velocity = (body_buf[o + 3], body_buf[o + 4], body_buf[o + 5])
        b.rotation = (body_buf[o + 6], body_buf[o + 7], body_buf[o + 8])
        b.angular_velocity = (body_buf[o + 9], body_buf[o + 10],
                              body_buf[o + 11])
        b.sleeping = body_buf[o + 22] != 0.0
    return events


# ------------------------------------------------------------------ cloth
def _cloth_static(cloth):
    """Cached static constraint/face arrays (rest/compliance/index do
    not change after construction; alive/lambda are dynamic)."""
    cache = getattr(cloth, "_rust_cache", None)
    key = (len(cloth.constraints), len(cloth.faces), len(cloth.positions))
    if cache is not None and cache[0] == key:
        return cache[1]
    if array("i").itemsize != 4:
        return None
    con_idx = array("i")
    con_val = array("d")
    con_struct = bytearray()
    for c in cloth.constraints:
        con_idx.extend((c.a, c.b))
        con_val.extend((c.rest, c.compliance, c._lambda))
        con_struct.append(1 if c.kind == "structural" else 0)
    faces = array("i")
    for f in cloth.faces:
        faces.extend(f)
    if not con_idx:
        con_idx = array("i", [0])
    if not faces:
        faces = array("i", [0])
    data = (con_idx, con_val, con_struct, faces)
    cloth._rust_cache = (key, data)
    return data


def cloth_step(cloth, dt, substeps, iterations):
    """Rust Cloth.step body.  Returns the number of newly torn
    constraints, or None when Rust is unavailable."""
    lib = _load()
    if lib is None:
        return None
    static = _cloth_static(cloth)
    if static is None:
        return None
    con_idx, con_val, con_struct, faces = static
    # rest/compliance are live parameters (set_compliance mid-sim must
    # work): sync them in every step, like alive below.  Topology
    # (indices/kind/faces) is the only cached-static part.
    for k, c in enumerate(cloth.constraints):
        con_val[k * 3] = c.rest
        con_val[k * 3 + 1] = c.compliance
    # lambda needs no refresh: both solvers reset it at substep start.
    # alive is dynamic (tearing / reset / user toggles), so sync it.
    con_alive = bytearray([c.alive for c in cloth.constraints])
    if not con_alive:
        con_alive = bytearray(b"\0")
    pos = _dbuf([v for p in cloth.positions for v in p])
    vel = _dbuf([v for p in cloth.velocities for v in p])
    w = _dbuf(cloth._w)
    pinned = bytearray(1 if i in cloth._pinned else 0
                       for i in range(len(cloth.positions)))
    coll = []
    for kind, c, extra in cloth._colliders:
        if kind == "sphere":
            coll.extend((0.0, *c, extra, 0.0, 0.0, 0.0))
        elif kind == "box":
            coll.extend((1.0, *c, *extra, 0.0))
        else:  # plane
            coll.extend((2.0, *c, extra, 0.0, 0.0, 0.0))
    coll_buf = _dbuf(coll)
    params = _dbuf([
        *cloth.gravity, *cloth.wind, cloth.wind_strength, cloth.damping,
        cloth.friction, cloth.thickness,
        math.nan if cloth.ground_z is None else cloth.ground_z,
        cloth.mass,
        math.nan if cloth.tear_strain is None else cloth.tear_strain,
        dt, float(substeps), float(iterations),
        1.0 if cloth.self_collision else 0.0, float(cloth.cols),
        float(getattr(cloth, "pressure", 0.0))])
    torn = lib.ashen_cloth_step(
        _ptr(pos), _ptr(vel), _ptr(w), _ptr(pinned), len(cloth.positions),
        _ptr(con_idx), _ptr(con_val), _ptr(con_alive), _ptr(con_struct),
        len(cloth.constraints), _ptr(faces), len(cloth.faces),
        _ptr(coll_buf), len(cloth._colliders), _ptr(params))
    cloth.positions = [(pos[i], pos[i + 1], pos[i + 2])
                       for i in range(0, len(cloth.positions) * 3, 3)]
    cloth.velocities = [(vel[i], vel[i + 1], vel[i + 2])
                        for i in range(0, len(cloth.velocities) * 3, 3)]
    for k, c in enumerate(cloth.constraints):
        c._lambda = con_val[k * 3 + 2]
        c.alive = bool(con_alive[k]) if cloth.constraints else c.alive
    return int(torn)


# ------------------------------------------------------------- soft body
def _soft_static(body):
    """Cached spring-index/compliance + face arrays (topology does not
    change after construction; rest/lambda live in the same buffer and
    are synced with the spring objects on every step)."""
    cache = getattr(body, "_rust_cache", None)
    key = (len(body.springs), len(body.faces), len(body.positions))
    if cache is not None and cache[0] == key:
        return cache[1]
    if array("i").itemsize != 4:
        return None
    spr_idx = array("i")
    spr_val = array("d")
    for s in body.springs:
        spr_idx.extend((s.a, s.b))
        spr_val.extend((s.rest, s.compliance, s._lambda))
    faces = array("i")
    for f in body.faces:
        faces.extend(f)
    if not spr_idx:
        spr_idx = array("i", [0])
    if not spr_val:
        spr_val = array("d", [0.0])
    if not faces:
        faces = array("i", [0])
    data = (spr_idx, spr_val, faces)
    body._rust_cache = (key, data)
    return data


def soft_step(body, dt, substeps, iterations):
    """Rust SoftBody.step body.  True when Rust ran it, False/None to
    use the Python solver.  Positions/velocities/rest-lengths (plastic
    creep) are mutated in place, bit-identical to the Python solver."""
    lib = _load()
    if lib is None or _VERSION < 3:
        return None
    static = _soft_static(body)
    if static is None:
        return None
    spr_idx, spr_val, faces = static
    # rest (plastic creep / reset / user edits) and compliance
    # (set_compliance mid-sim) are live: sync both in every step.
    # Lambda needs no refresh (reset per substep).
    for k, s in enumerate(body.springs):
        spr_val[k * 3] = s.rest
        spr_val[k * 3 + 1] = s.compliance
    n = len(body.positions)
    pos = _dbuf([v for p in body.positions for v in p])
    vel = _dbuf([v for p in body.velocities for v in p])
    pinned = bytearray(1 if i in body._pinned else 0 for i in range(n))
    goal = _dbuf([v for p in body.goal_positions for v in p])
    goal_w = _dbuf(body.goal_weights)
    spheres = []
    for center, radius in body._spheres:
        spheres.extend((*center, radius))
    spheres_buf = _dbuf(spheres)
    params = _dbuf([
        *body.gravity, body.damping,
        math.nan if body.ground_z is None else body.ground_z,
        body.friction, body.volume_stiffness, body.rest_volume,
        body.goal_stiffness,
        math.nan if body.plastic_yield is None else body.plastic_yield,
        body.plastic_rate, dt, float(substeps), float(iterations), 0.0])
    lib.ashen_soft_step(
        _ptr(pos), _ptr(vel), n, _ptr(pinned),
        _ptr(spr_idx), _ptr(spr_val), len(body.springs),
        _ptr(faces), len(body.faces), _ptr(goal), _ptr(goal_w),
        _ptr(spheres_buf), len(body._spheres), _ptr(params))
    body.positions = [(pos[i], pos[i + 1], pos[i + 2])
                      for i in range(0, n * 3, 3)]
    body.velocities = [(vel[i], vel[i + 1], vel[i + 2])
                       for i in range(0, n * 3, 3)]
    for k, s in enumerate(body.springs):
        s.rest = spr_val[k * 3]
        s._lambda = spr_val[k * 3 + 2]
    return True


# ------------------------------------------------------------------- hair
def hair_step(hair, dt, substeps):
    """Rust Hair.step body.  True when Rust ran it, None to use the
    Python solver.  Guide points/prev/vel are mutated in place,
    bit-identical to the Python solver (clump neighbours included)."""
    lib = _load()
    if lib is None or _VERSION < 3:
        return None
    guides = hair._guides
    if not guides:
        return None
    pos = _dbuf([v for g in guides for p in g["points"] for v in p])
    vel = _dbuf([v for g in guides for p in g["vel"] for v in p])
    prev = _dbuf([v for g in guides for p in g["prev"] for v in p])
    lengths = _dbuf([g["length"] for g in guides])
    accel = tuple(hair.gravity[i] + hair.wind[i] * hair.wind_strength
                  for i in range(3))
    params = _dbuf([*accel, hair.damping, *hair.center, hair.radius,
                    hair.clump, hair.bend_compliance, dt, float(substeps)])
    lib.ashen_hair_step(_ptr(pos), _ptr(vel), _ptr(prev), len(guides),
                        hair.segments, _ptr(lengths), _ptr(params))
    per = hair.segments + 1
    for gi, g in enumerate(guides):
        base = gi * per * 3
        for key, buf in (("points", pos), ("vel", vel), ("prev", prev)):
            g[key] = [(buf[base + k * 3], buf[base + k * 3 + 1],
                       buf[base + k * 3 + 2]) for k in range(per)]
    return True


# ----------------------------------------------------------------- liquid
_WALL_TABLE = None


def _wall_table(np):
    """Same missing-kernel fraction table liquid.py builds (41 pts)."""
    global _WALL_TABLE
    if _WALL_TABLE is None:
        us = np.linspace(0.0, 1.0, 41)
        vals = []
        trapz = getattr(np, "trapezoid", None) or np.trapz
        for u in us:
            xs = np.linspace(u, 1.0, 201)
            vals.append(315.0 / 256.0 * trapz((1 - xs ** 2) ** 4, xs))
        _WALL_TABLE = array("d", [float(v) for v in vals])
    return _WALL_TABLE


def _obstacles_buf(sim):
    flat = []
    for lo, hi in sim.obstacles:
        flat.extend((*lo, *hi))
    return _dbuf(flat)


def _numpy_buffers(sim):
    import numpy as np
    pos = np.ascontiguousarray(sim._pos, dtype=np.float64)
    vel = np.ascontiguousarray(sim._vel, dtype=np.float64)
    sim._pos, sim._vel = pos, vel
    return pos, vel


def sph_step(sim, dt):
    """One Rust WCSPH substep (mirrors Liquid._step_sph).
    Returns True when Rust ran it, False to use the Python solver."""
    lib = _load()
    if lib is None or not len(sim._pos):
        return False
    import numpy as np
    pos, vel = _numpy_buffers(sim)
    density = np.ascontiguousarray(sim._density, dtype=np.float64)
    if len(density) != len(pos):
        density = np.full(len(pos), sim.rest_density)
    sim._density = density
    h = sim.smoothing or 0.09
    obstacles = _obstacles_buf(sim)
    wall = _wall_table(np)
    params = _dbuf([*sim.origin, *sim.size, *sim.gravity, h,
                    sim.particle_mass, sim.rest_density, sim.stiffness,
                    sim.viscosity, sim.xsph,
                    sim._spacing or h / 2.2, dt])
    lib.ashen_sph_step(
        ctypes.c_void_p(pos.ctypes.data), ctypes.c_void_p(vel.ctypes.data),
        ctypes.c_void_p(density.ctypes.data), len(pos),
        _ptr(obstacles), len(sim.obstacles), _ptr(wall), _ptr(params))
    sim._divergence_rms = 0.0
    return True


def flip_step(sim, dt):
    """One Rust FLIP substep (mirrors Liquid._step_flip).
    Returns divergence RMS, or None to use the Python solver."""
    lib = _load()
    if lib is None or not len(sim._pos):
        return None
    import numpy as np
    pos, vel = _numpy_buffers(sim)
    solid = np.ascontiguousarray(sim._solid, dtype=np.uint8)
    obstacles = _obstacles_buf(sim)
    nx, ny, nz = sim.resolution
    params = _dbuf([*sim.origin, *sim.size, *sim.cell, *sim.gravity,
                    sim.flip_ratio, dt])
    return float(lib.ashen_flip_step(
        ctypes.c_void_p(pos.ctypes.data), ctypes.c_void_p(vel.ctypes.data),
        len(pos), ctypes.c_void_p(solid.ctypes.data), nx, ny, nz,
        _ptr(obstacles), len(sim.obstacles), _ptr(params)))


# ---------------------------------------------------------------- image ops
def image_available():
    """True when the v4 image blur/resize kernels are loaded."""
    return _load() is not None and (_VERSION or 0) >= 4


def image_blur(data, kernel, mode=0):
    """Rust separable gaussian blur of a float64 HxWxC ndarray.

    ``kernel`` is the caller's exact weight list (compositor._kernel),
    ``mode`` 0 = horizontal+vertical, 1 = horizontal, 2 = vertical.
    Returns a new float64 ndarray, or None when Rust is unavailable
    (caller runs the identical numpy/Python blur)."""
    lib = _load()
    if lib is None or (_VERSION or 0) < 4:
        return None
    import numpy as np
    src = np.ascontiguousarray(data, dtype=np.float64)
    if src.ndim != 3 or 0 in src.shape or len(kernel) % 2 == 0:
        return None
    out = np.empty_like(src)
    kbuf = _dbuf(kernel)
    ok = lib.ashen_image_blur(
        ctypes.c_void_p(src.ctypes.data), ctypes.c_void_p(out.ctypes.data),
        src.shape[0], src.shape[1], src.shape[2], _ptr(kbuf),
        len(kernel) // 2, mode)
    return out if ok else None


def image_resize(data, width, height, method="bilinear"):
    """Rust resize of a float64 HxWxC ndarray to width x height.

    Bilinear edge-clamped / nearest round-half-even, exactly
    compositor.resize semantics. Returns a new float64 ndarray, or
    None when Rust is unavailable (caller runs the Python resize)."""
    lib = _load()
    if lib is None or (_VERSION or 0) < 4:
        return None
    import numpy as np
    src = np.ascontiguousarray(data, dtype=np.float64)
    if src.ndim != 3 or 0 in src.shape or width < 1 or height < 1:
        return None
    out = np.empty((height, width, src.shape[2]), dtype=np.float64)
    ok = lib.ashen_image_resize(
        ctypes.c_void_p(src.ctypes.data), ctypes.c_void_p(out.ctypes.data),
        src.shape[0], src.shape[1], src.shape[2], height, width,
        1 if method == "nearest" else 0)
    return out if ok else None
