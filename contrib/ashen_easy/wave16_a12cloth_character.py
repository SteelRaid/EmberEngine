"""Wave16 A12: cloth on an animated character (cape), >=10k verts.

The easy API for an AI directing a shot::

    from wave16_a12cloth_character import cape_on_character

    hero = cape_on_character(cols=101, rows=101, wind=(0.6, -3.2, 0.25))
    frames = hero.bake(duration=3.0, fps=60)   # positions + diagnostics
    hero.diagnostics()                          # strain / penetration / KE
    mesh = hero.mesh_data()                     # double-sided, smooth normals

What is real here
-----------------
* The character is the wave16 rigged humanoid
  (``wave16_rig_character.build_character``: 17 bones, skinned mesh,
  shape keys) driven by its locomotion Action as an NLA strip
  (repeat + speed), sampled as a pure function of time.  Every bone
  becomes an animated **capsule collider** (head->tail, radius from the
  skinned tube radii); the cape's top edge is pinned to a clasp line
  across the shoulders that follows the shoulder joints.
* The cloth is XPBD (structural + shear + bend distance constraints
  with compliance, per-triangle aerodynamic wind) solved in the
  dedicated Rust core ``wave16_a12cloth_rust`` (zero-dependency cdylib
  via ctypes): capsules and pins are interpolated **per substep** and
  capsule surface velocity feeds friction, so swinging limbs drag the
  cape.  This is the piece the older cloth stack cannot do: cloth.py
  colliders are static, ``move_pin`` teleports, and its solver
  explodes at 101x101 with 1 iteration (measured; iterations>=3 is
  the stable regime, and is the default here).
* Fallback: with no Rust core (or ``backend="fallback"``) the same
  cape runs on cloth.py with a sphere-chain approximation of the
  capsules updated per frame and pins moved per frame.  It works, but
  contact is lumpier and pins pop at frame rate -- the diagnostics say
  which backend ran.

Honest limits: rectangular/trapezoid cape grid only (no garment
patterns/sewing); capsule radii are round approximations of elliptical
torso tubes (cape floats ~2-5 cm off the back at the centreline);
self-collision is a thickness push-apart, not robust contact; cloth
does not push the character (one-way coupling); no CCD, so a very fast
limb can tunnel -- raise substeps.  Z-up, metres, character faces +Y,
cape streams toward -Y.  Deterministic: same inputs, identical output.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

import numpy as np

try:  # package or flat import, like the other ashen_easy modules
    from .wave16_rig_character import build_character, make_actions
    from .animation import Layer, Mixer, Strip
except ImportError:
    from wave16_rig_character import build_character, make_actions
    from animation import Layer, Mixer, Strip

__all__ = [
    "LocomotionCharacter", "CharacterCloth", "cape_on_character",
    "rust_status", "cheat_sheet", "CAPSULE_RADII",
]

_HERE = Path(__file__).resolve().parent

# Capsule radius per bone (m at 1.8 m height), from the skinned tube
# radii in wave16_rig_character._build_mesh, rounded up slightly so the
# cape clears the visible mesh.  Torso tubes are elliptical
# (x-radius > y-radius); a round capsule therefore holds the cape a
# few cm off the back -- stated, not hidden.
CAPSULE_RADII = {
    "hips": 0.165, "spine": 0.155, "chest": 0.175, "neck": 0.060,
    "head": 0.135,
    "upper_arm.L": 0.072, "upper_arm.R": 0.072,
    "forearm.L": 0.055, "forearm.R": 0.055,
    "hand.L": 0.045, "hand.R": 0.045,
    "thigh.L": 0.095, "thigh.R": 0.095,
    "shin.L": 0.065, "shin.R": 0.065,
    "foot.L": 0.055, "foot.R": 0.055,
}


# ------------------------------------------------------------------ Rust
_LIB = None
_LIB_PATH = None
_TRIED = False


def _load_rust():
    global _LIB, _LIB_PATH, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("WAVE16_A12CLOTH_RUST", "1").lower() in (
            "0", "off", "no", "false"):
        return None
    candidates = []
    env = os.environ.get("WAVE16_A12CLOTH_LIB")
    if env:
        candidates.append(Path(env))
    for name in ("libwave16_a12cloth.so", "libwave16_a12cloth.dylib"):
        candidates.append(_HERE / name)
        candidates.append(_HERE / "wave16_a12cloth_rust" / "target"
                          / "release" / name)
    for path in candidates:
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            lib.wave16_a12cloth_version.restype = ctypes.c_int
            if lib.wave16_a12cloth_version() != 1:
                continue
            vp, ll = ctypes.c_void_p, ctypes.c_longlong
            lib.wave16_a12cloth_step.argtypes = [vp, vp, vp, ll, vp, vp, ll,
                                                 vp, ll, vp, vp, vp, ll,
                                                 vp, ll, vp, vp, vp, vp]
            lib.wave16_a12cloth_step.restype = ll
            _LIB, _LIB_PATH = lib, str(path)
            return lib
        except (OSError, AttributeError):
            continue
    return None


def rust_status():
    """{'available': bool, 'path': ..., 'version': 1|None}"""
    lib = _load_rust()
    return {"available": lib is not None, "path": _LIB_PATH,
            "version": lib.wave16_a12cloth_version() if lib else None}


def _ptr(arr):
    return arr.ctypes.data_as(ctypes.c_void_p)


# ------------------------------------------------------------- character
class LocomotionCharacter:
    """Rigged humanoid walking in place; pose/capsules/anchors of t.

    ``speed`` scales the 1.2 s gait cycle (1.5 = brisk, 0.8 s cycle).
    Pose evaluation is joints-only (no skinning) except
    :meth:`posed_meshes`, which returns the skinned render mesh.
    """

    def __init__(self, height=1.8, speed=1.5):
        if not (0.1 <= float(speed) <= 4.0):
            raise ValueError(f"speed must be 0.1..4.0, got {speed!r}")
        self.speed = float(speed)
        self.character = build_character(height)
        self.height = self.character.height
        actions = make_actions(self.character)
        strip = Strip(actions["locomotion"].to_clip(), start=0.0,
                      repeat=1000.0, speed=self.speed)
        self.mixer = Mixer([Layer("locomotion", [strip])])
        self._pose_cache = {}

    def joints(self, t):
        """{bone: (head, tail)} world positions (Z-up) at time t."""
        t = float(t)
        cached = self._pose_cache.get(t)
        if cached is not None:
            return cached
        self.character.apply_channels(self.mixer.sample(t))
        joints = {name: (tuple(head), tuple(tail)) for name, (head, tail)
                  in self.character.armature.joint_positions().items()}
        if len(self._pose_cache) > 4096:
            self._pose_cache.clear()
        self._pose_cache[t] = joints
        return joints

    # Bone segments merged into colliders: torso chain -> 2 capsules,
    # neck+head -> 1, hands/feet folded into forearm/shin radii.
    # 11 capsules instead of 17; radii still cover the skinned tubes.
    _CAPSULE_SEGMENTS = (
        ("torso_low", "hips", "head", "spine", "tail", 0.170),
        ("torso_high", "spine", "head", "neck", "head", 0.175),
        ("head", "neck", "tail", "head", "tail", 0.135),
        ("upper_arm.L", "upper_arm.L", "head", "upper_arm.L", "tail", 0.072),
        ("upper_arm.R", "upper_arm.R", "head", "upper_arm.R", "tail", 0.072),
        ("forearm.L", "forearm.L", "head", "hand.L", "tail", 0.055),
        ("forearm.R", "forearm.R", "head", "hand.R", "tail", 0.055),
        ("thigh.L", "thigh.L", "head", "thigh.L", "tail", 0.095),
        ("thigh.R", "thigh.R", "head", "thigh.R", "tail", 0.095),
        ("shin.L", "shin.L", "head", "foot.L", "tail", 0.065),
        ("shin.R", "shin.R", "head", "foot.R", "tail", 0.065),
    )

    def capsules(self, t):
        """[{name, a, b, radius}] animated colliders at time t (11)."""
        scale = self.height / 1.8
        joints = self.joints(t)
        out = []
        for name, bone_a, end_a, bone_b, end_b, radius in \
                self._CAPSULE_SEGMENTS:
            a = joints[bone_a][0 if end_a == "head" else 1]
            b = joints[bone_b][0 if end_b == "head" else 1]
            out.append({"name": name, "a": np.array(a), "b": np.array(b),
                        "radius": radius * scale})
        return out

    def cape_anchors(self, t, count, half_width=0.42, back=0.22, up=0.04):
        """Clasp line across the shoulders: (count, 3) pin targets.

        Interpolated/extended from the two shoulder joints, pushed
        behind the back (-Y) and slightly up, with a shallow arc so the
        cape wraps the shoulders instead of cutting through them.
        """
        joints = self.joints(t)
        left = np.array(joints["upper_arm.L"][0])
        right = np.array(joints["upper_arm.R"][0])
        centre = 0.5 * (left + right)
        axis = left - right
        axis[2] = 0.0
        norm = np.linalg.norm(axis)
        axis = axis / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
        u = np.linspace(-1.0, 1.0, int(count))
        anchors = (centre[None, :] + np.outer(u * half_width, axis)
                   + np.array([0.0, -back, up])[None, :])
        # Arc: ends come forward around the shoulders, centre sits back.
        anchors[:, 1] += 0.08 * u ** 2
        anchors[:, 2] -= 0.05 * u ** 2
        return anchors

    def posed_meshes(self, t):
        """{part: (positions, normals)} skinned triangles, Z-up."""
        return self.character.posed_meshes(t, mixer=self.mixer)


# ----------------------------------------------------------------- cloth
class CharacterCloth:
    """Trapezoid XPBD cape pinned to a LocomotionCharacter's shoulders.

    ``cols`` x ``rows`` particles (101x101 = 10,201 by default), top
    edge gathered to the clasp line, widening to ``width`` at the hem,
    ``length`` long.  ``wind`` is the air velocity (character faces
    +Y, so a streaming cape wants wind toward -Y).  Compliance in m/N
    (0 = inextensible).  ``backend``: "auto" (Rust if present),
    "rust" (require it), or "fallback" (cloth.py sphere-chain).
    """

    def __init__(self, character=None, cols=101, rows=101, width=1.15,
                 length=1.55, mass=0.6, wind=(0.35, -3.2, 0.25),
                 wind_strength=1.6, damping=0.25, friction=0.45,
                 thickness=0.004, structural_compliance=0.0,
                 shear_compliance=1e-5, bend_compliance=2e-3,
                 self_collision=True, substeps=10, iterations=3,
                 backend="auto", ground_z=0.0, ripple=0.008,
                 wind_ramp=0.5, tether=True, collide_last_only=True):
        if int(cols) < 3 or int(rows) < 3:
            raise ValueError(f"cols/rows must be >= 3, got {cols}x{rows}")
        if width <= 0 or length <= 0 or mass <= 0:
            raise ValueError("width/length/mass must be positive")
        if backend not in ("auto", "rust", "fallback"):
            raise ValueError(f"backend must be auto|rust|fallback, "
                             f"got {backend!r}")
        self.character = character or LocomotionCharacter()
        self.cols, self.rows = int(cols), int(rows)
        self.width, self.length, self.mass = float(width), float(length), float(mass)
        self.wind = np.array(wind, dtype=float)
        if self.wind.shape != (3,) or not np.all(np.isfinite(self.wind)):
            raise ValueError(f"wind must be three finite numbers, got {wind!r}")
        self.wind_strength = float(wind_strength)
        self.damping, self.friction = float(damping), float(friction)
        self.thickness = float(thickness)
        self.self_collision = bool(self_collision)
        self.substeps, self.iterations = int(substeps), int(iterations)
        if self.substeps < 1 or self.iterations < 1:
            raise ValueError("substeps/iterations must be >= 1")
        self.ground_z = ground_z
        self.wind_ramp = float(wind_ramp)
        self.tether = bool(tether)
        self.collide_last_only = bool(collide_last_only)
        self.time = 0.0
        self.last_stats = None

        lib = _load_rust()
        if backend == "rust" and lib is None:
            raise RuntimeError(
                "Rust cloth core not available; build it with "
                "wave16_a12cloth_rust/build.sh or use backend='fallback'")
        self.backend = "rust" if (lib is not None
                                  and backend != "fallback") else "fallback"
        self._lib = lib if self.backend == "rust" else None

        # Initial grid: top row on the clasp line, rows descending
        # down-and-back, width tapering from clasp to hem.
        anchors = self.character.cape_anchors(0.0, self.cols)
        down = np.array([0.0, -0.45, -1.0])
        down /= np.linalg.norm(down)
        pos = np.zeros((self.rows, self.cols, 3))
        for r in range(self.rows):
            f = r / (self.rows - 1)
            row_width = (2 * 0.42) * (1 - f) + self.width * f
            centre = anchors.mean(axis=0) + down * (self.length * f)
            u = np.linspace(-0.5, 0.5, self.cols)
            pos[r, :, 0] = centre[0] + u * row_width
            pos[r, :, 1] = centre[1] + 0.08 * (2 * u) ** 2 * (1 - f)
            pos[r, :, 2] = centre[2] - 0.05 * (2 * u) ** 2 * (1 - f)
            if ripple:
                pos[r, :, 1] += ripple * np.sin(u * 17.0 + f * 9.0) \
                    * np.sin(f * 11.0 - u * 6.0) * f
        pos[0] = anchors
        self.positions = pos.reshape(-1, 3).copy()
        self.velocities = np.zeros_like(self.positions)
        self.pin_indices = np.arange(self.cols, dtype=np.int32)

        # Faces + constraints (structural / shear / bend).
        faces, con_a, con_b, con_kind = [], [], [], []
        def idx(c, r):
            return r * self.cols + c
        for r in range(self.rows):
            for c in range(self.cols):
                if c + 1 < self.cols and r + 1 < self.rows:
                    faces.append((idx(c, r), idx(c + 1, r), idx(c, r + 1)))
                    faces.append((idx(c + 1, r), idx(c + 1, r + 1),
                                  idx(c, r + 1)))
                if c + 1 < self.cols:
                    con_a.append(idx(c, r)); con_b.append(idx(c + 1, r))
                    con_kind.append(0)
                if r + 1 < self.rows:
                    con_a.append(idx(c, r)); con_b.append(idx(c, r + 1))
                    con_kind.append(0)
                if c + 1 < self.cols and r + 1 < self.rows:
                    con_a.append(idx(c, r)); con_b.append(idx(c + 1, r + 1))
                    con_kind.append(1)
                    con_a.append(idx(c + 1, r)); con_b.append(idx(c, r + 1))
                    con_kind.append(1)
                if c + 2 < self.cols:
                    con_a.append(idx(c, r)); con_b.append(idx(c + 2, r))
                    con_kind.append(2)
                if r + 2 < self.rows:
                    con_a.append(idx(c, r)); con_b.append(idx(c, r + 2))
                    con_kind.append(2)
        self.faces = np.array(faces, dtype=np.int32)
        self._con_idx = np.stack([con_a, con_b], axis=1).astype(np.int32)
        self._con_kind = np.array(con_kind, dtype=np.int32)
        rest = np.linalg.norm(self.positions[con_a] - self.positions[con_b],
                              axis=1)
        compliance = np.choose(self._con_kind,
                               [structural_compliance, shear_compliance,
                                bend_compliance])
        self._con_val = np.stack([rest, compliance,
                                  np.zeros_like(rest)], axis=1).copy()
        self._con_val = np.ascontiguousarray(self._con_val, dtype=np.float64)
        self._con_idx = np.ascontiguousarray(self._con_idx)
        self.faces = np.ascontiguousarray(self.faces)
        self.positions = np.ascontiguousarray(self.positions, dtype=np.float64)
        self.velocities = np.ascontiguousarray(self.velocities, dtype=np.float64)
        self._inv_mass = np.full(len(self.positions),
                                 len(self.positions) / self.mass)
        # Long-range attachments: each particle tethered to its column's
        # pin with rest = initial (straight = geodesic) distance.
        grid = self.positions.reshape(self.rows, self.cols, 3)
        tether_rest = np.linalg.norm(grid - grid[0:1], axis=2).reshape(-1)
        self._tether_rest = np.ascontiguousarray(
            tether_rest * 1.01 if self.tether else np.zeros_like(tether_rest))
        self._tether_pin = np.ascontiguousarray(
            np.tile(np.arange(self.cols, dtype=np.int32), self.rows))
        self._fallback_cloth = None

    # -- counts ------------------------------------------------------------
    @property
    def particle_count(self):
        return len(self.positions)

    def constraint_counts(self):
        return {"structural": int((self._con_kind == 0).sum()),
                "shear": int((self._con_kind == 1).sum()),
                "bend": int((self._con_kind == 2).sum())}

    # -- simulation ----------------------------------------------------------
    def step(self, dt):
        """Advance dt seconds (character + cloth together). Chainable."""
        dt = float(dt)
        if not (dt > 0 and math.isfinite(dt)):
            raise ValueError(f"dt must be positive, got {dt!r}")
        t0, t1 = self.time, self.time + dt
        if self.backend == "rust":
            self._step_rust(dt, t0, t1)
        else:
            self._step_fallback(dt, t0, t1)
        self.time = t1
        return self

    def _capsule_buffer(self, t0, t1):
        caps0 = self.character.capsules(t0)
        caps1 = self.character.capsules(t1)
        buf = np.zeros((len(caps0), 13))
        for k, (c0, c1) in enumerate(zip(caps0, caps1)):
            buf[k, 0:3] = c0["a"]; buf[k, 3:6] = c0["b"]
            buf[k, 6:9] = c1["a"]; buf[k, 9:12] = c1["b"]
            buf[k, 12] = c0["radius"]
        return np.ascontiguousarray(buf)

    def _step_rust(self, dt, t0, t1):
        pin0 = np.ascontiguousarray(self.character.cape_anchors(t0, self.cols))
        pin1 = np.ascontiguousarray(self.character.cape_anchors(t1, self.cols))
        caps = self._capsule_buffer(t0, t1)
        ramp = 1.0 if self.wind_ramp <= 0 else min(
            1.0, (t0 + dt) / self.wind_ramp)
        params = np.array([
            0.0, 0.0, -9.81, *(self.wind * ramp), self.wind_strength,
            self.damping, self.friction, self.thickness,
            math.nan if self.ground_z is None else float(self.ground_z),
            self.mass, dt, float(self.substeps), float(self.iterations),
            1.0 if self.self_collision else 0.0, float(self.cols),
            1.0 if self.collide_last_only else 0.0])
        stats = np.zeros(8)
        rc = self._lib.wave16_a12cloth_step(
            _ptr(self.positions), _ptr(self.velocities),
            _ptr(self._inv_mass), len(self.positions),
            _ptr(self._con_idx), _ptr(self._con_val), len(self._con_idx),
            _ptr(self.faces), len(self.faces),
            _ptr(self.pin_indices), _ptr(pin0), _ptr(pin1), self.cols,
            _ptr(caps), len(caps), _ptr(self._tether_rest),
            _ptr(self._tether_pin), _ptr(params), _ptr(stats))
        if rc != 0:
            raise RuntimeError(f"Rust cloth step failed with code {rc}")
        self.last_stats = {
            "backend": "rust", "contacts": int(stats[0]),
            "max_penetration_before_projection": float(stats[1]),
            "mean_penetration_before_projection": float(stats[7]),
            "max_speed": float(stats[2]),
            "self_contacts": int(stats[3]),
            "finite": bool(stats[5]), "max_pin_speed": float(stats[6]),
        }

    def _step_fallback(self, dt, t0, t1):
        """cloth.py path: sphere-chain capsules + per-frame pins."""
        try:
            from .cloth import Cloth
        except ImportError:
            from cloth import Cloth
        if self._fallback_cloth is None:
            centre = self.positions.mean(axis=0)
            cloth = Cloth(width=self.width, height=self.length,
                          cols=self.cols, rows=self.rows,
                          at=tuple(centre), u=(1, 0, 0),
                          v=(0, -0.355, -0.935), mass=self.mass,
                          wind=tuple(self.wind),
                          wind_strength=self.wind_strength,
                          damping=self.damping, friction=self.friction,
                          thickness=self.thickness, ripple=0.0)
            cloth.pin_edge("top")
            cloth.positions = [tuple(p) for p in self.positions]
            self._fallback_cloth = cloth
        cloth = self._fallback_cloth
        # Sphere chain along each capsule at t1.
        colliders = []
        for cap in self.character.capsules(t1):
            seg = cap["b"] - cap["a"]
            steps = max(1, int(np.linalg.norm(seg) / max(cap["radius"], 1e-6)))
            for s in range(steps + 1):
                centre = cap["a"] + seg * (s / steps)
                colliders.append(("sphere", tuple(centre), cap["radius"]))
        cloth._colliders = colliders
        anchors = self.character.cape_anchors(t1, self.cols)
        for k, i in enumerate(cloth.pinned):
            cloth.move_pin(i, tuple(anchors[k]))
        cloth.step(dt, substeps=self.substeps, iterations=self.iterations)
        self.positions[:] = np.array(cloth.positions)
        self.velocities[:] = np.array(cloth.velocities)
        self.last_stats = {"backend": "fallback", "contacts": None,
                           "max_penetration_before_projection": None,
                           "mean_penetration_before_projection": None,
                           "max_speed": float(np.linalg.norm(
                               self.velocities, axis=1).max()),
                           "self_contacts": None,
                           "finite": bool(np.all(np.isfinite(self.positions))),
                           "max_pin_speed": None}

    def bake(self, duration=3.0, fps=60, snapshot_times=()):
        """Simulate; return per-frame dicts (time, positions, diagnostics).

        Positions are copied only at ``snapshot_times`` (nearest frame)
        plus the final frame, to keep a 10k-vert bake light; diagnostics
        are recorded every frame.
        """
        frames = int(round(duration * fps))
        if frames < 1:
            raise ValueError("duration*fps must be >= 1 frame")
        want = {min(frames, int(round(t * fps))) for t in snapshot_times}
        out = []
        for f in range(frames + 1):
            if f > 0:
                self.step(1.0 / fps)
            diag = self.diagnostics()
            frame = {"time": self.time, "diagnostics": diag,
                     "stats": dict(self.last_stats) if self.last_stats else None}
            if f in want or f == frames:
                frame["positions"] = self.positions.copy()
            out.append(frame)
        return out

    # -- measurements --------------------------------------------------------
    def strain(self, kind=0):
        mask = self._con_kind == kind
        a = self.positions[self._con_idx[mask, 0]]
        b = self.positions[self._con_idx[mask, 1]]
        rest = self._con_val[mask, 0]
        vals = np.abs(np.linalg.norm(a - b, axis=1) - rest) / rest
        return float(vals.mean()), float(vals.max())

    def penetration(self, t=None):
        """(max, count) of capsule penetration at time t (default now).

        Penetration = radius + thickness - distance, over unpinned
        particles; <= 0 means clear.  After a Rust step this is ~0 by
        construction (projection is last); the pre-projection depth in
        ``last_stats`` is the honest contact-severity number.
        """
        caps = self.character.capsules(self.time if t is None else t)
        pts = self.positions[self.cols:]  # unpinned rows
        worst, count = -1e9, 0
        for cap in caps:
            ab = cap["b"] - cap["a"]
            denom = float(ab @ ab)
            u = np.clip(((pts - cap["a"]) @ ab) / denom, 0.0, 1.0) \
                if denom > 1e-14 else np.zeros(len(pts))
            closest = cap["a"] + np.outer(u, ab)
            dist = np.linalg.norm(pts - closest, axis=1)
            pen = cap["radius"] + self.thickness - dist
            worst = max(worst, float(pen.max()))
            count += int((pen > -0.002).sum())
        return worst, count

    def diagnostics(self):
        mean_s, max_s = self.strain()
        pen, near = self.penetration()
        hem = self.positions[-self.cols:].mean(axis=0)
        anchors = self.character.cape_anchors(self.time, self.cols)
        pin_err = float(np.linalg.norm(
            self.positions[:self.cols] - anchors, axis=1).max())
        return {
            "time": self.time, "backend": self.backend,
            "particles": self.particle_count,
            "mean_strain": mean_s, "max_strain": max_s,
            "kinetic_energy": float(0.5 * (self.mass / self.particle_count)
                                    * (self.velocities ** 2).sum()),
            "max_speed": float(np.linalg.norm(self.velocities, axis=1).max()),
            "penetration_max": pen, "near_contact_particles": near,
            "pin_anchor_error": pin_err,
            "hem_centre": [float(v) for v in hem],
            "bounds_min": [float(v) for v in self.positions.min(axis=0)],
            "bounds_max": [float(v) for v in self.positions.max(axis=0)],
            "finite": bool(np.all(np.isfinite(self.positions))),
        }

    # -- mesh ------------------------------------------------------------------
    def normals(self):
        acc = np.zeros_like(self.positions)
        tri = self.positions[self.faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for k in range(3):
            np.add.at(acc, self.faces[:, k], n)
        norm = np.linalg.norm(acc, axis=1, keepdims=True)
        return acc / np.where(norm < 1e-14, 1.0, norm)

    def mesh_data(self, double_sided=True):
        """(positions, normals, indices) numpy, Z-up, smooth normals."""
        faces = self.faces
        if double_sided:
            faces = np.concatenate([faces, faces[:, ::-1]], axis=0)
        return self.positions.copy(), self.normals(), faces.copy()

    def stripe_faces(self, bands=5, hem_rows=6):
        """Face indices split into vertical stripe bands + hem band.

        Returns list of (name, faces) with double-sided copies, for
        multi-material cape rendering (one material per stripe).
        """
        out = []
        face_col = np.zeros(len(self.faces), dtype=int)
        face_row = np.zeros(len(self.faces), dtype=int)
        # Faces were built cell by cell: 2 per cell, row-major cells.
        cells = (self.rows - 1) * (self.cols - 1)
        cell_r = np.repeat(np.arange(self.rows - 1), self.cols - 1)
        cell_c = np.tile(np.arange(self.cols - 1), self.rows - 1)
        face_row = np.repeat(cell_r, 2)
        face_col = np.repeat(cell_c, 2)
        assert len(face_row) == len(self.faces) == 2 * cells
        hem = face_row >= (self.rows - 1 - hem_rows)
        for b in range(bands):
            lo = b * (self.cols - 1) / bands
            hi = (b + 1) * (self.cols - 1) / bands
            mask = (~hem) & (face_col >= lo) & (face_col < hi)
            faces = self.faces[mask]
            out.append((f"stripe{b}",
                        np.concatenate([faces, faces[:, ::-1]], axis=0)))
        faces = self.faces[hem]
        out.append(("hem", np.concatenate([faces, faces[:, ::-1]], axis=0)))
        return out


def cape_on_character(cols=101, rows=101, speed=1.5, **kw):
    """One-liner: brisk-walking character + cape (101x101 = 10,201 verts)."""
    return CharacterCloth(character=LocomotionCharacter(speed=speed),
                          cols=cols, rows=rows, **kw)


def cheat_sheet():
    return (
        "wave16_a12cloth_character cheat sheet (Z-up, character faces +Y)\n"
        "  hero = cape_on_character(cols=101, rows=101, wind=(0.6,-3.2,0.25))\n"
        "  hero.step(1/60)                 advance character + cape together\n"
        "  frames = hero.bake(3.0, fps=60, snapshot_times=[0,1,2,3])\n"
        "  hero.diagnostics()              strain/KE/penetration/pin error\n"
        "  hero.mesh_data()                (positions, normals, indices)\n"
        "  hero.stripe_faces()             per-stripe faces for materials\n"
        "  hero.character.capsules(t)      animated bone colliders\n"
        "  hero.character.posed_meshes(t)  skinned character triangles\n"
        "  backend='fallback'              cloth.py sphere-chain path\n"
        "  iterations>=3 is the stable regime at 10k verts (measured)"
    )
