"""Wave21 A09 sub2/3 + A11 sub1/3/4/5/6 core (new files only).

A09: IK/FK switch (rigging.ik_fk_blend) whose weight is a scripted driver
with tuple + FModifier modifiers; scripted-driver errors raise DriverError
and leave state untouched; constraint stacks (TrackTo/CopyLocation/
StretchTo/FollowPath/Limit*) drive the hero pose objects.
A11: oriented-box (OBB) rigid bodies -- 15-axis SAT pair collision,
corner ground contacts with torque from contact offset, real inertia --
plus hinge/rope joints, swept CCD vs a thin static OBB, XPBD cloth pinned
to a moving rigid frame, wind+vortex force fields acting on cloth,
instanced debris particles and a light rigid panel together, and a
numpy scale bench (10k bodies / 100k particles).
Limits: pair contact point is the deepest corner (not a manifold);
scale bench bodies use sphere-proxy neighbour repulsion on a spatial
hash (the hero bodies are full OBB); cloth is one-way coupled (rigid
frame drives pins, cloth does not push back).
"""
from __future__ import annotations
import math, time
import numpy as np
from .rigging import humanoid
from .drivers import DriverSystem, Driver, DriverError
from .constraints import (ConstraintStack, TrackTo, CopyLocation, StretchTo,
                          FollowPath, LimitLocation, LimitRotation, Floor)
from .animation import LimitsModifier, GeneratorModifier
from .cloth import Cloth
from .force_fields import WindField, VortexField, sample_field

# ------------------------------------------------------------------ A09
def a09_evaluate(ik_weight_raw=1.4, charge=0.9, use_constraints=True,
                 frame=36.0):
    """Hero rig + drivers + constraints. Returns dict of evaluated truth."""
    arm = humanoid(height=3.2, name="hero")
    # FK pose: right arm down-forward, legs braced, spine twist
    arm.rotate("upper_arm.L", axis=(0, 1, 0), degrees=58)   # FK: arm down
    arm.rotate("forearm.L", axis=(0, 1, 0), degrees=18)
    arm.rotate("upper_arm.R", axis=(0, 1, 0), degrees=55)
    arm.rotate("forearm.R", axis=(0, 1, 0), degrees=25)
    arm.rotate("thigh.L", axis=(1, 0, 0), degrees=18)
    arm.rotate("thigh.R", axis=(1, 0, 0), degrees=-22)
    arm.rotate("shin.R", axis=(1, 0, 0), degrees=30)
    arm.rotate("chest", axis=(0, 0, 1), degrees=-14)
    fk_hand = arm.tail("forearm.L")
    # drivers: ik_weight scripted + scale/offset/clamp modifiers;
    # glow scripted + Limits FModifier; beacon_u generator FModifier
    state = {"Hero": {"location": (0, 0, 0), "rotation": (0, 0, 0),
                      "scale": (1, 1, 1),
                      "props": {"charge": charge, "ik_raw": ik_weight_raw,
                                "ik_weight": 0.0, "glow": 0.0}},
             "Head": {"location": (0, 0, 2.95), "rotation": (0, 0, 0),
                      "scale": (1, 1, 1), "props": {}},
             "Orb": {"location": (2.6, -0.6, 3.4), "rotation": (0, 0, 0),
                     "scale": (1, 1, 1), "props": {}},
             "Beacon": {"location": (0, 0, 0), "rotation": (0, 0, 0),
                        "scale": (1, 1, 1), "props": {"u": 0.0}},
             "Tether": {"location": (0.55, 0.35, 2.5), "rotation": (0, 0, 0),
                        "scale": (1, 1, 1), "props": {}},
             "HandL": {"location": fk_hand, "rotation": (0, 0, 0),
                       "scale": (1, 1, 1), "props": {}}}
    ds = DriverSystem([
        Driver("Hero.props.ik_weight", "raw", {"raw": "Hero.props.ik_raw"},
               modifiers=[("scale", 0.8), ("offset", 0.1),
                          ("clamp", 0.0, 1.0)]),
        Driver("Hero.props.glow", "1+3*charge",
               {"charge": "Hero.props.charge"},
               modifiers=[LimitsModifier(min_y=0.0, max_y=2.5)]),
        Driver("Beacon.props.u", "0", {},
               modifiers=[GeneratorModifier(coefficients=(0.05, 0.012))]),
    ])
    state = ds.evaluate(state, frame=frame, fps=24.0)
    w = state["Hero"]["props"]["ik_weight"]
    target = (0.98, -0.62, 3.02)          # orb held high, camera side (-Y)
    res = arm.ik_fk_blend("upper_arm.L", "forearm.L", target,
                          pole=(1.4, 1.2, 1.6), ik_weight=w)
    ik_hand = arm.tail("forearm.L")
    state["HandL"]["location"] = ik_hand
    state["Orb"]["location"] = target
    stacks = {
        "Beacon": ConstraintStack([FollowPath(
            [(-2.6, 1.4, 3.6), (-0.8, 1.8, 4.2), (1.2, 1.5, 3.9),
             (2.7, 0.9, 3.2)], offset_channel="Beacon.props.u",
            name="beacon_path", face=True)]),
        "Head": ConstraintStack([TrackTo("Beacon", name="head_track"),
                                 LimitRotation(z=(-70, 70),
                                               name="head_limits")]),
        "Orb": ConstraintStack([CopyLocation("HandL", name="orb_in_hand"),
                                Floor(target=0.35, name="orb_floor")]),
        "Tether": ConstraintStack([StretchTo("Beacon", rest_length=1.0,
                                             volume=0.4, name="tether")]),
        "Hero": ConstraintStack([LimitLocation(z=(0.0, 0.4),
                                               name="hero_floor_limit")]),
    }
    if use_constraints:
        for owner, stack in stacks.items():
            state = stack.evaluate(state, owner, frame=frame, fps=24.0)
    joints = {n: arm.head(n) for n in arm.names}
    joints.update({n + "_tail": arm.tail(n) for n in arm.names})
    return {"arm": arm, "state": state, "joints": joints, "ik_weight": w,
            "fk_hand": fk_hand, "ik_hand": ik_hand, "target": target,
            "ik_reached": bool(res.reached), "ik_end": res.end,
            "glow": state["Hero"]["props"]["glow"],
            "beacon_u": state["Beacon"]["props"]["u"],
            "constraint_names": {k: v.names for k, v in stacks.items()}}

def a09_driver_errors():
    """Scripted errors behave: raise DriverError, state untouched, mute ok."""
    out = {}
    base = {"Hero": {"location": (0, 0, 1), "rotation": (0, 0, 0),
                     "scale": (1, 1, 1), "props": {"x": 7.0, "d": 0.0}}}
    cases = {
        "div_zero": Driver("Hero.props.x", "1/d", {"d": "Hero.props.d"}),
        "sqrt_neg": Driver("Hero.props.x", "sqrt(d-1)",
                           {"d": "Hero.props.d"}),
        "nonfinite": Driver("Hero.props.x", "exp(9999)", {}),
    }
    for name, drv in cases.items():
        try:
            DriverSystem([drv]).evaluate(base, frame=0)
            out[name] = "NO-ERROR"
        except DriverError as e:
            out[name] = f"DriverError: {e}"
    out["state_untouched"] = base["Hero"]["props"]["x"] == 7.0
    try:
        Driver("Hero.props.x", "nope+1", {})
        out["unbound"] = "NO-ERROR"
    except DriverError as e:
        out["unbound"] = f"DriverError: {e}"
    try:
        Driver("Hero.props.x", "__import__('os')", {})
        out["injection"] = "NO-ERROR"
    except DriverError as e:
        out["injection"] = f"DriverError: {e}"
    muted = DriverSystem([Driver("Hero.props.x", "1/d",
                                 {"d": "Hero.props.d"}, mute=True)])
    out["muted_keeps_value"] = muted.evaluate(
        base, frame=0)["Hero"]["props"]["x"] == 7.0
    return out

# ------------------------------------------------------------------ A11 OBB
def rot_euler(rx, ry, rz):
    cx, sx = math.cos(math.radians(rx)), math.sin(math.radians(rx))
    cy, sy = math.cos(math.radians(ry)), math.sin(math.radians(ry))
    cz, sz = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

class OBB:
    def __init__(self, pos, size, euler=(0, 0, 0), vel=(0, 0, 0),
                 angvel=(0, 0, 0), mass=1.0, static=False, name="body",
                 friction=0.6, restitution=0.05, gravity_scale=1.0):
        self.pos = np.array(pos, float); self.half = np.array(size, float) / 2
        self.size = np.array(size, float); self.R = rot_euler(*euler)
        self.vel = np.array(vel, float); self.ang = np.array(angvel, float)
        self.mass = mass; self.static = static; self.name = name
        self.friction = friction; self.rest = restitution
        self.gscale = gravity_scale
        m, (sx, sy, sz) = mass, size
        self.inertia = np.array([m * (sy**2 + sz**2),
                                 m * (sx**2 + sz**2),
                                 m * (sx**2 + sy**2)]) / 12.0
    def corners(self):
        s = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1)
                      for c in (-1, 1)], float)
        return self.pos + (s * self.half) @ self.R.T
    def apply_impulse(self, j, point):
        if self.static: return
        self.vel += j / self.mass
        r = point - self.pos
        torque = np.cross(r, j)
        self.ang += self.R @ ((self.R.T @ torque) / self.inertia)
    def point_vel(self, point):
        return self.vel + np.cross(self.ang, point - self.pos)

def sat_obb(a: OBB, b: OBB):
    """15-axis SAT. Returns (penetration, axis a->b) or None."""
    axes = [a.R[:, i] for i in range(3)] + [b.R[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            c = np.cross(a.R[:, i], b.R[:, j]); n = np.linalg.norm(c)
            if n > 1e-6: axes.append(c / n)
    d = b.pos - a.pos; best = (1e9, None)
    for ax in axes:
        ra = float(np.sum(np.abs(a.R.T @ ax) * a.half))
        rb = float(np.sum(np.abs(b.R.T @ ax) * b.half))
        overlap = ra + rb - abs(float(d @ ax))
        if overlap < 0: return None
        if overlap < best[0]: best = (overlap, ax * (1 if d @ ax >= 0 else -1))
    return best

def swept_point_obb(p0, p1, obb: OBB, radius=0.0):
    """CCD: segment vs OBB (slab test in local frame). t in [0,1] or None."""
    o = obb.R.T @ (np.asarray(p0, float) - obb.pos)
    d = obb.R.T @ (np.asarray(p1, float) - np.asarray(p0, float))
    h = obb.half + radius; tmin, tmax, axis = 0.0, 1.0, -1
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if abs(o[i]) > h[i]: return None
        else:
            t1, t2 = (-h[i] - o[i]) / d[i], (h[i] - o[i]) / d[i]
            if t1 > t2: t1, t2 = t2, t1
            if t1 > tmin: tmin, axis = t1, i
            tmax = min(tmax, t2)
            if tmin > tmax: return None
    if axis < 0: return None
    n_local = np.zeros(3); n_local[axis] = -math.copysign(1, d[axis])
    return tmin, obb.R @ n_local

class World21:
    def __init__(self, ccd=True):
        self.bodies = []; self.ccd = ccd; self.time = 0.0
        self.ccd_hits = 0; self.max_pen = 0.0; self.contacts = 0
        self.field_accel = {}   # name -> accel vector (force fields)
        self.substeps = 2
    def add(self, body): self.bodies.append(body); return body
    def step(self, dt, substeps=None):
        substeps = self.substeps if substeps is None else substeps
        h = dt / substeps
        for _ in range(substeps):
            self.time += h
            for b in self.bodies:
                if b.static: continue
                acc = np.array([0, 0, -9.81 * b.gscale])
                acc = acc + self.field_accel.get(b.name, 0)
                b.vel += acc * h
                b.vel *= (1 - 0.02 * h); b.ang *= (1 - 0.15 * h)
                # CCD for fast bodies vs static OBBs before integrating
                speed = np.linalg.norm(b.vel)
                if self.ccd and speed * h > 0.04:
                    p1 = b.pos + b.vel * h
                    for s in self.bodies:
                        if not s.static: continue
                        hit = swept_point_obb(b.pos, p1, s,
                                              radius=float(min(b.half)))
                        if hit:
                            t, n = hit
                            b.pos = b.pos + b.vel * h * max(t - 0.01, 0)
                            vn = float(b.vel @ n)
                            if vn < 0:
                                b.vel -= (1 + max(b.rest, 0.35)) * vn * n
                            self.ccd_hits += 1
                            break
                    else:
                        b.pos = p1
                else:
                    b.pos += b.vel * h
                # integrate rotation (Rodrigues)
                w = b.ang; wn = np.linalg.norm(w)
                if wn > 1e-9:
                    k = w / wn; th = wn * h
                    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]],
                                  [-k[1], k[0], 0]])
                    b.R = (np.eye(3) + math.sin(th) * K
                           + (1 - math.cos(th)) * K @ K) @ b.R
                    b.R[:, 0] /= np.linalg.norm(b.R[:, 0])
                    b.R[:, 1] -= b.R[:, 0] * (b.R[:, 0] @ b.R[:, 1])
                    b.R[:, 1] /= np.linalg.norm(b.R[:, 1])
                    b.R[:, 2] = np.cross(b.R[:, 0], b.R[:, 1])
                self._ground(b)
            self._pairs(h)
    @staticmethod
    def _inv_mass_at(b, point, direction):
        if b.static: return 0.0
        r = point - b.pos
        rn = np.cross(r, direction)
        ang = b.R @ ((b.R.T @ rn) / b.inertia)
        return 1.0 / b.mass + float(direction @ np.cross(ang, r))
    def _ground(self, b):
        cs = b.corners(); low = cs[:, 2].min()
        if low < 0.02:
            if low < 0:
                self.max_pen = max(self.max_pen, -low); b.pos[2] -= low * 0.9
            for c in cs:
                if c[2] < 0.03:
                    pv = b.point_vel(c)
                    if pv[2] < 0:
                        rest = b.rest if pv[2] < -1.0 else 0.0
                        jn = -(1 + rest) * pv[2] / max(
                            self._inv_mass_at(b, c, np.array([0,0,1.0])), 1e-9)
                        b.apply_impulse(np.array([0, 0, jn / 2]), c)
                        pv = b.point_vel(c)
                        jt = -pv[:2] * b.friction * b.mass / 4
                        b.apply_impulse(np.array([jt[0], jt[1], 0]), c)
                        self.contacts += 1
            if np.linalg.norm(b.vel) < 0.3 and np.linalg.norm(b.ang) < 0.3:
                b.vel *= 0.6; b.ang *= 0.6
    def _pairs(self, h=1/120):
        bs = self.bodies
        aabb = [np.abs(b.R) @ b.half for b in bs]
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                if a.static and b.static: continue
                if np.any(np.abs(a.pos - b.pos) > aabb[i] + aabb[j]):
                    continue
                hit = sat_obb(a, b)
                if not hit: continue
                pen, axis = hit; self.contacts += 1
                self.max_pen = max(self.max_pen, pen)
                wa = 0 if a.static else 1 / a.mass
                wb = 0 if b.static else 1 / b.mass
                if wa + wb == 0: continue
                a.pos -= axis * max(pen-0.005,0) * 0.8 * wa / (wa + wb)
                b.pos += axis * max(pen-0.005,0) * 0.8 * wb / (wa + wb)
                # contact manifold: every corner of each box inside the
                # other (face contact = 4 points, torque-stable)
                pts = []
                for src, dst in ((a, b), (b, a)):
                    local = (src.corners() - dst.pos) @ dst.R
                    inside = np.all(np.abs(local) <= dst.half + 0.02, axis=1)
                    pts.extend(src.corners()[inside])
                if not pts:
                    ca = a.corners()
                    pts = [ca[int(np.argmax((ca - b.pos) @ axis))]]
                bias = min(0.25 * max(pen - 0.005, 0.0) / h, 1.5)
                for _ in range(3):
                    for point in pts:
                        rv = b.point_vel(point) - a.point_vel(point)
                        vn = float(rv @ axis)
                        if vn < bias:
                            rest = min(a.rest, b.rest) if vn < -1.0 else 0.0
                            denom = (self._inv_mass_at(a, point, axis)
                                     + self._inv_mass_at(b, point, axis))
                            jimp = max((bias - (1 + rest) * min(vn, 0.0)
                                        - max(vn, 0.0))
                                       / max(denom, 1e-9), 0.0) / len(pts)
                            a.apply_impulse(-axis * jimp, point)
                            b.apply_impulse(axis * jimp, point)
                            rv = b.point_vel(point) - a.point_vel(point)
                            vt = rv - float(rv @ axis) * axis
                            if np.linalg.norm(vt) > 1e-6:
                                td = vt / np.linalg.norm(vt)
                                denom_t = (self._inv_mass_at(a, point, td)
                                           + self._inv_mass_at(b, point, td))
                                jt = min(np.linalg.norm(vt)
                                         / max(denom_t, 1e-9),
                                         0.6 * jimp * len(pts)) / len(pts)
                                a.apply_impulse(td * jt, point)
                                b.apply_impulse(-td * jt, point)

# ------------------------------------------------------------- A11 scene
def build_a11(ccd=True, seed=7):
    """OBB stack/tumble + hinge crane + rope crate + CCD shot + cloth
    banner on the rigid frame + wind/vortex debris instances."""
    rng = np.random.default_rng(seed)
    w = World21(ccd=ccd); refs = {"crates": []}
    # OBB stack built in a yawed frame (face-to-face, still oriented boxes)
    yaw = math.radians(16); cy, sy = math.cos(yaw), math.sin(yaw)
    for layer in range(4):
        for k in range(3 - (layer == 3)):
            lx, ly = -1.05 + k * 1.04 + (0.18 if layer % 2 else 0), 0.0
            refs["crates"].append(w.add(OBB(
                (-2.7 + lx * cy - ly * sy, 0.95 + lx * sy + ly * cy,
                 0.51 + layer * 1.02), (1, 1, 1),
                euler=(0, 0, 16 + layer * 3), mass=2.0, friction=0.9,
                name=f"stack{layer}_{k}")))
    for i, (x, z, e) in enumerate([(-0.6, 0.25, (8, 4, 24)),
                                   (-0.2, 0.72, (-6, 10, -18)),
                                   (0.25, 0.25, (0, -8, 41))]):
        refs["crates"].append(w.add(OBB((x, -1.7, z + 0.6), (1.7, 0.5, 0.42),
                                        euler=e, mass=1.2, name=f"plank{i}")))
    # thin static wall for CCD
    refs["wall"] = w.add(OBB((3.9, -0.9, 1.9), (0.08, 3.2, 3.8),
                             euler=(0, 0, 12), static=True, name="thin_wall"))
    # hinge crane: kinematic arm angle driven, rope crate dynamic OBB
    refs["pivot"] = np.array([0.9, 1.15, 4.3]); refs["arm_len"] = 2.2
    refs["hook"] = w.add(OBB((2.5, 1.15, 2.3), (0.85, 0.85, 0.85),
                             euler=(10, 0, 20), mass=1.5, name="hook_crate"))
    refs["panel"] = w.add(OBB((1.55, -3.0, 1.65), (1.0, 0.07, 1.35),
                              euler=(0, 0, -15), mass=0.35, name="wind_panel"))
    # cloth banner pinned to a rigid bar that sways with the crane angle
    cloth = Cloth(width=3.0, height=1.6, cols=21, rows=13,
                  at=(0.35, 2.35, 3.05), wind=(0, 0, 0), ripple=0.03,
                  name="banner")
    cloth.pin_edge("top"); refs["cloth"] = cloth
    refs["cloth_top0"] = [cloth.positions[cloth.index(c, 0)]
                          for c in range(cloth.cols)]
    # debris particle instances (rendered as shaded oriented boxes)
    n = 280
    refs["debris_pos"] = np.column_stack([
        rng.uniform(-3.6, 3.4, n), rng.uniform(-2.8, 1.6, n),
        rng.uniform(0.3, 3.6, n)])
    refs["debris_vel"] = rng.normal(0, 0.4, (n, 3)) + [0.8, 0, 1.2]
    refs["debris_size"] = rng.uniform(0.11, 0.27, n)
    refs["debris_rot"] = rng.uniform(0, 360, (n, 3))
    refs["debris_spin"] = rng.normal(0, 90, (n, 3))
    refs["fields"] = [WindField(direction=(1, -0.25, 0.12), strength=5.0),
                      VortexField(center=(0.4, -0.6, 0.4), strength=7.0)]
    refs["bullet"] = None
    return w, refs

def step_a11(w, refs, dt, t):
    """One composed step: fields -> rigid panel + cloth + debris; crane
    hinge drives rope crate + cloth pins; CCD inside World21.step."""
    fields = refs["fields"]
    # wind accel on light rigid panel (sampled field, not a constant)
    acc = sample_field(fields, [tuple(refs["panel"].pos)], time=t)
    w.field_accel["wind_panel"] = np.asarray(acc[0], float) * 0.55
    w.step(dt)
    # hinge crane angle + rope constraint on hook crate
    ang = math.radians(-38 + 26 * math.sin(t * 0.9))
    tip = refs["pivot"] + refs["arm_len"] * np.array(
        [math.cos(ang), 0, math.sin(ang)])
    refs["arm_tip"] = tip; refs["crane_deg"] = math.degrees(ang)
    hook = refs["hook"]; d = hook.pos - tip; dist = np.linalg.norm(d)
    rope_len = 1.85
    if dist > rope_len:
        hook.pos = tip + d / dist * rope_len
        vr = float(hook.vel @ (d / dist))
        if vr > 0: hook.vel -= vr * (d / dist)
    refs["rope_len"] = float(np.linalg.norm(hook.pos - tip))
    # wind panel hangs from a rigid anchor (hinge/rope joint)
    panel, anchor = refs["panel"], np.array([1.55, -3.0, 2.55])
    d = panel.pos - anchor; dist = np.linalg.norm(d)
    if dist > 1.05:
        panel.pos = anchor + d / dist * 1.05
        vr = float(panel.vel @ (d / dist))
        if vr > 0: panel.vel -= vr * (d / dist)
    # cloth: pins follow rigid bar sway; wind sampled at cloth centre
    sway = np.array([0.35 * math.sin(t * 0.9), 0, 0.12 * math.sin(t * 1.7)])
    cloth = refs["cloth"]
    for c in range(cloth.cols):
        p0 = np.array(refs["cloth_top0"][c]) + sway
        cloth.move_pin(cloth.index(c, 0), tuple(p0))
    centre = np.mean(cloth.positions, axis=0)
    wacc = np.asarray(sample_field(fields, [tuple(centre)], time=t)[0], float)
    cloth.wind = tuple(wacc * 1.6)
    cloth.step(dt, substeps=10)
    # debris instances advected by same fields + gravity + ground bounce
    pos, vel = refs["debris_pos"], refs["debris_vel"]
    acc = np.asarray(sample_field(fields, [tuple(p) for p in pos[::7]],
                                  time=t), float)
    acc_full = np.repeat(acc, 7, axis=0)[:len(pos)]
    vel += (acc_full * 0.9 + [0, 0, -5.2]) * dt
    vel *= (1 - 0.45 * dt); pos += vel * dt
    low = pos[:, 2] < refs["debris_size"] / 2
    pos[low, 2] = refs["debris_size"][low] / 2
    vel[low, 2] = np.abs(vel[low, 2]) * 0.45
    vel[low, :2] *= 0.8
    settled = low & (np.linalg.norm(vel, axis=1) < 0.35)
    idx = np.where(settled)[0][::3]          # emitter recycles instances
    if len(idx):
        pos[idx] = np.column_stack([np.full(len(idx), -2.6),
                                    np.full(len(idx), -1.2),
                                    np.full(len(idx), 0.45)])
        vel[idx] = np.column_stack([np.full(len(idx), 1.6),
                                    np.zeros(len(idx)),
                                    np.full(len(idx), 3.4)])
    refs["debris_rot"] += refs["debris_spin"] * dt
    return refs

def fire_bullet(w, refs):
    b = w.add(OBB((-1.2, -0.9, 2.6), (0.22, 0.22, 0.22), euler=(20, 30, 0),
                  vel=(120, 0, 0), mass=0.4, gravity_scale=0,
                  restitution=0.4, name="bullet"))
    refs["bullet"] = b; return b

# ------------------------------------------------------------- scale bench
def scale_bench(n_bodies=10_000, n_particles=100_000, steps=60, dt=1/60):
    """10k bodies (spatial-hash neighbour repulsion + ground) and 100k
    particles (vortex + gravity + ground), numpy, timed."""
    rng = np.random.default_rng(3); t0 = time.perf_counter()
    side = int(math.ceil(n_bodies ** (1/3)))
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3), -1).reshape(-1, 3)
    pos = grid[:n_bodies].astype(float) * 0.55 + [0, 0, 0.3]
    pos += rng.normal(0, 0.02, pos.shape)
    vel = np.zeros_like(pos); radius = 0.24
    for _ in range(steps):
        vel[:, 2] -= 9.81 * dt; pos += vel * dt
        low = pos[:, 2] < radius
        pos[low, 2] = radius; vel[low, 2] = np.abs(vel[low, 2]) * 0.3
        vel[low, :2] *= 0.9
        # spatial hash neighbour repulsion (cell = diameter)
        cell = np.floor(pos / (2 * radius)).astype(np.int64)
        key = (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) \
            ^ (cell[:, 2] * 83492791)
        order = np.argsort(key); ks = key[order]
        same = ks[1:] == ks[:-1]
        i, j = order[:-1][same], order[1:][same]
        d = pos[i] - pos[j]; dist = np.linalg.norm(d, axis=1) + 1e-9
        push = np.clip(2 * radius - dist, 0, None) / dist * 0.5
        np.add.at(pos, i, d * push[:, None]); np.add.at(pos, j, -d * push[:, None])
        low = pos[:, 2] < radius; pos[low, 2] = radius
    bodies_s = time.perf_counter() - t0
    assert np.isfinite(pos).all() and pos[:, 2].min() >= radius - 0.05
    t1 = time.perf_counter()
    p = rng.uniform([-6, -6, 0.2], [6, 6, 5], (n_particles, 3))
    v = rng.normal(0, 0.5, (n_particles, 3))
    for _ in range(steps):
        r = p - [0, 0, 0.4]
        vortex = np.stack([-r[:, 1], r[:, 0], np.full(len(p), 0.6)], 1)
        vortex /= (np.linalg.norm(r, axis=1, keepdims=True) + 0.5)
        v += (vortex * 6.0 + [0, 0, -9.81]) * dt; v *= (1 - 0.2 * dt)
        p += v * dt
        low = p[:, 2] < 0.05
        p[low, 2] = 0.05; v[low, 2] = np.abs(v[low, 2]) * 0.5
    particles_s = time.perf_counter() - t1
    assert np.isfinite(p).all()
    return {"bodies": n_bodies, "particles": n_particles, "steps": steps,
            "bodies_s": round(bodies_s, 3), "particles_s": round(particles_s, 3),
            "body_min_z": round(float(pos[:, 2].min()), 3),
            "body_max_speed": round(float(np.linalg.norm(vel, axis=1).max()), 3),
            "particle_min_z": round(float(p[:, 2].min()), 3)}
