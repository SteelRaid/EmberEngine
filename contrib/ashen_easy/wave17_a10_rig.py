"""Wave17 A10: facial shape keys + drivers, IK limits/pole/FK-blend +
constraints, Action/NLA hero -- the A10 remainder after wave16.

Wave16 (``wave16_rig_character``) flipped A10 sub1 (skinned + shape-keyed
character, 2.4 s NLA take).  It left, per CHECKPOINT-WAVE16: sub2 hero
close-up (face too small), sub3 IK limits/pole/corrective (pole +
corrective yes, joint limits absent).  This module is the layer that
closes those two bundles on the same character, using the real
``drivers`` / ``constraints`` / ``animation`` / ``rigging`` primitives --
nothing re-implemented:

    from wave17_a10_rig import build_character17, make_nla17
    hero = build_character17()          # wave16 body + jaw/teeth/tongue/lips
    nla = make_nla17(hero)              # 3.0 s: gait + face + arm IK/FK + flex
    frame = hero.evaluate(1.5, nla)     # shapes/ik/limits/drivers/constraints
    meshes = hero.posed_meshes(1.5, nla)

What is new vs wave16
---------------------
* Facial rig: 6 new shape keys on top of flex/breathe/smile/blink --
  ``jaw_open`` (jaw + lower teeth + tongue rotate about the jaw pivot),
  ``brow_raise`` / ``brow_frown``, ``cheek_puff``, ``lip_pucker``,
  ``squint`` -- plus jaw/teeth/tongue/lip geometry so an open mouth
  shows teeth and tongue, not a hole.  10 shape keys total.
* Drivers (``ashen_easy.drivers.DriverSystem``, scripted expressions):
  jaw control rotation -> ``jaw_open``; bipolar brow control ->
  raise/frown; smile control -> ``smile`` and, chained off the driven
  smile, ``cheek_puff`` + Duchenne ``squint``; measured elbow flexion
  -> corrective ``flex``.  Driven values replace/max with keyed shape
  channels as documented in ``evaluate``.
* IK joint limits: ``solve_ik_limited`` clamps elbow/knee flexion to an
  anatomical range by clamping the reach distance (law of cosines)
  before the analytic 2-bone solve, so pole side and bone lengths are
  preserved and an over-folded target honestly reports ``limited`` and
  its remaining distance instead of folding through the joint.
  Animated pole channels (``pole:<chain>:<xyz>``) and IK/FK blend
  (``ikw:<chain>``) are keyable in Actions/NLA.
* Constraints (``ashen_easy.constraints.ConstraintStack``, evaluated in
  stack order on the channel state before posing): gaze ``TrackTo`` ->
  head ``LimitRotation``; hips ``LimitLocation``; foot-target
  ``Floor``; hand-target ``LimitDistance`` from the shoulder (no
  full-extension snap).  Every clamp is reported in
  ``frame["constraints"]`` -- silent clamping would hide rig errors.
* Action/NLA: facial Action (F-curves on ctrl channels) + arm IK/FK
  Clip + wave16 locomotion/flex/blink, 3.0 s take.

Channels (wave16 channels plus):
    ctrl:jaw            jaw control rotation, degrees (driver source)
    ctrl:smile          smile control 0..1 (driver source)
    ctrl:brow           brow control -1 (frown) .. +1 (raise)
    ctrl:gaze:<xyz>     gaze target point, metres
    ctrl:gaze_w         gaze TrackTo influence 0..1 (default 0)
    pole:<chain>:<xyz>  IK pole point, metres (default: wave16 poles)
    shape:<10 keys>     direct shape sliders (see driver rules)

Honest limits: procedural character (same as wave16, not an imported
asset -- A10 sub6 external rigged glTF/FBX still open), 8.7k-vert class
mesh (sub4 100k still open), analytic 2-bone IK with flexion limits
only (no per-axis Euler limits / twist limits), shoulder point for
LimitDistance is the rest shoulder (chest sway moves it ~cm), facial
deltas are hand-authored falloffs, not FACS blendshape capture.
No GUI, no 2D.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))          # flat mods
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # ashen_easy pkg

from animation import Action, Clip, FCurve, Layer, Mixer, Strip, Track  # noqa: E402
from rigging import (ShapeKeys, _mat3_mul, _mat3_vec, _mat4_rot,  # noqa: E402
                     _q_arc, _q_slerp, _q_to_mat3)
from wave16_rig_character import (IK_CHAINS, Character, _MeshBuilder,  # noqa: E402
                                  _mul, _smoothstep, make_actions)
from ashen_easy.constraints import (ConstraintStack, Floor,  # noqa: E402
                                    LimitDistance, LimitLocation,
                                    LimitRotation, TrackTo)
from ashen_easy.drivers import DriverSystem  # noqa: E402

__all__ = [
    "Character17", "build_character17", "make_actions17", "make_nla17",
    "channel_names17", "solve_ik_limited", "flexion_degrees",
    "make_drivers", "cheat_sheet", "DURATION17", "SHAPE_KEYS17",
    "FACIAL_KEYS", "PARTS17", "IK_LIMITS",
]

DURATION17 = 3.0                       # seconds of hero motion (>= 2 s)
FACIAL_KEYS = ("jaw_open", "brow_raise", "brow_frown", "cheek_puff",
               "lip_pucker", "squint")
SHAPE_KEYS17 = ("flex", "breathe", "smile", "blink") + FACIAL_KEYS
PARTS17 = ("skin", "shirt", "pants", "shoes", "hair", "eyes", "mouth",
           "teeth", "tongue", "lips", "eyewhite")
# chain -> (min flexion deg, max flexion deg); 0 = straight limb.
IK_LIMITS = {
    "hand.L": (4.0, 148.0), "hand.R": (4.0, 148.0),     # elbows
    "foot.L": (2.0, 138.0), "foot.R": (2.0, 138.0),     # knees
}
_AXES = ("x", "y", "z")
_AXIS_VEC = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
_CTRL_SCALARS = ("jaw", "smile", "brow", "gaze_w")


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(a):
    n = math.sqrt(_dot(a, a))
    if n < 1e-12:
        raise ValueError(f"zero-length direction {a!r}")
    return _mul(a, 1.0 / n)


def flexion_degrees(root_head, mid_head, mid_tail):
    """Elbow/knee flexion: 0 deg straight, growing as the joint folds."""
    upper = _unit(_sub(mid_head, root_head))
    fore = _unit(_sub(mid_tail, mid_head))
    return math.degrees(math.acos(min(1.0, max(-1.0, _dot(upper, fore)))))


def _solve_ik_fast(armature, root, mid, target, pole, blend, posed):
    """Analytic 2-bone IK identical to ``Armature.solve_ik`` but reusing
    the caller's posed snapshot and composing the mid-bone rotation
    analytically (2 matrix evaluations instead of 4+).  Verified against
    ``Armature.solve_ik`` in the wave17 tests.  Returns (end, elbow)."""
    a, b, c = posed[root].head, posed[mid].head, posed[mid].tail
    l1 = armature.bone(root).length
    l2 = armature.bone(mid).length
    to_target = _sub(target, a)
    dist = math.sqrt(_dot(to_target, to_target))
    if dist < 1e-12:
        direction = _unit(_sub(c, a))
    else:
        direction = _mul(to_target, 1.0 / dist)
    reach = min(max(dist, abs(l1 - l2)), l1 + l2) or 1e-9
    end_want = tuple(a[i] + direction[i] * reach for i in range(3))
    proj = (l1 * l1 + reach * reach - l2 * l2) / (2.0 * reach)
    height = math.sqrt(max(l1 * l1 - proj * proj, 0.0))
    pole_vec = _sub(pole, a) if pole is not None else _sub(b, a)
    perp = _sub(pole_vec, _mul(direction, _dot(pole_vec, direction)))
    if math.sqrt(_dot(perp, perp)) < 1e-9:
        for ref in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
            perp = _sub(ref, _mul(direction, _dot(ref, direction)))
            if math.sqrt(_dot(perp, perp)) > 1e-9:
                break
    elbow_want = tuple(a[i] + direction[i] * proj
                       + _unit(perp)[i] * height for i in range(3))
    before = {n: armature._pose[n][0] for n in (root, mid)}
    before_loc = {n: armature._pose[n][1] for n in (root, mid)}
    # Root: arc current upper-arm direction onto a->elbow.
    arc1 = _q_to_mat3(_q_arc(_unit(_sub(b, a)), _unit(_sub(elbow_want, a))))
    armature._set_pose_from_world(
        root, _mat3_mul(arc1, _mat4_rot(posed[root].matrix)), a)
    # Mid: after the root arc its direction is arc1 @ (c-b); arc that
    # onto elbow->end and compose with its arc1-rotated world rotation.
    mid_dir_now = _mat3_vec(arc1, _sub(c, b))
    arc2 = _q_to_mat3(_q_arc(_unit(mid_dir_now),
                             _unit(_sub(end_want, elbow_want))))
    mid_rot_now = _mat3_mul(arc1, _mat4_rot(posed[mid].matrix))
    armature._set_pose_from_world(
        mid, _mat3_mul(arc2, mid_rot_now), elbow_want)
    if blend < 1.0:
        for name in (root, mid):
            solved_q, solved_loc = armature._pose[name]
            armature._pose[name] = [
                _q_slerp(before[name], solved_q, blend),
                tuple(before_loc[name][i]
                      + blend * (solved_loc[i] - before_loc[name][i])
                      for i in range(3))]
        ev = armature.evaluate()
        return ev[mid].tail, ev[mid].head
    return end_want, elbow_want


def solve_ik_limited(armature, root, mid, target, pole=None, blend=1.0,
                     min_flexion=0.0, max_flexion=180.0, posed=None):
    """2-bone IK with joint flexion limits (Blender IK limit style).

    Reach is clamped to the distance band the flexion range allows
    (reach^2 = l1^2 + l2^2 + 2*l1*l2*cos(flexion)) and the target is
    rescaled along its own direction, so the pole side, bone lengths
    and root position are untouched.  Returns a dict: the underlying
    IKResult fields plus flexion before/after, whether the limit
    engaged, and the constrained target actually solved for.  When a
    limit engages the end effector will *not* reach the raw target --
    ``distance`` says by how much.  ``blend`` mixes with the prior (FK)
    pose exactly like ``Armature.solve_ik`` / ``ik_fk_blend``.
    """
    if not (0.0 <= float(min_flexion) <= float(max_flexion) <= 180.0):
        raise ValueError(f"bad flexion limits {min_flexion}..{max_flexion}")
    ev = posed if posed is not None else armature.evaluate()
    a = ev[root].head
    flexion_before = flexion_degrees(a, ev[mid].head, ev[mid].tail)
    l1 = armature.bone(root).length
    l2 = armature.bone(mid).length

    def reach_for(flex_deg):
        return math.sqrt(max(l1 * l1 + l2 * l2 + 2.0 * l1 * l2
                             * math.cos(math.radians(flex_deg)), 0.0))

    reach_lo, reach_hi = reach_for(max_flexion), reach_for(min_flexion)
    to_target = _sub(tuple(float(c) for c in target), a)
    dist = math.sqrt(_dot(to_target, to_target))
    limited = dist < reach_lo - 1e-9 or dist > reach_hi + 1e-9
    if dist < 1e-12:
        direction = _unit(_sub(ev[mid].tail, a))
        constrained = tuple(a[i] + direction[i] * reach_lo for i in range(3))
    elif limited:
        reach = min(max(dist, reach_lo), reach_hi)
        constrained = tuple(a[i] + to_target[i] / dist * reach
                            for i in range(3))
    else:
        constrained = tuple(float(c) for c in target)
    if posed is not None:
        end, elbow = _solve_ik_fast(armature, root, mid, constrained,
                                    pole, blend, posed)
    else:
        result = armature.solve_ik(root, mid, constrained, pole=pole,
                                   blend=blend)
        end, elbow = result.end, result.elbow
    # Root head never moves in 2-bone IK; elbow/end come from the solve,
    # so no second full armature evaluation is needed.
    flexion_after = flexion_degrees(a, elbow, end)
    return {"target": tuple(float(c) for c in target),
            "constrained_target": constrained,
            "end": end, "elbow": elbow,
            "distance": math.dist(end, tuple(float(c) for c in target)),
            "distance_constrained": math.dist(end, constrained),
            "reached": math.dist(end,
                                 tuple(float(c) for c in target)) <= 1e-6,
            "limited": bool(limited), "blend": float(blend),
            "flexion_before_deg": flexion_before,
            "flexion_deg": flexion_after,
            "flexion_limits_deg": (float(min_flexion), float(max_flexion))}


def make_drivers():
    """The facial/corrective driver system (scripted expressions).

    Sources are control objects in the driver state; targets are
    ``Face.props.<shape>``.  cheek_puff and squint chain off the driven
    smile (dependency order is the DriverSystem's job, cycle-checked).
    """
    ds = DriverSystem()
    ds.add("Face.props.jaw_open", "clamp(jaw / 28.0, 0.0, 1.0)",
           variables={"jaw": "JawCtrl.rotation.x"})
    ds.add("Face.props.smile", "clamp(amount, 0.0, 1.0)",
           variables={"amount": "SmileCtrl.props.amount"})
    ds.add("Face.props.cheek_puff", "clamp(0.45 * s * s, 0.0, 1.0)",
           variables={"s": "Face.props.smile"})
    ds.add("Face.props.squint", "clamp((s - 0.72) / 0.28, 0.0, 1.0) * 0.45",
           variables={"s": "Face.props.smile"})
    ds.add("Face.props.brow_raise", "clamp(brow, 0.0, 1.0)",
           variables={"brow": "BrowCtrl.props.amount"})
    ds.add("Face.props.brow_frown", "clamp(-brow, 0.0, 1.0)",
           variables={"brow": "BrowCtrl.props.amount"})
    ds.add("Face.props.flex", "clamp((flexion - 25.0) / 85.0, 0.0, 1.0)",
           variables={"flexion": "ElbowCtrl.props.flexion"})
    return ds


class Character17(Character):
    """Wave16 character + facial geometry/keys, drivers, IK limits,
    constraint stack.  ``evaluate`` signature matches wave16."""

    def __init__(self, height=1.8):
        super().__init__(height)
        self._add_facial_geometry()
        self.shape_keys = self._build_shape_keys17()
        self._part_faces = {part: [f[:3] for f in self.faces
                                   if f[3] == part] for part in PARTS17}
        self._np = None
        self.drivers = make_drivers()

    # -- facial geometry --------------------------------------------------
    def _add_facial_geometry(self):
        """Append jaw / teeth / tongue / lips to the wave16 mesh.

        Rebuilds through a fresh _MeshBuilder seeded with the existing
        vertices/faces/weights/meta so indices stay stable for the
        wave16 shape deltas.
        """
        h, s = self.height, self.height / 1.8
        head_c = (0.0, 0.0, 0.933 * h)
        m = _MeshBuilder()
        m.vertices = list(self.vertices)
        m.faces = list(self.faces)
        m.weights = list(self.weights)
        m.meta = list(self.meta)
        head_w = lambda t: {"head": 1.0}  # noqa: E731
        # Jaw/chin mass: overlaps the lower head sphere, chin forward.
        m.sphere((0.0, -0.012 * s, head_c[2] - 0.112 * s),
                 (0.060 * s, 0.066 * s, 0.042 * s), "skin",
                 {"head": 1.0}, "head", sides=22, rows=14, tag="jaw")
        # Teeth: upper fixed to skull, lower rides the jaw.  Slightly
        # behind the mouth tube (y=0.104s) so they read when it opens.
        m.sphere((0.0, 0.078 * s, head_c[2] - 0.058 * s),
                 (0.026 * s, 0.009 * s, 0.009 * s), "teeth",
                 {"head": 1.0}, "head", sides=16, rows=8, tag="teeth_upper")
        m.sphere((0.0, 0.076 * s, head_c[2] - 0.080 * s),
                 (0.023 * s, 0.008 * s, 0.008 * s), "teeth",
                 {"head": 1.0}, "head", sides=16, rows=8, tag="teeth_lower")
        m.sphere((0.0, 0.058 * s, head_c[2] - 0.090 * s),
                 (0.023 * s, 0.034 * s, 0.009 * s), "tongue",
                 {"head": 1.0}, "head", sides=16, rows=10, tag="tongue")
        # Lip rows: small spheres along the mouth arc (upper/lower), so
        # smile/pucker/jaw deltas have real lip geometry to move.
        for row, dz, tag in ((0.0075, 0.0075, "lip_upper"),
                             (-0.0085, -0.0085, "lip_lower")):
            for i in range(7):
                u = i / 6.0 * 2.0 - 1.0                # -1..1 across mouth
                m.sphere((u * 0.033 * s, (0.100 - 0.010 * u * u) * s,
                          head_c[2] - 0.062 * s + dz * s
                          + 0.004 * s * u * u),
                         (0.0080 * s, 0.005 * s, 0.0045 * s), "lips",
                         {"head": 1.0}, "head", sides=10, rows=7, tag=tag)
        for side, sign in (("L", 1.0), ("R", -1.0)):
            eye_c = (sign * 0.040 * s, 0.104 * s, head_c[2] + 0.022 * s)
            m.sphere((eye_c[0], 0.106 * s, eye_c[2]),
                     (0.0185 * s, 0.015 * s, 0.014 * s),
                     "eyewhite", {"head": 1.0}, "head", sides=16, rows=10,
                     tag=f"eyewhite.{side}")
            m.sphere((eye_c[0], 0.119 * s, eye_c[2]),
                     (0.0085 * s, 0.005 * s, 0.0085 * s), "eyes",
                     {"head": 1.0}, "head", sides=12, rows=8,
                     tag=f"iris.{side}")
        self.vertices, self.faces = m.vertices, m.faces
        self.weights, self.meta = m.weights, m.meta
        self.normals = m.normals()

    def _build_shape_keys17(self):
        h, s = self.height, self.height / 1.8
        head_cz = 0.933 * h
        n_old = len(self.shape_keys.base)
        keys = ShapeKeys(self.vertices)
        # Wave16 keys: old deltas, zero on the new facial verts -- except
        # smile, which also lifts the lip corners.
        for name in ("flex", "breathe", "smile", "blink"):
            target = self.shape_keys.target(name)
            deltas = [_sub(target[i], self.vertices[i])
                      if i < n_old else (0.0, 0.0, 0.0)
                      for i in range(len(self.vertices))]
            if name == "smile":
                for i in range(len(self.vertices)):
                    pos, meta = self.vertices[i], self.meta[i]
                    if meta["tag"] in ("lip_upper", "lip_lower"):
                        corner = (abs(pos[0]) / (0.036 * s)) ** 2
                        deltas[i] = (0.0, 0.004 * s, 0.013 * s * corner)
                    elif meta["part"] == "mouth":
                        corner = (abs(pos[0]) / (0.036 * s)) ** 2
                        deltas[i] = (0.0, 0.004 * s, 0.013 * s * corner)
            if name == "blink":
                eye_z = head_cz + 0.022 * s
                for i in range(n_old, len(self.vertices)):
                    pos, meta = self.vertices[i], self.meta[i]
                    if meta["part"] in ("eyes", "eyewhite"):
                        deltas[i] = (0.0, 0.002 * s,
                                     -(pos[2] - eye_z) * 0.92)
            lo, hi = self.shape_keys.slider_range(name)
            keys.add_delta(name, deltas, slider_min=lo, slider_max=hi)
        # New facial keys, authored by tag/position falloffs.
        jaw_pivot = (0.0, -0.010 * s, head_cz - 0.038 * s)
        jaw_ang = math.radians(-30.0)          # chin down + back
        cos_a, sin_a = math.cos(jaw_ang), math.sin(jaw_ang)
        deltas = {name: [] for name in FACIAL_KEYS}
        for pos, meta in zip(self.vertices, self.meta):
            part, bone, tag = meta["part"], meta["bone"], meta["tag"]
            x, y, z = pos
            # jaw_open: rigid rotation about the jaw pivot for jaw parts,
            # partial falloff for lower-front head skin.
            w = 0.0
            if tag in ("jaw", "teeth_lower", "tongue", "lip_lower"):
                w = 1.0
            elif part == "mouth":
                w = 0.55
            elif part == "skin" and bone == "head" and y > 0.02 * s \
                    and z < head_cz - 0.055 * s:
                w = 0.45 * _smoothstep((head_cz - 0.055 * s - z)
                                       / (0.07 * s))
            if w:
                ry, rz = y - jaw_pivot[1], z - jaw_pivot[2]
                deltas["jaw_open"].append(
                    (0.0, w * (ry * cos_a - rz * sin_a - ry),
                     w * (ry * sin_a + rz * cos_a - rz)))
            else:
                deltas["jaw_open"].append((0.0, 0.0, 0.0))
            # Brows: hair verts in front of the hair-cap surface (y>0.09s
            # is past the cap sphere, only brow tubes live there).
            is_brow = part == "hair" and y > 0.090 * s
            inner = 1.0 - min(abs(x) / (0.066 * s), 1.0) if is_brow else 0.0
            deltas["brow_raise"].append(
                (0.0, 0.007 * s, 0.011 * s) if is_brow else (0.0, 0.0, 0.0))
            deltas["brow_frown"].append(
                (-x * 0.38 * (0.4 + 0.6 * inner), 0.003 * s,
                 -0.013 * s * (0.45 + 0.55 * inner))
                if is_brow else (0.0, 0.0, 0.0))
            # cheek_puff: cheek skin balloons out/forward.
            if part == "skin" and bone == "head" and abs(x) > 0.035 * s \
                    and y > 0.025 * s and head_cz - 0.10 * s < z < head_cz:
                g = math.exp(-(((z - (head_cz - 0.055 * s))
                                / (0.045 * s)) ** 2))
                deltas["cheek_puff"].append(
                    (math.copysign(0.013 * s * g, x), 0.008 * s * g, 0.0))
            else:
                deltas["cheek_puff"].append((0.0, 0.0, 0.0))
            # lip_pucker: lips/mouth gather to centre and push forward.
            if part in ("lips", "mouth"):
                deltas["lip_pucker"].append(
                    (-x * 0.58, 0.030 * s,
                     (head_cz - 0.062 * s - z) * 0.45))
            else:
                deltas["lip_pucker"].append((0.0, 0.0, 0.0))
            # squint: eyelids narrow (55% of blink) + cheek raise.
            if part in ("eyes", "eyewhite"):
                eye_z = head_cz + 0.022 * s
                deltas["squint"].append((0.0, 0.001 * s,
                                         -(z - eye_z) * 0.55))
            elif part == "skin" and bone == "head" and y > 0.05 * s \
                    and head_cz - 0.07 * s < z < head_cz + 0.01 * s:
                g = math.exp(-(((z - (head_cz - 0.035 * s))
                                / (0.03 * s)) ** 2))
                deltas["squint"].append((0.0, 0.002 * s * g,
                                         0.005 * s * g))
            else:
                deltas["squint"].append((0.0, 0.0, 0.0))
        for name in FACIAL_KEYS:
            keys.add_delta(name, deltas[name], slider_min=-0.5,
                           slider_max=1.5)
        return keys

    def summary(self):
        out = super().summary()
        out["shape_keys"] = list(self.shape_keys.names)
        out["facial_keys"] = list(FACIAL_KEYS)
        out["ik_limits_deg"] = {k: list(v) for k, v in IK_LIMITS.items()}
        out["drivers"] = self.drivers.targets
        return out

    # -- constraint stage ---------------------------------------------------
    def _constrain(self, rotations, locations, ik_targets, ctrl,
                   ik_weights=None):
        """Run the constraint stacks over the parsed channel state.

        Mutates rotations/locations/ik_targets in place; returns a
        report of every clamp that actually changed a value.
        """
        s = self.height / 1.8
        report = {}
        state = {}
        head_rot = rotations.get("head", {})
        # State z stores -yaw (TrackTo yaw sign vs rot:head:z, see doc).
        state["HeadCtrl"] = {
            "location": (0.0, 0.0, 0.87 * self.height),
            "rotation": (head_rot.get("x", 0.0), head_rot.get("y", 0.0),
                         -head_rot.get("z", 0.0)),
            "scale": (1.0, 1.0, 1.0), "props": {}}
        gaze = ctrl.get("gaze", (0.0, 2.0, 0.933 * self.height))
        state["GazeTarget"] = {"location": gaze, "rotation": (0, 0, 0),
                               "scale": (1, 1, 1), "props": {}}
        hips = locations.get("hips", {})
        state["HipsCtrl"] = {
            "location": tuple(hips.get(a, 0.0) for a in _AXES),
            "rotation": (0, 0, 0), "scale": (1, 1, 1), "props": {}}
        for chain, axes in ik_targets.items():
            if len(axes) == 3 and (ik_weights or {}).get(chain, 1.0) > 0:
                state[f"Target:{chain}"] = {
                    "location": tuple(axes[a] for a in _AXES),
                    "rotation": (0, 0, 0), "scale": (1, 1, 1), "props": {}}
        for side in ("L", "R"):
            state[f"Shoulder.{side}"] = {
                "location": self.armature.rest_head(f"upper_arm.{side}"),
                "rotation": (0, 0, 0), "scale": (1, 1, 1), "props": {}}

        def run(owner, stack):
            before = {k: tuple(v) if isinstance(v, tuple) else v
                      for k, v in state[owner].items() if k != "props"}
            out = stack.evaluate(state, owner)
            state.update(out)
            after = state[owner]
            changed = {k: [round(c, 4) for c in after[k]]
                       for k in before
                       if any(abs(after[k][i] - before[k][i]) > 1e-9
                              for i in range(3))}
            if changed:
                report[owner] = {"before": {k: [round(c, 4) for c in v]
                                            for k, v in before.items()
                                            if k in changed},
                                 "after": changed,
                                 "stack": [c.type for c in stack.constraints]}

        run("HeadCtrl", ConstraintStack([
            TrackTo("GazeTarget", name="gaze",
                    influence=min(1.0, max(0.0, ctrl.get("gaze_w", 0.0)))),
            LimitRotation(x=(-28.0, 32.0), y=(-35.0, 35.0),
                          z=(-45.0, 45.0), name="head_limits"),
        ]))
        rx, ry, rz = state["HeadCtrl"]["rotation"]
        rotations["head"] = {"x": rx, "y": ry, "z": -rz}
        run("HipsCtrl", ConstraintStack([
            LimitLocation(x=(-0.09 * s, 0.09 * s), z=(-0.10 * s, 0.06 * s),
                          name="hips_limits")]))
        locations["hips"] = {a: state["HipsCtrl"]["location"][i]
                             for i, a in enumerate(_AXES)}
        ankle_z = 0.068 * s
        for chain in list(ik_targets):
            if len(ik_targets[chain]) < 3 \
                    or (ik_weights or {}).get(chain, 1.0) <= 0:
                continue
            if chain.startswith("foot"):
                run(f"Target:{chain}", ConstraintStack([
                    Floor(offset=ankle_z, name="foot_floor")]))
            else:
                side = chain.split(".")[1]
                reach = (self.armature.bone(f"upper_arm.{side}").length
                         + self.armature.bone(f"forearm.{side}").length)
                run(f"Target:{chain}", ConstraintStack([
                    LimitDistance(f"Shoulder.{side}",
                                  distance=reach * 0.995, mode="inside",
                                  name="hand_reach")]))
            ik_targets[chain] = {a: state[f"Target:{chain}"]["location"][i]
                                 for i, a in enumerate(_AXES)}
        return report

    # -- evaluation ---------------------------------------------------------
    def apply_channels(self, channels):
        """Wave16 channel contract + ctrl:/pole: channels, constraint
        stage, flexion-limited IK.  Returns IK results; the constraint
        report and ctrl values ride on ``self._last_*`` for evaluate()."""
        arm = self.armature
        arm.reset_pose()
        rotations, locations, ik_targets, ik_weights = {}, {}, {}, {}
        poles, ctrl = {}, {}
        for name, value in channels.items():
            if name.endswith("[0]"):
                name = name[:-3]
            parts = name.split(":")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"channel {name!r} is not finite: {value!r}")
            if parts[0] == "rot" and len(parts) == 3 and parts[2] in _AXES:
                arm.bone(parts[1])
                rotations.setdefault(parts[1], {})[parts[2]] = value
            elif parts[0] == "loc" and len(parts) == 3 and parts[2] in _AXES:
                arm.bone(parts[1])
                locations.setdefault(parts[1], {})[parts[2]] = value
            elif parts[0] == "ik" and len(parts) == 3 and parts[2] in _AXES:
                if parts[1] not in IK_CHAINS:
                    raise ValueError(f"unknown IK chain {parts[1]!r}")
                ik_targets.setdefault(parts[1], {})[parts[2]] = value
            elif parts[0] == "ikw" and len(parts) == 2:
                if parts[1] not in IK_CHAINS:
                    raise ValueError(f"unknown IK chain {parts[1]!r}")
                ik_weights[parts[1]] = min(1.0, max(0.0, value))
            elif parts[0] == "pole" and len(parts) == 3 \
                    and parts[2] in _AXES:
                if parts[1] not in IK_CHAINS:
                    raise ValueError(f"unknown IK chain {parts[1]!r}")
                poles.setdefault(parts[1], {})[parts[2]] = value
            elif parts[0] == "ctrl" and len(parts) == 2 \
                    and parts[1] in _CTRL_SCALARS:
                ctrl[parts[1]] = value
            elif parts[0] == "ctrl" and len(parts) == 3 \
                    and parts[1] == "gaze" and parts[2] in _AXES:
                gaze = list(ctrl.get("gaze",
                                     (0.0, 2.0, 0.933 * self.height)))
                gaze[_AXES.index(parts[2])] = value
                ctrl["gaze"] = tuple(gaze)
            elif parts[0] == "shape" and len(parts) == 2:
                if parts[1] not in self.shape_keys:
                    raise ValueError(f"unknown shape key {parts[1]!r}; "
                                     f"keys: {self.shape_keys.names}")
            else:
                raise ValueError(f"unknown channel {name!r}; see "
                                 f"channel_names17()")
        self._last_ctrl = ctrl
        self._last_constraints = self._constrain(rotations, locations,
                                                 ik_targets, ctrl,
                                                 ik_weights)
        for bone, axes in rotations.items():
            for axis in ("y", "x", "z"):
                if axes.get(axis):
                    arm.rotate(bone, _AXIS_VEC[axis], axes[axis])
        for bone, axes in locations.items():
            offset = tuple(axes.get(a, 0.0) for a in _AXES)
            if not any(offset):
                continue
            if arm.bone(bone).parent is None:
                rest = arm.bone(bone).rest_matrix()
                local = tuple(sum(rest[row][col] * offset[row]
                                  for row in range(3)) for col in range(3))
                arm.set_location(bone, local)
            else:
                arm.move(bone, offset)
        results = {}
        scale = self.height / 1.8
        posed_pre = arm.evaluate() if ik_targets else {}
        for chain, axes in ik_targets.items():
            weight = ik_weights.get(chain, 1.0)
            if weight <= 0.0:
                continue
            root, mid, default_pole = IK_CHAINS[chain]
            pole_axes = poles.get(chain, {})
            pole = tuple(pole_axes.get(a, default_pole[i] * scale)
                         for i, a in enumerate(_AXES))
            if len(axes) < 3:
                current = arm.tail(mid)
                target = tuple(axes.get(a, current[i])
                               for i, a in enumerate(_AXES))
            else:
                target = tuple(axes[a] for a in _AXES)
            lo, hi = IK_LIMITS[chain]
            # Chains are disjoint limbs; the pre-IK snapshot stays valid
            # for each chain's root/flexion-before (FK pose).
            info = solve_ik_limited(arm, root, mid, target, pole=pole,
                                    blend=weight, min_flexion=lo,
                                    max_flexion=hi, posed=posed_pre)
            info["pole"] = pole
            info["weight"] = weight
            results[chain] = info
        posed = arm.evaluate() if any(f"foot.{side}" in results
                                      for side in ("L", "R")) else {}
        for side in ("L", "R"):
            if f"foot.{side}" not in results:
                continue
            bone = f"foot.{side}"
            head, tail = posed[bone].head, posed[bone].tail
            direction = _sub(tail, head)
            current = math.degrees(math.atan2(direction[2], direction[1]))
            desired = rotations.get(bone, {}).get("x", 0.0)
            arm.rotate(bone, (1.0, 0.0, 0.0), desired - current)
        return results

    def evaluate(self, t=0.0, mixer=None, channels=None, method="lbs",
                 corrective=True):
        """One frame: constraints -> FK -> limited IK -> drivers ->
        shape blend -> skinning.  Driver rules: jaw_open/smile/
        brow_raise/brow_frown are driven (ctrl defaults: jaw 0 deg,
        smile = shape:smile channel, brow 0); cheek_puff/squint/flex
        are max(direct channel, driven) so additive NLA layers and the
        corrective still compose; blink/breathe/lip_pucker are direct.
        ``corrective=False`` zeroes the elbow->flex driver source.
        """
        if mixer is not None and channels is not None:
            raise ValueError("pass mixer or channels, not both")
        if method not in ("lbs", "dqs"):
            raise ValueError(f"method must be 'lbs' or 'dqs', got {method!r}")
        channels = dict(mixer.sample(float(t))) if mixer is not None \
            else dict(channels or {})
        ik = self.apply_channels(channels)
        ctrl = self._last_ctrl
        posed = self.armature.evaluate()
        flexions = {}
        for side in ("L", "R"):
            flexions[f"elbow.{side}"] = flexion_degrees(
                posed[f"upper_arm.{side}"].head,
                posed[f"forearm.{side}"].head,
                posed[f"forearm.{side}"].tail)
            flexions[f"knee.{side}"] = flexion_degrees(
                posed[f"thigh.{side}"].head, posed[f"shin.{side}"].head,
                posed[f"shin.{side}"].tail)
        elbow = max(flexions["elbow.L"], flexions["elbow.R"])
        direct = {name: float(channels.get(f"shape:{name}", 0.0))
                  for name in SHAPE_KEYS17}
        state = {
            "JawCtrl": {"rotation": (ctrl.get("jaw", 0.0), 0.0, 0.0),
                        "location": (0, 0, 0), "scale": (1, 1, 1),
                        "props": {}},
            "SmileCtrl": {"props": {"amount": ctrl.get(
                "smile", direct["smile"])},
                "location": (0, 0, 0), "rotation": (0, 0, 0),
                "scale": (1, 1, 1)},
            "BrowCtrl": {"props": {"amount": ctrl.get("brow", 0.0)},
                         "location": (0, 0, 0), "rotation": (0, 0, 0),
                         "scale": (1, 1, 1)},
            "ElbowCtrl": {"props": {"flexion": elbow if corrective else 0.0},
                          "location": (0, 0, 0), "rotation": (0, 0, 0),
                          "scale": (1, 1, 1)},
            "Face": {"props": {}, "location": (0, 0, 0),
                     "rotation": (0, 0, 0), "scale": (1, 1, 1)},
        }
        driven = self.drivers.evaluate(state, frame=float(t) * 24.0,
                                       fps=24.0)["Face"]["props"]
        shapes = dict(direct)
        shapes["jaw_open"] = max(direct["jaw_open"], driven["jaw_open"])
        shapes["smile"] = driven["smile"]
        if "brow" in ctrl:      # driven only when the control is keyed;
            shapes["brow_raise"] = driven["brow_raise"]   # else direct
            shapes["brow_frown"] = driven["brow_frown"]   # sliders stand
        shapes["cheek_puff"] = max(direct["cheek_puff"],
                                   driven["cheek_puff"])
        shapes["squint"] = max(direct["squint"], driven["squint"])
        shapes["flex"] = max(direct["flex"], driven["flex"])
        if method == "lbs":
            vertices, normals = self._skin_fast(
                shapes, {n: p.skin_matrix for n, p in posed.items()})
        else:
            from rigging import skin, skin_normals
            posed_base = self.shape_keys.blend(shapes, clamp=True)
            vertices = skin(posed_base, self.weights, self.armature,
                            method=method)
            normals = skin_normals(self.normals, self.weights,
                                   self.armature, method=method)
        joints = {name: {"head": p.head, "tail": p.tail}
                  for name, p in posed.items()}
        return {"t": float(t), "channels": channels, "shapes": shapes,
                "driven": driven, "ctrl": ctrl, "elbow_deg": elbow,
                "flexions": flexions, "ik": ik, "joints": joints,
                "constraints": self._last_constraints,
                "vertices": vertices, "normals": normals,
                "method": method}

    def _skin_fast(self, shapes, skin_matrices=None):
        """Vectorised LBS via per-vertex blended matrices (one transform
        per vertex instead of one per influence).  Verified against
        rigging.skin in the wave17 tests."""
        import numpy as np
        cache = self._numpy_cache()
        posed = cache["base"].copy()
        for name, value in shapes.items():
            lo, hi = self.shape_keys.slider_range(name)
            value = min(hi, max(lo, value))
            if value:
                posed += value * cache["deltas"][name]
        matrices = skin_matrices or self.armature.skin_matrices()
        mats = np.asarray([matrices[b] for b in cache["bones"]], dtype=float)
        blended = np.einsum("nk,nkij->nij", cache["wts"], mats[cache["idx"]])
        vertices = np.einsum("nij,nj->ni", blended[:, :3, :3], posed) \
            + blended[:, :3, 3]
        normals = np.einsum("nij,nj->ni", blended[:, :3, :3],
                            cache["normals"])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.where(lengths < 1e-12, 1.0, lengths)
        return ([tuple(row) for row in vertices.tolist()],
                [tuple(row) for row in normals.tolist()])

    def _numpy_cache(self):
        if self._np is None:
            import numpy as np
            bones = self.bone_names
            index = {b: i for i, b in enumerate(bones)}
            width = max(len(w) for w in self.weights)
            idx = np.zeros((len(self.vertices), width), dtype=np.int64)
            wts = np.zeros((len(self.vertices), width))
            for i, entry in enumerate(self.weights):
                for k, (bone, w) in enumerate(sorted(entry.items())):
                    idx[i, k] = index[bone]
                    wts[i, k] = w
            base = np.asarray(self.vertices, dtype=float)
            deltas = {name: np.asarray(self.shape_keys.target(name),
                                       dtype=float) - base
                      for name in SHAPE_KEYS17}
            self._np = {"bones": bones, "idx": idx, "wts": wts,
                        "base": base, "deltas": deltas,
                        "normals": np.asarray(self.normals, dtype=float)}
        return self._np


def build_character17(height=1.8):
    return Character17(height)


def channel_names17(character=None):
    character = character or build_character17()
    names = []
    for bone in character.bone_names:
        names += [f"rot:{bone}:{a}" for a in _AXES]
        names += [f"loc:{bone}:{a}" for a in _AXES]
    for chain in IK_CHAINS:
        names += [f"ik:{chain}:{a}" for a in _AXES] + [f"ikw:{chain}"]
        names += [f"pole:{chain}:{a}" for a in _AXES]
    names += [f"ctrl:{name}" for name in _CTRL_SCALARS]
    names += [f"ctrl:gaze:{a}" for a in _AXES]
    names += [f"shape:{name}" for name in SHAPE_KEYS17]
    return names


# --------------------------------------------------------------------------
# Actions + NLA: 3.0 s take -- gait (wave16) + facial Action + arm IK/FK
# Clip + additive flex + blink.  Expression peak ~1.5 s (smile+jaw+brow),
# frown ~2.2 s, pucker ~2.6 s; arm FK->IK 0.6-1.1 s, IK->blend 2.2-2.6 s.
# --------------------------------------------------------------------------

def _fcurve(channel, keys, interpolation="bezier"):
    curve = FCurve(channel, 0, group=channel.split(":")[0])
    for time, value in keys:
        curve.insert(time, value, interpolation)
    return curve


def _facial_action():
    """Facial performance as a Blender-style Action on ctrl channels
    (drivers turn these into shape keys at evaluation)."""
    curves = [
        _fcurve("ctrl:jaw", [(0.0, 0.0), (0.5, 6.0), (0.8, 22.0),
                             (1.1, 8.0), (1.4, 26.0), (1.7, 10.0),
                             (2.0, 18.0), (2.3, 2.0), (2.6, 0.0),
                             (3.0, 4.0)]),
        _fcurve("ctrl:smile", [(0.0, 0.0), (0.7, 0.35), (1.4, 1.0),
                               (1.9, 0.9), (2.2, 0.1), (2.6, 0.0),
                               (3.0, 0.55)]),
        _fcurve("ctrl:brow", [(0.0, 0.0), (0.8, 0.8), (1.5, 1.0),
                              (1.9, 0.2), (2.2, -1.0), (2.5, -0.4),
                              (3.0, 0.5)]),
        _fcurve("ctrl:gaze:x", [(0.0, -0.7), (1.0, 0.0), (1.8, 0.7),
                                (2.6, 0.0), (3.0, -0.4)]),
        _fcurve("ctrl:gaze:y", [(0.0, 2.2), (3.0, 2.2)]),
        _fcurve("ctrl:gaze:z", [(0.0, 1.55), (1.4, 1.85), (2.2, 1.45),
                                (3.0, 1.70)]),
        _fcurve("ctrl:gaze_w", [(0.0, 0.55), (3.0, 0.55)]),
        _fcurve("shape:lip_pucker", [(0.0, 0.0), (2.45, 0.0),
                                     (2.65, 1.0), (2.85, 0.0),
                                     (3.0, 0.0)]),
        _fcurve("shape:blink", [(0.0, 0.0), (0.92, 0.0), (1.00, 1.0),
                                (1.08, 1.0), (1.16, 0.0), (2.02, 0.0),
                                (2.10, 1.0), (2.18, 1.0), (2.26, 0.0),
                                (3.0, 0.0)]),
    ]
    return Action("facial", curves,
                  markers=[(1.5, "expression_peak"), (2.2, "frown")])


def _arm_clip(character):
    """Right arm: FK swing -> IK reach overhead (pole swings out) ->
    IK/FK blend hold.  Left arm stays FK (locomotion layer)."""
    s = character.height / 1.8
    clip = Clip("arm_ik_fk")
    for t, v in ((0.0, 0.0), (0.6, 0.0), (1.1, 1.0), (2.2, 1.0),
                 (2.6, 0.5), (3.0, 0.5)):
        clip.key("ikw:hand.R", t, v, "ease_in_out_sine")
    # IK target: low front -> overhead wave arc -> front hold.
    path = [(0.0, (-0.48, 0.30, 1.05)), (0.6, (-0.48, 0.30, 1.05)),
            (1.1, (-0.48, 0.16, 1.72)), (1.5, (-0.36, 0.22, 1.78)),
            (1.9, (-0.52, 0.10, 1.70)), (2.2, (-0.48, 0.16, 1.72)),
            (2.6, (-0.50, 0.38, 1.35)), (3.0, (-0.50, 0.38, 1.35))]
    for axis_i, axis in enumerate(_AXES):
        for t, point in path:
            clip.key(f"ik:hand.R:{axis}", t, point[axis_i] * s,
                     "ease_in_out_sine")
    # Animated pole: behind-down -> out-down (elbow swings outward).
    for t, pole in ((0.0, (-0.45, -1.0, 0.55)), (1.1, (-1.15, -0.55, 0.75)),
                    (2.2, (-1.15, -0.55, 0.75)), (3.0, (-0.8, -0.8, 0.6))):
        for axis_i, axis in enumerate(_AXES):
            clip.key(f"pole:hand.R:{axis}", t, pole[axis_i] * s,
                     "ease_in_out_sine")
    for t, v in ((0.0, 0.0), (1.1, 0.0), (1.5, 26.0), (1.9, -26.0),
                 (2.2, 0.0), (3.0, 0.0)):
        clip.key("rot:hand.R:z", t, v, "ease_in_out_sine")
    return clip


def _action_to_clip(action):
    clip = Clip(action.name, duration=action.duration or None)
    for track in action.to_clip().tracks.values():
        name = track.name[:-3] if track.name.endswith("[0]") else track.name
        clip.add_track(Track(name, [(k.time, k.value, k.easing)
                                    for k in track.keys]))
    return clip


def make_actions17(character=None):
    character = character or build_character17()
    base = make_actions(character)
    return {"locomotion": base["locomotion"], "facial": _facial_action(),
            "arm": _arm_clip(character), "flex": base["flex"]}


def make_nla17(character=None, actions=None):
    """3.0 s NLA stack (bottom -> top): locomotion Action repeat 2.5,
    facial Action, arm IK/FK Clip, additive flex pulses."""
    character = character or build_character17()
    actions = actions or make_actions17(character)
    base = {f"shape:{name}": 0.0 for name in SHAPE_KEYS17}
    base.update({"ctrl:jaw": 0.0, "ctrl:smile": 0.0, "ctrl:brow": 0.0,
                 "ctrl:gaze_w": 0.0})
    mixer = Mixer(base=base)
    mixer.add_layer(Layer("locomotion", [
        Strip(_action_to_clip(actions["locomotion"]), start=0.0,
              repeat=2.5)]))
    mixer.add_layer(Layer("facial", [
        Strip(_action_to_clip(actions["facial"]), start=0.0)]))
    mixer.add_layer(Layer("arm", [
        Strip(actions["arm"], start=0.0)]))
    mixer.add_layer(Layer("flex", [
        Strip(actions["flex"], start=0.9, mode="add"),
        Strip(actions["flex"], start=1.9, mode="add")]))
    return mixer


def cheat_sheet():
    return """wave17_a10_rig -- facial + drivers + IK limits/constraints + NLA
  hero = build_character17()       # 17 bones, 10 shape keys, jaw/teeth/lips
  nla = make_nla17(hero)           # 3.0s gait+facial+arm IK/FK+flex
  frame = hero.evaluate(t, nla)    # shapes/driven/ik/flexions/constraints
  hero.evaluate(t, channels={'ctrl:jaw': 28, 'ctrl:smile': 1,
                             'ctrl:brow': -1, 'ik:hand.R:x': ...})
  solve_ik_limited(arm, root, mid, target, pole, blend,
                   min_flexion, max_flexion)   # joint-limit IK
  channels: wave16 rot/loc/ik/ikw/shape + ctrl:jaw|smile|brow|gaze[:xyz]
            + pole:<chain>:<xyz>;  shapes: flex breathe smile blink
            jaw_open brow_raise brow_frown cheek_puff lip_pucker squint"""
