"""Wave19 A09 -- NLA + drivers + constraints composed into one hero take.

The point is composition, in Blender's evaluation order, with each system
feeding the next (no system is decorative):

    1. NLA      animation.Mixer: travel (replace) -> stride (repeat,
                blend-out) -> MetaStrip leap/charge (blend in/out) ->
                additive breathing (animated influence FCurve) + a muted
                strip.  Channels land in the shared state dict as
                Hero location/rotation, Hero.props.charge, limb angles.
    2. Drivers  drivers.DriverSystem (dependency-ordered): orb glow and
                jet power from charge, drone orbit from Hero location +
                time, beacon path-u from time, beacon energy from a
                *distance* variable, chest squash from charge, antenna
                average-type driver.  One driver carries an FModifier
                (Limits) and tuple modifiers.
    3. Constraints  constraints.ConstraintStack per object, top-to-bottom:
                Beacon FollowPath (offset from the driven prop),
                Hero Floor + LimitLocation/Rotation, Head TrackTo Beacon
                (animated influence FCurve, then LimitRotation),
                ArmR Transformation (charge -> extra raise),
                Antenna ActionConstraint (charge -> action frame),
                Orb CopyLocation HandR + Floor, Drone LimitLocation +
                LimitDistance + TrackTo Hero, Jetpack ChildOf Hero,
                Tether StretchTo Drone (scale.y = distance/rest).

FK for the primitive hero is computed from the *evaluated* state, so
ablating any system (``use_nla/use_drivers/use_constraints=False``)
changes the rendered pixels -- the proof script asserts that.

Local only (wave19); heavy work finishes before the 08:00 IST freeze.
"""
from __future__ import annotations

import math

from .animation import (Action, Clip, FCurve, Layer, MetaStrip, Mixer,
                        Strip)
from .constraints import (ActionConstraint, ChildOf, ConstraintStack,
                          CopyLocation, Floor, FollowPath, LimitDistance,
                          LimitLocation, LimitRotation, TrackTo,
                          Transformation, StretchTo)
from .drivers import DriverSystem

FPS = 24.0
DURATION = 4.0

BASE = {
    "root_x": -1.6, "root_z": 0.0, "torso_pitch": 4.0, "torso_yaw": 0.0,
    "head_yaw": 0.0, "head_pitch": 0.0,
    "armL_swing": 0.0, "armR_swing": 0.0, "armR_raise": 8.0,
    "elbowL": 18.0, "elbowR": 18.0,
    "legL_swing": 0.0, "legR_swing": 0.0, "kneeL": 8.0, "kneeR": 8.0,
    "charge": 0.0, "chest_breath": 0.0,
}

BEACON_PATH = [(-2.4, 1.0, 1.1), (-1.2, 1.35, 1.9), (0.2, 1.45, 2.5),
               (1.5, 1.3, 2.1), (2.5, 0.95, 1.3)]


def _clip(name, duration, tracks):
    clip = Clip(name, duration=duration)
    for channel, keys in tracks.items():
        for t, v, *ease in keys:
            clip.key(channel, t, v, ease[0] if ease else "linear")
    return clip


def build_nla():
    """The NLA stack. Returns (Mixer, info dict for reporting)."""
    travel = _clip("travel", DURATION, {
        "root_x": [(0, -1.6, "ease_in_out"), (1.6, -0.45),
                   (2.6, 0.55), (4.0, 1.35)],
        "root_z": [(0, 0.0), (4.0, 0.0)],
        "charge": [(0, 0.0), (4.0, 0.0)],
    })
    stride = _clip("stride", 1.0, {
        "legL_swing": [(0, 36), (0.5, -36), (1.0, 36)],
        "legR_swing": [(0, -36), (0.5, 36), (1.0, -36)],
        "kneeL": [(0, 10), (0.25, 52), (0.5, 12), (0.75, 20), (1.0, 10)],
        "kneeR": [(0, 12), (0.25, 20), (0.5, 10), (0.75, 52), (1.0, 12)],
        "armL_swing": [(0, -30), (0.5, 30), (1.0, -30)],
        "armR_swing": [(0, 24), (0.5, -24), (1.0, 24)],
        "torso_yaw": [(0, -7), (0.5, 7), (1.0, -7)],
        "elbowL": [(0, 34), (0.5, 14), (1.0, 34)],
        "elbowR": [(0, 14), (0.5, 34), (1.0, 14)],
    })
    leap = _clip("leap", 1.4, {
        "root_z": [(0, 0.0, "ease_in_out"), (0.35, -0.30),
                   (0.75, 0.88, "ease_out"), (1.1, 0.55), (1.4, 0.0)],
        "torso_pitch": [(0, 4), (0.35, 26), (0.75, -8), (1.4, 6)],
        "armR_raise": [(0, 8), (0.35, 30), (0.75, 148), (1.4, 42)],
        "armR_swing": [(0, 0), (0.75, -18), (1.4, 0)],
        "elbowR": [(0, 18), (0.75, 6), (1.4, 24)],
        "legL_swing": [(0, 0), (0.75, 44), (1.4, 8)],
        "legR_swing": [(0, 0), (0.75, -38), (1.4, -8)],
        "kneeL": [(0, 8), (0.35, 68), (0.75, 30), (1.4, 14)],
        "kneeR": [(0, 8), (0.35, 62), (0.75, 74), (1.4, 14)],
    })
    charge = _clip("charge", 1.4, {
        "charge": [(0, 0.0, "ease_in_out"), (0.35, 0.45), (0.75, 1.0),
                   (1.4, 0.25)],
        "head_pitch": [(0, 0), (0.35, -14), (0.75, 16), (1.4, 4)],
    })
    breath = _clip("breath", 1.0, {
        "chest_breath": [(0, 0.0), (0.5, 1.0), (1.0, 0.0)],
        "head_yaw": [(0, -4), (0.5, 4), (1.0, -4)],
        "torso_pitch": [(0, -1.5), (0.5, 1.5), (1.0, -1.5)],
        "root_z": [(0, -0.015), (0.5, 0.015), (1.0, -0.015)],
    })
    muted = _clip("muted_spike", 4.0, {
        "root_z": [(0, 9.0), (4.0, 9.0)], "charge": [(0, 9.0), (4.0, 9.0)],
    })
    influence = FCurve("strip_influence")
    for frame, value in ((0, 0.35), (2, 1.0), (4, 0.6)):
        influence.insert(frame, value)
    meta = MetaStrip(
        [Strip(leap, start=0.0), Strip(charge, start=0.0)],
        start=1.55, blend_in=0.25, blend_out=0.45, mode="replace",
        name="leap_meta")
    mixer = Mixer([
        Layer("travel", [Strip(travel, start=0.0)]),
        Layer("stride", [Strip(stride, start=0.0, repeat=3.0,
                               blend_out=0.5)]),
        Layer("leap", [meta]),
        Layer("life", [Strip(breath, start=0.0, repeat=4.0, mode="add",
                             weight=0.8, influence_curve=influence),
                       Strip(muted, start=0.0, mute=True)]),
    ], base=dict(BASE))
    info = {"layers": [layer.name for layer in mixer.layers],
            "strips": [s.name for layer in mixer.layers
                       for s in layer.strips],
            "duration": mixer.duration}
    return mixer, info


def build_drivers():
    """DriverSystem; dependency order is resolved by the system."""
    from .animation import LimitsModifier
    ds = DriverSystem()
    ds.add("Orb.props.glow", "0.35 + 2.6 * c * c",
           variables={"c": "Hero.props.charge"},
           modifiers=[("clamp", 0.0, 3.2)])
    ds.add("Hero.props.jet", "clamp(2.2 * c - 0.25, 0, 2)",
           variables={"c": "Hero.props.charge"})
    ds.add("Chest.scale.x", "1 + 0.045 * b + 0.05 * c",
           variables={"b": "Hero.props.breath",
                      "c": "Hero.props.charge"})
    ds.add("Drone.location.x", "hx + 1.18 * cos(time * 2.1)",
           variables={"hx": "Hero.location.x"})
    ds.add("Drone.location.y", "0.95 * sin(time * 2.1)",
           variables={"hx": "Hero.location.x"})
    ds.add("Drone.location.z", "2.28 + 0.34 * sin(time * 3.3 + 1)",
           modifiers=[LimitsModifier(min_y=1.75, max_y=2.62)])
    ds.add("Drone.rotation.z", "-degrees(time * 2.1)")
    ds.add("Beacon.props.path_u", "clamp(time / 4, 0, 1)")
    ds.add("Beacon.props.energy", "clamp(7.5 - 1.6 * d, 0.4, 5)",
           variables={"d": {"type": "distance",
                            "objects": ("Hero", "Beacon")}})
    # Non-scripted driver type: average of charge and breath.
    ds.add("Antenna.props.signal", None,
           variables={"c": "Hero.props.charge",
                      "b": "Hero.props.breath"},
           driver_type="average")
    return ds


def build_constraints():
    """{object: ConstraintStack}. Order inside a stack matters."""
    head_curve = FCurve("head_track_influence")
    for frame, value in ((0, 0.0), (36, 0.85), (96, 0.85)):
        head_curve.insert(frame, value)
    antenna_action = Action("antenna_flick")
    antenna_action.add_fcurve("rotation", 0,
                              [(0, -38.0), (12, 30.0), (24, -12.0)])
    antenna_action.add_fcurve("props.signal_boost", 0,
                              [(0, 0.0), (24, 1.0)])
    return {
        # FollowPath reads the driven prop; runs before Head tracks it.
        "Beacon": ConstraintStack([
            FollowPath(BEACON_PATH, offset_channel="Beacon.props.path_u",
                       face=True, name="beacon_path"),
        ]),
        "Hero": ConstraintStack([
            Floor(offset=-0.22, name="hero_floor"),  # crouch dip allowed
            LimitLocation(x=(-1.9, 1.7), z=(-0.22, 1.05),
                          name="hero_limits"),
            LimitRotation(x=(-30.0, 34.0), name="hero_pitch_limit"),
        ]),
        "Head": ConstraintStack([
            TrackTo("Beacon", pitch=True, name="head_track",
                    influence_curve=head_curve),
            LimitRotation(x=(-42.0, 42.0), z=(-68.0, 68.0),
                          name="head_limits"),
        ]),
        "ArmR": ConstraintStack([
            Transformation("Hero.props.charge", "ArmR.rotation.z",
                           src_range=(0.0, 1.0), dst_range=(0.0, -34.0),
                           name="charge_raise"),
        ]),
        "Antenna": ConstraintStack([
            ActionConstraint(antenna_action, "Hero.props.charge",
                             src_range=(0.0, 1.0), frame_range=(0, 24),
                             name="antenna_action"),
        ]),
        "Orb": ConstraintStack([
            CopyLocation("HandR", offset=(0.0, 0.10, 0.06),
                         name="orb_in_hand"),
            Floor(offset=0.16, name="orb_floor"),
        ]),
        "Drone": ConstraintStack([
            # Leash first, altitude second: altitude is the hard floor,
            # so it wins the single-pass stack (leash can end a few cm
            # over when the floor pushes the drone back up).
            LimitDistance("Hero", distance=2.05, mode="inside",
                          name="drone_leash"),
            LimitLocation(z=(1.85, 2.65), name="drone_altitude"),
            TrackTo("Hero", pitch=True, name="drone_track"),
        ]),
        "Jetpack": ConstraintStack([
            ChildOf("Hero", offset=(0.0, -0.30, 1.28),
                    name="jetpack_child"),
        ]),
        "Tether": ConstraintStack([
            StretchTo("Drone", rest_length=1.0, volume=0.6,
                      name="tether_stretch"),
        ]),
    }


def _entry(location=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1),
           props=None):
    return {"location": tuple(location), "rotation": tuple(rotation),
            "scale": tuple(scale), "props": dict(props or {})}


def _dir(pitch_deg, abduct_deg, side):
    """Limb direction: down, abducted sideways (side=+1 right), pitched
    forward (+Y)."""
    p, a = math.radians(pitch_deg), math.radians(abduct_deg)
    # Rz(side*a) applied to (0,0,-1) is unchanged; abduction is about Y
    # for a down-pointing limb: Ry(side*a) @ (0,0,-1).
    x = side * math.sin(a)
    z = -math.cos(a)
    # then pitch about X
    y = math.sin(p) * math.cos(a)
    z2 = z * math.cos(p)
    return (x, y, z2)


def _add(p, q, k=1.0):
    return tuple(p[i] + k * q[i] for i in range(3))


def fk(ch, state):
    """Joint positions from evaluated channels + constraint outputs."""
    root = state["Hero"]["location"]
    pelvis = (root[0], 0.0, 1.01 + root[2])
    pitch = math.radians(ch["torso_pitch"])
    up = (0.0, math.sin(pitch), math.cos(pitch))
    chest = _add(pelvis, up, 0.42)
    neck = _add(pelvis, up, 0.68)
    joints = {"pelvis": pelvis, "chest": chest, "neck": neck}
    for side, sign in (("L", -1), ("R", 1)):
        shoulder = (chest[0] + sign * 0.34, chest[1], chest[2] + 0.16)
        raise_deg = ch["armR_raise"] if side == "R" else 10.0
        if side == "R":  # Transformation constraint output adds raise
            raise_deg = min(175.0,
                            raise_deg - state["ArmR"]["rotation"][2])
        swing = ch[f"arm{side}_swing"]
        upper_dir = _dir(swing, raise_deg, sign)
        elbow = _add(shoulder, upper_dir, 0.34)
        fore_dir = _dir(swing + ch[f"elbow{side}"], raise_deg * 0.85, sign)
        hand = _add(elbow, fore_dir, 0.32)
        joints[f"shoulder{side}"] = shoulder
        joints[f"elbow{side}"] = elbow
        joints[f"hand{side}"] = hand
        hip = (pelvis[0] + sign * 0.17, pelvis[1], pelvis[2] - 0.05)
        thigh_dir = _dir(ch[f"leg{side}_swing"], 4.0, sign)
        knee = _add(hip, thigh_dir, 0.46)
        shin_dir = _dir(ch[f"leg{side}_swing"] - ch[f"knee{side}"], 4.0,
                        sign)
        foot = _add(knee, shin_dir, 0.46)
        joints[f"hip{side}"] = hip
        joints[f"knee{side}"] = knee
        joints[f"foot{side}"] = foot
    return joints


class HeroMotion:
    """One composed take; evaluate(t) -> (channels, state, joints)."""

    def __init__(self):
        self.mixer, self.nla_info = build_nla()
        self.drivers = build_drivers()
        self.stacks = build_constraints()

    def evaluate(self, t, *, use_nla=True, use_drivers=True,
                 use_constraints=True):
        frame = t * FPS
        ch = self.mixer.sample(t) if use_nla else dict(BASE)
        state = {
            "Hero": _entry((ch["root_x"], 0.0, ch["root_z"]),
                           (ch["torso_pitch"], 0.0, ch["torso_yaw"]),
                           props={"charge": ch["charge"],
                                  "breath": ch["chest_breath"],
                                  "jet": 0.0}),
            "Chest": _entry(props={}),
            "Head": _entry(rotation=(ch["head_pitch"], 0.0,
                                     ch["head_yaw"])),
            "ArmR": _entry(),
            "Antenna": _entry(props={"signal": 0.0, "signal_boost": 0.0}),
            "HandR": _entry(),
            "Orb": _entry(props={"glow": 0.35}),
            "Drone": _entry((0.0, 0.0, 2.28)),
            "Beacon": _entry(BEACON_PATH[0],
                             props={"path_u": 0.0, "energy": 0.4}),
            "Jetpack": _entry(),
            "Tether": _entry(),
        }
        # Hand/head/tether anchors need FK, which needs ArmR constraint
        # output; run drivers first, then a provisional FK to place
        # anchors, then constraints in dependency order, then final FK.
        if use_drivers:
            state = self.drivers.evaluate(state, frame=frame, fps=FPS)
        joints = fk(ch, state)
        state["HandR"]["location"] = joints["handR"]
        state["Head"]["location"] = _add(joints["neck"], (0, 0, 0.22))
        state["Chest"]["location"] = joints["chest"]
        state["Tether"]["location"] = joints["chest"]
        state["Antenna"]["location"] = _add(joints["neck"], (0.16, 0, 0.38))
        if use_constraints:
            for name in ("Beacon", "Hero", "ArmR"):
                state = self.stacks[name].evaluate(
                    state, name, frame=frame, fps=FPS)
            # Hero floor/limits may have moved the root: refresh FK
            # anchors so Head/Tether constraints see final positions.
            joints = fk(ch, state)
            state["Head"]["location"] = _add(joints["neck"], (0, 0, 0.22))
            state["Chest"]["location"] = joints["chest"]
            state["Tether"]["location"] = joints["chest"]
            state["Antenna"]["location"] = _add(joints["neck"],
                                                (0.16, 0, 0.38))
            for name in ("Antenna", "Head", "Drone", "Jetpack", "Tether"):
                state = self.stacks[name].evaluate(
                    state, name, frame=frame, fps=FPS)
            # ArmR constraint changed the raise -> hand moved -> Orb last.
            joints = fk(ch, state)
            state["HandR"]["location"] = joints["handR"]
            state = self.stacks["Orb"].evaluate(state, "Orb",
                                                 frame=frame, fps=FPS)
            if use_drivers:
                # Post-constraint driver pass: beacon energy reads the
                # distance *after* FollowPath moved the beacon.
                from .drivers import set_channel
                d = self.drivers._drivers["Beacon.props.energy"]
                set_channel(state, d.target,
                            d.value(state, frame=frame, fps=FPS))
        joints = fk(ch, state)
        return ch, state, joints

    def summary(self):
        return {
            "nla": self.nla_info,
            "drivers": self.drivers.targets,
            "driver_types": {d.target: d.driver_type
                             for d in self.drivers._drivers.values()},
            "constraints": {name: stack.names
                            for name, stack in self.stacks.items()},
            "constraint_count": sum(len(s) for s in self.stacks.values()),
        }
