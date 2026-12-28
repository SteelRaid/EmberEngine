"""Wave16: one integrated rigged character -- skinning + IK + shape keys
+ Action/NLA, evaluated as a single deterministic function of time.

This is the integration layer over the existing primitives
(``rigging.Armature``/``ShapeKeys``/LBS+DQS skinning and
``animation.Action``/``Clip``/``Strip``/``Layer``/``Mixer``).  It does not
re-implement them; it wires them into a character an agent can pose and
animate in a few lines::

    from wave16_rig_character import build_character, make_nla

    hero = build_character()            # 17-bone humanoid + skinned mesh
    nla = make_nla(hero)                # locomotion + wave + flex + blink
    frame = hero.evaluate(1.2, nla)     # pure: same t -> same frame
    frame["vertices"]                   # posed, shape-keyed, skinned
    frame["ik"]["hand.R"]["distance"]   # IK target error (metres)
    meshes = hero.posed_meshes(1.2, nla)  # {part: (positions, normals)}
                                          # expanded triangles, numpy

Channel convention (the contract between Actions and the character)
-------------------------------------------------------------------
All channels are scalars, so an ``animation.Action`` F-curve, a ``Clip``
track and an NLA strip all address them identically:

* ``rot:<bone>:<x|y|z>``  FK rotation in degrees about a rest-world axis
  (applied y, then x, then z per bone, so "arm down" then "swing" works).
* ``loc:<bone>:<x|y|z>``  world-space translation in metres (hips bob).
* ``ik:<chain>:<x|y|z>``  IK target in metres; chains are ``hand.L/R``
  (upper_arm+forearm) and ``foot.L/R`` (thigh+shin).
* ``ikw:<chain>``         IK/FK blend weight 0..1 (0 = pure FK pose).
* ``shape:<name>``        shape-key slider (flex/breathe/smile/blink).

Evaluation order per frame: reset pose -> FK rotations -> translations
-> IK solves (pole per chain, blended by ``ikw``) -> corrective shape
driver (elbow angle drives ``flex``) -> shape-key blend in rest space ->
LBS (or DQS) skinning of vertices and normals.  ``evaluate`` resets the
pose first, so calls are order-independent and repeatable.

The mesh is procedural tubes/spheres fitted to the skeleton (this module
is rigging/animation, not modelling: there is no modelling API here, the
character is a fixed, inspectable asset).  Vertex weights blend across
joints (parent at the head end of each segment, child at the tail end),
so bends are smooth rather than hinged at one ring.

Honest limits: one fixed humanoid proportion set (height scales it),
analytic 2-bone IK only (no full-body solver; foot targets are keyed,
not ground-constrained), shape keys are the four named above, and
skinning is CPU pure-Python via ``rigging.skin`` -- see the proof's
budget numbers.  No GUI, no 2D.
"""
from __future__ import annotations

import math

from animation import Action, Clip, FCurve, Layer, Mixer, Strip, Track
from rigging import ShapeKeys, humanoid, skin, skin_normals

__all__ = [
    "Character", "build_character", "make_actions", "make_nla",
    "channel_names", "cheat_sheet", "PARTS", "IK_CHAINS", "SHAPE_KEYS",
    "DURATION",
]

DURATION = 2.4            # seconds of hero motion (>= 2s by design)
SHAPE_KEYS = ("flex", "breathe", "smile", "blink")
# chain -> (root bone, mid bone, pole point in rest space)
IK_CHAINS = {
    "hand.L": ("upper_arm.L", "forearm.L", (0.45, -1.0, 0.55)),
    "hand.R": ("upper_arm.R", "forearm.R", (-0.45, -1.0, 0.55)),
    "foot.L": ("thigh.L", "shin.L", (0.09, 1.0, 0.45)),
    "foot.R": ("thigh.R", "shin.R", (-0.09, 1.0, 0.45)),
}
PARTS = ("skin", "shirt", "pants", "shoes", "hair", "eyes", "mouth")
_AXES = ("x", "y", "z")
_AXIS_VEC = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _unit(a):
    n = math.sqrt(_dot(a, a))
    if n < 1e-12:
        raise ValueError(f"zero-length direction {a!r}")
    return _mul(a, 1.0 / n)


def _smoothstep(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def _frame(axis):
    """Two unit vectors perpendicular to ``axis`` (stable choice)."""
    helper = (0.0, 0.0, 1.0) if abs(axis[2]) < 0.9 else (0.0, 1.0, 0.0)
    u = _unit(_cross(helper, axis))
    return u, _cross(axis, u)


class _MeshBuilder:
    """Indexed vertices/faces plus per-vertex rig metadata."""

    def __init__(self):
        self.vertices = []
        self.faces = []          # (i, j, k, part)
        self.weights = []        # {bone: w}, sums to 1
        self.meta = []           # {part, bone, t, radial, tag}

    def _vertex(self, pos, weights, part, bone, t, radial, tag=""):
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("vertex needs positive bone weights")
        self.vertices.append(tuple(float(c) for c in pos))
        self.weights.append({b: w / total for b, w in weights.items()
                             if w > 1e-9})
        self.meta.append({"part": part, "bone": bone, "t": t,
                          "radial": radial, "tag": tag})
        return len(self.vertices) - 1

    def tube(self, a, b, radii_a, radii_b, part, weights_fn, bone,
             sides=20, rings=9, cap_a=0.55, cap_b=0.55, tag=""):
        """Elliptical tube a->b with rounded caps.

        ``weights_fn(t)`` gives bone weights at ring parameter t (0 at a,
        1 at b; caps clamp to the end weights).  Radii are (ru, rv) in
        the frame perpendicular to the tube axis.
        """
        axis = _unit(_sub(b, a))
        length = math.sqrt(_dot(_sub(b, a), _sub(b, a)))
        u, v = _frame(axis)
        stations = []            # (t, centre, radius_factor)
        for s in (1.0, 0.55):    # start cap, tip first
            stations.append((0.0, _add(a, _mul(axis, -cap_a * radii_a[0] * s)),
                             math.sqrt(max(0.0, 1.0 - s * s)) * 0.92 + 0.08))
        for i in range(rings + 1):
            t = i / rings
            stations.append((t, _add(a, _mul(_sub(b, a), t)), 1.0))
        for s in (0.55, 1.0):    # end cap
            stations.append((1.0, _add(b, _mul(axis, cap_b * radii_b[0] * s)),
                             math.sqrt(max(0.0, 1.0 - s * s)) * 0.92 + 0.08))
        ring_ids = []
        for t, centre, factor in stations:
            ru = (radii_a[0] + (radii_b[0] - radii_a[0]) * t) * factor
            rv = (radii_a[1] + (radii_b[1] - radii_a[1]) * t) * factor
            ids = []
            for j in range(sides):
                ang = 2.0 * math.pi * j / sides
                radial = _add(_mul(u, math.cos(ang)), _mul(v, math.sin(ang)))
                pos = _add(centre, _add(_mul(u, ru * math.cos(ang)),
                                        _mul(v, rv * math.sin(ang))))
                ids.append(self._vertex(pos, weights_fn(t), part, bone, t,
                                        radial, tag))
            ring_ids.append(ids)
        for r in range(len(ring_ids) - 1):
            for j in range(sides):
                j1 = (j + 1) % sides
                a0, a1 = ring_ids[r][j], ring_ids[r][j1]
                b0, b1 = ring_ids[r + 1][j], ring_ids[r + 1][j1]
                self.faces.append((a0, b0, b1, part))
                self.faces.append((a0, b1, a1, part))
        # cap fans
        for ring, centre_pos, t, flip in (
                (ring_ids[0], stations[0][1], 0.0, True),
                (ring_ids[-1], stations[-1][1], 1.0, False)):
            centre = self._vertex(centre_pos, weights_fn(t), part, bone, t,
                                  axis, tag)
            for j in range(sides):
                j1 = (j + 1) % sides
                face = (centre, ring[j1], ring[j]) if flip else \
                    (centre, ring[j], ring[j1])
                self.faces.append(face + (part,))
        return self

    def sphere(self, centre, radii, part, weights, bone, sides=20, rows=13,
               phi_max=math.pi, tag="", weights_fn=None):
        """UV sphere (phi from +Z).  ``weights_fn(pos)`` overrides weights."""
        ring_ids = []
        for i in range(rows + 1):
            phi = phi_max * i / rows
            ids = []
            for j in range(sides):
                theta = 2.0 * math.pi * j / sides
                direction = (math.sin(phi) * math.cos(theta),
                             math.sin(phi) * math.sin(theta),
                             math.cos(phi))
                pos = (centre[0] + radii[0] * direction[0],
                       centre[1] + radii[1] * direction[1],
                       centre[2] + radii[2] * direction[2])
                w = weights_fn(pos) if weights_fn else weights
                ids.append(self._vertex(pos, w, part, bone,
                                        i / rows, direction, tag))
            ring_ids.append(ids)
        for r in range(rows):
            for j in range(sides):
                j1 = (j + 1) % sides
                a0, a1 = ring_ids[r][j], ring_ids[r][j1]
                b0, b1 = ring_ids[r + 1][j], ring_ids[r + 1][j1]
                self.faces.append((a0, a1, b1, part))
                self.faces.append((a0, b1, b0, part))
        return self

    def normals(self):
        acc = [[0.0, 0.0, 0.0] for _ in self.vertices]
        for i, j, k, _part in self.faces:
            a, b, c = self.vertices[i], self.vertices[j], self.vertices[k]
            n = _cross(_sub(b, a), _sub(c, a))
            for idx in (i, j, k):
                acc[idx][0] += n[0]
                acc[idx][1] += n[1]
                acc[idx][2] += n[2]
        out = []
        for n in acc:
            length = math.sqrt(_dot(n, n))
            out.append(tuple(c / length for c in n) if length > 1e-12
                       else (0.0, 0.0, 1.0))
        return out


class Character:
    """Armature + skinned mesh + shape keys, evaluated by channel dict."""

    def __init__(self, height=1.8):
        if not (0.5 <= float(height) <= 3.0):
            raise ValueError(f"height must be 0.5..3.0 m, got {height!r}")
        self.height = float(height)
        self.armature = humanoid(self.height, name="wave16_hero")
        builder = _MeshBuilder()
        self._build_mesh(builder)
        self.vertices = builder.vertices
        self.faces = builder.faces
        self.weights = builder.weights
        self.meta = builder.meta
        self.normals = builder.normals()
        self.shape_keys = self._build_shape_keys()
        self._part_faces = {part: [f[:3] for f in self.faces
                                   if f[3] == part] for part in PARTS}
        self._np = None          # lazy numpy skinning cache

    # -- mesh -------------------------------------------------------------
    def _segment_weights(self, bone):
        """Weight fn for a tube on ``bone``: parent blends in at the head
        end, the (single) child at the tail end, own bone in between."""
        arm = self.armature
        parent = arm.bone(bone).parent
        children = arm.children(bone)
        child = children[0] if len(children) == 1 else None

        def weights(t):
            w = {bone: 1.0}
            if parent and t < 0.22:
                share = 0.55 * (1.0 - _smoothstep(t / 0.22))
                w[bone] -= share
                w[parent] = share
            if child and t > 0.78:
                share = 0.55 * _smoothstep((t - 0.78) / 0.22)
                w[bone] -= share
                w[child] = w.get(child, 0.0) + share
            return w
        return weights

    def _build_mesh(self, m):
        arm, h = self.armature, self.height
        s = h / 1.8                      # scale factor vs the 1.8 m design
        # bone -> (part, radii at head, radii at tail)
        segments = {
            "hips": ("pants", (0.165, 0.115), (0.150, 0.105)),
            "spine": ("shirt", (0.150, 0.105), (0.160, 0.110)),
            "chest": ("shirt", (0.175, 0.118), (0.155, 0.105)),
            "neck": ("skin", (0.052, 0.052), (0.048, 0.048)),
        }
        for side in ("L", "R"):
            segments[f"upper_arm.{side}"] = ("shirt", (0.066, 0.066),
                                             (0.052, 0.052))
            segments[f"forearm.{side}"] = ("skin", (0.050, 0.050),
                                           (0.038, 0.038))
            segments[f"hand.{side}"] = ("skin", (0.042, 0.020),
                                        (0.034, 0.016))
            segments[f"thigh.{side}"] = ("pants", (0.088, 0.088),
                                         (0.064, 0.064))
            segments[f"shin.{side}"] = ("pants", (0.060, 0.060),
                                        (0.044, 0.044))
            segments[f"foot.{side}"] = ("shoes", (0.052, 0.042),
                                        (0.046, 0.034))
        for bone, (part, ra, rb) in segments.items():
            m.tube(arm.rest_head(bone), arm.rest_tail(bone),
                   (ra[0] * s, ra[1] * s), (rb[0] * s, rb[1] * s), part,
                   self._segment_weights(bone), bone)
        # Joint balls: fill the bend, weighted half/half across the joint.
        joints = [("chest", "neck", 0.075, "skin"),
                  ("neck", "head", 0.062, "skin")]
        for side in ("L", "R"):
            joints += [(f"chest", f"upper_arm.{side}", 0.072, "shirt"),
                       (f"upper_arm.{side}", f"forearm.{side}", 0.054, "skin"),
                       (f"forearm.{side}", f"hand.{side}", 0.040, "skin"),
                       (f"hips", f"thigh.{side}", 0.090, "pants"),
                       (f"thigh.{side}", f"shin.{side}", 0.066, "pants"),
                       (f"shin.{side}", f"foot.{side}", 0.048, "shoes")]
        for parent, child, radius, part in joints:
            centre = arm.rest_head(child)
            m.sphere(centre, (radius * s,) * 3, part,
                     {parent: 0.5, child: 0.5}, child, sides=16, rows=10)
        # Head, hair cap, eyes, brows, nose, mouth.  +Y is forward.
        head_c = (0.0, 0.0, 0.933 * h)
        head_r = (0.105 * s, 0.115 * s, 0.135 * s)

        def head_weights(pos):
            neck_share = 0.35 * _smoothstep(
                (0.885 * h - pos[2]) / (0.06 * h)) if pos[2] < 0.885 * h \
                else 0.0
            return {"head": 1.0 - neck_share, "neck": neck_share}
        m.sphere(head_c, head_r, "skin", {"head": 1.0}, "head",
                 sides=28, rows=20, weights_fn=head_weights)
        m.sphere((0.0, -0.038 * s, head_c[2] + 0.042 * s),
                 (head_r[0] * 1.07, head_r[1] * 1.07, head_r[2] * 1.05),
                 "hair", {"head": 1.0}, "head", sides=28, rows=12,
                 phi_max=math.radians(82))
        for side, sign in (("L", 1.0), ("R", -1.0)):
            eye_c = (sign * 0.040 * s, 0.104 * s, head_c[2] + 0.022 * s)
            m.sphere(eye_c, (0.0145 * s, 0.010 * s, 0.016 * s), "eyes",
                     {"head": 1.0}, "head", sides=14, rows=10,
                     tag=f"eye.{side}")
            brow_a = (sign * 0.016 * s, 0.106 * s, head_c[2] + 0.052 * s)
            brow_b = (sign * 0.066 * s, 0.098 * s, head_c[2] + 0.058 * s)
            m.tube(brow_a, brow_b, (0.007 * s, 0.007 * s),
                   (0.006 * s, 0.006 * s), "hair",
                   lambda t: {"head": 1.0}, "head", sides=8, rings=3)
        m.sphere((0.0, 0.112 * s, head_c[2] - 0.018 * s),
                 (0.018 * s, 0.022 * s, 0.026 * s), "skin",
                 {"head": 1.0}, "head", sides=14, rows=10, tag="nose")
        mouth_y, mouth_z = 0.104 * s, head_c[2] - 0.062 * s
        m.tube((-0.036 * s, mouth_y, mouth_z), (0.036 * s, mouth_y, mouth_z),
               (0.0035 * s, 0.0028 * s), (0.0035 * s, 0.0028 * s), "mouth",
               lambda t: {"head": 1.0}, "head", sides=10, rings=8,
               tag="mouth")

    def _build_shape_keys(self):
        h, s = self.height, self.height / 1.8
        keys = ShapeKeys(self.vertices)
        flex, breathe, smile, blink = [], [], [], []
        for pos, meta in zip(self.vertices, self.meta):
            bone, t, radial, part = (meta["bone"], meta["t"],
                                     meta["radial"], meta["part"])
            # flex: bicep bulge (upper arm) + smaller forearm swell.
            amount = 0.0
            if bone.startswith("upper_arm"):
                amount = 0.042 * s * math.sin(math.pi * t) ** 1.5
            elif bone.startswith("forearm"):
                amount = 0.016 * s * math.sin(math.pi * t)
            flex.append(_mul(radial, amount))
            # breathe: chest/spine shirt expands radially (x/y only).
            if part == "shirt" and bone in ("chest", "spine"):
                g = math.exp(-(((pos[2] - 0.76 * h) / (0.09 * h)) ** 2))
                breathe.append((pos[0] * 0.13 * g, pos[1] * 0.20 * g, 0.0))
            else:
                breathe.append((0.0, 0.0, 0.0))
            # smile: mouth corners lift, cheeks rise.
            if part == "mouth":
                corner = (abs(pos[0]) / (0.036 * s)) ** 2
                smile.append((0.0, 0.006 * s, 0.024 * s * corner))
            elif part == "skin" and bone == "head" and pos[1] > 0.05 * s \
                    and pos[2] < 0.92 * h:
                g = math.exp(-(((pos[2] - 0.895 * h) / (0.035 * h)) ** 2))
                smile.append((0.0, 0.004 * s * g, 0.014 * s * g))
            else:
                smile.append((0.0, 0.0, 0.0))
            # blink: eyelid verts collapse toward the eye centre height.
            if part == "eyes":
                eye_z = 0.933 * h + 0.022 * s
                blink.append((0.0, 0.002 * s, -(pos[2] - eye_z) * 0.92))
            else:
                blink.append((0.0, 0.0, 0.0))
        keys.add_delta("flex", flex, slider_min=-0.5, slider_max=1.5)
        keys.add_delta("breathe", breathe, slider_min=-0.5, slider_max=1.5)
        keys.add_delta("smile", smile, slider_min=-0.5, slider_max=1.5)
        keys.add_delta("blink", blink, slider_min=0.0, slider_max=1.0)
        return keys

    # -- inspection -------------------------------------------------------
    @property
    def bone_names(self):
        return self.armature.names

    @property
    def vertex_count(self):
        return len(self.vertices)

    @property
    def triangle_count(self):
        return len(self.faces)

    def part_counts(self):
        return {part: len(faces) for part, faces in self._part_faces.items()}

    def summary(self):
        return {"height": self.height, "bones": len(self.bone_names),
                "bone_names": self.bone_names,
                "vertices": self.vertex_count,
                "triangles": self.triangle_count,
                "parts": self.part_counts(),
                "shape_keys": list(self.shape_keys.names),
                "ik_chains": sorted(IK_CHAINS)}

    # -- evaluation -------------------------------------------------------
    def apply_channels(self, channels):
        """Pose the armature from a channel dict; returns IK results.

        Unknown channels raise (a typo must not silently drop motion).
        Shape channels are validated here and consumed by ``evaluate``.
        """
        arm = self.armature
        arm.reset_pose()
        rotations, locations, ik_targets, ik_weights = {}, {}, {}, {}
        for name, value in channels.items():
            # Action.to_clip() names tracks "data_path[array_index]".
            if name.endswith("[0]"):
                name = name[:-3]
            parts = name.split(":")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"channel {name!r} is not finite: {value!r}")
            if parts[0] == "rot" and len(parts) == 3 and parts[2] in _AXES:
                arm.bone(parts[1])               # validate bone exists
                rotations.setdefault(parts[1], {})[parts[2]] = value
            elif parts[0] == "loc" and len(parts) == 3 and parts[2] in _AXES:
                arm.bone(parts[1])
                locations.setdefault(parts[1], {})[parts[2]] = value
            elif parts[0] == "ik" and len(parts) == 3 and parts[2] in _AXES:
                if parts[1] not in IK_CHAINS:
                    raise ValueError(f"unknown IK chain {parts[1]!r}; "
                                     f"chains: {sorted(IK_CHAINS)}")
                ik_targets.setdefault(parts[1], {})[parts[2]] = value
            elif parts[0] == "ikw" and len(parts) == 2:
                if parts[1] not in IK_CHAINS:
                    raise ValueError(f"unknown IK chain {parts[1]!r}; "
                                     f"chains: {sorted(IK_CHAINS)}")
                ik_weights[parts[1]] = min(1.0, max(0.0, value))
            elif parts[0] == "shape" and len(parts) == 2:
                if parts[1] not in self.shape_keys:
                    raise ValueError(f"unknown shape key {parts[1]!r}; "
                                     f"keys: {self.shape_keys.names}")
            else:
                raise ValueError(f"unknown channel {name!r}; see "
                                 f"channel_names()")
        for bone, axes in rotations.items():
            for axis in ("y", "x", "z"):          # down, swing, twist
                if axes.get(axis):
                    arm.rotate(bone, _AXIS_VEC[axis], axes[axis])
        for bone, axes in locations.items():
            offset = tuple(axes.get(a, 0.0) for a in _AXES)
            if not any(offset):
                continue
            if arm.bone(bone).parent is None:
                # Root bone: world offset -> local via rest rotation
                # transpose (same result as Armature.move, no evaluate).
                rest = arm.bone(bone).rest_matrix()
                local = tuple(sum(rest[row][col] * offset[row]
                                  for row in range(3)) for col in range(3))
                arm.set_location(bone, local)
            else:
                arm.move(bone, offset)
        results = {}
        for chain, axes in ik_targets.items():
            weight = ik_weights.get(chain, 1.0)
            if weight <= 0.0:
                continue
            root, mid, pole = IK_CHAINS[chain]
            scale = self.height / 1.8
            if len(axes) < 3:
                current = arm.tail(mid)
                target = tuple(axes.get(a, current[i])
                               for i, a in enumerate(_AXES))
            else:
                target = tuple(axes[a] for a in _AXES)
            result = arm.solve_ik(root, mid, target,
                                  pole=_mul(pole, scale), blend=weight)
            end = arm.tail(mid)
            results[chain] = {"target": target, "end": end,
                              "distance": math.dist(end, target),
                              "reached": bool(result.reached),
                              "weight": weight}
        # Foot-flat: IK orients the shin, so re-pitch each foot bone to
        # its keyed absolute toe pitch (rot:foot.*:x, 0 = flat forward).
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
            # Desired pitch is toe-up-positive degrees from flat; the
            # correction sign is verified in tests via toe height.
            arm.rotate(bone, (1.0, 0.0, 0.0), desired - current)
        return results

    def evaluate(self, t=0.0, mixer=None, channels=None, method="lbs",
                 corrective=True):
        """One frame: pose + shape keys + skinning, as plain data.

        ``mixer`` is an ``animation.Mixer`` (NLA stack) sampled at ``t``;
        or pass a raw ``channels`` dict.  With neither, the rest pose.
        ``corrective`` drives ``flex`` from the more-bent elbow angle
        (max with the channel value), Blender corrective-key style.
        """
        if mixer is not None and channels is not None:
            raise ValueError("pass mixer or channels, not both")
        if method not in ("lbs", "dqs"):
            raise ValueError(f"method must be 'lbs' or 'dqs', got {method!r}")
        channels = dict(mixer.sample(float(t))) if mixer is not None \
            else dict(channels or {})
        ik = self.apply_channels(channels)
        shapes = {name: float(channels.get(f"shape:{name}", 0.0))
                  for name in SHAPE_KEYS}
        elbow = max(self.armature.pose_angle("forearm.L"),
                    self.armature.pose_angle("forearm.R"))
        if corrective:
            driven = self.shape_keys.drive("flex", elbow, 25.0, 110.0)
            shapes["flex"] = max(shapes["flex"], driven)
        posed = self.armature.evaluate()
        if method == "lbs":
            vertices, normals = self._skin_fast(
                shapes, {n: p.skin_matrix for n, p in posed.items()})
        else:  # dqs: reference implementation in rigging
            posed_base = self.shape_keys.blend(shapes, clamp=True)
            vertices = skin(posed_base, self.weights, self.armature,
                            method=method)
            normals = skin_normals(self.normals, self.weights,
                                   self.armature, method=method)
        joints = {name: {"head": p.head, "tail": p.tail}
                  for name, p in posed.items()}
        return {"t": float(t), "channels": channels, "shapes": shapes,
                "elbow_deg": elbow, "ik": ik, "joints": joints,
                "vertices": vertices, "normals": normals,
                "method": method}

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
                      for name in SHAPE_KEYS}
            self._np = {"bones": bones, "idx": idx, "wts": wts,
                        "base": base, "deltas": deltas,
                        "normals": np.asarray(self.normals, dtype=float)}
        return self._np

    def _skin_fast(self, shapes, skin_matrices=None):
        """Vectorised LBS (numpy).  Verified against rigging.skin in the
        wave16 tests; DQS uses the reference path in rigging."""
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
        gathered = mats[cache["idx"]]                  # (N, K, 4, 4)
        hom = np.concatenate([posed, np.ones((len(posed), 1))], axis=1)
        moved = np.einsum("nkij,nj->nki", gathered, hom)[:, :, :3]
        vertices = np.einsum("nk,nki->ni", cache["wts"], moved)
        rot = gathered[:, :, :3, :3]
        nmoved = np.einsum("nkij,nj->nki", rot, cache["normals"])
        normals = np.einsum("nk,nki->ni", cache["wts"], nmoved)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.where(lengths < 1e-12, 1.0, lengths)
        return ([tuple(row) for row in vertices.tolist()],
                [tuple(row) for row in normals.tolist()])

    def posed_meshes(self, t=0.0, mixer=None, channels=None, method="lbs"):
        """{part: (positions, normals)} expanded triangles (numpy f4),
        ready for ``ashen_core.Mesh`` -- one mesh per material part."""
        frame = self.evaluate(t, mixer=mixer, channels=channels,
                              method=method)
        return self.meshes_from_frame(frame)

    def meshes_from_frame(self, frame):
        """Expanded per-part triangles from an ``evaluate`` frame
        (avoids evaluating twice when you need info + meshes)."""
        import numpy as np
        verts = np.asarray(frame["vertices"], dtype="f4")
        norms = np.asarray(frame["normals"], dtype="f4")
        out = {}
        for part, faces in self._part_faces.items():
            if not faces:
                continue
            idx = np.asarray(faces, dtype=np.int64).reshape(-1)
            out[part] = (verts[idx], norms[idx])
        return out


def build_character(height=1.8):
    """The wave16 hero character (see module docstring)."""
    return Character(height)


def channel_names(character=None):
    """Every channel the character accepts (for action authoring)."""
    character = character or build_character()
    names = []
    for bone in character.bone_names:
        names += [f"rot:{bone}:{a}" for a in _AXES]
        names += [f"loc:{bone}:{a}" for a in _AXES]
    for chain in IK_CHAINS:
        names += [f"ik:{chain}:{a}" for a in _AXES] + [f"ikw:{chain}"]
    names += [f"shape:{name}" for name in SHAPE_KEYS]
    return names


# --------------------------------------------------------------------------
# Actions + NLA stack for the hero motion (2.4 s: walk-in-place, wave,
# flex pulse, blinks -- every subsystem visible in one take)
# --------------------------------------------------------------------------

def _fcurve(channel, keys, interpolation="bezier"):
    curve = FCurve(channel, 0, group=channel.split(":")[0])
    for time, value in keys:
        curve.insert(time, value, interpolation)
    return curve


def _locomotion_action(character):
    """1.2 s gait cycle as a Blender-style Action (F-curves, seconds).

    Feet are IK targets on a gait ellipse (planted back-sweep, lifted
    forward swing); hips bob/sway; spine/chest counter-rotate; the left
    arm FK-swings; the right arm FK-swings too (the wave layer later
    replaces it via IK).  Strip repeat=2 makes the 2.4 s take.
    """
    h, s = character.height, character.height / 1.8
    curves = []

    def sine(channel, keys):
        curves.append(_fcurve(channel, keys))

    # Hips: bob twice per cycle, sway once, slight forward lean on spine.
    sine("loc:hips:z", [(0.0, -0.028 * s), (0.3, -0.062 * s),
                        (0.6, -0.028 * s), (0.9, -0.062 * s),
                        (1.2, -0.028 * s)])
    sine("loc:hips:x", [(0.0, 0.03 * s), (0.6, -0.03 * s), (1.2, 0.03 * s)])
    sine("rot:hips:z", [(0.0, 4.0), (0.6, -4.0), (1.2, 4.0)])
    sine("rot:spine:x", [(0.0, -6.0), (1.2, -6.0)])
    sine("rot:chest:y", [(0.0, -7.0), (0.6, 7.0), (1.2, -7.0)])
    sine("rot:head:y", [(0.0, 5.0), (0.6, -5.0), (1.2, 5.0)])
    sine("rot:head:x", [(0.0, 3.0), (1.2, 3.0)])
    # Left arm FK: down (y) + swing (x), elbow soft bend.
    sine("rot:upper_arm.L:y", [(0.0, 68.0), (1.2, 68.0)])
    sine("rot:upper_arm.L:x", [(0.0, -24.0), (0.6, 24.0), (1.2, -24.0)])
    sine("rot:forearm.L:x", [(0.0, 18.0), (0.6, 38.0), (1.2, 18.0)])
    # Right arm FK baseline (wave layer fades IK over this).
    sine("rot:upper_arm.R:y", [(0.0, -68.0), (1.2, -68.0)])
    sine("rot:upper_arm.R:x", [(0.0, 24.0), (0.6, -24.0), (1.2, 24.0)])
    sine("rot:forearm.R:x", [(0.0, 38.0), (0.6, 18.0), (1.2, 38.0)])
    sine("ikw:hand.R", [(0.0, 0.0), (1.2, 0.0)])
    # Rest wrist position: the IK target the wave layer blends from.
    wrist = character.armature.rest_tail("forearm.R")
    for axis, value in zip(_AXES, wrist):
        sine(f"ik:hand.R:{axis}", [(0.0, value), (1.2, value)])
    # Feet IK: gait ellipse per foot, half a cycle apart.  Ankle rest
    # z=0.06 m; stride +-0.20 m, lift 0.16 m.  Toe pitch follows phase.
    for side, phase in (("L", 0.0), ("R", 0.6)):
        x = (0.05 * h) * (1.0 if side == "L" else -1.0)
        ys, zs, toe = [], [], []
        for i in range(9):
            t = 1.2 * i / 8
            u = 2.0 * math.pi * ((t - phase) % 1.2) / 1.2
            ys.append((t, 0.20 * s * math.sin(u)))
            zs.append((t, 0.068 * s + 0.16 * s * max(0.0, math.sin(u + 0.9)) ** 1.5
                       if math.cos(u) > 0 else 0.068 * s))
            toe.append((t, 12.0 * math.cos(u)))
        sine(f"ik:foot.{side}:x", [(0.0, x), (1.2, x)])
        sine(f"ik:foot.{side}:y", ys)
        sine(f"ik:foot.{side}:z", zs)
        sine(f"ikw:foot.{side}", [(0.0, 1.0), (1.2, 1.0)])
        sine(f"rot:foot.{side}:x", toe)
    sine("shape:breathe", [(0.0, 0.15), (0.6, 0.75), (1.2, 0.15)])
    sine("shape:flex", [(0.0, 0.0), (1.2, 0.0)])
    sine("shape:smile", [(0.0, 0.0), (1.2, 0.0)])
    sine("shape:blink", [(0.0, 0.0), (1.2, 0.0)])
    action = Action("locomotion", curves,
                    markers=[(0.0, "contact_L"), (0.6, "contact_R")])
    return action


def _wave_clip(character):
    """Right-hand wave: IK target circles overhead, hand flaps (FK),
    smile rises.  Keyed 0..1.6 s; the strip places/fades it."""
    s = character.height / 1.8
    clip = Clip("wave")
    centre = (-0.47 * s, 0.14 * s, 1.70 * s)
    for i in range(17):
        t = 1.6 * i / 16
        u = 2.0 * math.pi * 2.0 * t / 1.6        # two circles
        clip.key("ik:hand.R:x", t, centre[0] + 0.09 * s * math.cos(u),
                 "ease_in_out_sine" if i < 16 else "linear")
        clip.key("ik:hand.R:y", t, centre[1] + 0.05 * s * math.sin(u))
        clip.key("ik:hand.R:z", t, centre[2] + 0.07 * s * math.sin(u))
        clip.key("rot:hand.R:z", t, 28.0 * math.sin(u))
    clip.key("ikw:hand.R", 0.0, 1.0)
    clip.key("ikw:hand.R", 1.6, 1.0)
    for t, v in ((0.0, 0.0), (0.35, 1.0), (1.25, 1.0), (1.6, 0.25)):
        clip.key("shape:smile", t, v, "ease_in_out_sine")
    return clip


def _flex_clip():
    """Additive flex pulse (NLA 'add' layer over the corrective driver)."""
    clip = Clip("flex_pulse")
    for t, v in ((0.0, 0.0), (0.25, 0.85), (0.5, 0.0), (0.75, 0.85),
                 (1.0, 0.0)):
        clip.key("shape:flex", t, v, "ease_in_out_sine")
    for t, v in ((0.0, 0.0), (0.25, -4.0), (0.5, 0.0), (0.75, -4.0),
                 (1.0, 0.0)):
        clip.key("rot:chest:x", t, v, "ease_in_out_sine")
    return clip


def _blink_clip():
    clip = Clip("blink")
    for t, v in ((0.0, 0.0), (0.1, 1.0), (0.18, 0.0), (0.9, 0.0),
                 (1.0, 1.0), (1.08, 0.0), (1.2, 0.0)):
        clip.key("shape:blink", t, v)
    return clip


def make_actions(character=None):
    """{'locomotion': Action, 'wave': Clip, 'flex': Clip, 'blink': Clip}"""
    character = character or build_character()
    return {"locomotion": _locomotion_action(character),
            "wave": _wave_clip(character),
            "flex": _flex_clip(),
            "blink": _blink_clip()}


def make_nla(character=None, actions=None):
    """The hero NLA stack (bottom -> top):

    locomotion  Action strip, repeat=2 (1.2 s gait x2 = 2.4 s take)
    wave        replace strip 0.45..2.05 s, 0.45 s fades (IK hand+smile)
    flex        additive strip, two pulses, mode='add'
    blink       replace strip over the whole take (shape:blink only)
    """
    character = character or build_character()
    actions = actions or make_actions(character)
    base = {f"shape:{name}": 0.0 for name in SHAPE_KEYS}
    mixer = Mixer(base=base)
    loco = actions["locomotion"]
    if isinstance(loco, Action):
        # Action.to_clip() names tracks "data_path[0]"; rename to the
        # bare channel so upper NLA layers blend against them.
        clip = Clip(loco.name, duration=loco.duration or None)
        for track in loco.to_clip().tracks.values():
            name = track.name[:-3] if track.name.endswith("[0]") \
                else track.name
            clip.add_track(Track(name, [(k.time, k.value, k.easing)
                                        for k in track.keys]))
        loco = clip
    mixer.add_layer(Layer("locomotion", [
        Strip(loco, start=0.0, repeat=2.0)]))
    mixer.add_layer(Layer("wave", [
        Strip(actions["wave"], start=0.45, blend_in=0.45, blend_out=0.45,
              mode="replace")]))
    mixer.add_layer(Layer("flex", [
        Strip(actions["flex"], start=0.7, repeat=1.0, mode="add"),
        Strip(actions["flex"], start=1.4, repeat=1.0, mode="add")]))
    mixer.add_layer(Layer("blink", [
        Strip(actions["blink"], start=0.0, repeat=2.0, mode="replace")]))
    return mixer


def cheat_sheet():
    return """wave16_rig_character -- integrated rigged character
  hero = build_character(height=1.8)   # 17 bones, skinned mesh, 4 shape keys
  nla = make_nla(hero)                 # locomotion+wave+flex+blink, 2.4s
  frame = hero.evaluate(t, nla)        # vertices/normals/joints/ik/shapes
  meshes = hero.posed_meshes(t, nla)   # {part: (pos, normals)} for Mesh
  hero.evaluate(t, channels={...})     # or drive channels directly
  channels: rot:<bone>:<xyz> deg | loc:<bone>:<xyz> m |
            ik:<hand|foot>.<L|R>:<xyz> m | ikw:<chain> 0..1 |
            shape:<flex|breathe|smile|blink>
  method='dqs' for dual-quaternion skinning (volume-preserving twist)
  actions = make_actions(hero)         # locomotion Action + 3 Clips"""
