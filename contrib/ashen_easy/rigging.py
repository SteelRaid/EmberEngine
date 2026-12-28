"""Easy rigging for Ashen (Z-up): bones, FK, 2-bone IK, shape keys, skinning.

Pure Python, stdlib only, no modelling -- you bring the vertices, this moves
them::

    from rigging import Armature, ShapeKeys, skin, auto_weights, humanoid

    arm = Armature()
    arm.add_chain(["upper_arm", "forearm", "hand"],
                  [(0, 0, 1.4), (0.3, 0, 1.4), (0.55, 0, 1.4), (0.7, 0, 1.4)])
    arm.rotate("upper_arm", axis=(0, 0, 1), degrees=45)   # FK, rest-world axis
    result = arm.solve_ik("upper_arm", "forearm",
                          target=(0.3, 0.2, 1.1), pole=(0.3, -1, 1.4))
    print(result.reached, arm.tail("forearm"))             # wrist position

    keys = ShapeKeys(base_vertices)
    keys.add("smile", smile_vertices)
    posed = skin(keys.blend({"smile": 0.5}), weights, arm)  # shape, then skin

Conventions
-----------
* Metres, Z-up, right-handed (same as Ashen Core).  Angles are degrees.
* A bone runs ``head`` -> ``tail``; its local +Y axis points head->tail
  (Blender-style), ``roll`` twists the local X/Z axes around Y.
* ``rotate``/``set_rotation`` axes are in *armature rest space* by default
  (``space="world"``): rotating a bone that points +X around (0, 0, 1)
  swings it toward +Y, and around (0, -1, 0) lifts it toward +Z,
  whatever its roll.  ``space="local"`` uses the
  bone's own axes (local +Y is along the bone, so that is pure twist).
* Skinning is classic linear blend skinning (LBS): each vertex is moved by
  the weighted average of its bones' skin matrices
  ``posed_world @ inverse(rest_world)``.  At rest pose every skin matrix is
  the identity, so vertices do not move.  Weights are normalised for you.
* Shape keys are absolute target positions stored as deltas from the base;
  ``blend`` adds ``value * delta`` per key.  Values outside 0..1 extrapolate
  unless you pass ``clamp=True``.

Depth (Blender-shaped, still no GUI/modelling): analytic 2-bone IK plus
FABRIK multi-bone chains (``solve_ik_chain``, optional stretch) and polyline
spline IK (``solve_spline_ik``); FK/IK switch blending (``ik_fk_blend``),
pose blending/library, pose retargeting between armatures; bone constraints
(copy rotation/location, damped track, stretch-to, limit/hinge rotation);
linear-blend *and* dual-quaternion skinning (``skin(..., method="dqs")``
keeps volume under strong twists where LBS candy-wrappers), skinned normals;
shape keys with slider ranges, mute, vertex-group masks, relative-to keys
and angle-driven correctives; weight smoothing/mirroring/symmetrising.

Honest limits: FABRIK is position-only (minimal-twist orientation, no
iTaSC-style joint limits inside the solver -- use ``hinge_rotation`` /
``clamp_rotation`` after), spline IK follows a polyline with no roll
control, retargeting assumes similar rest orientations, and there is no
weight-painting UI (``auto_weights`` is inverse-distance to bone segments,
not Blender's heat diffusion -- a starting point, then smooth/mirror).
Unreachable IK targets clamp (or stretch, if asked) and report
``reached=False``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "Armature", "Bone", "BonePose", "IKResult", "ChainIKResult",
    "ShapeKeys", "Rig", "PoseLibrary",
    "humanoid", "skin", "skin_dqs", "skin_normals", "deform",
    "auto_weights", "weights_from_groups",
    "normalize_weights", "prune_weights", "blend_shapes",
    "smooth_weights", "mirror_weights", "symmetrize_weights",
    "mirror_bone_name", "corrective_value", "retarget_pose",
    "solve_two_bone_ik", "transform_point", "identity_matrix",
    "cheat_sheet",
    # breadth: envelopes / b-bones / vertex groups / weight-paint ops /
    # rotation modes / pose flip + apply-as-rest
    "envelope_weights", "bbone_points", "VertexGroups",
    "clean_weights", "quantize_weights", "weight_levels",
    "gradient_weights", "transfer_weights",
    "euler_to_quaternion", "quaternion_to_euler", "flip_pose",
    "apply_pose_as_rest", "INHERIT_SCALE_MODES", "ROTATION_ORDERS",
]

Vec = tuple          # (x, y, z) floats, Z up, metres
Quat = tuple         # (w, x, y, z), unit length
Mat4 = tuple         # 4 rows x 4 cols, transforms column vectors: M @ (x,y,z,1)

_EPS = 1e-12


# ------------------------------------------------------------------ helpers
def _vec(value, name="vector"):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be three numbers, got {value!r}") from exc
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return (x, y, z)


def _num(value, name, lo=None, hi=None):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _name(value, what="name"):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def _len(a): return math.sqrt(_dot(a, a))


def _unit(a, name="direction"):
    n = _len(a)
    if n < _EPS:
        raise ValueError(f"{name} must have nonzero length, got {a!r}")
    return _mul(a, 1.0 / n)


def _clamp(v, lo, hi): return lo if v < lo else hi if v > hi else v


def _vertices(value, name="vertices"):
    try:
        return [_vec(v, f"{name}[{i}]") for i, v in enumerate(value)]
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable of (x, y, z)") from exc


# --------------------------------------------------------------- quaternions
def _q_norm(q):
    n = math.sqrt(sum(c * c for c in q))
    if n < _EPS:
        raise ValueError(f"quaternion must be nonzero, got {q!r}")
    return tuple(c / n for c in q)


def _q_mul(a, b):
    """Quaternion product a*b: applies b first, then a."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def _q_axis_angle(axis, degrees):
    axis = _unit(_vec(axis, "axis"), "axis")
    half = math.radians(_num(degrees, "degrees")) / 2.0
    s = math.sin(half)
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def _q_to_mat3(q):
    w, x, y, z = _q_norm(q)
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def _q_from_mat3(m):
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = (s / 4, (m[2][1] - m[1][2]) / s,
             (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = ((m[2][1] - m[1][2]) / s, s / 4,
             (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, s / 4,
             (m[1][2] + m[2][1]) / s)
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s,
             (m[1][2] + m[2][1]) / s, s / 4)
    return _q_norm(q)


def _q_slerp(a, b, t):
    a, b = _q_norm(a), _q_norm(b)
    dot = sum(x * y for x, y in zip(a, b))
    if dot < 0:                      # shortest path
        b, dot = tuple(-c for c in b), -dot
    if dot > 0.9995:
        return _q_norm(tuple(x + t * (y - x) for x, y in zip(a, b)))
    theta = math.acos(_clamp(dot, -1.0, 1.0))
    sin_theta = math.sin(theta)
    wa = math.sin((1 - t) * theta) / sin_theta
    wb = math.sin(t * theta) / sin_theta
    return tuple(wa * x + wb * y for x, y in zip(a, b))


def _q_arc(u, v):
    """Shortest-arc quaternion rotating unit vector u onto unit vector v."""
    dot = _clamp(_dot(u, v), -1.0, 1.0)
    if dot > 1.0 - 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -1.0 + 1e-12:           # opposite: any perpendicular axis
        ref = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0)
        axis = _unit(_cross(u, ref))
        return (0.0, axis[0], axis[1], axis[2])
    axis = _cross(u, v)
    return _q_norm((1.0 + dot, axis[0], axis[1], axis[2]))


# ------------------------------------------------------------------ matrices
def identity_matrix():
    return ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def _mat4(rot3, trans):
    return ((rot3[0][0], rot3[0][1], rot3[0][2], trans[0]),
            (rot3[1][0], rot3[1][1], rot3[1][2], trans[1]),
            (rot3[2][0], rot3[2][1], rot3[2][2], trans[2]),
            (0.0, 0.0, 0.0, 1.0))


def _mat4_mul(a, b):
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4))
        for r in range(4))


def _mat4_rigid_inverse(m):
    """Inverse of a rotation+translation matrix (all matrices here are)."""
    rot_t = tuple(tuple(m[c][r] for c in range(3)) for r in range(3))
    t = (m[0][3], m[1][3], m[2][3])
    inv_t = tuple(-sum(rot_t[r][k] * t[k] for k in range(3)) for r in range(3))
    return _mat4(rot_t, inv_t)


def _mat3_transpose(m):
    return tuple(tuple(m[c][r] for c in range(3)) for r in range(3))


def _mat3_vec(m, v):
    return tuple(sum(m[r][k] * v[k] for k in range(3)) for r in range(3))


def _mat4_rot(m):
    return tuple(tuple(m[r][c] for c in range(3)) for r in range(3))


def _mat3_mul(a, b):
    return tuple(tuple(sum(a[r][k] * b[k][c] for k in range(3))
                       for c in range(3)) for r in range(3))


def _mat4_affine_inverse(m):
    """Inverse of an affine 4x4 (rotation/scale + translation)."""
    a, b, c = m[0][0], m[0][1], m[0][2]
    d, e, f = m[1][0], m[1][1], m[1][2]
    g, h, i = m[2][0], m[2][1], m[2][2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < _EPS:
        raise ValueError("matrix is singular, cannot invert")
    inv = (
        ((e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det),
        ((f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det),
        ((d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det),
    )
    t = (m[0][3], m[1][3], m[2][3])
    inv_t = tuple(-sum(inv[r][k] * t[k] for k in range(3)) for r in range(3))
    return _mat4(inv, inv_t)


def _orthonormalize3(m):
    """Nearest rotation-ish basis: normalise columns, Gram-Schmidt."""
    cols = [(m[0][c], m[1][c], m[2][c]) for c in range(3)]
    x = _unit(cols[0], "matrix column")
    y = _unit(_sub(cols[1], _mul(x, _dot(cols[1], x))), "matrix column")
    z = _cross(x, y)
    return ((x[0], y[0], z[0]), (x[1], y[1], z[1]), (x[2], y[2], z[2]))


def _scale_matrix(scale):
    return ((scale[0], 0.0, 0.0, 0.0), (0.0, scale[1], 0.0, 0.0),
            (0.0, 0.0, scale[2], 0.0), (0.0, 0.0, 0.0, 1.0))


def transform_point(matrix, point):
    """Apply a 4x4 matrix (rows) to an (x, y, z) point."""
    p = _vec(point, "point")
    try:
        rows = [tuple(float(v) for v in row) for row in matrix]
    except (TypeError, ValueError) as exc:
        raise ValueError("matrix must be 4 rows of 4 numbers") from exc
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise ValueError("matrix must be 4 rows of 4 numbers")
    return tuple(rows[r][0] * p[0] + rows[r][1] * p[1]
                 + rows[r][2] * p[2] + rows[r][3] for r in range(3))


def _transform(matrix, p):
    return (matrix[0][0] * p[0] + matrix[0][1] * p[1]
            + matrix[0][2] * p[2] + matrix[0][3],
            matrix[1][0] * p[0] + matrix[1][1] * p[1]
            + matrix[1][2] * p[2] + matrix[1][3],
            matrix[2][0] * p[0] + matrix[2][1] * p[1]
            + matrix[2][2] * p[2] + matrix[2][3])


# --------------------------------------------------------------------- bones
INHERIT_SCALE_MODES = ("full", "none", "fix_shear")


@dataclass
class Bone:
    """One bone in rest pose.  Build via ``Armature.add_bone``/``add_chain``.

    Blender edit-bone properties: ``use_connect`` (head locked to parent
    tail), ``inherit_rotation``, ``inherit_scale`` ('full'/'none'/
    'fix_shear'), ``deform`` (False = control bone, never skins),
    envelope ``envelope_distance`` + ``head_radius``/``tail_radius``,
    ``bbone_segments`` with ease in/out, ``collections`` (bone
    collections), ``hide``, ``custom_shape`` (widget name, data only),
    ``color``."""
    name: str
    head: Vec
    tail: Vec
    parent: str | None = None
    roll: float = 0.0                # degrees, twists local X/Z around +Y
    use_connect: bool = False
    inherit_rotation: bool = True
    inherit_scale: str = "full"
    deform: bool = True
    envelope_distance: float = 0.25
    head_radius: float = 0.1
    tail_radius: float = 0.1
    bbone_segments: int = 1
    bbone_ease_in: float = 0.0
    bbone_ease_out: float = 0.0
    collections: tuple = ()
    hide: bool = False
    custom_shape: str | None = None
    color: str | None = None

    def __post_init__(self):
        self.name = _name(self.name, "bone name")
        self.head = _vec(self.head, f"{self.name} head")
        self.tail = _vec(self.tail, f"{self.name} tail")
        if self.parent is not None:
            self.parent = _name(self.parent, "parent name")
        self.roll = _num(self.roll, "roll")
        if self.use_connect and self.parent is None:
            raise ValueError("use_connect needs a parent bone")
        if self.inherit_scale not in INHERIT_SCALE_MODES:
            raise ValueError(f"inherit_scale must be one of "
                             f"{INHERIT_SCALE_MODES}")
        for field_name in ("envelope_distance", "head_radius",
                           "tail_radius"):
            setattr(self, field_name,
                    _num(getattr(self, field_name), field_name, lo=0.0))
        if int(self.bbone_segments) != self.bbone_segments \
                or not 1 <= self.bbone_segments <= 64:
            raise ValueError("bbone_segments must be an int in 1..64")
        self.bbone_segments = int(self.bbone_segments)
        self.bbone_ease_in = _num(self.bbone_ease_in, "bbone_ease_in",
                                  lo=0.0, hi=1.0)
        self.bbone_ease_out = _num(self.bbone_ease_out, "bbone_ease_out",
                                   lo=0.0, hi=1.0)
        self.collections = tuple(_name(c, "collection")
                                 for c in self.collections)
        if self.length < 1e-9:
            raise ValueError(
                f"bone {self.name!r} has zero length: head and tail must "
                f"differ, got head={self.head} tail={self.tail}")

    @property
    def length(self):
        return _len(_sub(self.tail, self.head))

    @property
    def direction(self):
        """Rest direction head->tail, unit length."""
        return _mul(_sub(self.tail, self.head), 1.0 / self.length)

    def rest_axes(self):
        """(X, Y, Z) local axes in rest space; Y is along the bone."""
        y = self.direction
        ref = (0.0, 0.0, 1.0) if abs(y[2]) < 0.9 else (1.0, 0.0, 0.0)
        x = _unit(_cross(y, ref))
        z = _cross(x, y)
        if self.roll:
            c = math.cos(math.radians(self.roll))
            s = math.sin(math.radians(self.roll))
            x, z = _sub(_mul(x, c), _mul(z, s)), _add(_mul(x, s), _mul(z, c))
        return x, y, z

    def rest_matrix(self):
        """Rest world matrix: local (0,0,0) is the head, (0,length,0) tail."""
        x, y, z = self.rest_axes()
        rot = ((x[0], y[0], z[0]), (x[1], y[1], z[1]), (x[2], y[2], z[2]))
        return _mat4(rot, self.head)


@dataclass(frozen=True)
class BonePose:
    """Where one bone ended up after FK/IK evaluation."""
    name: str
    head: Vec
    tail: Vec
    matrix: Mat4                     # posed world matrix
    skin_matrix: Mat4                # posed @ inverse(rest); identity at rest
    rest_matrix: Mat4


@dataclass(frozen=True)
class IKResult:
    root: str
    mid: str
    target: Vec
    end: Vec                         # achieved end-effector (mid tail)
    elbow: Vec                       # achieved mid joint (mid head)
    reached: bool                    # end is at the target (within 1e-6)
    distance: float                  # |end - target|


@dataclass(frozen=True)
class ChainIKResult:
    names: tuple                     # chain bone names, root -> end
    target: Vec
    end: Vec                         # achieved end-effector position
    joints: tuple                    # achieved joint positions (len = bones+1)
    reached: bool
    distance: float                  # |end - target|
    iterations: int                  # FABRIK iterations used (0 = spline)
    stretched: float = 1.0           # length multiplier applied (1 = none)


class Armature:
    """A skeleton plus a pose.  FK by rotating bones; children follow.

        arm = Armature()
        arm.add_bone("hips", (0, 0, 1.0), (0, 0, 1.2))
        arm.add_chain(["thigh", "shin"], [(0.1, 0, 1.0), (0.1, 0, 0.5),
                                          (0.1, 0, 0.05)], parent="hips")
        arm.rotate("thigh", axis=(1, 0, 0), degrees=30)   # swing leg forward (+Y)
        arm.head("shin"), arm.tail("shin")                # posed joints
    """

    def __init__(self, name="armature"):
        self.name = _name(name, "armature name")
        self._bones = {}             # name -> Bone, insertion ordered
        self._pose = {}              # name -> [quaternion, location]
        self._scale = {}             # name -> (sx, sy, sz) pose scale
        self._locks = {}             # name -> {channel: (bool,bool,bool)}
        self._collection_visible = {}  # collection -> bool
        self.pose_position = "pose"  # or "rest" (Blender Rest Position)

    # -- construction ------------------------------------------------------
    def add_bone(self, name, head, tail, parent=None, roll=0.0, **kw):
        """Add one bone.  ``parent`` must already exist (or be None).
        Extra keywords are Bone properties (use_connect, deform,
        inherit_rotation, collections, bbone_segments, ...)."""
        if kw.get("use_connect") and parent in self._bones:
            head = self._bones[parent].tail   # connected: head locked
        bone = Bone(name, head, tail, parent, roll, **kw)
        if bone.name in self._bones:
            raise ValueError(f"bone {bone.name!r} already exists; "
                             f"bones: {self.names}")
        if parent is not None and parent not in self._bones:
            raise ValueError(f"parent bone {parent!r} does not exist yet; "
                             f"add it first (bones: {self.names})")
        self._bones[bone.name] = bone
        self._pose[bone.name] = [(1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
        self._scale[bone.name] = (1.0, 1.0, 1.0)
        return bone

    def add_chain(self, names, joints, parent=None):
        """Add connected bones through ``joints``: bone i is joints[i]->[i+1].

        ``names`` needs exactly ``len(joints) - 1`` entries.  The first bone's
        parent is ``parent``; each later bone parents to the previous one.
        Returns the list of names.  Nothing is added if validation fails.
        """
        names = [_name(n, "bone name") for n in names]
        joints = [_vec(j, f"joints[{i}]") for i, j in enumerate(joints)]
        if len(joints) < 2:
            raise ValueError("a chain needs at least 2 joints")
        if len(names) != len(joints) - 1:
            raise ValueError(f"{len(joints)} joints need {len(joints) - 1} "
                             f"bone names, got {len(names)}: {names}")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate bone names in chain: {names}")
        clash = [n for n in names if n in self._bones]
        if clash:
            raise ValueError(f"bones already exist: {clash}")
        if parent is not None and parent not in self._bones:
            raise ValueError(f"parent bone {parent!r} does not exist yet")
        for i, n in enumerate(names):          # validate before mutating
            Bone(n, joints[i], joints[i + 1])
        for i, n in enumerate(names):
            self.add_bone(n, joints[i], joints[i + 1],
                          parent=parent if i == 0 else names[i - 1])
        return list(names)

    def remove_bone(self, name, reparent_children=False):
        """Remove a bone.  Children block removal unless reparented upward."""
        bone = self.bone(name)
        kids = self.children(name)
        if kids and not reparent_children:
            raise ValueError(f"bone {name!r} has children {kids}; pass "
                             f"reparent_children=True to attach them to "
                             f"{bone.parent!r} instead")
        for kid in kids:
            self._bones[kid].parent = bone.parent
        del self._bones[name], self._pose[name], self._scale[name]
        return self

    def set_parent(self, name, parent):
        """Reparent a bone (rest head/tail stay where they are in space)."""
        bone = self.bone(name)
        if parent is not None:
            self.bone(parent)                       # must exist
            node = parent
            while node is not None:                 # cycle check
                if node == name:
                    raise ValueError(f"parenting {name!r} under {parent!r} "
                                     f"would create a cycle")
                node = self._bones[node].parent
        bone.parent = parent
        return self

    # -- inspection --------------------------------------------------------
    @property
    def names(self):
        return list(self._bones)

    @property
    def roots(self):
        return [n for n, b in self._bones.items() if b.parent is None]

    def __len__(self):
        return len(self._bones)

    def __contains__(self, name):
        return name in self._bones

    def __repr__(self):
        return f"Armature({self.name!r}, bones={self.names})"

    def bone(self, name):
        try:
            return self._bones[name]
        except KeyError:
            raise ValueError(f"no bone {name!r}; bones: {self.names}") from None

    __getitem__ = bone

    def children(self, name):
        self.bone(name)
        return [n for n, b in self._bones.items() if b.parent == name]

    def rest_head(self, name):
        return self.bone(name).head

    def rest_tail(self, name):
        return self.bone(name).tail

    # -- FK pose -----------------------------------------------------------
    def _axis_local(self, bone, axis, space):
        axis = _unit(_vec(axis, "axis"), "axis")
        if space == "local":
            return axis
        if space == "world":         # rest-world axis -> bone-local axis
            rest_rot = _mat4_rot(bone.rest_matrix())
            return _mat3_vec(_mat3_transpose(rest_rot), axis)
        raise ValueError(f"space must be 'world' or 'local', got {space!r}")

    def rotate(self, name, axis, degrees, space="world"):
        """Rotate a bone by ``degrees`` around ``axis`` (accumulates).

        Children follow.  ``space="world"`` (default): axis in armature rest
        space.  ``space="local"``: axis in the bone's own frame, so
        ``axis=(0, 1, 0)`` twists around the bone itself.
        """
        bone = self.bone(name)
        inc = _q_axis_angle(self._axis_local(bone, axis, space), degrees)
        q, loc = self._pose[name]
        # world increment premultiplies in local terms; local postmultiplies
        self._pose[name] = [_q_norm(_q_mul(inc, q) if space == "world"
                                    else _q_mul(q, inc)), loc]
        return self

    bend = rotate                    # readable alias: arm.bend("elbow", ...)

    def set_rotation(self, name, axis, degrees, space="world"):
        """Set a bone's rotation from rest (replaces, does not accumulate)."""
        bone = self.bone(name)
        q = _q_axis_angle(self._axis_local(bone, axis, space), degrees)
        self._pose[name] = [q, self._pose[name][1]]
        return self

    def set_euler(self, name, euler_degrees):
        """Set local XYZ Euler angles (degrees).  Applied Z, then Y, then X
        in the bone's local frame (local +Y is along the bone)."""
        self.bone(name)
        x, y, z = _vec(euler_degrees, "euler_degrees")
        q = _q_mul(_q_axis_angle((1, 0, 0), x),
                   _q_mul(_q_axis_angle((0, 1, 0), y),
                          _q_axis_angle((0, 0, 1), z)))
        self._pose[name] = [_q_norm(q), self._pose[name][1]]
        return self

    def set_quaternion(self, name, quaternion):
        self.bone(name)
        try:
            q = tuple(float(c) for c in quaternion)
        except (TypeError, ValueError) as exc:
            raise ValueError("quaternion must be (w, x, y, z)") from exc
        if len(q) != 4 or not all(math.isfinite(c) for c in q):
            raise ValueError(f"quaternion must be 4 finite numbers, got {q!r}")
        self._pose[name] = [_q_norm(q), self._pose[name][1]]
        return self

    def quaternion(self, name):
        self.bone(name)
        return self._pose[name][0]

    def move(self, name, offset):
        """Translate a bone (and its subtree) by ``offset`` in current world
        space.  The offset then rides with the parent if the parent moves."""
        bone = self.bone(name)
        offset = _vec(offset, "offset")
        posed = self._evaluate_matrices()
        if bone.parent is None:
            frame = _mat4_rot(bone.rest_matrix())
        else:
            rel = _mat4_mul(
                _mat4_rigid_inverse(self._bones[bone.parent].rest_matrix()),
                bone.rest_matrix())
            frame = _mat3_mul(_mat4_rot(posed[bone.parent]),
                              _mat4_rot(rel))
        local = _mat3_vec(_mat3_transpose(_orthonormalize3(frame)), offset)
        q, loc = self._pose[name]
        self._pose[name] = [q, _add(loc, local)]
        return self

    def set_location(self, name, offset):
        """Set the bone's local translation offset from its rest head
        (local axes; (0, 0, 0) is rest).  Prefer ``move`` for world offsets."""
        self.bone(name)
        offset = _vec(offset, "offset")
        locked = self._locks.get(name, {}).get("location", (False,) * 3)
        cur = self._pose[name][1]
        offset = tuple(cur[i] if locked[i] else offset[i] for i in range(3))
        self._pose[name] = [self._pose[name][0], offset]
        return self

    def location(self, name):
        self.bone(name)
        return self._pose[name][1]

    def set_scale(self, name, scale):
        """Pose scale (Blender pose-bone scale).  Scalar or (sx, sy, sz);
        local +Y is along the bone, so sy stretches it and carries children
        (children inherit the scale, Blender-style)."""
        self.bone(name)
        if isinstance(scale, (int, float)):
            scale = (scale, scale, scale)
        scale = _vec(scale, "scale")
        if any(v == 0.0 for v in scale):
            raise ValueError(f"scale components must be nonzero, got {scale}")
        locked = self._locks.get(name, {}).get("scale", (False,) * 3)
        cur = self._scale[name]
        self._scale[name] = tuple(cur[i] if locked[i] else scale[i]
                                  for i in range(3))
        return self

    def scale(self, name):
        self.bone(name)
        return self._scale[name]

    def reset_pose(self):
        for name in self._pose:
            self._pose[name] = [(1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
            self._scale[name] = (1.0, 1.0, 1.0)
        return self

    def get_pose(self):
        """Snapshot: {bone: {"quaternion": (w,x,y,z), "location": (x,y,z)}}."""
        return {n: {"quaternion": q, "location": loc,
                    "scale": self._scale[n]}
                for n, (q, loc) in self._pose.items()}

    def set_pose(self, pose, reset_missing=True):
        """Apply a ``get_pose`` snapshot.  Bones missing from ``pose`` reset
        to rest unless ``reset_missing=False``."""
        if not isinstance(pose, dict):
            raise ValueError("pose must be a dict from get_pose()")
        for name in pose:
            self.bone(name)                          # validate all first
        if reset_missing:
            self.reset_pose()
        for name, entry in pose.items():
            if "quaternion" in entry:
                self.set_quaternion(name, entry["quaternion"])
            if "location" in entry:
                self.set_location(name, entry["location"])
            if "scale" in entry:
                self.set_scale(name, entry["scale"])
        return self

    # -- evaluation --------------------------------------------------------
    def _order(self):
        """Bone names parent-before-child (insertion order where possible)."""
        order, seen = [], set()

        def visit(name, stack):
            if name in seen:
                return
            if name in stack:
                raise ValueError(f"cycle in bone parents at {name!r}")
            parent = self._bones[name].parent
            if parent is not None:
                visit(parent, stack | {name})
            seen.add(name)
            order.append(name)

        for name in self._bones:
            visit(name, frozenset())
        return order

    def _evaluate_matrices(self):
        """{name: posed world matrix} for the current pose."""
        if self.pose_position == "rest":
            return {n: b.rest_matrix() for n, b in self._bones.items()}
        posed = {}
        for name in self._order():
            bone = self._bones[name]
            rest = bone.rest_matrix()
            if bone.parent is None:
                base = rest
            else:
                rel = _mat4_mul(
                    _mat4_rigid_inverse(self._bones[bone.parent].rest_matrix()),
                    rest)
                parent_m = posed[bone.parent]
                if not bone.inherit_rotation:
                    # Head follows the parent, orientation stays at rest.
                    head = _transform(parent_m, (rel[0][3], rel[1][3],
                                                 rel[2][3]))
                    base = _mat4(_mat4_rot(rest), head)
                elif bone.inherit_scale in ("none", "fix_shear"):
                    # Strip parent scale/shear from orientation; head
                    # position still rides the full parent transform.
                    head = _transform(parent_m, (rel[0][3], rel[1][3],
                                                 rel[2][3]))
                    rot = _mat3_mul(
                        _orthonormalize3(_mat4_rot(parent_m)),
                        _mat4_rot(rel))
                    base = _mat4(rot, head)
                else:
                    base = _mat4_mul(parent_m, rel)
            q, loc = self._pose[name]
            local = _mat4_mul(_mat4(_q_to_mat3(q), loc),
                              _scale_matrix(self._scale[name]))
            posed[name] = _mat4_mul(base, local)
        return posed

    def evaluate(self):
        """{name: BonePose} -- posed head/tail plus world & skin matrices."""
        posed = self._evaluate_matrices()
        out = {}
        for name, bone in self._bones.items():
            rest = bone.rest_matrix()
            skin_m = _mat4_mul(posed[name], _mat4_rigid_inverse(rest))
            out[name] = BonePose(
                name=name,
                head=_transform(posed[name], (0.0, 0.0, 0.0)),
                tail=_transform(posed[name], (0.0, bone.length, 0.0)),
                matrix=posed[name], skin_matrix=skin_m, rest_matrix=rest)
        return out

    def head(self, name):
        """Posed head (joint) position of a bone."""
        self.bone(name)
        return self.evaluate()[name].head

    def tail(self, name):
        """Posed tail position of a bone (the next joint, if connected)."""
        self.bone(name)
        return self.evaluate()[name].tail

    def joint_positions(self):
        """{bone: (posed_head, posed_tail)} for every bone."""
        return {n: (p.head, p.tail) for n, p in self.evaluate().items()}

    def matrix(self, name):
        """Posed world matrix of a bone."""
        self.bone(name)
        return self.evaluate()[name].matrix

    def bind_matrix(self, name):
        """Inverse rest matrix (bind pose), as used by skinning."""
        return _mat4_rigid_inverse(self.bone(name).rest_matrix())

    def skin_matrix(self, name):
        """Posed @ inverse(rest): moves rest vertices with this bone."""
        self.bone(name)
        return self.evaluate()[name].skin_matrix

    def skin_matrices(self):
        return {n: p.skin_matrix for n, p in self.evaluate().items()}

    def skin(self, vertices, weights, on_zero="keep", method="lbs"):
        """Skin ``vertices`` with this armature's current pose."""
        return skin(vertices, weights, self, on_zero=on_zero,
                    method=method)

    # -- IK ----------------------------------------------------------------
    def _set_pose_from_world(self, name, desired_rot, desired_head):
        """Store the pose that gives ``name`` this world rotation/head,
        given its parent's current pose.  Used by the IK solver."""
        bone = self.bone(name)
        posed = self._evaluate_matrices()
        if bone.parent is None:
            base = bone.rest_matrix()
        else:
            rel = _mat4_mul(
                _mat4_rigid_inverse(self._bones[bone.parent].rest_matrix()),
                bone.rest_matrix())
            base = _mat4_mul(posed[bone.parent], rel)
        local = _mat4_mul(_mat4_affine_inverse(base),
                          _mat4(desired_rot, desired_head))
        self._pose[name] = [_q_from_mat3(_orthonormalize3(_mat4_rot(local))),
                            (local[0][3], local[1][3], local[2][3])]

    def solve_ik(self, root, mid, target, pole=None, blend=1.0):
        """Analytic 2-bone IK: bend ``root``->``mid`` so mid's tail (the end
        effector) reaches ``target``.

        ``mid`` must be ``root``'s child and connected (mid head == root
        tail in rest).  ``pole`` is a point the elbow/knee bends toward;
        omit it to keep the current bend side.  ``blend`` 0..1 mixes the
        solved pose with the pose before the call (0 = no change).
        Unreachable targets clamp to full extension / full fold; check
        ``result.reached`` and ``result.distance``.  Bone lengths and the
        root head never change; descendants of ``mid`` follow by FK.
        """
        root_bone, mid_bone = self.bone(root), self.bone(mid)
        target = _vec(target, "target")
        blend = _num(blend, "blend", lo=0.0, hi=1.0)
        if mid_bone.parent != root:
            raise ValueError(
                f"IK mid bone {mid!r} must be a child of root {root!r}, "
                f"but its parent is {mid_bone.parent!r}")
        if _len(_sub(mid_bone.head, root_bone.tail)) > 1e-6:
            raise ValueError(
                f"IK chain {root!r}->{mid!r} is not connected: {mid} head "
                f"{mid_bone.head} != {root} tail {root_bone.tail}")
        before = {n: self._pose[n][0] for n in (root, mid)}
        before_loc = {n: self._pose[n][1] for n in (root, mid)}

        ev = self.evaluate()
        a = ev[root].head                    # shoulder / hip
        b = ev[mid].head                     # elbow / knee (current)
        c = ev[mid].tail                     # wrist / ankle (current)
        l1, l2 = root_bone.length, mid_bone.length

        to_target = _sub(target, a)
        dist = _len(to_target)
        if dist < _EPS:                      # target on the root: fold back
            direction = _unit(_sub(c, a)) if _len(_sub(c, a)) > _EPS \
                else root_bone.direction
        else:
            direction = _mul(to_target, 1.0 / dist)
        reach = _clamp(dist, abs(l1 - l2), l1 + l2)
        if reach < 1e-9:                     # equal bones, target at root
            reach = 1e-9
        end = _add(a, _mul(direction, reach))

        # Elbow: law of cosines along root->end, offset toward the pole.
        proj = (l1 * l1 + reach * reach - l2 * l2) / (2.0 * reach)
        height = math.sqrt(max(l1 * l1 - proj * proj, 0.0))
        pole_vec = _sub(_vec(pole, "pole"), a) if pole is not None \
            else _sub(b, a)                  # keep current bend side
        perp = _sub(pole_vec, _mul(direction, _dot(pole_vec, direction)))
        if _len(perp) < 1e-9:                # pole on the line: pick a side
            for ref in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
                perp = _sub(ref, _mul(direction, _dot(ref, direction)))
                if _len(perp) > 1e-9:
                    break
        elbow = _add(_add(a, _mul(direction, proj)),
                     _mul(_unit(perp), height))

        # Rotate root so its tail lands on the elbow (minimal twist),
        # then mid so its tail lands on the (clamped) target.
        for name, tail_want in ((root, elbow), (mid, end)):
            ev = self.evaluate()
            head_now = ev[name].head
            tail_now = ev[name].tail
            want = _sub(tail_want, head_now)
            have = _sub(tail_now, head_now)
            if _len(want) < _EPS or _len(have) < _EPS:
                continue
            arc = _q_arc(_unit(have), _unit(want))
            desired_rot = _mat3_mul(_q_to_mat3(arc), _mat4_rot(ev[name].matrix))
            self._set_pose_from_world(name, desired_rot, head_now)

        if blend < 1.0:
            for name in (root, mid):
                solved_q, solved_loc = self._pose[name]
                self._pose[name] = [
                    _q_slerp(before[name], solved_q, blend),
                    tuple(before_loc[name][i]
                          + blend * (solved_loc[i] - before_loc[name][i])
                          for i in range(3))]

        ev = self.evaluate()
        achieved = ev[mid].tail
        gap = _len(_sub(achieved, target))
        return IKResult(root=root, mid=mid, target=target, end=achieved,
                        elbow=ev[mid].head, reached=gap <= 1e-6, distance=gap)

    # -- depth: chains, spline IK, FK/IK switch, constraints --------------
    def _validate_chain(self, names):
        names = [_name(n, "bone name") for n in names]
        if len(names) < 1:
            raise ValueError("a chain needs at least one bone")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate bones in chain: {names}")
        for n in names:
            self.bone(n)
        for prev, cur in zip(names, names[1:]):
            if self._bones[cur].parent != prev:
                raise ValueError(
                    f"chain bone {cur!r} must be a child of {prev!r}, "
                    f"but its parent is {self._bones[cur].parent!r}")
            if _len(_sub(self._bones[cur].head,
                         self._bones[prev].tail)) > 1e-6:
                raise ValueError(
                    f"chain {prev!r}->{cur!r} is not connected in rest: "
                    f"{cur} head {self._bones[cur].head} != "
                    f"{prev} tail {self._bones[prev].tail}")
        return names

    def _snapshot(self, names):
        return {n: (self._pose[n][0], self._pose[n][1], self._scale[n])
                for n in names}

    def _blend_snapshot(self, before, t):
        """Mix current pose of ``before`` bones back toward the snapshot:
        t=1 keeps current, t=0 restores the snapshot exactly."""
        if t >= 1.0:
            return
        for name, (q0, loc0, scale0) in before.items():
            q1, loc1, scale1 = (self._pose[name][0], self._pose[name][1],
                                self._scale[name])
            self._pose[name] = [
                _q_slerp(q0, q1, t),
                tuple(loc0[i] + t * (loc1[i] - loc0[i]) for i in range(3))]
            self._scale[name] = tuple(
                scale0[i] + t * (scale1[i] - scale0[i]) for i in range(3))

    def _orient_chain(self, names, joints):
        """Pose chain bones so heads/tails land on ``joints`` exactly,
        even under a scaled parent (inherited scale skews tail direction
        if you only aim the world rotation, so solve in local space:
        R(q) @ +Y must equal inverse(base) @ desired direction)."""
        for i, name in enumerate(names):
            bone = self._bones[name]
            posed = self._evaluate_matrices()
            if bone.parent is None:
                base = bone.rest_matrix()
            else:
                rel = _mat4_mul(
                    _mat4_rigid_inverse(
                        self._bones[bone.parent].rest_matrix()),
                    bone.rest_matrix())
                base = _mat4_mul(posed[bone.parent], rel)
            base_inv = _mat4_affine_inverse(base)
            loc = _transform(base_inv, joints[i])
            want = _sub(joints[i + 1], joints[i])
            q, _ = self._pose[name]
            if _len(want) > _EPS:
                local_dir = _unit(_mat3_vec(_mat4_rot(base_inv), want))
                rot = _q_to_mat3(q)
                current_dir = (rot[0][1], rot[1][1], rot[2][1])
                q = _q_norm(_q_mul(_q_arc(current_dir, local_dir), q))
            self._pose[name] = [q, loc]
            # Fit pose scale Y so the tail lands on the next joint even
            # though ancestors' scale is inherited (compounding).
            want_len = _len(want)
            if want_len > _EPS:
                ev = self.evaluate()
                have_len = _len(_sub(ev[name].tail, ev[name].head))
                if have_len > _EPS and abs(have_len - want_len) > 1e-12:
                    sx, sy, sz = self._scale[name]
                    self._scale[name] = (sx, sy * want_len / have_len, sz)

    def solve_ik_chain(self, names, target, pole=None, blend=1.0,
                       stretch=0.0, iterations=50, tolerance=1e-6):
        """FABRIK IK for a chain of 1+ connected bones (Blender IK chain).

        Root head stays fixed; bone lengths are preserved unless
        ``stretch`` > 0, which allows up to that extra fraction of total
        length (0.5 = +50%, applied as pose scale along each bone) when
        the target is out of reach.  ``pole`` biases which side the chain
        bends toward.  ``blend`` mixes with the pose before the call.
        Descendants of the last bone follow by FK.
        """
        names = self._validate_chain(names)
        target = _vec(target, "target")
        blend = _num(blend, "blend", lo=0.0, hi=1.0)
        stretch = _num(stretch, "stretch", lo=0.0)
        iterations = int(_num(iterations, "iterations", lo=1))
        tolerance = _num(tolerance, "tolerance", lo=0.0)
        before = self._snapshot(names)
        ev = self.evaluate()
        joints = [ev[n].head for n in names] + [ev[names[-1]].tail]
        lengths = [_len(_sub(joints[i + 1], joints[i]))
                   for i in range(len(names))]
        total = sum(lengths)
        root = joints[0]
        dist = _len(_sub(target, root))
        stretched = 1.0
        used = 0
        if dist > total:                       # out of reach: straighten
            stretched = min(dist / total, 1.0 + stretch) if stretch else 1.0
            direction = _mul(_sub(target, root), 1.0 / dist)
            joints = [root]
            for length in lengths:
                joints.append(_add(joints[-1],
                                   _mul(direction, length * stretched)))
        else:
            if pole is not None:               # pre-bend toward the pole
                pole_vec = _sub(_vec(pole, "pole"), root)
                axis = _sub(target, root)
                if _len(axis) > _EPS:
                    axis = _unit(axis)
                    perp = _sub(pole_vec,
                                _mul(axis, _dot(pole_vec, axis)))
                    if _len(perp) > 1e-9:
                        perp = _unit(perp)
                        for i in range(1, len(joints) - 1):
                            joints[i] = _add(
                                joints[i],
                                _mul(perp, 0.25 * lengths[i - 1]))
            for used in range(1, iterations + 1):
                joints[-1] = target            # backward pass
                for i in range(len(names) - 1, -1, -1):
                    d = _sub(joints[i], joints[i + 1])
                    joints[i] = _add(joints[i + 1], _mul(
                        _unit(d) if _len(d) > _EPS else (1.0, 0.0, 0.0),
                        lengths[i]))
                joints[0] = root               # forward pass
                for i in range(len(names)):
                    d = _sub(joints[i + 1], joints[i])
                    joints[i + 1] = _add(joints[i], _mul(
                        _unit(d) if _len(d) > _EPS else (1.0, 0.0, 0.0),
                        lengths[i]))
                if _len(_sub(joints[-1], target)) <= tolerance:
                    break
        self._orient_chain(names, joints)
        self._blend_snapshot(before, blend)
        ev = self.evaluate()
        end = ev[names[-1]].tail
        gap = _len(_sub(end, target))
        achieved = tuple([ev[n].head for n in names] + [end])
        return ChainIKResult(names=tuple(names), target=target, end=end,
                             joints=achieved, reached=gap <= 1e-6,
                             distance=gap, iterations=used,
                             stretched=stretched)

    def solve_spline_ik(self, names, curve_points, blend=1.0):
        """Spline IK over a polyline: chain joints are distributed along
        the curve by arc length (proportionally, so a longer curve
        stretches joint spacing / a shorter one compresses it; pose scale
        is set to match).  No roll control -- minimal twist per bone."""
        names = self._validate_chain(names)
        blend = _num(blend, "blend", lo=0.0, hi=1.0)
        pts = _vertices(curve_points, "curve_points")
        if len(pts) < 2:
            raise ValueError("spline IK needs at least 2 curve points")
        seg = [_len(_sub(pts[i + 1], pts[i])) for i in range(len(pts) - 1)]
        curve_len = sum(seg)
        if curve_len < _EPS:
            raise ValueError("curve_points have zero total length")
        before = self._snapshot(names)
        rest_lengths = [self._bones[n].length for n in names]
        total = sum(rest_lengths)

        def at_arc(s):
            for i, length in enumerate(seg):
                if s <= length or i == len(seg) - 1:
                    t = 0.0 if length < _EPS else _clamp(s / length, 0, 1)
                    return _add(pts[i], _mul(_sub(pts[i + 1], pts[i]), t))
                s -= length
            return pts[-1]

        joints, acc = [], 0.0
        for length in rest_lengths:
            joints.append(at_arc(curve_len * acc / total))
            acc += length
        joints.append(pts[-1])
        ratio = curve_len / total
        self._orient_chain(names, joints)   # fits sy to joint spacing
        self._blend_snapshot(before, blend)
        ev = self.evaluate()
        end = ev[names[-1]].tail
        gap = _len(_sub(end, pts[-1]))
        return ChainIKResult(
            names=tuple(names), target=pts[-1], end=end,
            joints=tuple([ev[n].head for n in names] + [end]),
            reached=gap <= 1e-6, distance=gap, iterations=0,
            stretched=ratio)

    def ik_fk_blend(self, root, mid, target, pole=None, ik_weight=1.0):
        """FK/IK switch: solve 2-bone IK and mix it with the FK pose that
        was current before the call (ik_weight 0 = pure FK, 1 = pure IK).
        Returns the IKResult of the *blended* pose."""
        ik_weight = _num(ik_weight, "ik_weight", lo=0.0, hi=1.0)
        return self.solve_ik(root, mid, target, pole=pole,
                             blend=ik_weight)

    def blend_poses(self, pose_a, pose_b, t):
        """Set pose to the interpolation of two get_pose() snapshots
        (quaternion slerp, location/scale lerp); t=0 is A, t=1 is B.
        Bones missing from a snapshot count as rest in that snapshot."""
        t = _num(t, "t", lo=0.0, hi=1.0)
        for pose in (pose_a, pose_b):
            if not isinstance(pose, dict):
                raise ValueError("poses must be dicts from get_pose()")
            for name in pose:
                self.bone(name)
        rest = {"quaternion": (1.0, 0.0, 0.0, 0.0),
                "location": (0.0, 0.0, 0.0), "scale": (1.0, 1.0, 1.0)}
        for name in self.names:
            a = {**rest, **pose_a.get(name, {})}
            b = {**rest, **pose_b.get(name, {})}
            self._pose[name] = [
                _q_slerp(tuple(a["quaternion"]), tuple(b["quaternion"]), t),
                tuple(a["location"][i]
                      + t * (b["location"][i] - a["location"][i])
                      for i in range(3))]
            self._scale[name] = tuple(
                a["scale"][i] + t * (b["scale"][i] - a["scale"][i])
                for i in range(3))
        return self

    def curl(self, names, axis, total_degrees, space="world"):
        """FK curl: distribute ``total_degrees`` evenly over a chain
        (fingers, spine, tail).  Each bone rotates total/len(names)."""
        names = self._validate_chain(names)
        each = _num(total_degrees, "total_degrees") / len(names)
        for name in names:
            self.rotate(name, axis, each, space=space)
        return self

    def pose_angle(self, name):
        """Total rotation of a bone from rest, degrees (0..180)."""
        self.bone(name)
        w = abs(_q_norm(self._pose[name][0])[0])
        return math.degrees(2.0 * math.acos(_clamp(w, 0.0, 1.0)))

    def clamp_rotation(self, name, max_degrees):
        """Limit Rotation: cap a bone's total rotation from rest.
        Returns the resulting angle in degrees."""
        max_degrees = _num(max_degrees, "max_degrees", lo=0.0)
        angle = self.pose_angle(name)
        if angle > max_degrees and angle > _EPS:
            q = self._pose[name][0]
            self._pose[name] = [_q_slerp((1.0, 0.0, 0.0, 0.0), q,
                                         max_degrees / angle),
                                self._pose[name][1]]
        return self.pose_angle(name)

    def hinge_rotation(self, name, axis=(1.0, 0.0, 0.0)):
        """Hinge: keep only the twist component of a bone's rotation
        around a local ``axis`` (elbow/knee style, swing removed).
        Returns the signed hinge angle in degrees (-180..180)."""
        self.bone(name)
        axis = _unit(_vec(axis, "axis"), "axis")
        w, x, y, z = _q_norm(self._pose[name][0])
        if w < 0:
            w, x, y, z = -w, -x, -y, -z
        proj = x * axis[0] + y * axis[1] + z * axis[2]
        twist = _q_norm((w, proj * axis[0], proj * axis[1],
                         proj * axis[2])) \
            if abs(w) + abs(proj) > _EPS else (1.0, 0.0, 0.0, 0.0)
        self._pose[name] = [twist, self._pose[name][1]]
        return math.degrees(2.0 * math.atan2(proj, w))

    def copy_rotation(self, name, source, influence=1.0, space="world"):
        """Copy Rotation constraint: ``name`` takes ``source``'s rotation
        (world orientation, or local pose quaternion with space="local"),
        mixed by ``influence``.  Head position is preserved."""
        self.bone(name)
        self.bone(source)
        influence = _num(influence, "influence", lo=0.0, hi=1.0)
        before = self._snapshot([name])
        if space == "local":
            self._pose[name] = [self._pose[source][0],
                                self._pose[name][1]]
        elif space == "world":
            ev = self.evaluate()
            self._set_pose_from_world(
                name, _orthonormalize3(_mat4_rot(ev[source].matrix)),
                ev[name].head)
        else:
            raise ValueError(f"space must be 'world' or 'local', "
                             f"got {space!r}")
        self._blend_snapshot(before, influence)
        return self

    def copy_location(self, name, source, influence=1.0):
        """Copy Location constraint: move ``name``'s head toward
        ``source``'s head by ``influence`` (world space)."""
        self.bone(name)
        self.bone(source)
        influence = _num(influence, "influence", lo=0.0, hi=1.0)
        ev = self.evaluate()
        delta = _mul(_sub(ev[source].head, ev[name].head), influence)
        return self.move(name, delta)

    def damped_track(self, name, target, influence=1.0):
        """Damped Track / aim: rotate ``name`` (shortest arc, no roll
        change beyond that) so its +Y axis points at ``target``."""
        self.bone(name)
        target = _vec(target, "target")
        influence = _num(influence, "influence", lo=0.0, hi=1.0)
        before = self._snapshot([name])
        ev = self.evaluate()
        head, tail = ev[name].head, ev[name].tail
        if _len(_sub(target, head)) < _EPS:
            raise ValueError("damped_track target is at the bone head")
        arc = _q_arc(_unit(_sub(tail, head)),
                     _unit(_sub(target, head)))
        desired = _mat3_mul(_q_to_mat3(arc),
                            _orthonormalize3(_mat4_rot(ev[name].matrix)))
        self._set_pose_from_world(name, desired, head)
        self._blend_snapshot(before, influence)
        return self

    def stretch_to(self, name, target, influence=1.0):
        """Stretch To constraint: aim at ``target`` and scale the bone
        along +Y so its tail reaches it.  Returns the stretch ratio
        (target distance / rest length, before influence)."""
        bone = self.bone(name)
        target = _vec(target, "target")
        influence = _num(influence, "influence", lo=0.0, hi=1.0)
        head = self.head(name)
        dist = _len(_sub(target, head))
        ratio = dist / bone.length
        self.damped_track(name, target, influence=influence)
        ev = self.evaluate()[name]
        current = _len(_sub(ev.tail, ev.head))
        if current > _EPS:
            desired = current + influence * (dist - current)
            sx, sy, sz = self._scale[name]
            self._scale[name] = (sx, sy * desired / current, sz)
        return ratio


    # -- breadth: locks, collections, deform set, rotation modes ---------
    def set_lock(self, name, location=None, rotation=None, scale=None):
        """Pose-bone transform locks (Blender Lock Location/Rotation/
        Scale): each is a 3-bool tuple; locked location/scale components
        refuse set_location/set_scale changes."""
        self.bone(name)
        entry = self._locks.setdefault(name, {})
        for channel, value in (("location", location),
                               ("rotation", rotation), ("scale", scale)):
            if value is not None:
                value = tuple(bool(v) for v in value)
                if len(value) != 3:
                    raise ValueError(f"lock {channel} must be 3 bools")
                entry[channel] = value
        return self

    def locks(self, name):
        self.bone(name)
        return dict(self._locks.get(name, {}))

    @property
    def deform_bones(self):
        """Bones that deform skin (deform=True); control bones excluded."""
        return [n for n, b in self._bones.items() if b.deform]

    def bones_in_collection(self, collection):
        return [n for n, b in self._bones.items()
                if collection in b.collections]

    @property
    def collections(self):
        out = []
        for b in self._bones.values():
            for c in b.collections:
                if c not in out:
                    out.append(c)
        return out

    def set_collection_visible(self, collection, visible=True):
        self._collection_visible[str(collection)] = bool(visible)
        return self

    def visible_bones(self):
        """Bones not hidden and in no hidden collection."""
        return [n for n, b in self._bones.items() if not b.hide and all(
            self._collection_visible.get(c, True) for c in b.collections)]

    def set_pose_position(self, mode):
        """'pose' (default) or 'rest': evaluate() shows rest pose."""
        if mode not in ("pose", "rest"):
            raise ValueError("pose_position must be 'pose' or 'rest'")
        self.pose_position = mode
        return self

    def set_euler_order(self, name, euler_degrees, order="XYZ"):
        """Set rotation from Euler angles in any Blender rotation mode
        (XYZ/XZY/YXZ/YZX/ZXY/ZYX), degrees, local frame."""
        self.set_quaternion(name, euler_to_quaternion(euler_degrees, order))
        return self

    def euler_order(self, name, order="XYZ"):
        return quaternion_to_euler(self.quaternion(name), order)

    def set_axis_angle(self, name, axis, degrees):
        """Axis-angle rotation mode: set from axis + angle (degrees)."""
        self.set_quaternion(name, _q_axis_angle(axis, degrees))
        return self

    # -- serialisation -----------------------------------------------------
    def to_dict(self):
        return {
            "name": self.name,
            "bones": [{"name": b.name, "head": list(b.head),
                       "tail": list(b.tail), "parent": b.parent,
                       "roll": b.roll, "use_connect": b.use_connect,
                       "inherit_rotation": b.inherit_rotation,
                       "inherit_scale": b.inherit_scale,
                       "deform": b.deform,
                       "envelope_distance": b.envelope_distance,
                       "head_radius": b.head_radius,
                       "tail_radius": b.tail_radius,
                       "bbone_segments": b.bbone_segments,
                       "bbone_ease_in": b.bbone_ease_in,
                       "bbone_ease_out": b.bbone_ease_out,
                       "collections": list(b.collections),
                       "hide": b.hide, "custom_shape": b.custom_shape,
                       "color": b.color}
                      for b in self._bones.values()],
            "pose": {n: {"quaternion": list(q), "location": list(loc),
                         "scale": list(self._scale[n])}
                     for n, (q, loc) in self._pose.items()},
        }

    @classmethod
    def from_dict(cls, data):
        arm = cls(data.get("name", "armature"))
        pending = list(data["bones"])
        while pending:                       # parents may come after children
            progressed = False
            for entry in list(pending):
                if entry.get("parent") is None \
                        or entry["parent"] in arm._bones:
                    extra = {k: entry[k] for k in (
                        "use_connect", "inherit_rotation", "inherit_scale",
                        "deform", "envelope_distance", "head_radius",
                        "tail_radius", "bbone_segments", "bbone_ease_in",
                        "bbone_ease_out", "collections", "hide",
                        "custom_shape", "color") if k in entry}
                    arm.add_bone(entry["name"], entry["head"], entry["tail"],
                                 parent=entry.get("parent"),
                                 roll=entry.get("roll", 0.0), **extra)
                    pending.remove(entry)
                    progressed = True
            if not progressed:
                raise ValueError(f"bone parents never resolve: "
                                 f"{[e['name'] for e in pending]}")
        if data.get("pose"):
            arm.set_pose({n: {"quaternion": e["quaternion"],
                              "location": e["location"],
                              **({"scale": e["scale"]} if "scale" in e
                                 else {})}
                          for n, e in data["pose"].items()})
        return arm

    def copy(self):
        return Armature.from_dict(self.to_dict())


def solve_two_bone_ik(armature, root, mid, target, pole=None, blend=1.0):
    """Functional wrapper for ``armature.solve_ik(...)``."""
    return armature.solve_ik(root, mid, target, pole=pole, blend=blend)


def humanoid(height=1.8, name="humanoid"):
    """A ready-made T-pose humanoid skeleton, feet at z=0, head top at
    ``height``.  Approximate proportions -- a starting rig, not anatomy.

    Bones: hips, spine, chest, neck, head; upper_arm/forearm/hand and
    thigh/shin/foot with .L/.R suffixes (+X is the character's left).
    Arms point sideways (+-X) so ``solve_ik("upper_arm.L", "forearm.L", ...)``
    and FK rotations around (0, 1, 0) / (0, 0, 1) behave predictably.
    """
    h = _num(height, "height", lo=0.1)
    arm = Armature(name)
    arm.add_chain(["hips", "spine", "chest", "neck", "head"],
                  [(0, 0, 0.52 * h), (0, 0, 0.60 * h), (0, 0, 0.70 * h),
                   (0, 0, 0.80 * h), (0, 0, 0.87 * h), (0, 0, 1.00 * h)])
    for side, s in (("L", 1.0), ("R", -1.0)):
        shoulder = (s * 0.11 * h, 0, 0.78 * h)
        elbow = (s * 0.27 * h, 0, 0.78 * h)
        wrist = (s * 0.42 * h, 0, 0.78 * h)
        fingertip = (s * 0.50 * h, 0, 0.78 * h)
        arm.add_chain([f"upper_arm.{side}", f"forearm.{side}", f"hand.{side}"],
                      [shoulder, elbow, wrist, fingertip], parent="chest")
        hip = (s * 0.05 * h, 0, 0.52 * h)
        knee = (s * 0.05 * h, 0, 0.28 * h)
        ankle = (s * 0.05 * h, 0, 0.04 * h)
        toe = (s * 0.05 * h, 0.09 * h, 0.01 * h)   # +Y is forward
        arm.add_chain([f"thigh.{side}", f"shin.{side}", f"foot.{side}"],
                      [hip, knee, ankle, toe], parent="hips")
    return arm


# --------------------------------------------------------------- shape keys
class ShapeKeys:
    """Blend shapes over a fixed vertex list (same count/order throughout).

        keys = ShapeKeys(base)
        keys.add("smile", smile_verts)        # absolute target positions
        keys.add_delta("puff", puff_deltas)   # or per-vertex offsets
        keys.set("smile", 0.5)
        verts = keys.blend()                  # uses stored values
        verts = keys.blend({"smile": 1.0})    # or explicit weights
    """

    def __init__(self, base_vertices):
        self._base = _vertices(base_vertices, "base_vertices")
        if not self._base:
            raise ValueError("base_vertices must not be empty")
        self._deltas = {}                    # name -> [delta per vertex]
        self._values = {}                    # name -> current slider value
        self._meta = {}                      # name -> slider/mute/relative

    @property
    def base(self):
        return list(self._base)

    @property
    def names(self):
        return list(self._deltas)

    @property
    def values(self):
        return dict(self._values)

    def __len__(self):
        return len(self._deltas)

    def __contains__(self, name):
        return name in self._deltas

    def __repr__(self):
        return f"ShapeKeys({len(self._base)} verts, keys={self.names})"

    def _check_count(self, verts, what):
        if len(verts) != len(self._base):
            raise ValueError(f"{what} has {len(verts)} vertices, base has "
                             f"{len(self._base)}; shape keys need the same "
                             f"count and order")

    def _register(self, name, deltas, value, slider_min, slider_max,
                  muted, relative_to, mask):
        slider_min = _num(slider_min, "slider_min")
        slider_max = _num(slider_max, "slider_max")
        if slider_max < slider_min:
            raise ValueError(f"slider_max {slider_max} < slider_min "
                             f"{slider_min}")
        if mask is not None:
            if isinstance(mask, dict):
                full = [0.0] * len(self._base)
                for index, w in mask.items():
                    index = int(index)
                    if not 0 <= index < len(self._base):
                        raise ValueError(f"mask index {index} out of range "
                                         f"0..{len(self._base) - 1}")
                    full[index] = _num(w, "mask weight", lo=0.0, hi=1.0)
                mask = full
            else:
                mask = [_num(w, "mask weight", lo=0.0, hi=1.0)
                        for w in mask]
                self._check_count(mask, f"shape key {name!r} mask")
            deltas = [_mul(d, mask[i]) for i, d in enumerate(deltas)]
        self._deltas[name] = deltas
        self._values[name] = _num(value, "value")
        self._meta[name] = {"slider_min": slider_min,
                            "slider_max": slider_max,
                            "muted": bool(muted),
                            "relative_to": relative_to, "mask": mask}
        return self

    def _fresh(self, name):
        name = _name(name, "shape key name")
        if name in self._deltas:
            raise ValueError(f"shape key {name!r} already exists; "
                             f"keys: {self.names}")
        return name

    def add(self, name, vertices, value=0.0, slider_min=0.0,
            slider_max=1.0, muted=False, relative_to=None, mask=None):
        """Add a key from absolute target positions.

        ``relative_to`` names an existing key (or None for the basis):
        the stored delta is measured from that key's shape, Blender
        relative-key style.  ``mask`` is a vertex-group mask: per-vertex
        0..1 weights (list, or {index: weight}) scaling the delta.
        ``slider_min``/``slider_max`` bound ``blend(clamp=True)``;
        ``muted`` keys are skipped by ``blend``."""
        name = self._fresh(name)
        verts = _vertices(vertices, f"shape key {name!r}")
        self._check_count(verts, f"shape key {name!r}")
        reference = self._base if relative_to is None \
            else self.target(self._key(relative_to))
        deltas = [_sub(v, r) for v, r in zip(verts, reference)]
        return self._register(name, deltas, value, slider_min, slider_max,
                              muted, relative_to, mask)

    def add_delta(self, name, deltas, value=0.0, slider_min=0.0,
                  slider_max=1.0, muted=False, relative_to=None,
                  mask=None):
        """Add a key from per-vertex offsets (from the basis, or from
        ``relative_to``'s shape if named -- the offsets are taken as-is)."""
        name = self._fresh(name)
        deltas = _vertices(deltas, f"shape key {name!r} deltas")
        self._check_count(deltas, f"shape key {name!r}")
        if relative_to is not None:
            self._key(relative_to)
        return self._register(name, deltas, value, slider_min, slider_max,
                              muted, relative_to, mask)

    def remove(self, name):
        self._key(name)
        dependents = [n for n, m in self._meta.items()
                      if m["relative_to"] == name]
        if dependents:
            raise ValueError(f"shape keys {dependents} are relative to "
                             f"{name!r}; remove them first")
        del self._deltas[name], self._values[name], self._meta[name]
        return self

    def set_muted(self, name, muted=True):
        self._meta[self._key(name)]["muted"] = bool(muted)
        return self

    def is_muted(self, name):
        return self._meta[self._key(name)]["muted"]

    def slider_range(self, name):
        meta = self._meta[self._key(name)]
        return meta["slider_min"], meta["slider_max"]

    def drive(self, name, angle_degrees, start_degrees, full_degrees):
        """Corrective driver: set this key from a joint angle -- 0 at
        ``start_degrees``, 1 at ``full_degrees`` (clamped ramp, either
        direction).  Returns the value set.  Pair with
        ``armature.pose_angle(bone)``."""
        value = corrective_value(angle_degrees, start_degrees,
                                 full_degrees)
        self.set(name, value)
        return value

    def _key(self, name):
        if name not in self._deltas:
            raise ValueError(f"no shape key {name!r}; keys: {self.names}")
        return name

    def set(self, name, value):
        self._values[self._key(name)] = _num(value, "value")
        return self

    def get(self, name):
        return self._values[self._key(name)]

    def reset(self):
        for name in self._values:
            self._values[name] = 0.0
        return self

    def target(self, name):
        """Absolute vertex positions of one key at value 1 (for a
        relative key: its reference shape plus this key's delta)."""
        deltas = self._deltas[self._key(name)]
        relative = self._meta[name]["relative_to"]
        reference = self._base if relative is None else self.target(relative)
        return [_add(r, d) for r, d in zip(reference, deltas)]

    def blend(self, weights=None, clamp=False):
        """Blended vertices.  ``weights`` {name: value} overrides the stored
        slider values (missing keys count as 0).  Values extrapolate
        unless ``clamp=True``, which clamps to each key's slider range.
        Muted keys never contribute."""
        if weights is None:
            weights = self._values
        else:
            for name in weights:
                self._key(name)
        active = []
        for name, value in weights.items():
            if self._meta[name]["muted"]:
                continue
            value = _num(value, f"weight for {name!r}")
            if clamp:
                lo, hi = self.slider_range(name)
                value = _clamp(value, lo, hi)
            if value != 0.0:
                active.append((self._deltas[name], value))
        out = []
        for i, base in enumerate(self._base):
            x, y, z = base
            for deltas, value in active:
                d = deltas[i]
                x += value * d[0]
                y += value * d[1]
                z += value * d[2]
            out.append((x, y, z))
        return out

    def to_dict(self):
        return {"base": [list(v) for v in self._base],
                "keys": {n: {"deltas": [list(d) for d in deltas],
                             "value": self._values[n],
                             "slider_min": self._meta[n]["slider_min"],
                             "slider_max": self._meta[n]["slider_max"],
                             "muted": self._meta[n]["muted"],
                             "relative_to": self._meta[n]["relative_to"]}
                         for n, deltas in self._deltas.items()}}

    @classmethod
    def from_dict(cls, data):
        keys = cls(data["base"])
        for name, entry in data.get("keys", {}).items():
            keys.add_delta(name, entry["deltas"],
                           value=entry.get("value", 0.0),
                           slider_min=entry.get("slider_min", 0.0),
                           slider_max=entry.get("slider_max", 1.0),
                           muted=entry.get("muted", False),
                           relative_to=entry.get("relative_to"))
        return keys


def blend_shapes(base_vertices, shapes, weights=None, clamp=False):
    """One-shot shape blend: ``shapes`` is {name: absolute vertices} and
    ``weights`` is {name: value} (default: every shape at value 1.0)."""
    keys = ShapeKeys(base_vertices)
    for name, verts in shapes.items():
        keys.add(name, verts)
    if weights is None:
        weights = {name: 1.0 for name in shapes}
    return keys.blend(weights, clamp=clamp)


# ------------------------------------------------------------------ skinning
def _weight_entries(entry, index):
    """Normalise one vertex's weights to [(bone, weight), ...].

    Accepts {"bone": w}, [("bone", w), ...], ("bone", w), or just "bone".
    """
    if entry is None:
        return []
    if isinstance(entry, str):
        return [(entry, 1.0)]
    if isinstance(entry, dict):
        pairs = list(entry.items())
    elif isinstance(entry, (tuple, list)) and len(entry) == 2 \
            and isinstance(entry[0], str):
        pairs = [tuple(entry)]
    else:
        try:
            pairs = [tuple(p) for p in entry]
        except TypeError as exc:
            raise ValueError(f"weights[{index}] must be a dict, a list of "
                             f"(bone, weight) pairs, or a bone name") from exc
    out = []
    for pair in pairs:
        if len(pair) != 2 or not isinstance(pair[0], str):
            raise ValueError(f"weights[{index}] entries must be "
                             f"(bone_name, weight), got {pair!r}")
        out.append((pair[0], _num(pair[1], f"weight for {pair[0]!r}")))
    return out


def normalize_weights(weights):
    """Return weights as a list of {bone: weight} dicts summing to 1 each
    (all-zero vertices stay empty).  Duplicate bone entries are summed."""
    out = []
    for i, entry in enumerate(weights):
        merged = {}
        for bone, w in _weight_entries(entry, i):
            merged[bone] = merged.get(bone, 0.0) + w
        total = sum(merged.values())
        if abs(total) < _EPS:
            out.append({})
        else:
            out.append({b: w / total for b, w in merged.items() if w != 0.0})
    return out


def prune_weights(weights, max_bones=4, threshold=0.0):
    """Keep only the ``max_bones`` strongest influences per vertex (and drop
    weights <= ``threshold``), then renormalise.  Standard game-engine cap."""
    max_bones = int(_num(max_bones, "max_bones", lo=1))
    threshold = _num(threshold, "threshold", lo=0.0)
    pruned = []
    for entry in normalize_weights(weights):
        kept = sorted(((b, w) for b, w in entry.items() if w > threshold),
                      key=lambda bw: -bw[1])[:max_bones]
        pruned.append(dict(kept))
    return normalize_weights(pruned)


def weights_from_groups(groups, vertex_count):
    """Vertex groups -> per-vertex weights.

    ``groups``: {bone: [vertex indices]} (weight 1) or
    {bone: {index: weight}}.
    """
    vertex_count = int(_num(vertex_count, "vertex_count", lo=0))
    out = [dict() for _ in range(vertex_count)]
    for bone, members in groups.items():
        _name(bone, "bone name")
        items = members.items() if isinstance(members, dict) \
            else ((i, 1.0) for i in members)
        for index, w in items:
            index = int(index)
            if not 0 <= index < vertex_count:
                raise ValueError(f"vertex index {index} for bone {bone!r} "
                                 f"out of range 0..{vertex_count - 1}")
            out[index][bone] = out[index].get(bone, 0.0) \
                + _num(w, f"weight for {bone!r}")
    return out


def _segment_distance(point, a, b):
    ab = _sub(b, a)
    denom = _dot(ab, ab)
    t = 0.0 if denom < _EPS else _clamp(_dot(_sub(point, a), ab) / denom,
                                        0.0, 1.0)
    return _len(_sub(point, _add(a, _mul(ab, t))))


def auto_weights(vertices, armature, max_bones=4, power=2.0):
    """Inverse-distance weights to the nearest bone segments (rest pose).

    A starting point, not weight painting: vertices near a joint blend
    between the bones meeting there; far bones get ~0.  Returns a list of
    {bone: weight} dicts, normalised, at most ``max_bones`` per vertex.
    """
    if not isinstance(armature, Armature):
        raise ValueError("auto_weights needs an Armature")
    if len(armature) == 0:
        raise ValueError("armature has no bones")
    max_bones = int(_num(max_bones, "max_bones", lo=1))
    power = _num(power, "power", lo=0.01)
    verts = _vertices(vertices)
    segments = [(b.name, b.head, b.tail) for b in
                (armature.bone(n) for n in armature.deform_bones)]
    if not segments:
        raise ValueError("armature has no deform bones")
    out = []
    for v in verts:
        scored = []
        for name, head, tail in segments:
            d = _segment_distance(v, head, tail)
            scored.append((d, name))
        scored.sort(key=lambda dn: dn[0])
        kept = scored[:max_bones]
        if kept[0][0] < 1e-9:        # on a bone: mostly that bone, but
            weights = {name: 1.0 / (d * d + 1e-6) for d, name in kept}
        else:
            weights = {name: 1.0 / (d ** power) for d, name in kept}
        out.append(weights)
    return normalize_weights(out)


def skin(vertices, weights, armature, on_zero="keep", method="lbs"):
    """Linear blend skinning.

    ``weights``: one entry per vertex -- {"bone": w}, [("bone", w), ...],
    or a bare bone name for full weight.  Weights are normalised, so
    {"a": 2, "b": 2} is a 50/50 blend.  ``armature`` may be an Armature
    (current pose) or a {bone: skin_matrix} dict.  Vertices with no/zero
    weights stay put (``on_zero="keep"``) or raise (``on_zero="error"``).
    ``method="dqs"`` selects dual-quaternion skinning (see ``skin_dqs``).
    Returns a new list of (x, y, z); inputs are not mutated.
    """
    if method == "dqs":
        return skin_dqs(vertices, weights, armature, on_zero=on_zero)
    if method != "lbs":
        raise ValueError(f"method must be 'lbs' or 'dqs', got {method!r}")
    if on_zero not in ("keep", "error"):
        raise ValueError(f"on_zero must be 'keep' or 'error', got {on_zero!r}")
    verts = _vertices(vertices)
    weights = list(weights)
    if len(weights) != len(verts):
        raise ValueError(f"{len(verts)} vertices but {len(weights)} weight "
                         f"entries; they must match one-to-one")
    matrices = armature.skin_matrices() if isinstance(armature, Armature) \
        else dict(armature)
    non_deform = {n for n, b in armature._bones.items() if not b.deform} \
        if isinstance(armature, Armature) else set()
    out = []
    for i, (v, entry) in enumerate(zip(verts, weights)):
        entries = [(b, w) for b, w in _weight_entries(entry, i)
                   if b not in non_deform]
        total = sum(w for _, w in entries)
        if not entries or abs(total) < _EPS:
            if on_zero == "error":
                raise ValueError(f"vertex {i} has no bone weights")
            out.append(v)
            continue
        x = y = z = 0.0
        for bone, w in entries:
            if w == 0.0:
                continue
            if bone not in matrices:
                raise ValueError(f"vertex {i} is weighted to unknown bone "
                                 f"{bone!r}; bones: {sorted(matrices)}")
            p = _transform(matrices[bone], v)
            s = w / total
            x += s * p[0]
            y += s * p[1]
            z += s * p[2]
        out.append((x, y, z))
    return out


def deform(vertices, weights, armature, shape_keys=None, shape_weights=None,
           on_zero="keep", method="lbs"):
    """Full pipeline: shape-key blend first (in rest space), then LBS skin.

    Pass ``shape_keys`` (a ShapeKeys whose base is ``vertices``) and
    optionally ``shape_weights``; without them this is just ``skin``.
    """
    base = shape_keys.blend(shape_weights) if shape_keys is not None \
        else vertices
    return skin(base, weights, armature, on_zero=on_zero, method=method)


class Rig:
    """Armature + vertices + weights (+ shape keys) in one object.

        rig = Rig(humanoid(), verts)          # weights auto-computed
        rig.armature.solve_ik("upper_arm.L", "forearm.L", (0.3, 0.3, 1.2))
        posed_verts = rig.deform()
    """

    def __init__(self, armature, vertices=None, weights=None, shape_keys=None):
        if not isinstance(armature, Armature):
            raise ValueError("Rig needs an Armature")
        self.armature = armature
        self.shape_keys = shape_keys
        if vertices is None:
            if shape_keys is None:
                raise ValueError("Rig needs vertices (or shape_keys with a base)")
            vertices = shape_keys.base
        self.vertices = _vertices(vertices)
        if shape_keys is not None and len(shape_keys.base) != len(self.vertices):
            raise ValueError("shape_keys base and vertices differ in count")
        self.weights = auto_weights(self.vertices, armature) \
            if weights is None else list(weights)
        if len(self.weights) != len(self.vertices):
            raise ValueError(f"{len(self.vertices)} vertices but "
                             f"{len(self.weights)} weight entries")

    def deform(self, shape_weights=None, on_zero="keep", method="lbs"):
        return deform(self.vertices, self.weights, self.armature,
                      shape_keys=self.shape_keys,
                      shape_weights=shape_weights, on_zero=on_zero,
                      method=method)

    # Convenience passthroughs so a Rig can be posed directly.
    def rotate(self, name, axis, degrees, space="world"):
        self.armature.rotate(name, axis, degrees, space=space)
        return self

    def solve_ik(self, root, mid, target, pole=None, blend=1.0):
        return self.armature.solve_ik(root, mid, target, pole=pole,
                                      blend=blend)

    def reset_pose(self):
        self.armature.reset_pose()
        return self


# ------------------------------------------------- depth: DQS, weights, poses
def corrective_value(angle_degrees, start_degrees, full_degrees):
    """Clamped 0..1 ramp: 0 at ``start_degrees``, 1 at ``full_degrees``
    (works in either direction; equal start/full is a step)."""
    angle = _num(angle_degrees, "angle_degrees")
    start = _num(start_degrees, "start_degrees")
    full = _num(full_degrees, "full_degrees")
    if full == start:
        return 1.0 if angle >= full else 0.0
    return _clamp((angle - start) / (full - start), 0.0, 1.0)


def _dq_from_matrix(matrix):
    """Dual quaternion (real, dual) for a rigid skin matrix.  Any scale
    in the matrix is dropped (orthonormalised) -- DQS is rigid-only."""
    rot = _orthonormalize3(_mat4_rot(matrix))
    qr = _q_from_mat3(rot)
    t = (matrix[0][3], matrix[1][3], matrix[2][3])
    qd = tuple(0.5 * c for c in _q_mul((0.0, t[0], t[1], t[2]), qr))
    return qr, qd


def _dq_blend(entries):
    """Blend [(weight, (qr, qd)), ...] with antipodality sign alignment
    to the heaviest entry; returns a normalised dual quaternion."""
    ref = max(entries, key=lambda e: abs(e[0]))[1][0]
    real = [0.0] * 4
    dual = [0.0] * 4
    for weight, (qr, qd) in entries:
        if sum(a * b for a, b in zip(qr, ref)) < 0:
            weight = -weight
        for i in range(4):
            real[i] += weight * qr[i]
            dual[i] += weight * qd[i]
    norm = math.sqrt(sum(c * c for c in real))
    if norm < _EPS:
        raise ValueError("dual-quaternion blend degenerated to zero; "
                         "check for opposing bone rotations at equal weight")
    real = tuple(c / norm for c in real)
    # Project dual orthogonal to real (unit-DQ condition), then scale.
    dot = sum(a * b for a, b in zip(real, dual))
    dual = tuple((dual[i] - dot * real[i]) / norm for i in range(4))
    return real, dual


def _dq_transform(dq, point):
    real, dual = dq
    rot = _q_to_mat3(real)
    # t = 2 * (dual * conj(real)).xyz
    conj = (real[0], -real[1], -real[2], -real[3])
    t = tuple(2.0 * c for c in _q_mul(dual, conj)[1:])
    return _add(_mat3_vec(rot, point), t)


def _skin_matrices_of(armature):
    return armature.skin_matrices() if isinstance(armature, Armature) \
        else dict(armature)


def _checked_entries(weights, count, matrices, on_zero, exclude=()):
    """Yield (index, [(bone, normalised_weight), ...]) with validation;
    empty list means zero-weight (caller decides keep/error)."""
    weights = list(weights)
    if len(weights) != count:
        raise ValueError(f"{count} vertices but {len(weights)} weight "
                         f"entries; they must match one-to-one")
    for i, entry in enumerate(weights):
        entries = [(b, w) for b, w in _weight_entries(entry, i)
                   if w != 0.0 and b not in exclude]
        total = sum(w for _, w in entries)
        if not entries or abs(total) < _EPS:
            if on_zero == "error":
                raise ValueError(f"vertex {i} has no bone weights")
            yield i, []
            continue
        for bone, _ in entries:
            if bone not in matrices:
                raise ValueError(f"vertex {i} is weighted to unknown bone "
                                 f"{bone!r}; bones: {sorted(matrices)}")
        yield i, [(b, w / total) for b, w in entries]


def skin_dqs(vertices, weights, armature, on_zero="keep"):
    """Dual-quaternion skinning: like ``skin`` but blends rigid bone
    transforms as dual quaternions, preserving volume under strong
    twists (no LBS candy-wrapper collapse).  Bone scale is ignored
    (rigid transforms only)."""
    if on_zero not in ("keep", "error"):
        raise ValueError(f"on_zero must be 'keep' or 'error', got {on_zero!r}")
    verts = _vertices(vertices)
    matrices = _skin_matrices_of(armature)
    dqs = {name: _dq_from_matrix(m) for name, m in matrices.items()}
    out = [None] * len(verts)
    exclude = {n for n, b in armature._bones.items() if not b.deform} \
        if isinstance(armature, Armature) else ()
    for i, entries in _checked_entries(weights, len(verts), matrices,
                                       on_zero, exclude):
        if not entries:
            out[i] = verts[i]
        else:
            dq = _dq_blend([(w, dqs[b]) for b, w in entries])
            out[i] = _dq_transform(dq, verts[i])
    return out


def skin_normals(normals, weights, armature, method="lbs"):
    """Skin normal vectors with the same weights (rotation only,
    renormalised).  Zero-weight normals pass through normalised."""
    if method not in ("lbs", "dqs"):
        raise ValueError(f"method must be 'lbs' or 'dqs', got {method!r}")
    norms = [_unit(_vec(n, f"normals[{i}]"), f"normals[{i}]")
             for i, n in enumerate(normals)]
    matrices = _skin_matrices_of(armature)
    rots = {name: _orthonormalize3(_mat4_rot(m))
            for name, m in matrices.items()}
    dqs = {name: _dq_from_matrix(m) for name, m in matrices.items()} \
        if method == "dqs" else {}
    out = [None] * len(norms)
    exclude = {n for n, b in armature._bones.items() if not b.deform} \
        if isinstance(armature, Armature) else ()
    for i, entries in _checked_entries(weights, len(norms), matrices,
                                       "keep", exclude):
        if not entries:
            out[i] = norms[i]
        elif method == "dqs":
            real, _ = _dq_blend([(w, dqs[b]) for b, w in entries])
            out[i] = _unit(_mat3_vec(_q_to_mat3(real), norms[i]))
        else:
            acc = (0.0, 0.0, 0.0)
            for bone, w in entries:
                acc = _add(acc, _mul(_mat3_vec(rots[bone], norms[i]), w))
            if _len(acc) < 1e-9:
                # Opposing rotations cancelled (180-degree twist blend):
                # fall back to the heaviest bone's rotation.
                heaviest = max(entries, key=lambda bw: bw[1])[0]
                acc = _mat3_vec(rots[heaviest], norms[i])
            out[i] = _unit(acc, f"skinned normal {i}")
    return out


def smooth_weights(weights, neighbors=None, faces=None, iterations=1,
                   factor=0.5):
    """Smooth weights over mesh adjacency (Blender weight smoothing):
    each vertex mixes toward the average of its neighbours.
    ``neighbors`` is a per-vertex index list, or pass ``faces`` (index
    tuples) to derive adjacency.  Isolated vertices keep their weights."""
    weights = normalize_weights(list(weights))
    count = len(weights)
    if neighbors is None:
        if faces is None:
            raise ValueError("smooth_weights needs neighbors or faces")
        neighbors = [set() for _ in range(count)]
        for face in faces:
            face = [int(i) for i in face]
            for i in face:
                if not 0 <= i < count:
                    raise ValueError(f"face index {i} out of range "
                                     f"0..{count - 1}")
            for i in face:
                neighbors[i].update(j for j in face if j != i)
        neighbors = [sorted(s) for s in neighbors]
    neighbors = [list(n) for n in neighbors]
    if len(neighbors) != count:
        raise ValueError(f"{count} weight entries but {len(neighbors)} "
                         f"neighbor lists")
    iterations = int(_num(iterations, "iterations", lo=0))
    factor = _num(factor, "factor", lo=0.0, hi=1.0)
    for _ in range(iterations):
        out = []
        for i, entry in enumerate(weights):
            nbrs = [j for j in neighbors[i] if 0 <= j < count and j != i]
            if not nbrs or factor == 0.0:
                out.append(dict(entry))
                continue
            avg = {}
            for j in nbrs:
                for bone, w in weights[j].items():
                    avg[bone] = avg.get(bone, 0.0) + w / len(nbrs)
            mixed = {b: (1 - factor) * entry.get(b, 0.0)
                     + factor * avg.get(b, 0.0)
                     for b in set(entry) | set(avg)}
            out.append({b: w for b, w in mixed.items() if w > 1e-12})
        weights = normalize_weights(out)
    return weights


def mirror_bone_name(name):
    """Swap a left/right bone suffix: .L<->.R, _L<->_R, Left<->Right.
    Names without a side marker are returned unchanged."""
    for left, right in ((".L", ".R"), ("_L", "_R"), ("Left", "Right"),
                        (".l", ".r"), ("_l", "_r")):
        if name.endswith(left):
            return name[:-len(left)] + right
        if name.endswith(right):
            return name[:-len(right)] + left
    return name


def _mirror_pairs(vertices, axis, tolerance):
    """For each vertex, the index of its mirror counterpart across the
    plane axis=0 (nearest within tolerance), or None."""
    axis = {"x": 0, "y": 1, "z": 2}.get(axis, axis)
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 'x', 'y' or 'z', got {axis!r}")
    verts = _vertices(vertices)
    pairs = []
    for v in verts:
        mirrored = tuple(-c if i == axis else c for i, c in enumerate(v))
        best, best_dist = None, tolerance
        for j, other in enumerate(verts):
            d = _len(_sub(other, mirrored))
            if d <= best_dist:
                best, best_dist = j, d
        pairs.append(best)
    return pairs


def mirror_weights(weights, vertices, axis="x", tolerance=1e-6):
    """Mirror weights across the axis=0 plane: each vertex takes its
    mirror counterpart's weights with .L/.R bone names swapped
    (Blender Mirror Vertex Groups).  Vertices with no counterpart keep
    their own weights, name-swapped."""
    weights = normalize_weights(list(weights))
    if len(weights) != len(list(vertices)):
        raise ValueError("weights and vertices must match one-to-one")
    pairs = _mirror_pairs(vertices, axis, _num(tolerance, "tolerance",
                                               lo=0.0))
    out = []
    for i, entry in enumerate(weights):
        source = weights[pairs[i]] if pairs[i] is not None else entry
        out.append({mirror_bone_name(b): w for b, w in source.items()})
    return normalize_weights(out)


def symmetrize_weights(weights, vertices, axis="x", tolerance=1e-6):
    """Average each vertex's weights with its mirrored counterpart
    (name-swapped), so left and right sides match exactly."""
    weights = normalize_weights(list(weights))
    mirrored = mirror_weights(weights, vertices, axis=axis,
                              tolerance=tolerance)
    out = []
    for entry, mirror in zip(weights, mirrored):
        mixed = {b: 0.5 * (entry.get(b, 0.0) + mirror.get(b, 0.0))
                 for b in set(entry) | set(mirror)}
        out.append({b: w for b, w in mixed.items() if w > 1e-12})
    return normalize_weights(out)


class PoseLibrary:
    """Named poses for one armature shape (Blender pose library).

        lib = PoseLibrary()
        lib.add("wave", arm)              # snapshot current pose
        lib.apply(arm, "wave", blend=0.5) # mix in from current pose
    """

    def __init__(self):
        self._poses = {}

    @property
    def names(self):
        return list(self._poses)

    def __len__(self):
        return len(self._poses)

    def __contains__(self, name):
        return name in self._poses

    def add(self, name, armature):
        if not isinstance(armature, Armature):
            raise ValueError("PoseLibrary.add needs an Armature")
        self._poses[_name(name, "pose name")] = armature.get_pose()
        return self

    def get(self, name):
        try:
            return self._poses[name]
        except KeyError:
            raise ValueError(f"no pose {name!r}; poses: {self.names}") \
                from None

    def remove(self, name):
        self.get(name)
        del self._poses[name]
        return self

    def apply(self, armature, name, blend=1.0):
        """Apply a stored pose, blended from the armature's current pose
        (blend=0 leaves it unchanged, 1 is the stored pose)."""
        blend = _num(blend, "blend", lo=0.0, hi=1.0)
        armature.blend_poses(armature.get_pose(), self.get(name), blend)
        return armature

    def to_dict(self):
        return {name: {bone: {"quaternion": list(e["quaternion"]),
                              "location": list(e["location"]),
                              "scale": list(e["scale"])}
                       for bone, e in pose.items()}
                for name, pose in self._poses.items()}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("PoseLibrary.from_dict needs a dict of poses")
        lib = cls()
        for name, pose in data.items():
            if not isinstance(pose, dict):
                raise ValueError(f"pose {name!r} must be a dict of bones")
            clean = {}
            for bone, e in pose.items():
                try:
                    entry = {"quaternion": tuple(float(v) for v in
                                                 e["quaternion"]),
                             "location": tuple(float(v) for v in
                                               e["location"]),
                             "scale": tuple(float(v) for v in
                                            e.get("scale", (1.0, 1.0, 1.0)))}
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"pose {name!r} bone {bone!r}: bad entry {e!r} "
                        f"({exc})") from None
                if len(entry["quaternion"]) != 4 or \
                        len(entry["location"]) != 3 or \
                        len(entry["scale"]) != 3 or not all(
                            math.isfinite(v) for part in entry.values()
                            for v in part):
                    raise ValueError(
                        f"pose {name!r} bone {bone!r}: quaternion needs 4 "
                        f"finite numbers, location/scale 3 each")
                clean[bone] = entry
            lib._poses[_name(name, "pose name")] = clean
        return lib


def retarget_pose(source, target, name_map=None, location_scale=1.0):
    """Copy a pose from one armature to another (retargeting).

    ``name_map`` maps source bone -> target bone (default: same names,
    bones missing on either side are skipped; an explicit map with a
    missing bone raises).  Local rotations copy as-is, so this assumes
    similar rest orientations; root-bone locations are multiplied by
    ``location_scale`` (e.g. height ratio).  Returns copied target names.
    """
    if not isinstance(source, Armature) or not isinstance(target, Armature):
        raise ValueError("retarget_pose needs two Armatures")
    location_scale = _num(location_scale, "location_scale")
    if name_map is None:
        pairs = [(n, n) for n in source.names if n in target]
    else:
        pairs = []
        for src, dst in name_map.items():
            source.bone(src)
            target.bone(dst)
            pairs.append((src, dst))
    copied = []
    for src, dst in pairs:
        target.set_quaternion(dst, source.quaternion(src))
        if target.bone(dst).parent is None:
            target.set_location(dst, _mul(source.location(src),
                                          location_scale))
        copied.append(dst)
    return copied


def cheat_sheet():
    return """\
rigging -- bones / FK / IK / shape keys / skinning (Z-up, degrees)
  arm = Armature(); arm.add_bone("hips", (0,0,1), (0,0,1.2))
  arm.add_chain(["upper","fore"], [(0,0,1.4),(.3,0,1.4),(.55,0,1.4)], parent="hips")
  arm = humanoid(height=1.8)                      # ready T-pose skeleton
  arm.rotate("upper", axis=(0,-1,0), degrees=45)  # FK lift; children follow
  arm.set_rotation("upper", (0,0,1), 0)           # absolute, from rest
  arm.move("hips", (0,0,0.1)); arm.reset_pose()
  arm.head("fore"); arm.tail("fore"); arm.joint_positions()
  r = arm.solve_ik("upper", "fore", target=(.3,.2,1.1), pole=(.3,-1,1.4))
  r.reached, r.end, r.elbow                       # False if out of reach
  arm.solve_ik_chain(["a","b","c"], target, pole=p, stretch=0.5)  # FABRIK
  arm.solve_spline_ik(["a","b","c"], curve_points)  # joints along a curve
  arm.ik_fk_blend("upper", "fore", target, pole=p, ik_weight=0.5)
  arm.curl(["f1","f2","f3"], axis=(0,0,1), total_degrees=90)
  arm.damped_track("head", target); arm.stretch_to("arm", target)
  arm.copy_rotation("a", "b"); arm.copy_location("a", "b", influence=0.5)
  arm.hinge_rotation("elbow", axis=(1,0,0)); arm.clamp_rotation("neck", 60)
  lib = PoseLibrary(); lib.add("wave", arm); lib.apply(arm, "wave", blend=.5)
  retarget_pose(source_arm, target_arm, location_scale=0.9)
  keys = ShapeKeys(base); keys.add("smile", smile_verts)
  keys.add("fix", fix_verts, relative_to="smile", mask={3: 1.0})
  keys.drive("bulge", arm.pose_angle("elbow"), 20, 90)   # corrective
  verts = keys.blend({"smile": 0.5})
  weights = auto_weights(base, arm)               # or [{"bone": w}, ...]
  weights = smooth_weights(weights, faces=faces, iterations=2)
  weights = mirror_weights(weights, base)         # .L/.R swap across x=0
  posed = skin(verts, weights, arm)               # linear blend skinning
  posed = skin(verts, weights, arm, method="dqs") # dual-quaternion, no
                                                  # candy-wrapper collapse
  normals = skin_normals(normals, weights, arm, method="dqs")
  rig = Rig(arm, base, shape_keys=keys); posed = rig.deform({"smile": .5})
  sw = IKFKSwitch(arm, "upper", "fore", target=t, pole=p); sw.set_weight(.5)
  out = retarget_motion(frames, src, arm, units="cm", extract_root=True)
  keys = facial_shape_set(base, {"mouth": [...], "brow": [...]})
  stack = DeformStack().add_armature(weights, arm).add_wave()
"""


# ------------------------------------------------- breadth: rigging depth
ROTATION_ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")


def euler_to_quaternion(euler_degrees, order="XYZ"):
    """Euler angles (degrees, x/y/z components) in a Blender rotation
    mode order -> quaternion (w,x,y,z).  Order 'XYZ' means
    R = Rx * Ry * Rz (Z applied first to vectors)."""
    order = str(order).upper()
    if order not in ROTATION_ORDERS:
        raise ValueError(f"order must be one of {ROTATION_ORDERS}")
    angles = _vec(euler_degrees, "euler_degrees")
    axes = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
    q = (1.0, 0.0, 0.0, 0.0)
    for letter in order:
        q = _q_mul(q, _q_axis_angle(axes[letter],
                                    angles["XYZ".index(letter)]))
    return _q_norm(q)


def quaternion_to_euler(quaternion, order="XYZ"):
    """Inverse of :func:`euler_to_quaternion` -> (x, y, z) degrees."""
    order = str(order).upper()
    if order not in ROTATION_ORDERS:
        raise ValueError(f"order must be one of {ROTATION_ORDERS}")
    q = tuple(float(c) for c in quaternion)
    if len(q) != 4:
        raise ValueError("quaternion must be (w, x, y, z)")
    m = _q_to_mat3(_q_norm(q))
    i, j, k = ("XYZ".index(c) for c in order)
    parity = 1.0 if order in ("XYZ", "YZX", "ZXY") else -1.0
    sin_b = _clamp(parity * m[i][k], -1.0, 1.0)
    b = math.asin(sin_b)
    if abs(math.cos(b)) > 1e-6:
        a = math.atan2(-parity * m[j][k], m[k][k])
        c = math.atan2(-parity * m[i][j], m[i][i])
    else:                                    # gimbal lock: fold c into a
        a = math.atan2(parity * m[k][j], m[j][j])
        c = 0.0
    angles = [0.0, 0.0, 0.0]
    angles[i], angles[j], angles[k] = (math.degrees(a), math.degrees(b),
                                       math.degrees(c))
    return tuple(angles)


def envelope_weights(vertices, armature, max_bones=4):
    """Armature-envelope weights (Blender Envelope deform): a vertex is
    influenced by deform bones whose envelope (segment fattened by the
    interpolated head/tail radius + envelope_distance) reaches it;
    weight falls off smoothly to 0 at the envelope surface.  Vertices
    outside every envelope get {} (unweighted)."""
    if not isinstance(armature, Armature):
        raise ValueError("envelope_weights needs an Armature")
    verts = _vertices(vertices)
    out = []
    for v in verts:
        scored = []
        for name in armature.deform_bones:
            bone = armature.bone(name)
            # closest point parameter along the segment
            ab = _sub(bone.tail, bone.head)
            t = _clamp(_dot(_sub(v, bone.head), ab) / _dot(ab, ab), 0.0, 1.0)
            closest = _add(bone.head, _mul(ab, t))
            radius = bone.head_radius + t * (bone.tail_radius
                                             - bone.head_radius)
            reach = radius + bone.envelope_distance
            dist = _len(_sub(v, closest))
            if dist < reach:
                falloff = 1.0 if dist <= radius else \
                    1.0 - (dist - radius) / max(bone.envelope_distance, 1e-9)
                scored.append((falloff * falloff, name))
        scored.sort(reverse=True)
        entry = {name: w for w, name in scored[:max_bones] if w > 0}
        out.append(entry)
    # normalise only non-empty entries (empty stays unweighted)
    return [normalize_weights([e])[0] if e else {} for e in out]


def bbone_points(armature, name, segments=None):
    """B-bone subdivision points along the posed bone (segments+1
    points, head..tail).  Ease in/out redistributes spacing toward the
    ends, as Blender's B-bone easing does for deformation falloff."""
    bone = armature.bone(name)
    segments = bone.bbone_segments if segments is None else int(segments)
    if not 1 <= segments <= 64:
        raise ValueError("segments must be in 1..64")
    ev = armature.evaluate()[name]
    points = []
    for s in range(segments + 1):
        u = s / segments
        eased = u
        if bone.bbone_ease_in:
            eased = eased * (1 - bone.bbone_ease_in) \
                + bone.bbone_ease_in * u * u
        if bone.bbone_ease_out:
            eased = eased * (1 - bone.bbone_ease_out) \
                + bone.bbone_ease_out * (1 - (1 - u) ** 2)
        points.append(tuple(ev.head[i] + (ev.tail[i] - ev.head[i]) * eased
                            for i in range(3)))
    points[0], points[-1] = ev.head, ev.tail
    return points


class VertexGroups:
    """Named vertex groups with weights (Blender vertex groups):
    assign with replace/add/subtract, select by threshold, copy/mirror,
    and convert to per-vertex skin weights."""

    def __init__(self, vertex_count):
        if int(vertex_count) != vertex_count or vertex_count < 0:
            raise ValueError("vertex_count must be an int >= 0")
        self.vertex_count = int(vertex_count)
        self._groups = {}

    @property
    def names(self):
        return list(self._groups)

    def __contains__(self, name):
        return name in self._groups

    def _check(self, indices):
        out = []
        for i in indices:
            if int(i) != i or not 0 <= i < self.vertex_count:
                raise ValueError(f"vertex index {i!r} out of range "
                                 f"0..{self.vertex_count - 1}")
            out.append(int(i))
        return out

    def assign(self, name, indices, weight=1.0, mode="replace"):
        """mode: 'replace' set, 'add' accumulate (clamped 0..1),
        'subtract' remove weight (drops at 0)."""
        if mode not in ("replace", "add", "subtract"):
            raise ValueError("mode must be replace/add/subtract")
        weight = _num(weight, "weight", lo=0.0, hi=1.0)
        group = self._groups.setdefault(_name(name, "group name"), {})
        for i in self._check(indices):
            if mode == "replace":
                value = weight
            elif mode == "add":
                value = min(1.0, group.get(i, 0.0) + weight)
            else:
                value = group.get(i, 0.0) - weight
            if value <= 0.0:
                group.pop(i, None)
            else:
                group[i] = value
        return self

    def remove(self, name, indices=None):
        group = self._groups.get(name)
        if group is None:
            raise ValueError(f"no vertex group {name!r}; have {self.names}")
        if indices is None:
            del self._groups[name]
        else:
            for i in self._check(indices):
                group.pop(i, None)
        return self

    def weights(self, name):
        if name not in self._groups:
            raise ValueError(f"no vertex group {name!r}; have {self.names}")
        return dict(self._groups[name])

    def select(self, name, threshold=0.0):
        """Indices in the group with weight > threshold (Select)."""
        return sorted(i for i, w in self.weights(name).items()
                      if w > threshold)

    def copy(self, name, new_name=None):
        data = self.weights(name)
        target = new_name or f"{name}.copy"
        self._groups[_name(target, "group name")] = dict(data)
        return target

    def mirror_names(self):
        """Create .L<->.R mirrored copies of every sided group."""
        made = []
        for name in list(self._groups):
            mirrored = mirror_bone_name(name)
            if mirrored != name and mirrored not in self._groups:
                self._groups[mirrored] = dict(self._groups[name])
                made.append(mirrored)
        return made

    def to_weights(self):
        """Per-vertex {group: weight} list for skin() (unnormalised)."""
        out = [dict() for _ in range(self.vertex_count)]
        for name, group in self._groups.items():
            for i, w in group.items():
                out[i][name] = w
        return out


def clean_weights(weights, threshold=0.01):
    """Weight-paint Clean: drop weights <= threshold, renormalise.
    Vertices left empty stay {} (unweighted)."""
    threshold = _num(threshold, "threshold", lo=0.0, hi=1.0)
    out = []
    for i, entry in enumerate(weights):
        kept = {b: w for b, w in _weight_entries(entry, i) if w > threshold}
        out.append(normalize_weights([kept])[0] if kept else {})
    return out


def quantize_weights(weights, steps=4):
    """Weight-paint Quantize: snap weights to ``steps`` levels
    (0, 1/steps, ..., 1), renormalise."""
    if int(steps) != steps or steps < 1:
        raise ValueError("steps must be an int >= 1")
    out = []
    for i, entry in enumerate(weights):
        snapped = {b: round(w * steps) / steps
                   for b, w in _weight_entries(entry, i)}
        snapped = {b: w for b, w in snapped.items() if w > 0}
        out.append(normalize_weights([snapped])[0] if snapped else {})
    return out


def weight_levels(weights, gain=1.0, offset=0.0):
    """Weight-paint Levels: w' = clamp(w * gain + offset), renormalise."""
    gain, offset = _num(gain, "gain"), _num(offset, "offset")
    out = []
    for i, entry in enumerate(weights):
        adjusted = {b: _clamp(w * gain + offset, 0.0, 1.0)
                    for b, w in _weight_entries(entry, i)}
        adjusted = {b: w for b, w in adjusted.items() if w > 0}
        out.append(normalize_weights([adjusted])[0] if adjusted else {})
    return out


def gradient_weights(vertices, weights, bone, start, end, mode="linear"):
    """Weight-paint Gradient: set ``bone`` weight by position along
    start->end (0 at start, 1 at end; 'linear' or 'radial' from start),
    other bones scaled down to keep the total at 1."""
    verts = _vertices(vertices)
    start, end = _vec(start, "start"), _vec(end, "end")
    if mode not in ("linear", "radial"):
        raise ValueError("gradient mode must be 'linear' or 'radial'")
    axis = _sub(end, start)
    span = _dot(axis, axis)
    if span < _EPS:
        raise ValueError("gradient start and end must differ")
    out = []
    for i, v in enumerate(verts):
        if mode == "linear":
            u = _clamp(_dot(_sub(v, start), axis) / span, 0.0, 1.0)
        else:
            u = _clamp(_len(_sub(v, start)) / math.sqrt(span), 0.0, 1.0)
        entry = dict(_weight_entries(weights[i], i)) \
            if i < len(weights) else {}
        others = {b: w for b, w in entry.items() if b != bone}
        total = sum(others.values())
        if total > 0:
            others = {b: w / total * (1.0 - u) for b, w in others.items()}
        if u > 0:
            others[bone] = u
        out.append({b: w for b, w in others.items() if w > 1e-12})
    return out


def transfer_weights(source_vertices, source_weights, target_vertices):
    """Data Transfer (nearest-vertex): each target vertex copies the
    weights of the nearest source vertex."""
    src = _vertices(source_vertices, "source_vertices")
    tgt = _vertices(target_vertices, "target_vertices")
    if len(source_weights) != len(src) or not src:
        raise ValueError("source_weights must match source_vertices")
    out = []
    for v in tgt:
        nearest = min(range(len(src)),
                      key=lambda i: _len(_sub(src[i], v)))
        out.append(dict(_weight_entries(source_weights[nearest], nearest)))
    return out


def flip_pose(armature):
    """Flip Pose (mirror across x=0): .L/.R bone poses swap with mirrored
    rotation/location; centre bones mirror in place.  Mutates, returns
    the armature."""
    if not isinstance(armature, Armature):
        raise ValueError("flip_pose needs an Armature")
    pose = armature.get_pose()
    for name in armature.names:
        source = mirror_bone_name(name)
        entry = pose.get(source, pose[name])
        w, x, y, z = entry["quaternion"]
        loc = entry["location"]
        armature.set_quaternion(name, (w, x, -y, -z))
        armature.set_location(name, (-loc[0], loc[1], loc[2]))
        armature.set_scale(name, entry["scale"])
    return armature


def apply_pose_as_rest(armature):
    """Apply Pose as Rest Pose: new Armature whose rest bones are the
    current posed head/tail, pose reset to identity.  Hierarchy, roll
    and bone properties carry over."""
    if not isinstance(armature, Armature):
        raise ValueError("apply_pose_as_rest needs an Armature")
    posed = armature.evaluate()
    out = Armature(armature.name)
    for name in armature._order():
        bone = armature.bone(name)
        head, tail = posed[name].head, posed[name].tail
        if _len(_sub(tail, head)) < 1e-9:
            tail = _add(head, (0.0, bone.length, 0.0))
        out.add_bone(name, head, tail, parent=bone.parent, roll=bone.roll,
                     use_connect=False,
                     inherit_rotation=bone.inherit_rotation,
                     inherit_scale=bone.inherit_scale, deform=bone.deform,
                     collections=bone.collections, hide=bone.hide,
                     custom_shape=bone.custom_shape, color=bone.color)
    return out


# ------------------------------------------------- wave25: rigging gaps
# Stateful IK/FK switch (FK pose kept), pose-library search + thumbnail
# spec, shape-key drivers with slider limits, facial/viseme shape set,
# deform-modifier stack (displace/wave/lattice/armature/corrective
# smooth, ordered), bone IK constraint + custom shapes + collections,
# and motion retargeting (unit/motion scale, root-motion extraction,
# foot lock).  All wired through the existing FK/IK/skinning evaluation.

class IKFKSwitch:
    """Blender-style IK/FK switch for one 2-bone chain.

    The FK pose current at construction (or at ``capture_fk()``) is kept
    verbatim: ``set_weight(0)`` restores it exactly, ``set_weight(1)``
    is pure IK to ``target``/``pole``, in between slerps FK->IK.
    ``snap_ik_to_fk()`` moves the IK target onto the FK end effector;
    ``snap_fk_to_ik()`` bakes the IK pose as the new kept FK pose."""

    def __init__(self, armature, root, mid, target=None, pole=None):
        if not isinstance(armature, Armature):
            raise ValueError("IKFKSwitch needs an Armature")
        armature.bone(root); armature.bone(mid)
        if armature.bone(mid).parent != root:
            raise ValueError(f"IK chain mid {mid!r} must be a child of "
                             f"root {root!r}")
        self.armature, self.root, self.mid = armature, root, mid
        self.pole = None if pole is None else _vec(pole, "pole")
        self.target = (armature.tail(mid) if target is None
                       else _vec(target, "target"))
        self.weight = 0.0
        self._fk_pose = armature.get_pose()

    def capture_fk(self):
        self._fk_pose = self.armature.get_pose()
        return self

    @property
    def fk_pose(self):
        return {n: dict(e) for n, e in self._fk_pose.items()}

    def set_weight(self, weight, target=None, pole=None):
        weight = _num(weight, "ik_weight", lo=0.0, hi=1.0)
        if target is not None:
            self.target = _vec(target, "target")
        if pole is not None:
            self.pole = _vec(pole, "pole")
        arm = self.armature
        arm.set_pose(self._fk_pose)               # FK pose kept, exact
        result = None
        if weight > 0.0:
            result = arm.solve_ik(self.root, self.mid, self.target,
                                  pole=self.pole, blend=weight)
        self.weight = weight
        end = arm.tail(self.mid)
        return IKResult(root=self.root, mid=self.mid, target=self.target,
                        end=end, elbow=arm.head(self.mid),
                        reached=_len(_sub(end, self.target)) <= 1e-6,
                        distance=_len(_sub(end, self.target)))

    def snap_ik_to_fk(self):
        self.armature.set_pose(self._fk_pose)
        self.target = self.armature.tail(self.mid)
        return self.set_weight(self.weight)

    def snap_fk_to_ik(self):
        self.set_weight(1.0)
        self.capture_fk()
        return self.set_weight(self.weight)


def _pose_library_search(self, query):
    """Pose names matching ``query`` (case-insensitive substring),
    prefix matches first, then alphabetical.  Empty query = all."""
    q = str(query).strip().lower()
    names = self.names
    if not q:
        return sorted(names)
    hits = [n for n in names if q in n.lower()]
    return sorted(hits, key=lambda n: (not n.lower().startswith(q),
                                       n.lower()))


def _pose_library_thumbnail_spec(self, name, armature, width=96, height=96):
    """Thumbnail spec for a stored pose: front-view (X/Z) joint layout
    of the pose applied to ``armature``, normalised into a
    ``width``x``height`` box (y down, aspect kept).  Data only -- the
    caller draws it; the armature's own pose is restored."""
    if not isinstance(armature, Armature):
        raise ValueError("thumbnail_spec needs an Armature")
    width = _num(width, "width", lo=1); height = _num(height, "height", lo=1)
    pose = self.get(name)
    saved = armature.get_pose()
    try:
        armature.set_pose(pose)
        joints = {n: armature.head(n) for n in armature.names}
        tails = {n: armature.tail(n) for n in armature.names}
    finally:
        armature.set_pose(saved)
    pts = list(joints.values()) + list(tails.values())
    xs = [p[0] for p in pts]; zs = [p[2] for p in pts]
    span_x = max(max(xs) - min(xs), 1e-9); span_z = max(max(zs) - min(zs), 1e-9)
    scale = min(width / span_x, height / span_z)
    def proj(p):
        return (round((p[0] - min(xs)) * scale, 3),
                round(height - (p[2] - min(zs)) * scale, 3))
    return {"pose": name, "width": width, "height": height, "view": "front",
            "joints": {n: proj(p) for n, p in joints.items()},
            "bones": [(n, proj(joints[n]), proj(tails[n]))
                      for n in armature.names],
            "bounds": {"x": (min(xs), max(xs)), "z": (min(zs), max(zs))}}


PoseLibrary.search = _pose_library_search
PoseLibrary.thumbnail_spec = _pose_library_thumbnail_spec


def _shapekeys_set_clamped(self, name, value):
    """Set a key clamped to its slider limits; returns the value set."""
    lo, hi = self.slider_range(name)
    value = _clamp(_num(value, "value"), lo, hi)
    self.set(name, value)
    return value


ShapeKeys.set_clamped = _shapekeys_set_clamped


class ShapeKeyDriver:
    """Driver: shape-key value from a bone's pose angle, clamped to the
    key's slider limits.  ``evaluate()`` reads the live armature."""

    def __init__(self, shape_keys, key, armature, bone,
                 start_degrees=0.0, full_degrees=90.0):
        if not isinstance(shape_keys, ShapeKeys):
            raise ValueError("ShapeKeyDriver needs ShapeKeys")
        if not isinstance(armature, Armature):
            raise ValueError("ShapeKeyDriver needs an Armature")
        shape_keys.slider_range(key)              # validates key exists
        armature.bone(bone)
        self.shape_keys, self.key = shape_keys, key
        self.armature, self.bone = armature, bone
        self.start = _num(start_degrees, "start_degrees")
        self.full = _num(full_degrees, "full_degrees")

    def evaluate(self):
        angle = self.armature.pose_angle(self.bone)
        raw = corrective_value(angle, self.start, self.full)
        return self.shape_keys.set_clamped(self.key, raw)


def apply_correctives(armature, shape_keys, specs):
    """Drive corrective keys from joint angles in one call.
    ``specs`` = [(key, bone, start_degrees, full_degrees), ...].
    Returns {key: value_set}."""
    out = {}
    for key, bone, start, full in specs:
        out[key] = ShapeKeyDriver(shape_keys, key, armature, bone,
                                  start, full).evaluate()
    return out


# Facial / corrective shape set -------------------------------------------
VISEMES = ("A", "E", "I", "O", "U", "M")
_FACIAL_KEYS = ("smile", "jaw_open", "brow_raise", "brow_lower",
                "eye_close.L", "eye_close.R", "look_left", "look_right",
                "look_up", "look_down")


def facial_shape_set(base_vertices, regions):
    """Build a facial ShapeKeys set from vertex regions.

    ``regions`` maps region name -> vertex indices; recognised regions:
    mouth, jaw, brow, eye.L, eye.R, eyes.  Keys created (only where the
    region exists): smile, jaw_open, brow_raise, brow_lower,
    eye_close.L/R, look_left/right/up/down, and visemes viseme_A/E/I/
    O/U/M -- each a deterministic geometric delta on its region
    (translate/scale about the region centroid), so the set is real
    deformable data the caller can refine, not placeholder names."""
    base = _vertices(base_vertices, "base_vertices")
    if not isinstance(regions, dict) or not regions:
        raise ValueError("regions must be a non-empty {name: [indices]}")
    clean = {}
    for name, idx in regions.items():
        idx = [int(i) for i in idx]
        if not idx or any(i < 0 or i >= len(base) for i in idx):
            raise ValueError(f"region {name!r} has bad indices {idx}")
        clean[str(name)] = idx
    keys = ShapeKeys(base)

    def centroid(idx):
        return tuple(sum(base[i][c] for i in idx) / len(idx)
                     for c in range(3))

    def add(name, idx, fn):
        deltas = [(0.0, 0.0, 0.0)] * len(base)
        cen = centroid(idx)
        for i in idx:
            deltas[i] = fn(_sub(base[i], cen), cen)
        keys.add_delta(name, deltas)

    mouth = clean.get("mouth"); jaw = clean.get("jaw", mouth)
    brow = clean.get("brow")
    eyes = clean.get("eyes") or ((clean.get("eye.L", []) +
                                   clean.get("eye.R", [])) or None)
    if mouth:
        # smile: mouth corners (far |x| from centroid) lift + widen
        add("smile", mouth,
            lambda d, c: (0.25 * d[0], 0.0, 0.6 * abs(d[0]) + 0.01))
        for vis, (sx, sz, dy) in {"A": (0.1, -1.2, 0.0), "E": (0.9, -0.2, 0.0),
                                  "I": (1.1, 0.1, 0.0), "O": (-0.5, -0.6, 0.02),
                                  "U": (-0.7, -0.3, 0.03),
                                  "M": (0.0, 0.35, 0.0)}.items():
            add(f"viseme_{vis}", mouth,
                lambda d, c, sx=sx, sz=sz, dy=dy:
                (sx * d[0], dy, sz * abs(d[2]) * (1 if d[2] < 0 else -0.3)
                 - 0.02 * (1 if sz < 0 else 0)))
    if jaw:
        add("jaw_open", jaw, lambda d, c: (0.0, -0.01, -0.09))
    if brow:
        add("brow_raise", brow, lambda d, c: (0.0, 0.0, 0.035))
        add("brow_lower", brow, lambda d, c: (0.0, 0.01, -0.03))
    for side in ("L", "R"):
        idx = clean.get(f"eye.{side}")
        if idx:
            add(f"eye_close.{side}", idx,
                lambda d, c: (0.0, 0.0, -0.8 * d[2]))
    if eyes:
        for name, off in (("look_left", (0.025, 0, 0)),
                          ("look_right", (-0.025, 0, 0)),
                          ("look_up", (0, 0, 0.02)),
                          ("look_down", (0, 0, -0.02))):
            add(name, eyes, lambda d, c, off=off: off)
    if len(keys) == 0:
        raise ValueError(f"no recognised facial regions in {sorted(clean)}; "
                         "use mouth/jaw/brow/eye.L/eye.R/eyes")
    return keys


def viseme_track(shape_keys, cues):
    """Lip-sync: ``cues`` = [(time, viseme, weight), ...]; returns
    [(time, {key: value})] with all viseme keys zeroed except the cue's,
    ready to feed ``shape_keys.blend(values)`` per frame."""
    out = []
    for time, viseme, weight in cues:
        viseme = str(viseme).upper()
        if viseme not in VISEMES:
            raise ValueError(f"viseme must be one of {VISEMES}, got {viseme!r}")
        key = f"viseme_{viseme}"
        shape_keys.slider_range(key)              # validates key exists
        values = {f"viseme_{v}": 0.0 for v in VISEMES
                  if f"viseme_{v}" in shape_keys}
        values[key] = _clamp(_num(weight, "weight"), 0.0, 1.0)
        out.append((_num(time, "time"), values))
    return out


# Deform modifiers ---------------------------------------------------------
def deform_displace(vertices, offset=(0.0, 0.0, 0.1), weights=None):
    """Displace deform: move verts along ``offset`` (per-vertex
    ``weights`` 0..1 scale it, vertex-group style)."""
    verts = _vertices(vertices); off = _vec(offset, "offset")
    if weights is None:
        weights = [1.0] * len(verts)
    if len(weights) != len(verts):
        raise ValueError(f"{len(verts)} vertices but {len(weights)} weights")
    return [_add(v, _mul(off, _clamp(_num(w, "weight"), 0.0, 1.0)))
            for v, w in zip(verts, weights)]


def deform_wave(vertices, axis=(0, 0, 1), direction=(0, 1, 0),
                wavelength=0.5, amplitude=0.05, phase=0.0):
    """Wave deform: sinusoidal offset along ``direction`` as a function
    of position along ``axis`` (Blender Wave modifier, one wave)."""
    verts = _vertices(vertices)
    ax = _unit(_vec(axis, "axis"), "axis")
    dr = _unit(_vec(direction, "direction"), "direction")
    wavelength = _num(wavelength, "wavelength", lo=1e-9)
    amplitude = _num(amplitude, "amplitude")
    phase = _num(phase, "phase")
    return [_add(v, _mul(dr, amplitude *
                         math.sin(2 * math.pi * _dot(v, ax) / wavelength
                                  + phase))) for v in verts]


def deform_lattice(vertices, control_points, bounds_min, bounds_max):
    """Lattice deform: trilinear warp inside an axis-aligned box.
    ``control_points`` = 8 corners in (x,y,z) binary order
    (000,100,010,110,001,101,011,111) giving each corner's new
    position; verts outside the box clamp to its surface parameter."""
    verts = _vertices(vertices)
    lo = _vec(bounds_min, "bounds_min"); hi = _vec(bounds_max, "bounds_max")
    if any(hi[c] <= lo[c] for c in range(3)):
        raise ValueError("bounds_max must exceed bounds_min on every axis")
    ctrl = _vertices(control_points, "control_points")
    if len(ctrl) != 8:
        raise ValueError(f"lattice needs 8 control points, got {len(ctrl)}")
    out = []
    for v in verts:
        t = [_clamp((v[c] - lo[c]) / (hi[c] - lo[c]), 0.0, 1.0)
             for c in range(3)]
        p = [0.0, 0.0, 0.0]
        for corner in range(8):
            w = 1.0
            for c in range(3):
                w *= t[c] if (corner >> c) & 1 else (1.0 - t[c])
            for c in range(3):
                p[c] += w * ctrl[corner][c]
        out.append(tuple(p))
    return out


def smooth_corrective(vertices, faces, iterations=1, factor=0.5,
                      pin=()):
    """Corrective Smooth: Laplacian-relax verts toward their face-
    neighbour average (volume-loss fix after skinning).  ``pin`` vertex
    indices never move.  ``factor`` 0..1 per iteration."""
    verts = [list(v) for v in _vertices(vertices)]
    factor = _num(factor, "factor", lo=0.0, hi=1.0)
    iterations = int(_num(iterations, "iterations", lo=0))
    neighbours = [set() for _ in verts]
    for face in faces:
        idx = [int(i) for i in face]
        if len(idx) < 3 or any(i < 0 or i >= len(verts) for i in idx):
            raise ValueError(f"bad face {face!r}")
        for i in idx:
            neighbours[i].update(j for j in idx if j != i)
    pinned = {int(i) for i in pin}
    for _ in range(iterations):
        new = [list(v) for v in verts]
        for i, nb in enumerate(neighbours):
            if i in pinned or not nb:
                continue
            for c in range(3):
                avg = sum(verts[j][c] for j in nb) / len(nb)
                new[i][c] = verts[i][c] + factor * (avg - verts[i][c])
        verts = new
    return [tuple(v) for v in verts]


class DeformStack:
    """Ordered deform-modifier stack (Blender modifier order): entries
    apply top-to-bottom, so order changes the result.  Each entry is
    (name, fn(vertices)->vertices); helpers build the standard ones."""

    def __init__(self):
        self._entries = []

    @property
    def names(self):
        return [n for n, _ in self._entries]

    def __len__(self):
        return len(self._entries)

    def add(self, name, fn):
        name = _name(name, "modifier name")
        if name in self.names:
            raise ValueError(f"modifier {name!r} already in stack")
        if not callable(fn):
            raise ValueError("modifier fn must be callable")
        self._entries.append((name, fn))
        return self

    def remove(self, name):
        self._entries = [(n, f) for n, f in self._entries if n != name]
        return self

    def move(self, name, index):
        entry = next((e for e in self._entries if e[0] == name), None)
        if entry is None:
            raise ValueError(f"no modifier {name!r}; stack: {self.names}")
        self._entries.remove(entry)
        self._entries.insert(int(_num(index, "index")), entry)
        return self

    def add_armature(self, weights, armature, name="armature", **kw):
        return self.add(name, lambda v: skin(v, weights, armature, **kw))

    def add_displace(self, offset=(0, 0, 0.1), weights=None,
                     name="displace"):
        return self.add(name, lambda v: deform_displace(v, offset, weights))

    def add_wave(self, name="wave", **kw):
        return self.add(name, lambda v: deform_wave(v, **kw))

    def add_lattice(self, control_points, bounds_min, bounds_max,
                    name="lattice"):
        return self.add(name, lambda v: deform_lattice(
            v, control_points, bounds_min, bounds_max))

    def add_smooth_corrective(self, faces, name="smooth_corrective", **kw):
        return self.add(name, lambda v: smooth_corrective(v, faces, **kw))

    def apply(self, vertices):
        verts = _vertices(vertices)
        for _name_, fn in self._entries:
            verts = _vertices(fn(verts), f"modifier {_name_!r} output")
            if len(verts) != len(vertices):
                raise ValueError(f"modifier {_name_!r} changed vertex count")
        return verts


# Bone constraints / shapes / collections ----------------------------------
class BoneIKConstraint:
    """IK constraint on a bone chain: target is a point or another
    bone's tail (``target_bone``); ``influence`` blends FK->IK."""

    def __init__(self, root, mid, target=None, target_bone=None,
                 pole=None, influence=1.0):
        if (target is None) == (target_bone is None):
            raise ValueError("give exactly one of target / target_bone")
        self.root, self.mid = _name(root, "root"), _name(mid, "mid")
        self.target = None if target is None else _vec(target, "target")
        self.target_bone = (None if target_bone is None
                            else _name(target_bone, "target_bone"))
        self.pole = None if pole is None else _vec(pole, "pole")
        self.influence = _num(influence, "influence", lo=0.0, hi=1.0)

    def apply(self, armature):
        if not isinstance(armature, Armature):
            raise ValueError("BoneIKConstraint.apply needs an Armature")
        target = (armature.tail(self.target_bone) if self.target_bone
                  else self.target)
        return armature.solve_ik(self.root, self.mid, target,
                                 pole=self.pole, blend=self.influence)


CUSTOM_BONE_SHAPES = ("circle", "square", "diamond", "arrow", "sphere")


def set_custom_bone_shape(armature, bone, shape="circle", scale=1.0):
    """Assign a custom bone shape (widget) + scale; stored on the bone
    and in ``armature.custom_shapes``.  Returns the wireframe spec."""
    if shape not in CUSTOM_BONE_SHAPES:
        raise ValueError(f"shape must be one of {CUSTOM_BONE_SHAPES}")
    armature.bone(bone)
    scale = _num(scale, "scale", lo=1e-9)
    armature.bone(bone).custom_shape = shape
    registry = getattr(armature, "custom_shapes", None)
    if registry is None:
        registry = armature.custom_shapes = {}
    registry[bone] = {"shape": shape, "scale": scale}
    return bone_shape_geometry(armature, bone)


def bone_shape_geometry(armature, bone):
    """Wireframe points (bone-local, Y along bone) for the bone's
    custom shape, scaled; a plain line if none assigned."""
    b = armature.bone(bone)
    spec = getattr(armature, "custom_shapes", {}).get(bone, {})
    shape = spec.get("shape", b.custom_shape)
    s = spec.get("scale", 1.0) * 0.1
    if shape == "circle" or shape == "sphere":
        pts = [(s * math.cos(a), 0.0, s * math.sin(a))
               for a in [i * math.pi / 8 for i in range(17)]]
    elif shape == "square":
        pts = [(-s, 0, -s), (s, 0, -s), (s, 0, s), (-s, 0, s), (-s, 0, -s)]
    elif shape == "diamond":
        pts = [(0, 0, s), (s, 0, 0), (0, 0, -s), (-s, 0, 0), (0, 0, s)]
    elif shape == "arrow":
        pts = [(0, 0, 0), (0, 3 * s, 0), (-s, 2 * s, 0), (0, 3 * s, 0),
               (s, 2 * s, 0)]
    else:
        pts = [(0.0, 0.0, 0.0), (0.0, b.length, 0.0)]
    return {"bone": bone, "shape": shape, "scale": spec.get("scale", 1.0),
            "points": [tuple(float(c) for c in p) for p in pts]}


def assign_bone_collection(armature, bone, collection, remove=False):
    """Bone layers/collections: add (or remove) a bone's collection
    membership.  Visibility via ``set_collection_visible``."""
    b = armature.bone(bone)
    collection = _name(collection, "collection")
    cols = list(b.collections)
    if remove:
        cols = [c for c in cols if c != collection]
    elif collection not in cols:
        cols.append(collection)
    b.collections = tuple(cols)
    return b.collections


def mirror_pose(armature):
    """Mirror pose across x=0 (.L/.R swap) -- named alias of flip_pose."""
    return flip_pose(armature)


# Motion retargeting --------------------------------------------------------
UNIT_SCALES = {"m": 1.0, "cm": 0.01, "mm": 0.001, "inch": 0.0254,
               "ft": 0.3048}


def _armature_height(armature):
    pts = [armature.rest_head(n) for n in armature.names] + \
          [armature.rest_tail(n) for n in armature.names]
    return max(p[2] for p in pts) - min(p[2] for p in pts)


def retarget_motion(frames, source, target, name_map=None, units="m",
                    motion_scale=None, auto_scale=False, root_bone=None,
                    extract_root=False, keep_root_height=True,
                    foot_lock=None):
    """Retarget a motion (list of ``get_pose()`` frame dicts from
    ``source``) onto ``target``.

    * motion scale / units: root locations scale by ``motion_scale``
      if given, else the ``units`` factor (source units -> metres),
      times target/source height ratio when ``auto_scale``.
    * root motion extract: with ``extract_root`` the root's scaled
      translation is returned as ``root_motion`` and removed from the
      frames (Z kept in-frame when ``keep_root_height``).
    * foot lock: ``foot_lock={"foot.L": ("thigh.L", "shin.L"), ...}``
      -- while a foot is near the ground (tail z < 0.12) and moving
      slowly frame-to-frame, its world position is locked via leg IK
      so it cannot skate.  Returns dict with frames (pose dicts for
      ``target.set_pose``), root_motion, scale, locked frame indices
      per foot.  ``target`` is left posed at the last frame."""
    if not isinstance(source, Armature) or not isinstance(target, Armature):
        raise ValueError("retarget_motion needs source and target Armatures")
    if units not in UNIT_SCALES:
        raise ValueError(f"units must be one of {sorted(UNIT_SCALES)}")
    if not frames:
        raise ValueError("frames must be a non-empty list of pose dicts")
    if name_map is None:
        pairs = [(n, n) for n in source.names if n in target]
    else:
        pairs = []
        for src, dst in name_map.items():
            source.bone(src); target.bone(dst); pairs.append((src, dst))
    if not pairs:
        raise ValueError("no bones map from source to target")
    scale = (_num(motion_scale, "motion_scale") if motion_scale is not None
             else UNIT_SCALES[units])
    if auto_scale:
        scale *= _armature_height(target) / max(_armature_height(source),
                                                 1e-9)
    root_dst = None
    if root_bone is not None:
        target.bone(root_bone); root_dst = root_bone
    else:
        roots = [dst for _s, dst in pairs
                 if target.bone(dst).parent is None]
        root_dst = roots[0] if roots else None
    foot_lock = dict(foot_lock or {})
    for foot, chain in foot_lock.items():
        target.bone(foot); target.bone(chain[0]); target.bone(chain[1])
    out_frames, root_motion = [], []
    locked_at, lock_pos, prev_foot = {}, {}, {}
    for i, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError("each frame must be a get_pose() dict")
        target.reset_pose()
        for src, dst in pairs:
            entry = frame.get(src)
            if entry is None:
                continue
            target.set_quaternion(dst, tuple(entry["quaternion"]))
            if dst == root_dst:
                target.set_location(dst, _mul(tuple(entry["location"]),
                                              scale))
        motion = (0.0, 0.0, 0.0)
        if root_dst is not None:
            # world-space root displacement from rest (location() is
            # bone-local, so measure the evaluated head instead)
            motion = _sub(target.head(root_dst),
                          target.rest_head(root_dst))
            if extract_root:
                target.move(root_dst,
                            (-motion[0], -motion[1],
                             0.0 if keep_root_height else -motion[2]))
        root_motion.append(motion)
        for foot, (hip, knee) in foot_lock.items():
            pos = target.tail(foot)
            speed = (_len(_sub(pos, prev_foot[foot]))
                     if foot in prev_foot else 0.0)
            if foot in lock_pos:
                if pos[2] > 0.25:                # clearly lifted: release
                    del lock_pos[foot]
                else:
                    target.solve_ik(hip, knee, lock_pos[foot],
                                    pole=_add(lock_pos[foot], (0, 1, 0)))
                    locked_at.setdefault(foot, []).append(i)
                    pos = target.tail(foot)
            elif pos[2] < 0.12 and speed < 0.03 and i > 0:
                lock_pos[foot] = pos
                locked_at.setdefault(foot, []).append(i)
            prev_foot[foot] = pos
        out_frames.append(target.get_pose())
    return {"frames": out_frames, "root_motion": root_motion,
            "scale": scale, "root_bone": root_dst,
            "locked_frames": locked_at,
            "mapped_bones": [dst for _s, dst in pairs]}


__all__ += ["IKFKSwitch", "ShapeKeyDriver", "apply_correctives",
            "facial_shape_set", "viseme_track", "VISEMES",
            "deform_displace", "deform_wave", "deform_lattice",
            "smooth_corrective", "DeformStack", "BoneIKConstraint",
            "set_custom_bone_shape", "bone_shape_geometry",
            "CUSTOM_BONE_SHAPES", "assign_bone_collection", "mirror_pose",
            "retarget_motion", "UNIT_SCALES"]
