"""ashen_easy.animation -- keyframes, easing, camera paths, clip mixing,
and look-at / follow constraints for Ashen.  Pure Python, standard library
only; no modelling, GUI, or 2D code.

Conventions (matching Ashen Core): metres, right-handed Z-up world
(+X east, +Y north, +Z up), angles in degrees, times in seconds.
A sampled :class:`CameraPose` feeds Ashen directly::

    pose = orbit(target=(0, 0, 1), radius=8, azimuth=(0, 90),
                 elevation=20, duration=4).sample(2.0)
    camera = Camera.look_at(pose.eye, pose.target, pose.fov)

Quick tour::

    # 1. Keyframed values (scalar or vector), easing on the segment that
    #    *starts* at a key, Blender-style.
    height = Track("height", [(0, 1.0), (2, 3.0, "ease_out"), (4, 1.0)])
    height.sample(1.0)                      # eased halfway up

    # 2. Clips and NLA-like mixing (layers bottom -> top, strip fades).
    walk = Clip("walk", {"bob": [(0, 0.0), (0.5, 0.1), (1, 0.0)]})
    wave = Clip("wave", {"arm": [(0, 0), (1, 90)]})
    mixer = Mixer([Layer("base", [Strip(walk, repeat=4)]),
                   Layer("top", [Strip(wave, start=1, blend_in=0.5)])])
    mixer.sample(1.25)                      # -> {"bob": ..., "arm": ...}

    # 3. Camera paths: orbit / fly / dolly_zoom / map_path (north-up).
    path = map_path([(0, 0), (0, 40), (30, 40)], height=(60, 25),
                    duration=6, easing="ease_in_out")
    pose = path.sample(3.0)                 # north (+Y) stays screen-up

    # 4. Constraints and a whole shot in one sample() call.
    shot = Shot(camera=path, clip=mixer,
                constraints=[LookAtConstraint((30, 40, 0))])
    frame = shot.sample(3.0)                # frame.camera, frame.values
    frames = shot.frames(fps=24)

    # 5. Graph-editor data: F-curves with Bezier handles + F-modifiers,
    #    Actions, full NLA blend modes / hold / meta strips.
    curve = FCurve("location", 2, [(0, 0), (12, 3), (24, 0)])
    curve.add_modifier(CyclesModifier("repeat_offset", "repeat_offset"))
    curve.evaluate(30)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence, Union

__all__ = [
    # easing
    "EASINGS", "ease", "get_easing", "easing_names", "steps",
    # interpolation helpers
    "clamp", "lerp", "lerp_angle",
    # keyframes / clips / mixing
    "Keyframe", "Track", "Clip", "Strip", "Layer", "Mixer", "MetaStrip",
    # graph-editor data: F-curves, handles, F-modifiers, actions
    "FCurve", "FCurvePoint", "Action", "PoseMarker",
    "FModifier", "CyclesModifier", "NoiseModifier", "LimitsModifier",
    "SteppedModifier", "GeneratorModifier", "EnvelopeModifier",
    "FNGModifier", "modifier_from_dict", "INTERPOLATIONS",
    "HANDLE_TYPES", "BLEND_MODES",
    # camera
    "CameraPose", "CameraPath", "OrbitPath", "FlyPath", "DollyZoomPath",
    "MapPath", "NorthUpMapPath", "PoseTrack",
    "orbit", "fly", "dolly_zoom", "map_path",
    # constraints / shot
    "LookAtConstraint", "FollowConstraint", "apply_constraints",
    "Shot", "ShotFrame",
    # breadth: keying sets / autokey / bake / dope sheet / motion paths /
    # pose tools / slotted actions (Blender 4.4 layered actions)
    "KEYING_SETS", "keying_set_channels", "AutoKeyer", "bake_action",
    "bake_frames", "sample_many", "iter_frames", "bake_to_clip",
    "bake_constraints", "bake_physics_cache",
    "clean_keyframes", "dope_sheet_summary", "next_keyframe",
    "previous_keyframe", "mirror_fcurve", "scale_fcurve_time",
    "motion_path", "onion_skin", "pose_breakdown", "push_pose",
    "relax_pose", "SlottedAction",
]

Number = Union[int, float]
Vec = tuple  # tuple[float, ...]
Value = Union[float, Vec]  # a keyframed scalar or fixed-length vector
EasingLike = Union[str, Callable[[float], float], None]


# --------------------------------------------------------------------------
# Small validation / math helpers
# --------------------------------------------------------------------------

def _finite(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{what} must be finite, got {value}")
    return value


def _vec(value, what, length=None):
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{what} must be a tuple/list of numbers")
    out = tuple(_finite(v, f"{what}[{i}]") for i, v in enumerate(value))
    if not out:
        raise ValueError(f"{what} must not be empty")
    if length is not None and len(out) != length:
        raise ValueError(f"{what} must have {length} components, got {len(out)}")
    return out


def _point3(value, what):
    """A 3D point; a 2D (x, y) point is accepted with z=0 (map-friendly)."""
    v = _vec(value, what)
    if len(v) == 2:
        return (v[0], v[1], 0.0)
    if len(v) != 3:
        raise ValueError(f"{what} must be (x, y) or (x, y, z), got {len(v)} values")
    return v


def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def lerp(a, b, t):
    """Linear interpolation of scalars or equal-length vectors."""
    if isinstance(a, tuple):
        return tuple(lerp(x, y, t) for x, y in zip(a, b))
    return a + (b - a) * t


def lerp_angle(a, b, t):
    """Interpolate degrees along the shortest arc (350 -> 10 passes 0)."""
    delta = (b - a + 180.0) % 360.0 - 180.0
    return a + delta * t


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _pair(value, what):
    """Accept a scalar (constant) or a (start, end) pair; return the pair."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        v = _vec(value, what, length=2)
        return v
    v = _finite(value, what)
    return (v, v)


# --------------------------------------------------------------------------
# Easing library.  Every easing maps t in [0, 1] to a progress value;
# back/elastic may overshoot outside [0, 1] on purpose.
# --------------------------------------------------------------------------

def _bounce_out(t):
    n, d = 7.5625, 2.75
    if t < 1 / d:
        return n * t * t
    if t < 2 / d:
        t -= 1.5 / d
        return n * t * t + 0.75
    if t < 2.5 / d:
        t -= 2.25 / d
        return n * t * t + 0.9375
    t -= 2.625 / d
    return n * t * t + 0.984375


def _elastic_out(t):
    if t in (0.0, 1.0):
        return t
    return 2 ** (-10 * t) * math.sin((t * 10 - 0.75) * (2 * math.pi / 3)) + 1


_BACK = 1.70158
EASINGS: dict[str, Callable[[float], float]] = {
    "linear": lambda t: t,
    "hold": lambda t: 0.0,               # stay, then jump at the next key
    "smoothstep": lambda t: t * t * (3 - 2 * t),
    "smootherstep": lambda t: t * t * t * (t * (t * 6 - 15) + 10),
    "ease_in": lambda t: t * t,
    "ease_out": lambda t: 1 - (1 - t) ** 2,
    "ease_in_out": lambda t: 2 * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 2 / 2,
    "ease_in_cubic": lambda t: t ** 3,
    "ease_out_cubic": lambda t: 1 - (1 - t) ** 3,
    "ease_in_out_cubic": lambda t: 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2,
    "ease_in_quart": lambda t: t ** 4,
    "ease_out_quart": lambda t: 1 - (1 - t) ** 4,
    "ease_in_out_quart": lambda t: 8 * t ** 4 if t < 0.5 else 1 - (-2 * t + 2) ** 4 / 2,
    "ease_in_sine": lambda t: 1 - math.cos(t * math.pi / 2),
    "ease_out_sine": lambda t: math.sin(t * math.pi / 2),
    "ease_in_out_sine": lambda t: -(math.cos(math.pi * t) - 1) / 2,
    "ease_in_expo": lambda t: 0.0 if t == 0 else 2 ** (10 * t - 10),
    "ease_out_expo": lambda t: 1.0 if t == 1 else 1 - 2 ** (-10 * t),
    "ease_in_circ": lambda t: 1 - math.sqrt(max(0.0, 1 - t * t)),
    "ease_out_circ": lambda t: math.sqrt(max(0.0, 1 - (t - 1) ** 2)),
    "back_in": lambda t: (_BACK + 1) * t ** 3 - _BACK * t * t,
    "back_out": lambda t: 1 + (_BACK + 1) * (t - 1) ** 3 + _BACK * (t - 1) ** 2,
    "back_in_out": lambda t: (
        ((2 * t) ** 2 * ((_BACK * 1.525 + 1) * 2 * t - _BACK * 1.525)) / 2
        if t < 0.5 else
        ((2 * t - 2) ** 2 * ((_BACK * 1.525 + 1) * (2 * t - 2) + _BACK * 1.525) + 2) / 2
    ),
    "bounce_out": _bounce_out,
    "bounce_in": lambda t: 1 - _bounce_out(1 - t),
    "elastic_out": _elastic_out,
    "elastic_in": lambda t: 1 - _elastic_out(1 - t),
}

_ALIASES = {
    "": "linear", "none": "linear", "constant": "hold", "step": "hold",
    "smooth": "smoothstep", "smoother": "smootherstep",
    "in": "ease_in", "out": "ease_out", "in_out": "ease_in_out",
    "quad_in": "ease_in", "quad_out": "ease_out", "quad_in_out": "ease_in_out",
    "cubic_in": "ease_in_cubic", "cubic_out": "ease_out_cubic",
    "sine_in": "ease_in_sine", "sine_out": "ease_out_sine",
    "bounce": "bounce_out", "elastic": "elastic_out", "back": "back_out",
}


def _norm_name(name):
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def steps(count):
    """Easing factory: jump in ``count`` equal steps (stop-motion feel)."""
    if isinstance(count, bool) or int(count) != count or count < 1:
        raise ValueError("steps(count) needs a positive integer count")
    count = int(count)
    return lambda t: 1.0 if t >= 1 else math.floor(clamp(t) * count) / count


def get_easing(easing: EasingLike) -> Callable[[float], float]:
    """Resolve a name (``"ease-in-out"``), alias (``"smooth"``), callable,
    or None (linear) to an easing function. Unknown names raise ValueError
    listing the valid names -- no silent fallback."""
    if easing is None:
        return EASINGS["linear"]
    if callable(easing):
        return easing
    name = _norm_name(easing)
    name = _ALIASES.get(name, name)
    try:
        return EASINGS[name]
    except KeyError:
        raise ValueError(
            f"unknown easing {easing!r}; valid: {', '.join(sorted(EASINGS))}"
        ) from None


def easing_names():
    return sorted(EASINGS)


def ease(easing: EasingLike, t: float) -> float:
    """Apply an easing to t (clamped to [0, 1] first)."""
    return get_easing(easing)(clamp(_finite(t, "t")))


# --------------------------------------------------------------------------
# Keyframes
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Keyframe:
    """One key. ``easing`` shapes the segment *starting* at this key
    (the last key's easing is unused)."""
    time: float
    value: Value
    easing: EasingLike = "linear"

    def __post_init__(self):
        object.__setattr__(self, "time", _finite(self.time, "keyframe time"))
        if isinstance(self.value, Sequence) and not isinstance(self.value, (str, bytes)):
            object.__setattr__(self, "value", _vec(self.value, "keyframe value"))
        else:
            object.__setattr__(self, "value", _finite(self.value, "keyframe value"))
        get_easing(self.easing)  # fail early on a typo'd easing name


_EXTRAPOLATIONS = ("clamp", "loop", "pingpong", "extend")


class Track:
    """A keyframed scalar or vector channel.

    ``keys`` items are ``(time, value)`` or ``(time, value, easing)``.
    Re-keying an existing time replaces that key. ``angle=True`` makes a
    scalar track interpolate degrees along the shortest arc.
    ``extrapolation`` outside the keyed range: ``"clamp"`` (default, hold
    the end values), ``"loop"``, ``"pingpong"``, or ``"extend"`` (continue
    the end segment's slope, easing ignored).
    """

    def __init__(self, name="track", keys=None, *, angle=False,
                 extrapolation="clamp"):
        if extrapolation not in _EXTRAPOLATIONS:
            raise ValueError(f"extrapolation must be one of {_EXTRAPOLATIONS}")
        self.name = str(name)
        self.angle = bool(angle)
        self.extrapolation = extrapolation
        self._keys: list[Keyframe] = []
        self._shape = None  # None = scalar, else vector length
        for key in keys or ():
            if isinstance(key, Keyframe):
                self.add(key.time, key.value, key.easing)
            else:
                self.add(*key)

    # -- building ------------------------------------------------------
    def add(self, time, value, easing="linear"):
        key = Keyframe(time, value, easing)
        shape = len(key.value) if isinstance(key.value, tuple) else None
        if self.angle and shape is not None:
            raise ValueError(f"angle track {self.name!r} needs scalar degree values")
        if self._keys and shape != self._shape:
            raise ValueError(
                f"track {self.name!r} mixes scalar/vector or vector lengths")
        self._shape = shape
        self._keys = [k for k in self._keys if k.time != key.time]
        self._keys.append(key)
        self._keys.sort(key=lambda k: k.time)
        return self  # fluent: Track("x").add(0, 0).add(1, 5)

    key = add  # alias, reads well in builder code

    @property
    def keys(self):
        return tuple(self._keys)

    @property
    def start(self):
        return self._keys[0].time if self._keys else 0.0

    @property
    def end(self):
        return self._keys[-1].time if self._keys else 0.0

    @property
    def duration(self):
        return self.end - self.start

    def __len__(self):
        return len(self._keys)

    def __repr__(self):
        return f"Track({self.name!r}, keys={len(self)}, {self.start}..{self.end}s)"

    # -- sampling ------------------------------------------------------
    def _interp(self, a: Keyframe, b: Keyframe, t: float):
        span = b.time - a.time
        u = 0.0 if span == 0 else clamp((t - a.time) / span)
        u = get_easing(a.easing)(u)
        if self.angle:
            return lerp_angle(a.value, b.value, u)
        return lerp(a.value, b.value, u)

    def sample(self, t):
        if not self._keys:
            raise ValueError(f"track {self.name!r} has no keyframes")
        t = _finite(t, "t")
        first, last = self._keys[0], self._keys[-1]
        if len(self._keys) == 1:
            return first.value
        if t < first.time or t > last.time:
            mode = self.extrapolation
            if mode == "clamp":
                return first.value if t < first.time else last.value
            if mode == "extend":
                a, b = (self._keys[0], self._keys[1]) if t < first.time \
                    else (self._keys[-2], self._keys[-1])
                u = (t - a.time) / (b.time - a.time)
                return lerp_angle(a.value, b.value, u) if self.angle \
                    else lerp(a.value, b.value, u)
            span = last.time - first.time
            phase = (t - first.time) % (span if mode == "loop" else 2 * span)
            if mode == "pingpong" and phase > span:
                phase = 2 * span - phase
            t = first.time + phase
            if t >= last.time:  # exact loop wrap lands on the first key
                return last.value if mode == "pingpong" else first.value
        for a, b in zip(self._keys, self._keys[1:]):
            if a.time <= t <= b.time:
                if t == b.time:
                    return b.value
                return self._interp(a, b, t)
        return last.value  # pragma: no cover - unreachable after clamping


class Clip:
    """A named bundle of tracks sampled together: ``clip.sample(t)`` ->
    ``{track_name: value}``. Build from a dict or fluently::

        Clip("wave", {"arm": [(0, 0), (1, 90, "ease_out")]})
        Clip("wave").key("arm", 0, 0).key("arm", 1, 90)
    """

    def __init__(self, name="clip", tracks=None, *, duration=None):
        self.name = str(name)
        self._tracks: dict[str, Track] = {}
        self._duration = None if duration is None else _finite(duration, "duration")
        if self._duration is not None and self._duration <= 0:
            raise ValueError("clip duration must be positive")
        if tracks:
            items = tracks.items() if isinstance(tracks, Mapping) else \
                ((tr.name, tr) for tr in tracks)
            for track_name, spec in items:
                self.add_track(spec if isinstance(spec, Track)
                               else Track(track_name, spec))

    def add_track(self, track: Track):
        if not isinstance(track, Track):
            raise TypeError("add_track expects a Track")
        self._tracks[track.name] = track
        return self

    def key(self, track_name, time, value, easing="linear", *, angle=False):
        track = self._tracks.get(track_name)
        if track is None:
            track = self._tracks[track_name] = Track(track_name, angle=angle)
        track.add(time, value, easing)
        return self

    @property
    def tracks(self):
        return dict(self._tracks)

    @property
    def duration(self):
        if self._duration is not None:
            return self._duration
        return max((tr.end for tr in self._tracks.values()), default=0.0)

    def sample(self, t, *, mode="clamp"):
        """Sample every track. ``mode``: clamp / loop / pingpong the clip
        time before sampling (tracks still apply their own extrapolation
        inside the clip range)."""
        t = _finite(t, "t")
        if mode not in ("clamp", "loop", "pingpong"):
            raise ValueError("mode must be 'clamp', 'loop' or 'pingpong'")
        dur = self.duration
        if dur > 0 and mode != "clamp":
            phase = t % (dur if mode == "loop" else 2 * dur)
            t = 2 * dur - phase if phase > dur else phase
        elif mode == "clamp":
            t = clamp(t, 0.0, dur) if dur > 0 else t
        return {name: tr.sample(t) for name, tr in self._tracks.items()}

    def __repr__(self):
        return f"Clip({self.name!r}, tracks={list(self._tracks)}, {self.duration}s)"


# --------------------------------------------------------------------------
# Graph-editor data: F-curves (Bezier handles, easing modes), F-modifiers,
# actions.  This is the *data* Blender's Graph Editor edits -- no GUI.
# X is in frames (Blender convention) unless you treat it as seconds;
# the math is unit-agnostic.
# --------------------------------------------------------------------------

INTERPOLATIONS = ("constant", "linear", "bezier", "sine", "quad", "cubic",
                  "quart", "quint", "expo", "circ", "back", "bounce",
                  "elastic")
HANDLE_TYPES = ("auto_clamped", "auto", "vector", "aligned", "free")
KEYFRAME_TYPES = ("keyframe", "breakdown", "extreme", "jitter", "moving_hold")
_EASING_DIRECTIONS = ("auto", "in", "out", "in_out")


@dataclass
class FCurvePoint:
    """One graph-editor key. ``interpolation``/``easing`` shape the segment
    *starting* at this point (Blender convention). Handles are (x, y) or
    None = computed from ``handle_*_type``. ``back`` is the overshoot for
    back easing; ``amplitude``/``period`` shape elastic."""
    frame: float
    value: float
    interpolation: str = "bezier"
    easing: str = "auto"
    handle_left_type: str = "auto_clamped"
    handle_right_type: str = "auto_clamped"
    handle_left: Optional[tuple] = None
    handle_right: Optional[tuple] = None
    back: float = 1.70158
    amplitude: float = 0.8
    period: float = 4.1
    keyframe_type: str = "keyframe"

    def __post_init__(self):
        self.frame = _finite(self.frame, "key frame")
        self.value = _finite(self.value, "key value")
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
        if self.easing not in _EASING_DIRECTIONS:
            raise ValueError(f"easing must be one of {_EASING_DIRECTIONS}")
        for side in ("left", "right"):
            if getattr(self, f"handle_{side}_type") not in HANDLE_TYPES:
                raise ValueError(f"handle type must be one of {HANDLE_TYPES}")
            h = getattr(self, f"handle_{side}")
            if h is not None:
                setattr(self, f"handle_{side}", _vec(h, f"handle_{side}", 2))
        if self.keyframe_type not in KEYFRAME_TYPES:
            raise ValueError(f"keyframe_type must be one of {KEYFRAME_TYPES}")
        self.back = _finite(self.back, "back")
        self.amplitude = _finite(self.amplitude, "amplitude")
        self.period = _finite(self.period, "period")

    @property
    def co(self):
        return (self.frame, self.value)

    def to_dict(self):
        d = {k: getattr(self, k) for k in
             ("frame", "value", "interpolation", "easing", "handle_left_type",
              "handle_right_type", "back", "amplitude", "period",
              "keyframe_type")}
        d["handle_left"] = list(self.handle_left) if self.handle_left else None
        d["handle_right"] = list(self.handle_right) if self.handle_right else None
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def _easing_fn(point: FCurvePoint):
    """Easing function for a non-Bezier interpolation family."""
    fam, direction = point.interpolation, point.easing
    if direction == "auto":
        direction = "out" if fam in ("bounce", "elastic") else "in_out"
    if fam == "back":
        s = point.back
        if direction == "in":
            return lambda t: (s + 1) * t ** 3 - s * t * t
        if direction == "out":
            return lambda t: 1 + (s + 1) * (t - 1) ** 3 + s * (t - 1) ** 2
        s2 = s * 1.525
        return lambda t: (((2 * t) ** 2 * ((s2 + 1) * 2 * t - s2)) / 2
                          if t < 0.5 else
                          ((2 * t - 2) ** 2 * ((s2 + 1) * (2 * t - 2) + s2)
                           + 2) / 2)
    if fam == "elastic":
        amp, period = max(point.amplitude, 1e-6), max(point.period, 1e-6)

        def elastic_out(t):
            if t in (0.0, 1.0):
                return t
            phase = period / (2 * math.pi) * math.asin(min(1.0, 1.0 / amp)) \
                if amp >= 1 else period / 4
            return amp * 2 ** (-10 * t) * math.sin(
                (t - phase) * 2 * math.pi / period) + 1
        if direction == "out":
            return elastic_out
        if direction == "in":
            return lambda t: 1 - elastic_out(1 - t)
        return lambda t: (elastic_out(2 * t) / 2 if t < 0.5
                          else 1 - elastic_out(2 - 2 * t) / 2)
    if fam == "bounce":
        name = {"in": "bounce_in", "out": "bounce_out",
                "in_out": None}[direction]
        if name:
            return EASINGS[name]
        return lambda t: ((1 - _bounce_out(1 - 2 * t)) / 2 if t < 0.5
                          else (1 + _bounce_out(2 * t - 1)) / 2)
    suffix = {"in": "_in", "out": "_out", "in_out": "_in_out"}[direction]
    names = {"sine": f"ease{suffix}_sine", "quad": f"ease{suffix}",
             "cubic": f"ease{suffix}_cubic", "quart": f"ease{suffix}_quart",
             "quint": None, "expo": f"ease{suffix}_expo",
             "circ": f"ease{suffix}_circ"}
    if fam == "quint":
        return {"in": lambda t: t ** 5,
                "out": lambda t: 1 - (1 - t) ** 5,
                "in_out": lambda t: 16 * t ** 5 if t < 0.5
                else 1 - (-2 * t + 2) ** 5 / 2}[direction]
    if names[fam] == "ease_in_out_expo" or names[fam] == "ease_in_out_circ":
        if fam == "expo":
            return lambda t: (0.0 if t == 0 else 2 ** (20 * t - 10) / 2
                              if t < 0.5 else
                              1.0 if t == 1 else (2 - 2 ** (-20 * t + 10)) / 2)
        return lambda t: ((1 - math.sqrt(max(0.0, 1 - (2 * t) ** 2))) / 2
                          if t < 0.5 else
                          (math.sqrt(max(0.0, 1 - (-2 * t + 2) ** 2)) + 1) / 2)
    return EASINGS[names[fam]]


class FModifier:
    """Base F-modifier (Blender graph-editor modifier stack entry).

    ``influence`` 0..1, optional restricted frame range with
    ``blend_in``/``blend_out`` fades, ``mute``. Subclasses implement
    ``_apply(x, raw)`` where ``raw(x)`` evaluates everything below this
    modifier in the stack (so Cycles/Stepped/Limits can remap x)."""
    type = "modifier"

    def __init__(self, *, mute=False, influence=1.0, frame_start=None,
                 frame_end=None, blend_in=0.0, blend_out=0.0):
        self.mute = bool(mute)
        self.influence = _finite(influence, "modifier influence")
        if not 0 <= self.influence <= 1:
            raise ValueError("modifier influence must be in [0, 1]")
        self.frame_start = None if frame_start is None else \
            _finite(frame_start, "frame_start")
        self.frame_end = None if frame_end is None else \
            _finite(frame_end, "frame_end")
        if self.frame_start is not None and self.frame_end is not None \
                and self.frame_start > self.frame_end:
            raise ValueError("modifier frame_start > frame_end")
        self.blend_in = _finite(blend_in, "blend_in")
        self.blend_out = _finite(blend_out, "blend_out")
        if self.blend_in < 0 or self.blend_out < 0:
            raise ValueError("modifier blends must be nonnegative")

    def _weight(self, x):
        w = self.influence
        if self.frame_start is not None:
            if x < self.frame_start:
                return 0.0
            if self.blend_in > 0:
                w *= ease("smoothstep", (x - self.frame_start) / self.blend_in)
        if self.frame_end is not None:
            if x > self.frame_end:
                return 0.0
            if self.blend_out > 0:
                w *= ease("smoothstep", (self.frame_end - x) / self.blend_out)
        return w

    def _apply(self, x, raw):  # pragma: no cover
        raise NotImplementedError

    def wrap(self, raw):
        if self.mute:
            return raw

        def evaluate(x):
            base = raw(x)
            w = self._weight(x)
            if w == 0.0:
                return base
            return base + (self._apply(x, raw) - base) * w
        return evaluate

    def _params(self):
        return {}

    def to_dict(self):
        return {"type": self.type, "mute": self.mute,
                "influence": self.influence, "frame_start": self.frame_start,
                "frame_end": self.frame_end, "blend_in": self.blend_in,
                "blend_out": self.blend_out, **self._params()}


_CYCLE_MODES = ("none", "repeat", "repeat_offset", "mirror")


class CyclesModifier(FModifier):
    """Repeat the curve before/after its keyed range. ``repeat_offset``
    keeps accumulating the cycle's value delta (walk cycles); ``mirror``
    ping-pongs. ``cycles_before``/``cycles_after`` 0 = forever."""
    type = "cycles"

    def __init__(self, mode_before="repeat", mode_after="repeat", *,
                 cycles_before=0, cycles_after=0, **kw):
        super().__init__(**kw)
        for m in (mode_before, mode_after):
            if m not in _CYCLE_MODES:
                raise ValueError(f"cycle mode must be one of {_CYCLE_MODES}")
        self.mode_before, self.mode_after = mode_before, mode_after
        self.cycles_before, self.cycles_after = int(cycles_before), int(cycles_after)

    def _apply(self, x, raw):
        # Range comes from the curve via attribute set in FCurve.evaluate;
        # fall back to probing is impossible, so FCurve binds _range.
        lo, hi = getattr(self, "_range", (None, None))
        if lo is None or hi <= lo or lo <= x <= hi:
            return raw(x)
        span = hi - lo
        if x > hi:
            mode, limit, n = self.mode_after, self.cycles_after, \
                int((x - lo) // span)
            phase = x - n * span
        else:
            mode, limit = self.mode_before, self.cycles_before
            n = -int((lo - x + span - 1e-12) // span)
            phase = x - n * span
        if mode == "none" or (limit and abs(n) > limit):
            return raw(hi if x > hi else lo)
        if mode == "mirror":
            if n % 2:
                phase = lo + hi - phase
            return raw(phase)
        value = raw(phase)
        if mode == "repeat_offset":
            value += n * (raw(hi) - raw(lo))
        return value

    def _params(self):
        return {"mode_before": self.mode_before, "mode_after": self.mode_after,
                "cycles_before": self.cycles_before,
                "cycles_after": self.cycles_after}


def _hash_noise(i, seed):
    h = (i * 374761393 + seed * 668265263) & 0xFFFFFFFF
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 32767.5 - 1.0  # -1..1


class NoiseModifier(FModifier):
    """Deterministic seeded value-noise (fbm) added to the curve.
    Same seed/scale/phase always gives the same wobble -- camera shake,
    idle motion. ``scale`` is noise frequency per frame unit."""
    type = "noise"

    def __init__(self, strength=1.0, scale=0.1, phase=0.0, depth=0, *,
                 seed=0, offset=0.0, **kw):
        super().__init__(**kw)
        self.strength = _finite(strength, "noise strength")
        self.scale = _finite(scale, "noise scale")
        self.phase = _finite(phase, "noise phase")
        self.depth = int(depth)
        if not 0 <= self.depth <= 8:
            raise ValueError("noise depth must be in [0, 8]")
        self.seed = int(seed)
        self.offset = _finite(offset, "noise offset")

    def noise(self, x):
        total, amp, freq = 0.0, 1.0, 1.0
        for octave in range(self.depth + 1):
            pos = (x + self.phase) * self.scale * freq
            i = math.floor(pos)
            f = pos - i
            u = f * f * (3 - 2 * f)
            total += amp * (_hash_noise(i, self.seed + octave) * (1 - u)
                            + _hash_noise(i + 1, self.seed + octave) * u)
            amp *= 0.5
            freq *= 2.0
        return total

    def _apply(self, x, raw):
        return raw(x) + self.offset + self.strength * self.noise(x)

    def _params(self):
        return {"strength": self.strength, "scale": self.scale,
                "phase": self.phase, "depth": self.depth,
                "seed": self.seed, "offset": self.offset}


class LimitsModifier(FModifier):
    """Clamp frame (x) and/or value (y) ranges; None = unbounded side."""
    type = "limits"

    def __init__(self, min_x=None, max_x=None, min_y=None, max_y=None, **kw):
        super().__init__(**kw)
        self.min_x, self.max_x, self.min_y, self.max_y = (
            None if v is None else _finite(v, "limit")
            for v in (min_x, max_x, min_y, max_y))

    def _apply(self, x, raw):
        cx = x
        if self.min_x is not None:
            cx = max(cx, self.min_x)
        if self.max_x is not None:
            cx = min(cx, self.max_x)
        v = raw(cx)
        if self.min_y is not None:
            v = max(v, self.min_y)
        if self.max_y is not None:
            v = min(v, self.max_y)
        return v

    def _params(self):
        return {"min_x": self.min_x, "max_x": self.max_x,
                "min_y": self.min_y, "max_y": self.max_y}


class SteppedModifier(FModifier):
    """Hold each value for ``step`` frames (stop-motion / stepped keys),
    optionally only between ``frame_start``/``frame_end`` of the modifier
    range. ``offset`` shifts the step grid."""
    type = "stepped"

    def __init__(self, step=2.0, offset=0.0, **kw):
        super().__init__(**kw)
        self.step = _finite(step, "step")
        if self.step <= 0:
            raise ValueError("step must be positive")
        self.offset = _finite(offset, "offset")

    def _apply(self, x, raw):
        stepped = math.floor((x - self.offset) / self.step) * self.step \
            + self.offset
        return raw(stepped)

    def _params(self):
        return {"step": self.step, "offset": self.offset}


class GeneratorModifier(FModifier):
    """Polynomial ``c0 + c1*x + c2*x^2 ...``; ``additive`` adds it to the
    curve instead of replacing it (Blender Generator)."""
    type = "generator"

    def __init__(self, coefficients=(0.0, 1.0), additive=False, **kw):
        super().__init__(**kw)
        self.coefficients = tuple(_finite(c, "coefficient")
                                  for c in coefficients)
        if not self.coefficients:
            raise ValueError("generator needs at least one coefficient")
        self.additive = bool(additive)

    def polynomial(self, x):
        return sum(c * x ** i for i, c in enumerate(self.coefficients))

    def _apply(self, x, raw):
        return (raw(x) + self.polynomial(x)) if self.additive \
            else self.polynomial(x)

    def _params(self):
        return {"coefficients": list(self.coefficients),
                "additive": self.additive}


class FNGModifier(FModifier):
    """Function generator: amplitude * f(frequency*x + phase),
    f in sin/cos/tan/sqrt/abs... ``additive`` like Generator."""
    type = "fng"

    def __init__(self, function="sin", amplitude=1.0, phase=0.0,
                 frequency=1.0, additive=True, **kw):
        super().__init__(**kw)
        self._funcs = {"sin": math.sin, "cos": math.cos, "tan": math.tan,
                       "sqrt": lambda v: math.sqrt(abs(v)),
                       "abs": abs, "square": lambda v: v * v}
        if function not in self._funcs:
            raise ValueError(f"function must be one of {sorted(self._funcs)}")
        self.function = function
        self.amplitude = _finite(amplitude, "amplitude")
        self.phase = _finite(phase, "phase")
        self.frequency = _finite(frequency, "frequency")
        self.additive = bool(additive)

    def _apply(self, x, raw):
        v = self.amplitude * self._funcs[self.function](
            self.frequency * x + self.phase)
        return raw(x) + v if self.additive else v

    def _params(self):
        return {"function": self.function, "amplitude": self.amplitude,
                "phase": self.phase, "frequency": self.frequency,
                "additive": self.additive}


class EnvelopeModifier(FModifier):
    """Scale deviation from ``reference`` so the default min/max range
    maps onto the envelope defined by control points
    ``[(frame, min, max), ...]`` (interpolated between points)."""
    type = "envelope"

    def __init__(self, reference=0.0, default_min=-1.0, default_max=1.0,
                 control_points=(), **kw):
        super().__init__(**kw)
        self.reference = _finite(reference, "reference")
        self.default_min = _finite(default_min, "default_min")
        self.default_max = _finite(default_max, "default_max")
        if not self.default_min < self.reference < self.default_max:
            raise ValueError("need default_min < reference < default_max")
        self.control_points = sorted(
            (_finite(f, "control frame"), _finite(lo, "control min"),
             _finite(hi, "control max")) for f, lo, hi in control_points)
        for _, lo, hi in self.control_points:
            if lo > hi:
                raise ValueError("envelope control min > max")

    def bounds(self, x):
        pts = self.control_points
        if not pts:
            return self.default_min, self.default_max
        if x <= pts[0][0]:
            return pts[0][1], pts[0][2]
        if x >= pts[-1][0]:
            return pts[-1][1], pts[-1][2]
        for (f0, lo0, hi0), (f1, lo1, hi1) in zip(pts, pts[1:]):
            if f0 <= x <= f1:
                u = 0.0 if f1 == f0 else (x - f0) / (f1 - f0)
                return lo0 + (lo1 - lo0) * u, hi0 + (hi1 - hi0) * u
        return self.default_min, self.default_max  # pragma: no cover

    def _apply(self, x, raw):
        v = raw(x)
        lo, hi = self.bounds(x)
        if v >= self.reference:
            return self.reference + (v - self.reference) * \
                (hi - self.reference) / (self.default_max - self.reference)
        return self.reference + (v - self.reference) * \
            (self.reference - lo) / (self.reference - self.default_min)

    def _params(self):
        return {"reference": self.reference,
                "default_min": self.default_min,
                "default_max": self.default_max,
                "control_points": [list(p) for p in self.control_points]}


_MODIFIER_TYPES = {c.type: c for c in (CyclesModifier, NoiseModifier,
                                       LimitsModifier, SteppedModifier,
                                       GeneratorModifier, FNGModifier,
                                       EnvelopeModifier)}


def modifier_from_dict(d):
    cls = _MODIFIER_TYPES.get(d.get("type"))
    if cls is None:
        raise ValueError(f"unknown F-modifier {d.get('type')!r}; "
                         f"have {', '.join(sorted(_MODIFIER_TYPES))}")
    return cls(**{k: v for k, v in d.items() if k != "type"})


class FCurve:
    """One graph-editor channel: ``FCurve("location", 2, [(0,0),(24,3)])``
    (data_path + array_index, Blender-style). Points are FCurvePoint or
    ``(frame, value)`` / ``(frame, value, interpolation)`` tuples.
    ``extrapolation``: 'constant' (default) or 'linear'.
    ``evaluate(frame)`` runs points -> F-modifier stack."""

    def __init__(self, data_path="value", array_index=0, points=None, *,
                 group="", extrapolation="constant", modifiers=(),
                 mute=False, lock=False):
        if extrapolation not in ("constant", "linear"):
            raise ValueError("extrapolation must be 'constant' or 'linear'")
        self.data_path = str(data_path)
        self.array_index = int(array_index)
        self.group = str(group)
        self.extrapolation = extrapolation
        self.mute = bool(mute)
        self.lock = False        # set after construction keys are in
        self._points: list[FCurvePoint] = []
        for p in points or ():
            self.insert(p)
        self.lock = bool(lock)
        self.modifiers = list(modifiers)
        for m in self.modifiers:
            if not isinstance(m, FModifier):
                raise TypeError("modifiers must be FModifier objects")

    # -- editing --------------------------------------------------------
    def _check_unlocked(self, what):
        if self.lock:
            raise ValueError(
                f"F-curve {self.data_path}[{self.array_index}] is locked; "
                f"unlock it before {what}")

    def set_mute(self, mute=True):
        self.mute = bool(mute)
        return self

    def set_lock(self, lock=True):
        self.lock = bool(lock)
        return self

    def insert(self, point, value=None, interpolation="bezier", **kw):
        """Insert/replace a key: insert(frame, value), insert((f, v)),
        or insert(FCurvePoint). Returns the point. Locked curves refuse."""
        self._check_unlocked("inserting keys")
        if isinstance(point, FCurvePoint):
            pt = point
        elif value is None and isinstance(point, Sequence):
            pt = FCurvePoint(point[0], point[1],
                             point[2] if len(point) > 2 else interpolation,
                             **kw)
        else:
            pt = FCurvePoint(point, value, interpolation, **kw)
        self._points = [p for p in self._points if p.frame != pt.frame]
        self._points.append(pt)
        self._points.sort(key=lambda p: p.frame)
        return pt

    keyframe_insert = insert

    def delete(self, frame):
        self._check_unlocked("deleting keys")
        before = len(self._points)
        self._points = [p for p in self._points if p.frame != frame]
        if len(self._points) == before:
            raise ValueError(f"no key at frame {frame}")
        return self

    def move_point(self, frame, dframe=0.0, dvalue=0.0):
        """Move a key (explicit handles move with it)."""
        self._check_unlocked("moving keys")
        pt = next((p for p in self._points if p.frame == frame), None)
        if pt is None:
            raise ValueError(f"no key at frame {frame}")
        pt.frame += _finite(dframe, "dframe")
        pt.value += _finite(dvalue, "dvalue")
        for side in ("handle_left", "handle_right"):
            h = getattr(pt, side)
            if h is not None:
                setattr(pt, side, (h[0] + dframe, h[1] + dvalue))
        self._points.sort(key=lambda p: p.frame)
        return pt

    def scale_values(self, factor, pivot=0.0):
        self._check_unlocked("scaling keys")
        for p in self._points:
            p.value = pivot + (p.value - pivot) * factor
        return self

    def smooth(self, factor=0.5):
        """Blend each interior key value toward its neighbours' average."""
        self._check_unlocked("smoothing keys")
        vals = [p.value for p in self._points]
        for i in range(1, len(vals) - 1):
            avg = (vals[i - 1] + vals[i + 1]) / 2
            self._points[i].value = vals[i] + (avg - vals[i]) * factor
        return self

    def decimate(self, tolerance=0.01):
        """Drop keys whose removal changes the sampled curve by at most
        ``tolerance`` (greedy, endpoints kept). Returns keys removed."""
        self._check_unlocked("decimating keys")
        removed = 0
        i = 1
        while i < len(self._points) - 1:
            candidate = self._points[i]
            frames = [candidate.frame + d * (self._points[i + 1].frame
                                              - self._points[i - 1].frame) / 8
                      for d in range(-4, 5)]
            before = [self.evaluate_raw(f) for f in frames]
            self._points.pop(i)
            after = [self.evaluate_raw(f) for f in frames]
            if max(abs(a - b) for a, b in zip(before, after)) <= tolerance:
                removed += 1
            else:
                self._points.insert(i, candidate)
                i += 1
        return removed

    @property
    def points(self):
        return tuple(self._points)

    keyframe_points = points

    def __len__(self):
        return len(self._points)

    @property
    def frame_range(self):
        if not self._points:
            return (0.0, 0.0)
        return (self._points[0].frame, self._points[-1].frame)

    def value_range(self, samples=200):
        lo, hi = self.frame_range
        vals = [self.evaluate(lo + (hi - lo) * i / max(samples - 1, 1))
                for i in range(samples)] or [0.0]
        return (min(vals), max(vals))

    def normalized(self, frame):
        """Value mapped into 0..1 over the curve's own range (graph-editor
        Normalize view), as data."""
        lo, hi = self.value_range()
        return 0.0 if hi == lo else (self.evaluate(frame) - lo) / (hi - lo)

    def add_modifier(self, modifier):
        if not isinstance(modifier, FModifier):
            raise TypeError("modifier must be an FModifier")
        self._check_unlocked("adding F-modifiers")
        self.modifiers.append(modifier)
        return modifier

    def move_modifier(self, index, delta):
        """Reorder the F-modifier stack: delta -1 = earlier (applied
        first), +1 = later. Stack order changes the result (Limits after
        Generator caps it; Generator after Limits replaces it).
        Returns the modifier's new index."""
        self._check_unlocked("reordering F-modifiers")
        if not -len(self.modifiers) <= index < len(self.modifiers):
            raise IndexError(f"no F-modifier at index {index}")
        idx = index % len(self.modifiers)
        new = min(max(idx + int(delta), 0), len(self.modifiers) - 1)
        self.modifiers.insert(new, self.modifiers.pop(idx))
        return new

    def remove_modifier(self, index):
        self._check_unlocked("removing F-modifiers")
        return self.modifiers.pop(index)

    # -- handles ----------------------------------------------------------
    def _handle(self, index, side):
        pt = self._points[index]
        explicit = pt.handle_left if side == "left" else pt.handle_right
        if explicit is not None:
            return explicit
        htype = pt.handle_left_type if side == "left" \
            else pt.handle_right_type
        neighbour = self._points[index - 1] if side == "left" and index > 0 \
            else self._points[index + 1] if side == "right" \
            and index < len(self._points) - 1 else None
        if neighbour is None:
            dx = 1.0 if side == "right" else -1.0
            return (pt.frame + dx, pt.value)
        span = neighbour.frame - pt.frame
        if htype == "vector":
            return (pt.frame + span / 2, pt.value
                    + (neighbour.value - pt.value) / 2)
        # auto / auto_clamped / aligned / free without explicit handle:
        # slope from both neighbours (Catmull-Rom style), handle at 1/3 span.
        prev_p = self._points[index - 1] if index > 0 else pt
        next_p = self._points[index + 1] \
            if index < len(self._points) - 1 else pt
        denom = next_p.frame - prev_p.frame
        slope = (next_p.value - prev_p.value) / denom if denom else 0.0
        hx = pt.frame + span / 3
        hy = pt.value + slope * span / 3
        if htype == "auto_clamped":
            lo_v, hi_v = sorted((pt.value, neighbour.value))
            hy = min(max(hy, lo_v), hi_v)
        return (hx, hy)

    def handles(self, index):
        """Resolved ((left_x,left_y),(right_x,right_y)) for a key."""
        return self._handle(index, "left"), self._handle(index, "right")

    # -- evaluation -------------------------------------------------------
    def evaluate_raw(self, x):
        """Points only, no F-modifiers."""
        if not self._points:
            raise ValueError(f"F-curve {self.data_path!r} has no keys")
        x = _finite(x, "frame")
        pts = self._points
        if len(pts) == 1:
            return pts[0].value
        if x <= pts[0].frame or x >= pts[-1].frame:
            if self.extrapolation == "linear" and x not in (
                    pts[0].frame, pts[-1].frame):
                a, b = (pts[0], pts[1]) if x < pts[0].frame \
                    else (pts[-2], pts[-1])
                slope = (b.value - a.value) / (b.frame - a.frame)
                anchor = pts[0] if x < pts[0].frame else pts[-1]
                return anchor.value + slope * (x - anchor.frame)
            return pts[0].value if x <= pts[0].frame else pts[-1].value
        i = next(i for i in range(len(pts) - 1)
                 if pts[i].frame <= x <= pts[i + 1].frame)
        a, b = pts[i], pts[i + 1]
        if x == a.frame:
            return a.value
        if x == b.frame:
            return b.value
        u = (x - a.frame) / (b.frame - a.frame)
        if a.interpolation == "constant":
            return a.value
        if a.interpolation == "linear":
            return a.value + (b.value - a.value) * u
        if a.interpolation == "bezier":
            p0, p3 = a.co, b.co
            p1 = self._handle(i, "right")
            p2 = self._handle(i + 1, "left")
            # Solve cubic Bezier x(t) = x (Newton + bisection bracket).
            lo_t, hi_t, t = 0.0, 1.0, u
            for _ in range(40):
                mt = 1 - t
                bx = (mt ** 3 * p0[0] + 3 * mt * mt * t * p1[0]
                      + 3 * mt * t * t * p2[0] + t ** 3 * p3[0])
                err = bx - x
                if abs(err) < 1e-10:
                    break
                if err > 0:
                    hi_t = t
                else:
                    lo_t = t
                deriv = (3 * mt * mt * (p1[0] - p0[0])
                         + 6 * mt * t * (p2[0] - p1[0])
                         + 3 * t * t * (p3[0] - p2[0]))
                step = t - err / deriv if deriv > 1e-12 else None
                t = step if step is not None and lo_t < step < hi_t \
                    else (lo_t + hi_t) / 2
            mt = 1 - t
            return (mt ** 3 * p0[1] + 3 * mt * mt * t * p1[1]
                    + 3 * mt * t * t * p2[1] + t ** 3 * p3[1])
        return a.value + (b.value - a.value) * _easing_fn(a)(u)

    def evaluate(self, x):
        if self.mute:
            return self.evaluate_raw(self.frame_range[0])
        fn = self.evaluate_raw
        for mod in self.modifiers:
            if isinstance(mod, CyclesModifier):
                mod._range = self.frame_range
            fn = mod.wrap(fn)
        return fn(_finite(x, "frame"))

    def derivative(self, x, eps=1e-4):
        return (self.evaluate(x + eps) - self.evaluate(x - eps)) / (2 * eps)

    def sample_range(self, start, end, step=1.0):
        if step <= 0:
            raise ValueError("step must be positive")
        out, x = [], float(start)
        while x <= end + 1e-9:
            out.append((x, self.evaluate(x)))
            x += step
        return out

    def to_track(self, name=None, samples=None):
        """Bake to a Track (keys at key frames, or ``samples`` evenly)."""
        lo, hi = self.frame_range
        frames = [p.frame for p in self._points] if samples is None else \
            [lo + (hi - lo) * i / (samples - 1) for i in range(samples)]
        return Track(name or f"{self.data_path}[{self.array_index}]",
                     [(f, self.evaluate(f)) for f in frames])

    @classmethod
    def from_track(cls, track, data_path=None, array_index=0):
        curve = cls(data_path or track.name, array_index)
        for k in track.keys:
            if isinstance(k.value, tuple):
                raise ValueError("from_track needs a scalar track")
            interp = {"linear": "linear", "hold": "constant"}.get(
                k.easing if isinstance(k.easing, str) else "", "bezier")
            curve.insert(k.time, k.value, interp)
        return curve

    def to_dict(self):
        return {"data_path": self.data_path, "array_index": self.array_index,
                "group": self.group, "extrapolation": self.extrapolation,
                "mute": self.mute, "lock": self.lock,
                "points": [p.to_dict() for p in self._points],
                "modifiers": [m.to_dict() for m in self.modifiers]}

    @classmethod
    def from_dict(cls, d):
        return cls(d["data_path"], d.get("array_index", 0),
                   [FCurvePoint.from_dict(p) for p in d.get("points", ())],
                   group=d.get("group", ""),
                   extrapolation=d.get("extrapolation", "constant"),
                   modifiers=[modifier_from_dict(m)
                              for m in d.get("modifiers", ())],
                   mute=d.get("mute", False), lock=d.get("lock", False))

    def __repr__(self):
        return (f"FCurve({self.data_path!r}[{self.array_index}], "
                f"keys={len(self)}, {self.frame_range})")


@dataclass
class PoseMarker:
    frame: float
    name: str = ""


class Action:
    """Named bundle of F-curves (Blender Action): channels addressed by
    (data_path, array_index), optional groups and pose markers.
    ``evaluate(frame)`` -> {(data_path, index): value};
    ``to_clip()`` bakes it into a Clip for NLA strips."""

    def __init__(self, name="action", fcurves=(), markers=()):
        self.name = str(name)
        self._curves = {}
        for c in fcurves:
            self.add_fcurve(c)
        self.markers = [m if isinstance(m, PoseMarker)
                        else PoseMarker(m[0], m[1] if len(m) > 1 else "")
                        for m in markers]

    def add_fcurve(self, curve, array_index=0, points=None, **kw):
        if not isinstance(curve, FCurve):
            curve = FCurve(curve, array_index, points, **kw)
        self._curves[(curve.data_path, curve.array_index)] = curve
        return curve

    def fcurve(self, data_path, array_index=0):
        try:
            return self._curves[(data_path, array_index)]
        except KeyError:
            raise ValueError(
                f"action {self.name!r} has no curve "
                f"{data_path}[{array_index}]") from None

    @property
    def fcurves(self):
        return list(self._curves.values())

    @property
    def groups(self):
        out = {}
        for c in self._curves.values():
            out.setdefault(c.group or "default", []).append(c)
        return out

    # -- action-editor data (channels / keys / groups / mute / lock) ----
    def channels(self):
        """Action-editor channel list: one dict per F-curve with its
        group, key frames, frame range and mute/lock state."""
        return [{"data_path": c.data_path, "array_index": c.array_index,
                 "group": c.group or "default", "keys": len(c),
                 "key_frames": [p.frame for p in c.points],
                 "frame_range": c.frame_range,
                 "mute": c.mute, "lock": c.lock}
                for c in self._curves.values()]

    def keyframe_insert(self, data_path, array_index, frame, value,
                        interpolation="bezier", **kw):
        """Insert a key, creating the channel if needed (Blender
        keyframe_insert). Locked channels refuse."""
        curve = self._curves.get((data_path, array_index))
        if curve is None:
            curve = self.add_fcurve(data_path, array_index)
        return curve.insert(frame, value, interpolation, **kw)

    def keyframe_delete(self, data_path, array_index, frame):
        return self.fcurve(data_path, array_index).delete(frame)

    def _selected_curves(self, channels):
        if channels is None:
            return list(self._curves.values())
        return [self.fcurve(path, index) for path, index in channels]

    def move_keyframes(self, dframe=0.0, dvalue=0.0, channels=None):
        """Move every key of the selected channels (default: all) in
        time/value. Atomic: a locked selected channel refuses the
        whole move before anything changes."""
        curves = self._selected_curves(channels)
        for c in curves:
            c._check_unlocked("moving keys")
        dframe = _finite(dframe, "dframe")
        dvalue = _finite(dvalue, "dvalue")
        for c in curves:
            # Direct point edit: move_point(frame) lookup would collide
            # when a moved key lands on a not-yet-moved key's frame.
            for p in c.points:
                p.frame += dframe
                p.value += dvalue
                for side in ("handle_left", "handle_right"):
                    h = getattr(p, side)
                    if h is not None:
                        setattr(p, side, (h[0] + dframe, h[1] + dvalue))
            c._points.sort(key=lambda p: p.frame)
        return self

    def scale_keyframes(self, time_factor=1.0, value_factor=1.0, *,
                        pivot_frame=0.0, pivot_value=0.0, channels=None):
        """Scale key times about ``pivot_frame`` and/or values about
        ``pivot_value`` (graph-editor Scale X / Scale Y). Atomic on
        locked channels, like move_keyframes."""
        time_factor = _finite(time_factor, "time_factor")
        if time_factor == 0:
            raise ValueError("time_factor must be nonzero")
        curves = self._selected_curves(channels)
        for c in curves:
            c._check_unlocked("scaling keys")
        for c in curves:
            for p in c.points:
                p.frame = pivot_frame + (p.frame - pivot_frame) * time_factor
                for side in ("handle_left", "handle_right"):
                    h = getattr(p, side)
                    if h is not None:
                        setattr(p, side, (pivot_frame
                                          + (h[0] - pivot_frame)
                                          * time_factor, h[1]))
            c._points.sort(key=lambda p: p.frame)
            if value_factor != 1.0:
                c.scale_values(value_factor, pivot_value)
        return self

    def set_channel_mute(self, data_path, array_index=0, mute=True):
        """Mute/unmute one channel: muted channels are absent from
        evaluate() (Blender channel mute), not frozen at a value."""
        return self.fcurve(data_path, array_index).set_mute(mute)

    def set_channel_lock(self, data_path, array_index=0, lock=True):
        return self.fcurve(data_path, array_index).set_lock(lock)

    def set_group(self, data_path, array_index, group):
        """Assign a channel to an action group (see ``groups``)."""
        curve = self.fcurve(data_path, array_index)
        curve._check_unlocked("regrouping channels")
        curve.group = str(group)
        return curve

    def to_strip(self, start=0.0, **kw):
        """This action as an NLA Strip (Blender: push action down to
        NLA). Extra kwargs go to Strip (blend_in, mode, repeat...)."""
        return Strip(self.to_clip(), start=start, **kw)

    @property
    def frame_range(self):
        ranges = [c.frame_range for c in self._curves.values() if len(c)]
        if not ranges:
            return (0.0, 0.0)
        return (min(r[0] for r in ranges), max(r[1] for r in ranges))

    @property
    def duration(self):
        lo, hi = self.frame_range
        return hi - lo

    def evaluate(self, frame):
        # Muted channels do not evaluate (absent, Blender-style).
        return {key: c.evaluate(frame)
                for key, c in self._curves.items() if len(c) and not c.mute}

    def to_clip(self, samples=None):
        clip = Clip(self.name, duration=self.duration or None)
        lo, _ = self.frame_range
        for c in self._curves.values():
            if not len(c):
                continue
            track = c.to_track(samples=samples)
            shifted = Track(track.name,
                            [(k.time - lo, k.value) for k in track.keys])
            clip.add_track(shifted)
        return clip

    @classmethod
    def from_clip(cls, clip):
        action = cls(clip.name)
        for name, track in clip.tracks.items():
            if track.keys and isinstance(track.keys[0].value, tuple):
                for i in range(len(track.keys[0].value)):
                    action.add_fcurve(FCurve(
                        name, i, [(k.time, k.value[i]) for k in track.keys]))
            else:
                action.add_fcurve(FCurve.from_track(track, name))
        return action

    def to_dict(self):
        return {"name": self.name,
                "fcurves": [c.to_dict() for c in self._curves.values()],
                "markers": [{"frame": m.frame, "name": m.name}
                            for m in self.markers]}

    @classmethod
    def from_dict(cls, d):
        return cls(d["name"],
                   [FCurve.from_dict(c) for c in d.get("fcurves", ())],
                   [PoseMarker(m["frame"], m.get("name", ""))
                    for m in d.get("markers", ())])

    def __repr__(self):
        return f"Action({self.name!r}, curves={len(self._curves)})"


# --------------------------------------------------------------------------
# NLA-like mixing: Strip (a clip placed in time) -> Layer -> Mixer
# --------------------------------------------------------------------------

BLEND_MODES = ("replace", "combine", "add", "subtract", "multiply",
               "darken", "lighten", "difference", "overlay", "screen",
               "soft_light", "linear_light", "dodge", "burn")
_STRIP_MODES = BLEND_MODES
_EXTRAPOLATION_MODES = ("nothing", "hold", "hold_forward")


def _blend_scalar(c, v, mode):
    if mode in ("add", "combine"):
        return c + v
    if mode == "subtract":
        return c - v
    if mode == "multiply":
        return c * v
    if mode == "darken":
        return min(c, v)
    if mode == "lighten":
        return max(c, v)
    if mode == "difference":
        return abs(c - v)
    if mode == "overlay":
        return 2 * c * v if c < 0.5 else 1 - 2 * (1 - c) * (1 - v)
    if mode == "screen":
        return 1 - (1 - c) * (1 - v)
    if mode == "soft_light":
        return ((1 - 2 * v) * c * c + 2 * v * c) if v < 0.5 else \
            (2 * c * (1 - v) + math.sqrt(max(c, 0.0)) * (2 * v - 1))
    if mode == "linear_light":
        return c + 2 * v - 1
    if mode == "dodge":
        return c if v >= 1 else c / max(1 - v, 1e-9)
    if mode == "burn":
        return c if v <= 0 else 1 - (1 - c) / max(v, 1e-9)
    return v  # replace


@dataclass
class Strip:
    """A clip placed on a layer, Blender-NLA style.

    Occupies ``start .. start + duration`` where duration defaults to
    ``(action_end-action_start) * repeat / speed``. ``blend_in``/``blend_out``
    are fade seconds at the strip's edges (smoothstep envelope). ``mode``
    (alias ``blend_mode``) is any of BLEND_MODES. ``reverse`` plays the clip
    backwards. ``action_start``/``action_end`` trim the clip.
    ``extrapolation`` outside the strip: 'nothing' (default), 'hold'
    (first/last value held both sides), 'hold_forward' (held after only).
    ``influence_curve``: FCurve/callable/number multiplying influence --
    animated strip influence. ``mute``/``lock`` as in Blender (lock blocks
    Layer.add of new strips only via layer lock; strip lock is data)."""
    clip: Clip
    start: float = 0.0
    duration: Optional[float] = None
    speed: float = 1.0
    repeat: float = 1.0
    weight: float = 1.0
    blend_in: float = 0.0
    blend_out: float = 0.0
    mode: str = "replace"
    reverse: bool = False
    action_start: float = 0.0
    action_end: Optional[float] = None
    extrapolation: str = "nothing"
    influence_curve: object = None
    mute: bool = False
    lock: bool = False
    name: str = ""

    def __post_init__(self):
        if isinstance(self.clip, Action):
            self.clip = self.clip.to_clip()
        if not isinstance(self.clip, Clip):
            raise TypeError("Strip clip must be a Clip or Action")
        for name in ("start", "speed", "repeat", "weight", "blend_in",
                     "blend_out", "action_start"):
            setattr(self, name, _finite(getattr(self, name), f"strip {name}"))
        if self.speed <= 0 or self.repeat <= 0:
            raise ValueError("strip speed and repeat must be positive")
        if self.blend_in < 0 or self.blend_out < 0:
            raise ValueError("strip blends must be nonnegative")
        self.mode = _norm_name(self.mode)
        if self.mode not in _STRIP_MODES:
            raise ValueError(f"strip mode must be one of {_STRIP_MODES}")
        if self.extrapolation not in _EXTRAPOLATION_MODES:
            raise ValueError(
                f"extrapolation must be one of {_EXTRAPOLATION_MODES}")
        if self.action_end is None:
            self.action_end = self.clip.duration
        self.action_end = _finite(self.action_end, "action_end")
        if self.action_end <= self.action_start:
            raise ValueError("action_end must be after action_start")
        if self.duration is not None:
            self.duration = _finite(self.duration, "strip duration")
            if self.duration <= 0:
                raise ValueError("strip duration must be positive")
        elif self.clip.duration <= 0:
            raise ValueError(f"clip {self.clip.name!r} has zero duration; "
                             "give the strip an explicit duration")
        self.name = self.name or self.clip.name

    @property
    def blend_mode(self):
        return self.mode

    @property
    def action_span(self):
        return self.action_end - self.action_start

    @property
    def occupied(self):
        if self.duration is not None:
            return self.duration
        return self.action_span * self.repeat / self.speed

    @property
    def end(self):
        return self.start + self.occupied

    def _animated_influence(self, t):
        curve = self.influence_curve
        if curve is None:
            return 1.0
        if isinstance(curve, FCurve):
            return curve.evaluate(t)
        if callable(curve):
            return _finite(curve(t), "influence_curve(t)")
        return _finite(curve, "influence_curve")

    def influence(self, t):
        """Weight * fade envelope * animated influence; extrapolation
        decides the value outside the strip."""
        if self.mute:
            return 0.0
        elapsed = t - self.start
        if elapsed < 0:
            held = self.weight if self.extrapolation == "hold" else 0.0
            return held * self._animated_influence(t)
        if elapsed > self.occupied:
            held = self.weight if self.extrapolation in (
                "hold", "hold_forward") else 0.0
            return held * self._animated_influence(t)
        env = 1.0
        if self.blend_in > 0:
            env = min(env, ease("smoothstep", elapsed / self.blend_in))
        if self.blend_out > 0:
            env = min(env, ease("smoothstep",
                                (self.occupied - elapsed) / self.blend_out))
        return self.weight * env * self._animated_influence(t)

    def local_time(self, t):
        """Clip time for timeline time t (trim, speed, repeat, reverse,
        extrapolation clamp)."""
        elapsed = clamp(t - self.start, 0.0, self.occupied)
        local = elapsed * self.speed
        span = self.action_span
        if span > 0:
            if local >= span * self.repeat:
                local = span
            elif self.repeat > 1:
                local = local % span
            local = clamp(local, 0.0, span)
        if self.reverse:
            local = span - local
        return self.action_start + local

    def sample_values(self, t):
        return self.clip.sample(self.local_time(t))


@dataclass
class MetaStrip:
    """Group of strips treated as one strip (Blender meta strip):
    inner strips keep their relative timing; the meta has its own
    start/scale/blend/mute and influence envelope."""
    strips: list = field(default_factory=list)
    start: float = 0.0
    scale: float = 1.0
    weight: float = 1.0
    blend_in: float = 0.0
    blend_out: float = 0.0
    mode: str = "replace"
    mute: bool = False
    name: str = "meta"

    def __post_init__(self):
        self.strips = list(self.strips)
        if not self.strips:
            raise ValueError("MetaStrip needs at least one strip")
        for s in self.strips:
            if not isinstance(s, (Strip, MetaStrip)):
                raise TypeError("meta strips must be Strip/MetaStrip")
        self.start = _finite(self.start, "meta start")
        self.scale = _finite(self.scale, "meta scale")
        if self.scale <= 0:
            raise ValueError("meta scale must be positive")
        self.weight = _finite(self.weight, "meta weight")
        self.mode = _norm_name(self.mode)
        if self.mode not in _STRIP_MODES:
            raise ValueError(f"meta mode must be one of {_STRIP_MODES}")
        self._origin = min(s.start for s in self.strips)
        self._span = max(s.end for s in self.strips) - self._origin

    @property
    def occupied(self):
        return self._span * self.scale

    @property
    def end(self):
        return self.start + self.occupied

    def influence(self, t):
        if self.mute:
            return 0.0
        elapsed = t - self.start
        if elapsed < 0 or elapsed > self.occupied:
            return 0.0
        env = 1.0
        if self.blend_in > 0:
            env = min(env, ease("smoothstep", elapsed / self.blend_in))
        if self.blend_out > 0:
            env = min(env, ease("smoothstep",
                                (self.occupied - elapsed) / self.blend_out))
        return self.weight * env

    def sample_values(self, t):
        inner_t = self._origin + (t - self.start) / self.scale
        result = {}
        for strip in self.strips:
            inf = strip.influence(inner_t)
            if inf == 0.0:
                continue
            for name, value in strip.sample_values(inner_t).items():
                result[name] = _combine(result.get(name), value, inf,
                                        strip.mode)
        return result


@dataclass
class Layer:
    """A stack row of strips (Blender NLA track). Layers apply
    bottom -> top in a Mixer. ``mute`` skips the layer; if any layer is
    ``solo``, only solo layers apply; ``lock`` blocks adding strips."""
    name: str = "layer"
    strips: list = field(default_factory=list)
    weight: float = 1.0
    mute: bool = False
    solo: bool = False
    lock: bool = False

    def __post_init__(self):
        self.weight = _finite(self.weight, "layer weight")
        self.strips = list(self.strips)
        for strip in self.strips:
            if not isinstance(strip, (Strip, MetaStrip)):
                raise TypeError("layer strips must be Strip/MetaStrip objects")

    def add(self, strip):
        if self.lock:
            raise ValueError(f"layer {self.name!r} is locked")
        if not isinstance(strip, (Strip, MetaStrip)):
            raise TypeError("layer strips must be Strip/MetaStrip objects")
        self.strips.append(strip)
        return self


def _combine(current, value, influence, mode):
    if current is None:
        # No lower layer / base value: replace takes the value as-is
        # (influence only blends against something below); add/multiply
        # start from their identity so fades still work.
        if mode == "replace":
            return value
        if mode in ("add", "combine", "subtract"):
            zero = tuple(0.0 for _ in value) if isinstance(value, tuple) else 0.0
            signed = tuple(-v for v in value) if mode == "subtract" \
                and isinstance(value, tuple) else \
                -value if mode == "subtract" else value
            return lerp(zero, signed, influence)
        one = tuple(1.0 for _ in value) if isinstance(value, tuple) else 1.0
        return lerp(one, value, influence)
    if isinstance(current, tuple) != isinstance(value, tuple) or (
            isinstance(current, tuple) and len(current) != len(value)):
        raise ValueError("cannot mix scalar and vector values for one channel")
    if mode == "replace":
        return lerp(current, value, influence)
    if mode in ("add", "combine"):
        if isinstance(current, tuple):
            return tuple(c + v * influence for c, v in zip(current, value))
        return current + value * influence
    blended = tuple(_blend_scalar(c, v, mode)
                    for c, v in zip(current, value)) \
        if isinstance(current, tuple) else _blend_scalar(current, value, mode)
    return lerp(current, blended, influence)


class Mixer:
    """NLA-style stack: ``Mixer([Layer(...), Layer(...)], base={...})``.
    ``base`` is the rest-pose dict lower layers blend against.
    ``sample(t)`` returns the merged ``{channel: value}`` dict.
    ``tweak`` layer (Blender tweak mode): when set, only that layer plus
    layers below it evaluate -- edit one strip in context."""

    def __init__(self, layers=None, *, base=None, tweak=None):
        self.layers = list(layers or ())
        for layer in self.layers:
            if not isinstance(layer, Layer):
                raise TypeError("Mixer layers must be Layer objects")
        self.base = dict(base or {})
        self.tweak = tweak

    def add_layer(self, layer: Layer):
        if not isinstance(layer, Layer):
            raise TypeError("Mixer layers must be Layer objects")
        self.layers.append(layer)
        return self

    @property
    def layer_names(self):
        """Layer order bottom -> top (evaluation order)."""
        return [layer.name for layer in self.layers]

    def move_layer(self, name, delta):
        """Reorder layers: delta -1 = down (evaluated earlier),
        +1 = up (evaluated later, wins replace blends). Returns the
        layer's new index."""
        idx = next((i for i, layer in enumerate(self.layers)
                    if layer.name == name), None)
        if idx is None:
            raise ValueError(f"no layer named {name!r}; "
                             f"have {self.layer_names}")
        new = min(max(idx + int(delta), 0), len(self.layers) - 1)
        self.layers.insert(new, self.layers.pop(idx))
        return new

    @property
    def duration(self):
        return max((s.end for layer in self.layers for s in layer.strips),
                   default=0.0)

    def sample(self, t):
        t = _finite(t, "t")
        result = dict(self.base)
        any_solo = any(layer.solo and not layer.mute for layer in self.layers)
        for layer in self.layers:  # bottom -> top
            if layer.mute or (any_solo and not layer.solo):
                if layer is self.tweak or layer.name == self.tweak:
                    break
                continue
            for strip in layer.strips:
                influence = strip.influence(t) * layer.weight
                if influence == 0.0:
                    continue
                for name, value in strip.sample_values(t).items():
                    result[name] = _combine(result.get(name), value,
                                            influence, strip.mode)
            if layer is self.tweak or (self.tweak is not None
                                       and layer.name == self.tweak):
                break
        return result

    def bake(self, fps=24, name="baked"):
        """Bake the whole stack to a Clip at ``fps`` (NLA bake action)."""
        if fps <= 0:
            raise ValueError("fps must be positive")
        clip = Clip(name, duration=self.duration or None)
        count = int(math.floor(self.duration * fps + 1e-9)) + 1
        for i in range(count):
            t = i / fps
            for channel, value in self.sample(t).items():
                clip.key(channel, t, value)
        return clip

    @classmethod
    def crossfade(cls, clip_a: Clip, clip_b: Clip, *, at: float,
                  duration: float, base=None):
        """Two clips on one layer, B fading in over A across
        ``at .. at + duration`` (A keeps playing underneath) -- a
        transition strip pair."""
        if duration <= 0:
            raise ValueError("crossfade duration must be positive")
        span = max(clip_a.duration, at + clip_b.duration)
        layer = Layer("crossfade", [
            Strip(clip_a, start=0.0, duration=span),
            Strip(clip_b, start=at, blend_in=duration),
        ])
        return cls([layer], base=base)


# --------------------------------------------------------------------------
# Camera pose and paths
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CameraPose:
    """Eye + target + vertical FOV (degrees) -- exactly what Ashen's
    ``Camera.look_at(eye, target, fov)`` takes. Use ``pose.to_camera_kwargs()``
    or unpack ``eye, target, fov = pose``."""
    eye: Vec
    target: Vec
    fov: float = 45.0

    def __post_init__(self):
        object.__setattr__(self, "eye", _point3(self.eye, "eye"))
        object.__setattr__(self, "target", _point3(self.target, "target"))
        object.__setattr__(self, "fov", _finite(self.fov, "fov"))
        if not 1 < self.fov < 175:
            raise ValueError("fov must be in (1, 175) degrees, as in Ashen Core")
        if _dist(self.eye, self.target) < 1e-9:
            raise ValueError("camera eye and target must differ")

    @property
    def distance(self):
        return _dist(self.eye, self.target)

    @property
    def direction(self):
        """Unit view direction (eye -> target)."""
        d = self.distance
        return tuple((t - e) / d for e, t in zip(self.eye, self.target))

    def __iter__(self):
        return iter((self.eye, self.target, self.fov))

    def to_camera_kwargs(self):
        return {"eye": self.eye, "target": self.target, "fov": self.fov}

    def to_dict(self):
        return {"eye": self.eye, "target": self.target, "fov": self.fov}

    def blend(self, other: "CameraPose", influence: float):
        """Lerp toward another pose (eye, target, and fov)."""
        u = _finite(influence, "influence")
        return CameraPose(lerp(self.eye, other.eye, u),
                          lerp(self.target, other.target, u),
                          lerp(self.fov, other.fov, u))


class CameraPath:
    """Base class: ``sample(t) -> CameraPose`` with t clamped to
    ``[0, duration]``; easing shapes progress through the whole path."""

    def __init__(self, duration, easing="linear"):
        self.duration = _finite(duration, "duration")
        if self.duration <= 0:
            raise ValueError("path duration must be positive")
        self.easing = easing
        get_easing(easing)

    def _u(self, t):
        return ease(self.easing, clamp(_finite(t, "t") / self.duration))

    def sample(self, t) -> CameraPose:  # pragma: no cover - overridden
        raise NotImplementedError

    def sample_many(self, count):
        """``count`` poses evenly spaced, endpoints included."""
        if int(count) != count or count < 1:
            raise ValueError("count must be a positive integer")
        if count == 1:
            return [self.sample(0.0)]
        return [self.sample(self.duration * i / (count - 1))
                for i in range(int(count))]

    def frames(self, fps=24):
        """Poses at ``fps`` from t=0, including the final pose when the
        duration lands on a frame."""
        fps = _finite(fps, "fps")
        if fps <= 0:
            raise ValueError("fps must be positive")
        count = int(math.floor(self.duration * fps + 1e-9)) + 1
        return [self.sample(i / fps) for i in range(count)]

    def sample_frames(self, fps=24):
        """Path sample frames: [(frame, t_seconds, CameraPose), ...]
        at ``fps`` from frame 0, final frame included when the
        duration lands on a frame boundary."""
        fps = _finite(fps, "fps")
        if fps <= 0:
            raise ValueError("fps must be positive")
        return [(i, i / fps, pose)
                for i, pose in enumerate(self.frames(fps))]

    def to_clip(self, name="camera", *, keys=25):
        """Bake this path into a Clip with eye/target/fov tracks, so it can
        be mixed in a Mixer like any other animation."""
        clip = Clip(name, duration=self.duration)
        for pose_t in [self.duration * i / (keys - 1) for i in range(keys)]:
            pose = self.sample(pose_t)
            clip.key("eye", pose_t, pose.eye)
            clip.key("target", pose_t, pose.target)
            clip.key("fov", pose_t, pose.fov)
        return clip


class OrbitPath(CameraPath):
    """Orbit a target. ``radius``/``azimuth``/``elevation``/``fov`` each
    take a number (constant) or ``(start, end)`` pair. Azimuth/elevation
    follow Ashen's ``Camera.orbit``: azimuth 0 is +X, increasing toward
    +Y; positive elevation is above the target looking down. Azimuth
    interpolates the short way round. ``target_end`` drifts the centre."""

    def __init__(self, target=(0, 0, 0), radius=10.0, azimuth=(0, 90),
                 elevation=20.0, *, duration=4.0, easing="ease_in_out",
                 fov=45.0, target_end=None):
        super().__init__(duration, easing)
        self.target = _point3(target, "target")
        self.target_end = self.target if target_end is None \
            else _point3(target_end, "target_end")
        self.radius = _pair(radius, "radius")
        self.azimuth = _pair(azimuth, "azimuth")
        self.elevation = _pair(elevation, "elevation")
        self.fov = _pair(fov, "fov")
        if min(self.radius) <= 0:
            raise ValueError("orbit radius must be positive")
        if not all(-90 <= e <= 90 for e in self.elevation):
            raise ValueError("orbit elevation must be in [-90, 90] degrees")

    def sample(self, t):
        u = self._u(t)
        radius = lerp(*self.radius, u)
        az = math.radians(lerp_angle(*self.azimuth, u))
        el = math.radians(lerp(*self.elevation, u))
        target = lerp(self.target, self.target_end, u)
        offset = (radius * math.cos(az) * math.cos(el),
                  radius * math.sin(az) * math.cos(el),
                  radius * math.sin(el))
        eye = tuple(target[i] + offset[i] for i in range(3))
        return CameraPose(eye, target, lerp(*self.fov, u))


def _catmull_rom(points, u):
    """Uniform Catmull-Rom through points at global u in [0, 1]
    (equal time per segment; endpoints duplicated)."""
    if len(points) == 1:
        return points[0]
    scaled = clamp(u) * (len(points) - 1)
    i = min(int(scaled), len(points) - 2)
    f = scaled - i
    p0 = points[i - 1] if i > 0 else points[0]
    p1, p2 = points[i], points[i + 1]
    p3 = points[i + 2] if i + 2 < len(points) else points[-1]
    out = []
    for a, b, c, d in zip(p0, p1, p2, p3):
        out.append(0.5 * ((2 * b) + (-a + c) * f
                          + (2 * a - 5 * b + 4 * c - d) * f * f
                          + (-a + 3 * b - 3 * c + d) * f ** 3))
    return tuple(out)


def _polyline(points, u):
    if len(points) == 1:
        return points[0]
    scaled = clamp(u) * (len(points) - 1)
    i = min(int(scaled), len(points) - 2)
    return lerp(points[i], points[i + 1], scaled - i)


def _path_point(points, u, smooth):
    return _catmull_rom(points, u) if smooth else _polyline(points, u)


class FlyPath(CameraPath):
    """Fly the eye through waypoints (Catmull-Rom when ``smooth``, else
    straight segments; equal time per segment either way).

    ``look_at``: None = look ahead along the path, a point = fixed target,
    a list of points = target waypoints travelled in sync, or a callable
    ``f(t) -> point``. ``look_ahead`` is how far ahead (fraction of the
    path, 0..1) the default gaze points.
    """

    def __init__(self, waypoints, look_at=None, *, duration=6.0,
                 easing="ease_in_out", fov=45.0, smooth=True,
                 look_ahead=0.08):
        super().__init__(duration, easing)
        self.waypoints = [_point3(p, f"waypoints[{i}]")
                          for i, p in enumerate(waypoints)]
        if not self.waypoints:
            raise ValueError("fly path needs at least one waypoint")
        self.smooth = bool(smooth)
        self.fov = _pair(fov, "fov")
        self.look_ahead = _finite(look_ahead, "look_ahead")
        if not 0 < self.look_ahead <= 1:
            raise ValueError("look_ahead must be in (0, 1]")
        self._look_points = None
        self._look_fixed = None
        self._look_fn = None
        if look_at is None:
            pass
        elif callable(look_at):
            self._look_fn = look_at
        elif isinstance(look_at, Sequence) and look_at and \
                isinstance(look_at[0], Sequence):
            self._look_points = [_point3(p, "look_at point") for p in look_at]
        else:
            self._look_fixed = _point3(look_at, "look_at")

    def _eye(self, u):
        return _path_point(self.waypoints, u, self.smooth)

    def sample(self, t):
        u = self._u(t)
        eye = self._eye(u)
        if self._look_fn is not None:
            target = _point3(self._look_fn(clamp(_finite(t, "t"),
                                                 0.0, self.duration)), "look_at(t)")
        elif self._look_points is not None:
            target = _path_point(self._look_points, u, self.smooth)
        elif self._look_fixed is not None:
            target = self._look_fixed
        else:
            ahead = self._eye(min(1.0, u + self.look_ahead))
            if _dist(eye, ahead) < 1e-9:  # at the end: keep last heading
                behind = self._eye(max(0.0, u - self.look_ahead))
                ahead = tuple(eye[i] + (eye[i] - behind[i]) for i in range(3))
            if _dist(eye, ahead) < 1e-9:  # single/static waypoint: face north
                ahead = (eye[0], eye[1] + 1.0, eye[2])
            target = ahead
        return CameraPose(eye, target, lerp(*self.fov, u))


class DollyZoomPath(CameraPath):
    """Dolly toward/away from a target while zooming the opposite way
    (Vertigo effect). By default the FOV is computed so the subject keeps
    exactly the same screen size: ``tan(fov/2) * distance`` stays constant.

    Give ``eye_start`` (direction + start distance come from it) or
    ``direction`` (target -> eye) with ``distance=(start, end)``.
    ``fov_start`` sets the opening FOV; or pass ``subject_height`` to
    derive it from the subject's size; or pass ``fov=(start, end)`` to
    drive the zoom manually instead of preserving framing.
    """

    def __init__(self, target=(0, 0, 0), *, eye_start=None,
                 direction=(-1, 0, 0.2), distance=(20.0, 6.0),
                 fov_start=35.0, fov=None, subject_height=None,
                 duration=4.0, easing="ease_in_out"):
        super().__init__(duration, easing)
        self.target = _point3(target, "target")
        if eye_start is not None:
            eye_start = _point3(eye_start, "eye_start")
            start_dist = _dist(eye_start, self.target)
            if start_dist < 1e-9:
                raise ValueError("eye_start must differ from target")
            unit = tuple((eye_start[i] - self.target[i]) / start_dist
                         for i in range(3))
            end_dist = _pair(distance, "distance")[1] \
                if isinstance(distance, Sequence) else _finite(distance, "distance")
            self.distance = (start_dist, end_dist)
            self.direction = unit
        else:
            d = _point3(direction, "direction")
            norm = _dist(d, (0, 0, 0))
            if norm < 1e-9:
                raise ValueError("direction must be nonzero")
            self.direction = tuple(v / norm for v in d)
            self.distance = _pair(distance, "distance")
        if min(self.distance) <= 0:
            raise ValueError("dolly distances must be positive")
        if subject_height is not None:
            subject_height = _finite(subject_height, "subject_height")
            if subject_height <= 0:
                raise ValueError("subject_height must be positive")
            fov_start = math.degrees(
                2 * math.atan((subject_height / 2) / self.distance[0]))
        self._manual_fov = _pair(fov, "fov") if fov is not None else None
        self.fov_start = _finite(fov_start, "fov_start")
        # Validate the whole zoom range up front, not mid-render.
        for dist in self.distance:
            CameraPose(self._eye_at(dist), self.target, self._fov_at(dist))

    def _eye_at(self, dist):
        return tuple(self.target[i] + self.direction[i] * dist for i in range(3))

    def _fov_at(self, dist):
        if self._manual_fov is not None:
            return self._manual_fov[0]
        keep = math.tan(math.radians(self.fov_start) / 2) * self.distance[0]
        return math.degrees(2 * math.atan(keep / dist))

    def sample(self, t):
        u = self._u(t)
        dist = lerp(*self.distance, u)
        fov = lerp(*self._manual_fov, u) if self._manual_fov is not None \
            else self._fov_at(dist)
        return CameraPose(self._eye_at(dist), self.target, fov)


class DollyPath(CameraPath):
    """Plain dolly: eye moves straight toward/away from a fixed
    target, FOV constant (unlike DollyZoomPath, which zooms to keep
    subject size). Give ``eye_start``+``eye_end``, or ``direction``
    (target -> eye) with ``distance=(start, end)`` in metres."""

    def __init__(self, target=(0, 0, 0), *, eye_start=None, eye_end=None,
                 direction=(0, -1, 0.25), distance=(12.0, 6.0),
                 duration=4.0, easing="ease_in_out", fov=45.0):
        super().__init__(duration, easing)
        self.target = _point3(target, "target")
        self.fov = _finite(fov, "fov")
        if eye_start is not None or eye_end is not None:
            if eye_start is None or eye_end is None:
                raise ValueError("dolly needs both eye_start and eye_end, "
                                 "or direction + distance=(start, end)")
            self.eye_start = _point3(eye_start, "eye_start")
            self.eye_end = _point3(eye_end, "eye_end")
            if _dist(self.eye_start, self.target) < 1e-9 or \
                    _dist(self.eye_end, self.target) < 1e-9:
                raise ValueError("dolly eye must differ from target")
        else:
            d = _point3(direction, "direction")
            norm = _dist(d, (0, 0, 0))
            if norm < 1e-9:
                raise ValueError("direction must be nonzero")
            unit = tuple(v / norm for v in d)
            start, end = _pair(distance, "distance")
            if min(start, end) <= 0:
                raise ValueError("dolly distances must be positive")
            self.eye_start = tuple(self.target[i] + unit[i] * start
                                   for i in range(3))
            self.eye_end = tuple(self.target[i] + unit[i] * end
                                 for i in range(3))
        CameraPose(self.eye_start, self.target, self.fov)  # validate fov

    def sample(self, t):
        u = self._u(t)
        return CameraPose(lerp(self.eye_start, self.eye_end, u),
                          self.target, self.fov)


class MapPath(CameraPath):
    """North-up map path: the camera travels above 2D/3D waypoints with
    north (+Y) always screen-up -- the eye is only ever displaced south
    (-Y) and up (+Z) from the target, never sideways, so the map never
    rotates. ``height`` is altitude above the target (number or
    ``(start, end)`` for a zoom). ``tilt_deg`` 0 = straight down (true
    map), larger = more oblique while keeping north up. One waypoint
    plus a height pair is a pure north-up zoom."""

    def __init__(self, waypoints, height=50.0, *, duration=6.0,
                 easing="ease_in_out", fov=45.0, tilt_deg=0.0, smooth=True):
        super().__init__(duration, easing)
        self.waypoints = [_point3(p, f"waypoints[{i}]")
                          for i, p in enumerate(waypoints)]
        if not self.waypoints:
            raise ValueError("map path needs at least one waypoint")
        self.height = _pair(height, "height")
        if min(self.height) <= 0:
            raise ValueError("map height must be positive")
        self.tilt_deg = _finite(tilt_deg, "tilt_deg")
        if not 0 <= self.tilt_deg < 90:
            raise ValueError("tilt_deg must be in [0, 90)")
        self.fov = _pair(fov, "fov")
        self.smooth = bool(smooth)

    def sample(self, t):
        u = self._u(t)
        target = _path_point(self.waypoints, u, self.smooth)
        height = lerp(*self.height, u)
        south = height * math.tan(math.radians(self.tilt_deg))
        eye = (target[0], target[1] - south, target[2] + height)
        return CameraPose(eye, target, lerp(*self.fov, u))


NorthUpMapPath = MapPath


class PoseTrack(CameraPath):
    """Keyframed camera poses: keys are ``(time, eye, target)``,
    ``(time, eye, target, fov)``, or ``(time, eye, target, fov, easing)``
    where easing shapes the segment starting at that key."""

    def __init__(self, keys, *, duration=None):
        parsed = []
        for key in keys:
            if len(key) == 3:
                time, eye, target, fov, easing = key[0], key[1], key[2], 45.0, "linear"
            elif len(key) == 4:
                time, eye, target, fov, easing = (*key, "linear")
            elif len(key) == 5:
                time, eye, target, fov, easing = key
            else:
                raise ValueError("pose keys are (time, eye, target[, fov[, easing]])")
            parsed.append((_finite(time, "pose key time"),
                           CameraPose(eye, target, fov), easing))
            get_easing(easing)
        if not parsed:
            raise ValueError("PoseTrack needs at least one key")
        parsed.sort(key=lambda item: item[0])
        self._keys = parsed
        span = parsed[-1][0] - parsed[0][0]
        super().__init__(duration if duration is not None else max(span, 1e-9),
                         "linear")

    def sample(self, t):
        t = clamp(_finite(t, "t"), self._keys[0][0], self._keys[-1][0]) \
            if len(self._keys) > 1 else self._keys[0][0]
        for (t0, pose0, easing), (t1, pose1, _) in \
                zip(self._keys, self._keys[1:]):
            if t0 <= t <= t1:
                u = 0.0 if t1 == t0 else ease(easing, (t - t0) / (t1 - t0))
                return pose0.blend(pose1, u)
        return self._keys[-1][1]


# Easy factory names (what an AI writing a shot reaches for first).
def orbit(*args, **kwargs):
    """``orbit(target, radius, azimuth=(0,90), elevation=20, duration=4)``"""
    return OrbitPath(*args, **kwargs)


def fly(*args, **kwargs):
    """``fly(waypoints, look_at=None, duration=6)``"""
    return FlyPath(*args, **kwargs)


def dolly_zoom(*args, **kwargs):
    """``dolly_zoom(target, distance=(20,6), fov_start=35, duration=4)``"""
    return DollyZoomPath(*args, **kwargs)


def dolly(*args, **kwargs):
    """``dolly(target, distance=(12,6), duration=4)`` -- plain dolly,
    constant fov (see DollyPath; dolly_zoom is the Vertigo version)."""
    return DollyPath(*args, **kwargs)


def map_path(*args, **kwargs):
    """``map_path(waypoints, height=(60,25), duration=6)`` -- north-up."""
    return MapPath(*args, **kwargs)


# --------------------------------------------------------------------------
# Constraints: look-at and follow
# --------------------------------------------------------------------------

def _resolve_point(value, t, what="target"):
    """A constraint target may be a point, ``f(t) -> point``, a Track of
    vectors, or a CameraPath (its sampled target)."""
    if isinstance(value, Track):
        return _point3(value.sample(t), what)
    if isinstance(value, CameraPath):
        return value.sample(t).target
    if callable(value):
        return _point3(value(t), what)
    return _point3(value, what)


def _check_influence(influence):
    influence = _finite(influence, "influence")
    if not 0 <= influence <= 1:
        raise ValueError("influence must be in [0, 1]")
    return influence


@dataclass
class LookAtConstraint:
    """Point the camera at a (possibly moving) target, keeping the eye
    where the path put it. ``offset`` shifts the aim point (e.g. aim at a
    head, ``offset=(0, 0, 1.6)``). ``influence`` 0..1 blends the aim."""
    target: object
    influence: float = 1.0
    offset: Vec = (0.0, 0.0, 0.0)

    def __post_init__(self):
        self.influence = _check_influence(self.influence)
        self.offset = _point3(self.offset, "offset")

    def apply(self, pose: CameraPose, t=0.0) -> CameraPose:
        aim = _resolve_point(self.target, t, "look-at target")
        aim = tuple(aim[i] + self.offset[i] for i in range(3))
        return CameraPose(pose.eye, lerp(pose.target, aim, self.influence),
                          pose.fov)


@dataclass
class FollowConstraint:
    """Keep the camera at ``offset`` from a (possibly moving) target:
    eye = target + offset, offset rotated about Z by ``heading_deg``
    (a number or ``f(t) -> degrees``) so a chase cam can swing round.
    With ``look_at=True`` (default) the camera also aims at the target
    (plus ``aim_offset``); otherwise the pose's target is kept/blended
    only by eye movement. ``influence`` 0..1 blends toward the follow
    pose, so a path can hand over to the follow smoothly."""

    target: object
    offset: Vec = (0.0, -6.0, 2.0)
    influence: float = 1.0
    look_at: bool = True
    aim_offset: Vec = (0.0, 0.0, 0.0)
    heading_deg: object = 0.0

    def __post_init__(self):
        self.influence = _check_influence(self.influence)
        self.offset = _point3(self.offset, "offset")
        self.aim_offset = _point3(self.aim_offset, "aim_offset")
        if _dist(self.offset, (0, 0, 0)) < 1e-9 and self.look_at:
            raise ValueError("follow offset must be nonzero when look_at=True")

    def apply(self, pose: CameraPose, t=0.0) -> CameraPose:
        centre = _resolve_point(self.target, t, "follow target")
        heading = self.heading_deg(t) if callable(self.heading_deg) \
            else self.heading_deg
        a = math.radians(_finite(heading, "heading_deg"))
        ox, oy, oz = self.offset
        rotated = (ox * math.cos(a) - oy * math.sin(a),
                   ox * math.sin(a) + oy * math.cos(a), oz)
        eye = tuple(centre[i] + rotated[i] for i in range(3))
        if self.look_at:
            aim = tuple(centre[i] + self.aim_offset[i] for i in range(3))
            goal = CameraPose(eye, aim, pose.fov)
        else:
            goal = CameraPose(eye, pose.target, pose.fov)
        return pose.blend(goal, self.influence)


def apply_constraints(pose: CameraPose, constraints, t=0.0) -> CameraPose:
    """Apply constraints in order; later ones see earlier results."""
    for constraint in constraints or ():
        if not hasattr(constraint, "apply"):
            raise TypeError("constraints need an apply(pose, t) method")
        pose = constraint.apply(pose, t)
    return pose


# --------------------------------------------------------------------------
# Shot: camera path + clip/mixer + constraints in one sample()
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ShotFrame:
    t: float
    camera: CameraPose
    values: dict

    @property
    def eye(self):
        return self.camera.eye

    @property
    def target(self):
        return self.camera.target

    @property
    def fov(self):
        return self.camera.fov

    def to_dict(self):
        return {"t": self.t, "camera": self.camera.to_dict(),
                "values": dict(self.values)}


class Shot:
    """One animated shot, sampled per frame::

        shot = Shot(camera=orbit(...), clip=mixer,
                    constraints=[FollowConstraint(hero_track)])
        for frame in shot.frames(fps=24):
            camera = Camera.look_at(*frame.camera)   # Ashen Core
            hero_z = frame.values["bob"]

    ``camera`` may be a CameraPath, a fixed CameraPose, or ``f(t) -> pose``.
    ``clip`` may be a Clip or a Mixer. Duration is inferred from the camera
    path / clip unless given.
    """

    def __init__(self, camera=None, clip=None, constraints=(), *,
                 duration=None):
        if camera is None and clip is None:
            raise ValueError("a Shot needs a camera and/or a clip")
        if clip is not None and not isinstance(clip, (Clip, Mixer)):
            raise TypeError("clip must be a Clip or Mixer")
        self.camera = camera
        self.clip = clip
        self.constraints = list(constraints or ())
        if duration is not None:
            duration = _finite(duration, "duration")
            if duration <= 0:
                raise ValueError("shot duration must be positive")
        else:
            candidates = [getattr(camera, "duration", None),
                          getattr(clip, "duration", None)]
            candidates = [c for c in candidates if c]
            if not candidates:
                raise ValueError("cannot infer shot duration; pass duration=")
            duration = max(candidates)
        self.duration = duration

    def sample(self, t) -> ShotFrame:
        t = clamp(_finite(t, "t"), 0.0, self.duration)
        if isinstance(self.camera, CameraPath):
            pose = self.camera.sample(t)
        elif isinstance(self.camera, CameraPose):
            pose = self.camera
        elif callable(self.camera):
            pose = self.camera(t)
            if not isinstance(pose, CameraPose):
                raise TypeError("camera callable must return a CameraPose")
        elif self.camera is None:
            pose = None
        else:
            raise TypeError("camera must be a CameraPath, CameraPose, or callable")
        if pose is not None and self.constraints:
            pose = apply_constraints(pose, self.constraints, t)
        values = self.clip.sample(t) if self.clip is not None else {}
        return ShotFrame(t, pose, values)

    def frames(self, fps=24):
        """All ShotFrames at ``fps`` (t=0 first; final frame included when
        the duration lands on a frame boundary)."""
        fps = _finite(fps, "fps")
        if fps <= 0:
            raise ValueError("fps must be positive")
        count = int(math.floor(self.duration * fps + 1e-9)) + 1
        return [self.sample(i / fps) for i in range(count)]


# --------------------------------------------------------------------------
# Breadth: keying sets, autokeying, baking, dope sheet, motion paths,
# pose tools, slotted (layered) actions.  Blender semantics, plain data.
# --------------------------------------------------------------------------

# Blender built-in keying sets: channel = (data_path, array_index).
KEYING_SETS = {
    "location": tuple(("location", i) for i in range(3)),
    "rotation": tuple(("rotation", i) for i in range(3)),
    "scale": tuple(("scale", i) for i in range(3)),
    "loc_rot": tuple(("location", i) for i in range(3))
               + tuple(("rotation", i) for i in range(3)),
    "loc_rot_scale": tuple((p, i) for p in ("location", "rotation", "scale")
                           for i in range(3)),
    "delta_location": tuple(("delta_location", i) for i in range(3)),
    "delta_rotation": tuple(("delta_rotation", i) for i in range(3)),
    "delta_scale": tuple(("delta_scale", i) for i in range(3)),
}


def keying_set_channels(name):
    """Channels of a built-in keying set, e.g. 'loc_rot_scale' -> 9 pairs."""
    key = _norm_name(name)
    if key not in KEYING_SETS:
        raise ValueError(f"unknown keying set {name!r}; have "
                         f"{', '.join(sorted(KEYING_SETS))}")
    return KEYING_SETS[key]


def _channel_value(values, data_path, index):
    """Read one channel from {path: scalar|vec} or {(path, index): scalar}."""
    if (data_path, index) in values:
        return _finite(values[(data_path, index)], f"{data_path}[{index}]")
    if data_path in values:
        v = values[data_path]
        if isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
            if index >= len(v):
                raise ValueError(f"{data_path} has {len(v)} components, "
                                 f"no index {index}")
            return _finite(v[index], f"{data_path}[{index}]")
        if index == 0:
            return _finite(v, data_path)
    raise ValueError(f"no value for channel {data_path}[{index}]")


class AutoKeyer:
    """Blender autokeying over an Action.

    ``record(frame, values)`` inserts keys for the keying-set channels
    present in ``values`` ({path: vec} or {(path, index): scalar}).
    Modes: 'replace' keys every set channel every call;
    'insert_available' only keys channels that already have an F-curve;
    ``only_insert_needed=True`` skips channels whose value equals the
    curve's current value at that frame (Blender's Only Insert Needed).
    Returns the list of (data_path, index) actually keyed.
    """

    def __init__(self, action=None, keying_set="loc_rot_scale", *,
                 mode="replace", only_insert_needed=False,
                 interpolation="bezier"):
        if mode not in ("replace", "insert_available"):
            raise ValueError("autokey mode must be 'replace' or "
                             "'insert_available'")
        if interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
        self.action = action if action is not None else Action("autokey")
        self.channels = keying_set_channels(keying_set)
        self.keying_set = _norm_name(keying_set)
        self.mode = mode
        self.only_insert_needed = bool(only_insert_needed)
        self.interpolation = interpolation

    def record(self, frame, values):
        frame = _finite(frame, "frame")
        keyed = []
        for data_path, index in self.channels:
            try:
                value = _channel_value(values, data_path, index)
            except ValueError:
                continue                      # channel not posed: skip
            existing = [c for c in self.action.fcurves
                        if c.data_path == data_path
                        and c.array_index == index]
            if self.mode == "insert_available" and not existing:
                continue
            if self.only_insert_needed and existing and len(existing[0]) \
                    and abs(existing[0].evaluate(frame) - value) <= 1e-9:
                continue
            curve = existing[0] if existing else \
                self.action.add_fcurve(data_path, index)
            curve.insert(frame, value, self.interpolation)
            keyed.append((data_path, index))
        return keyed


def _bake_sampler(source):
    if isinstance(source, Action):
        return source.evaluate
    if isinstance(source, (Clip, Mixer)):
        return source.sample
    if callable(source):
        return source
    raise TypeError("bake source must be Action/Clip/Mixer/callable")


def _bake_frame_list(start, end, step):
    start, end = _finite(start, "start"), _finite(end, "end")
    step = _finite(step, "step")
    if step <= 0 or end < start:
        raise ValueError("bake needs step > 0 and end >= start")
    frames, f = [], start
    while f <= end + 1e-9:
        frames.append(min(f, end))
        f += step
    if frames[-1] < end:
        frames.append(end)
    return frames


def iter_frames(source, start, end, step=1.0):
    """Lazy frames iterator: yields ``(frame, {channel: value})`` for
    Action / Clip / Mixer / callable(frame)->dict, one frame at a
    time (stream a bake/export without holding every frame)."""
    sample = _bake_sampler(source)
    for frame in _bake_frame_list(start, end, step):
        values = sample(frame)
        if not isinstance(values, Mapping):
            raise TypeError("bake source must return a dict of channels")
        yield frame, dict(values)


def bake_frames(source, start, end, step=1.0):
    """Bake to a frames list: ``[(frame, {channel: value}), ...]``
    (the export-ready form; end frame always included)."""
    return list(iter_frames(source, start, end, step))


def sample_many(source, times):
    """Sample many times at once: ``[ {channel: value}, ... ]`` in
    the order of ``times`` (Action / Clip / Mixer / callable)."""
    sample = _bake_sampler(source)
    out = []
    for t in times:
        values = sample(_finite(t, "time"))
        if not isinstance(values, Mapping):
            raise TypeError("bake source must return a dict of channels")
        out.append(dict(values))
    return out


def bake_action(source, start, end, step=1.0, name="baked"):
    """Bake Action / Clip / Mixer / callable(frame)->dict to a new Action
    with a linear key every ``step`` frames (Blender Bake Action).
    Dict keys may be (data_path, index) pairs or plain channel names
    (scalar, or vec -> one curve per component)."""
    out = Action(name)
    for frame, values in iter_frames(source, start, end, step):
        if not isinstance(values, Mapping):
            raise TypeError("bake source must return a dict of channels")
        for key, value in values.items():
            if isinstance(key, tuple):
                path, index = str(key[0]), int(key[1])
                _bake_key(out, path, index, frame, _finite(value, str(key)))
            elif isinstance(value, Sequence) \
                    and not isinstance(value, (str, bytes)):
                for i, component in enumerate(value):
                    _bake_key(out, str(key), i, frame,
                              _finite(component, f"{key}[{i}]"))
            else:
                _bake_key(out, str(key), 0, frame, _finite(value, str(key)))
    return out


def _bake_key(action, path, index, frame, value):
    for curve in action.fcurves:
        if curve.data_path == path and curve.array_index == index:
            curve.insert(frame, value, "linear")
            return
    action.add_fcurve(path, index).insert(frame, value, "linear")


def bake_to_clip(source, start, end, step=1.0, name="baked"):
    """Bake any bake source straight to a Clip (to_clip conversion of
    the baked Action; tracks named ``path[index]``, times from 0)."""
    return bake_action(source, start, end, step, name).to_clip()


def bake_constraints(stack, state, owner, frames, fps=24.0,
                     name=None):
    """Bake a constraint stack's result on ``owner`` to an Action
    (Blender Bake Action with Visual Keying): location/rotation/scale
    keys per frame, constraints resolved, so the baked action plays
    with no stack. ``stack`` is duck-typed: anything with
    ``bake(state, owner, frames, fps)`` or
    ``evaluate(state, owner, frame, fps)`` (constraints.ConstraintStack).
    ``state`` may be a dict or callable(frame)->state for animated
    targets. Input state is not mutated by ConstraintStack."""
    frames = [_finite(f, "frame") for f in frames]
    if not frames:
        raise ValueError("bake_constraints needs at least one frame")
    if callable(state):
        baked = {}
        for frame in frames:
            frame_state = state(frame)
            if hasattr(stack, "bake"):
                baked.update(stack.bake(frame_state, owner, [frame], fps))
            else:
                baked[frame] = stack.evaluate(
                    frame_state, owner, frame, fps)[owner]
    elif hasattr(stack, "bake"):
        baked = stack.bake(state, owner, frames, fps)
    else:
        baked = {frame: stack.evaluate(state, owner, frame, fps)[owner]
                 for frame in frames}
    out = Action(name or f"{owner}_baked")
    for frame in frames:
        entry = baked[frame]
        for channel in ("location", "rotation", "scale"):
            if channel in entry:
                for i, component in enumerate(entry[channel]):
                    _bake_key(out, channel, i, frame,
                              _finite(component, f"{channel}[{i}]"))
    return out


def bake_physics_cache(cache, name="physics_baked"):
    """Bake a physics cache to an Action: ``cache`` is a mapping
    frame->{channel: scalar|vec}, an iterable of (frame, dict), or a
    list of dicts (frame = index). Keys are linear, frames sorted;
    the result plays back with no simulation."""
    if isinstance(cache, Mapping):
        items = list(cache.items())
    else:
        items = []
        for i, item in enumerate(cache):
            if isinstance(item, Mapping):
                items.append((float(i), item))
            else:
                frame, values = item
                items.append((frame, values))
    if not items:
        raise ValueError("bake_physics_cache needs at least one frame")
    items = sorted((_finite(f, "cache frame"), v) for f, v in items)
    out = Action(name)
    for frame, values in items:
        if not isinstance(values, Mapping):
            raise TypeError("physics cache frames must be dicts of channels")
        for key, value in values.items():
            if isinstance(key, tuple):
                _bake_key(out, str(key[0]), int(key[1]), frame,
                          _finite(value, str(key)))
            elif isinstance(value, Sequence) \
                    and not isinstance(value, (str, bytes)):
                for i, component in enumerate(value):
                    _bake_key(out, str(key), i, frame,
                              _finite(component, f"{key}[{i}]"))
            else:
                _bake_key(out, str(key), 0, frame, _finite(value, str(key)))
    return out


def clean_keyframes(curve, threshold=1e-4):
    """Blender Clean Keyframes: drop interior keys whose value lies within
    ``threshold`` of the straight line between their neighbours (flat /
    redundant keys).  Mutates ``curve``; returns keys removed."""
    if not isinstance(curve, FCurve):
        raise TypeError("clean_keyframes needs an FCurve")
    threshold = _finite(threshold, "threshold")
    if threshold < 0:
        raise ValueError("threshold must be >= 0")
    removed, i = 0, 1
    while i < len(curve._points) - 1:
        a, p, b = curve._points[i - 1], curve._points[i], curve._points[i + 1]
        span = b.frame - a.frame
        expected = a.value if span == 0 else \
            a.value + (b.value - a.value) * (p.frame - a.frame) / span
        if abs(p.value - expected) <= threshold:
            curve._points.pop(i)
            removed += 1
        else:
            i += 1
    return removed


def dope_sheet_summary(action):
    """Dope-sheet Summary channel: {frame: {channels, keyframe_types}}
    plus per-channel key frames -- the data behind the summary row."""
    if not isinstance(action, Action):
        raise TypeError("dope_sheet_summary needs an Action")
    frames, channels = {}, {}
    for curve in action.fcurves:
        label = f"{curve.data_path}[{curve.array_index}]"
        channels[label] = [p.frame for p in curve.points]
        for point in curve.points:
            entry = frames.setdefault(point.frame,
                                      {"channels": [], "types": []})
            entry["channels"].append(label)
            if point.keyframe_type not in entry["types"]:
                entry["types"].append(point.keyframe_type)
    return {"frames": {f: frames[f] for f in sorted(frames)},
            "channels": channels,
            "frame_range": action.frame_range}


def _key_frames(source):
    if isinstance(source, FCurve):
        return sorted(p.frame for p in source.points)
    if isinstance(source, Action):
        return sorted(dope_sheet_summary(source)["frames"])
    raise TypeError("expected an FCurve or Action")


def next_keyframe(source, frame):
    """First key frame strictly after ``frame`` (Jump to Next Keyframe),
    or None."""
    frame = _finite(frame, "frame")
    return next((f for f in _key_frames(source) if f > frame), None)


def previous_keyframe(source, frame):
    """Last key frame strictly before ``frame``, or None."""
    frame = _finite(frame, "frame")
    before = [f for f in _key_frames(source) if f < frame]
    return before[-1] if before else None


def mirror_fcurve(curve, pivot=None):
    """Mirror keys in time about ``pivot`` (default: curve midpoint) --
    graph-editor Mirror.  Returns a new FCurve; handles mirror too."""
    if not isinstance(curve, FCurve):
        raise TypeError("mirror_fcurve needs an FCurve")
    lo, hi = curve.frame_range
    pivot = (lo + hi) / 2 if pivot is None else _finite(pivot, "pivot")
    out = FCurve(curve.data_path, curve.array_index, group=curve.group,
                 extrapolation=curve.extrapolation)
    for p in curve.points:
        out.insert(FCurvePoint(
            2 * pivot - p.frame, p.value, p.interpolation, easing=p.easing,
            handle_left_type=p.handle_right_type,
            handle_right_type=p.handle_left_type,
            handle_left=(2 * pivot - p.handle_right[0], p.handle_right[1])
                        if p.handle_right else None,
            handle_right=(2 * pivot - p.handle_left[0], p.handle_left[1])
                         if p.handle_left else None,
            back=p.back, amplitude=p.amplitude, period=p.period,
            keyframe_type=p.keyframe_type))
    return out


def scale_fcurve_time(curve, factor, pivot=0.0):
    """Scale key times about ``pivot`` (graph-editor Scale X): factor 2
    makes the animation twice as slow.  Returns a new FCurve."""
    if not isinstance(curve, FCurve):
        raise TypeError("scale_fcurve_time needs an FCurve")
    factor = _finite(factor, "factor")
    if factor == 0:
        raise ValueError("factor must be nonzero")
    pivot = _finite(pivot, "pivot")
    out = FCurve(curve.data_path, curve.array_index, group=curve.group,
                 extrapolation=curve.extrapolation)
    for p in curve.points:
        def move(handle):
            return (pivot + (handle[0] - pivot) * factor, handle[1]) \
                if handle else None
        out.insert(FCurvePoint(
            pivot + (p.frame - pivot) * factor, p.value, p.interpolation,
            easing=p.easing, handle_left_type=p.handle_left_type,
            handle_right_type=p.handle_right_type,
            handle_left=move(p.handle_left),
            handle_right=move(p.handle_right),
            back=p.back, amplitude=p.amplitude, period=p.period,
            keyframe_type=p.keyframe_type))
    return out


def motion_path(sample, frames):
    """Blender Motion Paths as data: sample ``sample(frame) -> (x,y,z)``
    at ``frames``; returns points, per-segment lengths/speeds (per frame),
    total length.  Speeds expose spacing/easing at a glance."""
    if not callable(sample):
        raise TypeError("motion_path sample must be callable(frame)->point")
    frames = [_finite(f, "frame") for f in frames]
    if len(frames) < 2:
        raise ValueError("motion_path needs at least two frames")
    points = [_point3(sample(f), "motion path point") for f in frames]
    segments, speeds = [], []
    for i in range(1, len(points)):
        length = _dist(points[i - 1], points[i])
        dt = frames[i] - frames[i - 1]
        segments.append(length)
        speeds.append(length / dt if dt else 0.0)
    return {"frames": frames, "points": points, "segment_lengths": segments,
            "speeds": speeds, "total_length": sum(segments)}


def onion_skin(sample, frame, before=2, after=2, step=1.0):
    """Ghosting / onion skin: ``{offset_frames: sample(frame+offset)}``
    for offsets -before*step .. +after*step (0 = current frame)."""
    if not callable(sample):
        raise TypeError("onion_skin sample must be callable")
    frame, step = _finite(frame, "frame"), _finite(step, "step")
    if step <= 0 or int(before) != before or int(after) != after \
            or before < 0 or after < 0:
        raise ValueError("before/after must be ints >= 0 and step > 0")
    return {i * step: sample(frame + i * step)
            for i in range(-int(before), int(after) + 1)}


def _pose_blend(a, b, factor, what):
    if not isinstance(a, Mapping) or not isinstance(b, Mapping):
        raise TypeError(f"{what} poses must be dicts of channel -> value")
    out = {}
    for key in set(a) | set(b):
        va, vb = a.get(key, b.get(key)), b.get(key, a.get(key))
        if isinstance(va, Sequence) and not isinstance(va, (str, bytes)):
            out[key] = lerp(_vec(va, str(key)), _vec(vb, str(key)), factor)
        else:
            out[key] = lerp(_finite(va, str(key)), _finite(vb, str(key)),
                            factor)
    return out


def pose_breakdown(previous, following, factor=0.5):
    """Pose Breakdowner: pose at ``factor`` between two key poses
    (0 = previous, 1 = following; >1 / <0 extrapolate)."""
    return _pose_blend(previous, following, _finite(factor, "factor"),
                       "breakdown")


def push_pose(current, reference, factor=1.0):
    """Push Pose: exaggerate ``current`` away from ``reference`` by
    ``factor`` (1 = unchanged, 2 = twice as far from reference)."""
    factor = _finite(factor, "factor")
    return _pose_blend(reference, current, factor, "push")


def relax_pose(current, rest, factor=0.5):
    """Relax Pose: move ``current`` toward ``rest`` by ``factor``."""
    factor = _finite(factor, "factor")
    if not 0.0 <= factor <= 1.0:
        raise ValueError("relax factor must be in [0, 1]")
    return _pose_blend(current, rest, factor, "relax")


class SlottedAction:
    """Blender 4.4+ slotted/layered action: named slots, each a channel
    bag (an Action); objects are assigned a slot and evaluate through it,
    so one action animates many objects with per-object channels.

        act = SlottedAction("walk")
        act.add_slot("Hero").add_fcurve("location", 2, [(0, 0), (24, 1)])
        act.assign("HeroObject", "Hero")
        act.evaluate("HeroObject", 12)   # {("location", 2): 0.5}
    """

    def __init__(self, name="action", slots=None):
        self.name = str(name)
        self._slots = {}
        self._assignments = {}
        for slot_name, action in (slots or {}).items():
            self.add_slot(slot_name, action)

    def add_slot(self, slot, action=None):
        slot = str(slot)
        if not slot:
            raise ValueError("slot name must be non-empty")
        if action is None:
            action = Action(slot)
        elif not isinstance(action, Action):
            raise TypeError("slot content must be an Action (channel bag)")
        self._slots[slot] = action
        return action

    @property
    def slots(self):
        return list(self._slots)

    def channelbag(self, slot):
        """The Action holding ``slot``'s F-curves."""
        try:
            return self._slots[slot]
        except KeyError:
            raise ValueError(f"no slot {slot!r}; slots: {self.slots}") \
                from None

    def assign(self, object_name, slot):
        self.channelbag(slot)                     # validate
        self._assignments[str(object_name)] = slot
        return self

    def slot_for(self, object_name):
        return self._assignments.get(str(object_name))

    def evaluate(self, object_name, frame):
        slot = self.slot_for(object_name)
        if slot is None:
            raise ValueError(f"{object_name!r} has no slot assigned in "
                             f"{self.name!r}")
        return self._slots[slot].evaluate(frame)

    def to_dict(self):
        return {"name": self.name,
                "slots": {s: a.to_dict() for s, a in self._slots.items()},
                "assignments": dict(self._assignments)}

    @classmethod
    def from_dict(cls, data):
        out = cls(data["name"],
                  {s: Action.from_dict(a)
                   for s, a in data.get("slots", {}).items()})
        for obj, slot in data.get("assignments", {}).items():
            out.assign(obj, slot)
        return out


# --------------------------------------------------------------------------
# Wave26: action library reuse, object transform animation, motion-path
# reports, retime / reverse playback.  Plain data, Blender semantics.
# --------------------------------------------------------------------------

def _copy_action(action):
    return Action.from_dict(action.to_dict())


def _copy_clip(clip, name=None):
    out = Clip(name or clip.name, duration=clip._duration)
    for track in clip.tracks.values():
        out.add_track(Track(track.name,
                            [(k.time, k.value, k.easing)
                             for k in track.keys],
                            angle=track.angle,
                            extrapolation=track.extrapolation))
    return out


class ActionLibrary:
    """Reusable library of named Actions/Clips (Blender Action Editor
    action list / fake-user actions): register once, instantiate an
    independent copy per object, or assign a library action to objects
    and evaluate through the assignment.  Copies are deep (via
    ``to_dict``/track rebuild), so keying one object's copy never
    mutates the library entry or another object's copy."""

    def __init__(self, actions=None):
        self._actions = {}
        self._assignments = {}
        for name, action in (actions or {}).items():
            self.register(action, name=name)

    def register(self, action, name=None, replace=False):
        if not isinstance(action, (Action, Clip)):
            raise TypeError("library entries must be Action or Clip, "
                            f"got {action!r}")
        name = str(name or action.name)
        if not name:
            raise ValueError("library action needs a non-empty name")
        if name in self._actions and not replace:
            raise ValueError(f"action {name!r} already in library; "
                             "pass replace=True to overwrite it")
        self._actions[name] = action
        return action

    @property
    def names(self):
        return list(self._actions)

    def __len__(self):
        return len(self._actions)

    def __contains__(self, name):
        return name in self._actions

    def get(self, name):
        """The stored entry itself (shared -- mutate with care; use
        :meth:`instantiate` for a per-object copy)."""
        try:
            return self._actions[name]
        except KeyError:
            raise ValueError(f"no action {name!r} in library; "
                             f"have {self.names}") from None

    def remove(self, name):
        self.get(name)                      # validate, with fix message
        del self._actions[name]
        self._assignments = {o: a for o, a in self._assignments.items()
                             if a != name}
        return self

    def instantiate(self, name, object_name=None):
        """Independent deep copy of a library entry, optionally named
        for / assigned to ``object_name``.  Reusing one walk cycle on
        ten characters = ten instantiations of one library entry."""
        entry = self.get(name)
        copy = _copy_action(entry) if isinstance(entry, Action) \
            else _copy_clip(entry)
        if object_name is not None:
            copy.name = f"{name}@{object_name}"
            self._assignments[str(object_name)] = name
        return copy

    def assign(self, object_name, name):
        self.get(name)                      # validate
        self._assignments[str(object_name)] = name
        return self

    def action_for(self, object_name):
        return self._assignments.get(str(object_name))

    def evaluate(self, object_name, frame):
        """Sample the action assigned to ``object_name`` at ``frame``
        (Action -> {(path, index): value}, Clip -> {track: value})."""
        name = self.action_for(object_name)
        if name is None:
            raise ValueError(f"{object_name!r} has no library action "
                             f"assigned; assign() one of {self.names}")
        entry = self._actions[name]
        return entry.evaluate(frame) if isinstance(entry, Action) \
            else entry.sample(frame)


class ObjectTransformAnimation:
    """Location / rotation / scale keyframes for one object (Blender
    object transform animation).  Times in seconds, rotation in
    degrees (shortest-arc per axis, so 350 -> 10 crosses 0, not 180),
    scale unitless.  Unkeyed channels hold their rest value:
    location (0,0,0), rotation (0,0,0), scale (1,1,1).

        anim = ObjectTransformAnimation("Hero")
        anim.key_location(0, (0, 0, 0)).key_location(2, (4, 0, 1))
        anim.key_rotation(0, (0, 0, 350)).key_rotation(2, (0, 0, 10))
        anim.sample(1.0)   # {'location': (2,0,.5), 'rotation': (0,0,0),
                           #  'scale': (1,1,1)}
        anim.bake_to_frames(fps=24)   # [(t, {...}), ...] export-ready
    """

    _REST = {"location": (0.0, 0.0, 0.0), "rotation": (0.0, 0.0, 0.0),
             "scale": (1.0, 1.0, 1.0)}

    def __init__(self, name="object"):
        self.name = str(name)
        self._location = None
        self._scale = None
        self._rotation = [None, None, None]   # one angle Track per axis

    def key_location(self, time, value, easing="linear"):
        if self._location is None:
            self._location = Track("location")
        self._location.add(time, _point3(value, "location"), easing)
        return self

    def key_scale(self, time, value, easing="linear"):
        if isinstance(value, (int, float)):
            value = (value, value, value)
        value = _point3(value, "scale")
        if any(v == 0 for v in value):
            raise ValueError("scale components must be non-zero "
                             "(a zero scale collapses the object)")
        if self._scale is None:
            self._scale = Track("scale")
        self._scale.add(time, value, easing)
        return self

    def key_rotation(self, time, value, easing="linear"):
        value = _point3(value, "rotation (degrees)")
        for axis in range(3):
            if self._rotation[axis] is None:
                self._rotation[axis] = Track(
                    f"rotation_{'xyz'[axis]}", angle=True)
            self._rotation[axis].add(time, value[axis], easing)
        return self

    # Blender-flavoured aliases.
    keyframe_location = key_location
    keyframe_rotation = key_rotation
    keyframe_scale = key_scale

    @property
    def tracks(self):
        out = {}
        if self._location is not None:
            out["location"] = self._location
        if any(t is not None for t in self._rotation):
            out["rotation"] = tuple(self._rotation)
        if self._scale is not None:
            out["scale"] = self._scale
        return out

    @property
    def duration(self):
        ends = [t.end for t in (self._location, self._scale,
                                *self._rotation) if t is not None]
        return max(ends, default=0.0)

    def sample(self, time):
        """Transform at ``time`` seconds: dict with location / rotation
        (degrees) / scale tuples.  Outside the keyed range each
        channel holds its end value (Track clamp)."""
        time = _finite(time, "time")
        return {
            "location": self._location.sample(time)
            if self._location is not None else self._REST["location"],
            "rotation": tuple(
                t.sample(time) if t is not None else 0.0
                for t in self._rotation),
            "scale": self._scale.sample(time)
            if self._scale is not None else self._REST["scale"],
        }

    def bake_to_frames(self, fps=24.0, start=0.0, end=None):
        """Bake to a frames list ``[(time, transform), ...]`` at
        ``fps`` from ``start`` to ``end`` (default: duration), end
        frame included -- the export/cache form of this animation."""
        fps = _finite(fps, "fps")
        if fps <= 0:
            raise ValueError("fps must be positive")
        start = _finite(start, "start")
        end = self.duration if end is None else _finite(end, "end")
        if end < start:
            raise ValueError("bake end must be >= start")
        count = int(math.floor((end - start) * fps + 1e-9))
        times = [start + i / fps for i in range(count + 1)]
        if times[-1] < end - 1e-9:
            times.append(end)
        return [(t, self.sample(t)) for t in times]

    def to_clip(self):
        """As a Clip (location/rotation/scale vector tracks; rotation
        sampled per axis so shortest-arc keys survive as values)."""
        clip = Clip(self.name, duration=self.duration or None)
        if self._location is not None:
            clip.add_track(Track("location",
                                 [(k.time, k.value, k.easing)
                                  for k in self._location.keys]))
        if any(t is not None for t in self._rotation):
            times = sorted({k.time for t in self._rotation if t
                            for k in t.keys})
            clip.add_track(Track(
                "rotation",
                [(t, self.sample(t)["rotation"]) for t in times]))
        if self._scale is not None:
            clip.add_track(Track("scale",
                                 [(k.time, k.value, k.easing)
                                  for k in self._scale.keys]))
        return clip


def _sample_points(sample, frames):
    if callable(sample):
        return [_point3(sample(f), "motion path point") for f in frames]
    points = [_point3(p, "motion path point") for p in sample]
    if len(points) != len(frames):
        raise ValueError(f"got {len(points)} points for "
                         f"{len(frames)} frames")
    return points


def trajectory_ribbon(sample, frames, width=0.2, lift=0.0):
    """Motion-path trajectory as a flat ribbon MeshData (the visible
    trail under an animated object): ``sample(frame) -> (x, y, z)``
    or a point list, at ``frames``.  Built with curves.RouteLine so
    it drops into the renderer like any route ribbon."""
    frames = [_finite(f, "frame") for f in frames]
    if len(frames) < 2:
        raise ValueError("trajectory_ribbon needs at least two frames")
    points = _sample_points(sample, frames)
    from . import curves as _curves     # lazy: no import cycle at load
    return _curves.RouteLine(tuple(points)).ribbon(width=width,
                                                   lift=lift)


def velocity_vectors(sample, frames, fps=1.0):
    """Per-frame velocity along a motion path (central differences,
    one-sided at the ends): ``[{frame, point, velocity, speed}]``
    with velocity in units/second (``fps`` converts frame steps)."""
    frames = [_finite(f, "frame") for f in frames]
    if len(frames) < 2:
        raise ValueError("velocity_vectors needs at least two frames")
    fps = _finite(fps, "fps")
    if fps <= 0:
        raise ValueError("fps must be positive")
    points = _sample_points(sample, frames)
    out = []
    for i, (frame, point) in enumerate(zip(frames, points)):
        lo = max(i - 1, 0)
        hi = min(i + 1, len(frames) - 1)
        dt = (frames[hi] - frames[lo]) / fps
        velocity = tuple((points[hi][a] - points[lo][a]) / dt
                         if dt else 0.0 for a in range(3))
        out.append({"frame": frame, "point": point,
                    "velocity": velocity,
                    "speed": math.sqrt(sum(v * v for v in velocity))})
    return out


def keyframe_markers(source):
    """Keyframe markers list: every keyed time of a Track / Clip /
    Action / FCurve / ObjectTransformAnimation as
    ``[{time, channels}]`` sorted by time (the dope-sheet marker row
    as data; Action pose markers are included, named)."""
    by_time = {}

    def mark(time, channel):
        by_time.setdefault(float(time), []).append(channel)

    if isinstance(source, Track):
        for k in source.keys:
            mark(k.time, source.name)
    elif isinstance(source, Clip):
        for name, track in source.tracks.items():
            for k in track.keys:
                mark(k.time, name)
    elif isinstance(source, FCurve):
        for p in source.points:
            mark(p.frame, f"{source.data_path}[{source.array_index}]")
    elif isinstance(source, Action):
        for curve in source.fcurves:
            for p in curve.points:
                mark(p.frame,
                     f"{curve.data_path}[{curve.array_index}]")
        for m in source.markers:
            mark(m.frame, f"marker:{m.name}" if m.name else "marker")
    elif isinstance(source, ObjectTransformAnimation):
        for channel, track in source.tracks.items():
            tracks = track if isinstance(track, tuple) else (track,)
            for t in tracks:
                if t is not None:
                    for k in t.keys:
                        mark(k.time, channel)
    else:
        raise TypeError("keyframe_markers needs Track/Clip/Action/"
                        f"FCurve/ObjectTransformAnimation, got {source!r}")
    return [{"time": t, "channels": sorted(set(by_time[t]))}
            for t in sorted(by_time)]


def path_length_report(sample, frames, fps=1.0):
    """Motion-path length report: total length, per-segment lengths,
    straight-line (chord) distance, tortuosity (length/chord, 1 =
    straight), bounds, and speed stats (units/second at ``fps``)."""
    frames = [_finite(f, "frame") for f in frames]
    if len(frames) < 2:
        raise ValueError("path_length_report needs at least two frames")
    fps = _finite(fps, "fps")
    if fps <= 0:
        raise ValueError("fps must be positive")
    points = _sample_points(sample, frames)
    segments = [_dist(points[i - 1], points[i])
                for i in range(1, len(points))]
    speeds = [s * fps / (frames[i] - frames[i - 1])
              if frames[i] != frames[i - 1] else 0.0
              for i, s in enumerate(segments, start=1)]
    total = sum(segments)
    chord = _dist(points[0], points[-1])
    return {
        "frames": frames, "points": points,
        "segment_lengths": segments, "total_length": total,
        "chord_length": chord,
        "tortuosity": total / chord if chord > 1e-12 else None,
        "bounds": (tuple(min(p[a] for p in points) for a in range(3)),
                   tuple(max(p[a] for p in points) for a in range(3))),
        "speeds": speeds,
        "min_speed": min(speeds), "max_speed": max(speeds),
        "mean_speed": total * fps / (frames[-1] - frames[0])
        if frames[-1] != frames[0] else 0.0,
    }


# Easing names whose time-reverse is another named easing.
_REVERSED_EASING = {}
for _name in ("sine", "quad", "cubic", "quart", "quint", "expo",
              "circ", "back", "elastic", "bounce"):
    _REVERSED_EASING[f"ease_in_{_name}"] = f"ease_out_{_name}"
    _REVERSED_EASING[f"ease_out_{_name}"] = f"ease_in_{_name}"
_REVERSED_EASING.update({"ease_in": "ease_out", "ease_out": "ease_in",
                         "linear": "linear", "hold": "hold",
                         "ease_in_out": "ease_in_out",
                         "back_in": "back_out", "back_out": "back_in",
                         "elastic_in": "elastic_out",
                         "elastic_out": "elastic_in",
                         "bounce_in": "bounce_out",
                         "bounce_out": "bounce_in",
                         "smoothstep": "smoothstep",
                         "smootherstep": "smootherstep"})


def _retime_track(track, factor, pivot):
    return Track(track.name,
                 [(pivot + (k.time - pivot) * factor, k.value, k.easing)
                  for k in track.keys],
                 angle=track.angle, extrapolation=track.extrapolation)


def retime_keyframes(source, factor, pivot=0.0):
    """Retime keyframes by ``factor`` about ``pivot`` (factor 2 =
    twice as slow, 0.5 = twice as fast; values untouched).  Returns a
    new Track / Clip / Action / FCurve / ObjectTransformAnimation;
    the source is not mutated.  ``factor`` must be positive -- use
    :func:`reverse_playback` to play backwards."""
    factor = _finite(factor, "factor")
    if factor <= 0:
        raise ValueError("retime factor must be > 0 (2 = half speed, "
                         "0.5 = double speed); reverse_playback() "
                         "plays backwards")
    pivot = _finite(pivot, "pivot")
    if isinstance(source, Track):
        return _retime_track(source, factor, pivot)
    if isinstance(source, Clip):
        out = Clip(source.name,
                   duration=(source._duration * factor
                             if source._duration is not None else None))
        for track in source.tracks.values():
            out.add_track(_retime_track(track, factor, pivot))
        return out
    if isinstance(source, FCurve):
        return scale_fcurve_time(source, factor, pivot)
    if isinstance(source, Action):
        out = _copy_action(source)
        out.scale_keyframes(time_factor=factor, pivot_frame=pivot)
        for m in out.markers:
            m.frame = pivot + (m.frame - pivot) * factor
        return out
    if isinstance(source, ObjectTransformAnimation):
        out = ObjectTransformAnimation(source.name)
        for track, key in ((source._location, out.key_location),
                           (source._scale, out.key_scale)):
            if track is not None:
                for k in track.keys:
                    key(pivot + (k.time - pivot) * factor,
                        k.value, k.easing)
        if any(t is not None for t in source._rotation):
            times = sorted({k.time for t in source._rotation if t
                            for k in t.keys})
            for t in times:
                out.key_rotation(pivot + (t - pivot) * factor,
                                 source.sample(t)["rotation"])
        return out
    raise TypeError("retime_keyframes needs Track/Clip/Action/FCurve/"
                    f"ObjectTransformAnimation, got {source!r}")


def _reverse_track(track):
    if not track.keys:
        return Track(track.name, angle=track.angle,
                     extrapolation=track.extrapolation)
    lo, hi = track.start, track.end
    keys = []
    for i, k in enumerate(reversed(track.keys)):
        # The segment now starting at this key is the reverse of the
        # segment that originally ended at it: carry that segment's
        # easing, time-flipped (ease_in <-> ease_out).
        original = track.keys[len(track.keys) - 1 - i]
        prev = track.keys[len(track.keys) - 2 - i] \
            if len(track.keys) - 2 - i >= 0 else None
        easing = prev.easing if prev is not None else original.easing
        if isinstance(easing, str):
            easing = _REVERSED_EASING.get(_norm_name(easing), easing)
        keys.append((lo + hi - k.time, k.value, easing))
    return Track(track.name, keys, angle=track.angle,
                 extrapolation=track.extrapolation)


def reverse_playback(source):
    """Reverse playback: new Track / Clip / Action /
    ObjectTransformAnimation that plays the source backwards over the
    same time range, so ``reversed.sample(t) == source.sample(lo+hi-t)``
    (exact for linear/hold and ease_in<->ease_out segments).  The
    source is not mutated."""
    if isinstance(source, Track):
        return _reverse_track(source)
    if isinstance(source, Clip):
        out = Clip(source.name, duration=source._duration)
        for track in source.tracks.values():
            out.add_track(_reverse_track(track))
        return out
    if isinstance(source, Action):
        lo, hi = source.frame_range
        out = _copy_action(source)
        out.scale_keyframes(time_factor=-1.0, pivot_frame=(lo + hi) / 2)
        for m in out.markers:
            m.frame = lo + hi - m.frame
        return out
    if isinstance(source, ObjectTransformAnimation):
        out = ObjectTransformAnimation(source.name)
        if source._location is not None:
            out._location = _reverse_track(source._location)
        if source._scale is not None:
            out._scale = _reverse_track(source._scale)
        out._rotation = [_reverse_track(t) if t is not None else None
                         for t in source._rotation]
        return out
    raise TypeError("reverse_playback needs Track/Clip/Action/"
                    f"ObjectTransformAnimation, got {source!r}")


def retime_strip(strip, speed):
    """Strip speed change (VSE retime): a copy of a timeline Strip at
    new ``speed``, duration rescaled so it consumes the same source
    frames (``duration * speed`` invariant, trim preserved).  Duck-
    typed over timeline.Strip via ``dataclasses.replace`` -- the
    original strip is untouched (strips are frozen)."""
    import dataclasses
    speed = _finite(speed, "speed")
    if speed <= 0:
        raise ValueError("strip speed must be > 0 (1 = normal, "
                         "0.5 = half, 2 = double)")
    if not hasattr(strip, "duration_frames") or \
            not hasattr(strip, "speed"):
        raise TypeError("retime_strip needs a timeline Strip, "
                        f"got {strip!r}")
    source_frames = strip.duration_frames * strip.speed
    duration = max(1, int(math.floor(source_frames / speed + 0.5)))
    return dataclasses.replace(strip, speed=speed,
                               duration_frames=duration)


__all__ += ["ActionLibrary", "ObjectTransformAnimation",
            "trajectory_ribbon", "velocity_vectors", "keyframe_markers",
            "path_length_report", "retime_keyframes",
            "reverse_playback", "retime_strip"]
