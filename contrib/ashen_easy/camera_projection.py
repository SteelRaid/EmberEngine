"""ashen_easy.camera_projection -- panoramic / stereo / shift cameras.

Blender-style camera types as real ray generation for AI agents: one spec,
vectorised rays out, and a render path through the existing pathtracer
(same estimator, so panoramic/stereo/shift images are real renders, not
post-processed perspective pictures).

    from contrib.ashen_easy.camera_projection import (
        CameraSpec, camera_rays, project, stereo_pair, render_camera,
        render_stereo)

    pano = CameraSpec(type="panoramic", panoramic_type="equirectangular")
    img = render_camera(scene, pano, 512, 256, spp=8,
                        eye=(0, -6, 2), target=(0, 0, 1))
    arch = CameraSpec(type="perspective", fov_deg=50, shift_y=0.18)
    left, right = stereo_pair(CameraSpec(), eye, target,
                              interocular=0.065, convergence="off_axis",
                              convergence_distance=6.0)
    sbs = render_stereo(scene, CameraSpec(), 320, 180, eye=eye,
                        target=target, mode="side_by_side")

Wave19 A02 -- DOF + lens shift + overscan *in the render* (one spec):

    cam = CameraSpec(fov_deg=32, shift_x=0.06, shift_y=0.12,
                     focus_distance=5.0, f_stop=1.4, blades=6,
                     overscan=0.08)
    full = render_camera(scene, cam, 1280, 720, spp=12,
                         eye=..., target=...)   # 1484x836 with border
    hero = crop_overscan(full, cam, 1280, 720)  # exact centre window

* DOF is thin-lens aperture sampling in ray generation, not a post
  blur: each sample's origin is jittered over the aperture (disc, or
  an N-blade polygon, optional anamorphic ``aperture_ratio``) and its
  direction aimed through the same point on the focus plane, so the
  focus plane is sharp by construction and near/far highlights form
  real aperture-shaped bokeh.  Aperture diameter = focal_length/f_stop
  (focal derived from ``fov_deg`` + ``sensor_height_mm`` unless
  ``focal_length_mm`` is set); ``aperture_diameter_m`` overrides it
  directly (Blender aperture-size mode).  ``focus_distance=None``
  (default) is the old pinhole camera, bit-identical rays.
  ``camera_effects.depth_of_field`` remains the depth-map post route.
* Overscan renders a border of ``overscan`` (fraction of frame, per
  side) around the requested window at *identical pixel angular
  size*: FOV widens and shift rescales so every centre-window pixel
  casts the same ray as the non-overscan render (same seed => the
  crop reproduces it).  ``overscan_window()`` reports the padded
  size / crop box / adjusted spec; ``crop_overscan()`` cuts the
  window back out.  Panoramic cameras reject overscan (already 360).
* Lens shift composes with both: shift is a frustum offset, applied
  before overscan rescaling, so a shifted+overscanned crop still
  equals the shifted plain render.

Conventions (Z-up, like the rest of ashen_easy):
* ``fov_deg`` is the *vertical* FOV for perspective; for fisheye types it
  is the full circular FOV across the inscribed image circle.
* ``shift_x`` / ``shift_y`` are lens shift in fractions of image
  width / height.  Positive shift moves the *view* that way (see more to
  the right / above); scene content moves the opposite way in frame.
  The camera itself does not move or rotate -- that is the point of
  shift for architecture (verticals stay parallel).
* ``ortho_scale`` is the visible width in metres (Blender semantics);
  height follows from aspect.  Orthographic rays are parallel and their
  origins tile the sensor rectangle.
* Equirectangular: u=-1 and u=+1 are the same seam direction (directly
  behind), centre column looks at ``target``, top row is +up pole.
  Render 2:1 for square texels.
* Fisheye equidistant: theta = rho * fov/2.  Equisolid-angle:
  theta = 2*asin(rho*sin(fov/4)) (equal-area).  Mirror ball:
  theta = 2*asin(rho), a full 360-degree capture in one circle.
  Pixels outside the inscribed circle are invalid (rendered black).
* Stereo ``off_axis`` keeps the two axes parallel and shifts each
  frustum so the convergence point lands centre-frame in both eyes
  (no toe-in keystone); ``toe_in`` rotates both eyes at the convergence
  point; ``parallel`` is plain offset eyes (VR panoramic style -- for
  panoramic types off_axis degrades to parallel, as in real VR rigs,
  because a frustum shift would just rotate the sphere).

``project()`` is the exact inverse of ``camera_rays()`` for every type,
which is what the tests round-trip and what disparity is measured with.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np

__all__ = [
    "CameraProjectionError", "CameraSpec", "EyeView", "camera_rays",
    "project", "stereo_pair", "disparity_px", "combine_stereo",
    "render_camera", "render_stereo", "describe",
    "aperture_diameter", "aperture_sample", "overscan_window",
    "crop_overscan", "SENSOR_PRESETS", "sensor_size", "fov_from_lens",
    "focal_from_fov",
]

_TYPES = {"perspective": "perspective", "persp": "perspective",
          "orthographic": "orthographic", "ortho": "orthographic",
          "panoramic": "panoramic", "pano": "panoramic"}
_PANO = {"equirectangular": "equirectangular", "equirect": "equirectangular",
         "360": "equirectangular",
         "fisheye_equidistant": "fisheye_equidistant",
         "fisheye": "fisheye_equidistant",
         "equidistant": "fisheye_equidistant",
         "fisheye_equisolid": "fisheye_equisolid",
         "equisolid": "fisheye_equisolid",
         "mirrorball": "mirrorball", "mirror_ball": "mirrorball"}


class CameraProjectionError(ValueError):
    """A mistake with the fix written into the message."""


def _num(name, v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not math.isfinite(float(v)) or not lo <= float(v) <= hi:
        raise CameraProjectionError(
            f"{name} must be a finite number in [{lo}, {hi}], got {v!r}")
    return float(v)


def _vec3(v, name):
    try:
        a = np.asarray(v, dtype=np.float64)
    except (TypeError, ValueError):
        a = np.zeros(0)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise CameraProjectionError(
            f"{name} must be an (x, y, z) triple, got {v!r}")
    return a


def _basis(eye, target, up):
    eye, target, up = _vec3(eye, "eye"), _vec3(target, "target"), \
        _vec3(up, "up")
    fwd = target - eye
    n = np.linalg.norm(fwd)
    if n == 0:
        raise CameraProjectionError(
            "eye and target are the same point; fix: eye=(0,-6,2), "
            "target=(0,0,1)")
    fwd /= n
    right = np.cross(fwd, up)
    rn = np.linalg.norm(right)
    if rn < 1e-9:
        raise CameraProjectionError(
            "up is parallel to the view direction; pick another up, "
            "e.g. up=(0,1,0) when looking straight down -Z... up=(0,0,1) "
            "is the default")
    right /= rn
    return eye, fwd, right, np.cross(right, fwd)


# ------------------------------------------------------------- lens / sensor
SENSOR_PRESETS = {  # name -> (width_mm, height_mm), Blender sensor presets
    "full_frame": (36.0, 24.0), "aps_c": (23.6, 15.7),
    "micro_four_thirds": (17.3, 13.0), "super35": (24.9, 18.7),
    "imax": (70.0, 48.5),
}
_SENSOR_ALIASES = {"fullframe": "full_frame", "35mm": "full_frame",
                   "apsc": "aps_c", "mft": "micro_four_thirds",
                   "m43": "micro_four_thirds"}


def sensor_size(sensor="full_frame"):
    """Sensor (width_mm, height_mm) from a preset name or (w, h) pair."""
    if isinstance(sensor, (list, tuple)):
        if len(sensor) != 2:
            raise CameraProjectionError(
                f"sensor pair must be (width_mm, height_mm), got {sensor!r}")
        return (_num("sensor width_mm", sensor[0], 1.0, 300.0),
                _num("sensor height_mm", sensor[1], 1.0, 200.0))
    key = str(sensor).strip().lower().replace("-", "_").replace(" ", "_")
    key = _SENSOR_ALIASES.get(key, key)
    if key not in SENSOR_PRESETS:
        raise CameraProjectionError(
            f"unknown sensor {sensor!r}; valid: "
            f"{', '.join(sorted(SENSOR_PRESETS))} or (width_mm, height_mm)")
    return SENSOR_PRESETS[key]


def _sensor_dim(sensor, axis):
    if isinstance(sensor, (int, float)) and not isinstance(sensor, bool):
        w = h = _num("sensor_height_mm", sensor, 1.0, 200.0)
    else:
        w, h = sensor_size(sensor)
    dim = {"vertical": h, "horizontal": w,
           "diagonal": math.hypot(w, h)}.get(str(axis).lower())
    if dim is None:
        raise CameraProjectionError(
            f"axis must be vertical/horizontal/diagonal, got {axis!r}")
    return dim


def fov_from_lens(focal_length_mm, sensor="full_frame", *, axis="vertical"):
    """FOV degrees from a real lens: 2*atan(sensor_dim / (2*focal)).

    ``axis`` is 'vertical' (default, matches ``fov_deg``), 'horizontal'
    or 'diagonal'. A bare number sensor means sensor height in mm."""
    f = _num("focal_length_mm", focal_length_mm, 4.0, 2000.0)
    return math.degrees(2.0 * math.atan(_sensor_dim(sensor, axis) / (2.0 * f)))


def focal_from_fov(fov_deg, sensor="full_frame", *, axis="vertical"):
    """Inverse of :func:`fov_from_lens` (focal length in mm)."""
    fov = _num("fov_deg", fov_deg, 0.1, 179.0)
    return _sensor_dim(sensor, axis) / (2.0 * math.tan(math.radians(fov) / 2.0))


@dataclass(frozen=True)
class CameraSpec:
    """One camera: type + lens shift + DOF + overscan (+ pano flavour).

    DOF is off unless ``focus_distance`` (metres along the view axis
    to the focus plane) is set.  ``overscan`` is the extra border per
    side as a fraction of frame width/height (0.08 = 8% each side).
    """

    type: str = "perspective"          # perspective|orthographic|panoramic
    panoramic_type: str = "equirectangular"
    fov_deg: float = 40.0              # vertical (persp) / circular (fisheye)
    ortho_scale: float = 8.0           # visible width, metres
    shift_x: float = 0.0               # fractions of image width
    shift_y: float = 0.0               # fractions of image height
    # --- depth of field (wave19 A02; off by default) -------------------
    focus_distance: Optional[float] = None   # metres; None = pinhole
    f_stop: float = 2.8
    focal_length_mm: Optional[float] = None  # None: derive from fov
    sensor_height_mm: float = 24.0
    aperture_diameter_m: Optional[float] = None  # overrides f_stop
    blades: int = 0                    # 0 = round, >=3 = polygon aperture
    aperture_ratio: float = 1.0        # width/height (anamorphic)
    aperture_rotation_deg: float = 0.0
    # --- overscan (wave19 A02; off by default) -------------------------
    overscan: float = 0.0              # border fraction per side

    def __post_init__(self):
        t = _TYPES.get(str(self.type).lower())
        if t is None:
            raise CameraProjectionError(
                f"type must be perspective/orthographic/panoramic, "
                f"got {self.type!r}")
        p = _PANO.get(str(self.panoramic_type).lower())
        if p is None:
            raise CameraProjectionError(
                f"panoramic_type must be equirectangular / "
                f"fisheye_equidistant / fisheye_equisolid / mirrorball, "
                f"got {self.panoramic_type!r}")
        object.__setattr__(self, "type", t)
        object.__setattr__(self, "panoramic_type", p)
        hi = 175.0 if t == "perspective" else 360.0
        object.__setattr__(self, "fov_deg",
                           _num("fov_deg", self.fov_deg, 1.0, hi))
        object.__setattr__(self, "ortho_scale",
                           _num("ortho_scale", self.ortho_scale, 1e-4, 1e6))
        object.__setattr__(self, "shift_x",
                           _num("shift_x", self.shift_x, -2.0, 2.0))
        object.__setattr__(self, "shift_y",
                           _num("shift_y", self.shift_y, -2.0, 2.0))
        if self.focus_distance is not None:
            object.__setattr__(
                self, "focus_distance",
                _num("focus_distance", self.focus_distance, 0.01, 1e6))
        object.__setattr__(self, "f_stop",
                           _num("f_stop", self.f_stop, 0.5, 64.0))
        if self.focal_length_mm is not None:
            object.__setattr__(
                self, "focal_length_mm",
                _num("focal_length_mm", self.focal_length_mm, 4.0, 2000.0))
        object.__setattr__(
            self, "sensor_height_mm",
            _num("sensor_height_mm", self.sensor_height_mm, 1.0, 200.0))
        if self.aperture_diameter_m is not None:
            object.__setattr__(
                self, "aperture_diameter_m",
                _num("aperture_diameter_m", self.aperture_diameter_m,
                     0.0, 10.0))
        if isinstance(self.blades, bool) \
                or not isinstance(self.blades, int) \
                or self.blades == 1 or self.blades == 2 \
                or not 0 <= self.blades <= 64:
            raise CameraProjectionError(
                f"blades must be 0 (round) or an int in [3, 64], "
                f"got {self.blades!r}")
        object.__setattr__(
            self, "aperture_ratio",
            _num("aperture_ratio", self.aperture_ratio, 0.05, 20.0))
        object.__setattr__(
            self, "aperture_rotation_deg",
            _num("aperture_rotation_deg", self.aperture_rotation_deg,
                 -360.0, 360.0))
        object.__setattr__(self, "overscan",
                           _num("overscan", self.overscan, 0.0, 0.5))
        if self.overscan > 0.0 and t == "panoramic":
            raise CameraProjectionError(
                "overscan does not apply to panoramic cameras (already "
                "360); fix: overscan=0 or type='perspective'")

    @classmethod
    def from_focal_length(cls, focal_length_mm, *, sensor_height_mm=None,
                          sensor="full_frame", **kw):
        """Perspective spec from a real lens (vertical FOV from sensor).

        ``sensor`` is a preset name / (w, h) pair; ``sensor_height_mm``
        overrides its height. Focal + sensor are stored on the spec so
        DOF aperture sizing uses the same lens."""
        f = _num("focal_length_mm", focal_length_mm, 4.0, 2000.0)
        h = sensor_size(sensor)[1] if sensor_height_mm is None else _num(
            "sensor_height_mm", sensor_height_mm, 1.0, 200.0)
        kw.setdefault("focal_length_mm", f)
        kw.setdefault("sensor_height_mm", h)
        return cls(type="perspective", fov_deg=fov_from_lens(f, h), **kw)

    @property
    def is_panoramic(self):
        return self.type == "panoramic"


def _check_size(width, height):
    for name, v in (("width", width), ("height", height)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise CameraProjectionError(
                f"{name} must be a positive int, got {v!r}")
    return width, height


# ------------------------------------------------------------ DOF/overscan
def aperture_diameter(spec) -> float:
    """Aperture diameter in metres (0 when DOF is off).

    ``aperture_diameter_m`` wins; otherwise focal_length / f_stop,
    with focal length derived from fov + sensor height when not set
    (perspective framing stays authoritative -- setting
    ``focal_length_mm`` alone does not reframe, it sizes the hole)."""
    if not isinstance(spec, CameraSpec):
        raise CameraProjectionError(f"spec must be CameraSpec, got {spec!r}")
    if spec.focus_distance is None:
        return 0.0
    if spec.aperture_diameter_m is not None:
        return spec.aperture_diameter_m
    focal_mm = spec.focal_length_mm
    if focal_mm is None:
        focal_mm = spec.sensor_height_mm / (
            2.0 * math.tan(math.radians(spec.fov_deg) / 2.0))
    return focal_mm / spec.f_stop / 1000.0


def aperture_sample(spec, rng, _radius=None) -> tuple:
    """One uniform point on the aperture -> (right_m, up_m) offsets.

    Disc for ``blades=0``; regular N-gon (circumradius = aperture
    radius) by rejection for ``blades>=3``; ``aperture_ratio`` scales
    width/height area-preservingly (anamorphic oval bokeh);
    ``aperture_rotation_deg`` rotates the polygon.  ``rng`` is a
    ``random.Random`` (anything with ``.random()``)."""
    radius = aperture_diameter(spec) / 2.0 if _radius is None \
        else _radius
    if radius <= 0.0:
        return (0.0, 0.0)
    while True:
        # uniform disc: r = R*sqrt(u)
        r = radius * math.sqrt(rng.random())
        theta = 2.0 * math.pi * rng.random()
        x, y = r * math.cos(theta), r * math.sin(theta)
        if spec.blades >= 3:
            # inside N-gon iff r <= R*cos(pi/N)/cos(phase), phase in
            # [-pi/N, pi/N] around the nearest edge normal
            sector = 2.0 * math.pi / spec.blades
            phase = (theta % sector) - sector / 2.0
            if r > radius * math.cos(math.pi / spec.blades) \
                    / math.cos(phase):
                continue
        break
    rot = math.radians(spec.aperture_rotation_deg)
    if rot:
        c, s = math.cos(rot), math.sin(rot)
        x, y = x * c - y * s, x * s + y * c
    if spec.aperture_ratio != 1.0:
        root = math.sqrt(spec.aperture_ratio)
        x, y = x * root, y / root
    return (x, y)


def overscan_window(spec, width, height) -> dict:
    """Padded render size + adjusted spec for ``spec.overscan``.

    Returns dict(width, height, pad_x, pad_y, crop, spec) where
    ``crop=(x0, y0, x1, y1)`` is the requested window inside the
    padded frame.  The adjusted spec widens FOV (or ortho_scale) and
    rescales shift so centre-window pixels cast identical rays to the
    plain ``width``x``height`` render -- pixel angular size and the
    shift offset in absolute terms are preserved, only extra border
    is added.  ``overscan=0`` returns the spec unchanged."""
    if not isinstance(spec, CameraSpec):
        raise CameraProjectionError(f"spec must be CameraSpec, got {spec!r}")
    _check_size(width, height)
    pad_x = int(round(spec.overscan * width))
    pad_y = int(round(spec.overscan * height))
    if pad_x == 0 and pad_y == 0:
        return {"width": width, "height": height, "pad_x": 0, "pad_y": 0,
                "crop": (0, 0, width, height), "spec": spec}
    w2, h2 = width + 2 * pad_x, height + 2 * pad_y
    # Same pixel pitch: tan(fov2/2) = tan(fov/2) * h2/height keeps the
    # vertical pitch; square pixels then keep the horizontal pitch too
    # (aspect2*tan2 = w2*tan/height).  Shift rescales by frame ratio
    # so its absolute frustum offset is unchanged.
    kw = {"overscan": 0.0,
          "shift_x": spec.shift_x * width / w2,
          "shift_y": spec.shift_y * height / h2}
    if spec.focus_distance is not None \
            and spec.aperture_diameter_m is None:
        # Widened FOV would derive a shorter focal length and shrink
        # the aperture; pin the physical diameter so DOF is unchanged.
        kw["aperture_diameter_m"] = aperture_diameter(spec)
    if spec.type == "perspective":
        tan2 = math.tan(math.radians(spec.fov_deg) / 2.0) * h2 / height
        kw["fov_deg"] = math.degrees(2.0 * math.atan(tan2))
    elif spec.type == "orthographic":
        kw["ortho_scale"] = spec.ortho_scale * w2 / width
    else:                                   # panoramic: rejected in spec
        raise CameraProjectionError(
            "overscan does not apply to panoramic cameras")
    return {"width": w2, "height": h2, "pad_x": pad_x, "pad_y": pad_y,
            "crop": (pad_x, pad_y, pad_x + width, pad_y + height),
            "spec": replace(spec, **kw)}


def crop_overscan(image, spec, width, height):
    """Cut the requested window out of an overscanned render."""
    win = overscan_window(spec, width, height)
    x0, y0, x1, y1 = win["crop"]
    img = np.asarray(image)
    if img.shape[0] != win["height"] or img.shape[1] != win["width"]:
        raise CameraProjectionError(
            f"image is {img.shape[1]}x{img.shape[0]}, expected the "
            f"overscanned {win['width']}x{win['height']} for a "
            f"{width}x{height} window at overscan={spec.overscan}")
    return img[y0:y1, x0:x1]


def _rays_uv(spec, u, v, eye, fwd, right, true_up, aspect):
    """NDC (u right, v up, both -1..1 arrays) -> origins, dirs, valid."""
    su, sv = u + 2.0 * spec.shift_x, v + 2.0 * spec.shift_y
    shape = u.shape
    origins = np.broadcast_to(eye, shape + (3,)).copy()
    if spec.type == "perspective":
        tan = math.tan(math.radians(spec.fov_deg) / 2.0)
        dirs = (fwd + right * (su * aspect * tan)[..., None]
                + true_up * (sv * tan)[..., None])
        valid = np.ones(shape, bool)
    elif spec.type == "orthographic":
        half_w = spec.ortho_scale / 2.0
        half_h = half_w / aspect
        origins = (eye + right * (u * half_w
                                  + spec.shift_x * spec.ortho_scale)[..., None]
                   + true_up * (v * half_h + spec.shift_y
                                * spec.ortho_scale / aspect)[..., None])
        dirs = np.broadcast_to(fwd, shape + (3,)).copy()
        valid = np.ones(shape, bool)
    elif spec.panoramic_type == "equirectangular":
        lon, lat = su * math.pi, sv * math.pi / 2.0
        dirs = (fwd * (np.cos(lat) * np.cos(lon))[..., None]
                + right * (np.cos(lat) * np.sin(lon))[..., None]
                + true_up * np.sin(lat)[..., None])
        valid = np.abs(lat) <= math.pi / 2.0 + 1e-12
    else:                                   # fisheye / mirror ball
        m = min(aspect, 1.0)
        x, y = su * aspect / m, sv / m
        rho = np.hypot(x, y)
        half = math.radians(spec.fov_deg) / 2.0
        if spec.panoramic_type == "fisheye_equidistant":
            theta = rho * half
        elif spec.panoramic_type == "fisheye_equisolid":
            theta = 2.0 * np.arcsin(np.clip(rho, 0, 1)
                                    * math.sin(half / 2.0))
        else:                               # mirrorball: full 360
            theta = 2.0 * np.arcsin(np.clip(rho, 0, 1))
        scale = np.where(rho > 1e-12, np.sin(theta) / np.maximum(rho, 1e-12),
                         0.0)
        dirs = (fwd * np.cos(theta)[..., None]
                + right * (x * scale)[..., None]
                + true_up * (y * scale)[..., None])
        valid = rho <= 1.0
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    return origins, dirs, valid


def camera_rays(spec, width, height, *, eye=(0.0, -6.0, 2.0),
                target=(0.0, 0.0, 1.0), up=(0.0, 0.0, 1.0)):
    """Pixel-centre rays: (origins, directions, valid), each HxWx3 / HxW.

    Directions are unit vectors in world space.  ``valid`` is False only
    outside a fisheye/mirror-ball circle or beyond an equirect pole
    (reachable only with large shift_y)."""
    if not isinstance(spec, CameraSpec):
        raise CameraProjectionError(f"spec must be CameraSpec, got {spec!r}")
    _check_size(width, height)
    eye_v, fwd, right, true_up = _basis(eye, target, up)
    xs = 2.0 * (np.arange(width) + 0.5) / width - 1.0
    ys = 1.0 - 2.0 * (np.arange(height) + 0.5) / height
    u, v = np.meshgrid(xs, ys)
    return _rays_uv(spec, u, v, eye_v, fwd, right, true_up, width / height)


def project(spec, point, width, height, *, eye=(0.0, -6.0, 2.0),
            target=(0.0, 0.0, 1.0), up=(0.0, 0.0, 1.0)) -> dict:
    """World point -> pixel coords; exact inverse of camera_rays().

    Returns dict(px, py, u, v, depth, in_front, in_frame).  ``depth`` is
    distance along the view axis (perspective/ortho) or range
    (panoramic).  px/py are fractional, pixel centres at integers."""
    if not isinstance(spec, CameraSpec):
        raise CameraProjectionError(f"spec must be CameraSpec, got {spec!r}")
    _check_size(width, height)
    eye_v, fwd, right, true_up = _basis(eye, target, up)
    rel = _vec3(point, "point") - eye_v
    x, y, z = float(rel @ right), float(rel @ true_up), float(rel @ fwd)
    aspect = width / height
    if spec.type == "perspective":
        tan = math.tan(math.radians(spec.fov_deg) / 2.0)
        in_front = z > 0
        u = x / (z * aspect * tan) - 2.0 * spec.shift_x if in_front else 0.0
        v = y / (z * tan) - 2.0 * spec.shift_y if in_front else 0.0
        depth = z
    elif spec.type == "orthographic":
        half_w = spec.ortho_scale / 2.0
        u = (x - spec.shift_x * spec.ortho_scale) / half_w
        v = (y - spec.shift_y * spec.ortho_scale / aspect) / (half_w / aspect)
        in_front, depth = True, z
    elif spec.panoramic_type == "equirectangular":
        r = math.sqrt(x * x + y * y + z * z)
        if r == 0:
            raise CameraProjectionError("point is at the camera eye")
        lon, lat = math.atan2(x, z), math.asin(max(-1.0, min(1.0, y / r)))
        u = lon / math.pi - 2.0 * spec.shift_x
        u = (u + 1.0) % 2.0 - 1.0           # wrap across the seam
        v = lat / (math.pi / 2.0) - 2.0 * spec.shift_y
        in_front, depth = True, r
    else:
        r = math.sqrt(x * x + y * y + z * z)
        if r == 0:
            raise CameraProjectionError("point is at the camera eye")
        theta = math.acos(max(-1.0, min(1.0, z / r)))
        half = math.radians(spec.fov_deg) / 2.0
        if spec.panoramic_type == "fisheye_equidistant":
            rho = theta / half
        elif spec.panoramic_type == "fisheye_equisolid":
            rho = math.sin(theta / 2.0) / math.sin(half / 2.0)
        else:
            rho = math.sin(theta / 2.0)
        phi = math.atan2(y, x)
        m = min(aspect, 1.0)
        u = rho * math.cos(phi) * m / aspect - 2.0 * spec.shift_x
        v = rho * math.sin(phi) * m - 2.0 * spec.shift_y
        in_front, depth = rho <= 1.0, r
    return {"px": (u + 1.0) / 2.0 * width - 0.5,
            "py": (1.0 - v) / 2.0 * height - 0.5,
            "u": u, "v": v, "depth": depth, "in_front": bool(in_front),
            "in_frame": bool(in_front and abs(u) <= 1.0 and abs(v) <= 1.0)}


# ------------------------------------------------------------------- stereo
@dataclass(frozen=True)
class EyeView:
    """One eye of a stereo pair: spec + where it sits and looks."""
    spec: CameraSpec
    eye: tuple
    target: tuple
    up: tuple = (0.0, 0.0, 1.0)

    def rays(self, width, height):
        return camera_rays(self.spec, width, height, eye=self.eye,
                           target=self.target, up=self.up)

    def project(self, point, width, height):
        return project(self.spec, point, width, height, eye=self.eye,
                       target=self.target, up=self.up)


def stereo_pair(spec, eye, target, *, up=(0.0, 0.0, 1.0),
                interocular=0.065, convergence="off_axis",
                convergence_distance=None, pivot="centre",
                aspect=16.0 / 9.0):
    """-> (left EyeView, right EyeView).

    ``interocular`` is eye separation in metres (human ~0.065; scale it
    up for landscapes, as Blender's stereo does).  ``aspect`` is only
    needed to size the off-axis frustum shift; pass your render aspect.
    ``convergence_distance`` defaults to the eye->target distance.
    ``pivot``: 'centre' moves both eyes, 'left'/'right' keeps that eye
    exactly where the mono camera was."""
    if not isinstance(spec, CameraSpec):
        raise CameraProjectionError(f"spec must be CameraSpec, got {spec!r}")
    iod = _num("interocular", interocular, 0.0, 1e4)
    mode = str(convergence).lower().replace("-", "_")
    if mode not in ("off_axis", "parallel", "toe_in"):
        raise CameraProjectionError(
            f"convergence must be off_axis/parallel/toe_in, "
            f"got {convergence!r}")
    if pivot not in ("centre", "center", "left", "right"):
        raise CameraProjectionError(
            f"pivot must be centre/left/right, got {pivot!r}")
    aspect = _num("aspect", aspect, 1e-3, 1e3)
    eye_v, fwd, right, _up = _basis(eye, target, up)
    dist = float(np.linalg.norm(_vec3(target, "target") - eye_v))
    conv = dist if convergence_distance is None else _num(
        "convergence_distance", convergence_distance, 1e-4, 1e6)
    offsets = {"centre": (-iod / 2, iod / 2), "center": (-iod / 2, iod / 2),
               "left": (0.0, iod), "right": (-iod, 0.0)}[pivot]
    views = []
    for s in offsets:
        eye_i = eye_v + right * s
        spec_i = spec
        if mode == "toe_in":
            target_i = eye_v + fwd * conv
        else:
            target_i = _vec3(target, "target") + right * s
            if mode == "off_axis" and spec.type == "perspective":
                tan = math.tan(math.radians(spec.fov_deg) / 2.0)
                spec_i = replace(spec, shift_x=spec.shift_x
                                 - s / (2.0 * conv * aspect * tan))
            elif mode == "off_axis" and spec.type == "orthographic":
                spec_i = replace(spec, shift_x=spec.shift_x
                                 - s / spec.ortho_scale)
            # panoramic off_axis == parallel (VR rig); see module docstring
        views.append(EyeView(spec_i, tuple(eye_i), tuple(target_i),
                             tuple(_vec3(up, "up"))))
    return views[0], views[1]


def disparity_px(left, right, point, width, height) -> float:
    """Horizontal disparity px_left - px_right for a world point.

    Positive = nearer than convergence (crossed), negative = farther,
    zero exactly at the off-axis/toe-in convergence point."""
    return (left.project(point, width, height)["px"]
            - right.project(point, width, height)["px"])


def combine_stereo(left_img, right_img, mode="side_by_side"):
    """Two HxWx3 images -> one: side_by_side | cross_eye | top_bottom |
    anaglyph (red=left, cyan=right)."""
    a = np.asarray(left_img, dtype=np.float64)
    b = np.asarray(right_img, dtype=np.float64)
    if a.ndim != 3 or a.shape != b.shape or a.shape[2] != 3:
        raise CameraProjectionError(
            f"left/right must both be HxWx3, got {a.shape} and {b.shape}")
    mode = str(mode).lower().replace("-", "_")
    if mode == "side_by_side":
        return np.concatenate([a, b], axis=1)
    if mode == "cross_eye":
        return np.concatenate([b, a], axis=1)
    if mode == "top_bottom":
        return np.concatenate([a, b], axis=0)
    if mode == "anaglyph":
        out = b.copy()
        out[..., 0] = a[..., 0]
        return out
    raise CameraProjectionError(
        f"mode must be side_by_side/cross_eye/top_bottom/anaglyph, "
        f"got {mode!r}")


# ------------------------------------------------------------------- render
def render_camera(scene, spec, width, height, *, spp=4, seed=1,
                  max_depth=4, eye=(0.0, -6.0, 2.0),
                  target=(0.0, 0.0, 1.0), up=(0.0, 0.0, 1.0), workers=1):
    """Real pathtrace render through any CameraSpec -> HxWx3 linear RGB.

    Uses pathtrace._trace (the same estimator as pathtrace.render), with
    per-pixel jitter inside the pixel footprint for every projection.
    Invalid fisheye corners render black.  spp=1 is a clean preview.

    Lens shift, DOF and overscan all act here, in ray generation:
    shift offsets the frustum, ``focus_distance`` turns on thin-lens
    aperture sampling (raise spp -- bokeh is sampled, spp>=8 for a
    clean disc), and ``overscan>0`` returns the padded frame
    (``overscan_window(spec, width, height)`` gives its size;
    ``crop_overscan`` cuts the requested window back out, reproducing
    the plain render at the same seed).  ``workers>1`` renders row
    strips in parallel processes, bit-identical to workers=1."""
    if not isinstance(spec, CameraSpec):
        raise CameraProjectionError(f"spec must be CameraSpec, got {spec!r}")
    _check_size(width, height)
    if isinstance(spp, bool) or not isinstance(spp, int) or spp < 1:
        raise CameraProjectionError(f"spp must be a positive int, got {spp!r}")
    try:
        import pathtrace as pt
    except ImportError:                      # package-style import
        from . import pathtrace as pt
    if isinstance(workers, bool) or not isinstance(workers, int) \
            or workers < 1:
        raise CameraProjectionError(
            f"workers must be a positive int, got {workers!r}")
    win = overscan_window(spec, width, height)
    args = (scene, win["spec"], win["width"], win["height"], spp, seed,
            max_depth, eye, target, up, win["pad_x"], win["pad_y"], width)
    if workers == 1 or win["height"] == 1:
        return _render_camera_strip(args + (0, win["height"]))
    import multiprocessing
    h2 = win["height"]
    bounds = [(round(i * h2 / (workers * 4)),
               round((i + 1) * h2 / (workers * 4)))
              for i in range(workers * 4)]
    jobs = [args + b for b in bounds if b[1] > b[0]]
    try:
        with multiprocessing.Pool(workers) as pool:
            strips = pool.map(_render_camera_strip, jobs)
    except Exception as exc:            # unpicklable scene, ...
        raise CameraProjectionError(
            f"workers={workers} failed ({exc!r}); the scene must be "
            f"picklable for parallel render. Fix: workers=1.") from exc
    return np.concatenate(strips, axis=0)


def _render_camera_strip(args):
    """Rows [y0, y1) of render_camera; top-level for multiprocessing.

    Per-pixel seeds depend only on (seed, window-relative x, y), so
    any striping -- and therefore any worker count -- is bit-identical
    to workers=1."""
    (scene, spec, w2, h2, spp, seed, max_depth, eye, target, up,
     pad_x, pad_y, width, y0, y1) = args
    try:
        import pathtrace as pt
    except ImportError:
        from . import pathtrace as pt
    eye_v, fwd, right, true_up = _basis(eye, target, up)
    aspect = w2 / h2
    # Scalar basis tuples: the per-sample loop below is the hot path
    # (720p DOF = millions of samples; numpy per sample dominated it).
    ex, ey, ez = (float(c) for c in eye_v)
    fx, fy, fz = (float(c) for c in fwd)
    rx, ry, rz = (float(c) for c in right)
    ux, uy, uz = (float(c) for c in true_up)
    tan = math.tan(math.radians(spec.fov_deg) / 2.0)
    ap_radius = aperture_diameter(spec) / 2.0
    dof = ap_radius > 0.0
    focus = spec.focus_distance
    img = np.zeros((y1 - y0, w2, 3))
    trace = pt._trace
    for yy in range(y0, y1):
        for xx in range(w2):
            # Seed by window-relative coords: overscan crop pixels get
            # the plain render's seeds, so crop == plain at same spp.
            rng = random.Random(seed * 1_000_003
                                + (yy - pad_y) * width + (xx - pad_x))
            ar = ag = ab = 0.0
            for _ in range(spp):
                u = 2.0 * ((xx + rng.random()) / w2) - 1.0
                v = 1.0 - 2.0 * ((yy + rng.random()) / h2)
                if spec.type == "panoramic":
                    origins, dirs, valid = _rays_uv(
                        spec, np.array([u]), np.array([v]),
                        eye_v, fwd, right, true_up, aspect)
                    if not valid[0]:
                        continue
                    ox, oy, oz = (float(c) for c in origins[0])
                    dx, dy, dz = (float(c) for c in dirs[0])
                elif spec.type == "orthographic":
                    half_w = spec.ortho_scale / 2.0
                    a = u * half_w + spec.shift_x * spec.ortho_scale
                    b = v * (half_w / aspect) \
                        + spec.shift_y * spec.ortho_scale / aspect
                    ox = ex + rx * a + ux * b
                    oy = ey + ry * a + uy * b
                    oz = ez + rz * a + uz * b
                    dx, dy, dz = fx, fy, fz
                else:                       # perspective
                    a = (u + 2.0 * spec.shift_x) * aspect * tan
                    b = (v + 2.0 * spec.shift_y) * tan
                    ox, oy, oz = ex, ey, ez
                    dx = fx + rx * a + ux * b
                    dy = fy + ry * a + uy * b
                    dz = fz + rz * a + uz * b
                    inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
                    dx, dy, dz = dx * inv, dy * inv, dz * inv
                if dof:
                    # Thin lens: move the origin over the aperture and
                    # re-aim through the pinhole ray's focus-plane
                    # point (plane normal = fwd at focus_distance).
                    cosang = dx * fx + dy * fy + dz * fz
                    if cosang > 0.05:
                        t = focus / cosang
                        px, py, pz = ox + dx * t, oy + dy * t, oz + dz * t
                        ax, ay = aperture_sample(spec, rng, ap_radius)
                        ox += rx * ax + ux * ay
                        oy += ry * ax + uy * ay
                        oz += rz * ax + uz * ay
                        dx, dy, dz = px - ox, py - oy, pz - oz
                        inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
                        dx, dy, dz = dx * inv, dy * inv, dz * inv
                colour, _rays = trace(scene, (ox, oy, oz), (dx, dy, dz),
                                      max_depth, rng)
                ar += colour[0]
                ag += colour[1]
                ab += colour[2]
            img[yy - y0, xx, 0] = ar / spp
            img[yy - y0, xx, 1] = ag / spp
            img[yy - y0, xx, 2] = ab / spp
    return img


def render_stereo(scene, spec, width, height, *, eye, target,
                  up=(0.0, 0.0, 1.0), interocular=0.065,
                  convergence="off_axis", convergence_distance=None,
                  pivot="centre", mode="side_by_side", spp=4, seed=1,
                  max_depth=4):
    """Render both eyes and combine (see combine_stereo for modes).

    ``width``/``height`` are per-eye; side_by_side output is 2*width."""
    left, right = stereo_pair(
        spec, eye, target, up=up, interocular=interocular,
        convergence=convergence, convergence_distance=convergence_distance,
        pivot=pivot, aspect=width / height)
    imgs = [render_camera(scene, v.spec, width, height, spp=spp, seed=seed,
                          max_depth=max_depth, eye=v.eye, target=v.target,
                          up=v.up) for v in (left, right)]
    return combine_stereo(imgs[0], imgs[1], mode)


def describe() -> dict:
    return {
        "module": "camera_projection",
        "types": ["perspective", "orthographic",
                  "panoramic: equirectangular / fisheye_equidistant / "
                  "fisheye_equisolid / mirrorball"],
        "features": ["lens shift_x/shift_y (fractions of frame)",
                     "stereo off_axis/parallel/toe_in, pivot, "
                     "side_by_side/cross_eye/top_bottom/anaglyph",
                     "project() exact inverse of camera_rays()",
                     "render_camera/render_stereo via pathtrace._trace",
                     "DOF in render: focus_distance + f_stop (or "
                     "aperture_diameter_m), blades, aperture_ratio -- "
                     "thin-lens aperture sampling, focus plane sharp",
                     "overscan in render: border fraction per side at "
                     "identical pixel angular size; crop_overscan() "
                     "reproduces the plain window"],
        "limits": [
            "panoramic stereo is parallel-eye (VR style); off_axis "
            "frustum shift applies to perspective/orthographic",
            "fisheye circle is inscribed in the smaller frame dimension; "
            "outside it renders black",
            "render is the Python pathtrace path (no Rust backend): "
            "DOF bokeh is sampled, so it needs spp>=8 to look clean",
            "overscan is perspective/orthographic only (panoramic "
            "already captures 360); pad rounds to whole pixels",
            "DOF focus plane is perpendicular to the view axis at "
            "focus_distance; rays >~87deg off-axis stay pinhole",
        ],
    }
