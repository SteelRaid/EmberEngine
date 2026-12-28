"""Wave16 A12 liquid refraction: Snell + thickness/pressure/viscosity.

The A12 hero (``proof_a12_cloth_liquid_hair.py``) recorded the limit
plainly: ``pbr_raster`` has no refraction/transmission, so its liquid
was glossy opaque PBR and did not bend light.  This module closes
that gap for the raster path without touching the shared renderer
(parallel-wave safe; every file is ``wave16_a12liquid_*``)::

    from wave16_a12liquid import (LiquidRefractionParams,
                                  make_wave16_liquid,
                                  rasterize_wave16_liquid,
                                  apply_wave16_refraction)

    params = LiquidRefractionParams(ior=1.333, thickness=0.6,
                                    viscosity=0.004, pressure_pa=101325)
    sim = make_wave16_liquid(params, size=(2.2, 1.5, 1.35),
                             resolution=(44, 30, 27))
    sim.fill_box(...); sim.fill_sphere(...)
    for _ in range(28):
        sim.step(1 / 24)
    mesh = surface_mesh(sim)                  # liquid_surface, Z-up
    buffers = rasterize_wave16_liquid(mesh_yup, camera, 1280, 720)
    hdr, stats, passes = apply_wave16_refraction(
        bg_hdr, bg_depth, buffers, camera, params, env=scene.env)

What is real here:

* Snell refraction at the front surface (vector form, exact
  unpolarised dielectric Fresnel, not Schlick), a thin-slab exit
  approximation: the refracted ray travels ``thickness`` metres and
  the background HDR is sampled at that point's projection
  (screen-space refraction, the EEVEE/Unity-HDRP technique).
* Measured thickness: front and back depth of the closed
  marching-cubes surface are rasterised separately, so the
  Beer-Lambert absorption path is the actual front-to-back distance
  per pixel.  ``thickness`` is the slab travel distance for the
  offset and the absorption fallback where no back face covers the
  pixel (silhouette).  Both numbers are reported in the stats.
* Depth guard: a refracted sample that would land on a foreground
  object (background depth in front of the liquid) is pulled back
  toward the unrefracted pixel, so foreground never leaks through
  the liquid.  Guarded-pixel count is reported.
* Roughness blends the transmitted sample toward a blurred copy of
  the background (frosted liquid); ``dispersion`` splits the offset
  per channel (chromatic fringe, 0 = off).
* Pressure: ``pressure_pa`` is ambient pressure.  Per-pixel
  hydrostatic pressure (ambient + rho*g*depth below the surface
  reference) shifts the IOR by ``pressure_ior_coeff`` (Gladstone-
  Dale order, ~1.6e-10 /Pa for water: real, and honestly negligible
  at ambient -- 1 m of water shifts n by ~1.6e-6; it takes MPa to
  see anything, which the proof sweep measures rather than fakes).
  ``particle_pressure`` exports the same field per particle
  (hydrostatic + dynamic head, labelled approximate).
* Viscosity: one kinematic ``viscosity`` (m^2/s) parameter mapped to
  the solver that runs -- FLIP ``flip_viscosity`` directly, SPH
  dynamic ``viscosity = density * nu``.  Water is 1e-6; shot-scale
  honey/splash damping is 0.001-0.1 and is labelled exaggerated
  wherever the proof uses it.  Ambient pressure does not change the
  incompressible FLIP solve (gauge invariance); it is an optics /
  field parameter there, not a solver knob, and the tests say so.

Honest limits: single front interface + slab exit (no second
refraction solve at the back face, no total-internal-reflection
path, no caustics -- use ``pathtrace`` Material.glass for those);
screen-space, so only background already on screen can be seen
through the liquid, and the depth guard trades bend for correctness
at foreground edges; reflection is env-prefilter + sun glint, not
SSR through the surface; foam/spray are not refracted (draw them
after, as the A12 hero does).  Units: metres, seconds, Pa, kg/m^3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:  # package or flat import, like the other ashen_easy modules
    from .liquid import Liquid
    from .pbr_raster import srgb_to_linear
except ImportError:  # pragma: no cover - flat layout in proofs/tests
    from liquid import Liquid
    from pbr_raster import srgb_to_linear

__all__ = [
    "LiquidRefractionParams", "make_wave16_liquid",
    "snell_refract", "fresnel_dielectric", "beer_lambert",
    "hydrostatic_pressure", "particle_pressure",
    "rasterize_wave16_liquid", "apply_wave16_refraction",
    "WAVE16_A12LIQUID_LIMITS",
]

WAVE16_A12LIQUID_LIMITS = [
    "screen-space single-interface refraction + thin-slab exit: "
    "no back-face refraction solve, no TIR path, no caustics "
    "(pathtrace Material.glass covers those, slower)",
    "only on-screen background is visible through the liquid; "
    "depth guard pulls samples off foreground objects, trading "
    "bend for correctness at those edges",
    "pressure->IOR is physical Gladstone-Dale order and "
    "negligible at ambient pressure; MPa-scale pressure is "
    "needed for a measurable shift (measured in the proof)",
    "ambient pressure does not change the incompressible FLIP "
    "solve (gauge invariance); viscosity is the solver knob, "
    "shot-scale values are exaggerated vs water (1e-6 m^2/s)",
    "reflection is env prefilter + sun glint, not SSR; "
    "foam/spray secondaries are composited after, not refracted",
]

_AMBIENT_PA = 101325.0


def _num(value, name, lo=None, hi=None, allow_inf=False):
    value = float(value)
    if math.isnan(value) or (math.isinf(value) and not allow_inf):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _hex_linear(h):
    h = str(h).lstrip("#")
    if len(h) != 6:
        raise ValueError(f"attenuation_color must be 6 hex digits, {h!r}")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)],
                   float) / 255.0
    return srgb_to_linear(rgb)


@dataclass(frozen=True)
class LiquidRefractionParams:
    """One parameter block for liquid optics + solver mapping.

    ``ior`` 1.333 = water.  ``thickness`` metres: slab travel for
    the refraction offset and Beer-Lambert fallback path where the
    measured front-to-back thickness is unavailable.
    ``attenuation_color`` / ``attenuation_distance``: colour the
    liquid converges to over that distance (glTF KHR_materials_volume
    semantics; distance inf = clear).  ``roughness`` frosts the
    transmitted sample.  ``dispersion`` splits R/B offsets by this
    fraction of the bend.  ``pressure_pa`` ambient pressure;
    ``density`` kg/m^3; ``viscosity`` kinematic m^2/s (water 1e-6,
    shot honey 0.001-0.1).  ``enabled=False`` is the exact off
    switch: the pass returns the background unchanged.
    """
    enabled: bool = True
    ior: float = 1.333
    thickness: float = 0.45
    attenuation_color: str = "#7fc4d8"
    attenuation_distance: float = 1.4
    roughness: float = 0.06
    dispersion: float = 0.0
    pressure_pa: float = _AMBIENT_PA
    pressure_ior_coeff: float = 1.6e-10   # dn/dP, 1/Pa (water order)
    density: float = 1000.0
    viscosity: float = 1e-6
    surface_tension: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "ior",
                           _num(self.ior, "ior", lo=1.0, hi=3.0))
        object.__setattr__(self, "thickness",
                           _num(self.thickness, "thickness", lo=0.0))
        _hex_linear(self.attenuation_color)      # validates hex
        object.__setattr__(
            self, "attenuation_distance",
            _num(self.attenuation_distance, "attenuation_distance",
                 lo=1e-9, allow_inf=True))
        object.__setattr__(self, "roughness",
                           _num(self.roughness, "roughness",
                                lo=0.0, hi=1.0))
        object.__setattr__(self, "dispersion",
                           _num(self.dispersion, "dispersion",
                                lo=0.0, hi=0.5))
        object.__setattr__(self, "pressure_pa",
                           _num(self.pressure_pa, "pressure_pa", lo=0.0))
        object.__setattr__(
            self, "pressure_ior_coeff",
            _num(self.pressure_ior_coeff, "pressure_ior_coeff", lo=0.0))
        object.__setattr__(self, "density",
                           _num(self.density, "density", lo=1e-6))
        object.__setattr__(self, "viscosity",
                           _num(self.viscosity, "viscosity", lo=0.0))
        object.__setattr__(
            self, "surface_tension",
            _num(self.surface_tension, "surface_tension", lo=0.0))

    def attenuation_coeff(self):
        """Beer-Lambert sigma (1/m) per channel: -ln(color)/distance."""
        if math.isinf(self.attenuation_distance):
            return np.zeros(3)
        color = np.clip(_hex_linear(self.attenuation_color), 1e-6, 1.0)
        return -np.log(color) / self.attenuation_distance

    def ior_at_pressure(self, pressure_pa):
        """IOR at absolute pressure (scalar or array).  Reference is
        standard ambient, where ``ior`` is defined."""
        return self.ior + self.pressure_ior_coeff * (
            np.asarray(pressure_pa, dtype=float) - _AMBIENT_PA)

    def to_dict(self):
        return {
            "enabled": self.enabled, "ior": self.ior,
            "thickness_m": self.thickness,
            "attenuation_color": self.attenuation_color,
            "attenuation_distance_m": self.attenuation_distance,
            "attenuation_coeff_per_m":
                [float(c) for c in self.attenuation_coeff()],
            "roughness": self.roughness,
            "dispersion": self.dispersion,
            "pressure_pa": self.pressure_pa,
            "pressure_ior_coeff_per_pa": self.pressure_ior_coeff,
            "density_kg_m3": self.density,
            "viscosity_m2_s": self.viscosity,
            "surface_tension_n_m": self.surface_tension,
        }


def make_wave16_liquid(params=None, method="flip", **kwargs):
    """``liquid.Liquid`` with the unified params mapped to the solver.

    FLIP: ``flip_viscosity = params.viscosity``.  SPH: dynamic
    ``viscosity = density * params.viscosity``.  ``rest_density`` and
    ``surface_tension`` come from params.  Explicit kwargs win.
    Ambient pressure is intentionally not a solver input (FLIP is
    gauge-invariant; SPH stiffness stays its own kwarg).
    """
    params = params or LiquidRefractionParams()
    kwargs.setdefault("rest_density", params.density)
    kwargs.setdefault("surface_tension", params.surface_tension)
    if method == "flip":
        kwargs.setdefault("flip_viscosity", params.viscosity)
    elif method == "sph":
        kwargs.setdefault("viscosity",
                          params.density * params.viscosity)
    return Liquid(method=method, **kwargs)


# ------------------------------------------------------------- physics
def snell_refract(incident, normal, eta):
    """Vector Snell refraction.  ``incident``/``normal`` (...,3) unit,
    normal against the incident ray, ``eta = n1/n2`` scalar or (...).
    Returns (direction, tir_mask); TIR rows return the reflection
    direction so callers can shade them instead of sampling garbage.
    """
    incident = np.asarray(incident, dtype=float)
    normal = np.asarray(normal, dtype=float)
    eta = np.asarray(eta, dtype=float)
    cos_i = -np.einsum("...i,...i->...", incident, normal)
    k = 1.0 - eta ** 2 * (1.0 - cos_i ** 2)
    tir = k < 0.0
    direction = (eta[..., None] * incident
                 + (eta * cos_i - np.sqrt(np.maximum(k, 0.0)))[..., None]
                 * normal)
    reflected = incident + 2.0 * cos_i[..., None] * normal
    direction = np.where(tir[..., None], reflected, direction)
    direction /= np.maximum(
        np.linalg.norm(direction, axis=-1, keepdims=True), 1e-12)
    return direction, tir


def fresnel_dielectric(cos_i, ior):
    """Exact unpolarised dielectric Fresnel reflectance, air->medium.
    Water at normal incidence: ((1.333-1)/(1.333+1))^2 = 0.0204."""
    cos_i = np.clip(np.asarray(cos_i, dtype=float), 0.0, 1.0)
    ior = np.asarray(ior, dtype=float)
    sin2_t = (1.0 - cos_i ** 2) / np.maximum(ior, 1e-9) ** 2
    cos_t = np.sqrt(np.maximum(1.0 - sin2_t, 0.0))
    rs = ((cos_i - ior * cos_t) / np.maximum(cos_i + ior * cos_t, 1e-12)) ** 2
    rp = ((ior * cos_i - cos_t) / np.maximum(ior * cos_i + cos_t, 1e-12)) ** 2
    return np.where(sin2_t >= 1.0, 1.0, 0.5 * (rs + rp))


def beer_lambert(path_m, coeff_per_m):
    """Transmittance exp(-sigma * path), path (...) x coeff (3,)."""
    path = np.maximum(np.asarray(path_m, dtype=float), 0.0)
    return np.exp(-path[..., None]
                  * np.asarray(coeff_per_m, dtype=float))


def hydrostatic_pressure(depth_m, density=1000.0, gravity=9.81,
                         ambient_pa=_AMBIENT_PA):
    """Absolute pressure at ``depth_m`` below the surface."""
    return ambient_pa + density * gravity * np.maximum(depth_m, 0.0)


def particle_pressure(sim, params=None):
    """Per-particle pressure (Pa), approximate and labelled as such:
    ambient + hydrostatic head below the 99th-percentile surface
    height + dynamic head 0.5*rho*|v|^2.  This is a field for
    shading/export, not the solver's internal Poisson/Tait pressure
    (which ``liquid.py`` does not expose)."""
    params = params or LiquidRefractionParams()
    pos = np.asarray(sim._pos, dtype=float).reshape(-1, 3)
    vel = np.asarray(sim._vel, dtype=float).reshape(-1, 3)
    if len(pos) == 0:
        return np.zeros(0)
    gravity = abs(float(np.asarray(sim.gravity, dtype=float)[2])) or 9.81
    surface_z = float(np.percentile(pos[:, 2], 99))
    depth = np.maximum(surface_z - pos[:, 2], 0.0)
    dynamic = 0.5 * params.density * np.einsum("ij,ij->i", vel, vel)
    return hydrostatic_pressure(depth, params.density, gravity,
                                params.pressure_pa) + dynamic


# ---------------------------------------------------------- rasteriser
def rasterize_wave16_liquid(positions, normals, indices, camera,
                            width, height):
    """Front/back depth + front normal/world-pos for a closed mesh.

    Y-up world (``pbr_raster`` convention), ``camera`` is a
    ``pbr_raster.Camera``.  Front/back is decided by the geometric
    face normal against the view direction, not winding sign
    (marching-cubes and pbr_raster primitive windings differ).
    Front faces keep the nearest depth; back faces the farthest, so
    ``thickness_measured = back - front`` is the real slab depth
    along the view axis where both cover the pixel (NaN elsewhere).
    Perspective-correct interpolation throughout.
    """
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    nor = np.asarray(normals, dtype=float).reshape(-1, 3)
    idx = np.asarray(indices, dtype=int).reshape(-1, 3)
    width, height = int(width), int(height)
    eye, right, up, fwd = camera.basis()
    tan_half = math.tan(math.radians(camera.fov_deg) / 2)
    aspect = width / height
    rel = pos - eye
    vx, vy, vz = rel @ right, rel @ up, rel @ fwd

    front_depth = np.full((height, width), np.inf)
    back_depth = np.full((height, width), -np.inf)
    normal = np.zeros((height, width, 3))
    world_pos = np.zeros((height, width, 3))

    for tri in idx:
        z = vz[tri]
        if np.any(z < 0.05):
            continue            # near-plane straddle: skip (documented)
        sx = (vx[tri] / (z * tan_half * aspect) * 0.5 + 0.5) * width
        sy = (0.5 - vy[tri] / (z * tan_half) * 0.5) * height
        area = ((sx[1] - sx[0]) * (sy[2] - sy[0])
                - (sx[2] - sx[0]) * (sy[1] - sy[0]))
        if abs(area) < 1e-12:
            continue
        is_front = float(nor[tri].mean(axis=0)
                         @ (eye - pos[tri].mean(axis=0))) > 0
        x0 = max(0, int(sx.min())); x1 = min(width - 1, int(sx.max()) + 1)
        y0 = max(0, int(sy.min())); y1 = min(height - 1, int(sy.max()) + 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5,
                             np.arange(y0, y1 + 1) + 0.5)
        w0 = ((sx[1] - gx) * (sy[2] - gy)
              - (sx[2] - gx) * (sy[1] - gy)) / area
        w1 = ((sx[2] - gx) * (sy[0] - gy)
              - (sx[0] - gx) * (sy[2] - gy)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        inv_z = w0 / z[0] + w1 / z[1] + w2 / z[2]
        frag_z = 1.0 / np.maximum(inv_z, 1e-9)
        ys, xs = np.nonzero(inside)
        gyi, gxi = ys + y0, xs + x0
        frag = frag_z[inside]
        if is_front:                       # front face: nearest wins
            hit = frag < front_depth[gyi, gxi]
            if not hit.any():
                continue
            bary = np.stack([w0 / z[0], w1 / z[1], w2 / z[2]],
                            axis=-1) * frag_z[..., None]
            points = bary @ pos[tri]
            norms = bary @ nor[tri]
            norms /= np.maximum(
                np.linalg.norm(norms, axis=-1, keepdims=True), 1e-9)
            sel_y, sel_x = gyi[hit], gxi[hit]
            front_depth[sel_y, sel_x] = frag[hit]
            normal[sel_y, sel_x] = norms[inside][hit]
            world_pos[sel_y, sel_x] = points[inside][hit]
        else:                              # back face: farthest wins
            hit = frag > back_depth[gyi, gxi]
            if hit.any():
                back_depth[gyi[hit], gxi[hit]] = frag[hit]

    mask = np.isfinite(front_depth)
    measured = np.where(mask & (back_depth > front_depth),
                        back_depth - front_depth, np.nan)
    return {"mask": mask, "front_depth": front_depth,
            "back_depth": np.where(back_depth > -np.inf,
                                   back_depth, np.inf),
            "normal": normal, "world_pos": world_pos,
            "thickness_measured": measured,
            "eye": eye, "right": right, "up": up, "fwd": fwd,
            "tan_half": tan_half, "width": width, "height": height}


def _bilinear(img, xs, ys):
    h, w = img.shape[:2]
    x = np.clip(xs, 0.0, w - 1.001)
    y = np.clip(ys, 0.0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx)
               + img[y0 + 1, x0 + 1] * fx) * fy)


def _box_blur(img, radius):
    if radius < 1:
        return img
    k = 2 * radius + 1
    pad = np.pad(img, ((radius, radius), (radius, radius), (0, 0)),
                 mode="edge")
    c = np.cumsum(np.cumsum(pad, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0), (0, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


# ------------------------------------------------------------ the pass
def apply_wave16_refraction(bg_hdr, bg_depth, buffers, camera,
                            params=None, env=None,
                            sun_dir=(0.4, 0.6, 0.3),
                            sun_intensity=3.0):
    """Composite refracted liquid over a background HDR render.

    ``bg_hdr``/``bg_depth`` are the scene rendered *without* the
    liquid (``pbr_raster.render`` ``passes["hdr_pre_bloom"]`` and
    ``passes["depth"]``); ``buffers`` from
    :func:`rasterize_wave16_liquid` at the same resolution.
    Returns ``(hdr, stats, passes)``; passes carry per-pixel
    thickness / pressure / ior_eff / fresnel / offset_px (0 outside
    the liquid).  Pixels outside the mask are bit-identical to
    ``bg_hdr``; ``params.enabled=False`` returns it unchanged.
    """
    params = params or LiquidRefractionParams()
    bg_hdr = np.asarray(bg_hdr, dtype=float)
    bg_depth = np.asarray(bg_depth, dtype=float)
    height, width = bg_hdr.shape[:2]
    raw_mask = buffers["mask"]
    # Depth-test the liquid against the background: where a
    # foreground object is closer than the liquid front surface it
    # occludes the liquid and must stay untouched.
    occluded = raw_mask & np.isfinite(bg_depth) \
        & (bg_depth < buffers["front_depth"] - 0.02)
    mask = raw_mask & ~occluded
    passes = {name: np.zeros((height, width))
              for name in ("thickness", "pressure", "ior_eff",
                           "fresnel", "offset_px")}
    stats = {"enabled": params.enabled, "mask_pixels": int(mask.sum()),
             "raw_mask_pixels": int(raw_mask.sum()),
             "occluded_pixels": int(occluded.sum()),
             "mask_fraction": float(mask.mean()) if mask.size else 0.0}
    if not params.enabled or not mask.any():
        stats.update({"mean_offset_px": 0.0, "guarded_pixels": 0,
                      "mean_thickness_m": 0.0,
                      "mean_ior_eff": params.ior})
        return bg_hdr.copy(), stats, passes

    ys, xs = np.nonzero(mask)
    eye, right, up, fwd = (buffers["eye"], buffers["right"],
                           buffers["up"], buffers["fwd"])
    tan_half, aspect = buffers["tan_half"], width / height
    points = buffers["world_pos"][ys, xs]
    normals = buffers["normal"][ys, xs]
    front_depth = buffers["front_depth"][ys, xs]
    incident = points - eye
    incident /= np.maximum(
        np.linalg.norm(incident, axis=1, keepdims=True), 1e-12)
    # Marching-cubes normals point outward; flip any that face away
    # (silhouette interpolation) so Snell/Fresnel stay well-posed.
    facing = -np.einsum("ij,ij->i", incident, normals)
    normals = np.where((facing < 0)[:, None], -normals, normals)
    cos_i = np.clip(np.abs(facing), 0.0, 1.0)

    # Hydrostatic pressure at the front surface -> per-pixel IOR.
    surface_y = float(np.percentile(points[:, 1], 99))
    depth_below = np.maximum(surface_y - points[:, 1], 0.0)
    pressure = hydrostatic_pressure(depth_below, params.density,
                                    9.81, params.pressure_pa)
    ior_eff = params.ior_at_pressure(pressure)

    refracted, tir = snell_refract(incident, normals, 1.0 / ior_eff)
    fresnel = fresnel_dielectric(cos_i, ior_eff)
    fresnel = np.where(tir, 1.0, fresnel)

    measured = buffers["thickness_measured"][ys, xs]
    has_measured = np.isfinite(measured)
    # View-axis depth difference -> path along the refracted ray.
    path = np.where(has_measured,
                    measured / np.maximum(
                        np.abs(refracted @ fwd), 0.2),
                    params.thickness)
    path = np.clip(path, 0.0, 5.0)

    def project(sample_points):
        rel = sample_points - eye
        vz = np.maximum(rel @ fwd, 0.05)
        sx = ((rel @ right) / (vz * tan_half * aspect) * 0.5 + 0.5) * width
        sy = (0.5 - (rel @ up) / (vz * tan_half) * 0.5) * height
        return sx, sy

    # Thin-slab exit: travel `thickness` along the refracted ray.
    exit_points = points + refracted * params.thickness
    sample_x, sample_y = project(exit_points)

    # Depth guard: never sample a foreground object through liquid.
    guarded = np.zeros(len(xs), dtype=bool)
    for _ in range(5):
        ix = np.clip(sample_x.astype(int), 0, width - 1)
        iy = np.clip(sample_y.astype(int), 0, height - 1)
        sampled_depth = bg_depth[iy, ix]
        bad = np.isfinite(sampled_depth) \
            & (sampled_depth < front_depth - 0.02)
        if not bad.any():
            break
        guarded |= bad
        sample_x = np.where(bad, 0.5 * (sample_x + xs + 0.5), sample_x)
        sample_y = np.where(bad, 0.5 * (sample_y + ys + 0.5), sample_y)

    offset_px = np.hypot(sample_x - (xs + 0.5), sample_y - (ys + 0.5))

    # Transmitted sample: sharp + roughness-blurred, optional
    # per-channel dispersion split around the central offset.
    # _bilinear takes array-index coordinates; screen coordinates
    # have pixel centres at +0.5, hence the -0.5 shift.
    blur_radius = int(round(params.roughness * 24))
    blurred = _box_blur(bg_hdr, blur_radius) if blur_radius >= 1 \
        else bg_hdr
    mix = min(1.0, params.roughness * 2.5)
    if params.dispersion > 0:
        transmitted = np.empty((len(xs), 3))
        for channel, scale in enumerate(
                (1.0 + params.dispersion, 1.0,
                 1.0 - params.dispersion)):
            cx = xs + 0.5 + (sample_x - xs - 0.5) * scale
            cy = ys + 0.5 + (sample_y - ys - 0.5) * scale
            sharp = _bilinear(bg_hdr, cx - 0.5, cy - 0.5)[:, channel]
            soft = _bilinear(blurred, cx - 0.5, cy - 0.5)[:, channel]
            transmitted[:, channel] = sharp * (1 - mix) + soft * mix
    else:
        transmitted = (_bilinear(bg_hdr, sample_x - 0.5,
                                 sample_y - 0.5) * (1 - mix)
                       + _bilinear(blurred, sample_x - 0.5,
                                   sample_y - 0.5) * mix)
    transmitted = transmitted * beer_lambert(
        path, params.attenuation_coeff())

    # Reflection: env prefilter (or sky-ish fallback) + sun glint.
    refl_dir = incident - 2.0 * np.einsum(
        "ij,ij->i", incident, normals)[:, None] * normals
    if env is not None:
        reflection = env.sample_prefiltered(
            refl_dir, np.full(len(xs), params.roughness))
    else:
        t = np.clip(refl_dir[:, 1:2], 0.0, 1.0)
        reflection = (np.array([0.52, 0.60, 0.72]) * (1 - t)
                      + np.array([0.07, 0.17, 0.45]) * t)
    sun = np.asarray(sun_dir, dtype=float)
    sun = sun / max(np.linalg.norm(sun), 1e-12)
    shininess = 40.0 + 600.0 * (1.0 - params.roughness) ** 2
    glint = (np.clip(refl_dir @ sun, 0.0, 1.0) ** shininess) \
        * sun_intensity
    reflection = reflection + glint[:, None] * np.array([1.0, 0.95, 0.88])

    colour = transmitted * (1.0 - fresnel)[:, None] \
        + reflection * fresnel[:, None]
    hdr = bg_hdr.copy()
    hdr[ys, xs] = colour

    passes["thickness"][ys, xs] = path
    passes["pressure"][ys, xs] = pressure
    passes["ior_eff"][ys, xs] = ior_eff
    passes["fresnel"][ys, xs] = fresnel
    passes["offset_px"][ys, xs] = offset_px
    stats.update({
        "mean_offset_px": float(offset_px.mean()),
        "p95_offset_px": float(np.percentile(offset_px, 95)),
        "max_offset_px": float(offset_px.max()),
        "guarded_pixels": int(guarded.sum()),
        "guarded_fraction": float(guarded.mean()),
        "tir_pixels": int(tir.sum()),
        "measured_thickness_fraction": float(has_measured.mean()),
        "mean_thickness_m": float(path.mean()),
        "p95_thickness_m": float(np.percentile(path, 95)),
        "mean_fresnel": float(fresnel.mean()),
        "mean_ior_eff": float(ior_eff.mean()),
        "ior_eff_min": float(ior_eff.min()),
        "ior_eff_max": float(ior_eff.max()),
        "pressure_pa_min": float(pressure.min()),
        "pressure_pa_max": float(pressure.max()),
        "mean_transmittance": float(
            beer_lambert(path, params.attenuation_coeff()).mean()),
    })
    return hdr, stats, passes
