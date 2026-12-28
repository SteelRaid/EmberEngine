"""pathtrace: a tiny CPU path tracer: spheres, planes, triangle meshes.

Stdlib only.

    from pathtrace import default_scene, Camera, render, save_png
    img = render(default_scene(), Camera(eye=(4.2, -6.5, 3.0),
                                         target=(0, 0, 0.8)),
                 width=192, height=108, spp=16, denoise_image=True)
    img = render(scene, cam, spp=8, denoiser="balanced")  # a-trous + AOVs

Triangle meshes (wave 4) -- any indexed mesh drops straight in, including
a formats.Model from load_model() (OBJ/glTF/STL/...), curves.MeshData or
scene_graph.IndexedMesh (all are just .vertices + .faces):

    from pathtrace import Scene, TriangleMesh, uv_sphere_mesh, box_mesh
    mesh = TriangleMesh.from_model(load_model("teapot.obj"),
                                   material="#b87333")   # smooth if normals
    scene = Scene(meshes=[mesh, uv_sphere_mesh((2, 0, 1), 1.0)],
                  planes=[Plane()])     # BVH over spheres+triangles
    save_png(img, "proof/pathtrace.png")
    print(img.elapsed_ms, "ms")

Or from the shell (writes proof/pathtrace.png under the current folder):

    python pathtrace.py --width 192 --height 108 --spp 16

Conventions match ashen_easy: metres, Z-up, ground plane at z=0.
Colours are linear RGB tuples in 0..1 (or '#rrggbb' for material albedo).

What it is: Monte Carlo path tracing with cosine-weighted diffuse bounces,
roughness-jittered specular reflection, Schlick Fresnel, a GGX-flavoured
direct-sun term with shadow rays, emissive materials, a sky gradient, a
median-split BVH over spheres AND mesh triangles in one tree ("BVH-lite":
planes are infinite, so the few of them are tested directly; triangles use
Moeller-Trumbore with barycentric smooth-normal/UV interpolation), and a
simple 3x3 bilateral denoise. benchmark_bvh() times BVH vs brute force on
the same rays and checks both return identical hits.

Advanced quality (wave: MIS / glass / caustics / volumetrics / adaptive):
  * Glass/IOR: Material(transmission=1, ior=1.5) or Material.glass() --
    exact dielectric Fresnel chooses reflect vs Snell refract per bounce,
    total internal reflection, rough (frosted) refraction jitter, Beer
    absorption while inside (absorption= per-metre RGB coefficients).
    Glass casts a tinted, attenuated shadow (straight-through approx).
  * MIS: power-heuristic multiple importance sampling between BSDF
    sampling and light sampling, for emissive-sphere area lights
    (next-event estimation, chosen by emitted power, sampled by
    uniform solid-angle cone toward the sphere -- no samples wasted
    on the back face; uniform-area fallback when inside the light)
    and for the HDRI
    environment (importance pdf vs diffuse pdf). render(mis=False)
    restores the old bounce-only emissive / suppressed-env-miss estimator
    for A/B noise comparisons at equal spp.
  * Caustics: the sun is a real disc in sky() (Scene sun_angle_deg,
    radiance = sun_power / disc solid angle), so diffuse -> glass ->
    sun-disc and diffuse -> glass -> emissive-lamp paths focus light on
    floors for real. They are high-variance: use high spp / adaptive.
    render(caustics=False) kills diffuse->dielectric->light paths and
    makes glass cast a full shadow (Blender-style toggle, for A/B).
  * Volumetrics: Scene(medium=Medium(density=0.05, anisotropy=0.3)) --
    homogeneous participating medium, free-flight (delta-tracking)
    sampling, Henyey-Greenstein phase, sun in-scattering with shadow
    transmittance through surfaces + medium. Optional box= bounds the
    fog; unbounded medium caps sky segments at Medium.sky_distance.
  * Ray visibility + light path (wave 9, Blender Cycles panel names):
    Sphere/Plane/Triangle/TriangleMesh(ray_visibility=RayVisibility(
    camera=False)) hides an object from camera rays only -- it still
    casts shadows and appears in diffuse/glossy/transmission/scatter
    bounces (RayVisibility.shadow_only() is the classic shadow catcher
    occluder; .without('shadow') removes its shadow only). Bounce caps
    per lobe: render(..., light_path=LightPath(diffuse=0, glossy=2,
    transmission=8, volume=1)) or Scene(light_path=...); total=None
    keeps render(max_depth=) as the overall cap, LightPath.direct_only()
    is direct light only. Non-default visibility / light-path renders
    run on the Python path (Rust has no visibility slots yet);
    Image.backend says who rendered, backend='rust' raises instead.
  * Adaptive sampling: render(spp=256, adaptive=True,
    adaptive_threshold=0.02) stops each pixel once its luminance
    standard error is under threshold*(mean+0.05) (after
    adaptive_min_spp); Image.sample_counts / mean_spp report the spend.
  * render(workers=4) splits rows over processes; per-pixel seeds make
    the result bit-identical to workers=1. psnr(a, b) compares two
    renders (display-referred, tonemapped) against a high-spp reference.

Light passes (wave16): render(..., return_passes=True) also fills
Image.passes with diffuse/glossy/transmission/volume/emission/
environment linear RGB passes (PASS_NAMES; each an array('d') of
flat row-major RGB triples, len == width*height*3 -- compact, so a
720p pass set is ~130 MB not ~800 MB of tuples) accumulated in the
same samples as the beauty, so sum(passes) == beauty per pixel
(clamp scales passes per channel to match the clamped beauty).
Attribution is Cycles-collapsed: direct light at the primary vertex
splits diffuse vs glossy (SSS counts diffuse, sheen/coat/specular
glossy; HDRI/area-light NEE is diffuse), emission seen by the camera
is emission, a camera miss is environment, volume in-scatter is
volume, and everything gathered after the first bounce belongs to
that first bounce's lobe (diffuse/glossy/transmission/volume --
i.e. direct+indirect collapsed by first lobe, no separate
direct/indirect split). Passes are raw (pre-denoise) and Python-path
only: backend='rust' + return_passes raises, auto falls back.

Denoiser hook: render(..., denoiser="fast"|"balanced"|"high") runs
the edge-aware a-trous filter from denoiser.py on the noisy frame,
guided by albedo/normal/depth AOVs (render_aovs(); primary rays run
in Rust when available). denoiser=<callable> is a custom hook called
as hook(image, aovs) -> Image | pixel list. The old denoise_image=True
3x3 bilateral stays for numpy-free use; the two cannot combine.

Rust hot path: BVH build/traversal (16-bin SAH, near-child-first,
any-hit occlusion, batched intersect_batch()), ray/sphere/triangle/plane
intersection and the whole render loop also exist in Rust
(rust/ashen_pathtrace/, std-only, C ABI via ctypes -- no PyO3/maturin).
If the shared library is present (_ashen_pathtrace.so beside this file,
or rust/ashen_pathtrace/target/release/, or $ASHEN_PATHTRACE_LIB) it is
used automatically; the Python API and results are the same (hit
distances agree to <1e-9; the Rust RNG is CPython's MT19937 with
the same seeding/consumption order, so same-seed renders match the
Python backend to float rounding). Force a side with Scene(..., backend="rust"|
"python"|"auto"), render(..., backend=...), or the
ASHEN_PATHTRACE_BACKEND env var. backend_info() reports what loaded;
benchmark_rust_vs_python() measures both. Build it with:
    cd rust/ashen_pathtrace && cargo build --release
    cp target/release/libashen_pathtrace.so ../../_ashen_pathtrace.so
Glass/transmission, MIS area lights, volumetrics, sun disc, adaptive
sampling and the per-sample firefly clamp are ported too. Textured materials and HDRI
environments still render on the Python
path (their intersect/occlusion rays still go through Rust).

Honest limits:
  * Python fallback: fine for proofs/thumbnails, far too slow for
    production frames. Measured on the (CPU-throttled) dev VM:
    192x108, 16 spp, depth 4, denoised = ~983k rays; see benchmark()
    for your machine's ms. With the Rust library built, the same
    render is orders of magnitude faster (benchmark_rust_vs_python).
  * Spheres, infinite planes and triangle meshes. Textures ARE sampled:
    Material(texture=, roughness_texture=, bump_texture=, normal_texture=)
    with sphere/plane/mesh UVs (textures.py Texture objects, duck-typed
    via sample_linear). HDRI environment:
    Scene(environment=textures.load_environment('sky.hdr')) -- background,
    reflections and diffuse light via importance-sampled next-event
    estimation; Scene(world=<lights.WorldSpec>) builds a sky env + sun disc.
    Only emissive SPHERES are MIS area lights; emissive meshes/planes
    still light only when a bounce hits them. Volumetric in-scattering
    samples the sun only (no env/area-light NEE inside the medium).
    Caustics are plain path-traced (no photon mapping / guiding), so a
    clean caustic needs hundreds of spp -- that is the honest price.
  * "PBR-ish", not energy-exact: the diffuse/specular split and the sun
    term are approximations chosen to look right at low sample counts.
  * The BVH only pays off with many primitives; below 8 spheres+triangles
    brute force is used automatically (force either way use_bvh=True/False).
    One material per TriangleMesh (split multi-material models per slot);
    mesh triangles are double-sided unless double_sided=False.
  * Denoise is a colour bilateral blur: it softens noise and fine detail
    alike. More samples beat it every time.
"""
from __future__ import annotations

import argparse
from array import array
import math
import os
import random
import struct
import time
import zlib
from dataclasses import dataclass, field, replace as _dc_replace

__all__ = [
    "Material", "Sphere", "Plane", "Triangle", "TriangleMesh", "Mesh",
    "RayVisibility", "LightPath", "RAY_KINDS",
    "box_mesh", "uv_sphere_mesh", "Camera", "Scene", "Hit", "Image",
    "Medium", "BVH", "render", "denoise", "save_png", "save_exr",
    "tonemap_byte", "benchmark",
    "benchmark_bvh", "default_scene", "mesh_scene", "advanced_scene",
    "render_aovs", "fresnel_schlick", "ggx_distribution",
    "fresnel_dielectric",
    "reflect_direction", "refract_direction", "mis_weight", "hg_phase",
    "psnr", "mse", "backend_info", "benchmark_rust_vs_python",
    "PASS_NAMES",
]

PASS_NAMES = ("diffuse", "glossy", "transmission", "volume",
              "emission", "environment")

Vec3 = tuple  # (x, y, z) floats; tuples keep the inner loop allocation-light
_EPS = 1e-4


# --------------------------------------------------------------------------
# Small vector helpers (tuples, no classes -- speed)
# --------------------------------------------------------------------------
def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _norm(a):
    n = math.sqrt(_dot(a, a))
    if n == 0.0 or not math.isfinite(n):
        raise ValueError(f"cannot normalise {a!r}. Fix: use a non-zero vector, "
                         "e.g. direction=(-0.4, -0.3, 1.0).")
    return (a[0] / n, a[1] / n, a[2] / n)


def _vec3(value, what, example):
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be three numbers, got {value!r}. "
                         f"Example: {example}.") from None
    if len(items) != 3 or not all(math.isfinite(v) for v in items):
        raise ValueError(f"{what} must be three finite numbers, got {value!r}. "
                         f"Example: {example}.")
    return items


def _colour(value, what="albedo"):
    """'#rrggbb' or (r, g, b) in 0..1 -> linear-ish RGB tuple.

    Hex is treated as sRGB and converted to linear; tuples are taken as
    already-linear values.
    """
    if isinstance(value, str):
        h = value.strip().lower().removeprefix("#")
        if len(h) != 6 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError(f"{what} hex must look like '#c0392b', got {value!r}.")
        srgb = tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        return tuple(c ** 2.2 for c in srgb)
    rgb = _vec3(value, what, f"{what}=(0.8, 0.2, 0.1)  # linear RGB, 0..1")
    if any(c < 0.0 or c > 1.0 for c in rgb):
        raise ValueError(f"{what} channels must be within 0..1, got {value!r}. "
                         "For HDR brightness use emission= instead.")
    return rgb


def _unit_interval(value, what):
    if not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0.0 <= value <= 1.0:
        raise ValueError(f"{what} must be a number 0..1, got {value!r}. "
                         f"Example: {what}=0.5.")
    return float(value)


# --------------------------------------------------------------------------
# Ray visibility + light-path bounce controls (wave 9)
# --------------------------------------------------------------------------
RAY_KINDS = ("camera", "diffuse", "glossy", "transmission", "scatter",
             "shadow")
_RAY_KIND_ALIASES = {"primary": "camera", "specular": "glossy",
                     "dielectric": "transmission", "volume": "scatter"}


def _ray_kind(value):
    kind = _RAY_KIND_ALIASES.get(value, value)
    if kind not in RAY_KINDS:
        raise ValueError(f"ray kind must be one of {RAY_KINDS}, got "
                         f"{value!r}. Example: ray_kind='shadow'.")
    return kind


@dataclass(frozen=True)
class RayVisibility:
    """Which ray kinds can see an object (Blender: Object > Visibility
    > Ray Visibility). All True = ordinary object.

    camera=False: invisible to the camera, still shadows/reflects
    (shadow-catcher occluder with shadow_only()). shadow=False: seen
    normally, casts no shadow. diffuse/glossy/transmission/scatter
    gate bounce rays of that lobe (scatter = volume-scattered rays).
    """
    camera: bool = True
    diffuse: bool = True
    glossy: bool = True
    transmission: bool = True
    scatter: bool = True
    shadow: bool = True

    def __post_init__(self):
        for kind in RAY_KINDS:
            value = getattr(self, kind)
            if not isinstance(value, bool):
                raise ValueError(f"ray visibility {kind} must be True or "
                                 f"False, got {value!r}. Example: "
                                 f"RayVisibility({kind}=False).")

    @property
    def is_default(self):
        return all(getattr(self, k) for k in RAY_KINDS)

    def visible_to(self, ray_kind):
        return getattr(self, _ray_kind(ray_kind))

    def without(self, *kinds):
        return _dc_replace(self, **{_ray_kind(k): False for k in kinds})

    def only(self, *kinds):
        keep = {_ray_kind(k) for k in kinds}
        return RayVisibility(**{k: k in keep for k in RAY_KINDS})

    @classmethod
    def all(cls):
        return cls()

    @classmethod
    def none(cls):
        return cls(**{k: False for k in RAY_KINDS})

    @classmethod
    def shadow_only(cls):
        """Invisible everywhere except shadow rays (shadow catcher)."""
        return cls().only("shadow")

    def to_dict(self):
        return {k: getattr(self, k) for k in RAY_KINDS}

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            raise ValueError(f"ray_visibility must be RayVisibility or "
                             f"dict, got {data!r}. Example: "
                             "ray_visibility={'camera': False}.")
        resolved = {}
        for key, value in data.items():
            kind = _RAY_KIND_ALIASES.get(key, key)
            if kind not in RAY_KINDS:
                raise ValueError(f"unknown ray kinds {[key]}; "
                                 f"use any of {RAY_KINDS} (aliases "
                                 f"{sorted(_RAY_KIND_ALIASES)}).")
            if kind in resolved:
                raise ValueError(f"ray visibility gives both {kind!r} "
                                 f"and its alias {key!r}; give one.")
            resolved[kind] = value
        return cls(**resolved)


def _as_ray_visibility(value):
    return RayVisibility() if value is None else RayVisibility.from_dict(value)


@dataclass(frozen=True)
class LightPath:
    """Per-lobe bounce caps (Blender: Render > Light Paths > Max
    Bounces). A path stops when its next bounce would exceed that
    lobe's cap or the total. total=None (default) leaves the overall
    cap to render(max_depth=); the lobe caps default high enough to
    never bind under the default max_depth=4, so LightPath() changes
    nothing. volume caps volume-scatter bounces.
    """
    total: object = None
    diffuse: int = 4
    glossy: int = 4
    transmission: int = 12
    volume: int = 4

    def __post_init__(self):
        for name in ("total", "diffuse", "glossy", "transmission", "volume"):
            value = getattr(self, name)
            if name == "total" and value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) \
                    or value < 0:
                raise ValueError(f"light_path {name} must be a whole "
                                 f"number >= 0, got {value!r}. "
                                 f"Example: LightPath({name}=2).")

    @property
    def is_default(self):
        return self == LightPath()

    def cap(self, lobe):
        """Bounce cap for a lobe name ('diffuse'|'glossy'|
        'transmission'|'volume'; aliases specular/dielectric/scatter)."""
        lobe = {"specular": "glossy", "dielectric": "transmission",
                "scatter": "volume"}.get(lobe, lobe)
        if lobe not in ("diffuse", "glossy", "transmission", "volume"):
            raise ValueError(f"unknown bounce lobe {lobe!r}; use diffuse, "
                             "glossy, transmission or volume.")
        return getattr(self, lobe)

    @classmethod
    def blender_default(cls):
        """Blender Cycles factory Max Bounces (volume 0 there)."""
        return cls(total=12, diffuse=4, glossy=4, transmission=12, volume=0)

    @classmethod
    def direct_only(cls):
        return cls(total=0, diffuse=0, glossy=0, transmission=0, volume=0)

    @classmethod
    def fast(cls):
        return cls(total=4, diffuse=2, glossy=2, transmission=4, volume=1)

    def to_dict(self):
        return {"total": self.total, "diffuse": self.diffuse,
                "glossy": self.glossy, "transmission": self.transmission,
                "volume": self.volume}

    @classmethod
    def from_dict(cls, data):
        if data is None or isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            raise ValueError(f"light_path must be LightPath or dict, got "
                             f"{data!r}. Example: "
                             "light_path={'diffuse': 0, 'glossy': 2}.")
        unknown = set(data) - {"total", "diffuse", "glossy",
                               "transmission", "volume"}
        if unknown:
            raise ValueError(f"unknown light_path keys {sorted(unknown)}; "
                             "use total/diffuse/glossy/transmission/volume.")
        return cls(**data)


# --------------------------------------------------------------------------
# Materials and geometry
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    """PBR-ish surface: albedo, roughness, metallic, emission (HDR ok).

    Texture slots (textures.Texture or any object with sample_linear(u, v)
    and width/height): ``texture`` multiplies albedo, ``roughness_texture``
    multiplies roughness, ``bump_texture`` perturbs the normal by its
    luminance gradient (bump_strength), ``normal_texture`` is tangent-space
    (normal_strength). Sphere UVs are spherical, plane UVs are world-space
    (Plane.uv_scale tiles per metre); the texture's own UV transform,
    wrap and filter apply inside sample_linear.

    ``shader_graph`` (a materials.MaterialNodeGraph, duck-typed via
    evaluate_surface(context)/compile(context)) is evaluated at EVERY
    hit with that hit's uv/point/object/generated/normal/tangent/view,
    so TexCoord/Mapping/Image/Noise/Voronoi/ColorRamp/Math/Bump/
    NormalMap nodes shade per pixel.  The graph's PrincipledParams
    override albedo/roughness/metallic/emission/lobes and the shading
    normal; texture slots then apply on top.  Graph materials render
    on the Python path (like textured materials).
    """
    albedo: object = (0.8, 0.8, 0.8)
    roughness: float = 0.8
    metallic: float = 0.0
    emission: object = (0.0, 0.0, 0.0)
    texture: object = None
    roughness_texture: object = None
    bump_texture: object = None
    bump_strength: float = 1.0
    normal_texture: object = None
    normal_strength: float = 1.0
    # Principled lobes (materials.PrincipledParams.pathtrace_kwargs()):
    # subsurface wrap+backscatter, clearcoat GGX layer, sheen fabric rim,
    # anisotropy highlight stretch, specular tint F0, thin-film hue shift.
    # All default 0 = previous shading exactly.
    subsurface: float = 0.0
    subsurface_color: object = (0.85, 0.35, 0.2)
    subsurface_radius: tuple = (1.0, 0.35, 0.2)
    coat: float = 0.0
    coat_roughness: float = 0.08
    sheen: float = 0.0
    sheen_color: object = (1.0, 1.0, 1.0)
    sheen_roughness: float = 0.5
    anisotropy: float = 0.0
    specular_tint: float = 0.0
    thin_film: float = 0.0
    thin_film_thickness_nm: float = 400.0
    # Glass/dielectric: transmission mixes a dielectric lobe (exact
    # Fresnel reflect vs Snell refract, TIR) against the opaque lobes
    # above. ior 1.5 = glass, 1.33 = water, 2.4 = diamond. albedo tints
    # refracted light; absorption is Beer coefficients per metre inside
    # the material (applied over the inside segment on exit).
    transmission: float = 0.0
    ior: float = 1.5
    absorption: object = (0.0, 0.0, 0.0)
    # wave10 shader nodes: Transparent (alpha<1 pass-through, tinted),
    # Holdout (holdout=1 terminates the path: transparent hole), and
    # interior Volume (density>0 marches the chord inside a closed
    # primitive; sigma_s=density*volume_color,
    # sigma_a=density*(1-volume_absorption_color)).
    alpha: float = 1.0
    transparent_color: object = (1.0, 1.0, 1.0)
    holdout: float = 0.0
    volume_density: float = 0.0
    volume_color: object = (1.0, 1.0, 1.0)
    volume_anisotropy: float = 0.0
    volume_absorption_color: object = (1.0, 1.0, 1.0)
    volume_emission_color: object = (0.0, 0.0, 0.0)
    volume_emission_strength: float = 0.0
    volume_blackbody_intensity: float = 0.0
    volume_blackbody_tint: object = (1.0, 1.0, 1.0)
    volume_temperature: float = 1000.0
    shader_graph: object = None   # materials.MaterialNodeGraph (per-hit)
    # wave25 BSDF-library wiring (opt-in; defaults = legacy estimator,
    # bit-identical Rust parity): diffuse_model lambert|burley|oren_nayar,
    # specular_model legacy (jittered mirror) | ggx_vndf (Heitz VNDF
    # sample/pdf + Smith G). conductor_eta/k = complex IOR (exact
    # conductor_fresnel instead of Schlick), e.g. gold eta=(0.17,0.35,1.5)
    # k=(3.1,2.4,1.9). Non-default models render on the Python loop.
    diffuse_model: str = "lambert"
    specular_model: str = "legacy"
    conductor_eta: object = None
    conductor_k: object = None

    @classmethod
    def glass(cls, tint=(1.0, 1.0, 1.0), *, ior=1.5, roughness=0.0,
              absorption=(0.0, 0.0, 0.0)):
        """Clear/tinted glass in one call: Material.glass('#a8d8b9')."""
        return cls(albedo=tint, roughness=roughness, transmission=1.0,
                   ior=ior, absorption=absorption)

    @classmethod
    def transparent(cls, tint=(1.0, 1.0, 1.0)):
        """Transparent BSDF: rays pass straight through, tinted."""
        return cls(albedo=tint, alpha=0.0, transparent_color=tint)

    @classmethod
    def holdout_shader(cls):
        """Holdout shader: path terminates, leaving a transparent hole."""
        return cls(holdout=1.0)

    @classmethod
    def volume(cls, density=1.0, color=(1.0, 1.0, 1.0), *,
               anisotropy=0.0, absorption_color=(1.0, 1.0, 1.0),
               emission_color=(0.0, 0.0, 0.0), emission_strength=0.0,
               blackbody_intensity=0.0, blackbody_tint=(1.0, 1.0, 1.0),
               temperature=1000.0):
        """Principled Volume interior for a closed primitive."""
        return cls(alpha=0.0, volume_density=density, volume_color=color,
                   volume_anisotropy=anisotropy,
                   volume_absorption_color=absorption_color,
                   volume_emission_color=emission_color,
                   volume_emission_strength=emission_strength,
                   volume_blackbody_intensity=blackbody_intensity,
                   volume_blackbody_tint=blackbody_tint,
                   volume_temperature=temperature)

    def __post_init__(self):
        object.__setattr__(self, "albedo", _colour(self.albedo))
        object.__setattr__(self, "roughness",
                           _unit_interval(self.roughness, "roughness"))
        object.__setattr__(self, "metallic",
                           _unit_interval(self.metallic, "metallic"))
        em = _vec3(self.emission, "emission", "emission=(3.0, 2.6, 2.0)")
        if any(c < 0.0 for c in em):
            raise ValueError(f"emission channels must be >= 0, got {self.emission!r}.")
        object.__setattr__(self, "emission", em)
        for slot in ("texture", "roughness_texture", "bump_texture",
                     "normal_texture"):
            tex = getattr(self, slot)
            if tex is not None and not hasattr(tex, "sample_linear"):
                raise ValueError(
                    f"Material {slot} must be a textures.Texture (or have "
                    f"sample_linear(u, v)), got {tex!r}. Example: "
                    f"Material(texture=textures.checker(squares=8)).")
        for name in ("bump_strength", "normal_strength"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{name} must be a finite number, got {v!r}.")
            object.__setattr__(self, name, float(v))
        for name in ("subsurface", "coat", "coat_roughness", "sheen",
                     "sheen_roughness", "anisotropy", "specular_tint",
                     "thin_film"):
            object.__setattr__(self, name,
                               _unit_interval(getattr(self, name), name))
        object.__setattr__(self, "subsurface_color",
                           _colour(self.subsurface_color, "subsurface_color"))
        object.__setattr__(self, "sheen_color",
                           _colour(self.sheen_color, "sheen_color"))
        radius = _vec3(self.subsurface_radius, "subsurface_radius",
                       "subsurface_radius=(1.0, 0.35, 0.2)")
        if any(r < 0.0 or r > 4.0 for r in radius):
            raise ValueError("subsurface_radius channels must be within 0..4.")
        object.__setattr__(self, "subsurface_radius", radius)
        if not isinstance(self.thin_film_thickness_nm, (int, float)) \
                or not math.isfinite(self.thin_film_thickness_nm) \
                or self.thin_film_thickness_nm <= 0:
            raise ValueError("thin_film_thickness_nm must be > 0, e.g. 400.")
        object.__setattr__(self, "thin_film_thickness_nm",
                           float(self.thin_film_thickness_nm))
        object.__setattr__(self, "transmission",
                           _unit_interval(self.transmission, "transmission"))
        if not isinstance(self.ior, (int, float)) \
                or not math.isfinite(self.ior) or not 1.0 <= self.ior <= 3.0:
            raise ValueError(f"ior must be within 1.0..3.0, got {self.ior!r}. "
                             "Glass=1.5, water=1.33, diamond=2.4.")
        object.__setattr__(self, "ior", float(self.ior))
        absorption = _vec3(self.absorption, "absorption",
                           "absorption=(0.1, 0.02, 0.02)  # per metre")
        if any(c < 0.0 for c in absorption):
            raise ValueError(f"absorption channels must be >= 0, "
                             f"got {self.absorption!r}.")
        object.__setattr__(self, "absorption", absorption)
        object.__setattr__(self, "alpha",
                           _unit_interval(self.alpha, "alpha"))
        object.__setattr__(self, "holdout",
                           _unit_interval(self.holdout, "holdout"))
        for _f in ("transparent_color", "volume_color",
                   "volume_absorption_color", "volume_emission_color",
                   "volume_blackbody_tint"):
            object.__setattr__(self, _f, _colour(getattr(self, _f), _f))
        for _f in ("volume_density", "volume_emission_strength",
                   "volume_blackbody_intensity"):
            _v = getattr(self, _f)
            if not isinstance(_v, (int, float)) or not math.isfinite(_v) \
                    or _v < 0:
                raise ValueError(f"{_f} must be a finite number >= 0, "
                                 f"got {_v!r}.")
            object.__setattr__(self, _f, float(_v))
        if not isinstance(self.volume_anisotropy, (int, float)) or not \
                -0.999 <= self.volume_anisotropy <= 0.999:
            raise ValueError("volume_anisotropy must be in [-0.999, 0.999], "
                             f"got {self.volume_anisotropy!r}.")
        object.__setattr__(self, "volume_anisotropy",
                           float(self.volume_anisotropy))
        if not isinstance(self.volume_temperature, (int, float)) or not \
                100.0 <= self.volume_temperature <= 40000.0:
            raise ValueError("volume_temperature must be in [100, 40000] K, "
                             f"got {self.volume_temperature!r}.")
        object.__setattr__(self, "volume_temperature",
                           float(self.volume_temperature))
        for _name, _choices in (("diffuse_model",
                                 ("lambert", "burley", "oren_nayar")),
                                ("specular_model", ("legacy", "ggx_vndf"))):
            _v = str(getattr(self, _name)).lower()
            if _v not in _choices:
                raise ValueError(f"{_name} must be one of {_choices}, "
                                 f"got {getattr(self, _name)!r}.")
            object.__setattr__(self, _name, _v)
        if (self.conductor_eta is None) != (self.conductor_k is None):
            raise ValueError("conductor_eta and conductor_k go together "
                             "(complex IOR), e.g. gold eta=(0.17,0.35,1.5) "
                             "k=(3.1,2.4,1.9).")
        if self.conductor_eta is not None:
            for _name in ("conductor_eta", "conductor_k"):
                _v = _vec3(getattr(self, _name), _name,
                           f"{_name}=(0.17, 0.35, 1.5)")
                if any(c < 0.0 for c in _v):
                    raise ValueError(f"{_name} channels must be >= 0.")
                object.__setattr__(self, _name, _v)
        if self.shader_graph is not None and not (
                hasattr(self.shader_graph, "evaluate_surface")
                or hasattr(self.shader_graph, "compile")):
            raise ValueError(
                "Material shader_graph must be a "
                "materials.MaterialNodeGraph (evaluate_surface/compile), "
                f"got {self.shader_graph!r}. Example: Material("
                "shader_graph=materials.procedural_graph_preset("
                "'noise_ramp_bump')).")


def _as_material(value):
    if isinstance(value, Material):
        return value
    if isinstance(value, dict):
        return Material(**value)
    return Material(albedo=value)  # tuple or '#hex'


@dataclass(frozen=True)
class Sphere:
    center: Vec3
    radius: float
    material: object = field(default_factory=Material)
    ray_visibility: object = None   # RayVisibility | dict | None (all)

    def __post_init__(self):
        object.__setattr__(self, "center",
                           _vec3(self.center, "sphere center", "center=(0, 0, 1)"))
        if not isinstance(self.radius, (int, float)) \
                or not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError(f"sphere radius must be positive, got {self.radius!r}. "
                             "Example: Sphere((0, 0, 1), radius=1.0).")
        object.__setattr__(self, "radius", float(self.radius))
        object.__setattr__(self, "material", _as_material(self.material))
        object.__setattr__(self, "ray_visibility",
                           _as_ray_visibility(self.ray_visibility))

    @property
    def centroid(self):
        return self.center

    @property
    def bounds(self):
        r = self.radius
        return (tuple(c - r for c in self.center),
                tuple(c + r for c in self.center))


@dataclass(frozen=True)
class Plane:
    """Infinite plane. checker=(colour2, scale) gives a two-tone floor."""
    point: Vec3 = (0.0, 0.0, 0.0)
    normal: Vec3 = (0.0, 0.0, 1.0)
    material: object = field(default_factory=Material)
    checker: object = None
    uv_scale: float = 0.5        # texture tiles per metre (world-space UV)
    ray_visibility: object = None

    def __post_init__(self):
        object.__setattr__(self, "point",
                           _vec3(self.point, "plane point", "point=(0, 0, 0)"))
        object.__setattr__(self, "normal", _norm(
            _vec3(self.normal, "plane normal", "normal=(0, 0, 1)")))
        object.__setattr__(self, "material", _as_material(self.material))
        if self.checker is not None:
            try:
                colour2, scale = self.checker
            except (TypeError, ValueError):
                raise ValueError("checker must be (colour2, scale), e.g. "
                                 "checker=('#333333', 1.0).") from None
            if not isinstance(scale, (int, float)) or scale <= 0:
                raise ValueError(f"checker scale must be positive, got {scale!r}.")
            object.__setattr__(self, "checker",
                               (_colour(colour2, "checker colour"), float(scale)))
        if not isinstance(self.uv_scale, (int, float)) or self.uv_scale <= 0:
            raise ValueError(f"plane uv_scale must be > 0, got {self.uv_scale!r}.")
        object.__setattr__(self, "uv_scale", float(self.uv_scale))
        object.__setattr__(self, "ray_visibility",
                           _as_ray_visibility(self.ray_visibility))

    def albedo_at(self, p):
        if self.checker is None:
            return self.material.albedo
        colour2, scale = self.checker
        cell = math.floor(p[0] / scale) + math.floor(p[1] / scale)
        return self.material.albedo if cell % 2 == 0 else colour2


def _uv2(value, what):
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be two numbers, got {value!r}. "
                         f"Example: {what}=(0.25, 0.75).") from None
    if len(items) != 2 or not all(math.isfinite(v) for v in items):
        raise ValueError(f"{what} must be two finite numbers, got {value!r}.")
    return items


@dataclass(frozen=True)
class Triangle:
    """One triangle. normals/uvs are per-corner triples, or None.

    Winding sets the geometric (flat) normal. double_sided=True (default,
    like Sphere/Plane here) shades back faces with a flipped normal;
    False culls them (closed meshes: faster, correct inside view).
    """
    v0: Vec3
    v1: Vec3
    v2: Vec3
    material: object = field(default_factory=Material)
    normals: object = None       # (n0, n1, n2) smooth shading normals
    uvs: object = None           # ((u,v), (u,v), (u,v))
    double_sided: bool = True
    ray_visibility: object = None
    # Precomputed for the inner loop / BVH (not constructor args).
    _e1: Vec3 = field(init=False, repr=False, compare=False)
    _e2: Vec3 = field(init=False, repr=False, compare=False)
    _normal: Vec3 = field(init=False, repr=False, compare=False)
    centroid: Vec3 = field(init=False, repr=False, compare=False)
    bounds: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        vs = [_vec3(v, f"triangle v{i}", "v0=(0, 0, 0), v1=(1, 0, 0), "
                    "v2=(0, 1, 0)") for i, v in
              enumerate((self.v0, self.v1, self.v2))]
        for name, v in zip(("v0", "v1", "v2"), vs):
            object.__setattr__(self, name, v)
        e1, e2 = _sub(vs[1], vs[0]), _sub(vs[2], vs[0])
        cross = _cross(e1, e2)
        area2 = math.sqrt(_dot(cross, cross))
        if area2 < 1e-14:
            raise ValueError(
                f"triangle {vs} is degenerate (zero area). Fix: use three "
                "non-collinear, distinct vertices.")
        object.__setattr__(self, "_e1", e1)
        object.__setattr__(self, "_e2", e2)
        object.__setattr__(self, "_normal", _mul(cross, 1.0 / area2))
        object.__setattr__(self, "centroid",
                           tuple(sum(v[a] for v in vs) / 3.0 for a in range(3)))
        pad = 1e-6  # flat triangles still need a slab the ray can cross
        object.__setattr__(self, "bounds", (
            tuple(min(v[a] for v in vs) - pad for a in range(3)),
            tuple(max(v[a] for v in vs) + pad for a in range(3))))
        object.__setattr__(self, "material", _as_material(self.material))
        if self.normals is not None:
            try:
                ns = tuple(_norm(_vec3(n, "triangle normal",
                                       "normals=((0,0,1),)*3"))
                           for n in self.normals)
            except TypeError:
                raise ValueError("triangle normals must be three vectors, "
                                 f"got {self.normals!r}.") from None
            if len(ns) != 3:
                raise ValueError(f"triangle normals must be three vectors, "
                                 f"got {len(ns)}.")
            object.__setattr__(self, "normals", ns)
        if self.uvs is not None:
            try:
                uvs = tuple(_uv2(uv, "triangle uv") for uv in self.uvs)
            except TypeError:
                raise ValueError("triangle uvs must be three (u, v) pairs, "
                                 f"got {self.uvs!r}.") from None
            if len(uvs) != 3:
                raise ValueError(f"triangle uvs must be three (u, v) pairs, "
                                 f"got {len(uvs)}.")
            object.__setattr__(self, "uvs", uvs)
        object.__setattr__(self, "double_sided", bool(self.double_sided))
        object.__setattr__(self, "ray_visibility",
                           _as_ray_visibility(self.ray_visibility))

    @property
    def normal(self):
        """Geometric (flat) unit normal from the winding."""
        return self._normal

    @property
    def area(self):
        c = _cross(self._e1, self._e2)
        return 0.5 * math.sqrt(_dot(c, c))


@dataclass(frozen=True)
class TriangleMesh:
    """Indexed triangle mesh: vertices + faces (quads/ngons fan-split).

    normals/uvs are per-vertex (len == len(vertices)) or None.
    smooth=True computes area-weighted vertex normals when none are given
    (ignored when normals are supplied -- those always shade smooth).
    One material for the whole mesh; use several meshes for several slots.
    """
    vertices: tuple
    faces: tuple
    material: object = field(default_factory=Material)
    normals: object = None
    uvs: object = None
    smooth: bool = False
    double_sided: bool = True
    name: str = ""
    ray_visibility: object = None
    _triangles: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        try:
            verts = tuple(_vec3(v, "mesh vertex", "vertices=[(0,0,0), ...]")
                          for v in self.vertices)
        except TypeError:
            raise ValueError("mesh vertices must be a sequence of (x, y, z), "
                             f"got {self.vertices!r}.") from None
        if len(verts) < 3:
            raise ValueError(f"mesh needs at least 3 vertices, got "
                             f"{len(verts)}. Example: TriangleMesh("
                             "[(0,0,0),(1,0,0),(0,1,0)], [(0,1,2)]).")
        faces = []
        try:
            raw_faces = list(self.faces)
        except TypeError:
            raise ValueError("mesh faces must be a sequence of index "
                             f"tuples, got {self.faces!r}.") from None
        for face in raw_faces:
            try:
                idx = tuple(int(i) for i in face)
            except (TypeError, ValueError):
                raise ValueError(f"mesh face must be vertex indices, got "
                                 f"{face!r}. Example: faces=[(0, 1, 2)].") \
                    from None
            if len(idx) < 3:
                raise ValueError(f"mesh face {face!r} has fewer than 3 "
                                 "corners; each face needs >= 3 indices.")
            if any(i < 0 or i >= len(verts) for i in idx):
                raise ValueError(f"mesh face {face!r} index outside "
                                 f"0..{len(verts) - 1} (zero-based).")
            if len(set(idx)) != len(idx):
                raise ValueError(f"mesh face {face!r} repeats a vertex index.")
            faces.append(idx)
        if not faces:
            raise ValueError("mesh needs at least one face, e.g. "
                             "faces=[(0, 1, 2)].")
        normals = None
        if self.normals is not None:
            normals = tuple(_norm(_vec3(n, "mesh normal",
                                        "normals=[(0, 0, 1), ...]"))
                            for n in self.normals)
            if len(normals) != len(verts):
                raise ValueError(f"mesh normals: {len(normals)} for "
                                 f"{len(verts)} vertices; one per vertex "
                                 "or None.")
        elif self.smooth:
            acc = [[0.0, 0.0, 0.0] for _ in verts]
            for face in faces:
                for k in range(1, len(face) - 1):
                    a, b, c = face[0], face[k], face[k + 1]
                    n = _cross(_sub(verts[b], verts[a]),
                               _sub(verts[c], verts[a]))
                    for i in (a, b, c):
                        for ax in range(3):
                            acc[i][ax] += n[ax]
            normals = tuple(
                _norm(tuple(v)) if _dot(tuple(v), tuple(v)) > 0 else (0, 0, 1)
                for v in acc)
        uvs = None
        if self.uvs is not None:
            uvs = tuple(_uv2(uv, "mesh uv") for uv in self.uvs)
            if len(uvs) != len(verts):
                raise ValueError(f"mesh uvs: {len(uvs)} for {len(verts)} "
                                 "vertices; one (u, v) per vertex or None.")
        mat = _as_material(self.material)
        tris = []
        for face in faces:  # fan triangulation, winding preserved
            for k in range(1, len(face) - 1):
                tri_idx = (face[0], face[k], face[k + 1])
                tris.append(Triangle(
                    *(verts[i] for i in tri_idx), material=mat,
                    normals=tuple(normals[i] for i in tri_idx)
                    if normals else None,
                    uvs=tuple(uvs[i] for i in tri_idx) if uvs else None,
                    double_sided=self.double_sided,
                    ray_visibility=self.ray_visibility))
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "faces", tuple(faces))
        object.__setattr__(self, "material", mat)
        object.__setattr__(self, "normals", normals)
        object.__setattr__(self, "uvs", uvs)
        object.__setattr__(self, "double_sided", bool(self.double_sided))
        object.__setattr__(self, "ray_visibility",
                           _as_ray_visibility(self.ray_visibility))
        object.__setattr__(self, "_triangles", tuple(tris))

    # -- easy API -----------------------------------------------------------
    def triangles(self):
        """Expanded Triangle tuple (what Scene/BVH actually trace)."""
        return self._triangles

    @property
    def triangle_count(self):
        return len(self._triangles)

    @property
    def bounds(self):
        lo = tuple(min(v[a] for v in self.vertices) for a in range(3))
        hi = tuple(max(v[a] for v in self.vertices) for a in range(3))
        return lo, hi

    @classmethod
    def from_model(cls, model, material=None, *, smooth=None,
                   double_sided=True, ray_visibility=None):
        """From any .vertices/.faces object: formats.Model (load_model),
        curves.MeshData, scene_graph.IndexedMesh. Per-vertex normals/UVs
        are carried over when present (smooth shading then automatic);
        IndexedMesh corner UV layers are not per-vertex, so not carried.
        """
        vertices = getattr(model, "vertices", None)
        faces = getattr(model, "faces", None)
        if vertices is None or faces is None:
            raise ValueError(
                f"from_model needs an object with .vertices and .faces "
                f"(formats.Model, curves.MeshData, IndexedMesh), got "
                f"{model!r}. Or build TriangleMesh(vertices, faces) directly.")
        if not faces:
            raise ValueError(
                f"{getattr(model, 'name', '') or 'model'} has no mesh faces "
                "(skeleton-only models cannot be ray-traced).")
        normals = getattr(model, "normals", None) or None
        if normals is not None and len(normals) != len(vertices):
            normals = None
        uvs = getattr(model, "uvs", None) or None
        if uvs is not None and len(uvs) != len(vertices):
            uvs = None
        return cls(tuple(vertices), tuple(faces),
                   material=Material() if material is None else material,
                   normals=normals, uvs=uvs,
                   smooth=bool(normals) if smooth is None else smooth,
                   double_sided=double_sided,
                   name=getattr(model, "name", "") or "",
                   ray_visibility=ray_visibility)

    def translated(self, offset):
        off = _vec3(offset, "mesh offset", "translated((0, 0, 1))")
        return TriangleMesh(tuple(_add(v, off) for v in self.vertices),
                            self.faces, self.material, normals=self.normals,
                            uvs=self.uvs, double_sided=self.double_sided,
                            name=self.name,
                            ray_visibility=self.ray_visibility)

    def scaled(self, scale):
        """Uniform float or (sx, sy, sz), about the origin."""
        if isinstance(scale, (int, float)):
            s = (float(scale),) * 3
        else:
            s = _vec3(scale, "mesh scale", "scaled(2.0) or scaled((1, 2, 1))")
        if any(v == 0.0 for v in s):
            raise ValueError(f"mesh scale must be non-zero, got {scale!r}.")
        normals = None
        if self.normals is not None:  # inverse-transpose for diagonal scale
            normals = tuple(_norm((n[0] / s[0], n[1] / s[1], n[2] / s[2]))
                            for n in self.normals)
        return TriangleMesh(
            tuple((v[0] * s[0], v[1] * s[1], v[2] * s[2])
                  for v in self.vertices),
            self.faces, self.material, normals=normals, uvs=self.uvs,
            double_sided=self.double_sided, name=self.name,
            ray_visibility=self.ray_visibility)


Mesh = TriangleMesh  # short alias


def box_mesh(center=(0.0, 0.0, 0.5), size=(1.0, 1.0, 1.0), material=None,
             double_sided=True, ray_visibility=None):
    """Axis-aligned box mesh (12 triangles, flat shading, outward winding)."""
    c = _vec3(center, "box center", "center=(0, 0, 0.5)")
    s = _vec3(size, "box size", "size=(1, 1, 1)")
    if any(v <= 0 for v in s):
        raise ValueError(f"box size must be positive, got {size!r}.")
    h = tuple(v / 2.0 for v in s)
    verts = [(c[0] + dx * h[0], c[1] + dy * h[1], c[2] + dz * h[2])
             for dz in (-1, 1) for dy in (-1, 1) for dx in (-1, 1)]
    # index bits: x + 2*y + 4*z ; quads wound outward (verified front_face)
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
             (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return TriangleMesh(tuple(verts), tuple(faces),
                        Material() if material is None else material,
                        double_sided=double_sided, name="box",
                        ray_visibility=ray_visibility)


def uv_sphere_mesh(center=(0.0, 0.0, 1.0), radius=1.0, segments=32, rings=16,
                   material=None, double_sided=True, ray_visibility=None):
    """UV-sphere mesh, smooth normals + UVs. segments*rings*2-ish triangles
    (pole fans instead of degenerate quads)."""
    c = _vec3(center, "sphere-mesh center", "center=(0, 0, 1)")
    if not isinstance(radius, (int, float)) or not math.isfinite(radius) \
            or radius <= 0:
        raise ValueError(f"sphere-mesh radius must be positive, got {radius!r}.")
    if not isinstance(segments, int) or segments < 3 \
            or not isinstance(rings, int) or rings < 2:
        raise ValueError(f"segments>=3 and rings>=2 needed, got "
                         f"segments={segments!r}, rings={rings!r}.")
    verts, normals, uvs = [], [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings            # 0 at +Z pole
        for sgm in range(segments + 1):      # duplicated seam column for UVs
            theta = math.tau * sgm / segments
            d = (math.sin(phi) * math.cos(theta),
                 math.sin(phi) * math.sin(theta), math.cos(phi))
            verts.append(_add(c, _mul(d, radius)))
            normals.append(d)
            uvs.append((sgm / segments, 1.0 - r / rings))
    faces = []
    stride = segments + 1
    for r in range(rings):
        for sgm in range(segments):
            a = r * stride + sgm
            b, d = a + 1, a + stride
            e = d + 1
            if r == 0:
                faces.append((a, d, e))      # top pole fan (a == pole row)
            elif r == rings - 1:
                faces.append((a, d, b))      # bottom pole fan
            else:
                faces.append((a, d, e, b))
    # Winding check: outward normal must point away from centre.
    return TriangleMesh(tuple(verts), tuple(faces),
                        Material() if material is None else material,
                        normals=tuple(normals), uvs=tuple(uvs),
                        double_sided=double_sided, name="uv_sphere",
                        ray_visibility=ray_visibility)


@dataclass(frozen=True)
class Camera:
    eye: Vec3 = (4.2, -6.5, 3.0)
    target: Vec3 = (0.0, 0.0, 0.8)
    fov_deg: float = 40.0        # vertical field of view
    up: Vec3 = (0.0, 0.0, 1.0)   # Z-up, like the rest of ashen_easy

    def __post_init__(self):
        object.__setattr__(self, "eye", _vec3(self.eye, "camera eye", "eye=(4, -7, 3)"))
        object.__setattr__(self, "target",
                           _vec3(self.target, "camera target", "target=(0, 0, 0.8)"))
        object.__setattr__(self, "up", _vec3(self.up, "camera up", "up=(0, 0, 1)"))
        if self.eye == self.target:
            raise ValueError("camera eye and target are the same point. "
                             "Fix: eye=(4, -7, 3), target=(0, 0, 0.8).")
        if not isinstance(self.fov_deg, (int, float)) or not 1 < self.fov_deg < 175:
            raise ValueError(f"fov_deg must be between 1 and 175, got {self.fov_deg!r}. "
                             "Typical: fov_deg=40.")


@dataclass(frozen=True)
class Hit:
    t: float
    point: Vec3
    normal: Vec3          # shading normal (bump/normal-map applied)
    material: Material
    albedo: Vec3          # resolved (checker + texture aware)
    front_face: bool
    uv: tuple = (0.0, 0.0)
    roughness: float = 0.8   # resolved (roughness_texture aware)
    primitive: object = None     # Sphere | Triangle | Plane that was hit
    barycentric: object = None   # (w0, w1, w2) for triangles, else None


def _shade_surface(material, base_albedo, uv, normal, tangent, bitangent):
    """Resolve texture slots at uv -> (albedo, roughness, shading normal)."""
    albedo, roughness, n = base_albedo, material.roughness, normal
    if material.texture is not None:
        tex = material.texture.sample_linear(uv[0], uv[1])
        albedo = tuple(albedo[c] * (tex[c] if len(tex) > c else tex[0])
                       for c in range(3))
    if material.roughness_texture is not None:
        r = material.roughness_texture.sample_linear(uv[0], uv[1])[0]
        roughness = min(1.0, max(0.0, roughness * r * 2.0))
    if material.normal_texture is not None:
        rgb = material.normal_texture.sample_linear(uv[0], uv[1])
        x = (rgb[0] * 2.0 - 1.0) * material.normal_strength
        y = (rgb[1] * 2.0 - 1.0) * material.normal_strength
        z = rgb[2] * 2.0 - 1.0
        n = _norm(_add(_add(_mul(tangent, x), _mul(bitangent, y)),
                       _mul(n, max(z, 0.05))))
    if material.bump_texture is not None:
        tex = material.bump_texture
        du = 1.0 / max(1, getattr(tex, "width", 256))
        dv = 1.0 / max(1, getattr(tex, "height", 256))
        def height(u, v):
            px = tex.sample_linear(u, v)
            return px[0] if len(px) == 1 else \
                0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]
        dhdu = (height(uv[0] + du, uv[1]) - height(uv[0] - du, uv[1])) / (2 * du)
        dhdv = (height(uv[0], uv[1] + dv) - height(uv[0], uv[1] - dv)) / (2 * dv)
        k = material.bump_strength * 0.02
        n = _norm(_sub(n, _add(_mul(tangent, dhdu * k),
                               _mul(bitangent, dhdv * k))))
    return albedo, roughness, n


def _resolve_shader_graph(material, context, uv, normal, tangent,
                          bitangent):
    """Evaluate material.shader_graph at this hit -> (resolved Material,
    albedo, roughness, shading normal).  The graph overrides the scalar
    material fields per pixel; texture slots still apply afterwards via
    _shade_surface, starting from the graph's Bump/NormalMap normal."""
    graph = material.shader_graph
    evaluate = getattr(graph, "evaluate_surface", None) or graph.compile
    params = evaluate(context)
    resolved = _dc_replace(material, **params.pathtrace_kwargs())
    shading = normal
    if getattr(params, "normal", None) is not None:
        shading = _norm(params.normal)
        if _dot(shading, normal) <= 0.05:
            # Extreme bump tilt must not flip the surface away from the
            # ray: pull it back to a grazing-but-facing normal.
            shading = _norm(_add(shading, _mul(
                normal, 0.05 - _dot(shading, normal))))
    albedo, roughness, shading = _shade_surface(
        resolved, resolved.albedo, uv, shading, tangent, bitangent)
    return resolved, albedo, roughness, shading


def _graph_context(scene, direction, point, uv, normal, tangent, bitangent,
                   object_point, generated, primitive=None,
                   true_normal=None, front_face=True, pointiness=0.5,
                   parametric=None, object_location=None):
    """Shading context for one hit (materials.MaterialNodeGraph keys).
    object = point relative to the primitive's centre/centroid (there
    are no object transforms in pathtrace); generated = bounds-
    normalised coordinates; camera = view direction and window = uv
    (no camera-space position / pixel coords exist at hit time)."""
    view = _mul(direction, -1.0)
    d = _dot(normal, view)
    return {
        "uv": uv, "point": point, "object": object_point,
        "generated": generated, "normal": normal, "tangent": tangent,
        "bitangent": bitangent, "view": view,
        "reflection": tuple(2 * d * normal[i] - view[i] for i in range(3)),
        "camera": view, "window": (uv[0], uv[1], 0.0),
        "light_dir": scene.sun_direction,
        "light_color": scene.sun_colour,
        # wave10 Geometry node
        "true_normal": true_normal if true_normal is not None else normal,
        "incoming": view,
        "parametric": parametric if parametric is not None
        else (uv[0], uv[1], 0.0),
        "backfacing": 0.0 if front_face else 1.0,
        "pointiness": pointiness,
        # wave10 Object Info node (index/random/location are real per
        # primitive; color/alpha default unless the primitive carries
        # object_color/object_alpha attributes)
        "object_location": object_location if object_location is not None
        else _sub(point, object_point),
        "object_index": scene._prim_index_by_id.get(id(primitive), 0)
        if primitive is not None else 0,
        "material_index": scene._material_index_by_id.get(
            id(getattr(primitive, "material", None)), 0)
        if primitive is not None else 0,
        "object_color": getattr(primitive, "object_color", "#ffffff"),
        "object_alpha": getattr(primitive, "object_alpha", 1.0),
    }


# --------------------------------------------------------------------------
# BVH-lite: median-split AABB tree over spheres + triangles (anything with
# .bounds/.centroid), iterative traversal.
# Nodes are flat tuples: (minx, miny, minz, maxx, maxy, maxz,
#                         left, right, start, count)  -- count>0 means leaf.
# --------------------------------------------------------------------------
class BVH:
    __slots__ = ("primitives", "spheres", "nodes", "order")

    def __init__(self, primitives, leaf_size=8):
        self.primitives = list(primitives)
        self.spheres = self.primitives  # back-compat alias (was spheres-only)
        self.nodes = []
        self.order = list(range(len(self.primitives)))
        if self.primitives:
            self._build(0, len(self.primitives), leaf_size)

    def __len__(self):
        return len(self.primitives)

    def _bounds(self, start, end):
        lo = [math.inf] * 3
        hi = [-math.inf] * 3
        for i in self.order[start:end]:
            plo, phi = self.primitives[i].bounds
            for a in range(3):
                if plo[a] < lo[a]:
                    lo[a] = plo[a]
                if phi[a] > hi[a]:
                    hi[a] = phi[a]
        return lo, hi

    def _build(self, start, end, leaf_size):
        lo, hi = self._bounds(start, end)
        node_index = len(self.nodes)
        self.nodes.append(None)  # placeholder, filled after children
        count = end - start
        if count <= leaf_size:
            self.nodes[node_index] = (*lo, *hi, -1, -1, start, count)
            return node_index
        # Split on the widest CENTROID axis (bounds axis misleads when a
        # few big primitives span the whole node); median by count keeps
        # the tree balanced even for clustered/coincident centroids.
        clo = [min(self.primitives[i].centroid[a]
                   for i in self.order[start:end]) for a in range(3)]
        chi = [max(self.primitives[i].centroid[a]
                   for i in self.order[start:end]) for a in range(3)]
        axis = max(range(3), key=lambda a: chi[a] - clo[a])
        self.order[start:end] = sorted(
            self.order[start:end],
            key=lambda i: self.primitives[i].centroid[axis])
        mid = start + count // 2
        left = self._build(start, mid, leaf_size)
        right = self._build(mid, end, leaf_size)
        self.nodes[node_index] = (*lo, *hi, left, right, start, 0)
        return node_index

    def candidates(self, origin, direction, t_min, t_max):
        """Primitive indices whose leaf AABB the ray crosses in range.

        Returns a list (not a generator): building it is measurably faster
        than yielding in this pure-Python hot loop, and callers just iterate.
        Slab test unrolled per axis for the same reason.
        """
        if not self.nodes:
            return []
        ox, oy, oz = origin
        dx, dy, dz = direction
        inv_x = 1.0 / dx if dx != 0.0 else math.inf
        inv_y = 1.0 / dy if dy != 0.0 else math.inf
        inv_z = 1.0 / dz if dz != 0.0 else math.inf
        nodes, order = self.nodes, self.order
        out = []
        stack = [0]
        while stack:
            lo_x, lo_y, lo_z, hi_x, hi_y, hi_z, left, right, start, count = \
                nodes[stack.pop()]
            ta = (lo_x - ox) * inv_x
            tb = (hi_x - ox) * inv_x
            if ta > tb:
                ta, tb = tb, ta
            t0 = ta if ta > t_min else t_min
            t1 = tb if tb < t_max else t_max
            if t0 > t1:
                continue
            ta = (lo_y - oy) * inv_y
            tb = (hi_y - oy) * inv_y
            if ta > tb:
                ta, tb = tb, ta
            if ta > t0:
                t0 = ta
            if tb < t1:
                t1 = tb
            if t0 > t1:
                continue
            ta = (lo_z - oz) * inv_z
            tb = (hi_z - oz) * inv_z
            if ta > tb:
                ta, tb = tb, ta
            if ta > t0:
                t0 = ta
            if tb < t1:
                t1 = tb
            if t0 > t1:
                continue
            if count:
                out.extend(order[start:start + count])
            else:
                stack.append(left)
                stack.append(right)
        return out


# --------------------------------------------------------------------------
# Rust hot path (optional): BVH + intersection + render in
# rust/ashen_pathtrace (std-only cdylib, C ABI). Loaded via ctypes; if the
# library is absent everything falls back to the Python reference below.
# Flat f64 layouts are documented in rust/ashen_pathtrace/src/lib.rs.
# --------------------------------------------------------------------------
_RUST_LIB = None
_RUST_PATH = None
_RUST_ERROR = None
_RUST_TRIED = False


def _rust_library():
    """Load libashen_pathtrace once; return the CDLL or None."""
    global _RUST_LIB, _RUST_PATH, _RUST_ERROR, _RUST_TRIED
    if _RUST_TRIED:
        return _RUST_LIB
    _RUST_TRIED = True
    import ctypes
    here = os.path.dirname(os.path.abspath(__file__))
    names = ("_ashen_pathtrace.so", "libashen_pathtrace.so",
             "_ashen_pathtrace.dylib", "libashen_pathtrace.dylib",
             "ashen_pathtrace.dll")
    candidates = []
    env_lib = os.environ.get("ASHEN_PATHTRACE_LIB")
    if env_lib:
        candidates.append(env_lib)
    candidates += [os.path.join(here, n) for n in names]
    candidates += [os.path.join(here, "rust", "ashen_pathtrace", "target",
                                "release", n) for n in names[1:]]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            d, vp, sz, ci = (ctypes.c_double, ctypes.c_void_p,
                             ctypes.c_size_t, ctypes.c_int)
            lib.ashen_pt_version.restype = ctypes.c_uint32
            lib.ashen_pt_version.argtypes = []
            lib.ashen_pt_scene_create.restype = vp
            lib.ashen_pt_scene_create.argtypes = [vp, sz, vp, sz, vp, sz, ci]
            lib.ashen_pt_scene_free.argtypes = [vp]
            lib.ashen_pt_scene_bvh_nodes.restype = sz
            lib.ashen_pt_scene_bvh_nodes.argtypes = [vp]
            lib.ashen_pt_scene_intersect.restype = ci
            lib.ashen_pt_scene_intersect.argtypes = [vp] + [d] * 8 + [vp]
            lib.ashen_pt_scene_occluded.restype = ci
            lib.ashen_pt_scene_occluded.argtypes = [vp] + [d] * 7
            lib.ashen_pt_scene_render_threads.restype = ci
            lib.ashen_pt_scene_render_threads.argtypes = [vp, vp, sz, vp, vp, vp]
            # Advanced exports (SAH stats / batch / AOVs / clamp slot).
            # Optional so an older .so still loads; features degrade
            # explicitly (backend_info()["rust_features"]) instead of
            # silently doing the wrong thing.
            try:
                lib.ashen_pt_scene_stats.restype = ci
                lib.ashen_pt_scene_stats.argtypes = [vp, vp]
                lib.ashen_pt_scene_intersect_batch.restype = ci
                lib.ashen_pt_scene_intersect_batch.argtypes = \
                    [vp, vp, sz, sz, vp]
                lib.ashen_pt_scene_render_aovs.restype = ci
                lib.ashen_pt_scene_render_aovs.argtypes = \
                    [vp, vp, sz, vp, vp, vp]
                lib._ashen_advanced = True
            except AttributeError:
                lib._ashen_advanced = False
            if lib.ashen_pt_version() != 1:
                raise OSError(f"ABI version {lib.ashen_pt_version()}, want 1")
        except Exception as exc:  # wrong arch, stale build, ...: fall back
            _RUST_ERROR = f"{path}: {exc}"
            continue
        _RUST_LIB, _RUST_PATH = lib, path
        return lib
    if _RUST_ERROR is None:
        _RUST_ERROR = "shared library not found (not built yet)"
    return None


def backend_info():
    """What the Rust hot path resolved to: availability, path, version."""
    lib = _rust_library()
    return {
        "rust_available": lib is not None,
        "rust_path": _RUST_PATH,
        "rust_version": lib.ashen_pt_version() if lib else None,
        "rust_features": (["sah_bvh", "batch_intersect", "aovs",
                           "clamp", "cone_mis", "any_hit"]
                          if lib is not None
                          and getattr(lib, "_ashen_advanced", False)
                          else []),
        "rust_error": None if lib else _RUST_ERROR,
        "env_backend": os.environ.get("ASHEN_PATHTRACE_BACKEND", "auto"),
        "build_hint": "cd rust/ashen_pathtrace && cargo build --release && "
                      "cp target/release/libashen_pathtrace.so "
                      "../../_ashen_pathtrace.so",
    }


def _resolve_backend(requested):
    """None/'auto' -> 'rust' if the library loads else 'python'.
    Explicit 'rust' with no library is an error, never a silent fallback."""
    if requested is None:
        requested = os.environ.get("ASHEN_PATHTRACE_BACKEND", "auto")
    if requested not in ("auto", "rust", "python"):
        raise ValueError(f"backend must be 'auto', 'rust' or 'python', "
                         f"got {requested!r}.")
    if requested == "python":
        return "python"
    if _rust_library() is not None:
        return "rust"
    if requested == "rust":
        raise RuntimeError(
            f"backend='rust' but the Rust library is unavailable: "
            f"{_RUST_ERROR}. Build it: {backend_info()['build_hint']}")
    return "python"


def _flatten_material(mat):
    return [mat.albedo[0], mat.albedo[1], mat.albedo[2], mat.roughness,
            mat.metallic, mat.emission[0], mat.emission[1], mat.emission[2],
            mat.subsurface, *mat.subsurface_color, *mat.subsurface_radius,
            mat.coat, mat.coat_roughness, mat.sheen, *mat.sheen_color,
            mat.sheen_roughness, mat.anisotropy, mat.specular_tint,
            mat.thin_film, mat.thin_film_thickness_nm, mat.transmission,
            mat.ior, *mat.absorption, 0.0]


class _RustScene:
    """Handle to a Rust-side scene (prims/planes/materials copied in,
    BVH built there). The Python Scene is treated as immutable once
    built -- mutate geometry by building a new Scene, as with the BVH."""

    def __init__(self, scene):
        import ctypes
        self._lib = _rust_library()
        if self._lib is None:
            raise RuntimeError(f"Rust library unavailable: {_RUST_ERROR}")
        mats, mat_index = [], {}

        def mat_id(mat):
            key = id(mat)
            if key not in mat_index:
                mat_index[key] = len(mats)
                mats.append(_flatten_material(mat))
            return mat_index[key]

        prims = []
        for prim in scene.primitives:
            row = [0.0] * 32
            row[1] = float(mat_id(prim.material))
            if type(prim) is Sphere:
                row[0] = 0.0
                row[4:7] = prim.center
                row[7] = prim.radius
            else:  # Triangle
                row[0] = 1.0
                row[2] = 1.0 if prim.double_sided else 0.0
                row[3] = 1.0 if prim.normals is not None else 0.0
                row[4:7] = prim.v0
                row[7:10] = prim._e1
                row[10:13] = prim._e2
                row[13:16] = prim._normal
                if prim.normals is not None:
                    for k in range(3):
                        row[16 + 3 * k:19 + 3 * k] = prim.normals[k]
            prims.append(row)
        planes = []
        for plane in scene.planes:
            row = [0.0] * 16
            row[0:3] = plane.point
            row[3:6] = plane.normal
            row[6] = float(mat_id(plane.material))
            if plane.checker is not None:
                row[7] = 1.0
                row[8:11] = plane.checker[0]
                row[11] = plane.checker[1]
            planes.append(row)

        def buf(rows):
            flat = [v for row in rows for v in row]
            return (ctypes.c_double * len(flat))(*flat) if flat else None

        self._handle = self._lib.ashen_pt_scene_create(
            buf(prims), len(prims), buf(planes), len(planes),
            buf(mats), len(mats), 1 if scene.use_bvh else 0)
        if not self._handle:
            raise RuntimeError("Rust scene creation failed (bad geometry?)")
        self.bvh_nodes = self._lib.ashen_pt_scene_bvh_nodes(self._handle)
        self.advanced = bool(getattr(self._lib, "_ashen_advanced", False))

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.ashen_pt_scene_free(self._handle)
            self._handle = None

    def intersect(self, origin, direction, t_min, t_max):
        """(t, code, bary) or None. code>=0: primitive index;
        code<0: plane index -1-code. Same convention as the Rust side."""
        import ctypes
        out = (ctypes.c_double * 6)()
        hit = self._lib.ashen_pt_scene_intersect(
            self._handle, origin[0], origin[1], origin[2],
            direction[0], direction[1], direction[2], t_min, t_max, out)
        if not hit:
            return None
        return out[0], int(out[1]), (out[2], out[3], out[4])

    def occluded(self, origin, direction, max_t):
        return bool(self._lib.ashen_pt_scene_occluded(
            self._handle, origin[0], origin[1], origin[2],
            direction[0], direction[1], direction[2], max_t))

    def stats(self):
        """BVH/scene stats from Rust (nodes/leaves/depth/lights...)."""
        import ctypes
        if not self.advanced:
            return {"bvh_nodes": self.bvh_nodes, "advanced": False}
        out = (ctypes.c_double * 8)()
        if not self._lib.ashen_pt_scene_stats(self._handle, out):
            raise RuntimeError("Rust stats failed")
        keys = ("bvh_nodes", "bvh_leaves", "bvh_max_depth", "primitives",
                "planes", "mis_lights", "light_power_total", "use_bvh")
        return {k: (v if k == "light_power_total" else int(v))
                for k, v in zip(keys, out)}

    def intersect_batch(self, rays, threads=1):
        """[(t, code, bary) | None] for [(origin, direction), ...] in
        ONE ctypes call (per-ray calls cap ~150k rays/s; batch does
        millions). Directions must be unit, as for intersect()."""
        import ctypes
        if not self.advanced:
            raise RuntimeError("batched intersect needs the advanced "
                               "Rust build; rebuild rust/ashen_pathtrace")
        flat = [c for origin, direction in rays
                for c in (*origin, *direction)]
        rbuf = (ctypes.c_double * len(flat))(*flat) if flat else None
        out = (ctypes.c_double * (len(rays) * 5))()
        ok = self._lib.ashen_pt_scene_intersect_batch(
            self._handle, rbuf, len(rays), threads, out)
        if not ok:
            raise RuntimeError("Rust batch intersect failed")
        vals = list(out)
        return [None if vals[i] < 0 else
                (vals[i], int(vals[i + 1]),
                 (vals[i + 2], vals[i + 3], vals[i + 4]))
                for i in range(0, len(vals), 5)]

    def render_aovs(self, eye, forward, right, true_up, tan_half,
                    width, height, threads=1):
        """Albedo/normal/depth AOVs from Rust primary rays.
        Returns dict of flat lists (tuples, tuples, floats)."""
        import ctypes
        if not self.advanced:
            raise RuntimeError("AOV render needs the advanced Rust "
                               "build; rebuild rust/ashen_pathtrace")
        params = [*eye, *forward, *right, *true_up, tan_half,
                  width / height, float(width), float(height)]
        params += [0.0] * (64 - len(params))
        pbuf = (ctypes.c_double * 64)(*params)
        alb = (ctypes.c_double * (width * height * 3))()
        nrm = (ctypes.c_double * (width * height * 3))()
        dep = (ctypes.c_double * (width * height))()
        ok = self._lib.ashen_pt_scene_render_aovs(
            self._handle, pbuf, threads, alb, nrm, dep)
        if not ok:
            raise RuntimeError("Rust AOV render failed")
        a, n = list(alb), list(nrm)
        return {"albedo": [tuple(a[i:i + 3])
                           for i in range(0, len(a), 3)],
                "normal": [tuple(n[i:i + 3])
                           for i in range(0, len(n), 3)],
                "depth": list(dep)}

    def render(self, scene, eye, forward, right, true_up, tan_half,
               width, height, spp, max_depth, seed, threads,
               adaptive=False, adaptive_threshold=0.02, adaptive_min_spp=8,
               mis=True, caustics=True, clamp=0.0):
        """Full path-trace in Rust. Returns (pixels, rays, counts)."""
        import ctypes
        medium = scene.medium
        params = [*eye, *forward, *right, *true_up,
                  tan_half, width / height, float(width), float(height),
                  float(spp), float(max_depth), float(seed),
                  *scene.sun_direction, *scene.sun_colour, scene.sun_power,
                  *scene.sky_horizon, *scene.sky_zenith,
                  scene.sun_angle_deg, 1.0 if mis else 0.0,
                  1.0 if caustics else 0.0, 1.0 if adaptive else 0.0,
                  float(adaptive_threshold), float(adaptive_min_spp),
                  medium.density if medium else 0.0,
                  *(medium.albedo if medium else (0.0, 0.0, 0.0)),
                  medium.anisotropy if medium else 0.0,
                  1.0 if medium is not None and medium.box else 0.0,
                  *(medium.box[0] if medium is not None and medium.box
                    else (0.0, 0.0, 0.0)),
                  *(medium.box[1] if medium is not None and medium.box
                    else (0.0, 0.0, 0.0)),
                  *(medium.emission if medium else (0.0, 0.0, 0.0)),
                  medium.sky_distance if medium else 40.0,
                  float(clamp)]  # params[54]: firefly clamp slot
        params += [0.0] * (64 - len(params))
        assert len(params) == 64
        pbuf = (ctypes.c_double * 64)(*params)
        pixels = (ctypes.c_double * (width * height * 3))()
        counts = (ctypes.c_uint32 * (width * height))()
        rays = ctypes.c_uint64(0)
        ok = self._lib.ashen_pt_scene_render_threads(
            self._handle, pbuf, threads, pixels, ctypes.byref(rays), counts)
        if not ok:
            raise RuntimeError("Rust render failed")
        flat = list(pixels)
        return ([tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)],
                rays.value, list(counts))


def _environment_from_world(world):
    """lights.WorldSpec -> (EnvironmentTexture, strength, rotation_deg).

    Imported lazily so pathtrace stays usable standalone; the spec's
    horizon/zenith/ground/tint/strength/rotation and optional HDRI path
    are honoured for real (previously spec-only)."""
    try:
        import textures as _tex
    except ImportError:  # package-style import fallback
        from . import textures as _tex  # type: ignore
    strength = float(getattr(world, "strength", 1.0))
    rotation = float(getattr(world, "rotation_deg", 0.0))
    path = getattr(world, "path", None)
    if path:
        return _tex.load_environment(path), strength, rotation
    tint = getattr(world, "tint_rgb", (1.0, 1.0, 1.0))
    env = _tex.EnvironmentTexture.from_sky(
        horizon=tuple(world.horizon), zenith=tuple(world.zenith),
        ground=tuple(world.ground), tint=tuple(tint),
        sun_direction=(-0.4, -0.3, 1.0), name=getattr(world, "name", "world"))
    return env, strength, rotation


# --------------------------------------------------------------------------
# Scene + intersection
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Medium:
    """Homogeneous participating medium (fog / smoke / god-rays).

    density = extinction coefficient sigma_t per metre (0.02 = light haze
    over a room, 0.3 = thick fog). albedo = scattering colour (the rest
    is absorbed). anisotropy g: Henyey-Greenstein, 0 = isotropic,
    +0.6 = strong forward scatter (sun shafts), -0.3 = back-scatter.
    box=((minx,miny,minz),(maxx,maxy,maxz)) bounds the fog volume;
    None = everywhere, with sky segments capped at sky_distance metres
    (so the sky is attenuated exp(-density*sky_distance), not black).
    emission = radiance added per scatter event (glowing fog), 0 = none.
    """
    density: float = 0.05
    albedo: object = (0.9, 0.92, 0.95)
    anisotropy: float = 0.0
    box: object = None
    emission: object = (0.0, 0.0, 0.0)
    sky_distance: float = 40.0

    def __post_init__(self):
        if not isinstance(self.density, (int, float)) \
                or not math.isfinite(self.density) or self.density < 0:
            raise ValueError(f"medium density must be >= 0, got "
                             f"{self.density!r}. Example: Medium(density=0.05).")
        object.__setattr__(self, "density", float(self.density))
        object.__setattr__(self, "albedo", _colour(self.albedo, "medium albedo"))
        if not isinstance(self.anisotropy, (int, float)) \
                or not -0.95 <= self.anisotropy <= 0.95:
            raise ValueError(f"medium anisotropy (g) must be within "
                             f"-0.95..0.95, got {self.anisotropy!r}.")
        object.__setattr__(self, "anisotropy", float(self.anisotropy))
        if self.box is not None:
            try:
                lo, hi = self.box
            except (TypeError, ValueError):
                raise ValueError("medium box must be ((minx,miny,minz),"
                                 "(maxx,maxy,maxz)), got "
                                 f"{self.box!r}.") from None
            lo = _vec3(lo, "medium box min", "box=((-5,-5,0),(5,5,4))")
            hi = _vec3(hi, "medium box max", "box=((-5,-5,0),(5,5,4))")
            if any(hi[a] <= lo[a] for a in range(3)):
                raise ValueError(f"medium box max must exceed min on every "
                                 f"axis, got {self.box!r}.")
            object.__setattr__(self, "box", (lo, hi))
        emission = _vec3(self.emission, "medium emission",
                         "emission=(0.1, 0.05, 0.0)")
        if any(c < 0.0 for c in emission):
            raise ValueError("medium emission channels must be >= 0.")
        object.__setattr__(self, "emission", emission)
        if not isinstance(self.sky_distance, (int, float)) \
                or not math.isfinite(self.sky_distance) \
                or self.sky_distance <= 0:
            raise ValueError(f"medium sky_distance must be > 0, got "
                             f"{self.sky_distance!r}.")
        object.__setattr__(self, "sky_distance", float(self.sky_distance))

    def segment(self, origin, direction, t_max):
        """(t_enter, t_exit) of the ray inside the medium, clipped to
        [0, t_max]; t_exit <= t_enter means no medium on this segment."""
        t0, t1 = 0.0, t_max
        if self.box is not None:
            lo, hi = self.box
            for a in range(3):
                d = direction[a]
                if abs(d) < 1e-12:
                    if origin[a] < lo[a] or origin[a] > hi[a]:
                        return 0.0, 0.0
                    continue
                ta = (lo[a] - origin[a]) / d
                tb = (hi[a] - origin[a]) / d
                if ta > tb:
                    ta, tb = tb, ta
                t0 = max(t0, ta)
                t1 = min(t1, tb)
                if t1 <= t0:
                    return 0.0, 0.0
        return t0, t1


_BVH_UNSET = object()  # lazy Scene.bvh sentinel


@dataclass(frozen=True)
class LightPortal:
    """Cycles-style light portal: rectangle guiding sky/environment
    sampling (window/door opening). ``normal`` points INTO the scene
    (direction portal light travels); width/height in metres along the
    tangent frame. Portal NEE samples a uniform point on the rect,
    shadow-tests to it, and evaluates sky radiance in that direction;
    diffuse-bounce sky misses are then suppressed (portal technique
    owns that integral, no double count). Python loop only."""
    center: tuple = (0.0, 0.0, 1.0)
    normal: tuple = (0.0, 1.0, 0.0)
    width: float = 1.0
    height: float = 1.0
    strength: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "center",
                           _vec3(self.center, "portal center",
                                 "center=(0, -2, 1)"))
        object.__setattr__(self, "normal",
                           _norm(_vec3(self.normal, "portal normal",
                                       "normal=(0, 1, 0)")))
        for name in ("width", "height", "strength"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or isinstance(v, bool) \
                    or not math.isfinite(v) or v <= 0:
                raise ValueError(f"LightPortal {name} must be > 0, "
                                 f"got {v!r}.")
            object.__setattr__(self, name, float(v))

    @property
    def area(self):
        return self.width * self.height

    def sample_point(self, rng):
        t, b = _basis(self.normal)
        return _add(self.center,
                    _add(_mul(t, (rng.random() - 0.5) * self.width),
                         _mul(b, (rng.random() - 0.5) * self.height)))


def _diffuse_factor(mat, normal, view, light_dir, roughness):
    """BSDF-library diffuse factor vs Lambert (1.0 = Lambert).
    burley_diffuse / oren_nayar from the library below, evaluated for
    the actual view/light pair; lambert returns exactly 1."""
    if mat.diffuse_model == "lambert":
        return 1.0
    cos_i = max(0.0, _dot(normal, light_dir))
    cos_o = max(0.0, _dot(normal, view))
    if cos_i <= 0.0 or cos_o <= 0.0:
        return 1.0
    if mat.diffuse_model == "burley":
        half = _norm(_add(view, light_dir))
        # Cap: Burley/Oren factors blow up at double-grazing (fireflies
        # at proof spp); 2.0 keeps retro-reflection, bounds energy.
        return min(2.0, burley_diffuse(
            cos_i, cos_o, max(0.0, _dot(half, light_dir)), roughness))
    t, b = _basis(normal)
    phi_v = math.atan2(_dot(view, b), _dot(view, t))
    phi_l = math.atan2(_dot(light_dir, b), _dot(light_dir, t))
    return min(2.0, oren_nayar(cos_i, cos_o, phi_l - phi_v,
                               roughness))


def _thin_film_factor(mat, cos_view):
    """thin_film_rgb library tint as a multiplier (identity at 0).
    Same curve the inline code used: 1 + (rgb*1.6 - 0.8) * thin_film."""
    if mat.thin_film <= 0.0:
        return (1.0, 1.0, 1.0)
    rgb = thin_film_rgb(cos_view, mat.thin_film_thickness_nm, 1.3)
    return tuple(1.0 + (c * 1.6 - 0.8) * mat.thin_film for c in rgb)


def _fresnel_rgb(mat, cos_theta, f0):
    """Exact conductor_fresnel when complex IOR is set, else Schlick."""
    if mat.conductor_eta is not None:
        return conductor_fresnel(cos_theta, mat.conductor_eta,
                                 mat.conductor_k)
    return fresnel_schlick(cos_theta, f0)


def _portal_pdf(scene, point, direction):
    """Solid-angle pdf of the portal technique generating ``direction``
    from ``point`` (0 if the ray misses every portal rect). MIS partner
    for diffuse-bounce sky misses."""
    powers = [pt.area * pt.strength for pt in scene.light_portals]
    total = sum(powers)
    if total <= 0:
        return 0.0
    for portal, power in zip(scene.light_portals, powers):
        denom = _dot(direction, portal.normal)
        if denom >= -1e-9:
            continue  # ray must travel against portal normal (into it)
        t = _dot(_sub(portal.center, point), portal.normal) / denom
        if t <= _EPS:
            continue
        hit_p = _add(point, _mul(direction, t))
        rel = _sub(hit_p, portal.center)
        tan, bit = _basis(portal.normal)
        if abs(_dot(rel, tan)) <= portal.width / 2.0 \
                and abs(_dot(rel, bit)) <= portal.height / 2.0:
            cos_portal = -denom
            return (power / total) * t * t / (portal.area * cos_portal)
    return 0.0


class Scene:
    """Spheres + triangle meshes + planes + sky + one directional sun.

    meshes=[TriangleMesh...] and/or triangles=[Triangle...]; mesh triangles
    join the spheres in ONE BVH (planes tested directly, they are infinite).
    sun_direction points *toward* the sun; the sun is also a visible disc
    of angular radius sun_angle_deg in sky() (0 disables the disc, and
    with it sun caustics/glints). medium=Medium(...) adds volumetrics.
    Emissive spheres become MIS area lights automatically.
    use_bvh=None (default) enables the BVH from 8 primitives
    (spheres+triangles) up; True/False forces it (False = brute force,
    the benchmark_bvh reference).
    """

    def __init__(self, spheres=(), planes=(), meshes=(), triangles=(), *,
                 sky_horizon=(0.75, 0.82, 0.85), sky_zenith=(0.20, 0.42, 0.68),
                 sun_direction=(-0.4, -0.3, 1.0), sun_colour=(1.0, 0.97, 0.90),
                 sun_power=2.2, sun_angle_deg=2.2, use_bvh=None,
                 environment=None, env_strength=1.0, env_rotation_deg=0.0,
                 world=None, medium=None, backend=None, light_path=None,
                 world_strength=1.0, ao_bounce=0.0, ao_distance=1.0,
                 light_portals=()):
        self.spheres = tuple(spheres)
        self.planes = tuple(planes)
        self.meshes = tuple(meshes)
        for s in self.spheres:
            if not isinstance(s, Sphere):
                raise ValueError(f"scene spheres must be Sphere objects, got {s!r}.")
        for p in self.planes:
            if not isinstance(p, Plane):
                raise ValueError(f"scene planes must be Plane objects, got {p!r}.")
        tris = []
        for m in self.meshes:
            if not isinstance(m, TriangleMesh):
                raise ValueError(
                    f"scene meshes must be TriangleMesh objects, got {m!r}. "
                    "Fix: TriangleMesh.from_model(model, material=...) for a "
                    "formats.Model / MeshData / IndexedMesh.")
            tris.extend(m.triangles())
        for tri in triangles:
            if not isinstance(tri, Triangle):
                raise ValueError(f"scene triangles must be Triangle objects, "
                                 f"got {tri!r}.")
            tris.append(tri)
        self.triangles = tuple(tris)
        self.primitives = self.spheres + self.triangles
        self._prim_index_by_id = {
            id(p): i for i, p in enumerate(self.primitives)}
        self._prim_index_by_id.update(
            {id(p): len(self.primitives) + i
             for i, p in enumerate(self.planes)})
        self._material_index_by_id = {}
        for _p in self.primitives + self.planes:
            self._material_index_by_id.setdefault(
                id(_p.material), len(self._material_index_by_id))
        self.light_path = LightPath.from_dict(light_path)
        # Any non-default ray visibility forces the Python intersect /
        # render path (the Rust scene has no visibility slots yet).
        self._has_ray_visibility = any(
            not prim.ray_visibility.is_default
            for prim in self.primitives + self.planes)
        self.sky_horizon = _vec3(sky_horizon, "sky_horizon", "sky_horizon=(0.75, 0.82, 0.85)")
        self.sky_zenith = _vec3(sky_zenith, "sky_zenith", "sky_zenith=(0.2, 0.42, 0.68)")
        self.sun_direction = _norm(_vec3(sun_direction, "sun_direction",
                                         "sun_direction=(-0.4, -0.3, 1.0)"))
        self.sun_colour = _vec3(sun_colour, "sun_colour", "sun_colour=(1.0, 0.97, 0.9)")
        if not isinstance(sun_power, (int, float)) or sun_power < 0:
            raise ValueError(f"sun_power must be >= 0, got {sun_power!r}. "
                             "Use sun_power=0 for sky/emission lighting only.")
        self.sun_power = float(sun_power)
        if not isinstance(sun_angle_deg, (int, float)) \
                or not math.isfinite(sun_angle_deg) \
                or not 0.0 <= sun_angle_deg <= 30.0:
            raise ValueError(f"sun_angle_deg must be within 0..30, got "
                             f"{sun_angle_deg!r}. Real sun=0.27 (very "
                             "firefly-prone); 2.2 reads well at proof spp; "
                             "0 disables the disc.")
        self.sun_angle_deg = float(sun_angle_deg)
        if medium is not None and not isinstance(medium, Medium):
            raise ValueError(f"medium must be a Medium, got {medium!r}. "
                             "Example: medium=Medium(density=0.05, "
                             "anisotropy=0.3).")
        if not isinstance(world_strength, (int, float)) \
                or isinstance(world_strength, bool) \
                or not math.isfinite(world_strength) or world_strength < 0:
            raise ValueError(f"world_strength must be a finite number "
                             f">= 0, got {world_strength!r}. Example: "
                             f"world_strength=0.5 halves sky/world light "
                             f"(the sun disc keeps sun_power).")
        self.world_strength = float(world_strength)
        # wave25: Cycles AO-bounce (ao_bounce 0..1 attenuates a diffuse
        # bounce by occlusion within ao_distance metres; 0 = off,
        # parity) + light portals guiding sky sampling. Python loop.
        if not isinstance(ao_bounce, (int, float)) \
                or isinstance(ao_bounce, bool) \
                or not math.isfinite(ao_bounce) \
                or not 0.0 <= ao_bounce <= 1.0:
            raise ValueError(f"ao_bounce must be within 0..1, "
                             f"got {ao_bounce!r}. Example: ao_bounce=0.5.")
        if not isinstance(ao_distance, (int, float)) \
                or isinstance(ao_distance, bool) \
                or not math.isfinite(ao_distance) or ao_distance <= 0:
            raise ValueError(f"ao_distance must be > 0, "
                             f"got {ao_distance!r}.")
        self.ao_bounce = float(ao_bounce)
        self.ao_distance = float(ao_distance)
        portals = tuple(light_portals or ())
        for portal in portals:
            if not isinstance(portal, LightPortal):
                raise ValueError(
                    f"light_portals must be LightPortal objects, "
                    f"got {portal!r}. Example: light_portals=["
                    f"LightPortal(center=(0,-2,1), normal=(0,1,0))].")
        self.light_portals = portals
        self.medium = medium
        # MIS area lights: emissive spheres, chosen ∝ emitted power
        # (area * luminance(emission)). _light_power_total normalises.
        self.lights = tuple(
            s for s in self.spheres if max(s.material.emission) > 0.0
            and s.ray_visibility.diffuse)
        self._light_powers = tuple(
            4.0 * math.pi * s.radius ** 2
            * (0.2126 * s.material.emission[0]
               + 0.7152 * s.material.emission[1]
               + 0.0722 * s.material.emission[2])
            for s in self.lights)
        self._light_power_total = sum(self._light_powers)
        self._light_index_by_id = {id(s): i for i, s in enumerate(self.lights)}
        # HDRI environment: textures.EnvironmentTexture (duck-typed).
        # world=<lights.WorldSpec>: path -> load that HDRI file; no path ->
        # procedural sky env from horizon/zenith/ground/tint/strength with
        # a sun disc. env_strength/rotation then come from the spec.
        if world is not None and environment is not None:
            raise ValueError("pass environment= OR world=, not both.")
        if world is not None:
            environment, env_strength, env_rotation_deg = \
                _environment_from_world(world)
        if environment is not None and not (
                hasattr(environment, "sample_direction")
                and hasattr(environment, "sample_importance")):
            raise ValueError(
                "environment must be a textures.EnvironmentTexture, e.g. "
                "environment=textures.load_environment('sky.hdr') or "
                "textures.procedural_environment('studio').")
        if not isinstance(env_strength, (int, float)) or env_strength < 0:
            raise ValueError(f"env_strength must be >= 0, got {env_strength!r}.")
        self.environment = environment
        self.env_strength = float(env_strength)
        self.env_rotation_deg = float(env_rotation_deg) % 360.0
        self.use_bvh = len(self.primitives) >= 8 if use_bvh is None \
            else bool(use_bvh)
        # Python BVH is built lazily (see .bvh property): with the Rust
        # backend the BVH lives in Rust and Python never pays to build
        # its own copy unless someone inspects scene.bvh.
        self._bvh_cache = _BVH_UNSET
        self.backend = _resolve_backend(backend)
        self._rust = None
        if self.backend == "rust":
            try:
                self._rust = _RustScene(self)
            except Exception:
                if backend == "rust" or \
                        os.environ.get("ASHEN_PATHTRACE_BACKEND") == "rust":
                    raise
                self.backend = "python"  # auto: fall back, never crash

    @property
    def bvh(self):
        """Python BVH (built on first access; None when use_bvh=False).
        With backend='rust' traversal happens in Rust -- this exists
        for inspection/back-compat, not for the hot path."""
        if self._bvh_cache is _BVH_UNSET:
            self._bvh_cache = BVH(self.primitives) if self.use_bvh else None
        return self._bvh_cache

    @bvh.setter
    def bvh(self, value):
        self._bvh_cache = value

    def close(self):
        """Release the Rust-side scene handle (idempotent). The scene
        falls back to Python afterwards."""
        if getattr(self, "_rust", None) is not None:
            self._rust.close()
            self._rust = None
            self.backend = "python"

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_rust"] = None          # ctypes handle: not picklable
        state.pop("_bvh_cache", None)  # sentinel is not picklable either
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._bvh_cache = _BVH_UNSET
        self._rust = None
        # id() keys do not survive pickling; rebuild the MIS light
        # index against the unpickled sphere objects (workers>1).
        self._light_index_by_id = {id(s): i
                                   for i, s in enumerate(self.lights)}
        if self.backend == "rust":
            if _rust_library() is not None:
                self._rust = _RustScene(self)
            else:
                self.backend = "python"

    # -- exact tests --------------------------------------------------------
    @staticmethod
    def _sphere_t(sphere, origin, direction, t_min, t_max):
        oc = _sub(origin, sphere.center)
        half_b = _dot(oc, direction)          # direction is unit length
        c = _dot(oc, oc) - sphere.radius * sphere.radius
        disc = half_b * half_b - c
        if disc < 0.0:
            return None
        root = math.sqrt(disc)
        t = -half_b - root
        if t < t_min or t > t_max:
            t = -half_b + root
            if t < t_min or t > t_max:
                return None
        return t

    @staticmethod
    def _triangle_t(tri, origin, direction, t_min, t_max):
        """Moeller-Trumbore. Returns (t, u, v) barycentric or None.

        det sign encodes facing: det>0 = front (against winding normal).
        Single-sided triangles cull det<=0; double-sided accept both.
        """
        e1, e2 = tri._e1, tri._e2
        dx, dy, dz = direction
        # pvec = direction x e2
        px = dy * e2[2] - dz * e2[1]
        py = dz * e2[0] - dx * e2[2]
        pz = dx * e2[1] - dy * e2[0]
        det = e1[0] * px + e1[1] * py + e1[2] * pz
        if tri.double_sided:
            if -1e-12 < det < 1e-12:
                return None
        elif det < 1e-12:
            return None
        inv_det = 1.0 / det
        tx, ty, tz = origin[0] - tri.v0[0], origin[1] - tri.v0[1], \
            origin[2] - tri.v0[2]
        u = (tx * px + ty * py + tz * pz) * inv_det
        if u < 0.0 or u > 1.0:
            return None
        # qvec = tvec x e1
        qx = ty * e1[2] - tz * e1[1]
        qy = tz * e1[0] - tx * e1[2]
        qz = tx * e1[1] - ty * e1[0]
        v = (dx * qx + dy * qy + dz * qz) * inv_det
        if v < 0.0 or u + v > 1.0:
            return None
        t = (e2[0] * qx + e2[1] * qy + e2[2] * qz) * inv_det
        if t < t_min or t > t_max:
            return None
        return t, u, v

    def intersect(self, origin, direction, t_min=_EPS, t_max=math.inf,
                  ray_kind="camera"):
        """Nearest Hit along the ray, or None. Direction need not be
        unit. ray_kind (camera/diffuse/glossy/transmission/scatter/
        shadow) applies per-object RayVisibility."""
        direction = _norm(_vec3(direction, "ray direction", "direction=(0, 1, 0)"))
        origin = _vec3(origin, "ray origin", "origin=(0, -5, 1)")
        return self._intersect(origin, direction, t_min, t_max,
                               ray_kind=_ray_kind(ray_kind))

    def intersect_batch(self, rays, threads=None):
        """[Hit | None] for [(origin, direction), ...] -- the fast way
        to fire many rays (BVH in Rust, one ctypes call for the batch;
        Python loop otherwise). Directions need not be unit."""
        prepared = [(_vec3(o, "ray origin", "origin=(0, -5, 1)"),
                     _norm(_vec3(d, "ray direction",
                                 "direction=(0, 1, 0)")))
                    for o, d in rays]
        rust = self._rust
        if rust is not None and rust.advanced \
                and not self._has_ray_visibility:
            found = rust.intersect_batch(
                prepared, threads or min(8, os.cpu_count() or 1))
            hits = []
            for (origin, direction), hit in zip(prepared, found):
                if hit is None:
                    hits.append(None)
                    continue
                best_t, code, bary = hit
                if code >= 0:
                    prim = self.primitives[code]
                    hits.append(self._make_hit(
                        origin, direction, best_t, prim, None,
                        bary if type(prim) is Triangle else None))
                else:
                    hits.append(self._make_hit(
                        origin, direction, best_t, None,
                        self.planes[-1 - code], None))
            return hits
        return [self._intersect(o, d) for o, d in prepared]

    def bvh_stats(self):
        """BVH shape: Rust SAH stats when the Rust backend is live,
        else the Python median-split tree's node/leaf counts."""
        if self._rust is not None:
            return {"backend": "rust", **self._rust.stats()}
        bvh = self.bvh
        if bvh is None:
            return {"backend": "python", "bvh_nodes": 0,
                    "primitives": len(self.primitives), "use_bvh": False}
        leaves = sum(1 for node in bvh.nodes if node[9] > 0)
        return {"backend": "python", "bvh_nodes": len(bvh.nodes),
                "bvh_leaves": leaves,
                "primitives": len(self.primitives), "use_bvh": True}

    def _intersect(self, origin, direction, t_min=_EPS, t_max=math.inf,
                   shade=True, ray_kind="camera"):
        """intersect() for callers that already hold a unit direction.

        Rust backend: BVH traversal + sphere/triangle/plane tests run
        in Rust; the Hit (normals, UVs, texture shading) is built here
        exactly as the Python path builds it. Python backend:
        _intersect_python, the reference implementation.
        """
        rust = self._rust
        if rust is not None and not self._has_ray_visibility:
            found = rust.intersect(origin, direction, t_min, t_max)
            if found is None:
                return None
            best_t, code, bary = found
            if code >= 0:
                prim = self.primitives[code]
                return self._make_hit(origin, direction, best_t, prim, None,
                                      bary if type(prim) is Triangle
                                      else None, shade=shade)
            return self._make_hit(origin, direction, best_t, None,
                                  self.planes[-1 - code], None, shade=shade)
        return self._intersect_python(origin, direction, t_min, t_max,
                                      shade=shade, ray_kind=ray_kind)

    def _intersect_python(self, origin, direction, t_min=_EPS,
                          t_max=math.inf, shade=True, ray_kind="camera"):
        """Pure-Python reference intersect (see _intersect)."""
        ox, oy, oz = origin
        dx, dy, dz = direction
        best_t, best_prim, best_plane, best_bary = t_max, None, None, None
        if self.bvh is not None:
            indices = self.bvh.candidates(origin, direction, t_min, best_t)
        else:
            indices = range(len(self.primitives))
        for i in indices:
            prim = self.primitives[i]
            if not prim.ray_visibility.visible_to(ray_kind):
                continue
            if type(prim) is Sphere:
                cx, cy, cz = prim.center
                ocx, ocy, ocz = ox - cx, oy - cy, oz - cz
                half_b = ocx * dx + ocy * dy + ocz * dz
                c = ocx * ocx + ocy * ocy + ocz * ocz \
                    - prim.radius * prim.radius
                disc = half_b * half_b - c
                if disc < 0.0:
                    continue
                root = math.sqrt(disc)
                t = -half_b - root
                if t < t_min or t > best_t:
                    t = -half_b + root
                    if t < t_min or t > best_t:
                        continue
                best_t, best_prim, best_plane, best_bary = t, prim, None, None
            else:  # Triangle: Moeller-Trumbore inlined (see _triangle_t)
                e1, e2 = prim._e1, prim._e2
                px = dy * e2[2] - dz * e2[1]
                py = dz * e2[0] - dx * e2[2]
                pz = dx * e2[1] - dy * e2[0]
                det = e1[0] * px + e1[1] * py + e1[2] * pz
                if prim.double_sided:
                    if -1e-12 < det < 1e-12:
                        continue
                elif det < 1e-12:
                    continue
                inv_det = 1.0 / det
                tx, ty, tz = ox - prim.v0[0], oy - prim.v0[1], oz - prim.v0[2]
                u = (tx * px + ty * py + tz * pz) * inv_det
                if u < 0.0 or u > 1.0:
                    continue
                qx = ty * e1[2] - tz * e1[1]
                qy = tz * e1[0] - tx * e1[2]
                qz = tx * e1[1] - ty * e1[0]
                v = (dx * qx + dy * qy + dz * qz) * inv_det
                if v < 0.0 or u + v > 1.0:
                    continue
                t = (e2[0] * qx + e2[1] * qy + e2[2] * qz) * inv_det
                if t < t_min or t > best_t:
                    continue
                best_t, best_prim, best_plane = t, prim, None
                best_bary = (1.0 - u - v, u, v)
        for plane in self.planes:
            if not plane.ray_visibility.visible_to(ray_kind):
                continue
            nx, ny, nz = plane.normal
            denom = dx * nx + dy * ny + dz * nz
            if -1e-12 < denom < 1e-12:
                continue
            px, py, pz = plane.point
            t = ((px - ox) * nx + (py - oy) * ny + (pz - oz) * nz) / denom
            if t_min <= t <= best_t:
                best_t, best_prim, best_plane, best_bary = t, None, plane, None
        if best_prim is None and best_plane is None:
            return None
        return self._make_hit(origin, direction, best_t, best_prim,
                              best_plane, best_bary, shade=shade)

    def _make_hit(self, origin, direction, best_t, best_prim, best_plane,
                  best_bary, shade=True):
        """Build the Hit for a known closest primitive/plane. Shared by
        the Python and Rust intersect paths so normals, UVs, checker
        and texture shading are identical either way."""
        ox, oy, oz = origin
        dx, dy, dz = direction
        best_sphere = best_prim if type(best_prim) is Sphere else None
        point = (ox + dx * best_t, oy + dy * best_t, oz + dz * best_t)
        if best_sphere is not None:
            s = best_sphere
            inv_r = 1.0 / s.radius
            outward = ((point[0] - s.center[0]) * inv_r,
                       (point[1] - s.center[1]) * inv_r,
                       (point[2] - s.center[2]) * inv_r)
            front = dx * outward[0] + dy * outward[1] + dz * outward[2] < 0.0
            normal = outward if front else (-outward[0], -outward[1], -outward[2])
            mat = s.material
            if mat.texture is None and mat.roughness_texture is None \
                    and mat.bump_texture is None and mat.normal_texture is None \
                    and (mat.shader_graph is None or not shade):
                return Hit(best_t, point, normal, mat, mat.albedo, front,
                           roughness=mat.roughness, primitive=s)
            # spherical UV (v up) + tangent frame from outward normal
            uv = (0.5 + math.atan2(outward[1], outward[0]) / math.tau,
                  0.5 + math.asin(max(-1.0, min(1.0, outward[2]))) / math.pi)
            phi = math.atan2(outward[1], outward[0])
            tangent = (-math.sin(phi), math.cos(phi), 0.0)
            if not front:
                tangent = tuple(-v for v in tangent)
            bitangent = _cross(normal, tangent)
            if mat.shader_graph is not None and shade:
                mat, albedo, roughness, shading = _resolve_shader_graph(
                    mat, _graph_context(
                        self, direction, point, uv, normal, tangent,
                        bitangent, _sub(point, s.center),
                        tuple(outward[i] * 0.5 + 0.5 for i in range(3)),
                        primitive=s, true_normal=outward,
                        front_face=front, pointiness=1.0,
                        object_location=s.center),
                    uv, normal, tangent, bitangent)
            else:
                albedo, roughness, shading = _shade_surface(
                    mat, mat.albedo, uv, normal, tangent, bitangent)
            return Hit(best_t, point, shading, mat, albedo, front,
                       uv=uv, roughness=roughness, primitive=s)
        if best_prim is not None:  # Triangle
            tri = best_prim
            w0, w1, w2 = best_bary
            geo = tri._normal
            front = dx * geo[0] + dy * geo[1] + dz * geo[2] < 0.0
            if tri.normals is not None:
                n0, n1, n2 = tri.normals
                interp = (w0 * n0[0] + w1 * n1[0] + w2 * n2[0],
                          w0 * n0[1] + w1 * n1[1] + w2 * n2[1],
                          w0 * n0[2] + w1 * n1[2] + w2 * n2[2])
                # Degenerate interpolation (opposing normals) -> flat.
                normal = _norm(interp) if _dot(interp, interp) > 1e-12 \
                    else geo
            else:
                normal = geo
            if not front:
                normal = (-normal[0], -normal[1], -normal[2])
            if tri.uvs is not None:
                uv = (w0 * tri.uvs[0][0] + w1 * tri.uvs[1][0]
                      + w2 * tri.uvs[2][0],
                      w0 * tri.uvs[0][1] + w1 * tri.uvs[1][1]
                      + w2 * tri.uvs[2][1])
            else:
                uv = (w1, w2)  # barycentric fallback, still texture-usable
            mat = tri.material
            if mat.texture is None and mat.roughness_texture is None \
                    and mat.bump_texture is None and mat.normal_texture is None \
                    and (mat.shader_graph is None or not shade):
                return Hit(best_t, point, normal, mat, mat.albedo, front,
                           uv=uv, roughness=mat.roughness, primitive=tri,
                           barycentric=best_bary)
            # Tangent along e1 projected off the shading normal.
            e1 = tri._e1
            d = _dot(e1, normal)
            tangent_raw = _sub(e1, _mul(normal, d))
            if _dot(tangent_raw, tangent_raw) < 1e-12:
                helper = (0.0, 0.0, 1.0) if abs(normal[2]) < 0.9 \
                    else (1.0, 0.0, 0.0)
                tangent_raw = _cross(helper, normal)
            tangent = _norm(tangent_raw)
            bitangent = _cross(normal, tangent)
            if mat.shader_graph is not None and shade:
                lo, hi = tri.bounds
                generated = tuple(
                    (point[i] - lo[i]) / (hi[i] - lo[i])
                    if hi[i] > lo[i] else 0.5 for i in range(3))
                mat, albedo, roughness, shading = _resolve_shader_graph(
                    mat, _graph_context(
                        self, direction, point, uv, normal, tangent,
                        bitangent, _sub(point, tri.centroid), generated,
                        primitive=tri, true_normal=geo, front_face=front,
                        parametric=best_bary,
                        object_location=tri.centroid),
                    uv, normal, tangent, bitangent)
            else:
                albedo, roughness, shading = _shade_surface(
                    mat, mat.albedo, uv, normal, tangent, bitangent)
            return Hit(best_t, point, shading, mat, albedo, front,
                       uv=uv, roughness=roughness, primitive=tri,
                       barycentric=best_bary)
        plane = best_plane
        front = dx * plane.normal[0] + dy * plane.normal[1] \
            + dz * plane.normal[2] < 0.0
        normal = plane.normal if front else tuple(-v for v in plane.normal)
        mat = plane.material
        # world-space UV along the plane's tangent axes
        helper = (0.0, 0.0, 1.0) if abs(plane.normal[2]) < 0.9 else (1.0, 0.0, 0.0)
        tangent = _norm(_cross(helper, plane.normal))
        bitangent = _cross(plane.normal, tangent)
        rel = _sub(point, plane.point)
        uv = (_dot(rel, tangent) * plane.uv_scale,
              _dot(rel, bitangent) * plane.uv_scale)
        if mat.texture is None and mat.roughness_texture is None \
                and mat.bump_texture is None and mat.normal_texture is None \
                and (mat.shader_graph is None or not shade):
            return Hit(best_t, point, normal, mat, plane.albedo_at(point),
                       front, uv=uv, roughness=mat.roughness, primitive=plane)
        if mat.shader_graph is not None and shade:
            mat, albedo, roughness, shading = _resolve_shader_graph(
                mat, _graph_context(
                    self, direction, point, uv, normal, tangent, bitangent,
                    rel, (uv[0] % 1.0, uv[1] % 1.0, 0.0),
                    primitive=plane, true_normal=plane.normal,
                    front_face=front, object_location=plane.point),
                uv, normal, tangent, bitangent)
        else:
            albedo, roughness, shading = _shade_surface(
                mat, plane.albedo_at(point), uv, normal, tangent, bitangent)
        return Hit(best_t, point, shading, mat, albedo, front,
                   uv=uv, roughness=roughness, primitive=plane)

    def occluded(self, origin, direction, max_t=math.inf):
        """Shadow-ray test: anything shadow-visible between origin
        and max_t? (RayVisibility(shadow=False) never occludes.)"""
        direction = _norm(_vec3(direction, "ray direction", "direction=(0, 1, 0)"))
        origin = _vec3(origin, "ray origin", "origin=(0, -5, 1)")
        return self._occluded(origin, direction, max_t)

    def _occluded(self, origin, direction, max_t=math.inf):
        """Any-hit version for shadow rays: stops at the first blocker."""
        if self._rust is not None and not self._has_ray_visibility:
            return self._rust.occluded(origin, direction, max_t)
        if self.bvh is not None:
            indices = self.bvh.candidates(origin, direction, _EPS, max_t)
        else:
            indices = range(len(self.primitives))
        for i in indices:
            prim = self.primitives[i]
            if not prim.ray_visibility.shadow:
                continue
            if type(prim) is Sphere:
                if self._sphere_t(prim, origin, direction,
                                  _EPS, max_t) is not None:
                    return True
            elif self._triangle_t(prim, origin, direction,
                                  _EPS, max_t) is not None:
                return True
        for plane in self.planes:
            if not plane.ray_visibility.shadow:
                continue
            denom = _dot(direction, plane.normal)
            if abs(denom) >= 1e-12:
                t = _dot(_sub(plane.point, origin), plane.normal) / denom
                if _EPS <= t <= max_t:
                    return True
        return False

    def _shadow_transmittance(self, origin, direction, max_t=math.inf,
                              caustics=True):
        """RGB light fraction reaching origin along direction.

        Opaque blockers give 0; transmissive (glass) blockers attenuate
        and tint instead of blacking out -- the straight-through shadow
        approximation that sits under the real focused caustic. With
        caustics=False glass blocks fully. The medium, if any, applies
        deterministic Beer attenuation exp(-density * length_inside).
        """
        transmittance = [1.0, 1.0, 1.0]
        pos, remaining = origin, max_t
        for _ in range(16):
            hit = self._intersect(pos, direction, _EPS, remaining,
                                  shade=False, ray_kind="shadow")
            if hit is None:
                break
            mat = hit.material
            if mat.shader_graph is not None:
                # shade=False skipped the graph; re-hit shaded so a
                # Transparent/Holdout/Volume graph attenuates correctly.
                shaded = self._intersect(pos, direction, _EPS, remaining,
                                         shade=True, ray_kind="shadow")
                if shaded is not None:
                    hit, mat = shaded, shaded.material
            advance = hit.t + 1e-3
            if mat.volume_density > 0.0 and hit.front_face:
                exit_hit = self._intersect(
                    _add(hit.point, _mul(direction, 1e-3)), direction,
                    _EPS, remaining, shade=False, ray_kind="shadow")
                dist = exit_hit.t + 1e-3 if exit_hit is not None else 0.0
                for c in range(3):
                    sigma_t = mat.volume_density * (
                        mat.volume_color[c]
                        + 1.0 - mat.volume_absorption_color[c])
                    transmittance[c] *= math.exp(-sigma_t * dist)
                advance += dist + 1e-3
            else:
                for c in range(3):
                    glass_c = mat.transmission \
                        * (0.35 + 0.65 * hit.albedo[c]) if caustics else 0.0
                    transmittance[c] *= (1.0 - mat.holdout) * (
                        (1.0 - mat.alpha) * mat.transparent_color[c]
                        + mat.alpha * glass_c)
            if max(transmittance) < 1e-4:
                return (0.0, 0.0, 0.0)
            pos = _add(pos, _mul(direction, advance))
            remaining -= advance
            if remaining <= 0.0:
                break
        if self.medium is not None and self.medium.density > 0.0:
            cap = max_t if math.isfinite(max_t) \
                else self.medium.sky_distance
            t0, t1 = self.medium.segment(origin, direction, cap)
            if t1 > t0:
                att = math.exp(-self.medium.density * (t1 - t0))
                transmittance = [t * att for t in transmittance]
        return tuple(transmittance)

    def _light_pdf(self, from_point, hit):
        """Solid-angle pdf of sampling hit's emissive sphere from
        from_point by the NEE technique: uniform cone toward the
        sphere, pdf = choice / (2*pi*(1-cos_max)). Inside the sphere
        the cone is undefined and NEE uses uniform-area, so this does
        too. Keep in sync with Rust Scene::light_pdf."""
        sphere = hit.primitive
        index = self._light_index_by_id.get(id(sphere))
        if index is None or self._light_power_total <= 0.0:
            return 0.0
        choice = self._light_powers[index] / self._light_power_total
        to_center = _sub(sphere.center, from_point)
        dist2 = _dot(to_center, to_center)
        r2 = sphere.radius ** 2
        if dist2 > r2:
            cos_max = math.sqrt(max(0.0, 1.0 - r2 / dist2))
            # 1-cos_max stably: (r2/dist2)/(1+cos_max) -- the direct
            # form underflows to 0.0 for far/small lights (grazing
            # hits on infinite planes) and divided by zero.
            return choice * (1.0 + cos_max) * dist2 \
                / (2.0 * math.pi * r2)
        to_point = _sub(hit.point, from_point)
        pdist2 = _dot(to_point, to_point)
        if pdist2 <= 0.0:
            return 0.0
        outward = _mul(_sub(hit.point, sphere.center), 1.0 / sphere.radius)
        cos_light = _dot(outward, _mul(to_point, -1.0 / math.sqrt(pdist2)))
        if cos_light <= 0.0:
            return 0.0
        return choice * pdist2 / (4.0 * math.pi * r2 * cos_light)

    def sky(self, direction, include_sun_disc=True):
        """Environment radiance if an HDRI is set, else the sky gradient
        plus the sun disc (radiance sun_power / disc solid angle, soft
        edge). include_sun_disc=False is for diffuse/volume bounces,
        whose sun contribution already arrived via next-event estimation
        -- counting the disc too would double the sun."""
        if self.environment is not None:
            rad = self.environment.sample_direction(
                direction, rotation_deg=self.env_rotation_deg)
            return tuple(c * self.env_strength * self.world_strength
                         for c in rad)
        k = min(1.0, max(0.0, 0.5 + 0.5 * direction[2]))
        k = k ** 0.7
        colour = [(h + (z - h) * k) * self.world_strength
                  for h, z in zip(self.sky_horizon, self.sky_zenith)]
        if include_sun_disc and self.sun_power > 0.0 \
                and self.sun_angle_deg > 0.0:
            cos_angle = math.cos(math.radians(self.sun_angle_deg))
            cos_edge = math.cos(math.radians(self.sun_angle_deg * 0.8))
            d = _dot(direction, self.sun_direction)
            if d > cos_angle:
                # Smoothstep across the outer 20% of the disc radius.
                s = min(1.0, (d - cos_angle) / max(cos_edge - cos_angle, 1e-9))
                disc = s * s * (3.0 - 2.0 * s)
                solid_angle = 2.0 * math.pi * (1.0 - cos_angle)
                radiance = self.sun_power / solid_angle * disc
                for c in range(3):
                    colour[c] += self.sun_colour[c] * radiance
        return tuple(colour)


# --------------------------------------------------------------------------
# Shading pieces
# --------------------------------------------------------------------------
def fresnel_schlick(cos_theta, f0):
    """Schlick approximation; f0 is a scalar or RGB tuple."""
    m = 1.0 - min(1.0, max(0.0, cos_theta))
    m5 = m * m * m * m * m
    if isinstance(f0, tuple):
        return tuple(f + (1.0 - f) * m5 for f in f0)
    return f0 + (1.0 - f0) * m5


def ggx_distribution(cos_half, roughness):
    """GGX/Trowbridge-Reitz normal distribution (peak at cos_half=1)."""
    alpha = max(roughness, 0.02) ** 2
    a2 = alpha * alpha
    denom = cos_half * cos_half * (a2 - 1.0) + 1.0
    return a2 / (math.pi * denom * denom)


def fresnel_dielectric(cos_theta_i, n1, n2):
    """Exact unpolarised Fresnel reflectance at an n1 -> n2 interface.

    cos_theta_i is against the interface normal on the incident side.
    Returns 1.0 under total internal reflection. At normal incidence
    air->glass (1 -> 1.5) this is exactly 0.04.
    """
    cos_i = min(1.0, max(0.0, cos_theta_i))
    sin2_t = (n1 / n2) ** 2 * (1.0 - cos_i * cos_i)
    if sin2_t >= 1.0:
        return 1.0  # total internal reflection
    cos_t = math.sqrt(1.0 - sin2_t)
    r_s = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)
    r_p = (n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i)
    return 0.5 * (r_s * r_s + r_p * r_p)


def reflect_direction(direction, normal):
    """Mirror reflection of unit direction about unit normal."""
    return _sub(direction, _mul(normal, 2.0 * _dot(direction, normal)))


def refract_direction(direction, normal, eta):
    """Snell refraction. direction unit, normal unit AGAINST the ray
    (dot(direction, normal) < 0), eta = n_incident / n_transmitted.
    Returns the unit transmitted direction, or None on total internal
    reflection."""
    cos_i = -_dot(direction, normal)
    sin2_t = eta * eta * (1.0 - cos_i * cos_i)
    if sin2_t >= 1.0:
        return None
    cos_t = math.sqrt(1.0 - sin2_t)
    return _norm(_add(_mul(direction, eta),
                      _mul(normal, eta * cos_i - cos_t)))


def mis_weight(pdf_a, pdf_b):
    """Power-heuristic (beta=2) MIS weight for technique A vs B.
    mis_weight(a, b) + mis_weight(b, a) == 1 whenever either pdf > 0."""
    a2, b2 = pdf_a * pdf_a, pdf_b * pdf_b
    total = a2 + b2
    return a2 / total if total > 0.0 else 0.0


def hg_phase(cos_theta, g):
    """Henyey-Greenstein phase function (integrates to 1 over the
    sphere). g=0 -> 1/(4pi) isotropic; g>0 forward-scattering."""
    denom = 1.0 + g * g - 2.0 * g * cos_theta
    return (1.0 - g * g) / (4.0 * math.pi * denom ** 1.5)


def _sample_hg(rng, direction, g):
    """Sample a Henyey-Greenstein scattered direction about direction."""
    if abs(g) < 1e-3:
        cos_theta = 1.0 - 2.0 * rng.random()
    else:
        s = (1.0 - g * g) / (1.0 - g + 2.0 * g * rng.random())
        cos_theta = (1.0 + g * g - s * s) / (2.0 * g)
    cos_theta = min(1.0, max(-1.0, cos_theta))
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    phi = math.tau * rng.random()
    helper = (0.0, 0.0, 1.0) if abs(direction[2]) < 0.9 else (1.0, 0.0, 0.0)
    tangent = _norm(_cross(helper, direction))
    bitangent = _cross(direction, tangent)
    return _norm(_add(_add(_mul(tangent, sin_theta * math.cos(phi)),
                           _mul(bitangent, sin_theta * math.sin(phi))),
                      _mul(direction, cos_theta)))


def _random_unit_vector(rng):
    z = 1.0 - 2.0 * rng.random()
    phi = math.tau * rng.random()
    r = math.sqrt(max(0.0, 1.0 - z * z))
    return (r * math.cos(phi), r * math.sin(phi), z)


def _random_cosine_hemisphere(rng, normal):
    """Cosine-weighted direction about normal (diffuse bounce)."""
    r1, r2 = rng.random(), rng.random()
    phi = math.tau * r1
    r = math.sqrt(r2)
    x, y = r * math.cos(phi), r * math.sin(phi)
    z = math.sqrt(max(0.0, 1.0 - r2))
    helper = (0.0, 0.0, 1.0) if abs(normal[2]) < 0.9 else (1.0, 0.0, 0.0)
    tangent = _norm(_cross(helper, normal))
    bitangent = _cross(normal, tangent)
    return _norm(_add(_add(_mul(tangent, x), _mul(bitangent, y)),
                      _mul(normal, z)))


def _random_in_sphere(rng):
    while True:
        p = (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
        if _dot(p, p) < 1.0:
            return p


def _blackbody_rgb(temperature):
    """Normalised Planckian RGB (Tanner Helland fit, linearised);
    mirrors sss_volume.blackbody_rgb."""
    t = temperature / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        b = 0.0 if t <= 19.0 else \
            138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * (t - 60.0) ** -0.1332047592
        g = 288.1221695283 * (t - 60.0) ** -0.0755148492
        b = 255.0
    lin = tuple((max(0.0, min(255.0, v)) / 255.0) ** 2.2
                for v in (r, g, b))
    peak = max(lin) or 1.0
    return tuple(c / peak for c in lin)


def _trace(scene, origin, direction, max_depth, rng, *, mis=True,
           caustics=True, light_path=None, pass_acc=None):
    """One path. Returns (linear RGB, rays cast including shadow rays).

    Path state that matters for correctness:
      prev_kind -- how the current ray was generated: 'primary',
        'diffuse', 'specular', 'dielectric' or 'volume'. Delta-like
        kinds (primary/specular/dielectric) see emission, the sun disc
        and the environment at full weight; diffuse rays are MIS-weighted
        against light sampling (or suppressed when mis=False, the old
        estimator); volume rays already counted the sun by in-scatter
        NEE, so they exclude the sun disc.
      prev_pdf / prev_point -- diffuse BSDF pdf and vertex the current
        ray left, for the MIS weight when it lands on an area light.
      visited_diffuse -- a diffuse vertex happened earlier on the path;
        diffuse -> dielectric -> light is a caustic path, killed when
        caustics=False (direct view through glass still works).
    """
    if light_path is None:
        light_path = scene.light_path or LightPath()
    if light_path.total is not None:
        max_depth = min(max_depth, light_path.total)
    bounce_counts = {"diffuse": 0, "glossy": 0, "transmission": 0,
                     "volume": 0}
    radiance = [0.0, 0.0, 0.0]
    throughput = (1.0, 1.0, 1.0)
    rays = 0
    prev_kind = "primary"
    prev_pdf = None
    prev_point = None
    visited_diffuse = False
    # Light-pass attribution (see module docstring): None = primary
    # vertex (direct split); after the first bounce / volume scatter
    # it is that lobe's name for the rest of the path.
    pass_bucket = None
    medium = scene.medium
    for _bounce in range(max_depth + 1):
        rays += 1
        hit = scene._intersect(
            origin, direction,
            ray_kind={"primary": "camera", "diffuse": "diffuse",
                      "specular": "glossy",
                      "dielectric": "transmission",
                      "volume": "scatter"}[prev_kind])

        # -- volumetrics: free-flight sampling inside the medium --------
        if medium is not None and medium.density > 0.0:
            seg_max = hit.t if hit is not None else medium.sky_distance
            t0, t1 = medium.segment(origin, direction, seg_max)
            if t1 > t0:
                free = -math.log(1.0 - rng.random()) / medium.density
                if free < t1 - t0:
                    point = _add(origin, _mul(direction, t0 + free))
                    if scene.sun_power > 0.0:
                        rays += 1
                        shadow = scene._shadow_transmittance(
                            point, scene.sun_direction, caustics=caustics)
                        phase = hg_phase(
                            _dot(direction, scene.sun_direction),
                            medium.anisotropy)
                        for c in range(3):
                            _v = throughput[c] * medium.albedo[c] \
                                * phase * scene.sun_power \
                                * scene.sun_colour[c] * shadow[c]
                            radiance[c] += _v
                            if pass_acc is not None:
                                pass_acc["volume"][c] += _v
                    for c in range(3):
                        _v = throughput[c] * medium.emission[c]
                        radiance[c] += _v
                        if pass_acc is not None:
                            pass_acc["volume"][c] += _v
                    throughput = tuple(throughput[c] * medium.albedo[c]
                                       for c in range(3))
                    bounce_counts["volume"] += 1
                    if max(throughput) < 1e-3 or _bounce == max_depth \
                            or bounce_counts["volume"] > light_path.volume:
                        break
                    direction = _sample_hg(rng, direction, medium.anisotropy)
                    origin = point
                    if pass_bucket is None:
                        pass_bucket = "volume"
                    prev_kind, prev_pdf, prev_point = "volume", None, point
                    continue
                # No scatter on this segment: the free-flight sample IS
                # the transmittance estimator, so throughput is untouched.

        if hit is None:
            # Environment / sky / sun-disc on a miss, weighted by how the
            # ray was generated (see prev_kind above). With an HDRI and
            # MIS, a diffuse miss is weighted against the env pdf; with
            # mis=False it is suppressed (NEE already counted it).
            caustic_path = prev_kind == "dielectric" and visited_diffuse
            if caustic_path and not caustics:
                pass
            elif scene.environment is not None:
                weight = 1.0
                if prev_kind == "diffuse":
                    if not mis:
                        weight = 0.0
                    else:
                        pdf_env = scene.environment.pdf_direction(
                            direction, rotation_deg=scene.env_rotation_deg)
                        weight = mis_weight(prev_pdf or 0.0, pdf_env)
                if weight > 0.0:
                    sky = scene.sky(direction)
                    for c in range(3):
                        _v = throughput[c] * sky[c] * weight
                        radiance[c] += _v
                        if pass_acc is not None:
                            pass_acc[pass_bucket or "environment"][c] += _v
            else:
                # Sun disc only for primary rays and dielectric paths
                # (glints/caustics: glass has no sun-NEE specular term).
                # Diffuse/specular/volume bounces already counted the sun
                # via NEE (GGX spec included); counting the disc there
                # too double-counts it and fireflies through the rough
                # specular jitter.
                include_disc = prev_kind == "primary" or (
                    prev_kind == "dielectric" and caustics)
                sky = scene.sky(direction, include_sun_disc=include_disc)
                if prev_kind == "diffuse" and scene.light_portals \
                        and prev_point is not None:
                    # MIS vs portal technique: a diffuse bounce that
                    # exits through a portal is weighted against the
                    # portal pdf for that direction (no double count,
                    # sky outside portals keeps full weight).
                    _ppdf = _portal_pdf(scene, prev_point, direction)
                    if _ppdf > 0.0:
                        _w = mis_weight(prev_pdf or 0.0, _ppdf)
                        sky = tuple(c * _w for c in sky)
                for c in range(3):
                    _v = throughput[c] * sky[c]
                    radiance[c] += _v
                    if pass_acc is not None:
                        pass_acc[pass_bucket or "environment"][c] += _v
            break

        mat = hit.material
        # wave10: Holdout terminates the path (transparent hole, no
        # radiance added); stochastic so MixShader fac blends correctly.
        if mat.holdout > 0.0 and rng.random() < mat.holdout:
            break
        # wave10: interior Volume -- deterministic homogeneous march
        # over the chord to the exit surface (exact segment solution,
        # sun in-scatter shadowed at the midpoint).  The surface itself
        # is alpha=0, so the exit hit passes straight through below.
        if mat.volume_density > 0.0 and hit.front_face:
            exit_hit = scene._intersect(
                _add(hit.point, _mul(direction, 1e-3)), direction,
                shade=False,
                ray_kind={"primary": "camera", "diffuse": "diffuse",
                          "specular": "glossy",
                          "dielectric": "transmission",
                          "volume": "scatter"}[prev_kind])
            if exit_hit is not None:
                dist = exit_hit.t + 1e-3
                shadow = (1.0, 1.0, 1.0)
                if scene.sun_power > 0.0:
                    rays += 1
                    mid = _add(hit.point, _mul(direction, dist * 0.5))
                    shadow = scene._shadow_transmittance(
                        mid, scene.sun_direction, caustics=caustics)
                phase_gain = 4.0 * math.pi * hg_phase(
                    _dot(direction, scene.sun_direction),
                    mat.volume_anisotropy)
                bb = _blackbody_rgb(mat.volume_temperature)
                for c in range(3):
                    sigma_s = mat.volume_density * mat.volume_color[c]
                    sigma_t = sigma_s + mat.volume_density * (
                        1.0 - mat.volume_absorption_color[c])
                    emit = mat.volume_density * (
                        mat.volume_emission_color[c]
                        * mat.volume_emission_strength
                        + bb[c] * mat.volume_blackbody_tint[c]
                        * mat.volume_blackbody_intensity)
                    trans = math.exp(-sigma_t * dist)
                    source = sigma_s * scene.sun_power \
                        * scene.sun_colour[c] * shadow[c] * phase_gain \
                        + emit
                    inscatter = source / sigma_t * (1.0 - trans) \
                        if sigma_t > 0 else source * dist
                    _v = throughput[c] * inscatter
                    radiance[c] += _v
                    if pass_acc is not None:
                        pass_acc["volume"][c] += _v
                    throughput = tuple(
                        throughput[i] * (trans if i == c else 1.0)
                        for i in range(3))
                bounce_counts["volume"] += 1
                if exit_hit.primitive is hit.primitive:
                    origin = _add(exit_hit.point, _mul(direction, 1e-3))
                else:
                    # Segment ended at another object: step to just
                    # before it so the next iteration shades it.
                    origin = _add(hit.point,
                                  _mul(direction, max(dist - 2e-3, 1e-3)))
                if pass_bucket is None:
                    pass_bucket = "volume"
                prev_kind, prev_pdf, prev_point = "volume", None, hit.point
                if max(throughput) < 1e-3:
                    break
                continue
        # wave10: Transparent pass-through (alpha<1), tinted, straight
        # on; prev_kind is kept so sky/emission weighting is unchanged.
        if mat.alpha < 1.0 and rng.random() >= mat.alpha:
            throughput = tuple(throughput[c] * mat.transparent_color[c]
                               for c in range(3))
            origin = _add(hit.point, _mul(direction, 1e-3))
            if max(throughput) < 1e-3:
                break
            continue
        # Emission, MIS-weighted when a diffuse bounce found an area
        # light (the light-sampling technique at the previous vertex
        # estimates the same integral). Delta paths take it whole.
        emission_weight = 1.0
        if prev_kind == "dielectric" and visited_diffuse and not caustics:
            emission_weight = 0.0
        elif mis and prev_kind == "diffuse" and prev_point is not None \
                and max(mat.emission) > 0.0:
            pdf_light = scene._light_pdf(prev_point, hit)
            if pdf_light > 0.0:
                emission_weight = mis_weight(prev_pdf or 0.0, pdf_light)
        if emission_weight > 0.0:
            for c in range(3):
                _v = throughput[c] * mat.emission[c] * emission_weight
                radiance[c] += _v
                if pass_acc is not None:
                    pass_acc[pass_bucket or "emission"][c] += _v

        n = hit.normal
        view = _mul(direction, -1.0)
        cos_view = max(0.0, _dot(n, view))
        f0 = tuple(0.04 + (hit.albedo[c] - 0.04) * mat.metallic for c in range(3))
        if mat.transmission > 0.0:
            # Dielectric F0 from IOR, blended in by transmission.
            glass_f0 = ((mat.ior - 1.0) / (mat.ior + 1.0)) ** 2
            f0 = tuple(f0[c] + (glass_f0 - f0[c]) * mat.transmission
                       for c in range(3))
        if mat.specular_tint > 0.0 and mat.metallic < 1.0:
            _lum = max(0.2126 * hit.albedo[0] + 0.7152 * hit.albedo[1]
                       + 0.0722 * hit.albedo[2], 1e-6)
            f0 = tuple(f0[c] + (0.04 * min(2.5, hit.albedo[c] / _lum)
                                 - f0[c]) * mat.specular_tint
                       * (1.0 - mat.metallic) for c in range(3))
        fresnel = fresnel_schlick(cos_view, f0)
        # Bounce-lobe probabilities. The transmission coin IS the lobe
        # weight (chosen with prob=transmission, throughput undivided);
        # inside the opaque branch, spec_prob splits specular/diffuse.
        spec_prob = min(0.9, max(0.05, mat.metallic * 0.85
                                 + (1.0 - hit.roughness) * 0.35))
        diffuse_pdf_factor = (1.0 - mat.transmission) * (1.0 - spec_prob)
        opaque = 1.0 - mat.transmission

        # Direct sun (next-event estimation) with a shadow ray. The sun
        # is a delta light: no MIS partner, full weight. Glass attenuates
        # and tints the shadow instead of blacking it out.
        if scene.sun_power > 0.0:
            sun_dir = scene.sun_direction
            cos_sun = _dot(n, sun_dir)
            if cos_sun > 0.0 or mat.subsurface > 0.0:
                rays += 1
                shadow_origin = _add(hit.point, _mul(n, _EPS))
                # SSS backscatter must not be shadow-killed by the body
                # itself when the sun is behind it; front terms keep the
                # shadow ray.
                shadow = (1.0, 1.0, 1.0) if cos_sun <= 0.0 else \
                    scene._shadow_transmittance(shadow_origin, sun_dir,
                                                caustics=caustics)
                if max(shadow) > 0.0:
                    half = _norm(_add(view, sun_dir)) if cos_sun > 0 else n
                    cos_nh = max(0.0, _dot(n, half))
                    cos_vh = max(0.0, _dot(view, half))
                    # BSDF library: anisotropic_ggx D, smith_ggx_g,
                    # clearcoat_lobe, thin_film_rgb, conductor_fresnel,
                    # burley/oren diffuse factor. Legacy model keeps the
                    # old scalar estimator exactly (Rust parity).
                    _d_ggx = ggx_distribution(cos_nh, hit.roughness)
                    if mat.anisotropy > 0.0 and cos_sun > 0.0:
                        _tan, _bit = _basis(n)
                        _d_aniso = anisotropic_ggx(
                            half, _tan, n, hit.roughness,
                            min(mat.anisotropy, 0.99))
                    else:
                        _d_aniso = _d_ggx
                    if mat.specular_model == "ggx_vndf" and cos_sun > 0.0:
                        _f_rgb = _fresnel_rgb(mat, cos_vh, f0)
                        _g = smith_ggx_g(cos_sun, max(cos_view, 1e-6),
                                         hit.roughness)
                        spec_rgb = tuple(
                            min(16.0, _d_aniso * _g * _f_rgb[c]
                                / (4.0 * max(cos_view, 1e-6))) * opaque
                            for c in range(3))
                    else:
                        spec = _d_ggx * _fresnel_rgb(mat, cos_vh, f0)[0] \
                            * max(0.0, cos_sun) * 0.25 * opaque
                        if mat.anisotropy > 0.0 and cos_sun > 0.0:
                            spec *= max(0.05, min(8.0, _d_aniso / max(
                                _d_ggx, 1e-9)))
                        spec_rgb = (spec, spec, spec)
                    coat_spec = 0.0
                    if mat.coat > 0.0 and cos_sun > 0.0:
                        # clearcoat_lobe is f; radiance term is f*cos_i.
                        coat_spec = clearcoat_lobe(
                            cos_nh, cos_sun, max(cos_view, 1e-6),
                            mat.coat, mat.coat_roughness) \
                            * cos_sun * opaque
                    film = _thin_film_factor(mat, cos_view)
                    diffuse = (1.0 - mat.metallic) * max(0.0, cos_sun) \
                        / math.pi * (1.0 - 0.5 * mat.subsurface) * opaque \
                        * _diffuse_factor(mat, n, view, sun_dir,
                                          hit.roughness)
                    _through = max(0.0, _dot(view, _mul(sun_dir, -1.0))) ** 3
                    _grazing = (1.0 - cos_view) ** 2
                    for c in range(3):
                        extra = (spec_rgb[c] + coat_spec) * film[c]
                        sss_extra = 0.0
                        if mat.subsurface > 0.0:
                            _wrap = min(0.9, 0.55 * mat.subsurface_radius[c])
                            _wrapped = max(0.0, (cos_sun + _wrap)
                                           / (1.0 + _wrap)) ** 2
                            sss_extra = opaque * mat.subsurface \
                                * mat.subsurface_color[c] * (
                                    max(0.0, _wrapped - max(0.0, cos_sun))
                                    + _through * min(
                                        1.0, mat.subsurface_radius[c]) * 0.85
                                ) / math.pi * 2.2
                            extra += sss_extra
                        if mat.sheen > 0.0 and cos_sun > 0.0:
                            # sheen_lobe library factor (Disney retro-
                            # reflection), roughness widens via grazing.
                            extra += opaque * min(
                                2.0, sheen_lobe(cos_vh, mat.sheen)
                                * mat.sheen_color[c] * cos_sun
                                * (0.25 + _grazing)
                                / max(mat.sheen_roughness, 0.05) * 0.5)
                        _k = throughput[c] * scene.sun_power \
                            * scene.sun_colour[c] * shadow[c]
                        radiance[c] += _k * (hit.albedo[c] * diffuse
                                             + extra)
                        if pass_acc is not None:
                            if pass_bucket is not None:
                                pass_acc[pass_bucket][c] += \
                                    _k * (hit.albedo[c] * diffuse + extra)
                            else:
                                pass_acc["diffuse"][c] += _k * (
                                    hit.albedo[c] * diffuse + sss_extra)
                                pass_acc["glossy"][c] += \
                                    _k * (extra - sss_extra)

        # HDRI environment: importance-sampled next-event estimation,
        # MIS-weighted against the diffuse BSDF pdf when mis=True.
        if scene.environment is not None and scene.env_strength > 0.0 \
                and opaque > 0.0 and mat.metallic < 1.0:
            env_dir, pdf, env_rad = scene.environment.sample_importance(
                rng, rotation_deg=scene.env_rotation_deg)
            cos_env = _dot(n, env_dir)
            if cos_env > 0.0 and pdf > 0.0:
                rays += 1
                shadow_origin = _add(hit.point, _mul(n, _EPS))
                shadow = scene._shadow_transmittance(
                    shadow_origin, env_dir, caustics=caustics)
                if max(shadow) > 0.0:
                    weight = 1.0
                    if mis:
                        pdf_bsdf = diffuse_pdf_factor * cos_env / math.pi
                        weight = mis_weight(pdf, pdf_bsdf)
                    k = opaque * (1.0 - mat.metallic) * cos_env \
                        / (math.pi * pdf) * scene.env_strength * weight \
                        * _diffuse_factor(mat, n, view, env_dir,
                                          hit.roughness)
                    for c in range(3):
                        _v = throughput[c] * hit.albedo[c] \
                            * env_rad[c] * k * shadow[c]
                        radiance[c] += _v
                        if pass_acc is not None:
                            pass_acc[pass_bucket or "diffuse"][c] += _v

        # Emissive-sphere area lights: next-event estimation with MIS
        # against the diffuse BSDF pdf. This is the technique that makes
        # a small bright lamp converge instead of fireflying.
        if mis and scene.lights and opaque > 0.0 and mat.metallic < 1.0:
            pick = rng.random() * scene._light_power_total
            light, light_index = scene.lights[-1], len(scene.lights) - 1
            for idx, (candidate, power) in enumerate(
                    zip(scene.lights, scene._light_powers)):
                pick -= power
                if pick <= 0.0:
                    light, light_index = candidate, idx
                    break
            if light is not hit.primitive:
                # Uniform cone sampling toward the sphere (solid
                # angle): every sample lands on the visible cap, none
                # wasted on the back face (the old uniform-area draw
                # threw ~half away). Inside the light, uniform-area
                # fallback. 2 RNG draws either way; arithmetic mirrors
                # the Rust tracer op-for-op (same-seed parity).
                to_center = _sub(light.center, hit.point)
                dist_center2 = _dot(to_center, to_center)
                if dist_center2 > light.radius ** 2:
                    dist_center = math.sqrt(dist_center2)
                    cos_max = math.sqrt(max(
                        0.0, 1.0 - light.radius ** 2 / dist_center2))
                    cos_theta = 1.0 - rng.random() * (1.0 - cos_max)
                    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta ** 2))
                    phi = math.tau * rng.random()
                    axis = _mul(to_center, 1.0 / dist_center)
                    helper = (0.0, 0.0, 1.0) if abs(axis[2]) < 0.9 \
                        else (1.0, 0.0, 0.0)
                    tangent = _norm(_cross(helper, axis))
                    bitangent = _cross(axis, tangent)
                    light_dir = _norm(_add(
                        _add(_mul(tangent, sin_theta * math.cos(phi)),
                             _mul(bitangent, sin_theta * math.sin(phi))),
                        _mul(axis, cos_theta)))
                    half_b = _dot(_mul(to_center, -1.0), light_dir)
                    disc = max(0.0, half_b ** 2
                               - (dist_center2 - light.radius ** 2))
                    dist = -half_b - math.sqrt(disc)
                    choice = scene._light_powers[light_index] \
                        / scene._light_power_total
                    # Stable 1-cos_max (see _light_pdf): never /0.
                    pdf_light = choice * (1.0 + cos_max) * dist_center2 \
                        / (2.0 * math.pi * light.radius ** 2)
                else:
                    unit = _random_unit_vector(rng)
                    light_point = _add(light.center,
                                       _mul(unit, light.radius))
                    to_light = _sub(light_point, hit.point)
                    dist = math.sqrt(_dot(to_light, to_light))
                    light_dir = _mul(to_light, 1.0 / dist) if dist > 0 \
                        else (0.0, 0.0, 0.0)
                    cos_light = _dot(unit, _mul(light_dir, -1.0))
                    choice = scene._light_powers[light_index] \
                        / scene._light_power_total
                    pdf_light = (choice * dist * dist
                                 / (4.0 * math.pi * light.radius ** 2
                                    * cos_light)) if cos_light > 0 else 0.0
                if dist > _EPS and pdf_light > 0.0:
                    cos_surf = _dot(n, light_dir)
                    if cos_surf > 0.0:
                        rays += 1
                        shadow = scene._shadow_transmittance(
                            _add(hit.point, _mul(n, _EPS)), light_dir,
                            max_t=dist - 1e-3, caustics=caustics)
                        if max(shadow) > 0.0:
                            pdf_bsdf = diffuse_pdf_factor * cos_surf \
                                / math.pi
                            weight = mis_weight(pdf_light, pdf_bsdf)
                            k = opaque * (1.0 - mat.metallic) * cos_surf \
                                / (math.pi * pdf_light) * weight \
                                * _diffuse_factor(mat, n, view, light_dir,
                                                  hit.roughness)
                            emission = light.material.emission
                            for c in range(3):
                                _v = throughput[c] * hit.albedo[c] \
                                    * emission[c] * k * shadow[c]
                                radiance[c] += _v
                                if pass_acc is not None:
                                    pass_acc[pass_bucket
                                             or "diffuse"][c] += _v

        # Light portals: guided sky NEE through the portal rect
        # (pick_light by area*strength, uniform rect sample, shadow
        # test to the portal point, sky radiance beyond it).
        if scene.light_portals and opaque > 0.0 and mat.metallic < 1.0:
            _powers = [pt.area * pt.strength
                       for pt in scene.light_portals]
            _pi, _choice = pick_light(_powers, rng)
            portal = scene.light_portals[_pi]
            _pp = portal.sample_point(rng)
            _to = _sub(_pp, hit.point)
            _dist = math.sqrt(_dot(_to, _to))
            if _dist > _EPS:
                _pdir = _mul(_to, 1.0 / _dist)
                _cos_surf = _dot(n, _pdir)
                _cos_portal = _dot(_mul(_pdir, -1.0), portal.normal)
                if _cos_surf > 0.0 and _cos_portal > 0.0:
                    rays += 1
                    _shadow = scene._shadow_transmittance(
                        _add(hit.point, _mul(n, _EPS)), _pdir,
                        max_t=_dist - 1e-3, caustics=caustics)
                    if max(_shadow) > 0.0:
                        _pdf = _choice * _dist * _dist / (
                            portal.area * _cos_portal)
                        _sky = scene.sky(_pdir, include_sun_disc=False)
                        _pdf_bsdf = diffuse_pdf_factor * _cos_surf \
                            / math.pi
                        _k = opaque * (1.0 - mat.metallic) * _cos_surf \
                            / (math.pi * _pdf) * portal.strength \
                            * mis_weight(_pdf, _pdf_bsdf) \
                            * _diffuse_factor(mat, n, view, _pdir,
                                              hit.roughness)
                        for c in range(3):
                            _v = throughput[c] * hit.albedo[c] \
                                * _sky[c] * _k * _shadow[c]
                            radiance[c] += _v
                            if pass_acc is not None:
                                pass_acc[pass_bucket or "diffuse"][c] += _v

        if _bounce == max_depth:
            break

        # -- bounce sampling ---------------------------------------------
        # Light-path caps: a chosen lobe past its cap ends the path
        # (direct light at this vertex was already counted above).
        if mat.transmission > 0.0 and rng.random() < mat.transmission:
            if bounce_counts["transmission"] >= light_path.transmission:
                break
            bounce_counts["transmission"] += 1
            if pass_bucket is None:
                pass_bucket = "transmission"
            # Dielectric: exact Fresnel picks reflect vs refract; TIR
            # falls out of fresnel_dielectric == 1 / refract None.
            n1, n2 = (1.0, mat.ior) if hit.front_face else (mat.ior, 1.0)
            if not hit.front_face and max(mat.absorption) > 0.0:
                # Beer absorption over the segment just travelled inside.
                throughput = tuple(
                    throughput[c]
                    * math.exp(-mat.absorption[c] * hit.t)
                    for c in range(3))
            reflect_prob = fresnel_dielectric(cos_view, n1, n2)
            refracted = None
            if rng.random() >= reflect_prob:
                refracted = refract_direction(direction, n, n1 / n2)
            if refracted is None:
                new_direction = reflect_direction(direction, n)
                tint = (1.0, 1.0, 1.0)  # dielectric reflection is white
            else:
                new_direction = refracted
                tint = hit.albedo
            if hit.roughness > 0.0:  # frosted glass
                jittered = _add(new_direction, _mul(
                    _random_in_sphere(rng), hit.roughness ** 2))
                # Keep the jitter on the correct side of the interface.
                if _dot(jittered, n) * _dot(new_direction, n) > 0.0:
                    new_direction = _norm(jittered)
            throughput = tuple(throughput[c] * tint[c] for c in range(3))
            origin = _add(hit.point, _mul(new_direction, _EPS))
            direction = new_direction
            prev_kind, prev_pdf = "dielectric", None
        elif rng.random() < spec_prob:
            if bounce_counts["glossy"] >= light_path.glossy:
                break
            bounce_counts["glossy"] += 1
            if pass_bucket is None:
                pass_bucket = "glossy"
            prev_kind, prev_pdf = "specular", None
            _film = _thin_film_factor(mat, cos_view)
            if mat.specular_model == "ggx_vndf":
                # Heitz VNDF: ggx_vndf_sample/pdf + Smith G. Estimator
                # f*cos_i/pdf = F * G(cos_i,cos_o)/G1(cos_o).
                direction, _pdf = ggx_vndf_sample(
                    view, n, hit.roughness, rng)
                cos_i = _dot(n, direction)
                if _pdf <= 0.0 or cos_i <= 0.0:
                    break
                prev_pdf = spec_prob * _pdf
                half_b = _norm(_add(view, direction))
                _f_rgb = _fresnel_rgb(
                    mat, max(0.0, _dot(view, half_b)), f0)
                _g_ratio = smith_ggx_g(cos_i, max(cos_view, 1e-6),
                                       hit.roughness) / max(
                    smith_ggx_g1(max(cos_view, 1e-6), hit.roughness),
                    1e-6)
                throughput = tuple(
                    throughput[c] * _f_rgb[c] * _g_ratio * _film[c]
                    / spec_prob for c in range(3))
            else:
                reflected = reflect_direction(direction, n)
                jitter = _mul(_random_in_sphere(rng),
                              hit.roughness ** 2)
                direction = _add(reflected, jitter)
                if _dot(direction, n) <= 0.0:
                    break  # scattered into surface: path absorbed
                direction = _norm(direction)
                _f_rgb = _fresnel_rgb(mat, cos_view, f0)
                throughput = tuple(throughput[c] * _f_rgb[c] * _film[c]
                                   / spec_prob for c in range(3))
            origin = _add(hit.point, _mul(n, _EPS))
        else:
            if bounce_counts["diffuse"] >= light_path.diffuse:
                break
            bounce_counts["diffuse"] += 1
            if pass_bucket is None:
                pass_bucket = "diffuse"
            prev_kind = "diffuse"
            visited_diffuse = True
            direction = _random_cosine_hemisphere(rng, n)
            cos_bounce = max(0.0, _dot(n, direction))
            prev_pdf = diffuse_pdf_factor * cos_bounce / math.pi
            scale = (1.0 - mat.metallic) / (1.0 - spec_prob) \
                * _diffuse_factor(mat, n, view, direction,
                                  hit.roughness)
            if scene.ao_bounce > 0.0:
                # Cycles AO bounce: occlusion within ao_distance along
                # the bounce ray attenuates indirect diffuse.
                rays += 1
                _occ = scene._intersect(
                    _add(hit.point, _mul(n, _EPS)), direction,
                    t_max=scene.ao_distance, shade=False,
                    ray_kind="diffuse")
                if _occ is not None:
                    scale *= 1.0 - scene.ao_bounce * max(
                        0.0, 1.0 - _occ.t / scene.ao_distance)
            throughput = tuple(throughput[c] * hit.albedo[c] * scale
                               for c in range(3))
            origin = _add(hit.point, _mul(n, _EPS))
        prev_point = hit.point
        if max(throughput) < 1e-3:
            break
    return tuple(radiance), rays


# --------------------------------------------------------------------------
# Image, render, denoise, PNG, benchmark
# --------------------------------------------------------------------------
@dataclass
class Image:
    width: int
    height: int
    pixels: list          # row-major linear RGB tuples, top row first
    elapsed_ms: float = 0.0
    rays: int = 0
    sample_counts: object = None   # per-pixel spp actually spent (adaptive)
    backend: str = "python"        # 'rust' | 'python' -- who rendered it
    threads: int = 1               # Rust render threads (1 for Python)
    denoiser: object = None        # None | 'fast'|'balanced'|'high'|'custom'
    passes: object = None          # None | {PASS_NAMES: array('d') flat RGB}
    spp: object = None             # samples/pixel cap render() was asked for
    seed: object = None            # deterministic seed render() was given
    max_depth: object = None       # bounce cap render() was given

    @property
    def rays_per_second(self):
        return self.rays / (self.elapsed_ms / 1000.0) if self.elapsed_ms else 0.0

    @property
    def mean_spp(self):
        """Average samples per pixel spent (== spp unless adaptive)."""
        if not self.sample_counts:
            return None
        return sum(self.sample_counts) / len(self.sample_counts)

    def pixel(self, x, y):
        return self.pixels[y * self.width + x]

    def float_buffer(self):
        """Flat scene-linear RGB float32 buffer (array('f'), row-major,
        top row first, HDR values unclamped -- no tonemap). Length is
        width*height*3; pair with metadata() for shape/colour space."""
        return array("f", (float(c) for px in self.pixels for c in px[:3]))

    def metadata(self):
        """Render metadata as a plain JSON-able dict (Blender-style
        stamp data): size, spp/seed/depth render() was asked for,
        backend, rays, timing, mean spp actually spent, denoiser,
        pass names present, and the float buffer's colour space."""
        return {
            "width": self.width, "height": self.height,
            "spp": self.spp, "seed": self.seed,
            "max_depth": self.max_depth, "backend": self.backend,
            "threads": self.threads, "rays": self.rays,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "rays_per_second": round(float(self.rays_per_second), 1),
            "mean_spp": (round(float(self.mean_spp), 3)
                         if self.mean_spp is not None else None),
            "denoiser": self.denoiser,
            "passes": sorted(self.passes) if self.passes else [],
            "color_space": "Linear Rec.709",
            "pixel_format": "float32 RGB (float_buffer())",
        }


def _render_strip(args):
    """Rows [y0, y1) of a render. Top-level so multiprocessing can pickle
    it; per-pixel seeds depend only on (seed, x, y), so any striping --
    and therefore any worker count -- gives bit-identical pixels."""
    (scene, camera, width, height, spp, max_depth, seed,
     adaptive, adaptive_threshold, adaptive_min_spp, mis, caustics,
     clamp, light_path, y0, y1, return_passes) = args
    forward = _norm(_sub(camera.target, camera.eye))
    right = _norm(_cross(forward, camera.up))
    true_up = _cross(right, forward)
    tan_half = math.tan(math.radians(camera.fov_deg) / 2.0)
    aspect = width / height
    pixels, counts = [], []
    pass_pixels = {name: array("d") for name in PASS_NAMES} \
        if return_passes else None
    total_rays = 0
    for y in range(y0, y1):
        for x in range(width):
            rng = random.Random(seed * 1_000_003 + y * width + x)
            acc = [0.0, 0.0, 0.0]
            pass_acc = {name: [0.0, 0.0, 0.0] for name in PASS_NAMES} \
                if return_passes else None
            taken = 0
            # Welford running variance of luminance for adaptive stop.
            mean_lum, m2 = 0.0, 0.0
            while taken < spp:
                batch = min(4, spp - taken) if adaptive else spp - taken
                for _ in range(batch):
                    u = (2.0 * ((x + rng.random()) / width) - 1.0) \
                        * aspect * tan_half
                    v = (1.0 - 2.0 * ((y + rng.random()) / height)) * tan_half
                    direction = _norm(_add(
                        forward, _add(_mul(right, u), _mul(true_up, v))))
                    sample_passes = {name: [0.0, 0.0, 0.0]
                                     for name in PASS_NAMES} \
                        if return_passes else None
                    colour, rays = _trace(scene, camera.eye, direction,
                                          max_depth, rng, mis=mis,
                                          caustics=caustics,
                                          light_path=light_path,
                                          pass_acc=sample_passes)
                    total_rays += rays
                    taken += 1
                    if clamp > 0.0:
                        if sample_passes is not None:
                            # Scale passes per channel so they still
                            # sum to the clamped beauty exactly.
                            for c in range(3):
                                if colour[c] > clamp > 0.0:
                                    f = clamp / colour[c]
                                    for name in PASS_NAMES:
                                        sample_passes[name][c] *= f
                        colour = tuple(min(c, clamp) for c in colour)
                    if sample_passes is not None:
                        for name in PASS_NAMES:
                            for c in range(3):
                                pass_acc[name][c] += sample_passes[name][c]
                    for c in range(3):
                        acc[c] += colour[c]
                    if adaptive:
                        lum = 0.2126 * colour[0] + 0.7152 * colour[1] \
                            + 0.0722 * colour[2]
                        delta = lum - mean_lum
                        mean_lum += delta / taken
                        m2 += delta * (lum - mean_lum)
                if adaptive and taken >= adaptive_min_spp and taken >= 2:
                    variance = m2 / (taken - 1)
                    stderr = math.sqrt(max(variance, 0.0) / taken)
                    if stderr <= adaptive_threshold * (mean_lum + 0.05):
                        break
            pixels.append(tuple(a / taken for a in acc))
            counts.append(taken)
            if pass_pixels is not None:
                for name in PASS_NAMES:
                    pass_pixels[name].extend(
                        v / taken for v in pass_acc[name])
    return pixels, counts, total_rays, pass_pixels


def _rust_render_blocker(scene):
    """Why this scene cannot render in Rust, or None if it can.
    Textures and HDRI stay Python (duck-typed Python objects); glass,
    MIS lights, medium, sun disc and adaptive are ported."""
    if scene.environment is not None:
        return "HDRI environment (environment=/world=)"
    if getattr(scene, "world_strength", 1.0) != 1.0:
        return "world strength (world_strength=)"
    if getattr(scene, "ao_bounce", 0.0) > 0.0:
        return "AO bounce (ao_bounce=)"
    if getattr(scene, "light_portals", ()):
        return "light portals (light_portals=)"
    if scene._has_ray_visibility:
        return "ray-visibility object (ray_visibility=)"
    if scene.light_path is not None and not scene.light_path.is_default:
        return "light-path bounce caps (light_path=)"
    for prim in scene.primitives:
        mat = prim.material
        if mat.alpha < 1.0 or mat.holdout > 0.0 \
                or mat.volume_density > 0.0:
            return "transparent/holdout/volume material"
        if mat.shader_graph is not None:
            return "shader-graph material"
        if mat.diffuse_model != "lambert" \
                or mat.specular_model != "legacy" \
                or mat.conductor_eta is not None:
            return "BSDF-library material (diffuse_model/specular_model/conductor)"
        if mat.texture is not None or mat.roughness_texture is not None \
                or mat.bump_texture is not None \
                or mat.normal_texture is not None:
            return "textured material"
    for plane in scene.planes:
        mat = plane.material
        if mat.alpha < 1.0 or mat.holdout > 0.0 \
                or mat.volume_density > 0.0:
            return "transparent/holdout/volume material"
        if mat.shader_graph is not None:
            return "shader-graph material"
        if mat.diffuse_model != "lambert" \
                or mat.specular_model != "legacy" \
                or mat.conductor_eta is not None:
            return "BSDF-library material (diffuse_model/specular_model/conductor)"
        if mat.texture is not None or mat.roughness_texture is not None \
                or mat.bump_texture is not None \
                or mat.normal_texture is not None:
            return "textured material"
    return None


def render_aovs(scene, camera, width=192, height=108, *, backend=None,
                threads=None):
    """Albedo/normal/depth AOVs, 1 centre primary ray per pixel --
    the guides the denoiser hook filters with. Returns dict of flat
    lists: albedo/normal = RGB tuples, depth = floats (sky = inf,
    albedo 0.5 grey, normal 0). Rust primary rays when available
    (textured/HDRI/ray-visibility scenes use the Python loop so
    texture albedo is honoured)."""
    if not isinstance(scene, Scene) or not isinstance(camera, Camera):
        raise ValueError("render_aovs needs a Scene and a Camera, e.g. "
                         "render_aovs(default_scene(), Camera(), 192, 108).")
    for name, value in (("width", width), ("height", height)):
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a whole number >= 1, "
                             f"got {value!r}. Example: {name}=192.")
    forward = _norm(_sub(camera.target, camera.eye))
    right = _norm(_cross(forward, camera.up))
    true_up = _cross(right, forward)
    tan_half = math.tan(math.radians(camera.fov_deg) / 2.0)
    want = scene.backend if backend is None else _resolve_backend(backend)
    if want == "rust" and _rust_render_blocker(scene) is None:
        rust = scene._rust
        own = rust is None
        if own:
            rust = _RustScene(scene)
        try:
            if rust.advanced:
                return rust.render_aovs(
                    camera.eye, forward, right, true_up, tan_half,
                    width, height,
                    threads or min(8, os.cpu_count() or 1))
        finally:
            if own:
                rust.close()
        if backend == "rust":
            raise RuntimeError(
                "backend='rust' AOVs need the advanced Rust build; "
                f"rebuild: {backend_info()['build_hint']}")
    aspect = width / height
    albedo, normal, depth = [], [], []
    for y in range(height):
        for x in range(width):
            u = (2.0 * ((x + 0.5) / width) - 1.0) * aspect * tan_half
            v = (1.0 - 2.0 * ((y + 0.5) / height)) * tan_half
            direction = _norm(_add(forward,
                                   _add(_mul(right, u), _mul(true_up, v))))
            hit = scene._intersect(camera.eye, direction)
            if hit is None:
                albedo.append((0.5, 0.5, 0.5))
                normal.append((0.0, 0.0, 0.0))
                depth.append(math.inf)
            else:
                albedo.append(hit.albedo)
                normal.append(hit.normal)
                depth.append(hit.t)
    return {"albedo": albedo, "normal": normal, "depth": depth}


def _apply_denoiser(image, scene, camera, denoiser, backend, threads):
    """Run the denoiser hook on a rendered Image; returns a new Image
    with counts/backend/rays preserved and AOV+filter time included
    in elapsed_ms by the caller. denoiser: True|'fast'|'balanced'|
    'high' (denoiser.py a-trous) or callable(image, aovs)."""
    started = time.perf_counter()
    aovs = render_aovs(scene, camera, image.width, image.height,
                       backend=backend, threads=threads)
    if callable(denoiser):
        result = denoiser(image, aovs)
        pixels = result.pixels if isinstance(result, Image) else result
        label = "custom"
    else:
        quality = "balanced" if denoiser is True else denoiser
        try:
            import denoiser as _den
        except ImportError:
            try:
                # pathtrace loaded by file path (no package): load the
                # sibling denoiser.py the same way.
                import importlib.util as _ilu
                _spec = _ilu.spec_from_file_location(
                    "ashen_easy_denoiser",
                    os.path.join(os.path.dirname(
                        os.path.abspath(__file__)), "denoiser.py"))
                _den = _ilu.module_from_spec(_spec)
                _spec.loader.exec_module(_den)
            except Exception as exc:
                raise RuntimeError(
                    "denoiser= needs denoiser.py beside pathtrace.py "
                    f"(and numpy); import failed: {exc}. Fix: use "
                    "denoise_image=True for the numpy-free bilateral."
                ) from exc
        pixels = _den.denoise(image.pixels, albedo=aovs["albedo"],
                              normal=aovs["normal"],
                              depth=_depth_grid(aovs, image),
                              quality=quality,
                              width=image.width, height=image.height)
        label = quality
    pixels = [tuple(px) for px in pixels]
    if len(pixels) != image.width * image.height:
        raise ValueError(
            f"denoiser hook returned {len(pixels)} pixels, expected "
            f"{image.width * image.height} for "
            f"{image.width}x{image.height}.")
    return Image(image.width, image.height, pixels,
                 image.elapsed_ms
                 + (time.perf_counter() - started) * 1000.0,
                 image.rays, image.sample_counts,
                 backend=image.backend, threads=image.threads,
                 denoiser=label, passes=image.passes, spp=image.spp,
                 seed=image.seed, max_depth=image.max_depth)


def _depth_grid(aovs, image):
    """Flat depth list -> nested rows (denoiser.py wants (H,W))."""
    w = image.width
    return [aovs["depth"][y * w:(y + 1) * w]
            for y in range(image.height)]


def render(scene, camera, width=192, height=108, spp=16, max_depth=4,
           seed=1, denoise_image=False, *, adaptive=False,
           adaptive_threshold=0.02, adaptive_min_spp=8,
           mis=True, caustics=True, workers=1, backend=None, threads=None,
           clamp=0.0, light_path=None, denoiser=None,
           return_passes=False):
    """Path-trace a small image. Deterministic for a given seed.

    spp = samples per pixel (the cap, when adaptive=True); max_depth =
    bounces after the primary ray. adaptive=True stops each pixel once
    its luminance standard error <= adaptive_threshold*(mean+0.05),
    after adaptive_min_spp samples -- flat sky/floor converges in a
    handful of samples, caustics and lamp edges spend the full cap.
    Image.sample_counts / mean_spp report what was actually spent.
    mis=False / caustics=False are A/B toggles for the advanced
    estimators (see module docstring). workers>1 renders row strips in
    parallel processes, bit-identical to workers=1.
    light_path=LightPath(diffuse=0, glossy=2, ...) caps bounces per
    lobe (overrides Scene(light_path=); total caps max_depth too).
    clamp>0 caps each
    sample channel at that radiance (Blender-style firefly clamp:
    biased, but caustic/GGX-sun sparkle otherwise dominates variance
    and PSNR at proof spp; 0 = off, unbiased).
    denoiser=None (default) | True | 'fast'|'balanced'|'high' |
    callable: edge-aware a-trous denoise (denoiser.py) guided by
    albedo/normal/depth AOVs, or a custom hook(image, aovs) ->
    Image|pixels. Image.denoiser records what ran; AOV+filter time
    is inside elapsed_ms. Cannot combine with denoise_image=True.
    backend='rust'|'python'|'auto' (default: the scene's backend, else
    auto): Rust renders the whole loop in threads (threads=None ->
    min(8, cpu count); workers>1 also sets the Rust thread count).
    Textured/HDRI scenes render in Python even under auto (Image.backend
    says who rendered); explicit backend='rust' on such a scene raises.
    return_passes=True fills Image.passes (PASS_NAMES, raw pre-denoise,
    same samples; sum == beauty) and likewise forces the Python path
    under auto / raises under backend='rust'.
    Returns an Image of linear RGB pixels (tonemapping in save_png).
    """
    if not isinstance(scene, Scene) or not isinstance(camera, Camera):
        raise ValueError("render needs a Scene and a Camera, e.g. "
                         "render(default_scene(), Camera(), width=192, height=108).")
    for name, value, example in (("width", width, "width=192"),
                                 ("height", height, "height=108"),
                                 ("spp", spp, "spp=16"),
                                 ("max_depth", max_depth, "max_depth=4")):
        if not isinstance(value, int) or value < (0 if name == "max_depth" else 1):
            raise ValueError(f"{name} must be a whole number "
                             f"{'>= 0' if name == 'max_depth' else '>= 1'}, "
                             f"got {value!r}. Example: {example}.")
    if not isinstance(adaptive_threshold, (int, float)) \
            or not math.isfinite(adaptive_threshold) \
            or adaptive_threshold <= 0:
        raise ValueError(f"adaptive_threshold must be > 0, got "
                         f"{adaptive_threshold!r}. Example: 0.02.")
    if not isinstance(adaptive_min_spp, int) or adaptive_min_spp < 1:
        raise ValueError(f"adaptive_min_spp must be a whole number >= 1, "
                         f"got {adaptive_min_spp!r}. Example: 8.")
    if not isinstance(clamp, (int, float)) or not math.isfinite(clamp) \
            or clamp < 0:
        raise ValueError(f"clamp must be >= 0 (0 = off), got {clamp!r}. "
                         "Example: clamp=8.0.")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a whole number >= 1, got "
                         f"{workers!r}. Example: workers=4.")

    if denoiser is not None and denoiser is not False:
        if denoise_image:
            raise ValueError("denoiser= and denoise_image=True are two "
                             "different filters; pick one, e.g. "
                             "denoiser='balanced'.")
        if not callable(denoiser) and denoiser is not True and \
                denoiser not in ("fast", "balanced", "high"):
            raise ValueError("denoiser must be None, True, 'fast', "
                             "'balanced', 'high' or a callable hook, "
                             f"got {denoiser!r}. Example: "
                             "denoiser='balanced'.")
    if not isinstance(return_passes, bool):
        raise ValueError(f"return_passes must be True or False, got "
                         f"{return_passes!r}. Example: return_passes=True.")
    if threads is not None and (not isinstance(threads, int) or threads < 1):
        raise ValueError(f"threads must be a whole number >= 1, got "
                         f"{threads!r}. Example: threads=4.")
    # Resolve who renders. backend=None inherits the scene's backend.
    want = scene.backend if backend is None else _resolve_backend(backend)
    light_path = LightPath.from_dict(light_path) \
        if light_path is not None else scene.light_path
    if light_path is not None and not light_path.is_default \
            and want == "rust":
        if backend == "rust":
            raise ValueError("light_path bounce caps need the Python "
                             "loop; fix: backend='auto' or "
                             "light_path=LightPath().")
        want = "python"
    if clamp > 0.0 and want == "rust" and not (
            _rust_library() is not None
            and getattr(_rust_library(), "_ashen_advanced", False)):
        # Old .so without the clamp slot: explicit rust+clamp is an
        # error, auto falls back to Python (Image.backend says who).
        if backend == "rust":
            raise ValueError("clamp>0 needs the advanced Rust build "
                             "(or the Python loop); fix: rebuild "
                             "rust/ashen_pathtrace or backend='auto'.")
        want = "python"
    if return_passes and want == "rust":
        if backend == "rust":
            raise ValueError(
                "backend='rust' cannot return light passes yet; fix: "
                "backend='auto' (Python loop, Image.passes filled) or "
                "return_passes=False.")
        want = "python"
    blocker = _rust_render_blocker(scene) if want == "rust" else None
    if blocker is not None:
        if backend == "rust":
            raise ValueError(
                f"backend='rust' cannot render this scene: {blocker} "
                "renders on the Python path. Fix: backend='auto' (rays "
                "still go through Rust) or drop the texture/environment.")
        want = "python"
    if want == "rust":
        forward = _norm(_sub(camera.target, camera.eye))
        right = _norm(_cross(forward, camera.up))
        true_up = _cross(right, forward)
        tan_half = math.tan(math.radians(camera.fov_deg) / 2.0)
        n_threads = threads or (workers if workers > 1 else
                                min(8, os.cpu_count() or 1))
        rust = scene._rust
        own_handle = rust is None
        if own_handle:
            rust = _RustScene(scene)
        started = time.perf_counter()
        try:
            pixels, total_rays, counts = rust.render(
                scene, camera.eye, forward, right, true_up, tan_half,
                width, height, spp, max_depth, seed, n_threads,
                adaptive=bool(adaptive),
                adaptive_threshold=float(adaptive_threshold),
                adaptive_min_spp=min(adaptive_min_spp, spp),
                mis=bool(mis), caustics=bool(caustics),
                clamp=float(clamp))
        finally:
            if own_handle:
                rust.close()
        if denoise_image:
            pixels = denoise(pixels, width, height)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        image = Image(width, height, pixels, elapsed_ms, total_rays,
                      counts, backend="rust", threads=n_threads,
                      spp=spp, seed=seed, max_depth=max_depth)
        if denoiser:
            image = _apply_denoiser(image, scene, camera, denoiser,
                                    "rust", n_threads)
        return image

    base = (scene, camera, width, height, spp, max_depth, seed,
            bool(adaptive), float(adaptive_threshold),
            min(adaptive_min_spp, spp), bool(mis), bool(caustics),
            float(clamp), light_path)
    started = time.perf_counter()
    if workers == 1 or height == 1:
        pixels, counts, total_rays, pass_pixels = _render_strip(
            base + (0, height, return_passes))
    else:
        import multiprocessing
        strips = min(height, workers * 4)
        bounds = [(round(i * height / strips),
                   round((i + 1) * height / strips)) for i in range(strips)]
        jobs = [base + bound + (return_passes,)
                for bound in bounds if bound[1] > bound[0]]
        try:
            with multiprocessing.Pool(workers) as pool:
                results = pool.map(_render_strip, jobs)
        except Exception as exc:  # unpicklable scene (live texture, ...)
            raise ValueError(
                f"workers={workers} failed ({exc!r}); the scene must be "
                "picklable for parallel render. Fix: workers=1.") from exc
        pixels, counts, total_rays = [], [], 0
        pass_pixels = {name: array("d") for name in PASS_NAMES} \
            if return_passes else None
        for strip_pixels, strip_counts, strip_rays, strip_passes in results:
            pixels.extend(strip_pixels)
            counts.extend(strip_counts)
            total_rays += strip_rays
            if pass_pixels is not None:
                for name in PASS_NAMES:
                    pass_pixels[name].extend(strip_passes[name])
    if denoise_image:
        pixels = denoise(pixels, width, height)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    image = Image(width, height, pixels, elapsed_ms, total_rays, counts,
                  passes=pass_pixels, spp=spp, seed=seed,
                  max_depth=max_depth)
    if denoiser:
        image = _apply_denoiser(image, scene, camera, denoiser,
                                backend, threads)
    return image


def mse(image_a, image_b):
    """Mean squared error between two same-size Images, on tonemapped
    display values in 0..1 (what a viewer actually sees)."""
    if (image_a.width, image_a.height) != (image_b.width, image_b.height):
        raise ValueError(f"mse needs same-size images, got "
                         f"{image_a.width}x{image_a.height} vs "
                         f"{image_b.width}x{image_b.height}.")
    total = 0.0
    for pa, pb in zip(image_a.pixels, image_b.pixels):
        for c in range(3):
            diff = (_tonemap_byte(pa[c]) - _tonemap_byte(pb[c])) / 255.0
            total += diff * diff
    return total / (len(image_a.pixels) * 3)


def psnr(image_a, image_b):
    """Peak signal-to-noise ratio in dB vs a reference render (higher =
    closer; identical images = inf). Measured advanced_scene ladder
    (clamp=8, vs independent-seed 512 spp reference): 16 spp 21.7 dB,
    64 spp 26.6 dB, 256 spp 31.3 dB."""
    error = mse(image_a, image_b)
    return math.inf if error == 0.0 else 10.0 * math.log10(1.0 / error)


def denoise(pixels, width, height, strength=0.85, sigma=0.4):
    """Simple 3x3 bilateral denoise over linear RGB pixels.

    Neighbours with very different colours contribute almost nothing, so
    hard edges survive better than with a plain blur -- but fine detail
    still softens. strength=0 returns an unchanged copy.
    """
    if len(pixels) != width * height:
        raise ValueError(f"expected {width * height} pixels for {width}x{height}, "
                         f"got {len(pixels)}.")
    strength = _unit_interval(strength, "denoise strength")
    if strength == 0.0:
        return list(pixels)
    if not isinstance(sigma, (int, float)) or sigma <= 0:
        raise ValueError(f"denoise sigma must be positive, got {sigma!r}.")
    inv = 1.0 / (2.0 * sigma * sigma)
    out = []
    for y in range(height):
        for x in range(width):
            centre = pixels[y * width + x]
            acc = [0.0, 0.0, 0.0]
            weight_sum = 0.0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < width and 0 <= ny < height):
                        continue
                    p = pixels[ny * width + nx]
                    dist2 = sum((p[c] - centre[c]) ** 2 for c in range(3))
                    w = math.exp(-dist2 * inv) / (1.0 + dx * dx + dy * dy)
                    weight_sum += w
                    for c in range(3):
                        acc[c] += p[c] * w
            blurred = tuple(a / weight_sum for a in acc)
            out.append(tuple(centre[c] + (blurred[c] - centre[c]) * strength
                             for c in range(3)))
    return out


def _tonemap_byte(value):
    """ACES-ish filmic curve + gamma, linear HDR -> 0..255."""
    v = max(0.0, value)
    mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)
    return max(0, min(255, round(255.0 * min(1.0, mapped) ** (1.0 / 2.2))))


def save_png(image, path):
    """Write an Image as an 8-bit RGB PNG using only the stdlib."""
    if not str(path).lower().endswith(".png"):
        raise ValueError(f"output path must end in .png, got {path!r}. "
                         "Example: save_png(img, 'proof/pathtrace.png').")
    raw = bytearray()
    for y in range(image.height):
        raw.append(0)  # filter: none
        for x in range(image.width):
            raw.extend(_tonemap_byte(c) for c in image.pixel(x, y))

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", image.width, image.height,
                                        8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
           + chunk(b"IEND", b""))
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(png)
    return path


def tonemap_byte(value):
    """One scene-linear channel -> display byte 0..255 (ACES-ish filmic
    curve + gamma). 0 -> 0, monotonic, HDR > 1 rolls off toward 255
    instead of clipping hard; negatives clamp to 0. This is exactly
    the mapping save_png applies per channel."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) \
            or not math.isfinite(value):
        raise ValueError(f"tonemap_byte needs a finite number, got "
                         f"{value!r}. Example: tonemap_byte(0.18).")
    return _tonemap_byte(float(value))


def save_exr(image, path, *, half=False):
    """Write an Image as scene-linear float OpenEXR (R/G/B channels,
    HDR values unclamped, no tonemap -- the linear counterpart of
    save_png). half=True stores float16. Render metadata (spp/seed/
    backend/...) rides in the EXR header. Uses passes.write_exr
    (stdlib+numpy); returns the path."""
    if not str(path).lower().endswith(".exr"):
        raise ValueError(f"output path must end in .exr, got {path!r}. "
                         f"Example: save_exr(img, 'proof/render.exr').")
    if len(image.pixels) != image.width * image.height:
        raise ValueError(f"image has {len(image.pixels)} pixels for "
                         f"{image.width}x{image.height}.")
    try:
        from . import passes as _passes
    except Exception:
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location(
            "ashen_easy_passes",
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "passes.py"))
        _passes = _ilu.module_from_spec(_spec)
        import sys as _sys
        _sys.modules.setdefault("ashen_easy_passes", _passes)
        _spec.loader.exec_module(_passes)
    channels = {}
    for i, name in enumerate(("R", "G", "B")):
        channels[name] = [[float(image.pixel(x, y)[i])
                           for x in range(image.width)]
                          for y in range(image.height)]
    meta = {k: v for k, v in image.metadata().items()
            if isinstance(v, (str, int, float)) and v is not None}
    meta["software"] = "EmberEngine pathtrace (scene-linear)"
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    return _passes.write_exr(path, channels, half=half, metadata=meta)


def benchmark(scene=None, camera=None, width=128, height=72, spp=8,
              max_depth=4, seed=1, backend=None, threads=None):
    """Render once and report timing as a plain dict (milliseconds)."""
    scene = scene or default_scene()
    img = render(scene, camera or Camera(),
                 width=width, height=height, spp=spp,
                 max_depth=max_depth, seed=seed,
                 backend=backend, threads=threads)
    return {
        "width": width, "height": height, "spp": spp, "max_depth": max_depth,
        "spheres": len(scene.spheres),
        "triangles": len(scene.triangles),
        "meshes": len(scene.meshes),
        "use_bvh": scene.use_bvh,
        "backend": img.backend,
        "threads": img.threads,
        "elapsed_ms": round(img.elapsed_ms, 1),
        "rays": img.rays,
        "rays_per_second": int(img.rays_per_second),
    }


def benchmark_rust_vs_python(scene=None, camera=None, width=96, height=54,
                             spp=4, max_depth=4, seed=1, ray_count=2000):
    """Rust vs Python on identical work: BVH intersect rays + full render.

    Intersect: ray_count deterministic rays against the scene, timed
    through Scene._intersect_python vs the Rust handle, hit distances
    checked equal (<1e-9, mismatch raises). Render: same scene/camera/
    spp/depth/seed in Python, Rust single-thread and Rust multi-thread
    (rays counted by each tracer, so rays/s is comparable even though
    the RNG streams -- and therefore exact ray counts -- differ).
    Default scene is mesh_scene() (2220 triangles: BVH actually matters).
    """
    scene = scene or mesh_scene()
    camera = camera or Camera()
    if _rust_library() is None:
        raise RuntimeError(
            f"Rust library unavailable: {_RUST_ERROR}. "
            f"Build it: {backend_info()['build_hint']}")
    result = {"scene_primitives": len(scene.primitives),
              "triangles": len(scene.triangles),
              "spheres": len(scene.spheres), "planes": len(scene.planes),
              "width": width, "height": height, "spp": spp,
              "max_depth": max_depth}
    # -- intersect rays ---------------------------------------------------
    if scene.primitives and ray_count >= 1:
        prims = scene.primitives
        lo = tuple(min(q.bounds[0][a] for q in prims) for a in range(3))
        hi = tuple(max(q.bounds[1][a] for q in prims) for a in range(3))
        centre = tuple((lo[a] + hi[a]) / 2.0 for a in range(3))
        radius = max(0.5 * math.sqrt(sum((hi[a] - lo[a]) ** 2
                                         for a in range(3))), 0.1)
        rng = random.Random(seed)
        rays = []
        for _ in range(ray_count):
            while True:
                d = (rng.uniform(-1, 1), rng.uniform(-1, 1),
                     rng.uniform(-1, 1))
                if 0.05 < _dot(d, d) < 1.0:
                    break
            origin = _add(centre, _mul(_norm(d), radius * 2.5))
            target = tuple(rng.uniform(lo[a], hi[a]) for a in range(3))
            rays.append((origin, _norm(_sub(target, origin))))
        rust = scene._rust or _RustScene(scene)
        try:
            started = time.perf_counter()
            py_hits = [scene._intersect_python(o, d) for o, d in rays]
            py_ms = (time.perf_counter() - started) * 1000.0
            # Best of 3 for Rust: one pass is only a few ms, timer noise
            # would otherwise dominate the ratio.
            rust_ms, rust_hits = math.inf, None
            for _ in range(3):
                started = time.perf_counter()
                rust_hits = [rust.intersect(o, d, _EPS, math.inf)
                             for o, d in rays]
                rust_ms = min(rust_ms,
                              (time.perf_counter() - started) * 1000.0)
        finally:
            if scene._rust is None:
                rust.close()
        hits_match = all(
            (a is None and b is None)
            or (a is not None and b is not None and abs(a.t - b[0]) < 1e-9)
            for a, b in zip(py_hits, rust_hits))
        if not hits_match:
            raise AssertionError("Rust and Python intersect disagree on "
                                 "hit distances -- refusing to report a "
                                 "speedup.")
        result["intersect"] = {
            "rays": ray_count,
            "hits": sum(1 for h in py_hits if h is not None),
            "hits_match": hits_match,
            "python_ms": round(py_ms, 2),
            "rust_ms": round(rust_ms, 2),
            "python_rays_per_second": int(ray_count / (py_ms / 1000.0)),
            "rust_rays_per_second": int(ray_count / (rust_ms / 1000.0)),
            "speedup": round(py_ms / rust_ms, 1) if rust_ms > 0 else None,
        }
    # -- full render --------------------------------------------------------
    renders = {}
    for label, kwargs in (("python", {"backend": "python"}),
                          ("rust_1_thread", {"backend": "rust", "threads": 1}),
                          ("rust_threads", {"backend": "rust"})):
        img = render(scene, camera, width=width, height=height, spp=spp,
                     max_depth=max_depth, seed=seed, **kwargs)
        renders[label] = {
            "backend": img.backend, "threads": img.threads,
            "elapsed_ms": round(img.elapsed_ms, 1), "rays": img.rays,
            "rays_per_second": int(img.rays_per_second),
            "mean_pixel": [round(sum(px[c] for px in img.pixels)
                                 / len(img.pixels), 4) for c in range(3)],
        }
    base = renders["python"]["rays_per_second"]
    for label in ("rust_1_thread", "rust_threads"):
        renders[label]["speedup_vs_python"] = round(
            renders[label]["rays_per_second"] / base, 1) if base else None
    result["render"] = renders
    return result


def benchmark_bvh(source=None, ray_count=2000, seed=1, repeats=3,
                  backend=None):
    """BVH vs brute force on identical rays: timing + hit-equality proof.

    source: Scene | TriangleMesh | [Triangle...] | None (a 48x24 UV-sphere
    mesh, ~1100 triangles). Rays are deterministic, fired from a shell
    around the primitive bounds toward jittered points inside them, so
    most rays exercise real hits. Best-of-`repeats` wall time per mode;
    both modes must return identical hit distances (checked, reported
    as hits_match -- a mismatch raises instead of reporting a speedup).
    """
    if source is None:
        source = uv_sphere_mesh((0, 0, 1), 1.0, segments=48, rings=24)
    if isinstance(source, Scene):
        spheres, planes, meshes = source.spheres, source.planes, source.meshes
        mesh_tri_ids = {id(mt) for m in meshes for mt in m.triangles()}
        extra = [t for t in source.triangles if id(t) not in mesh_tri_ids]
        def make(use_bvh):
            return Scene(spheres=spheres, planes=planes, meshes=meshes,
                         triangles=extra, sun_power=source.sun_power,
                         use_bvh=use_bvh, backend=backend)
        prims = source.primitives
    elif isinstance(source, TriangleMesh):
        def make(use_bvh):
            return Scene(meshes=[source], use_bvh=use_bvh, backend=backend)
        prims = source.triangles()
    else:
        tris = tuple(source)
        if not tris or not all(isinstance(t, Triangle) for t in tris):
            raise ValueError("benchmark_bvh source must be a Scene, "
                             "TriangleMesh, or [Triangle...], got "
                             f"{source!r}.")
        def make(use_bvh):
            return Scene(triangles=tris, use_bvh=use_bvh, backend=backend)
        prims = tris
    if not prims:
        raise ValueError("benchmark_bvh needs at least one sphere/triangle.")
    if not isinstance(ray_count, int) or ray_count < 1 \
            or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"ray_count/repeats must be whole numbers >= 1, "
                         f"got ray_count={ray_count!r}, repeats={repeats!r}.")
    lo = tuple(min(p.bounds[0][a] for p in prims) for a in range(3))
    hi = tuple(max(p.bounds[1][a] for p in prims) for a in range(3))
    centre = tuple((lo[a] + hi[a]) / 2.0 for a in range(3))
    radius = max(0.5 * math.sqrt(sum((hi[a] - lo[a]) ** 2 for a in range(3))),
                 0.1)
    rng = random.Random(seed)
    rays = []
    for _ in range(ray_count):
        # Random shell origin, aimed at a jittered interior point.
        while True:
            d = (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
            if 0.05 < _dot(d, d) < 1.0:
                break
        origin = _add(centre, _mul(_norm(d), radius * 2.5))
        target = tuple(rng.uniform(lo[a], hi[a]) for a in range(3))
        rays.append((origin, _norm(_sub(target, origin))))

    def run(scene):
        # Rust scenes use the raw batched intersect (one ctypes call,
        # single thread): per-ray calls would measure ctypes and
        # Hit-building, not BVH traversal.
        batched = scene._rust is not None and scene._rust.advanced
        best_ms, hit_ts = math.inf, None
        for _ in range(repeats):
            started = time.perf_counter()
            if batched:
                raw = scene._rust.intersect_batch(rays, threads=1)
                hit_ts = [None if h is None else h[0] for h in raw]
            else:
                hit_ts = [None if h is None else h.t
                          for h in (scene._intersect(o, d) for o, d in rays)]
            best_ms = min(best_ms, (time.perf_counter() - started) * 1000.0)
        return best_ms, hit_ts

    brute_ms, brute_hits = run(make(False))
    bvh_ms, bvh_hits = run(make(True))
    hits_match = len(brute_hits) == len(bvh_hits) and all(
        (a is None and b is None)
        or (a is not None and b is not None and abs(a - b) < 1e-9)
        for a, b in zip(brute_hits, bvh_hits))
    if not hits_match:
        raise AssertionError("BVH and brute force disagree on hit "
                             "distances -- refusing to report a speedup.")
    hit_count = sum(1 for h in brute_hits if h is not None)
    return {
        "primitives": len(prims),
        "triangles": sum(1 for p in prims if type(p) is Triangle),
        "spheres": sum(1 for p in prims if type(p) is Sphere),
        "rays": ray_count, "hits": hit_count, "hits_match": hits_match,
        "brute_ms": round(brute_ms, 2), "bvh_ms": round(bvh_ms, 2),
        "speedup": round(brute_ms / bvh_ms, 2) if bvh_ms > 0 else None,
        "brute_rays_per_second": int(ray_count / (brute_ms / 1000.0)),
        "bvh_rays_per_second": int(ray_count / (bvh_ms / 1000.0)),
        "backend": _resolve_backend(backend),
    }


def default_scene():
    """Proof scene: checker floor, matte/glossy/metal/emissive spheres."""
    return Scene(
        spheres=[
            Sphere((-1.25, 0.0, 0.75), 0.75,
                   Material("#c0392b", roughness=0.85)),            # matte red
            Sphere((0.15, 0.35, 0.95), 0.95,
                   Material("#2e5f8a", roughness=0.15)),            # glossy blue
            Sphere((1.55, -0.15, 0.6), 0.6,
                   Material("#efb049", roughness=0.25, metallic=0.9)),  # gold
            Sphere((0.9, 1.5, 1.9), 0.35,
                   Material("#ffffff", roughness=1.0,
                            emission=(3.0, 2.7, 2.2))),             # lamp ball
            Sphere((-2.1, 1.3, 0.45), 0.45,
                   Material("#448380", roughness=0.4, metallic=0.1)),
        ],
        planes=[Plane((0, 0, 0), (0, 0, 1),
                      Material("#d9d4c8", roughness=0.9),
                      checker=("#3a3f46", 1.0))],
    )


def mesh_scene():
    """Wave-4 proof scene: flat box mesh + smooth UV-sphere mesh + a real
    Sphere + checker floor, all in one BVH. Meshes cast/receive shadows
    and bounce light exactly like spheres do."""
    return Scene(
        spheres=[Sphere((1.7, 0.9, 0.45), 0.45,
                        Material("#efb049", roughness=0.25, metallic=0.9))],
        meshes=[
            box_mesh((-1.15, 0.0, 0.65), (1.3, 1.3, 1.3),
                     Material("#c0392b", roughness=0.8)),
            uv_sphere_mesh((0.55, -0.1, 0.95), 0.95, segments=48, rings=24,
                           material=Material("#2e5f8a", roughness=0.18)),
        ],
        planes=[Plane((0, 0, 0), (0, 0, 1),
                      Material("#d9d4c8", roughness=0.9),
                      checker=("#3a3f46", 1.0))],
    )


def advanced_scene():
    """Proof scene for the advanced estimators: a glass sphere throwing a
    sun caustic on the checker floor, a tinted-glass box, gold metal,
    matte red, a small bright emissive lamp (MIS area light), and a
    bounded fog medium for volumetric shafts. Sun sits behind-left so
    the caustic lands on the floor toward the default camera."""
    return Scene(
        spheres=[
            Sphere((0.0, 0.2, 1.0), 1.0,
                   Material.glass(ior=1.5)),                       # caustic ball
            Sphere((1.8, 0.5, 0.65), 0.65,
                   Material("#efb049", roughness=0.18, metallic=0.95)),
            Sphere((-1.9, -0.2, 0.65), 0.65,
                   Material("#c0392b", roughness=0.85)),
            Sphere((1.1, 1.8, 2.6), 0.25,
                   Material("#ffffff", roughness=1.0,
                            emission=(6.0, 5.2, 4.2))),            # MIS lamp
            Sphere((1.35, -1.15, 0.45), 0.45,
                   Material.glass("#9fd8b4", ior=1.45,
                                  absorption=(0.55, 0.08, 0.35))),
        ],
        meshes=[
            box_mesh((-1.35, -1.2, 0.4), (0.8, 0.8, 0.8),
                     Material.glass("#bcd9ea", ior=1.5, roughness=0.06)),
        ],
        planes=[Plane((0, 0, 0), (0, 0, 1),
                      Material("#cfc8b8", roughness=0.9),
                      checker=("#2f353d", 0.75))],
        sky_horizon=(0.55, 0.65, 0.75), sky_zenith=(0.12, 0.30, 0.60),
        sun_direction=(-0.55, 0.45, 1.0),
        sun_power=2.6,
        medium=Medium(density=0.022, anisotropy=0.35,
                      box=((-4.0, -3.0, 0.0), (4.0, 3.0, 4.0))),
    )


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.path.join("proof", "pathtrace.png"))
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--height", type=int, default=108)
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-denoise", action="store_true")
    parser.add_argument("--mesh", action="store_true",
                        help="render mesh_scene() (box + UV-sphere meshes)")
    parser.add_argument("--advanced", action="store_true",
                        help="render advanced_scene() (glass/caustics/"
                             "MIS lamp/volumetrics)")
    parser.add_argument("--adaptive", action="store_true",
                        help="adaptive sampling up to --spp per pixel")
    parser.add_argument("--threshold", type=float, default=0.02,
                        help="adaptive noise threshold")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel row-strip workers")
    parser.add_argument("--no-mis", action="store_true",
                        help="disable MIS (old estimator, A/B)")
    parser.add_argument("--no-caustics", action="store_true",
                        help="disable caustic paths (A/B)")
    parser.add_argument("--benchmark-bvh", action="store_true",
                        help="print BVH vs brute-force timing, then exit")
    parser.add_argument("--backend", choices=("auto", "rust", "python"),
                        default="auto",
                        help="render backend (auto = Rust if built)")
    parser.add_argument("--benchmark-rust", action="store_true",
                        help="print Rust vs Python intersect+render "
                             "benchmark, then exit")
    args = parser.parse_args(argv)
    if args.benchmark_bvh:
        print(benchmark_bvh(mesh_scene() if args.mesh else None,
                            backend=args.backend))
        return 0
    if args.benchmark_rust:
        import json
        print(json.dumps(benchmark_rust_vs_python(
            advanced_scene() if args.advanced else
            mesh_scene() if args.mesh else None), indent=2))
        return 0
    scene = advanced_scene() if args.advanced else \
        mesh_scene() if args.mesh else default_scene()
    img = render(scene, Camera(),
                 width=args.width,
                 height=args.height, spp=args.spp, max_depth=args.depth,
                 seed=args.seed, denoise_image=not args.no_denoise,
                 adaptive=args.adaptive,
                 adaptive_threshold=args.threshold,
                 mis=not args.no_mis, caustics=not args.no_caustics,
                 workers=args.workers, backend=args.backend)
    save_png(img, args.out)
    print(f"{args.out}  {args.width}x{args.height} spp={args.spp} "
          f"mean_spp={img.mean_spp:.1f} depth={args.depth} "
          f"denoise={not args.no_denoise} mis={not args.no_mis} "
          f"caustics={not args.no_caustics} workers={args.workers} "
          f"backend={img.backend} threads={img.threads}  "
          f"{img.elapsed_ms:.1f} ms  {img.rays} rays  "
          f"{int(img.rays_per_second)} rays/sec")
    return 0



# ---------------------------------------------------------------------------
# Breadth wave: sampling + BSDF/phase/sky math library (pure stdlib,
# deterministic given an rng with .random()). These are the building
# blocks a renderer/AI agent composes; each pdf pairs with its sampler.
# ---------------------------------------------------------------------------

def _basis(normal):
    """Orthonormal (tangent, bitangent) around unit normal."""
    n = _norm(normal)
    helper = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0)
    t = _norm(_cross(helper, n))
    return t, _cross(n, t)


def _to_world(local, normal):
    t, b = _basis(normal)
    n = _norm(normal)
    return _norm(_add(_add(_mul(t, local[0]), _mul(b, local[1])),
                      _mul(n, local[2])))


def smith_ggx_g1(cos_theta, roughness):
    """Smith masking/shadowing G1 for GGX (one direction)."""
    if cos_theta <= 0:
        return 0.0
    alpha = max(roughness, 0.02) ** 2
    tan2 = (1.0 - cos_theta * cos_theta) / (cos_theta * cos_theta)
    return 2.0 / (1.0 + math.sqrt(1.0 + alpha * alpha * tan2))


def smith_ggx_g(cos_i, cos_o, roughness):
    """Height-correlated Smith G for GGX (both directions)."""
    if cos_i <= 0 or cos_o <= 0:
        return 0.0
    alpha = max(roughness, 0.02) ** 2
    a2 = alpha * alpha

    def lam(cos_t):
        return (-1.0 + math.sqrt(1.0 + a2 * (1 - cos_t * cos_t)
                                 / (cos_t * cos_t))) / 2.0
    return 1.0 / (1.0 + lam(cos_i) + lam(cos_o))


def ggx_vndf_sample(view, normal, roughness, rng):
    """Sample GGX visible normals (Heitz 2018): returns (direction, pdf)
    for the reflected ray. view = direction toward camera (unit)."""
    n = _norm(normal); v = _norm(view)
    t, b = _basis(n)
    local_v = (_dot(v, t), _dot(v, b), _dot(v, n))
    if local_v[2] <= 0:
        return reflect_direction(_mul(v, -1.0), n), 0.0
    alpha = max(roughness, 0.02) ** 2
    vh = _norm((alpha * local_v[0], alpha * local_v[1], local_v[2]))
    lensq = vh[0] * vh[0] + vh[1] * vh[1]
    t1 = (-vh[1] / math.sqrt(lensq), vh[0] / math.sqrt(lensq), 0.0) \
        if lensq > 0 else (1.0, 0.0, 0.0)
    t2 = _cross(vh, t1)
    r = math.sqrt(rng.random()); phi = 2.0 * math.pi * rng.random()
    a1, a2 = r * math.cos(phi), r * math.sin(phi)
    s = 0.5 * (1.0 + vh[2])
    a2 = (1.0 - s) * math.sqrt(max(0.0, 1.0 - a1 * a1)) + s * a2
    nh = _add(_add(_mul(t1, a1), _mul(t2, a2)),
              _mul(vh, math.sqrt(max(0.0, 1.0 - a1 * a1 - a2 * a2))))
    ne_local = _norm((alpha * nh[0], alpha * nh[1], max(0.0, nh[2])))
    half = _to_world(ne_local, n)
    direction = reflect_direction(_mul(v, -1.0), half)
    return direction, ggx_vndf_pdf(v, direction, n, roughness)


def ggx_vndf_pdf(view, direction, normal, roughness):
    """Pdf (per steradian) of ggx_vndf_sample producing ``direction``."""
    n = _norm(normal); v = _norm(view); d = _norm(direction)
    cos_o = _dot(v, n)
    if cos_o <= 0 or _dot(d, n) <= 0:
        return 0.0
    half = _norm(_add(v, d))
    return (ggx_distribution(_dot(half, n), roughness)
            * smith_ggx_g1(cos_o, roughness) / (4.0 * cos_o))


def cosine_hemisphere_pdf(cos_theta):
    return max(cos_theta, 0.0) / math.pi


def uniform_hemisphere_sample(normal, rng):
    """Uniform direction on hemisphere; pdf = 1/(2pi)."""
    z = rng.random(); phi = 2.0 * math.pi * rng.random()
    r = math.sqrt(max(0.0, 1.0 - z * z))
    return _to_world((r * math.cos(phi), r * math.sin(phi), z), normal)


def uniform_sphere_sample(rng):
    """Uniform direction on sphere; pdf = 1/(4pi)."""
    z = 2.0 * rng.random() - 1.0; phi = 2.0 * math.pi * rng.random()
    r = math.sqrt(max(0.0, 1.0 - z * z))
    return (r * math.cos(phi), r * math.sin(phi), z)


def cone_sample(axis, cos_max, rng):
    """Uniform direction in cone around axis; pdf = cone_pdf(cos_max)."""
    if not -1.0 <= cos_max <= 1.0:
        raise ValueError("cos_max must be -1..1")
    z = 1.0 - rng.random() * (1.0 - cos_max)
    phi = 2.0 * math.pi * rng.random()
    r = math.sqrt(max(0.0, 1.0 - z * z))
    return _to_world((r * math.cos(phi), r * math.sin(phi), z), axis)


def cone_pdf(cos_max):
    return 1.0 / (2.0 * math.pi * (1.0 - cos_max)) if cos_max < 1 else 0.0


def disk_sample(rng):
    """Concentric (Shirley) unit-disk sample (x, y); pdf = 1/pi."""
    a, b = 2.0 * rng.random() - 1.0, 2.0 * rng.random() - 1.0
    if a == 0.0 and b == 0.0:
        return (0.0, 0.0)
    if abs(a) > abs(b):
        r, phi = a, (math.pi / 4.0) * (b / a)
    else:
        r, phi = b, (math.pi / 2.0) - (math.pi / 4.0) * (a / b)
    return (r * math.cos(phi), r * math.sin(phi))


def triangle_sample(a, b, c, rng):
    """Uniform point on triangle abc (barycentric sqrt trick)."""
    su = math.sqrt(rng.random()); v = rng.random()
    wa, wb, wc = 1.0 - su, su * (1.0 - v), su * v
    return tuple(wa * a[i] + wb * b[i] + wc * c[i] for i in range(3))


def radical_inverse(index, base):
    """Van der Corput radical inverse (low-discrepancy sequence core)."""
    if index < 0 or base < 2:
        raise ValueError("index >= 0, base >= 2")
    f, r = 1.0 / base, 0.0
    while index:
        r += f * (index % base); index //= base; f /= base
    return r


def halton(index, base=2):
    """Halton sequence value in [0, 1) (index from 0)."""
    return radical_inverse(index, base)


def hammersley(index, count):
    """2D Hammersley point (index/count, radical_inverse(index, 2))."""
    if count < 1 or not 0 <= index < count:
        raise ValueError("need 0 <= index < count")
    return (index / count, radical_inverse(index, 2))


def stratified_samples(count, rng):
    """Jittered stratified 2D samples: count x count grid, shuffled."""
    if count < 1:
        raise ValueError("count must be >= 1")
    pts = [((x + rng.random()) / count, (y + rng.random()) / count)
           for y in range(count) for x in range(count)]
    for i in range(len(pts) - 1, 0, -1):  # Fisher-Yates with given rng
        j = int(rng.random() * (i + 1))
        pts[i], pts[j] = pts[j], pts[i]
    return pts


def oren_nayar(cos_i, cos_o, phi_diff, roughness):
    """Oren-Nayar rough diffuse BRDF factor (multiply albedo/pi outside
    or use as-is: returns f * pi-ish qualitative factor ~1 at rough=0)."""
    sigma2 = roughness * roughness
    a = 1.0 - 0.5 * sigma2 / (sigma2 + 0.33)
    b = 0.45 * sigma2 / (sigma2 + 0.09)
    sin_i = math.sqrt(max(0.0, 1 - cos_i * cos_i))
    sin_o = math.sqrt(max(0.0, 1 - cos_o * cos_o))
    tan_beta = min(sin_i, sin_o) / max(min(cos_i, cos_o), 1e-6) \
        if min(cos_i, cos_o) > 0 else 0.0
    return a + b * max(0.0, math.cos(phi_diff)) * tan_beta


def burley_diffuse(cos_i, cos_o, cos_d, roughness):
    """Disney/Burley diffuse retro-reflection factor (1 at rough=0)."""
    fd90 = 0.5 + 2.0 * roughness * cos_d * cos_d
    return ((1.0 + (fd90 - 1.0) * (1.0 - cos_o) ** 5)
            * (1.0 + (fd90 - 1.0) * (1.0 - cos_i) ** 5))


def sheen_lobe(cos_d, sheen=1.0):
    """Disney sheen retroreflection factor."""
    return sheen * (1.0 - min(max(cos_d, 0.0), 1.0)) ** 5


def clearcoat_lobe(cos_half, cos_i, cos_o, clearcoat=1.0,
                  roughness=0.25):
    """Clearcoat GGX lobe value (D*G*F / (4 cos_i cos_o), F0=0.04)."""
    if cos_i <= 0 or cos_o <= 0:
        return 0.0
    d = ggx_distribution(cos_half, roughness)
    g = smith_ggx_g(cos_i, cos_o, roughness)
    f = fresnel_schlick(cos_half, 0.04)
    return clearcoat * d * g * f / (4.0 * cos_i * cos_o)


def anisotropic_ggx(half, tangent, normal, roughness, anisotropy=0.5):
    """Anisotropic GGX D: stretch along tangent by anisotropy 0..1
    (brushed metal). half/tangent/normal unit, tangent ⟂ normal."""
    if not 0.0 <= anisotropy < 1.0:
        raise ValueError("anisotropy must be 0..<1")
    bitangent = _cross(_norm(normal), _norm(tangent))
    alpha = max(roughness, 0.02) ** 2
    ax = alpha / max(math.sqrt(1.0 - anisotropy), 1e-6)
    ay = alpha * math.sqrt(1.0 - anisotropy)
    hx, hy, hz = _dot(half, tangent), _dot(half, bitangent), \
        _dot(half, normal)
    denom = (hx / ax) ** 2 + (hy / ay) ** 2 + hz * hz
    return 1.0 / (math.pi * ax * ay * denom * denom)


def conductor_fresnel(cos_theta, eta, k):
    """Exact conductor Fresnel reflectance; eta/k scalar or RGB tuples
    (complex IOR metals: gold eta~(0.17,0.35,1.5) k~(3.1,2.4,1.9))."""
    def one(e, kk):
        cos_t = min(max(cos_theta, 0.0), 1.0)
        sin2 = 1.0 - cos_t * cos_t
        a2b2 = math.sqrt((e * e - kk * kk - sin2) ** 2
                         + 4 * e * e * kk * kk)
        a = math.sqrt(max(0.0, (a2b2 + e * e - kk * kk - sin2) / 2))
        rs = (a2b2 - 2 * a * cos_t + cos_t * cos_t) / \
            (a2b2 + 2 * a * cos_t + cos_t * cos_t)
        rp = rs * (a2b2 - 2 * a * cos_t * sin2 + sin2 * sin2) / \
            (a2b2 + 2 * a * cos_t * sin2 + sin2 * sin2) \
            if (a2b2 + 2 * a * cos_t * sin2 + sin2 * sin2) else rs
        return min(max(0.5 * (rs + rp), 0.0), 1.0)
    if isinstance(eta, tuple):
        return tuple(one(e, kk) for e, kk in zip(eta, k))
    return one(eta, k)


def thin_film_rgb(cos_theta, thickness_nm=400.0, ior=1.3):
    """Thin-film interference tint (soap/oil): per-channel reflectance
    factor 0..1 from optical path difference at 650/550/450 nm."""
    if thickness_nm < 0 or ior <= 1.0:
        raise ValueError("thickness_nm >= 0, ior > 1")
    sin2_t = (1.0 - cos_theta * cos_theta) / (ior * ior)
    cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
    opd = 2.0 * ior * thickness_nm * cos_t
    return tuple(0.5 + 0.5 * math.cos(2.0 * math.pi * opd / wl + math.pi)
                 for wl in (650.0, 550.0, 450.0))


def wavelength_to_rgb(nm):
    """Approximate spectral colour 380..780 nm -> linear-ish RGB 0..1."""
    if nm < 380 or nm > 780:
        return (0.0, 0.0, 0.0)
    if nm < 440:
        r, g, b = (440 - nm) / 60, 0.0, 1.0
    elif nm < 490:
        r, g, b = 0.0, (nm - 440) / 50, 1.0
    elif nm < 510:
        r, g, b = 0.0, 1.0, (510 - nm) / 20
    elif nm < 580:
        r, g, b = (nm - 510) / 70, 1.0, 0.0
    elif nm < 645:
        r, g, b = 1.0, (645 - nm) / 65, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    fall = 0.3 + 0.7 * (nm - 380) / 60 if nm < 440 else \
        0.3 + 0.7 * (780 - nm) / 135 if nm > 645 else 1.0
    return (r * fall, g * fall, b * fall)


def isotropic_phase():
    return 1.0 / (4.0 * math.pi)


def rayleigh_phase(cos_theta):
    """Rayleigh scattering phase (sky blue): 3/(16pi) (1 + cos^2)."""
    return 3.0 / (16.0 * math.pi) * (1.0 + cos_theta * cos_theta)


def sample_phase(rng, direction, kind="hg", g=0.0):
    """Sample scattered direction: kind hg | isotropic | rayleigh
    (rayleigh via rejection on cos theta, few iterations)."""
    d = _norm(direction)
    if kind == "hg":
        return _sample_hg(rng, d, g)
    if kind == "isotropic":
        return uniform_sphere_sample(rng)
    if kind == "rayleigh":
        while True:
            cos_t = 2.0 * rng.random() - 1.0
            if rng.random() < 0.5 * (1.0 + cos_t * cos_t):
                break
        phi = 2.0 * math.pi * rng.random()
        r = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
        return _to_world((r * math.cos(phi), r * math.sin(phi), cos_t), d)
    raise ValueError("phase kind: hg|isotropic|rayleigh")


def beer_lambert(sigma, distance):
    """Transmittance exp(-sigma*d); sigma scalar or RGB tuple."""
    if distance < 0:
        raise ValueError("distance must be >= 0")
    if isinstance(sigma, tuple):
        return tuple(math.exp(-s * distance) for s in sigma)
    return math.exp(-sigma * distance)


def critical_angle(n1, n2):
    """Total-internal-reflection critical angle radians (None if n1<=n2)."""
    return math.asin(n2 / n1) if n1 > n2 > 0 else None


def fresnel_average(ior):
    """Hemisphere-average dielectric Fresnel (approx, for energy terms)."""
    if ior <= 0:
        raise ValueError("ior must be > 0")
    return min(1.0, ((ior - 1.0) / (ior + 1.0)) ** 2
               + 0.05 * (1.0 - 1.0 / max(ior, 1.0)))


def sun_solid_angle(angle_deg=0.53):
    """Solid angle (sr) of a disc of angular diameter angle_deg."""
    return 2.0 * math.pi * (1.0 - math.cos(math.radians(angle_deg) / 2))


def sky_radiance(direction, sun_direction=(0.4, 0.4, 0.8), turbidity=3.0,
                 sun_intensity=20.0):
    """Analytic sky (gradient + Rayleigh-ish horizon + sun disc/glow):
    linear RGB radiance. turbidity 1=crystal, 10=hazy."""
    d = _norm(direction); s = _norm(sun_direction)
    if not 1.0 <= turbidity <= 10.0:
        raise ValueError("turbidity must be 1..10")
    up = max(d[2], -0.05)
    horizon = math.exp(-max(up, 0.0) * (6.0 - 0.4 * turbidity))
    zenith = (0.18, 0.34, 0.75)
    haze = (0.75, 0.78, 0.82)
    base = tuple(zenith[i] * (1 - horizon) + haze[i] * horizon
                 for i in range(3))
    cos_sun = _dot(d, s)
    glow = max(cos_sun, 0.0) ** (64.0 / turbidity) * 0.35
    disc = sun_intensity if cos_sun > math.cos(math.radians(0.53) / 2) \
        else 0.0
    warm = (1.0, 0.85, 0.65)
    return tuple(base[i] + warm[i] * (glow + disc) for i in range(3))


def russian_roulette(throughput, rng, max_prob=0.95):
    """Russian roulette: returns (survived, scale). Unbiased: E[scale]
    over survivors = 1. throughput scalar or RGB (uses max channel)."""
    p = max(throughput) if isinstance(throughput, tuple) else throughput
    p = min(max(p, 0.0), max_prob)
    if p <= 0:
        return (False, 0.0)
    return (True, 1.0 / p) if rng.random() < p else (False, 0.0)


def clamp_throughput(value, limit=10.0):
    """Firefly clamp for path throughput/radiance (scalar or RGB)."""
    if limit <= 0:
        raise ValueError("limit must be > 0")
    if isinstance(value, tuple):
        return tuple(min(max(v, 0.0), limit) for v in value)
    return min(max(value, 0.0), limit)


def light_selection_probs(powers):
    """Normalised pick probabilities proportional to emitted power."""
    total = sum(max(p, 0.0) for p in powers)
    if total <= 0:
        raise ValueError("at least one light power must be > 0")
    return [max(p, 0.0) / total for p in powers]


def pick_light(powers, rng):
    """Pick a light index by power; returns (index, pdf)."""
    probs = light_selection_probs(powers)
    u, acc = rng.random(), 0.0
    for i, p in enumerate(probs):
        acc += p
        if u < acc:
            return i, p
    return len(probs) - 1, probs[-1]


def principled_bsdf_eval(normal, view, light_dir, base_color=(0.8, 0.8, 0.8),
                         roughness=0.5, metallic=0.0, sheen=0.0,
                         clearcoat=0.0):
    """Disney-principled-style BRDF value f(wi, wo) RGB: Burley diffuse +
    GGX specular (VNDF-consistent D/G/F) + sheen + clearcoat. Multiply
    by irradiance * cos_i for outgoing radiance."""
    n, v, l = _norm(normal), _norm(view), _norm(light_dir)
    cos_i, cos_o = _dot(n, l), _dot(n, v)
    if cos_i <= 0 or cos_o <= 0:
        return (0.0, 0.0, 0.0)
    half = _norm(_add(v, l))
    cos_h, cos_d = _dot(n, half), _dot(half, l)
    diffuse = burley_diffuse(cos_i, cos_o, cos_d, roughness) / math.pi
    d = ggx_distribution(cos_h, roughness)
    g = smith_ggx_g(cos_i, cos_o, roughness)
    f0 = tuple(0.04 * (1 - metallic) + base_color[i] * metallic
               for i in range(3))
    fres = fresnel_schlick(cos_d, f0)
    spec = d * g / (4.0 * cos_i * cos_o)
    coat = clearcoat_lobe(cos_h, cos_i, cos_o, clearcoat) \
        if clearcoat else 0.0
    sh = sheen_lobe(cos_d, sheen)
    return tuple(base_color[i] * (1 - metallic) * diffuse
                 + fres[i] * spec + coat + sh * base_color[i]
                 for i in range(3))


def breadth_selftest():
    """Deterministic proof: sampler/pdf pairs + BSDF/phase/sky analytics."""
    import random
    rng = random.Random(11)
    checks = {}
    checks["smith"] = bool(smith_ggx_g1(1.0, 0.5) == 1.0
                           and 0 < smith_ggx_g(0.5, 0.5, 0.5) < 1
                           and smith_ggx_g1(0.0, 0.5) == 0.0)
    n, v = (0.0, 0.0, 1.0), _norm((0.3, 0.0, 1.0))
    dirs = [ggx_vndf_sample(v, n, 0.4, rng) for _ in range(400)]
    checks["vndf"] = bool(all(p >= 0 for d, p in dirs)
                          and sum(d[2] <= 0 for d, _ in dirs) / 400 < 0.1
                          and abs(sum(d[0] for d, _ in dirs) / 400
                                  + 0.29) < 0.12)
    cone = [cone_sample(n, 0.5, rng) for _ in range(400)]
    checks["cone_disk_tri"] = bool(
        all(d[2] >= 0.5 - 1e-9 for d in cone)
        and abs(cone_pdf(0.5) * 2 * math.pi * 0.5 - 1) < 1e-12
        and all(math.hypot(*disk_sample(rng)) <= 1.0 for _ in range(50))
        and abs(sum(triangle_sample((0, 0, 0), (3, 0, 0), (0, 3, 0), rng)[0]
                    for _ in range(300)) / 300 - 1.0) < 0.25)
    checks["sequences"] = bool(halton(1, 2) == 0.5 and halton(3, 2) == 0.75
                               and hammersley(0, 4) == (0.0, 0.0)
                               and len(stratified_samples(4, rng)) == 16)
    # phase functions integrate to 1 over the sphere (numeric, cos space)
    for fn in (rayleigh_phase, lambda c: hg_phase(c, 0.5)):
        total = sum(fn(-1 + 2 * (i + 0.5) / 2000) for i in range(2000)) \
            * 2 / 2000 * 2 * math.pi
        assert abs(total - 1.0) < 0.01, total
    checks["phase"] = bool(abs(_norm(sample_phase(rng, n, "rayleigh"))[2])
                           <= 1.0)
    gold = conductor_fresnel(1.0, (0.17, 0.35, 1.5), (3.1, 2.4, 1.9))
    checks["conductor_film"] = bool(gold[0] > gold[2] > 0
                                    and thin_film_rgb(1.0, 0.0) !=
                                    thin_film_rgb(1.0, 400.0)
                                    and wavelength_to_rgb(650)[0] > 0.9
                                    and wavelength_to_rgb(100) == (0, 0, 0))
    checks["bsdf"] = bool(
        principled_bsdf_eval(n, v, _norm((-0.3, 0, 1)))[0] > 0
        and principled_bsdf_eval(n, v, (0, 0, -1)) == (0.0, 0.0, 0.0)
        and oren_nayar(1, 1, 0, 0.0) == 1.0
        and burley_diffuse(1, 1, 1, 0.0) == 1.0
        and abs(anisotropic_ggx(n, (1, 0, 0), n, 0.5, 0.0)
                - ggx_distribution(1.0, 0.5)) < 1e-9)
    checks["sky_rr_lights"] = bool(
        sky_radiance((0.4, 0.4, 0.8))[0] > sky_radiance((0, 0, 1))[0]
        and sun_solid_angle() > 0
        and abs(sum(light_selection_probs([1, 3])) - 1) < 1e-12
        and pick_light([0, 1], rng) == (1, 1.0)
        and clamp_throughput((20.0, 1.0, -1.0)) == (10.0, 1.0, 0.0)
        and beer_lambert(0.0, 5.0) == 1.0
        and critical_angle(1.5, 1.0) is not None
        and critical_angle(1.0, 1.5) is None)
    survived = [russian_roulette(0.5, rng) for _ in range(2000)]
    mean_scale = sum(s for ok, s in survived if ok) / 2000
    checks["rr_unbiased"] = abs(mean_scale - 1.0) < 0.08
    assert all(checks.values()), checks
    return {"module": "pathtrace", "checks": checks,
            "gold_fresnel_normal": gold, "rr_mean_scale": mean_scale}


__all__ += ["LightPortal", "smith_ggx_g1", "smith_ggx_g", "ggx_vndf_sample",
            "ggx_vndf_pdf", "cosine_hemisphere_pdf",
            "uniform_hemisphere_sample", "uniform_sphere_sample",
            "cone_sample", "cone_pdf", "disk_sample", "triangle_sample",
            "radical_inverse", "halton", "hammersley", "stratified_samples",
            "oren_nayar", "burley_diffuse", "sheen_lobe", "clearcoat_lobe",
            "anisotropic_ggx", "conductor_fresnel", "thin_film_rgb",
            "wavelength_to_rgb", "isotropic_phase", "rayleigh_phase",
            "sample_phase", "beer_lambert", "critical_angle",
            "fresnel_average", "sun_solid_angle", "sky_radiance",
            "russian_roulette", "clamp_throughput", "light_selection_probs",
            "pick_light", "principled_bsdf_eval", "breadth_selftest"]

if __name__ == "__main__":
    raise SystemExit(_main())
