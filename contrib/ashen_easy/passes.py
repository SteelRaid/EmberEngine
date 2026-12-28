"""ashen_easy.passes -- render passes / AOVs + float EXR (Blender-style, easy).

One call renders every pass from the *real* Ashen scene geometry (CPU
rasteriser over ``scene.objects`` -- no GPU, no moderngl, RAM-light):

    from ashen_easy.scene_easy import make_scene
    from ashen_easy.passes import render_passes

    scene, camera = make_scene([
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta"},
        {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1], "color": "teal"},
        {"shape": "cylinder", "radius": 0.3, "height": 1.6,
         "at": [2.2, 0, 0], "color": "gold"},
    ])
    # object index 0 is the ground, then objects in add order
    result = render_passes((scene, camera), width=640, height=360,
                           emission={3: ("#ffb347", 3.0)})
    result.color        # HxWx4 float32 linear HDR RGBA (alpha 0 = sky)
    result.depth        # HxW   float32 metres from camera (sky = far)
    result.normal       # HxWx3 float32 world-space unit normals (sky = 0)
    result.object_id    # HxW   int32, 0 = sky, 1..N in scene order
    result.emission     # HxWx3 float32 linear HDR emitted light
    result.save_exr("passes.exr")          # real OpenEXR, float channels
    result.contact_sheet("passes.png")     # labelled preview of all 5

Ashen Core materials have no emission field, so emission is supplied per
object here: ``emission={index_or_name: spec}`` (or a list aligned with the
scene objects). A spec is ``"#ffb347"``, ``(r, g, b)`` linear,
``(r, g, b, strength)``, ``("#ffb347", strength)`` or
``{"color": ..., "strength": ...}``. If a future material grows an
``emission``/``emissive`` attribute it is honoured automatically.

EXR is written/read with the stdlib only (uncompressed scanline OpenEXR,
float32 or half channels, uint32 for object id) -- no OpenEXR install
needed. ``write_exr``/``read_exr`` also work standalone for any channels,
which is how custom AOVs ride along: ``render_passes(...,
extra_aovs={"mask": hxw_array})``.

Wave-9 data passes (opt-in, so the default five above are unchanged):
``passes="all"`` adds ``mist`` (HxW 0..1, 0 at ``mist_start`` metres, 1 at
``mist_end`` and on sky), ``uv`` (HxWx2 mesh UVs, sky 0), ``position``
(HxWx3 world XYZ, sky 0; ``|position-eye| == depth`` on hits) and
``vector`` (HxWx4 motion in pixels/frame: prev_dx, prev_dy, next_dx,
next_dy, where prev = current_px - prev_px and next = next_px -
current_px; +x right, +y down). Motion comes from ``previous_source`` /
``next_source`` (same object/vertex order, camera may move too) or from
``velocities={index_or_name: (dx, dy, dz)}`` world displacement per frame;
with neither, vector is 0 (static). ``passes="data"`` = the four new ones.

Wave-11 light passes (opt-in): ``passes="light"`` adds ``diffuse``,
``glossy``, ``transmission`` and ``volume`` (each HxWx3 float32 linear
HDR, 0 on sky/holdout). They are an exact decomposition of the beauty
shading on geometry hits::

    color.rgb == diffuse + glossy + transmission + volume
                 + emission * exp(-fog * depth)      (alpha > 0)

Diffuse = ambient sky + sun Lambert term, scaled by ``1-transmission``;
glossy = sun specular highlight + metallic sky rim; transmission = the
``transmission`` share of the diffuse incident light (per-object via
``transmission={index_or_name: 0..1}`` or a material ``transmission``
attribute; the rasteriser cannot refract the background, so this is the
dielectric lobe share, and beauty is unchanged by the split); volume =
fog inscatter ``horizon * (1-exp(-fog*depth))``, with the other lobes
fog-attenuated by ``exp(-fog*depth)``. ``passes="all"`` = default five
+ data four + light four.

Light linking + light groups + ray visibility (depth wave):
``render_passes(..., names=[...], linked_rig=LinkedRig(...))`` replaces
the stock sun term with the rig's lights (sun/point/spot/area, same
falloff maths as ``lights.py``), filtered per receiver object by light
linking, shadowed by real CPU shadow rays against the scene triangles
filtered by shadow linking (``shadows=False`` disables occlusion only).
Raw per-group contributions land in ``result.light_groups``
(``"environment"`` = ambient sky + metallic rim + volume + emission,
plus each rig group and ``"ungrouped"`` when needed), ride the EXR as
``lightgroup.<name>.R/G/B``, and reconstruct exactly::

    color.rgb == environment + sum(group_raw * intensity * tint)  (hits)

``result.relight_light_groups({"warm": 2.0})`` recombines them with new
multipliers, no re-render. A plain ``LightRig`` or a ``LinkedRig``
dict is accepted and wrapped. ``ray_visibility={name_or_index:
{"camera": False, "shadow": False, ...}}`` (aliases specular/volume/
primary/dielectric; also honoured from an object's/material's
``ray_visibility`` attribute): ``camera=False`` objects are not
rasterised but still cast shadows, ``shadow=False`` objects never
occlude. diffuse/glossy/transmission/scatter visibility gates bounce
rays, which this direct-light rasteriser does not cast -- those flags
are validated/recorded here and take real effect in ``pathtrace``.

View layers (Blender-style): ``render_view_layers(source, {"bg":
{"objects": ["ground", "box"]}, "fg": {"objects": ["sphere"],
"background": False}}, ...)`` renders each layer separately (include /
exclude / holdout object sets; holdout occludes with alpha 0), and
``composite_view_layers(results)`` alpha-overs them in order.
``save_view_layers_exr(results, path)`` writes one multilayer EXR with
``layer.pass.Channel`` names.

Cycles-style passes (opt-in, ``passes="cycles"``; ``passes="full"`` is
every pass, ``passes="all"`` keeps its historical 13): ``ao`` (HxW
ambient occlusion 0..1, 1 = unoccluded, from real position/normal
geometry), ``shadow`` (HxW sun visibility 1 = lit, 0 = shadowed, from
a sun shadow map over the real triangles -- multiply a direct-light
term by it), ``environment`` (HxWx3 sky radiance, 0 on geometry, so
``color == environment + hit_radiance * alpha``), ``material_id``
(HxW int32 material pass index, 0 = sky; objects with identical
material signature share an id, ``material_ids=``/``material_labels=``
override), ``albedo`` (HxWx3 denoising/base colour, sky 0),
``diffuse_color`` and ``glossy_color`` (Cycles colour passes: diffuse
albedo and specular F0). Per-object custom AOVs (Blender shader AOV
output) ride the rasteriser, so occlusion is correct:
``aov_values={"heat": {"sphere": 0.9}, "tint": {"sphere": (1, 0, 0)}}``
(value AOV HxW, colour AOV HxWx3/4; missing objects/sky = 0 or the
spec's ``default``). ``extra_aovs=`` still accepts ready-made arrays.

EXR: ``write_exr(..., compression="zip"|"zips"|"none")`` (OpenEXR ZIP
= 16 scanlines/chunk, ZIPS = 1; the reader reads all three, including
stored-raw chunks), typed header metadata (str/int/float/(x, y) ->
string/int/float/v2f|v2i) and ``display_window=`` /
``data_window_offset=`` for render-border/crop layouts.

Resolution is capped at 1280x720 pixels (either orientation) to keep RAM
predictable: all five passes together are ~44 MB at 720p, ~11 MB at
640x360. Colour is linear HDR (not tonemapped, values may exceed 1);
use :meth:`PassResult.contact_sheet` / ``preview`` for display images.
Shading mirrors the Ashen surface shader (sun + ambient sky + specular +
fog) minus shadows/grain/mirror reflections, which need the GPU renderer.

Wave-14 shadow catcher + direct/indirect AOVs (opt-in, so "all"=13 and
"full"=20 stay stable): ``passes=["shadow_catcher"]`` (or
``shadow_catcher="ground"`` / index / list) adds an HxWx4 float32 RGBA
pass that is transparent everywhere except where a catcher object is
shadowed -- alpha = shadow darkness x ``shadow_catcher_strength``,
RGB = ``shadow_catcher_color`` (default black), exact shadow rays
against every non-catcher occluder, weighted across the stock sun or
every linked-rig light affecting the catcher. Composite it over any
background with ``composite_shadow_catcher(bg, result.shadow_catcher)``
(Blender Cycles shadow-catcher semantics; direct light only, no
indirect bounce darkening). ``passes="direct_indirect"`` adds the eight
Cycles split passes diffuse/glossy/transmission/volume x
direct/indirect (direct = sun/rig lights, indirect = ambient sky +
metallic rim + fog inscatter); each pair sums exactly to its combined
light pass. Both ride the EXR (``shadow_catcher.RGBA``,
``diffuse_direct.RGB`` ...) and ``load_exr`` rebuilds them.
"""

from __future__ import annotations

import json
import math
import os
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np

__all__ = [
    "PASS_NAMES", "DATA_PASS_NAMES", "LIGHT_PASS_NAMES", "ALL_PASS_NAMES",
    "CYCLES_PASS_NAMES", "EVERY_PASS_NAMES", "DIRECT_INDIRECT_PASS_NAMES",
    "SHADOW_CATCHER_PASS_NAMES", "KNOWN_PASS_NAMES", "EXR_COMPRESSIONS",
    "MAX_PIXELS",
    "PassError", "PassResult", "ViewLayer",
    "render_passes", "render_aov", "render_view_layers",
    "composite_shadow_catcher", "shadow_catcher_from_passes",
    "composite_view_layers", "save_view_layers_exr",
    "write_exr", "read_exr", "read_exr_header",
    "save_exr", "load_exr", "describe",
]

PASS_NAMES = ("color", "depth", "normal", "object_id", "emission")
DATA_PASS_NAMES = ("mist", "uv", "vector", "position")
LIGHT_PASS_NAMES = ("diffuse", "glossy", "transmission", "volume")
# "all" is the historical 13 (kept stable); cycles passes are opt-in and
# "full"/"everything" selects all 20.
ALL_PASS_NAMES = PASS_NAMES + DATA_PASS_NAMES + LIGHT_PASS_NAMES
CYCLES_PASS_NAMES = ("ao", "shadow", "environment", "material_id",
                     "albedo", "diffuse_color", "glossy_color")
EVERY_PASS_NAMES = ALL_PASS_NAMES + CYCLES_PASS_NAMES
# Wave-14 opt-in passes: NOT in "all"/"full" (those counts are stable
# contracts); request them by name or via passes="direct_indirect".
DIRECT_INDIRECT_PASS_NAMES = (
    "diffuse_direct", "diffuse_indirect",
    "glossy_direct", "glossy_indirect",
    "transmission_direct", "transmission_indirect",
    "volume_direct", "volume_indirect")
SHADOW_CATCHER_PASS_NAMES = ("shadow_catcher",)
KNOWN_PASS_NAMES = (EVERY_PASS_NAMES + DIRECT_INDIRECT_PASS_NAMES
                    + SHADOW_CATCHER_PASS_NAMES)
EXR_COMPRESSIONS = ("none", "zips", "zip")
_PASS_ALIASES = {
    "combined": "color", "rgba": "color", "beauty": "color",
    "z": "depth", "object_index": "object_id", "objectid": "object_id",
    "id": "object_id", "index": "object_id", "normals": "normal",
    "emit": "emission", "emissive": "emission",
    "motion": "vector", "motion_vector": "vector", "vectors": "vector",
    "pos": "position", "world_position": "position", "uvs": "uv",
    "specular": "glossy", "scatter": "volume",
    "ambient_occlusion": "ao", "occlusion": "ao",
    "sun_visibility": "shadow", "shadow_visibility": "shadow",
    "env": "environment", "sky": "environment",
    "material_index": "material_id", "materialid": "material_id",
    "denoising_albedo": "albedo", "base_color": "albedo",
    "base_colour": "albedo", "diffuse_albedo": "diffuse_color",
    "glossy_albedo": "glossy_color", "specular_color": "glossy_color",
    "shadowcatcher": "shadow_catcher", "catcher": "shadow_catcher",
    "diffdir": "diffuse_direct", "diffind": "diffuse_indirect",
    "glossdir": "glossy_direct", "glossind": "glossy_indirect",
    "transdir": "transmission_direct", "transind": "transmission_indirect",
    "volumedir": "volume_direct", "volumeind": "volume_indirect",
}
MAX_PIXELS = 1280 * 720
MAX_DIMENSION = 1280


class PassError(ValueError):
    """A mistake with the fix written into the message."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(float(v))


def _hex_linear(color: str) -> tuple[float, float, float]:
    text = str(color).strip().removeprefix("#")
    if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
        raise PassError(f"emission color must be '#rrggbb', got {color!r}. "
                        "Example: emission={1: ('#ffb347', 3.0)}.")
    srgb = [int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                 for c in srgb)  # type: ignore[return-value]


def _emission_rgb(spec: Any) -> np.ndarray:
    """Any accepted emission spec -> linear HDR (3,) float64, >= 0."""
    strength = 1.0
    color: Any = spec
    if isinstance(spec, Mapping):
        color = spec.get("color", spec.get("colour", "#ffffff"))
        strength = spec.get("strength", spec.get("power", 1.0))
    elif isinstance(spec, (list, tuple)) and len(spec) == 2 \
            and isinstance(spec[0], str):
        color, strength = spec
    if not _finite_number(strength) or float(strength) < 0:
        raise PassError(f"emission strength must be a number >= 0, got "
                        f"{strength!r}. Example: emission={{1: ('#ffb347', 3.0)}}.")
    if isinstance(color, str):
        rgb = np.array(_hex_linear(color), dtype="float64")
    elif isinstance(color, (list, tuple, np.ndarray)) and len(color) in (3, 4):
        vals = [float(v) for v in color]
        if not all(math.isfinite(v) and v >= 0 for v in vals):
            raise PassError(f"emission color values must be finite and >= 0, "
                            f"got {color!r}.")
        rgb = np.array(vals[:3], dtype="float64")
        if len(vals) == 4:
            strength = float(strength) * vals[3]
    else:
        raise PassError(f"emission spec must be '#rrggbb', (r, g, b), "
                        f"(r, g, b, strength), ('#rrggbb', strength) or "
                        f"{{'color': ..., 'strength': ...}}; got {spec!r}.")
    return rgb * float(strength)


def _resolve_passes(passes: Any) -> tuple[str, ...]:
    if passes is None:
        return PASS_NAMES
    if isinstance(passes, str):
        passes = [p.strip() for p in passes.replace(",", " ").split()]
    out: list[str] = []
    for name in passes:
        key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
        if key == "all":
            expanded: Sequence[str] = ALL_PASS_NAMES
        elif key in ("full", "everything"):
            expanded = EVERY_PASS_NAMES
        elif key == "data":
            expanded = DATA_PASS_NAMES
        elif key == "light":
            expanded = LIGHT_PASS_NAMES
        elif key == "cycles":
            expanded = CYCLES_PASS_NAMES
        elif key in ("direct_indirect", "di", "split"):
            expanded = DIRECT_INDIRECT_PASS_NAMES
        else:
            expanded = (_PASS_ALIASES.get(key, key),)
        for item in expanded:
            if item not in KNOWN_PASS_NAMES:
                raise PassError(f"Unknown pass {name!r}. Valid passes: "
                                f"{', '.join(KNOWN_PASS_NAMES)} plus 'all' / "
                                "'full' / 'data' / 'light' / 'cycles' / "
                                "'direct_indirect' "
                                "(aliases: combined, z, object_index, emit, "
                                "motion, pos, ambient_occlusion, env, "
                                "material_index, denoising_albedo, catcher, "
                                "diffdir/diffind/glossdir/glossind).")
            if item not in out:
                out.append(item)
    if not out:
        raise PassError(f"passes must name at least one of "
                        f"{KNOWN_PASS_NAMES}, 'all', 'full', 'data', "
                        "'light', 'cycles', 'direct_indirect', or be None "
                        "for the default five.")
    # stable canonical order regardless of request order
    return tuple(n for n in KNOWN_PASS_NAMES if n in out)


def _check_size(width: Any, height: Any) -> tuple[int, int]:
    for label, v in (("width", width), ("height", height)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise PassError(f"{label} must be a whole number of pixels >= 1, "
                            f"got {v!r}. Example: width=640, height=360.")
        if v > MAX_DIMENSION:
            raise PassError(f"{label}={v} exceeds the {MAX_DIMENSION}px cap "
                            "(RAM guard). Fix: render at 1280x720 or smaller.")
    if width * height > MAX_PIXELS:
        raise PassError(f"{width}x{height} exceeds the 720p pixel cap "
                        f"({MAX_PIXELS} px, RAM guard). Fix: 1280x720, "
                        "640x360, or 720x1280 portrait.")
    return int(width), int(height)


# --------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------

@dataclass
class PassResult:
    """All rendered passes plus the object table they refer to."""

    color: Optional[np.ndarray] = None       # HxWx4 float32 linear HDR
    depth: Optional[np.ndarray] = None       # HxW float32 metres
    normal: Optional[np.ndarray] = None      # HxWx3 float32 world unit
    object_id: Optional[np.ndarray] = None   # HxW int32, 0 = background
    emission: Optional[np.ndarray] = None    # HxWx3 float32 linear HDR
    mist: Optional[np.ndarray] = None        # HxW float32 0..1 (sky = 1)
    uv: Optional[np.ndarray] = None          # HxWx2 float32 mesh UV (sky 0)
    vector: Optional[np.ndarray] = None      # HxWx4 float32 px/frame motion
    position: Optional[np.ndarray] = None    # HxWx3 float32 world XYZ
    diffuse: Optional[np.ndarray] = None     # HxWx3 float32 linear HDR
    glossy: Optional[np.ndarray] = None      # HxWx3 float32 linear HDR
    transmission: Optional[np.ndarray] = None  # HxWx3 float32 linear HDR
    volume: Optional[np.ndarray] = None      # HxWx3 float32 fog inscatter
    ao: Optional[np.ndarray] = None          # HxW float32 0..1, 1 = open
    shadow: Optional[np.ndarray] = None      # HxW float32 sun visibility
    environment: Optional[np.ndarray] = None  # HxWx3 float32 sky radiance
    material_id: Optional[np.ndarray] = None  # HxW int32, 0 = background
    albedo: Optional[np.ndarray] = None      # HxWx3 float32 base colour
    diffuse_color: Optional[np.ndarray] = None  # HxWx3 diffuse albedo
    glossy_color: Optional[np.ndarray] = None   # HxWx3 specular F0
    diffuse_direct: Optional[np.ndarray] = None      # HxWx3 sun/rig diffuse
    diffuse_indirect: Optional[np.ndarray] = None    # HxWx3 ambient diffuse
    glossy_direct: Optional[np.ndarray] = None       # HxWx3 sun/rig specular
    glossy_indirect: Optional[np.ndarray] = None     # HxWx3 rim/sky glossy
    transmission_direct: Optional[np.ndarray] = None
    transmission_indirect: Optional[np.ndarray] = None
    volume_direct: Optional[np.ndarray] = None       # HxWx3 (0: no direct vol)
    volume_indirect: Optional[np.ndarray] = None     # HxWx3 fog inscatter
    shadow_catcher: Optional[np.ndarray] = None  # HxWx4 RGBA, alpha=darkness
    width: int = 0
    height: int = 0
    objects: list = field(default_factory=list)   # [{index,id,name,emission}]
    # raw light-group passes {group: HxWx3}; "environment" included.
    # Beauty = environment + sum(raw * intensity * tint) on hits;
    # multipliers live in metadata["light_group_relight"].
    light_groups: dict = field(default_factory=dict)
    extra_aovs: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __getitem__(self, name: str) -> np.ndarray:
        key = _PASS_ALIASES.get(str(name).lower(), str(name).lower())
        if key in KNOWN_PASS_NAMES:
            value = getattr(self, key)
            if value is None:
                raise PassError(f"pass {key!r} was not rendered. Fix: add it "
                                f"to passes=... (rendered: {self.names()}).")
            return value
        if name in self.extra_aovs:
            return self.extra_aovs[name]
        if isinstance(name, str) and name.startswith("lightgroup."):
            group = name.split(".", 1)[1]
            if group in self.light_groups:
                return self.light_groups[group]
        raise PassError(f"Unknown pass/AOV {name!r}. Available: "
                        f"{self.names() + sorted(self.extra_aovs)}.")

    def relight_light_groups(self, overrides: Any = None) -> np.ndarray:
        """Recombine raw light-group passes into beauty RGB (HxWx3).

        ``overrides``: {group: intensity | (intensity, tint) |
        {"intensity": x, "tint": (r, g, b)}}; groups not named keep
        the rig multipliers recorded at render time (environment and
        ungrouped default to 1). With no overrides this reproduces
        ``color[..., :3]`` on geometry hits exactly (sky/holdout 0).
        """
        if not self.light_groups:
            raise PassError("no light-group passes rendered. Fix: pass "
                            "linked_rig=... to render_passes() with the "
                            "color or a light pass requested.")
        recorded = self.metadata.get("light_group_relight", {})
        overrides = dict(overrides or {})
        unknown = set(overrides) - set(self.light_groups)
        if unknown:
            raise PassError(f"unknown light group(s) {sorted(unknown)}. "
                            f"Rendered groups: {sorted(self.light_groups)}.")
        total = None
        for group, arr in self.light_groups.items():
            spec = overrides.get(group, recorded.get(group, 1.0))
            if isinstance(spec, Mapping):
                intensity = spec.get("intensity", 1.0)
                tint = spec.get("tint", (1.0, 1.0, 1.0))
            elif isinstance(spec, (list, tuple)) and len(spec) == 2 \
                    and isinstance(spec[1], (list, tuple)):
                intensity, tint = spec
            else:
                intensity, tint = spec, (1.0, 1.0, 1.0)
            if not _finite_number(intensity) or float(intensity) < 0:
                raise PassError(f"light group {group!r} intensity must be "
                                f"a number >= 0, got {intensity!r}.")
            tint_arr = np.asarray(tint, dtype="float64")
            if tint_arr.shape != (3,) or not np.isfinite(tint_arr).all() \
                    or (tint_arr < 0).any():
                raise PassError(f"light group {group!r} tint must be 3 "
                                f"non-negative numbers, got {tint!r}.")
            contrib = arr.astype("float64") * float(intensity) * tint_arr
            total = contrib if total is None else total + contrib
        return total.astype(np.float32)

    def names(self) -> list[str]:
        return [n for n in KNOWN_PASS_NAMES if getattr(self, n) is not None]

    def stats(self) -> dict[str, Any]:
        """Exact per-pass numbers (min/max/mean/coverage) -- proof, not vibes."""
        out: dict[str, Any] = {"width": self.width, "height": self.height,
                               "objects": len(self.objects)}
        for name in self.names():
            arr = getattr(self, name)
            entry: dict[str, Any] = {
                "shape": list(arr.shape), "dtype": str(arr.dtype),
                "min": float(arr.min()), "max": float(arr.max()),
                "mean": float(arr.mean()),
                "finite": bool(np.isfinite(arr).all()),
            }
            if name == "object_id":
                ids, counts = np.unique(arr, return_counts=True)
                entry["unique_ids"] = [int(i) for i in ids]
                entry["pixels_per_id"] = {int(i): int(c)
                                          for i, c in zip(ids, counts)}
            if name == "color":
                entry["coverage"] = float((arr[..., 3] > 0).mean())
                entry["hdr_pixels_over_1"] = int((arr[..., :3] > 1).any(-1).sum())
            if name == "normal":
                lengths = np.linalg.norm(arr, axis=-1)
                hit = lengths > 0
                entry["hit_pixels"] = int(hit.sum())
                entry["unit_length_max_error"] = \
                    float(np.abs(lengths[hit] - 1).max()) if hit.any() else 0.0
            if name in ("emission", "environment", "albedo",
                        "diffuse_color", "glossy_color") + LIGHT_PASS_NAMES \
                    + DIRECT_INDIRECT_PASS_NAMES:
                entry["lit_pixels"] = int((arr > 0).any(-1).sum())
                entry["mean_rgb"] = [float(v) for v in arr.reshape(-1, 3).mean(0)]
            if name in ("ao", "shadow"):
                entry["open_pixels"] = int((arr >= 0.999).sum())
                entry["occluded_pixels"] = int((arr < 0.999).sum())
                entry["fully_occluded_pixels"] = int((arr <= 0.001).sum())
            if name == "shadow_catcher":
                alpha = arr[..., 3]
                entry["shadow_pixels"] = int((alpha > 0.001).sum())
                entry["transparent_pixels"] = int((alpha <= 0.001).sum())
                entry["max_alpha"] = float(alpha.max()) if alpha.size else 0.0
                entry["mean_alpha"] = float(alpha.mean()) if alpha.size else 0.0
            if name == "material_id":
                ids, counts = np.unique(arr, return_counts=True)
                entry["unique_ids"] = [int(i) for i in ids]
                entry["pixels_per_id"] = {int(i): int(c)
                                          for i, c in zip(ids, counts)}
            if name == "mist":
                entry["sky_pixels"] = int((arr >= 1).sum())
                entry["partial_pixels"] = int(((arr > 0) & (arr < 1)).sum())
            if name == "uv":
                entry["u_range"] = [float(arr[..., 0].min()),
                                    float(arr[..., 0].max())]
                entry["v_range"] = [float(arr[..., 1].min()),
                                    float(arr[..., 1].max())]
            if name == "vector":
                mag = np.maximum(np.linalg.norm(arr[..., :2], axis=-1),
                                 np.linalg.norm(arr[..., 2:], axis=-1))
                entry["moving_pixels"] = int((mag > 0.01).sum())
                entry["max_magnitude_px"] = float(mag.max()) if mag.size else 0.0
                entry["mean_magnitude_px"] = float(mag.mean()) if mag.size else 0.0
            if name == "position":
                hit = np.linalg.norm(arr, axis=-1) > 0
                entry["hit_pixels"] = int(hit.sum())
                if hit.any():
                    entry["bbox_min"] = [float(v) for v in arr[hit].min(0)]
                    entry["bbox_max"] = [float(v) for v in arr[hit].max(0)]
            out[name] = entry
        return out

    def describe(self) -> dict[str, Any]:
        return {"passes": self.names(), "extra_aovs": sorted(self.extra_aovs),
                "light_groups": sorted(self.light_groups),
                "width": self.width, "height": self.height,
                "objects": self.objects, "metadata": self.metadata,
                "stats": self.stats()}

    # -- output ------------------------------------------------------------
    def channels(self, passes: Any = None) -> dict[str, np.ndarray]:
        """EXR channel map: color.R/G/B/A, depth.Z, normal.X/Y/Z,
        emission.R/G/B, object_id.ID, plus extra AOVs."""
        wanted = _resolve_passes(passes) if passes is not None else tuple(self.names())
        ch: dict[str, np.ndarray] = {}
        for name in wanted:
            arr = self[name]
            if name == "color":
                for i, suffix in enumerate("RGBA"):
                    ch[f"color.{suffix}"] = arr[..., i]
            elif name == "depth":
                ch["depth.Z"] = arr
            elif name == "normal":
                for i, suffix in enumerate("XYZ"):
                    ch[f"normal.{suffix}"] = arr[..., i]
            elif name == "emission":
                for i, suffix in enumerate("RGB"):
                    ch[f"emission.{suffix}"] = arr[..., i]
            elif name == "object_id":
                ch["object_id.ID"] = arr.astype(np.uint32)
            elif name == "mist":
                ch["mist.Y"] = arr
            elif name == "uv":
                ch["uv.U"], ch["uv.V"] = arr[..., 0], arr[..., 1]
            elif name == "vector":
                for i, suffix in enumerate("XYZW"):
                    ch[f"vector.{suffix}"] = arr[..., i]
            elif name == "position":
                for i, suffix in enumerate("XYZ"):
                    ch[f"position.{suffix}"] = arr[..., i]
            elif name in LIGHT_PASS_NAMES + DIRECT_INDIRECT_PASS_NAMES:
                for i, suffix in enumerate("RGB"):
                    ch[f"{name}.{suffix}"] = arr[..., i]
            elif name == "shadow_catcher":
                for i, suffix in enumerate("RGBA"):
                    ch[f"shadow_catcher.{suffix}"] = arr[..., i]
            elif name in ("ao", "shadow"):
                ch[f"{name}.Y"] = arr
            elif name == "material_id":
                ch["material_id.ID"] = arr.astype(np.uint32)
            elif name in ("environment", "albedo", "diffuse_color",
                          "glossy_color"):
                for i, suffix in enumerate("RGB"):
                    ch[f"{name}.{suffix}"] = arr[..., i]
        for group, arr in self.light_groups.items():
            for i, suffix in enumerate("RGB"):
                ch[f"lightgroup.{group}.{suffix}"] = arr[..., i]
        for aov_name, arr in self.extra_aovs.items():
            arr = np.asarray(arr)
            if arr.ndim == 2:
                ch[f"{aov_name}.Y"] = arr.astype("float32")
            else:
                for i in range(arr.shape[2]):
                    suffix = "RGBA"[i] if i < 4 else str(i)
                    ch[f"{aov_name}.{suffix}"] = arr[..., i].astype("float32")
        return ch

    def save_exr(self, path: Any, *, half: bool = False,
                 passes: Any = None, compression: str = "none",
                 metadata: Optional[Mapping[str, Any]] = None,
                 display_window: Any = None,
                 data_window_offset: Any = (0, 0)) -> str:
        """Write a real OpenEXR (float32, or half=True; compression
        "none"|"zips"|"zip"; typed metadata; crop windows)."""
        return write_exr(path, self.channels(passes), half=half,
                         compression=compression, metadata=metadata,
                         display_window=display_window,
                         data_window_offset=data_window_offset)

    def preview(self, name: str) -> np.ndarray:
        """Display-ready HxWx3 uint8 view of one pass (tonemapped)."""
        if isinstance(name, str) and name.startswith("lightgroup."):
            arr = self[name]
            rgb = 1.0 - np.exp(-np.maximum(arr.astype("float64"), 0))
            return np.rint(np.clip(rgb, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        key = _PASS_ALIASES.get(str(name).lower(), str(name).lower())
        arr = self[key]
        if key == "color":
            rgb = 1.0 - np.exp(-np.maximum(arr[..., :3].astype("float64"), 0))
            return np.rint(np.clip(rgb, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        if key in ("emission", "environment") + LIGHT_PASS_NAMES \
                + DIRECT_INDIRECT_PASS_NAMES:
            rgb = 1.0 - np.exp(-np.maximum(arr.astype("float64"), 0))
            return np.rint(np.clip(rgb, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        if key == "shadow_catcher":
            # shadow (black, alpha=darkness) over a light checkerboard so
            # transparent vs shadowed is visible at a glance
            yy, xx = np.mgrid[0:arr.shape[0], 0:arr.shape[1]]
            checker = np.where(((xx // 8 + yy // 8) % 2)[..., None] > 0,
                               0.85, 0.65)
            alpha = np.clip(arr[..., 3:4].astype("float64"), 0, 1)
            rgb = arr[..., :3].astype("float64") * alpha \
                + checker * (1 - alpha)
            return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        if key in ("albedo", "diffuse_color", "glossy_color"):
            return np.rint(np.clip(arr.astype("float64"), 0, 1) ** (1 / 2.2)
                           * 255).astype(np.uint8)
        if key in ("ao", "shadow"):  # 1 = open/lit (white), 0 = occluded
            grey = np.rint(np.clip(arr.astype("float64"), 0, 1) * 255)
            return np.repeat(grey.astype(np.uint8)[..., None], 3, -1)
        if key == "normal":
            return np.rint(np.clip(arr.astype("float64") * 0.5 + 0.5, 0, 1)
                           * 255).astype(np.uint8)
        if key == "depth":
            far = float(self.metadata.get("far", arr.max()))
            hit = arr < far
            near = float(arr[hit].min()) if hit.any() else 0.0
            farthest_hit = float(arr[hit].max()) if hit.any() else far
            # log-depth over the hit range: near = bright, sky = black
            ratio = np.log(np.maximum(arr, 1e-6) / max(near, 1e-6)) / \
                max(math.log(max(farthest_hit, near + 1e-6)
                             / max(near, 1e-6)), 1e-6)
            grey = np.where(hit, 1.0 - ratio, 0.0)
            grey = np.clip(grey, 0, 1)
            return np.repeat(np.rint(grey * 255).astype(np.uint8)[..., None], 3, -1)
        if key == "mist":  # near black -> far/sky white
            grey = np.rint(np.clip(arr.astype("float64"), 0, 1) * 255)
            return np.repeat(grey.astype(np.uint8)[..., None], 3, -1)
        if key == "uv":  # U red, V green (wrapped so tiling is visible)
            rgb = np.zeros(arr.shape[:2] + (3,), dtype="float64")
            rgb[..., 0] = np.mod(arr[..., 0], 1.0)
            rgb[..., 1] = np.mod(arr[..., 1], 1.0)
            rgb[..., 2] = 0.25 * ((np.floor(arr[..., 0])
                                   + np.floor(arr[..., 1])) % 2)
            return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        if key == "vector":  # flow colour: hue = direction, value = speed
            dx, dy = arr[..., 2].astype("float64"), arr[..., 3].astype("float64")
            if not (np.abs(dx).max() + np.abs(dy).max() > 0):
                dx, dy = arr[..., 0].astype("float64"), arr[..., 1].astype("float64")
            mag = np.hypot(dx, dy)
            scale = float(np.percentile(mag[mag > 0], 95)) if (mag > 0).any() else 1.0
            hue = (np.arctan2(dy, dx) / (2 * math.pi)) % 1.0
            val = np.clip(mag / max(scale, 1e-9), 0, 1)
            img = np.zeros(arr.shape[:2] + (3,), dtype=np.uint8)
            for i in range(6):  # vectorised HSV->RGB, s=0.85
                sel = (hue * 6).astype(int) % 6 == i
                if not sel.any():
                    continue
                f = hue * 6 - np.floor(hue * 6)
                p, q, t = val * 0.15, val * (1 - 0.85 * f), val * (1 - 0.85 * (1 - f))
                chans = [(val, t, p), (q, val, p), (p, val, t),
                         (p, q, val), (t, p, val), (val, p, q)][i]
                for c in range(3):
                    img[..., c][sel] = np.rint(
                        np.clip(chans[c][sel], 0, 1) * 255).astype(np.uint8)
            return img
        if key == "position":  # world XYZ normalised over hit bbox
            hit = np.linalg.norm(arr, axis=-1) > 0
            rgb = np.zeros(arr.shape, dtype="float64")
            if hit.any():
                lo, hi = arr[hit].min(0), arr[hit].max(0)
                rgb[hit] = (arr[hit] - lo) / np.maximum(hi - lo, 1e-9)
            return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        # object_id: stable distinct colour per id, sky black
        ids = arr.astype(np.int64)
        palette = np.zeros((int(ids.max()) + 1, 3), dtype=np.uint8)
        for i in range(1, len(palette)):
            hue = (i * 0.61803398875) % 1.0
            palette[i] = _hsv_uint8(hue, 0.72, 0.95)
        return palette[ids]

    def contact_sheet(self, path: Any, *, panel_width: int = 320) -> str:
        """Labelled PNG grid of every rendered pass (proof image)."""
        names = self.names()
        if not names:
            raise PassError("nothing rendered yet -- no passes to preview.")
        scale = max(1, round(panel_width / max(self.width, 1))) \
            if self.width < panel_width else 1
        panels = []
        for name in names:
            img = self.preview(name)
            if img.shape[1] > panel_width:  # nearest-neighbour downscale
                step = img.shape[1] / panel_width
                cols = (np.arange(panel_width) * step).astype(int)
                rows = (np.arange(max(1, round(img.shape[0] / step)))
                        * step).astype(int)
                img = img[np.ix_(rows, cols)]
            elif scale > 1:
                img = np.repeat(np.repeat(img, scale, 0), scale, 1)
            panels.append((name, img))
        pw = max(p.shape[1] for _, p in panels)
        ph = max(p.shape[0] for _, p in panels)
        label_h, gap = 14, 6
        cols_n = 3 if len(panels) > 2 else len(panels)
        rows_n = math.ceil(len(panels) / cols_n)
        sheet = np.full((rows_n * (ph + label_h + gap) + gap,
                         cols_n * (pw + gap) + gap, 3), 24, dtype=np.uint8)
        for i, (name, img) in enumerate(panels):
            y0 = gap + (i // cols_n) * (ph + label_h + gap)
            x0 = gap + (i % cols_n) * (pw + gap)
            _draw_label(sheet, name.upper().replace("_", " "), x0 + 2, y0 + 3)
            sheet[y0 + label_h:y0 + label_h + img.shape[0],
                  x0:x0 + img.shape[1]] = img
        _write_png(path, sheet)
        return str(path)

    def cryptomatte(self, **kw: Any):
        """CryptomatteResult for these passes (see cryptomatte.py):
        ``result.cryptomatte().matte('object_2')``."""
        try:
            from .cryptomatte import cryptomatte_from_passes
        except ImportError:  # imported as a top-level module
            from cryptomatte import cryptomatte_from_passes  # type: ignore
        return cryptomatte_from_passes(self, **kw)

    def save_previews(self, directory: Any) -> list[str]:
        """One PNG per pass into a directory. Returns the paths."""
        os.makedirs(directory, exist_ok=True)
        paths = []
        for name in self.names():
            p = os.path.join(str(directory), f"{name}.png")
            _write_png(p, self.preview(name))
            paths.append(p)
        return paths


def _hsv_uint8(h: float, s: float, v: float) -> tuple[int, int, int]:
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    rgb = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]
    return tuple(int(round(c * 255)) for c in rgb)  # type: ignore[return-value]


# 5x7 bitmap font, only the glyphs the contact-sheet labels need.
_FONT = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11100 10010 10001 10001 10001 10010 11100",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 11001 10101 10011 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 01010 00100 00100 00100 01010 10001",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    " ": "00000 00000 00000 00000 00000 00000 00000",
}


def _draw_label(img: np.ndarray, text: str, x0: int, y0: int) -> None:
    x = x0
    for char in text:
        glyph = _FONT.get(char, _FONT[" "]).split()
        for dy, row in enumerate(glyph):
            for dx, bit in enumerate(row):
                if bit == "1" and 0 <= y0 + dy < img.shape[0] \
                        and 0 <= x + dx < img.shape[1]:
                    img[y0 + dy, x + dx] = (235, 235, 235)
        x += 6


def _write_png(path: Any, rgb: np.ndarray) -> None:
    """Minimal stdlib PNG writer (RGB uint8)."""
    arr = np.ascontiguousarray(rgb.astype(np.uint8))
    h, w = arr.shape[:2]
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + \
            struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(png)


# --------------------------------------------------------------------------
# OpenEXR scanline IO (stdlib only, uncompressed)
# --------------------------------------------------------------------------

_EXR_MAGIC = 20000630
_PIXEL_UINT, _PIXEL_HALF, _PIXEL_FLOAT = 0, 1, 2


def _exr_attr(name: str, type_name: str, value: bytes) -> bytes:
    return name.encode() + b"\x00" + type_name.encode() + b"\x00" + \
        struct.pack("<i", len(value)) + value


# OpenEXR compression enum: 0 none, 2 zips (1 scanline/chunk),
# 3 zip (16 scanlines/chunk), 4 piz (32 scanlines/chunk; read-only,
# added wave18 so real external CC0 EXRs -- Poly Haven writes PIZ --
# load; the writer still emits none/zips/zip). 1 rle / dwa* are not
# read or written and the reader says so plainly instead of guessing.
_EXR_COMPRESSION_IDS = {"none": 0, "zips": 2, "zip": 3}
_EXR_CHUNK_LINES = {0: 1, 2: 1, 3: 16, 4: 32}


def _exr_zip_pack(raw: bytes) -> bytes:
    """OpenEXR ZIP payload transform: even/odd byte split, delta
    predictor (+128 bias), zlib. Stored raw when that is not smaller,
    exactly as ImfZipCompressor does."""
    if not raw:
        return raw
    split = raw[0::2] + raw[1::2]
    pred = bytearray(len(split))
    pred[0] = split[0]
    for i in range(1, len(split)):
        pred[i] = (split[i] - split[i - 1] + 128) & 0xFF
    packed = zlib.compress(bytes(pred), 6)
    return packed if len(packed) < len(raw) else raw


def _exr_zip_unpack(payload: bytes, raw_size: int) -> bytes:
    if len(payload) == raw_size:
        return payload  # stored raw (incompressible chunk)
    try:
        pred = zlib.decompress(payload)
    except zlib.error as exc:
        raise PassError("EXR zip chunk is corrupt (zlib failed).") from exc
    if len(pred) != raw_size:
        raise PassError(f"EXR zip chunk decompressed to {len(pred)} bytes, "
                        f"expected {raw_size}; file is corrupt.")
    split = bytearray(raw_size)
    if raw_size:
        split[0] = pred[0]
        for i in range(1, raw_size):
            split[i] = (pred[i] + split[i - 1] - 128) & 0xFF
    half = (raw_size + 1) // 2
    raw = bytearray(raw_size)
    raw[0::2] = split[:half]
    raw[1::2] = split[half:]
    return bytes(raw)

# --- PIZ decoding (wave18) -------------------------------------------------
# Format (OpenEXR PIZ, as written by e.g. Poly Haven CC0 HDRIs): per
# 32-scanline chunk, a bitmap of the 16-bit values present (range
# compression to a dense LUT), then a Huffman-coded stream of the
# Haar-wavelet-transformed LUT indices, channels concatenated in
# alphabetical order, 32-bit channels split into two interleaved
# 16-bit sub-channels. Implemented here from the format description
# with stdlib+numpy only; validated pixel-exact against ffmpeg's EXR
# decoder on the wave18 external asset (proof/wave18_a16ext_*.json).

def _piz_wdec(lv, hv, w14):
    """One Haar decode step on uint16 arrays -> (a, b) uint16 arrays."""
    if w14:
        ls = lv.astype(np.int32)
        ls = np.where(ls >= 32768, ls - 65536, ls)
        hs = hv.astype(np.int32)
        hs = np.where(hs >= 32768, hs - 65536, hs)
        ai = ls + (hs & 1) + (hs >> 1)
        return (ai & 0xFFFF).astype(np.uint16), \
            ((ai - hs) & 0xFFFF).astype(np.uint16)
    m = lv.astype(np.int32)
    d = hv.astype(np.int32)
    bb = (m - (d >> 1)) & 0xFFFF
    aa = (d + bb - 32768) & 0xFFFF
    return aa.astype(np.uint16), bb.astype(np.uint16)


def _piz_wav2_decode(arr, max_value):
    """In-place 2D Haar wavelet decode of a uint16 (ny, nx) array."""
    ny, nx = arr.shape
    w14 = max_value < (1 << 14)
    n = min(nx, ny)
    p = 1
    while p <= n:
        p <<= 1
    p >>= 1
    p2, p = p, p >> 1
    while p >= 1:
        ys = np.arange(0, ny - p2 + 1, p2)
        xs = np.arange(0, nx - p2 + 1, p2)
        if len(ys) and len(xs):
            a = arr[np.ix_(ys, xs)].copy()
            b = arr[np.ix_(ys, xs + p)].copy()
            c = arr[np.ix_(ys + p, xs)].copy()
            d = arr[np.ix_(ys + p, xs + p)].copy()
            i00, i10 = _piz_wdec(a, c, w14)
            i01, i11 = _piz_wdec(b, d, w14)
            arr[np.ix_(ys, xs)], arr[np.ix_(ys, xs + p)] = \
                _piz_wdec(i00, i01, w14)
            arr[np.ix_(ys + p, xs)], arr[np.ix_(ys + p, xs + p)] = \
                _piz_wdec(i10, i11, w14)
        if nx & p and len(ys):  # odd column
            xo = (len(xs) * p2) if len(xs) else 0
            if xo < nx:
                top, bot = _piz_wdec(arr[ys, xo].copy(),
                                     arr[ys + p, xo].copy(), w14)
                arr[ys, xo], arr[ys + p, xo] = top, bot
        if ny & p and len(xs):  # odd line
            yo = (len(ys) * p2) if len(ys) else 0
            if yo < ny:
                left, right = _piz_wdec(arr[yo, xs].copy(),
                                        arr[yo, xs + p].copy(), w14)
                arr[yo, xs], arr[yo, xs + p] = left, right
        p2, p = p, p >> 1


def _piz_huf_decode(data, n_expected):
    """Decode the PIZ Huffman stream -> uint16 array of n_expected.

    Header: im, iM, table length, bit count (4x uint32 LE) + reserved
    uint32; then the packed code-length table (6-bit lengths, zero
    runs coded 59..63); then MSB-first canonical Huffman codes, with
    symbol iM as the run-length pseudo-symbol (followed by an 8-bit
    repeat count of the previous symbol)."""
    if len(data) < 20:
        raise PassError("EXR piz chunk is truncated (Huffman header).")
    im, i_m, _tlen, n_bits = struct.unpack_from("<IIII", data, 0)
    if im > i_m or i_m > 65536:
        raise PassError("EXR piz chunk has an invalid Huffman table "
                        f"range {im}..{i_m}; file is corrupt.")
    pos = 20
    # Unpack code lengths.
    lengths = [0] * 65537
    acc = lc = 0

    def get_bits(nbits):
        nonlocal acc, lc, pos
        while lc < nbits:
            if pos >= len(data):
                raise PassError("EXR piz chunk is truncated "
                                "(Huffman table).")
            acc = (acc << 8) | data[pos]
            pos += 1
            lc += 8
        lc -= nbits
        return (acc >> lc) & ((1 << nbits) - 1)

    i = im
    while i <= i_m:
        code_len = get_bits(6)
        if code_len == 63:
            run = get_bits(8) + 6
            if i + run > i_m + 1:
                raise PassError("EXR piz Huffman table is too long.")
            i += run
        elif code_len >= 59:
            run = code_len - 59 + 2
            if i + run > i_m + 1:
                raise PassError("EXR piz Huffman table is too long.")
            i += run
        else:
            lengths[i] = code_len
            i += 1
    # Canonical codes: shorter codes (zero-padded right) sort above
    # longer ones; equal lengths increase with the symbol.
    counts = [0] * 59
    for ln in lengths[im:i_m + 1]:
        if ln > 58:
            raise PassError("EXR piz Huffman code length over 58.")
        counts[ln] += 1
    next_code = [0] * 59
    c = 0
    for ln in range(58, 0, -1):
        nc = (c + counts[ln]) >> 1
        next_code[ln] = c
        c = nc
    dec_bits = 14
    # Packed table entries: (code_length << 17) | symbol; 0 = long/invalid.
    tab = [0] * (1 << dec_bits)
    long_codes = {}  # prefix -> [(length, code, symbol)]
    for sym in range(im, i_m + 1):
        ln = lengths[sym]
        if not ln:
            continue
        code = next_code[ln]
        next_code[ln] += 1
        if code >> ln:
            raise PassError("EXR piz Huffman table entry is invalid.")
        if ln <= dec_bits:
            base = code << (dec_bits - ln)
            span = 1 << (dec_bits - ln)
            if any(tab[base:base + span]):
                raise PassError("EXR piz Huffman table overlaps.")
            tab[base:base + span] = [(ln << 17) | sym] * span
        else:
            prefix = code >> (ln - dec_bits)
            long_codes.setdefault(prefix, []).append((ln, code, sym))
    # The table reader flushed its partial byte, so the coded stream
    # starts at the next byte boundary (pos, with lc padding bits).
    stream = data[pos:]
    total_bytes = (n_bits + 7) // 8
    if total_bytes > len(stream):
        raise PassError("EXR piz chunk is truncated (Huffman data).")
    out = []
    append = out.append
    filled = 0
    acc = lc = byte_i = 0
    while filled < n_expected:
        while lc < dec_bits and byte_i < total_bytes:
            acc = (acc << 8) | stream[byte_i]
            byte_i += 1
            lc += 8
        if lc == 0:
            break
        peek = (acc << (dec_bits - lc)) & 0x3FFF if lc < dec_bits \
            else (acc >> (lc - dec_bits)) & 0x3FFF
        packed = tab[peek]
        if packed:
            ln = packed >> 17
            if ln > lc:
                raise PassError("EXR piz Huffman code is truncated.")
            lc -= ln
            acc &= (1 << lc) - 1
            sym = packed & 0x1FFFF
        elif peek in long_codes:
            sym = None
            for ln, code, cand in long_codes[peek]:
                while lc < ln and byte_i < total_bytes:
                    acc = (acc << 8) | stream[byte_i]
                    byte_i += 1
                    lc += 8
                if lc >= ln and \
                        ((acc >> (lc - ln)) & ((1 << ln) - 1)) == code:
                    lc -= ln
                    acc &= (1 << lc) - 1
                    sym = cand
                    break
            if sym is None:
                raise PassError("EXR piz Huffman code is invalid.")
        else:
            raise PassError("EXR piz Huffman code is invalid.")
        if sym == i_m:  # run-length pseudo-symbol
            while lc < 8 and byte_i < total_bytes:
                acc = (acc << 8) | stream[byte_i]
                byte_i += 1
                lc += 8
            if lc < 8:
                raise PassError("EXR piz run-length code is truncated.")
            lc -= 8
            run = (acc >> lc) & 0xFF
            acc &= (1 << lc) - 1
            if filled == 0 or filled + run > n_expected:
                raise PassError("EXR piz run-length overruns the chunk.")
            out.extend([out[-1]] * run)
            filled += run
        else:
            append(sym)
            filled += 1
    if filled != n_expected:
        raise PassError(f"EXR piz chunk decoded {filled} values, "
                        f"expected {n_expected}; file is corrupt.")
    return np.asarray(out, dtype=np.uint16)


def _exr_piz_unpack(payload, channels, width, rows):
    """PIZ chunk -> raw scanline bytes (row, channel, x order).

    ``channels`` is [(name, pixel_type)] alphabetical, sampling 1.
    A chunk stored raw (incompressible) is returned as-is."""
    sizes = [2 if pt in (_PIXEL_UINT, _PIXEL_FLOAT) else 1
             for _name, pt in channels]
    raw_size = rows * width * 2 * sum(sizes)
    if len(payload) == raw_size:
        return payload
    if len(payload) < 8:
        raise PassError("EXR piz chunk is truncated.")
    min_nz, max_nz = struct.unpack_from("<HH", payload, 0)
    if max_nz >= 8192:
        raise PassError("EXR piz chunk has an invalid bitmap size.")
    bitmap = bytearray(8192)
    pos = 4
    if min_nz <= max_nz:
        n = max_nz - min_nz + 1
        if pos + n > len(payload):
            raise PassError("EXR piz chunk is truncated (bitmap).")
        bitmap[min_nz:min_nz + n] = payload[pos:pos + n]
        pos += n
    if pos + 4 > len(payload):
        raise PassError("EXR piz chunk is truncated (length).")
    (length,) = struct.unpack_from("<i", payload, pos)
    pos += 4
    if length < 0 or pos + length > len(payload):
        raise PassError("EXR piz chunk has an invalid data length.")
    # Reverse LUT: dense index -> original 16-bit value (0 first).
    present = np.unpackbits(np.frombuffer(bytes(bitmap), np.uint8),
                            bitorder="little").astype(bool)
    present[0] = True  # zero is always in the LUT, never in the bitmap
    values = np.flatnonzero(present)
    lut = np.zeros(65536, dtype=np.uint16)
    lut[:len(values)] = values
    max_value = len(values) - 1
    total = rows * width * sum(sizes)
    tmp = _piz_huf_decode(payload[pos:pos + length], total)
    # Wavelet-decode each channel (sub-channel for 32-bit types),
    # then expand through the LUT, then interleave rows/channels.
    chan_arrays = []
    offset = 0
    for size in sizes:
        block = tmp[offset:offset + rows * width * size] \
            .reshape(rows, width * size).copy()
        offset += rows * width * size
        for j in range(size):
            sub = np.ascontiguousarray(block[:, j::size])
            _piz_wav2_decode(sub, max_value)
            block[:, j::size] = sub
        chan_arrays.append(lut[block])
    stacked = np.stack(chan_arrays, axis=1)  # rows, chans, width*size
    return stacked.astype("<u2").tobytes()


def _exr_metadata_attr(name: str, value: Any) -> tuple[str, str, bytes]:
    """Typed header attribute: str/int/float/(x,y) -> string/int/float/
    v2i/v2f, the types Blender writes for shot/camera metadata."""
    if isinstance(value, str):
        return name, "string", value.encode("utf-8")
    if isinstance(value, bool) or value is None:
        raise PassError(f"EXR metadata {name!r} must be str, int, float "
                        f"or an (x, y) pair, got {value!r}.")
    if isinstance(value, (int, np.integer)):
        return name, "int", struct.pack("<i", int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise PassError(f"EXR metadata {name!r} must be finite, "
                            f"got {value!r}.")
        return name, "float", struct.pack("<f", float(value))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
               for v in value):
            return name, "v2i", struct.pack("<ii", *(int(v) for v in value))
        if all(_finite_number(v) for v in value):
            return name, "v2f", struct.pack("<ff",
                                            *(float(v) for v in value))
    raise PassError(f"EXR metadata {name!r} must be str, int, float or "
                    f"an (x, y) pair, got {value!r}. Example: "
                    "metadata={'shot': '010', 'frame': 12, 'fps': 24.0}.")


def _exr_window(value: Any, label: str) -> tuple[int, int, int, int]:
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(not isinstance(v, (int, np.integer))
                   or isinstance(v, bool) for v in value)):
        raise PassError(f"{label} must be (xmin, ymin, xmax, ymax) whole "
                        f"numbers, got {value!r}.")
    xmin, ymin, xmax, ymax = (int(v) for v in value)
    if xmax < xmin or ymax < ymin:
        raise PassError(f"{label} {value!r} is empty (max < min).")
    return xmin, ymin, xmax, ymax


def write_exr(path: Any, channels: Mapping[str, Any], *,
              half: bool = False,
              metadata: Optional[Mapping[str, Any]] = None,
              compression: str = "none",
              display_window: Any = None,
              data_window_offset: Any = (0, 0)) -> str:
    """Write {channel_name: HxW array} as a real scanline OpenEXR.

    Float channels are stored float32 (or half with ``half=True``);
    integer arrays are stored uint32 (exact object ids). All channels
    must share one HxW shape. Values may exceed 1 (HDR) and be negative.
    ``metadata`` typed attributes go in the header (e.g. the
    cryptomatte manifest string, frame int, fps float); read them back
    via read_exr_header(). ``compression`` is "none" (default, back-
    compatible), "zips" (1 scanline/chunk) or "zip" (16/chunk, the
    Blender/Cycles default family). ``data_window_offset=(x, y)`` places
    the pixels inside a larger ``display_window=(xmin, ymin, xmax,
    ymax)`` (render border / crop); display defaults to the data window.
    """
    if not channels:
        raise PassError("write_exr needs at least one channel, e.g. "
                        "{'color.R': array, 'depth.Z': array}.")
    prepared: dict[str, tuple[int, np.ndarray]] = {}
    shape: Optional[tuple[int, int]] = None
    for name in sorted(channels):
        if not isinstance(name, str) or not name or "\x00" in name:
            raise PassError(f"EXR channel name must be a non-empty string, "
                            f"got {name!r}.")
        arr = np.asarray(channels[name])
        if arr.ndim != 2 or 0 in arr.shape:
            raise PassError(f"EXR channel {name!r} must be a non-empty HxW "
                            f"array, got shape {arr.shape}.")
        if shape is None:
            shape = arr.shape
        elif arr.shape != shape:
            raise PassError(f"EXR channel {name!r} is {arr.shape}, expected "
                            f"{shape} -- all channels must match.")
        if np.issubdtype(arr.dtype, np.integer):
            if int(arr.min()) < 0:
                raise PassError(f"EXR uint channel {name!r} has negative "
                                "values; object ids must be >= 0.")
            prepared[name] = (_PIXEL_UINT, arr.astype("<u4"))
        elif np.issubdtype(arr.dtype, np.floating):
            if half:
                prepared[name] = (_PIXEL_HALF, arr.astype("<f2"))
            else:
                prepared[name] = (_PIXEL_FLOAT, arr.astype("<f4"))
        else:
            raise PassError(f"EXR channel {name!r} dtype {arr.dtype} is not "
                            "numeric; use float or int arrays.")
    assert shape is not None
    height, width = shape
    comp_key = str(compression).strip().lower()
    if comp_key not in _EXR_COMPRESSION_IDS:
        raise PassError(f"EXR compression must be one of "
                        f"{EXR_COMPRESSIONS}, got {compression!r}. "
                        "Example: compression='zip'.")
    comp_id = _EXR_COMPRESSION_IDS[comp_key]
    if (not isinstance(data_window_offset, (list, tuple))
            or len(data_window_offset) != 2
            or any(not isinstance(v, (int, np.integer))
                   or isinstance(v, bool) for v in data_window_offset)):
        raise PassError(f"data_window_offset must be (x, y) whole numbers, "
                        f"got {data_window_offset!r}.")
    dx, dy = (int(v) for v in data_window_offset)
    data_window = (dx, dy, dx + width - 1, dy + height - 1)
    disp_window = (_exr_window(display_window, "display_window")
                   if display_window is not None else data_window)

    chlist = b""
    for name in sorted(prepared):
        chlist += name.encode() + b"\x00" + struct.pack(
            "<iB3xii", prepared[name][0], 0, 1, 1)
    chlist += b"\x00"
    attrs = [
        ("channels", "chlist", chlist),
        ("compression", "compression", bytes([comp_id])),
        ("dataWindow", "box2i", struct.pack("<iiii", *data_window)),
        ("displayWindow", "box2i", struct.pack("<iiii", *disp_window)),
        ("lineOrder", "lineOrder", b"\x00"),  # increasing y
        ("pixelAspectRatio", "float", struct.pack("<f", 1.0)),
        ("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0)),
        ("screenWindowWidth", "float", struct.pack("<f", 1.0)),
    ]
    reserved = {name for name, _, _ in attrs}
    for meta_name, meta_value in (metadata or {}).items():
        if not isinstance(meta_name, str) or not meta_name \
                or "\x00" in meta_name or meta_name in reserved:
            raise PassError(f"EXR metadata name {meta_name!r} is invalid or "
                            "reserved.")
        attrs.append(_exr_metadata_attr(meta_name, meta_value))
    header = struct.pack("<II", _EXR_MAGIC, 2)
    for attr_name, attr_type, attr_value in sorted(attrs):  # EXR: sorted
        header += _exr_attr(attr_name, attr_type, attr_value)
    header += b"\x00"

    # Chunks: y, byte size, then per scanline each channel's row in
    # alphabetical channel order (per the EXR spec). ZIP packs 16
    # scanlines per chunk, ZIPS/none one.
    lines = _EXR_CHUNK_LINES[comp_id]
    chunks = []
    for y0 in range(0, height, lines):
        raw = b"".join(
            np.ascontiguousarray(prepared[name][1][y]).tobytes()
            for y in range(y0, min(y0 + lines, height))
            for name in sorted(prepared))
        payload = _exr_zip_pack(raw) if comp_id else raw
        chunks.append(struct.pack("<ii", dy + y0, len(payload)) + payload)
    offset = len(header) + 8 * len(chunks)
    offsets = []
    for chunk in chunks:
        offsets.append(offset)
        offset += len(chunk)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(struct.pack(f"<{len(chunks)}Q", *offsets))
        for chunk in chunks:
            fh.write(chunk)
    return str(path)


def _parse_exr(data: bytes, decode: bool = True) \
        -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if len(data) < 8:
        raise PassError("not an EXR file (too short).")
    magic, version = struct.unpack_from("<II", data, 0)
    if magic != _EXR_MAGIC:
        raise PassError(f"not an EXR file (bad magic {magic}); expected an "
                        "OpenEXR written by save_exr()/write_exr().")
    if version & 0xFF != 2:
        raise PassError(f"unsupported EXR version {version & 0xFF}; only "
                        "version 2 scanline files are read.")
    pos = 8
    attrs: dict[str, tuple[str, bytes]] = {}
    try:
        while True:
            end = data.index(b"\x00", pos)
            name = data[pos:end].decode("utf-8", "replace")
            pos = end + 1
            if not name:
                break
            end = data.index(b"\x00", pos)
            type_name = data[pos:end].decode("utf-8", "replace")
            pos = end + 1
            size = struct.unpack_from("<i", data, pos)[0]
            pos += 4
            if size < 0 or pos + size > len(data):
                raise PassError("EXR file is truncated (header attribute).")
            attrs[name] = (type_name, data[pos:pos + size])
            pos += size
    except (ValueError, struct.error) as exc:
        if isinstance(exc, PassError):
            raise
        raise PassError("EXR header is corrupt or truncated.") from exc
    for required in ("channels", "compression", "dataWindow"):
        if required not in attrs:
            raise PassError(f"EXR header is missing {required!r}; file is "
                            "corrupt or not a scanline EXR.")
    compression = attrs["compression"][1][0]
    if compression not in _EXR_CHUNK_LINES:
        raise PassError(f"EXR compression type {compression} is not readable "
                        "by the stdlib reader (none/zips/zip/piz are; "
                        "rle/dwa are not). Re-export as ZIP or PIZ, "
                        "or install OpenEXR.")
    xmin, ymin, xmax, ymax = struct.unpack("<iiii", attrs["dataWindow"][1][:16])
    width, height = xmax - xmin + 1, ymax - ymin + 1
    if width < 1 or height < 1:
        raise PassError("EXR dataWindow is empty.")

    channels: list[tuple[str, int]] = []
    raw = attrs["channels"][1]
    p = 0
    try:
        while p < len(raw) and raw[p] != 0:
            end = raw.index(b"\x00", p)
            cname = raw[p:end].decode("utf-8", "replace")
            p = end + 1
            pixel_type = struct.unpack_from("<i", raw, p)[0]
            x_samp, y_samp = struct.unpack_from("<ii", raw, p + 8)
            p += 16  # pixel type, pLinear+reserved, xSampling, ySampling
            if compression == 4 and (x_samp, y_samp) != (1, 1):
                raise PassError(
                    f"EXR piz channel {cname!r} has sampling "
                    f"{x_samp}x{y_samp}; only 1x1 PIZ is readable.")
            if pixel_type not in (_PIXEL_UINT, _PIXEL_HALF, _PIXEL_FLOAT):
                raise PassError(f"EXR channel {cname!r} has unknown pixel "
                                f"type {pixel_type}.")
            channels.append((cname, pixel_type))
    except (ValueError, struct.error) as exc:
        if isinstance(exc, PassError):
            raise
        raise PassError("EXR channel list is corrupt or truncated.") from exc
    if not channels:
        raise PassError("EXR file declares no channels.")
    channels.sort(key=lambda c: c[0])

    def decode_meta(type_name: str, value: bytes) -> Any:
        try:
            if type_name == "string":
                return value.decode("utf-8", "replace")
            if type_name == "int" and len(value) == 4:
                return struct.unpack("<i", value)[0]
            if type_name == "float" and len(value) == 4:
                return struct.unpack("<f", value)[0]
            if type_name == "v2i" and len(value) == 8:
                return list(struct.unpack("<ii", value))
            if type_name == "v2f" and len(value) == 8:
                return list(struct.unpack("<ff", value))
            if type_name == "box2i" and len(value) == 16:
                return list(struct.unpack("<iiii", value))
        except struct.error:
            pass
        return None

    metadata = {}
    for name, (type_name, value) in attrs.items():
        if name in ("channels", "compression", "dataWindow",
                    "displayWindow", "lineOrder", "pixelAspectRatio",
                    "screenWindowCenter", "screenWindowWidth"):
            continue
        decoded = decode_meta(type_name, value)
        if decoded is not None:
            metadata[name] = decoded
    disp = attrs.get("displayWindow")
    display_window = (list(struct.unpack("<iiii", disp[1][:16]))
                      if disp and len(disp[1]) >= 16
                      else [xmin, ymin, xmax, ymax])
    header = {"width": width, "height": height, "compression": compression,
              "compression_name": {0: "none", 2: "zips", 3: "zip",
                                   4: "piz"}
              .get(compression, str(compression)),
              "channels": {name: {0: "uint", 1: "half", 2: "float"}[pt]
                           for name, pt in channels},
              "data_window": [xmin, ymin, xmax, ymax],
              "display_window": display_window,
              "metadata": metadata}
    if not decode:
        return header, {}
    lines_per_chunk = _EXR_CHUNK_LINES[compression]
    n_chunks = math.ceil(height / lines_per_chunk)
    if pos + 8 * n_chunks > len(data):
        raise PassError("EXR file is truncated (chunk offset table).")
    offsets = struct.unpack_from(f"<{n_chunks}Q", data, pos)
    out: dict[str, np.ndarray] = {}
    for cname, pixel_type in channels:
        dtype = {0: "<u4", 1: "<f2", 2: "<f4"}[pixel_type]
        out[cname] = np.empty((height, width), dtype=dtype)
    itemsize = {0: 4, 1: 2, 2: 4}
    row_bytes = width * sum(itemsize[pt] for _, pt in channels)
    for offset in offsets:
        if offset + 8 > len(data):
            raise PassError("EXR file is truncated (scanline chunk).")
        y, size = struct.unpack_from("<ii", data, offset)
        row = y - ymin
        if not 0 <= row < height:
            raise PassError(f"EXR scanline y={y} is outside the dataWindow.")
        chunk_rows = min(lines_per_chunk, height - row)
        cursor = offset + 8
        if size < 0 or cursor + size > len(data):
            raise PassError("EXR file is truncated (scanline data).")
        payload = data[cursor:cursor + size]
        if compression == 4:
            raw = _exr_piz_unpack(payload, channels, width, chunk_rows)
        elif compression:
            raw = _exr_zip_unpack(payload, row_bytes * chunk_rows)
        else:
            raw = payload
        if len(raw) != row_bytes * chunk_rows:
            raise PassError(f"EXR chunk at y={y} holds {len(raw)} bytes, "
                            f"expected {row_bytes * chunk_rows}; corrupt.")
        cursor = 0
        for r in range(row, row + chunk_rows):
            for cname, pixel_type in channels:
                nbytes = width * itemsize[pixel_type]
                out[cname][r] = np.frombuffer(
                    raw[cursor:cursor + nbytes],
                    dtype={0: "<u4", 1: "<f2", 2: "<f4"}[pixel_type])
                cursor += nbytes
    # Normalise dtypes for callers: float32 / uint32, native byte order.
    result = {name: (arr.astype(np.uint32) if arr.dtype == np.dtype("<u4")
                     else arr.astype(np.float32))
              for name, arr in out.items()}
    return header, result


def read_exr(path: Any) -> dict[str, np.ndarray]:
    """Read a none/zips/zip/piz EXR -> {channel: HxW float32/uint32}."""
    with open(path, "rb") as fh:
        return _parse_exr(fh.read())[1]


def read_exr_header(path: Any) -> dict[str, Any]:
    """Header only (no chunk decode -- cheap even for PIZ files)."""
    with open(path, "rb") as fh:
        return _parse_exr(fh.read(), decode=False)[0]


def save_exr(result: PassResult, path: Any, *, half: bool = False,
             compression: str = "none",
             metadata: Optional[Mapping[str, Any]] = None) -> str:
    return result.save_exr(path, half=half, compression=compression,
                           metadata=metadata)


def load_exr(path: Any) -> PassResult:
    """Rebuild a PassResult from an EXR written by save_exr()."""
    header, ch = read_exr_header(path), read_exr(path)
    h, w = header["height"], header["width"]

    def stack(prefix: str, suffixes: str) -> Optional[np.ndarray]:
        if all(f"{prefix}.{s}" in ch for s in suffixes):
            return np.stack([ch[f"{prefix}.{s}"] for s in suffixes], -1)
        return None

    known = ({f"color.{s}" for s in "RGBA"} | {"depth.Z", "object_id.ID"}
             | {f"normal.{s}" for s in "XYZ"}
             | {f"emission.{s}" for s in "RGB"}
             | {"mist.Y", "uv.U", "uv.V", "ao.Y", "shadow.Y",
                "material_id.ID"}
             | {f"vector.{s}" for s in "XYZW"}
             | {f"position.{s}" for s in "XYZ"}
             | {f"{n}.{s}" for n in LIGHT_PASS_NAMES
                + DIRECT_INDIRECT_PASS_NAMES for s in "RGB"}
             | {f"shadow_catcher.{s}" for s in "RGBA"}
             | {f"{n}.{s}" for n in ("environment", "albedo",
                                     "diffuse_color", "glossy_color")
                for s in "RGB"})
    extra: dict[str, np.ndarray] = {}
    light_groups: dict[str, np.ndarray] = {}
    for name, arr in ch.items():
        if name in known:
            continue
        if name.startswith("lightgroup."):
            prefix, _, suffix = name.rpartition(".")
            group = prefix.split(".", 1)[1]
            light_groups.setdefault(group, {})[suffix] = arr  # type: ignore[assignment]
            continue
        prefix, _, suffix = name.rpartition(".")
        if prefix and suffix == "Y":
            extra[prefix] = arr
        elif prefix:
            extra.setdefault(prefix, {})[suffix] = arr  # type: ignore[assignment]
    for prefix, parts in list(extra.items()):
        if isinstance(parts, dict):
            order = [s for s in "RGBA" if s in parts] or sorted(parts)
            extra[prefix] = np.stack([parts[s] for s in order], -1)
    for group, parts in list(light_groups.items()):
        if isinstance(parts, dict) and all(s in parts for s in "RGB"):
            light_groups[group] = np.stack([parts[s] for s in "RGB"], -1)
        else:
            del light_groups[group]
    depth = ch.get("depth.Z")
    return PassResult(
        color=stack("color", "RGBA"), depth=depth,
        normal=stack("normal", "XYZ"),
        object_id=(ch["object_id.ID"].astype(np.int32)
                   if "object_id.ID" in ch else None),
        emission=stack("emission", "RGB"),
        mist=ch.get("mist.Y"), uv=stack("uv", "UV"),
        vector=stack("vector", "XYZW"), position=stack("position", "XYZ"),
        diffuse=stack("diffuse", "RGB"), glossy=stack("glossy", "RGB"),
        transmission=stack("transmission", "RGB"),
        volume=stack("volume", "RGB"),
        ao=ch.get("ao.Y"), shadow=ch.get("shadow.Y"),
        environment=stack("environment", "RGB"),
        material_id=(ch["material_id.ID"].astype(np.int32)
                     if "material_id.ID" in ch else None),
        albedo=stack("albedo", "RGB"),
        diffuse_color=stack("diffuse_color", "RGB"),
        glossy_color=stack("glossy_color", "RGB"),
        diffuse_direct=stack("diffuse_direct", "RGB"),
        diffuse_indirect=stack("diffuse_indirect", "RGB"),
        glossy_direct=stack("glossy_direct", "RGB"),
        glossy_indirect=stack("glossy_indirect", "RGB"),
        transmission_direct=stack("transmission_direct", "RGB"),
        transmission_indirect=stack("transmission_indirect", "RGB"),
        volume_direct=stack("volume_direct", "RGB"),
        volume_indirect=stack("volume_indirect", "RGB"),
        shadow_catcher=stack("shadow_catcher", "RGBA"),
        width=w, height=h,
        light_groups=light_groups,
        extra_aovs=extra,
        metadata={"source_exr": str(path),
                  "far": float(depth.max()) if depth is not None else None,
                  "data_window": header["data_window"],
                  "display_window": header["display_window"],
                  "compression": header["compression_name"],
                  "exr_metadata": header["metadata"]})


# --------------------------------------------------------------------------
# Rasteriser over the real Ashen scene
# --------------------------------------------------------------------------

def _ambient_occlusion(position: np.ndarray, normal: np.ndarray,
                       hit: np.ndarray, *, radius: float,
                       strength: float) -> np.ndarray:
    """Screen-space AO from real position/normal buffers: 1 = open.

    Deterministic ring offsets in image space; a neighbour occludes
    when it sits above the surface plane (along the normal) within
    ``radius`` metres. Flat ground away from objects stays ~1, contact
    areas under/around objects darken. Sky = 1 (unoccluded).
    """
    h, w = hit.shape
    occ = np.zeros((h, w), dtype="float64")
    weight = 0.0
    offsets = []
    for ring, dist_px in enumerate((2, 4, 7, 11, 16, 24)):
        for k in range(8):
            ang = (k + 0.5 * (ring % 2)) * math.pi / 4
            offsets.append((int(round(dist_px * math.cos(ang))),
                            int(round(dist_px * math.sin(ang))),
                            1.0 / (1.0 + ring)))
    pos = position.astype("float64")
    nrm = normal.astype("float64")
    pad_pos = np.pad(pos, ((24, 24), (24, 24), (0, 0)))
    pad_hit = np.pad(hit, ((24, 24), (24, 24)))
    for dx, dy, wgt in offsets:
        if dx == 0 and dy == 0:
            continue
        nb_pos = pad_pos[24 + dy:24 + dy + h, 24 + dx:24 + dx + w]
        nb_hit = pad_hit[24 + dy:24 + dy + h, 24 + dx:24 + dx + w]
        delta = nb_pos - pos
        dist = np.linalg.norm(delta, axis=-1)
        above = np.sum(delta * nrm, axis=-1)
        valid = hit & nb_hit & (dist > 1e-6) & (dist < radius) \
            & (above > 0.02 * dist)
        falloff = np.clip(1.0 - dist / radius, 0.0, 1.0)
        occ += wgt * np.where(valid, (above / np.maximum(dist, 1e-9))
                              * falloff, 0.0)
        weight += wgt
    ao = 1.0 - strength * np.clip(occ / max(weight, 1e-9) * 2.2, 0.0, 1.0)
    return np.where(hit, np.clip(ao, 0.0, 1.0), 1.0).astype(np.float32)


def _scene_and_camera(source: Any) -> tuple[Any, Any]:
    if hasattr(source, "build") and hasattr(source, "_items"):
        return source.build()  # EasyScene
    try:
        scene, camera = source
    except (TypeError, ValueError):
        raise PassError("render_passes needs (scene, camera) from "
                        "make_scene()/EasyScene.build(), or an EasyScene. "
                        "Example: render_passes(make_scene([...]), "
                        "width=640, height=360).") from None
    if not hasattr(scene, "objects"):
        raise PassError("scene has no .objects list -- pass the real Ashen "
                        "Scene from make_scene(), not a dict/list spec.")
    return scene, camera


def _camera_matrices(camera: Any, aspect: float):
    eye = np.asarray(camera.eye, dtype="float64")
    target = np.asarray(camera.target, dtype="float64")
    if eye.shape != (3,) or target.shape != (3,) \
            or not np.isfinite(eye).all() or not np.isfinite(target).all():
        raise PassError("camera eye/target must be three finite numbers.")
    if np.linalg.norm(target - eye) < 1e-9:
        raise PassError("camera eye and target are the same point. Fix: move "
                        "the eye, e.g. eye=(4, -7, 3), target=(0, 0, 0.7).")
    if hasattr(camera, "matrix"):
        mvp = np.asarray(camera.matrix(aspect), dtype="float64")
    else:  # duck-typed camera: same convention as Ashen Core
        ahead = (target - eye) / np.linalg.norm(target - eye)
        up = np.array([0, 1, 0.0]) if abs(ahead[2]) > 0.999 \
            else np.array([0, 0, 1.0])
        right = np.cross(ahead, up)
        right /= np.linalg.norm(right)
        axes = np.array([right, np.cross(right, ahead), -ahead])
        view = np.eye(4)
        view[:3, :3], view[:3, 3] = axes, -axes @ eye
        focal = 1.0 / math.tan(math.radians(float(camera.fov)) / 2)
        near, far = float(camera.near), float(camera.far)
        proj = np.array([[focal / aspect, 0, 0, 0], [0, focal, 0, 0],
                         [0, 0, -(far + near) / (far - near),
                          -2 * far * near / (far - near)], [0, 0, -1, 0]])
        mvp = proj @ view
    # camera-space axes (rows of the view rotation) for normal_space="camera"
    ahead = (target - eye) / np.linalg.norm(target - eye)
    up = np.array([0, 1, 0.0]) if abs(ahead[2]) > 0.999 else np.array([0, 0, 1.0])
    right = np.cross(ahead, up)
    right /= np.linalg.norm(right)
    cam_axes = np.array([right, np.cross(right, ahead), -ahead])
    return eye, mvp, cam_axes


_CLIP_PLANES = (  # (axis, sign): keep sign*coord + w >= 0
    (0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0),
)


def _clip_polygon(verts: list[np.ndarray]) -> list[np.ndarray]:
    """Sutherland-Hodgman in clip space; verts carry all attributes."""
    poly = verts
    for axis, sign in _CLIP_PLANES:
        if not poly:
            break
        out: list[np.ndarray] = []
        for i, cur in enumerate(poly):
            prev = poly[i - 1]
            d_cur = sign * cur[axis] + cur[3]
            d_prev = sign * prev[axis] + prev[3]
            if d_cur >= 0:
                if d_prev < 0:
                    out.append(prev + (cur - prev) * (d_prev / (d_prev - d_cur)))
                out.append(cur)
            elif d_prev >= 0:
                out.append(prev + (cur - prev) * (d_prev / (d_prev - d_cur)))
        poly = out
    return poly


def _material_albedo(material: Any) -> np.ndarray:
    if hasattr(material, "linear_rgb"):
        return np.asarray(material.linear_rgb(), dtype="float64")
    color = getattr(material, "color", "#b8b2a7")
    if isinstance(color, str):
        return np.array(_hex_linear(color), dtype="float64")
    vals = np.asarray(color, dtype="float64")
    if vals.shape != (3,):
        raise PassError(f"material color must be '#rrggbb' or (r, g, b), "
                        f"got {color!r}.")
    return vals


def _material_emission(material: Any) -> Optional[np.ndarray]:
    for attr in ("emission", "emissive", "emission_color"):
        if hasattr(material, attr):
            rgb = _emission_rgb(getattr(material, attr))
            strength = getattr(material, "emission_strength",
                               getattr(material, "emissive_strength", 1.0))
            if _finite_number(strength):
                rgb = rgb * float(strength)
            return rgb
    return None


# --------------------------------------------------------------------------
# Light linking / light groups / ray visibility (depth wave)
# --------------------------------------------------------------------------

RAY_VISIBILITY_KINDS = ("camera", "diffuse", "glossy", "transmission",
                        "scatter", "shadow")
_RAY_VIS_ALIASES = {"primary": "camera", "specular": "glossy",
                    "dielectric": "transmission", "volume": "scatter"}


def _ray_visibility_dict(spec: Any, what: str) -> dict:
    """One object's ray visibility -> {kind: bool} for all six kinds."""
    out = {k: True for k in RAY_VISIBILITY_KINDS}
    if spec is None:
        return out
    if hasattr(spec, "to_dict") and not isinstance(spec, Mapping):
        spec = spec.to_dict()          # pathtrace.RayVisibility
    if not isinstance(spec, Mapping):
        # duck-typed object with kind attributes
        spec = {k: getattr(spec, k) for k in RAY_VISIBILITY_KINDS
                if hasattr(spec, k)}
        if not spec:
            raise PassError(f"{what} ray_visibility must be a dict like "
                            f"{{'camera': False}}, got {spec!r}.")
    for key, value in spec.items():
        kind = _RAY_VIS_ALIASES.get(str(key).strip().lower(),
                                     str(key).strip().lower())
        if kind not in RAY_VISIBILITY_KINDS:
            raise PassError(f"{what} ray_visibility kind {key!r} unknown. "
                            f"Valid: {RAY_VISIBILITY_KINDS} (aliases "
                            f"{sorted(_RAY_VIS_ALIASES)}).")
        if not isinstance(value, bool):
            raise PassError(f"{what} ray_visibility[{key!r}] must be True "
                            f"or False, got {value!r}.")
        if kind in spec and str(key).strip().lower() != kind:
            raise PassError(f"{what} ray_visibility gives both {kind!r} "
                            f"and its alias {key!r}; give one.")
        out[kind] = value
    return out


def _as_linked_rig(linked_rig: Any):
    """LinkedRig | LightRig | LinkedRig dict -> LinkedRig (or None)."""
    if linked_rig is None:
        return None
    if hasattr(linked_rig, "affects") and hasattr(linked_rig, "group_of"):
        return linked_rig
    try:
        from .light_linking import LinkedRig
    except ImportError:  # imported as a top-level module
        from light_linking import LinkedRig  # type: ignore
    if isinstance(linked_rig, Mapping):
        return LinkedRig.from_dict(linked_rig)
    if hasattr(linked_rig, "enabled_lights"):   # plain LightRig
        return LinkedRig(linked_rig)
    raise PassError("linked_rig must be a light_linking.LinkedRig, a "
                    "lights.LightRig, or a LinkedRig dict. Example: "
                    "linked_rig=LinkedRig(light_rig('three_point')).")


def _light_spec(light: Any, group: str) -> dict:
    """One rig light -> flat shading spec (lights.py falloff maths)."""
    kind = str(getattr(light, "kind", "sun")).lower()
    kind = {"directional": "sun", "bulb": "point", "spotlight": "spot",
            "softbox": "area", "rect": "area"}.get(kind, kind)
    if kind not in ("sun", "point", "spot", "area"):
        raise PassError(f"linked_rig light {light.name!r} kind {kind!r} "
                        f"cannot shade passes; use sun/point/spot/area.")
    spec = {"name": light.name, "group": group, "kind": kind,
            "rgb": np.asarray(light.rgb, dtype="float64"),
            "power": float(light.power)}
    if kind == "sun":
        spec["direction"] = np.asarray(light.direction, dtype="float64")
    else:
        spec["position"] = np.asarray(light.position, dtype="float64")
        spec["range"] = getattr(light, "range", None)
    if kind in ("point", "spot"):
        spec["radius"] = float(getattr(light, "radius", 0.1))
        spec["decay"] = float(getattr(light, "decay", 2.0))
    if kind in ("spot", "area"):
        spec["direction"] = np.asarray(light.direction, dtype="float64")
    if kind == "spot":
        cone = math.radians(float(light.cone_deg) / 2.0)
        spec["cos_outer"] = math.cos(cone)
        spec["cos_inner"] = math.cos(cone * (1.0 - float(light.blend)))
    return spec


def _light_vectors(spec: dict, frag_world: np.ndarray):
    """(L unit to-light, atten_rgb pre-NdotL, max shadow distance).

    Mirrors lights.py irradiance_at() without the NdotL factor, so
    diffuse = atten_rgb * NdotL * albedo matches it exactly.
    """
    if spec["kind"] == "sun":
        shape = frag_world.shape[:2]
        direction = np.broadcast_to(spec["direction"], shape + (3,))
        return direction, np.broadcast_to(
            spec["power"] * spec["rgb"], shape + (3,)), \
            np.full(shape, np.inf)
    delta = spec["position"] - frag_world
    dist = np.linalg.norm(delta, axis=-1)
    direction = delta / np.maximum(dist, 1e-12)[..., None]
    if spec["kind"] == "area":
        cos_emit = np.maximum(
            np.sum(-direction * spec["direction"], axis=-1), 0.0)
        amount = spec["power"] * cos_emit / \
            (math.pi * np.maximum(dist, 0.05) ** 2)
    else:
        d_eff = np.sqrt(dist ** 2 + spec["radius"] ** 2)
        amount = spec["power"] / np.maximum(d_eff, 1e-6) ** spec["decay"]
        if spec["kind"] == "spot":
            cosang = np.sum(-direction * spec["direction"], axis=-1)
            t = np.clip((cosang - spec["cos_outer"]) /
                        max(spec["cos_inner"] - spec["cos_outer"], 1e-12),
                        0.0, 1.0)
            amount = amount * t * t * (3.0 - 2.0 * t)
    if spec.get("range") is not None:
        amount = amount * np.maximum(
            0.0, 1.0 - (dist / float(spec["range"])) ** 4) ** 2
    return direction, amount[..., None] * spec["rgb"], dist


def _prepare_occluders(tris: Optional[np.ndarray]):
    """Occluder triangles -> BVH (median split, leaf <= 16) for shadow
    rays. Without it every fragment tests every triangle: a 160x90
    three-light render took ~20 s; with it, well under a second."""
    if tris is None or len(tris) == 0:
        return None
    centroids = tris.mean(axis=1)
    order = np.arange(len(tris))
    nodes = []  # (min, max, left, right, start, count); left<0 = leaf

    def build(idx):
        node_id = len(nodes)
        nodes.append(None)
        lo = tris[idx].reshape(-1, 3).min(axis=0)
        hi = tris[idx].reshape(-1, 3).max(axis=0)
        if len(idx) <= 16:
            start_at = len(order_out)
            order_out.extend(idx.tolist())
            nodes[node_id] = (lo, hi, -1, -1, start_at, len(idx))
            return node_id
        axis = int(np.argmax(hi - lo))
        mid = len(idx) // 2
        part = np.argpartition(centroids[idx, axis], mid)
        left = build(idx[part[:mid]])
        right = build(idx[part[mid:]])
        nodes[node_id] = (lo, hi, left, right, 0, 0)
        return node_id

    order_out: list = []
    build(order)
    tris = tris[np.asarray(order_out)]
    return {"v0": tris[:, 0], "e1": tris[:, 1] - tris[:, 0],
            "e2": tris[:, 2] - tris[:, 0], "nodes": nodes}


def _shadow_visible(origins: np.ndarray, directions: np.ndarray,
                    max_t: np.ndarray, occluders) -> np.ndarray:
    """Any-hit shadow rays vs BVH occluders (double-sided triangles).

    origins/directions/max_t: (N,3)/(N,3)/(N,). Returns (N,) bool,
    True = lit.
    """
    n = len(origins)
    if occluders is None or n == 0:
        return np.ones(n, dtype=bool)
    nodes = occluders["nodes"]
    v0_all, e1_all, e2_all = occluders["v0"], occluders["e1"], \
        occluders["e2"]
    lit = np.ones(n, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_dir = 1.0 / directions
    stack = [(0, np.arange(n))]
    while stack:
        node_id, idx = stack.pop()
        if len(idx) == 0:
            continue
        lo, hi, left, right, start_at, count = nodes[node_id]
        # ray vs node AABB (slab test, vectorised over fragments)
        t_lo = (lo - origins[idx]) * inv_dir[idx]
        t_hi = (hi - origins[idx]) * inv_dir[idx]
        t_min = np.maximum(np.minimum(t_lo, t_hi).max(axis=1), 1e-3)
        t_max = np.minimum(np.maximum(t_lo, t_hi).min(axis=1),
                           max_t[idx] - 1e-3)
        idx = idx[t_min < t_max]
        if len(idx) == 0:
            continue
        if left >= 0:
            stack.append((left, idx))
            stack.append((right, idx))
            continue
        sl = slice(start_at, start_at + count)
        v0, e1, e2 = v0_all[sl], e1_all[sl], e2_all[sl]
        for chunk_start in range(0, len(idx), 256):
            frag = idx[chunk_start:chunk_start + 256]
            o = origins[frag, None, :]
            d = directions[frag, None, :]
            # Moller-Trumbore with explicit components (np.cross /
            # einsum call overhead dominated at these batch sizes)
            px = d[..., 1] * e2[None, :, 2] - d[..., 2] * e2[None, :, 1]
            py = d[..., 2] * e2[None, :, 0] - d[..., 0] * e2[None, :, 2]
            pz = d[..., 0] * e2[None, :, 1] - d[..., 1] * e2[None, :, 0]
            det = e1[None, :, 0] * px + e1[None, :, 1] * py \
                + e1[None, :, 2] * pz
            ok = np.abs(det) > 1e-12
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            tx = o[..., 0] - v0[None, :, 0]
            ty = o[..., 1] - v0[None, :, 1]
            tz = o[..., 2] - v0[None, :, 2]
            u = (tx * px + ty * py + tz * pz) * inv
            qx = ty * e1[None, :, 2] - tz * e1[None, :, 1]
            qy = tz * e1[None, :, 0] - tx * e1[None, :, 2]
            qz = tx * e1[None, :, 1] - ty * e1[None, :, 0]
            v = (d[..., 0] * qx + d[..., 1] * qy + d[..., 2] * qz) * inv
            t = (e2[None, :, 0] * qx + e2[None, :, 1] * qy
                 + e2[None, :, 2] * qz) * inv
            hit = ok & (u >= -1e-9) & (v >= -1e-9) \
                & (u + v <= 1.0 + 1e-9) & (t > 1e-3) \
                & (t < max_t[frag, None] - 1e-3)
            lit[frag[hit.any(axis=1)]] = False
    return lit


def render_passes(source: Any, *, width: int = 640, height: int = 360,
                  passes: Any = None, emission: Any = None,
                  object_ids: Any = None, names: Optional[Sequence[str]] = None,
                  normal_space: str = "world", background: bool = True,
                  extra_aovs: Optional[Mapping[str, Any]] = None,
                  mist_start: float = 5.0, mist_end: float = 30.0,
                  previous_source: Any = None, next_source: Any = None,
                  velocities: Any = None, transmission: Any = None,
                  include_objects: Any = None, exclude_objects: Any = None,
                  holdout_objects: Any = None, linked_rig: Any = None,
                  ray_visibility: Any = None,
                  shadows: bool = True,
                  material_ids: Any = None, material_labels: Any = None,
                  aov_values: Optional[Mapping[str, Any]] = None,
                  ao_radius: float = 0.6,
                  ao_strength: float = 1.0,
                  shadow_catcher: Any = None,
                  shadow_catcher_strength: float = 1.0,
                  shadow_catcher_color: Any = (0.0, 0.0, 0.0)) -> PassResult:
    """Render passes from a real Ashen scene (default: the original five).

    ``source`` is ``(scene, camera)`` from ``make_scene()`` or an
    ``EasyScene``. Object index 0 is the first scene object (the ground
    when built by ``make_scene``); object_id values are index+1 unless
    ``object_ids`` (list, or {index_or_name: id}) overrides them.
    ``names`` labels objects for emission/object_ids lookups and reports.
    ``passes="all"`` adds mist/uv/vector/position + the light four
    (diffuse/glossy/transmission/volume; see module docstring for the
    exact reconstruction formula); ``transmission={index_or_name: 0..1}``
    sets the dielectric lobe share per object;
    ``include_objects`` / ``exclude_objects`` / ``holdout_objects`` take
    indices or names and are how view layers select their objects.
    ``linked_rig`` (light_linking.LinkedRig / lights.LightRig / dict)
    shades with the rig instead of the stock sun: light linking filters
    receivers by object name, shadow linking + ``ray_visibility``
    filter shadow-ray occluders (``shadows=False`` = no occlusion),
    and raw light-group passes land in ``result.light_groups``.
    ``ray_visibility={index_or_name: {"camera": False, ...}}``.
    ``passes="cycles"`` adds ao/shadow/environment/material_id/albedo/
    diffuse_color/glossy_color (``passes="full"`` = all 20; "all" stays
    the historical 13). ``material_ids``/``material_labels`` (dict or
    list, duplicates = shared material) override the signature-derived
    material pass; labels also feed cryptomatte kind="material" with no
    extra argument. ``aov_values={"heat": {"sphere": 0.9}, "tint":
    {"sphere": (1, 0, 0)}}`` renders per-object value/colour AOVs
    through the rasteriser (correct occlusion; sky/missing/holdout =
    0 or the spec's ``default``). ``ao_radius`` metres / ``ao_strength``
    tune the AO pass. The shadow pass is exact sun shadow rays (CPU:
    hits x triangles), so prefer <=640x360 for it.
    ``shadow_catcher="ground"`` (name/index, or a list of them; True =
    auto ground/floor object, else object 0) adds the shadow-catcher
    RGBA pass described in the module docstring -- naming a catcher
    implies the pass, and ``passes=["shadow_catcher"]`` alone uses the
    auto target. ``passes="direct_indirect"`` adds the eight
    direct/indirect split passes.
    """
    width, height = _check_size(width, height)
    wanted = _resolve_passes(passes)
    if shadow_catcher is not None and "shadow_catcher" not in wanted:
        wanted = tuple(n for n in KNOWN_PASS_NAMES
                       if n in wanted or n == "shadow_catcher")
    if not _finite_number(shadow_catcher_strength) \
            or not 0.0 <= float(shadow_catcher_strength) <= 1.0:
        raise PassError("shadow_catcher_strength must be a number in "
                        f"[0, 1], got {shadow_catcher_strength!r}. "
                        "Example: shadow_catcher_strength=0.85.")
    _catcher_rgb = np.asarray(shadow_catcher_color, dtype="float64")
    if _catcher_rgb.shape != (3,) or not np.isfinite(_catcher_rgb).all() \
            or (_catcher_rgb < 0).any():
        raise PassError("shadow_catcher_color must be 3 non-negative "
                        f"numbers (linear RGB), got {shadow_catcher_color!r}. "
                        "Example: shadow_catcher_color=(0, 0, 0).")
    if normal_space not in ("world", "camera"):
        raise PassError(f"normal_space must be 'world' or 'camera', got "
                        f"{normal_space!r}.")
    scene, camera = _scene_and_camera(source)
    objects = list(scene.objects)
    n_obj = len(objects)

    if names is not None:
        names = [str(n) for n in names]
        if len(names) != n_obj:
            raise PassError(f"names has {len(names)} entries but the scene "
                            f"has {n_obj} objects (ground included). Fix: one "
                            "name per scene object, in order.")
        if len(set(names)) != len(names):
            raise PassError("names must be unique so emission/object_ids "
                            "lookups are unambiguous.")
    else:
        names = [f"object_{i}" for i in range(n_obj)]
    name_to_index = {n: i for i, n in enumerate(names)}

    def resolve_key(key: Any, what: str) -> int:
        if isinstance(key, str) and key in name_to_index:
            return name_to_index[key]
        if isinstance(key, int) and not isinstance(key, bool) \
                and 0 <= key < n_obj:
            return key
        raise PassError(f"{what} key {key!r} matches no object. Valid keys: "
                        f"indices 0..{n_obj - 1} (0 = first scene object, "
                        f"usually the ground) or names {names}.")

    def resolve_set(value: Any, what: str) -> Optional[set]:
        if value is None:
            return None
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            value = [value]
        return {resolve_key(k, what) for k in value}

    include = resolve_set(include_objects, "include_objects")
    exclude = resolve_set(exclude_objects, "exclude_objects") or set()
    holdout = resolve_set(holdout_objects, "holdout_objects") or set()
    if include is not None and not include:
        raise PassError("include_objects is empty -- a view layer needs at "
                        "least one object. Fix: name the objects to render.")
    if include is not None and include & exclude:
        raise PassError(f"objects {sorted(include & exclude)} are both "
                        "included and excluded; pick one.")
    if holdout & exclude:
        raise PassError(f"holdout objects {sorted(holdout & exclude)} are "
                        "also excluded; holdout must render to occlude.")
    if include is not None and holdout - include:
        raise PassError(f"holdout objects {sorted(holdout - include)} are "
                        "not in include_objects; add them to the layer.")
    rendered = (set(range(n_obj)) if include is None else set(include)) - exclude
    catcher_indices: list[int] = []
    if "shadow_catcher" in wanted:
        spec_c = shadow_catcher
        if spec_c is None or spec_c is True:
            auto = [i for i, n in enumerate(names)
                    if any(k in n.lower()
                           for k in ("ground", "floor", "catcher"))]
            if auto:
                catcher_indices = auto[:1]
            elif getattr(source, "_shadow_catcher_ground", False) or \
                    getattr(scene, "shadow_catcher_ground", False):
                catcher_indices = [0]
            elif names == [f"object_{i}" for i in range(n_obj)] and n_obj:
                catcher_indices = [0]  # make_scene ground is object 0
            else:
                raise PassError(
                    "shadow_catcher pass needs a target object: pass "
                    f"shadow_catcher='ground' (one of {names}) or an "
                    "index/list of indices.")
        elif isinstance(spec_c, (list, tuple, set)):
            catcher_indices = sorted({resolve_key(k, "shadow_catcher")
                                      for k in spec_c})
            if not catcher_indices:
                raise PassError("shadow_catcher list is empty; name at "
                                f"least one catcher object from {names}.")
        else:
            catcher_indices = [resolve_key(spec_c, "shadow_catcher")]
        bad = [names[i] for i in catcher_indices if i not in rendered]
        if bad:
            raise PassError(f"shadow catcher object(s) {bad} are not "
                            "rendered (excluded/holdout layer?); a catcher "
                            "must be in the rendered set to receive shadows.")

    # -- ray visibility: explicit param wins over object/material attr --
    ray_vis = []
    for i, inst in enumerate(objects):
        spec = getattr(inst, "ray_visibility", None)
        if spec is None:
            spec = getattr(inst.material, "ray_visibility", None)
        ray_vis.append(_ray_visibility_dict(spec, f"object {names[i]!r}"))
    if ray_visibility is not None:
        if isinstance(ray_visibility, Mapping):
            rv_items = [(resolve_key(k, "ray_visibility"), v)
                        for k, v in ray_visibility.items()]
        elif isinstance(ray_visibility, (list, tuple)):
            if len(ray_visibility) != n_obj:
                raise PassError(f"ray_visibility list has "
                                f"{len(ray_visibility)} entries, scene has "
                                f"{n_obj} objects. Fix: use a dict "
                                f"{{index_or_name: {{...}}}} for sparse values.")
            rv_items = [(i, v) for i, v in enumerate(ray_visibility)
                        if v is not None]
        else:
            raise PassError("ray_visibility must be a dict "
                            "{index_or_name: {'camera': False}} or a list "
                            "aligned with the scene objects.")
        for index, spec in rv_items:
            ray_vis[index] = _ray_visibility_dict(
                spec, f"object {names[index]!r}")

    # -- linked rig: per-object light specs + group table ---------------
    rig = _as_linked_rig(linked_rig)
    # Stock-sun shading gains shadow rays only when camera/shadow
    # visibility is in play (bounce-ray flags alone change nothing in a
    # direct-light rasteriser); otherwise legacy is byte-identical.
    use_rig_shading = rig is not None or any(
        not v["camera"] or not v["shadow"] for v in ray_vis)
    group_relight: dict = {}
    lights_by_object: list = [[] for _ in range(n_obj)]
    if rig is not None:
        for grp in rig.groups():
            group_relight[grp.name] = {"intensity": grp.intensity,
                                       "tint": list(grp.tint)}
        for light in rig.lights:
            if not light.enabled:
                continue
            group = rig.group_of(light.name) or "ungrouped"
            spec = _light_spec(light, group)
            for i in range(n_obj):
                if rig.affects(light.name, names[i]):
                    lights_by_object[i].append(spec)
    elif use_rig_shading:
        # one pseudo-light from the scene sun (filled in below, once the
        # scene sun is read); group "environment" keeps sums exact.
        pass

    if not _finite_number(mist_start) or not _finite_number(mist_end) \
            or float(mist_start) < 0 or float(mist_end) <= float(mist_start):
        raise PassError(f"mist needs 0 <= mist_start < mist_end (metres), "
                        f"got start={mist_start!r} end={mist_end!r}. "
                        "Example: mist_start=5, mist_end=30.")
    mist_start, mist_end = float(mist_start), float(mist_end)

    if velocities is not None and (previous_source is not None
                                   or next_source is not None):
        raise PassError("give velocities OR previous/next_source for the "
                        "vector pass, not both (they would disagree).")
    velocity_of: dict[int, np.ndarray] = {}
    if velocities is not None:
        items_v = velocities.items() if isinstance(velocities, Mapping) \
            else enumerate(velocities)
        for key, spec in items_v:
            if spec is None:
                continue
            vec = np.asarray(spec, dtype="float64")
            if vec.shape != (3,) or not np.isfinite(vec).all():
                raise PassError(f"velocity for {key!r} must be a finite "
                                f"(dx, dy, dz) per frame, got {spec!r}.")
            velocity_of[resolve_key(key, "velocities")] = vec

    def frame_worlds(frame_source: Any, label: str):
        """(per-object world verts, mvp) for a prev/next frame, or None."""
        if frame_source is None:
            return None
        f_scene, f_camera = _scene_and_camera(frame_source)
        f_objects = list(f_scene.objects)
        if len(f_objects) != n_obj:
            raise PassError(f"{label} has {len(f_objects)} objects, scene "
                            f"has {n_obj}; vector pass needs the same "
                            "objects in the same order.")
        worlds = []
        for i, (cur, other) in enumerate(zip(objects, f_objects)):
            pos = np.asarray(other.mesh.positions, dtype="float64")
            if pos.shape != np.asarray(cur.mesh.positions).shape:
                raise PassError(f"{label} object {i} ({names[i]}) has "
                                f"{len(pos)} verts, current has "
                                f"{len(cur.mesh.positions)}; vector pass "
                                "needs matching topology.")
            worlds.append(pos @ np.asarray(other.transform,
                                           dtype="float64").T
                          + np.asarray(other.position, dtype="float64"))
        return worlds, _camera_matrices(f_camera, width / height)[1]

    prev_frame = frame_worlds(previous_source, "previous_source")
    next_frame = frame_worlds(next_source, "next_source")

    ids = list(range(1, n_obj + 1))
    if object_ids is not None:
        if isinstance(object_ids, Mapping):
            for key, value in object_ids.items():
                ids[resolve_key(key, "object_ids")] = value
        else:
            ids = list(object_ids)
            if len(ids) != n_obj:
                raise PassError(f"object_ids list has {len(ids)} entries, "
                                f"scene has {n_obj} objects.")
        for value in ids:
            if not isinstance(value, int) or isinstance(value, bool) \
                    or not 1 <= value <= 2**31 - 1:
                raise PassError(f"object ids must be whole numbers >= 1 "
                                f"(0 means background), got {value!r}.")
        if len(set(ids)) != len(ids):
            raise PassError(f"object ids must be unique, got {ids}.")

    emissions = [np.zeros(3) for _ in range(n_obj)]
    for i, inst in enumerate(objects):
        found = _material_emission(inst.material)
        if found is not None:
            emissions[i] = found
    if emission is not None:
        if isinstance(emission, Mapping):
            items = [(resolve_key(k, "emission"), v) for k, v in emission.items()]
        elif isinstance(emission, (list, tuple)):
            if len(emission) != n_obj:
                raise PassError(f"emission list has {len(emission)} entries, "
                                f"scene has {n_obj} objects (ground included). "
                                "Fix: use a dict {index: spec} for sparse "
                                "emission.")
            items = [(i, v) for i, v in enumerate(emission) if v is not None]
        else:
            raise PassError("emission must be a dict {index_or_name: spec} or "
                            "a list aligned with the scene objects.")
        for index, spec in items:
            emissions[index] = _emission_rgb(spec)

    transmissions = []
    for inst in objects:
        t = getattr(inst.material, "transmission", 0.0)
        transmissions.append(float(t) if _finite_number(t) else 0.0)
    if transmission is not None:
        if isinstance(transmission, Mapping):
            t_items = [(resolve_key(k, "transmission"), v)
                       for k, v in transmission.items()]
        elif isinstance(transmission, (list, tuple)):
            if len(transmission) != n_obj:
                raise PassError(f"transmission list has {len(transmission)} "
                                f"entries, scene has {n_obj} objects. Fix: "
                                "use a dict {index: 0..1} for sparse values.")
            t_items = [(i, v) for i, v in enumerate(transmission)
                       if v is not None]
        else:
            raise PassError("transmission must be a dict "
                            "{index_or_name: 0..1} or a list aligned with "
                            "the scene objects.")
        for index, value in t_items:
            if not _finite_number(value) or not 0.0 <= float(value) <= 1.0:
                raise PassError(f"transmission for object {index} must be "
                                f"a number in 0..1, got {value!r}. Example: "
                                "transmission={2: 0.9} for glass.")
            transmissions[index] = float(value)
    for index, value in enumerate(transmissions):
        if not 0.0 <= value <= 1.0:
            raise PassError(f"material transmission for object {index} is "
                            f"{value}, outside 0..1.")

    extra: dict[str, np.ndarray] = {}
    for aov_name, arr in (extra_aovs or {}).items():
        if not isinstance(aov_name, str) or not aov_name \
                or aov_name in EVERY_PASS_NAMES or "." in aov_name:
            raise PassError(f"extra AOV name must be a plain string not "
                            f"clashing with {EVERY_PASS_NAMES}, got {aov_name!r}.")
        arr = np.asarray(arr, dtype="float32")
        if arr.ndim not in (2, 3) or arr.shape[:2] != (height, width) \
                or (arr.ndim == 3 and not 1 <= arr.shape[2] <= 4):
            raise PassError(f"extra AOV {aov_name!r} must be {height}x{width} "
                            f"or {height}x{width}x1..4, got {arr.shape}.")
        if not np.isfinite(arr).all():
            raise PassError(f"extra AOV {aov_name!r} contains NaN/infinity.")
        extra[aov_name] = arr

    # -- material pass: signature-derived ids/labels, overridable ------
    if not _finite_number(ao_radius) or float(ao_radius) <= 0:
        raise PassError(f"ao_radius must be metres > 0, got {ao_radius!r}.")
    if not _finite_number(ao_strength) or not 0.0 <= float(ao_strength) <= 2.0:
        raise PassError(f"ao_strength must be 0..2, got {ao_strength!r}.")
    ao_radius, ao_strength = float(ao_radius), float(ao_strength)

    def _per_object(value: Any, what: str) -> list:
        """dict {index_or_name: v} / list aligned -> [v or None] * n_obj."""
        out: list = [None] * n_obj
        if value is None:
            return out
        if isinstance(value, Mapping):
            for key, v in value.items():
                out[resolve_key(key, what)] = v
        elif isinstance(value, (list, tuple)):
            if len(value) != n_obj:
                raise PassError(f"{what} list has {len(value)} entries, "
                                f"scene has {n_obj} objects. Fix: use a "
                                "dict {index_or_name: value} for sparse.")
            out = list(value)
        else:
            raise PassError(f"{what} must be a dict {{index_or_name: "
                            f"value}} or a list aligned with the objects, "
                            f"got {value!r}.")
        return out

    mat_labels_in = _per_object(material_labels, "material_labels")
    mat_ids_in = _per_object(material_ids, "material_ids")
    mat_labels: list = []
    mat_ids: list = []
    _sig_to_id: dict = {}
    _label_to_id: dict = {}
    for i, inst in enumerate(objects):
        label = mat_labels_in[i]
        if label is None:
            label = getattr(inst.material, "name", None) \
                or getattr(inst, "material_name", None)
        label = str(label) if label else None
        mid = mat_ids_in[i]
        if mid is not None:
            if not isinstance(mid, int) or isinstance(mid, bool) \
                    or not 1 <= mid <= 2**31 - 1:
                raise PassError(f"material id for {names[i]!r} must be a "
                                f"whole number >= 1 (0 = background, "
                                f"duplicates share a material), got {mid!r}.")
        elif label is not None and label in _label_to_id:
            mid = _label_to_id[label]
        else:
            albedo_sig = tuple(round(float(v), 6)
                                 for v in _material_albedo(inst.material))
            sig = (albedo_sig,
                   round(float(getattr(inst.material, "roughness", 0.7)), 6),
                   round(float(getattr(inst.material, "metallic", 0.0)), 6),
                   round(transmissions[i], 6),
                   tuple(round(float(v), 6) for v in emissions[i]))
            if sig not in _sig_to_id:
                # smallest id not taken by an explicit id or another
                # signature (same signature must share, by construction)
                taken = {m for m in mat_ids_in if m is not None} \
                    | set(_sig_to_id.values()) | set(_label_to_id.values())
                candidate = 1
                while candidate in taken:
                    candidate += 1
                _sig_to_id[sig] = candidate
            mid = _sig_to_id[sig]
        if label is None:
            label = f"material_{mid}"
        _label_to_id.setdefault(label, mid)
        mat_labels.append(label)
        mat_ids.append(int(mid))

    # -- per-object custom AOVs (Blender shader AOV output) ------------
    aov_bufs: dict[str, np.ndarray] = {}
    aov_types: dict[str, str] = {}
    aov_defaults: dict[str, Any] = {}
    aov_per_object: list[dict] = [dict() for _ in range(n_obj)]
    for aov_name, spec in (aov_values or {}).items():
        if not isinstance(aov_name, str) or not aov_name \
                or aov_name in EVERY_PASS_NAMES or "." in aov_name \
                or aov_name in extra:
            raise PassError(f"AOV name must be a plain string not clashing "
                            f"with passes/extra_aovs, got {aov_name!r}.")
        if not isinstance(spec, Mapping):
            raise PassError(f"aov_values[{aov_name!r}] must be "
                            "{object: value} or {'type': 'value'|'color', "
                            f"'default': v, 'values': {{object: v}}}}, "
                            f"got {spec!r}.")
        if "values" in spec and set(spec) <= {"type", "default", "values"}:
            declared = spec.get("type")
            default_given = "default" in spec
            default = spec.get("default", 0.0)
            values = spec["values"]
            if not isinstance(values, Mapping):
                raise PassError(f"aov_values[{aov_name!r}]['values'] must "
                                "be {object: value}.")
        else:
            declared, default, values = None, 0.0, spec
            default_given = False
        if declared is not None and declared not in ("value", "color"):
            raise PassError(f"AOV {aov_name!r} type must be 'value' or "
                            f"'color', got {declared!r}.")

        def _aov_value(v: Any, what: str):
            if _finite_number(v):
                return "value", float(v)
            if isinstance(v, (list, tuple, np.ndarray)) \
                    and len(v) in (3, 4) \
                    and all(_finite_number(c) for c in v):
                return "color", tuple(float(c) for c in v)
            raise PassError(f"AOV {aov_name!r} {what} must be a finite "
                            f"number (value AOV) or (r, g, b[, a]) "
                            f"(colour AOV), got {v!r}.")

        # type: declared wins; else an explicit default; else the
        # first value (so {"tint": {"gold": (1,0,0)}} is a colour AOV
        # with a black default, not a value AOV that then "mixes")
        if declared is not None:
            kind = declared
            _, default = _aov_value(default, "default")
            if kind == "color" and not isinstance(default, tuple):
                default = (default, default, default)
            if kind == "value" and isinstance(default, tuple):
                raise PassError(f"AOV {aov_name!r} is type 'value' but "
                                f"default {default!r} is a colour.")
        elif default_given:
            kind, default = _aov_value(default, "default")
        elif values:
            kind, first = _aov_value(next(iter(values.values())), "value")
            default = tuple(0.0 for _ in first) if kind == "color" else 0.0
        else:
            kind, default = "value", 0.0
        resolved: dict[int, Any] = {}
        for key, v in values.items():
            vkind, vval = _aov_value(v, f"value for {key!r}")
            if vkind != kind:
                raise PassError(f"AOV {aov_name!r} mixes {kind} and "
                                f"{vkind} values; one AOV is one type "
                                "(Blender value vs colour AOV).")
            if kind == "color" and len(vval) != len(default) \
                    and isinstance(default, tuple):
                raise PassError(f"AOV {aov_name!r} colour values must "
                                "all be RGB or all RGBA.")
            resolved[resolve_key(key, f"aov_values[{aov_name!r}]")] = vval
        if kind == "value":
            buf = np.full((height, width), default, dtype=np.float32)
        else:
            if not isinstance(default, tuple):
                default = (default, default, default)
            buf = np.empty((height, width, len(default)), dtype=np.float32)
            buf[:] = np.asarray(default, dtype=np.float32)
        aov_bufs[aov_name] = buf
        aov_types[aov_name] = kind
        aov_defaults[aov_name] = default
        for i in range(n_obj):
            aov_per_object[i][aov_name] = resolved.get(i, default)
        extra[aov_name] = buf

    eye, mvp, cam_axes = _camera_matrices(camera, width / height)
    far = float(getattr(camera, "far", 250.0))
    sun = getattr(scene, "sun", None)
    sun_dir = np.asarray(getattr(sun, "direction", (-0.55, -0.55, 0.8)),
                         dtype="float64")
    sun_dir = sun_dir / max(np.linalg.norm(sun_dir), 1e-12)
    sun_power = float(getattr(sun, "power", 2.0))
    sun_color = np.asarray(getattr(sun, "color", (1.0, 0.86, 0.67)),
                           dtype="float64")
    ambient = float(getattr(scene, "ambient", 0.39))
    fog = float(getattr(scene, "fog", 0.0))
    horizon = np.asarray(getattr(scene, "horizon", (0.62, 0.69, 0.68)),
                         dtype="float64")
    zenith = np.asarray(getattr(scene, "zenith", (0.10, 0.23, 0.36)),
                        dtype="float64")

    color = np.zeros((height, width, 4), dtype=np.float32) \
        if "color" in wanted else None
    depth = np.full((height, width), far, dtype=np.float32) \
        if "depth" in wanted else None
    depth_buf = np.full((height, width), np.inf, dtype=np.float64)
    normal = np.zeros((height, width, 3), dtype=np.float32) \
        if "normal" in wanted else None
    object_id = np.zeros((height, width), dtype=np.int32) \
        if "object_id" in wanted else None
    emission_buf = np.zeros((height, width, 3), dtype=np.float32) \
        if "emission" in wanted else None
    uv_buf = np.zeros((height, width, 2), dtype=np.float32) \
        if "uv" in wanted else None
    vector_buf = np.zeros((height, width, 4), dtype=np.float32) \
        if "vector" in wanted else None
    position_buf = np.zeros((height, width, 3), dtype=np.float32) \
        if "position" in wanted else None
    light_bufs = {name: (np.zeros((height, width, 3), dtype=np.float32)
                         if name in wanted else None)
                  for name in LIGHT_PASS_NAMES
                  + DIRECT_INDIRECT_PASS_NAMES}
    # shadow catcher needs the id buffer even when object_id not requested
    internal_id = object_id
    if internal_id is None and "shadow_catcher" in wanted:
        internal_id = np.zeros((height, width), dtype=np.int32)
    # cycles-pass buffers; ao/shadow also need world position+normal
    # even when those passes were not requested (internal, not exposed)
    need_geom = ("ao" in wanted or "shadow" in wanted
                 or "shadow_catcher" in wanted)
    geom_position = position_buf if position_buf is not None else (
        np.zeros((height, width, 3), dtype=np.float32) if need_geom
        else None)
    geom_normal = np.zeros((height, width, 3), dtype=np.float32) \
        if need_geom else None
    data_bufs: dict[str, Any] = {}
    if "material_id" in wanted:
        data_bufs["material_id"] = np.zeros((height, width), dtype=np.int32)
    for _cname in ("albedo", "diffuse_color", "glossy_color"):
        if _cname in wanted:
            data_bufs[_cname] = np.zeros((height, width, 3),
                                         dtype=np.float32)
    if geom_normal is not None:
        data_bufs["world_normal"] = geom_normal
    if aov_bufs:
        data_bufs["aovs"] = aov_bufs
    environment_buf = np.zeros((height, width, 3), dtype=np.float32) \
        if "environment" in wanted else None
    sky_rgb = None
    if rig is None and use_rig_shading:
        pseudo = {"name": "sun", "group": "environment", "kind": "sun",
                  "rgb": sun_color, "power": sun_power,
                  "direction": sun_dir}
        lights_by_object = [[pseudo] for _ in range(n_obj)]
    # Occluder triangles per light: rendered objects (camera-invisible
    # ones included) whose ray visibility allows shadow rays and which
    # shadow linking admits for that light.
    occluders_by_light: dict = {}
    if use_rig_shading and shadows:
        world_tris = []
        for i, inst in enumerate(objects):
            if i not in rendered or not ray_vis[i]["shadow"]:
                world_tris.append(None)
                continue
            pos = np.asarray(inst.mesh.positions, dtype="float64")
            world = pos @ np.asarray(inst.transform, dtype="float64").T \
                + np.asarray(inst.position, dtype="float64")
            world_tris.append(world[:len(world) // 3 * 3].reshape(-1, 3, 3))
        light_names = {spec["name"] for specs in lights_by_object
                       for spec in specs}
        for light_name in light_names:
            parts = [world_tris[i] for i in range(n_obj)
                     if world_tris[i] is not None and
                     (rig is None or
                      rig.casts_shadow_for(light_name, names[i]))]
            occluders_by_light[light_name] = _prepare_occluders(
                np.concatenate(parts) if parts else None)
    group_bufs: dict = {}
    if rig is not None and (color is not None or
                            any(b is not None for b in light_bufs.values())):
        group_names = ["environment"] + sorted(
            {spec["group"] for specs in lights_by_object for spec in specs})
        group_bufs = {g: np.zeros((height, width, 3), dtype=np.float32)
                      for g in group_names}
    prev_mvp = prev_frame[1] if prev_frame else mvp
    next_mvp = next_frame[1] if next_frame else mvp

    if (color is not None and background) or environment_buf is not None:
        # Sky gradient + sun glow, same formula as Ashen's sky.frag.
        focal = 1.0 / math.tan(math.radians(float(camera.fov)) / 2)
        us = ((np.arange(width) + 0.5) / width * 2 - 1) * (width / height) / focal
        vs = (1 - (np.arange(height) + 0.5) / height * 2) / focal
        rays = (cam_axes[0][None, None, :] * us[None, :, None]
                + cam_axes[1][None, None, :] * vs[:, None, None]
                - cam_axes[2][None, None, :])
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        t = np.power(np.maximum(rays[..., 2], 0.0), 0.58)[..., None]
        sky = horizon[None, None, :] * (1 - t) + zenith[None, None, :] * t
        sun_amt = np.maximum(rays @ sun_dir, 0.0)
        sky += (np.array([0.25, 0.17, 0.08]) * sun_amt[..., None] ** 24
                + np.array([0.6, 0.51, 0.32])
                * np.clip((sun_amt - 0.9994) / 0.00043, 0, 1)[..., None] ** 2
                * (3 - 2 * np.clip((sun_amt - 0.9994) / 0.00043, 0, 1))[..., None])
        sky_rgb = sky.astype(np.float32)
        if color is not None and background:
            color[..., :3] = sky_rgb  # alpha stays 0 = no geometry

    triangles_total = 0
    uv_missing = 0
    for index, inst in enumerate(objects):
        if index not in rendered or not ray_vis[index]["camera"]:
            continue
        positions = np.asarray(inst.mesh.positions, dtype="float64")
        normals = np.asarray(inst.mesh.normals, dtype="float64")
        transform = np.asarray(inst.transform, dtype="float64")
        position = np.asarray(inst.position, dtype="float64")
        world = positions @ transform.T + position
        try:
            normal_matrix = np.linalg.inv(transform).T
        except np.linalg.LinAlgError:
            normal_matrix = transform
        world_normals = normals @ normal_matrix.T
        lengths = np.linalg.norm(world_normals, axis=1, keepdims=True)
        world_normals = world_normals / np.maximum(lengths, 1e-12)

        albedo = _material_albedo(inst.material)
        roughness = float(getattr(inst.material, "roughness", 0.7))
        metallic = float(getattr(inst.material, "metallic", 0.0))
        emit = emissions[index]

        clip = np.concatenate([world, np.ones((len(world), 1))], axis=1) @ mvp.T
        mesh_uvs = getattr(inst.mesh, "uvs", None)
        if mesh_uvs is not None and np.asarray(mesh_uvs).shape == (len(world), 2) \
                and np.isfinite(np.asarray(mesh_uvs, dtype="float64")).all():
            vert_uv = np.asarray(mesh_uvs, dtype="float64")
        else:
            vert_uv = np.zeros((len(world), 2))
            if "uv" in wanted:
                uv_missing += 1
        vel = velocity_of.get(index, np.zeros(3))
        prev_world = prev_frame[0][index] if prev_frame else world - vel
        next_world = next_frame[0][index] if next_frame else world + vel
        # vertex record: clip xyzw | world xyz | normal xyz | uv |
        #                prev_world xyz | next_world xyz
        records = np.concatenate([clip, world, world_normals, vert_uv,
                                  prev_world, next_world], axis=1)

        for tri in range(0, len(records) - 2, 3):
            triangles_total += 1
            poly = _clip_polygon([records[tri], records[tri + 1],
                                  records[tri + 2]])
            for fan in range(1, len(poly) - 1):
                _rasterise((poly[0], poly[fan], poly[fan + 1]),
                           width=width, height=height, eye=eye,
                           depth_buf=depth_buf, color=color, depth=depth,
                           normal=normal, object_id=internal_id,
                           emission_buf=emission_buf, uv_buf=uv_buf,
                           vector_buf=vector_buf, position_buf=geom_position,
                           light_bufs=light_bufs,
                           transmission=transmissions[index],
                           prev_mvp=prev_mvp, next_mvp=next_mvp,
                           holdout=index in holdout,
                           albedo=albedo,
                           roughness=roughness, metallic=metallic, emit=emit,
                           object_value=ids[index],
                           light_specs=(lights_by_object[index]
                                        if use_rig_shading else None),
                           occluders_by_light=occluders_by_light,
                           group_bufs=group_bufs,
                           group_relight=group_relight,
                           sun_dir=sun_dir,
                           sun_power=sun_power, sun_color=sun_color,
                           ambient=ambient, fog=fog, horizon=horizon,
                           cam_axes=cam_axes, normal_space=normal_space,
                           data_bufs=data_bufs,
                           material_value=mat_ids[index],
                           aov_obj_values=aov_per_object[index],
                           aov_defaults=aov_defaults)

    mist = None
    if "mist" in wanted:  # exact function of the depth buffer; sky = 1
        mist = np.where(np.isfinite(depth_buf),
                        np.clip((depth_buf - mist_start)
                                / (mist_end - mist_start), 0.0, 1.0),
                        1.0).astype(np.float32)

    hit_mask = np.isfinite(depth_buf)
    if environment_buf is not None and sky_rgb is not None:
        environment_buf[~hit_mask] = sky_rgb[~hit_mask]  # 0 on geometry
    ao_buf = None
    if "ao" in wanted:
        ao_buf = _ambient_occlusion(geom_position, geom_normal, hit_mask,
                                    radius=ao_radius,
                                    strength=ao_strength)
    shadow_buf = None
    shadow_rays = 0
    if "shadow" in wanted:
        # exact sun visibility: one shadow ray per hit pixel vs the
        # rendered triangles (ray-visibility shadow=False excluded,
        # camera-invisible occluders included), BVH-accelerated
        shadow_buf = np.ones((height, width), dtype=np.float32)
        if hit_mask.any():
            parts = []
            for i, inst in enumerate(objects):
                if i not in rendered or not ray_vis[i]["shadow"]:
                    continue
                pos = np.asarray(inst.mesh.positions, dtype="float64")
                world = pos @ np.asarray(inst.transform,
                                         dtype="float64").T \
                    + np.asarray(inst.position, dtype="float64")
                parts.append(world[:len(world) // 3 * 3].reshape(-1, 3, 3))
            occluders = _prepare_occluders(
                np.concatenate(parts) if parts else None)
            origins = geom_position[hit_mask].astype("float64") \
                + geom_normal[hit_mask].astype("float64") * 2e-3
            shadow_rays = int(len(origins))
            lit = _shadow_visible(
                origins,
                np.broadcast_to(sun_dir, origins.shape).copy(),
                np.full(len(origins), np.inf), occluders)
            shadow_buf[hit_mask] = lit.astype(np.float32)

    catcher_buf = None
    catcher_rays = 0
    catcher_lights: list[str] = []
    if "shadow_catcher" in wanted:
        catcher_buf = np.zeros((height, width, 4), dtype=np.float32)
        catcher_ids = {int(ids[i]) for i in catcher_indices}
        catcher_mask = np.isin(internal_id, list(catcher_ids)) & hit_mask
        if catcher_mask.any():
            parts = []
            for i, inst in enumerate(objects):
                if i not in rendered or i in catcher_indices \
                        or not ray_vis[i]["shadow"]:
                    continue
                pos = np.asarray(inst.mesh.positions, dtype="float64")
                world = pos @ np.asarray(inst.transform,
                                         dtype="float64").T \
                    + np.asarray(inst.position, dtype="float64")
                parts.append(world[:len(world) // 3 * 3].reshape(-1, 3, 3))
            occluders = _prepare_occluders(
                np.concatenate(parts) if parts else None)
            origins = geom_position[catcher_mask].astype("float64")
            normals_c = geom_normal[catcher_mask].astype("float64")
            origins = origins + normals_c * 2e-3
            # lights: rig lights affecting any catcher, else stock sun
            specs: dict[str, dict] = {}
            if rig is not None:
                for i in catcher_indices:
                    for sp in lights_by_object[i]:
                        specs[sp["name"]] = sp
            if not specs:
                specs = {"sun": {"name": "sun", "group": "environment",
                                 "kind": "sun", "rgb": sun_color,
                                 "power": sun_power,
                                 "direction": sun_dir}}
            weight_sum = np.zeros(len(origins))
            dark_sum = np.zeros(len(origins))
            for sp in specs.values():
                catcher_lights.append(sp["name"])
                light_dir, atten, max_t = _light_vectors(
                    sp, origins.reshape(-1, 1, 3))
                light_dir = light_dir.reshape(-1, 3)
                atten = atten.reshape(-1, 3)
                max_t = np.asarray(max_t).reshape(-1)
                nl = np.maximum(np.sum(normals_c * light_dir, axis=-1), 0.0)
                lum = atten @ np.array([0.2126, 0.7152, 0.0722])
                w = lum * nl
                facing = w > 0
                if facing.any() and shadows:
                    catcher_rays += int(facing.sum())
                    lit = _shadow_visible(origins[facing],
                                          light_dir[facing],
                                          max_t[facing], occluders)
                    dark = np.zeros(len(origins))
                    dark[facing] = (~lit).astype("float64")
                else:
                    dark = np.zeros(len(origins))
                weight_sum += w
                dark_sum += w * dark
            darkness = np.where(weight_sum > 0,
                                dark_sum / np.maximum(weight_sum, 1e-12),
                                0.0)
            alpha = np.clip(darkness * float(shadow_catcher_strength),
                            0.0, 1.0)
            catcher_buf[catcher_mask, :3] = _catcher_rgb.astype(np.float32)
            catcher_buf[catcher_mask, 3] = alpha.astype(np.float32)

    return PassResult(
        color=color, depth=depth, normal=normal, object_id=object_id,
        emission=emission_buf, mist=mist, uv=uv_buf, vector=vector_buf,
        position=position_buf, diffuse=light_bufs["diffuse"],
        glossy=light_bufs["glossy"],
        transmission=light_bufs["transmission"],
        volume=light_bufs["volume"],
        ao=ao_buf, shadow=shadow_buf, environment=environment_buf,
        material_id=data_bufs.get("material_id"),
        albedo=data_bufs.get("albedo"),
        diffuse_color=data_bufs.get("diffuse_color"),
        glossy_color=data_bufs.get("glossy_color"),
        diffuse_direct=light_bufs.get("diffuse_direct"),
        diffuse_indirect=light_bufs.get("diffuse_indirect"),
        glossy_direct=light_bufs.get("glossy_direct"),
        glossy_indirect=light_bufs.get("glossy_indirect"),
        transmission_direct=light_bufs.get("transmission_direct"),
        transmission_indirect=light_bufs.get("transmission_indirect"),
        volume_direct=light_bufs.get("volume_direct"),
        volume_indirect=light_bufs.get("volume_indirect"),
        shadow_catcher=catcher_buf,
        width=width, height=height,
        objects=[{"index": i, "id": int(ids[i]), "name": names[i],
                  "emission": [float(v) for v in emissions[i]],
                  "transmission": transmissions[i],
                  "material": mat_labels[i],
                  "material_id": int(mat_ids[i]),
                  "albedo": [float(v) for v in
                             _material_albedo(objects[i].material)],
                  "ray_visibility": ray_vis[i],
                  "rendered": i in rendered, "holdout": i in holdout}
                 for i in range(n_obj)],
        light_groups=group_bufs,
        extra_aovs=extra,
        metadata={"passes": list(wanted),
                  "light_group_relight": group_relight,
                  "linked_rig": rig.describe() if rig is not None else None,
                  "shadows": bool(use_rig_shading and shadows), "normal_space": normal_space,
                  "background": bool(background), "far": far,
                  "near": float(getattr(camera, "near", 0.08)),
                  "eye": [float(v) for v in eye],
                  "mist_start": mist_start, "mist_end": mist_end,
                  "uv_missing_objects": uv_missing,
                  "rendered_objects": sorted(rendered),
                  "holdout_objects": sorted(holdout),
                  "vector_source": ("previous/next_source"
                                    if prev_frame or next_frame else
                                    "velocities" if velocity_of else "static"),
                  "triangles": triangles_total, "objects": n_obj,
                  "color_space": "linear HDR RGBA, alpha 0 = background",
                  "depth_units": "metres from camera, background = far",
                  "vector_units": "pixels/frame [prev_dx, prev_dy, "
                                  "next_dx, next_dy], +x right +y down",
                  "fog": fog, "horizon": [float(v) for v in horizon],
                  "light_reconstruction": "on alpha>0 hits: color.rgb = "
                      "diffuse+glossy+transmission+volume + "
                      "emission*exp(-fog*depth)",
                  "aov_types": dict(aov_types),
                  "materials": [{"id": int(mid), "label": label,
                                 "objects": [names[i] for i in range(n_obj)
                                             if mat_ids[i] == mid
                                             and mat_labels[i] == label]}
                                for mid, label in sorted(
                                    set(zip(mat_ids, mat_labels)))],
                  "ao_radius": ao_radius, "ao_strength": ao_strength,
                  "shadow_rays": shadow_rays,
                  "shadow_units": "sun visibility 1=lit 0=shadowed, "
                                  "sky=1 (exact shadow rays)",
                  "ao_units": "1=unoccluded 0=occluded, sky=1",
                  "shadow_catcher": {
                      "objects": [names[i] for i in catcher_indices],
                      "strength": float(shadow_catcher_strength),
                      "color": [float(v) for v in _catcher_rgb],
                      "lights": catcher_lights,
                      "rays": catcher_rays,
                      "units": "RGBA float32; alpha = direct-light "
                               "shadow darkness x strength on catcher "
                               "pixels, 0 elsewhere (transparent)"},
                  "direct_indirect_units": "direct = sun/rig lights, "
                      "indirect = ambient sky + metallic rim + fog "
                      "inscatter; direct+indirect = combined lobe pass",
                  "environment_units": "sky radiance, 0 on geometry; "
                      "color = environment + hit_radiance*alpha"})


def _project_px(points: np.ndarray, mvp: np.ndarray, width: int,
                height: int) -> np.ndarray:
    """World points (...,3) -> pixel coords (...,2), +x right +y down."""
    flat = points.reshape(-1, 3)
    clip = np.concatenate([flat, np.ones((len(flat), 1))], axis=1) @ mvp.T
    w = np.where(np.abs(clip[:, 3:4]) < 1e-12, 1e-12, clip[:, 3:4])
    ndc = clip[:, :2] / w
    px = np.empty_like(ndc)
    px[:, 0] = (ndc[:, 0] + 1) / 2 * width - 0.5
    px[:, 1] = (1 - ndc[:, 1]) / 2 * height - 0.5
    return px.reshape(points.shape[:-1] + (2,))


def _rasterise(verts, *, width, height, eye, depth_buf, color, depth, normal,
               object_id, emission_buf, uv_buf, vector_buf, position_buf,
               light_bufs, transmission,
               prev_mvp, next_mvp, holdout, albedo, roughness, metallic, emit,
               object_value, sun_dir, sun_power, sun_color, ambient, fog,
               horizon, cam_axes, normal_space, light_specs=None,
               occluders_by_light=None, group_bufs=None,
               group_relight=None, data_bufs=None, material_value=0,
               aov_obj_values=None, aov_defaults=None) -> None:
    clip = np.array([v[:4] for v in verts])          # 3x4
    if np.any(clip[:, 3] <= 1e-12):
        return
    ndc = clip[:, :3] / clip[:, 3:4]
    screen = np.empty((3, 2))
    screen[:, 0] = (ndc[:, 0] + 1) / 2 * width - 0.5
    screen[:, 1] = (1 - ndc[:, 1]) / 2 * height - 0.5
    x0 = max(0, int(math.floor(screen[:, 0].min())))
    x1 = min(width - 1, int(math.ceil(screen[:, 0].max())))
    y0 = max(0, int(math.floor(screen[:, 1].min())))
    y1 = min(height - 1, int(math.ceil(screen[:, 1].max())))
    if x1 < x0 or y1 < y0:
        return
    (ax, ay), (bx, by), (cx, cy) = screen
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(denom) < 1e-12:
        return
    xs = np.arange(x0, x1 + 1, dtype="float64")[None, :]
    ys = np.arange(y0, y1 + 1, dtype="float64")[:, None]
    w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / denom
    w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / denom
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
    if not inside.any():
        return
    # perspective-correct weights
    inv_w = 1.0 / clip[:, 3]
    pw = np.stack([w0 * inv_w[0], w1 * inv_w[1], w2 * inv_w[2]], axis=-1)
    pw_sum = pw.sum(axis=-1, keepdims=True)
    pw = pw / np.where(pw_sum == 0, 1.0, pw_sum)

    world = np.array([v[4:7] for v in verts])
    normals = np.array([v[7:10] for v in verts])
    frag_world = pw @ world
    frag_normal = pw @ normals
    frag_normal /= np.maximum(
        np.linalg.norm(frag_normal, axis=-1, keepdims=True), 1e-12)
    dist = np.linalg.norm(frag_world - eye, axis=-1)

    region = depth_buf[y0:y1 + 1, x0:x1 + 1]
    win = inside & (dist < region)
    if not win.any():
        return
    region[win] = dist[win]

    view_dir = eye - frag_world
    view_dir /= np.maximum(np.linalg.norm(view_dir, axis=-1, keepdims=True),
                           1e-12)
    facing = np.sum(frag_normal * view_dir, axis=-1, keepdims=True)
    frag_normal = np.where(facing < 0, -frag_normal, frag_normal)  # double-sided

    if depth is not None:
        depth[y0:y1 + 1, x0:x1 + 1][win] = dist[win].astype(np.float32)
    if object_id is not None:
        object_id[y0:y1 + 1, x0:x1 + 1][win] = object_value
    if emission_buf is not None:
        emission_buf[y0:y1 + 1, x0:x1 + 1][win] = \
            (np.zeros(3) if holdout else emit).astype(np.float32)
    if uv_buf is not None:
        frag_uv = pw @ np.array([v[10:12] for v in verts])
        uv_buf[y0:y1 + 1, x0:x1 + 1][win] = frag_uv[win].astype(np.float32)
    if position_buf is not None:
        position_buf[y0:y1 + 1, x0:x1 + 1][win] = \
            frag_world[win].astype(np.float32)
    if vector_buf is not None:
        # project the same surface point in prev/next frame (own cameras)
        cur_px = np.stack([np.broadcast_to(xs, dist.shape),
                           np.broadcast_to(ys, dist.shape)], axis=-1)
        prev_px = _project_px(pw @ np.array([v[12:15] for v in verts]),
                              prev_mvp, width, height)
        next_px = _project_px(pw @ np.array([v[15:18] for v in verts]),
                              next_mvp, width, height)
        vec = np.concatenate([cur_px - prev_px, next_px - cur_px], axis=-1)
        vec[np.abs(vec) < 1e-9] = 0.0  # static = exactly 0, no float dust
        vector_buf[y0:y1 + 1, x0:x1 + 1][win] = vec[win].astype(np.float32)
    if normal is not None:
        out_normal = frag_normal if normal_space == "world" \
            else frag_normal @ cam_axes.T
        normal[y0:y1 + 1, x0:x1 + 1][win] = out_normal[win].astype(np.float32)
    if data_bufs:
        patch = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        if "material_id" in data_bufs:
            data_bufs["material_id"][patch][win] = material_value
        if "world_normal" in data_bufs:
            data_bufs["world_normal"][patch][win] = \
                frag_normal[win].astype(np.float32)
        zero3 = np.zeros(3, dtype=np.float32)
        if "albedo" in data_bufs:
            data_bufs["albedo"][patch][win] = \
                zero3 if holdout else albedo.astype(np.float32)
        if "diffuse_color" in data_bufs:
            data_bufs["diffuse_color"][patch][win] = zero3 if holdout else \
                (albedo * (1.0 - metallic)
                 * (1.0 - transmission)).astype(np.float32)
        if "glossy_color" in data_bufs:
            f0 = np.array([0.055, 0.055, 0.055]) * (1 - metallic) \
                + albedo * metallic
            data_bufs["glossy_color"][patch][win] = \
                zero3 if holdout else f0.astype(np.float32)
        for aov_name, buf in (data_bufs.get("aovs") or {}).items():
            value = (aov_defaults or {}).get(aov_name, 0.0) if holdout \
                else (aov_obj_values or {}).get(
                    aov_name, (aov_defaults or {}).get(aov_name, 0.0))
            buf[patch][win] = np.asarray(value, dtype=np.float32)
    if color is not None or any(b is not None for b in light_bufs.values()):
        sky_ambient = (np.array([0.50, 0.43, 0.39]) * (0.5 - 0.5 * frag_normal[..., 2:3])
                       + np.array([0.81, 0.94, 1.13])
                       * (0.5 + 0.5 * frag_normal[..., 2:3]))
        rim = (1 - np.maximum(np.sum(frag_normal * view_dir, axis=-1), 0.0)) ** 3
        rim_term = metallic * (0.08 + 0.28 * rim[..., None]) \
            * sky_ambient * albedo
        ambient_incident = ambient * sky_ambient * albedo
        # group_contrib: raw per-light-group radiance (pre-fog); the
        # "environment" group also carries volume + emission below.
        group_contrib: dict = {}
        if light_specs is None:
            # legacy stock-sun path, unchanged maths
            nl = np.maximum(np.sum(frag_normal * sun_dir, axis=-1), 0.0)
            half_vec = sun_dir + view_dir
            half_vec /= np.maximum(
                np.linalg.norm(half_vec, axis=-1, keepdims=True), 1e-12)
            shine = np.maximum(np.sum(frag_normal * half_vec, axis=-1),
                               0.0) ** (170.0 + (5.0 - 170.0)
                                        * roughness * roughness)
            spec = (np.array([0.055, 0.055, 0.055]) * (1 - metallic)
                    + albedo * metallic) * (1 - 0.72 * roughness) \
                * shine[..., None]
            direct_incident = sun_power * sun_color * albedo * nl[..., None]
            glossy_direct = sun_power * sun_color * spec * nl[..., None] * 2.8
            incident = ambient_incident + direct_incident
            glossy = glossy_direct + rim_term
        else:
            incident = ambient_incident.copy()
            glossy = rim_term.copy()
            direct_incident = np.zeros_like(incident)
            glossy_direct = np.zeros_like(glossy)
            if group_bufs:
                group_contrib["environment"] = ambient_incident + rim_term
            win_world = frag_world[win]
            win_normal = frag_normal[win]
            for spec_light in light_specs:
                light_dir, atten, max_t = _light_vectors(spec_light,
                                                         frag_world)
                nl = np.maximum(np.sum(frag_normal * light_dir, axis=-1),
                                0.0)
                if occluders_by_light is not None and \
                        spec_light["name"] in occluders_by_light:
                    facing = nl[win] > 0.0
                    if facing.any():
                        origins = win_world[facing] \
                            + win_normal[facing] * 2e-3
                        lit = _shadow_visible(
                            origins, light_dir[win][facing],
                            max_t[win][facing],
                            occluders_by_light[spec_light["name"]])
                        visibility = np.zeros_like(nl)
                        win_vis = np.zeros(int(win.sum()))
                        win_vis[facing] = lit.astype("float64")
                        visibility[win] = win_vis
                        nl = nl * visibility
                half_vec = light_dir + view_dir
                half_vec /= np.maximum(
                    np.linalg.norm(half_vec, axis=-1, keepdims=True), 1e-12)
                shine = np.maximum(np.sum(frag_normal * half_vec, axis=-1),
                                   0.0) ** (170.0 + (5.0 - 170.0)
                                            * roughness * roughness)
                spec = (np.array([0.055, 0.055, 0.055]) * (1 - metallic)
                        + albedo * metallic) * (1 - 0.72 * roughness) \
                    * shine[..., None]
                light_incident = atten * albedo * nl[..., None]
                light_glossy = atten * spec * nl[..., None] * 2.8
                # lobes/beauty carry the group's relight multipliers;
                # the stored group pass stays raw
                relight = (group_relight or {}).get(spec_light["group"], {})
                factor = float(relight.get("intensity", 1.0)) *                     np.asarray(relight.get("tint", (1.0, 1.0, 1.0)))
                incident = incident + light_incident * factor
                glossy = glossy + light_glossy * factor
                direct_incident = direct_incident + light_incident * factor
                glossy_direct = glossy_direct + light_glossy * factor
                if group_bufs:
                    group = spec_light["group"]
                    contrib = light_incident + light_glossy
                    group_contrib[group] = group_contrib.get(
                        group, np.zeros_like(contrib)) + contrib
        lobes = {
            "diffuse": (1.0 - transmission) * incident,
            "glossy": glossy,
            "transmission": transmission * incident,
            "volume": np.zeros_like(incident),
            "diffuse_direct": (1.0 - transmission) * direct_incident,
            "diffuse_indirect": (1.0 - transmission) * ambient_incident,
            "glossy_direct": glossy_direct,
            "glossy_indirect": rim_term,
            "transmission_direct": transmission * direct_incident,
            "transmission_indirect": transmission * ambient_incident,
            "volume_direct": np.zeros_like(incident),
            "volume_indirect": np.zeros_like(incident),
        }
        if group_bufs:
            # beauty applies each group's relight multipliers; the
            # stored group passes stay raw (see relight_light_groups)
            radiance = group_contrib.get(
                "environment", np.zeros_like(incident)).copy()
            for group, contrib in group_contrib.items():
                if group == "environment":
                    continue
                relight = (group_relight or {}).get(group, {})
                radiance = radiance + contrib * \
                    float(relight.get("intensity", 1.0)) * \
                    np.asarray(relight.get("tint", (1.0, 1.0, 1.0)))
            radiance = radiance + emit
        else:
            radiance = lobes["diffuse"] + lobes["glossy"] \
                + lobes["transmission"] + emit
        if fog > 0:
            mix = np.exp(-fog * dist)[..., None]
            lobes = {k: v * mix for k, v in lobes.items()}
            lobes["volume"] = np.broadcast_to(
                horizon * (1 - mix), incident.shape).copy()
            lobes["volume_indirect"] = lobes["volume"]
            radiance = horizon * (1 - mix) + radiance * mix
            group_contrib = {g: c * mix for g, c in group_contrib.items()}
        if group_bufs:
            # environment absorbs volume + fog-attenuated emission so
            # the group sum reconstructs beauty exactly
            mix_e = np.exp(-fog * dist)[..., None] if fog > 0 else 1.0
            env = group_contrib.get("environment",
                                    np.zeros_like(incident))
            group_contrib["environment"] = env + lobes["volume"] \
                + emit * mix_e
            for group, buf in group_bufs.items():
                contrib = group_contrib.get(group)
                buf[y0:y1 + 1, x0:x1 + 1][win] = (
                    np.zeros(3) if holdout or contrib is None
                    else contrib[win]).astype(np.float32)
        for lobe_name, buf in light_bufs.items():
            if buf is not None:
                buf[y0:y1 + 1, x0:x1 + 1][win] = (
                    np.zeros(3) if holdout
                    else lobes[lobe_name][win]).astype(np.float32)
        if color is not None:
            patch = color[y0:y1 + 1, x0:x1 + 1]
            if holdout:  # occludes (depth/id/data kept) but transparent hole
                patch[win] = 0.0
            else:
                patch[win] = np.concatenate(
                    [radiance[win], np.ones((int(win.sum()), 1))],
                    axis=1).astype(np.float32)


render_aov = render_passes  # Blender vocabulary alias


# --------------------------------------------------------------------------
# View layers (Blender-style: object subset + own pass settings per layer)
# --------------------------------------------------------------------------

@dataclass
class ViewLayer:
    """One view layer: which objects render, which hold out, which passes.

    ``objects`` = include set (indices or names, None = all), ``exclude``
    and ``holdout`` likewise. Any other field overrides the shared
    ``render_view_layers`` kwargs for this layer only.
    """
    name: str
    objects: Any = None
    exclude: Any = None
    holdout: Any = None
    passes: Any = None
    background: Optional[bool] = None
    emission: Any = None


_LAYER_KEYS = {"objects", "include", "include_objects", "exclude",
               "exclude_objects", "holdout", "holdout_objects", "passes",
               "background", "emission", "name"}


def render_view_layers(source: Any, layers: Any, *, width: int = 640,
                       height: int = 360, **common: Any) -> dict[str, PassResult]:
    """Render each view layer separately -> {layer_name: PassResult}.

    ``layers`` is {name: ViewLayer | dict} or a list of ViewLayer/dict
    (dicts need ``name``). Dict keys: objects/include, exclude, holdout,
    passes, background, emission. Shared kwargs (names, mist_start,
    velocities, previous_source, ...) go in ``common`` and apply to every
    layer. Layer order is preserved for compositing.
    """
    if isinstance(layers, Mapping):
        specs = []
        for layer_name, spec in layers.items():
            if isinstance(spec, ViewLayer):
                specs.append(ViewLayer(str(layer_name), spec.objects,
                                       spec.exclude, spec.holdout,
                                       spec.passes, spec.background,
                                       spec.emission))
            elif isinstance(spec, Mapping):
                specs.append(_layer_from_dict(str(layer_name), spec))
            else:
                raise PassError(f"view layer {layer_name!r} must be a dict "
                                f"or ViewLayer, got {spec!r}. Example: "
                                "{'fg': {'objects': ['sphere']}}.")
    elif isinstance(layers, (list, tuple)):
        specs = []
        for spec in layers:
            if isinstance(spec, ViewLayer):
                specs.append(spec)
            elif isinstance(spec, Mapping):
                specs.append(_layer_from_dict(None, spec))
            else:
                raise PassError(f"view layer must be a dict or ViewLayer, "
                                f"got {spec!r}.")
    else:
        raise PassError("layers must be {name: {...}} or [ViewLayer(...), "
                        f"...], got {layers!r}.")
    if not specs:
        raise PassError("at least one view layer is needed. Example: "
                        "{'main': {'objects': None}}.")
    seen: set[str] = set()
    for spec in specs:
        if not isinstance(spec.name, str) or not spec.name.strip() \
                or "." in spec.name or "\x00" in spec.name:
            raise PassError(f"view layer name must be a plain non-empty "
                            f"string without '.', got {spec.name!r} "
                            "(it becomes the EXR channel prefix).")
        if spec.name in seen:
            raise PassError(f"duplicate view layer name {spec.name!r}.")
        seen.add(spec.name)
    forbidden = {"include_objects", "exclude_objects",
                 "holdout_objects"} & set(common)
    if forbidden:
        raise PassError(f"{sorted(forbidden)} belong per view layer "
                        "(objects/exclude/holdout), not shared kwargs.")
    results: dict[str, PassResult] = {}
    for spec in specs:
        kw = dict(common)
        kw.update(include_objects=spec.objects,
                  exclude_objects=spec.exclude,
                  holdout_objects=spec.holdout)
        if spec.passes is not None:
            kw["passes"] = spec.passes
        if spec.background is not None:
            kw["background"] = spec.background
        if spec.emission is not None:
            kw["emission"] = spec.emission
        result = render_passes(source, width=width, height=height, **kw)
        result.metadata["view_layer"] = spec.name
        results[spec.name] = result
    return results


def _layer_from_dict(name: Optional[str], spec: Mapping) -> ViewLayer:
    unknown = set(spec) - _LAYER_KEYS
    if unknown:
        raise PassError(f"unknown view-layer keys {sorted(unknown)}; valid: "
                        f"{sorted(_LAYER_KEYS)}.")
    layer_name = name if name is not None else spec.get("name")
    if layer_name is None:
        raise PassError("view layer dict needs a 'name' when layers is a "
                        "list. Example: [{'name': 'fg', 'objects': [2]}].")
    return ViewLayer(
        name=str(layer_name),
        objects=spec.get("objects", spec.get("include",
                                             spec.get("include_objects"))),
        exclude=spec.get("exclude", spec.get("exclude_objects")),
        holdout=spec.get("holdout", spec.get("holdout_objects")),
        passes=spec.get("passes"), background=spec.get("background"),
        emission=spec.get("emission"))


def composite_view_layers(results: Mapping[str, PassResult],
                          order: Optional[Sequence[str]] = None) -> np.ndarray:
    """Alpha-over the layers' color passes (first = bottom) -> HxWx4.

    Straight-alpha over using each layer's alpha; render upper layers
    with background=False so their sky is transparent.
    """
    names = list(order) if order is not None else list(results)
    if not names:
        raise PassError("composite_view_layers needs at least one layer.")
    for layer_name in names:
        if layer_name not in results:
            raise PassError(f"no view layer {layer_name!r}; available: "
                            f"{list(results)}.")
        if results[layer_name].color is None:
            raise PassError(f"view layer {layer_name!r} has no color pass; "
                            "add 'color' to its passes to composite it.")
    shape = results[names[0]].color.shape
    for layer_name in names[1:]:
        if results[layer_name].color.shape != shape:
            raise PassError(f"view layer {layer_name!r} is "
                            f"{results[layer_name].color.shape}, expected "
                            f"{shape}; render layers at one resolution.")
    out = results[names[0]].color.astype(np.float64).copy()
    for layer_name in names[1:]:
        top = results[layer_name].color.astype(np.float64)
        a = top[..., 3:4]
        out[..., :3] = top[..., :3] * a + out[..., :3] * (1 - a)
        out[..., 3:4] = a + out[..., 3:4] * (1 - a)
    return out.astype(np.float32)


def save_view_layers_exr(results: Mapping[str, PassResult], path: Any, *,
                         half: bool = False,
                         compression: str = "none") -> str:
    """One multilayer EXR: channels named ``layer.pass.Channel``."""
    if not results:
        raise PassError("save_view_layers_exr needs at least one layer.")
    channels: dict[str, np.ndarray] = {}
    shape = None
    for layer_name, result in results.items():
        for chan, arr in result.channels().items():
            if shape is None:
                shape = arr.shape
            elif arr.shape != shape:
                raise PassError(f"layer {layer_name!r} channel {chan} is "
                                f"{arr.shape}, expected {shape}.")
            channels[f"{layer_name}.{chan}"] = arr
    return write_exr(path, channels, half=half, compression=compression,
                     metadata={"view_layers": ",".join(results)})


def composite_shadow_catcher(background: Any, catcher: Any) -> np.ndarray:
    """Alpha-over a shadow-catcher RGBA pass onto a background image.

    ``background``: HxWx3 or HxWx4 (float linear, or uint8 which is
    scaled to 0..1); ``catcher``: HxWx4 float RGBA from the
    ``shadow_catcher`` pass (alpha = shadow darkness). Returns HxWx4
    float32: ``rgb = catcher_rgb*a + bg_rgb*(1-a)``,
    ``alpha = a + bg_alpha*(1-a)``. Lit catcher pixels (a=0) leave the
    background bit-identical; fully shadowed pixels become the catcher
    colour. This is the Blender shadow-catcher composite step.
    """
    bg = np.asarray(background)
    if bg.dtype == np.uint8:
        bg = bg.astype("float64") / 255.0
    else:
        bg = bg.astype("float64")
    cat = np.asarray(catcher, dtype="float64")
    if bg.ndim != 3 or bg.shape[2] not in (3, 4):
        raise PassError("background must be HxWx3 or HxWx4, got shape "
                        f"{bg.shape}.")
    if cat.ndim != 3 or cat.shape[2] != 4:
        raise PassError("catcher must be HxWx4 RGBA (the shadow_catcher "
                        f"pass), got shape {cat.shape}.")
    if bg.shape[:2] != cat.shape[:2]:
        raise PassError(f"background {bg.shape[:2]} and catcher "
                        f"{cat.shape[:2]} must be the same size.")
    if not (np.isfinite(bg).all() and np.isfinite(cat).all()):
        raise PassError("background/catcher contain non-finite values.")
    a = np.clip(cat[..., 3:4], 0.0, 1.0)
    bg_rgb = bg[..., :3]
    bg_a = bg[..., 3:4] if bg.shape[2] == 4 else np.ones_like(a)
    out = np.empty(bg.shape[:2] + (4,), dtype=np.float32)
    out[..., :3] = (cat[..., :3] * a + bg_rgb * (1 - a)).astype(np.float32)
    out[..., 3:4] = (a + bg_a * (1 - a)).astype(np.float32)
    return out


def shadow_catcher_from_passes(result: PassResult, catcher: Any = None, *,
                               strength: float = 1.0,
                               color: Any = (0.0, 0.0, 0.0)) -> np.ndarray:
    """Derive a shadow-catcher RGBA from an existing result's
    ``shadow`` + ``object_id`` passes (no re-render).

    ``catcher``: object name (from ``result.objects``), object_id value,
    or list of those; None = first ground/floor-named object, else
    object_id 1. Alpha = (1 - sun visibility) x strength on catcher
    pixels, 0 elsewhere. Prefer rendering ``shadow_catcher=...``
    directly when a linked rig is in play (this derivation is sun-only,
    matching the ``shadow`` pass).
    """
    if result.shadow is None or result.object_id is None:
        raise PassError("shadow_catcher_from_passes needs the 'shadow' "
                        "and 'object_id' passes; re-render with "
                        "passes=['shadow', 'object_id'] or directly with "
                        "shadow_catcher='ground'.")
    if not _finite_number(strength) or not 0.0 <= float(strength) <= 1.0:
        raise PassError(f"strength must be in [0, 1], got {strength!r}.")
    rgb = np.asarray(color, dtype="float64")
    if rgb.shape != (3,) or not np.isfinite(rgb).all() or (rgb < 0).any():
        raise PassError(f"color must be 3 non-negative numbers, got {color!r}.")
    name_to_id = {o.get("name"): o.get("id") for o in result.objects}
    if catcher is None:
        catcher = next((n for n in name_to_id if n and any(
            k in n.lower() for k in ("ground", "floor", "catcher"))), 1)
    keys = catcher if isinstance(catcher, (list, tuple, set)) else [catcher]
    ids = []
    for k in keys:
        if isinstance(k, str):
            if k not in name_to_id:
                raise PassError(f"catcher {k!r} matches no object; valid "
                                f"names: {sorted(n for n in name_to_id if n)}.")
            ids.append(int(name_to_id[k]))
        elif isinstance(k, int) and not isinstance(k, bool):
            ids.append(int(k))
        else:
            raise PassError(f"catcher must be a name/id/list, got {k!r}.")
    mask = np.isin(result.object_id, ids)
    out = np.zeros(result.shadow.shape + (4,), dtype=np.float32)
    alpha = np.clip((1.0 - result.shadow.astype("float64"))
                    * float(strength), 0.0, 1.0)
    out[mask, :3] = rgb.astype(np.float32)
    out[mask, 3] = alpha[mask].astype(np.float32)
    return out


def describe() -> dict[str, Any]:
    """Catalogue for AI/human discovery."""
    return {
        "passes": {
            "color": "HxWx4 float32 linear HDR RGBA (alpha 0 = background)",
            "depth": "HxW float32 metres from camera (background = far)",
            "normal": "HxWx3 float32 unit normals, world (or camera) space",
            "object_id": "HxW int32, 0 = background, else per-object id",
            "emission": "HxWx3 float32 linear HDR emitted light",
            "mist": "HxW float32 0..1 (0 at mist_start m, 1 at mist_end/sky)",
            "uv": "HxWx2 float32 mesh UV (sky 0)",
            "vector": "HxWx4 float32 motion px/frame [prev_dx, prev_dy, "
                      "next_dx, next_dy], +x right +y down (sky 0)",
            "position": "HxWx3 float32 world XYZ (sky 0)",
            "diffuse": "HxWx3 float32 linear HDR diffuse lobe (sky 0)",
            "glossy": "HxWx3 float32 linear HDR glossy/specular lobe",
            "transmission": "HxWx3 float32 linear HDR dielectric lobe "
                            "share (transmission={obj: 0..1})",
            "volume": "HxWx3 float32 linear HDR fog inscatter",
            "ao": "HxW float32 ambient occlusion 0..1 (1=open, sky=1)",
            "shadow": "HxW float32 sun visibility (1=lit, 0=shadowed, "
                      "sky=1; exact shadow rays)",
            "environment": "HxWx3 float32 sky radiance (0 on geometry)",
            "material_id": "HxW int32 material pass index (0=sky, "
                           "shared material = shared id)",
            "albedo": "HxWx3 float32 denoising/base colour (sky 0)",
            "diffuse_color": "HxWx3 float32 diffuse albedo",
            "glossy_color": "HxWx3 float32 specular F0 colour",
            "diffuse_direct": "HxWx3 sun/rig diffuse (direct)",
            "diffuse_indirect": "HxWx3 ambient-sky diffuse (indirect)",
            "glossy_direct": "HxWx3 sun/rig specular (direct)",
            "glossy_indirect": "HxWx3 metallic rim/sky glossy (indirect)",
            "transmission_direct": "HxWx3 direct transmission lobe share",
            "transmission_indirect": "HxWx3 indirect transmission share",
            "volume_direct": "HxWx3 direct volume (0: no direct volume)",
            "volume_indirect": "HxWx3 fog inscatter (indirect volume)",
            "shadow_catcher": "HxWx4 RGBA; alpha = shadow darkness on "
                              "catcher objects, transparent elsewhere",
        },
        "light_passes": list(LIGHT_PASS_NAMES),
        "light_reconstruction": "on alpha>0 hits: color.rgb = diffuse + "
            "glossy + transmission + volume + emission*exp(-fog*depth)",
        "default_passes": list(PASS_NAMES),
        "data_passes": list(DATA_PASS_NAMES),
        "cycles_passes": list(CYCLES_PASS_NAMES),
        "all_passes": list(ALL_PASS_NAMES),
        "full_passes": list(EVERY_PASS_NAMES),
        "direct_indirect_passes": list(DIRECT_INDIRECT_PASS_NAMES),
        "shadow_catcher_passes": list(SHADOW_CATCHER_PASS_NAMES),
        "known_passes": list(KNOWN_PASS_NAMES),
        "pass_groups": {"all": "historical 13", "cycles": "ao/shadow/"
                        "environment/material_id/albedo/diffuse_color/"
                        "glossy_color", "full": "all 20",
                        "direct_indirect": "8 split passes (opt-in)",
                        "shadow_catcher": "opt-in by name or "
                                          "shadow_catcher='ground'"},
        "custom_aovs": "aov_values={'heat': {'sphere': 0.9}, 'tint': "
                       "{'sphere': (1,0,0)}} per-object value/colour "
                       "AOVs through the rasteriser (occlusion-correct); "
                       "extra_aovs={name: array} for ready-made arrays",
        "aliases": dict(_PASS_ALIASES),
        "max_resolution": "1280x720 pixels either orientation (RAM guard)",
        "exr": "scanline OpenEXR none/zips/zip compression, float32/"
               "half + uint32 id, typed metadata (str/int/float/v2), "
               "data/display windows, stdlib writer/reader; channels "
               "color.RGBA depth.Z normal.XYZ emission.RGB "
               "object_id.ID mist.Y uv.UV vector.XYZW position.XYZ "
               "diffuse/glossy/transmission/volume.RGB ao.Y shadow.Y "
               "environment/albedo/diffuse_color/glossy_color.RGB "
               "material_id.ID diffuse_direct/..._indirect.RGB "
               "shadow_catcher.RGBA; view layers prefix layer.",
        "functions": ["render_passes", "render_aov", "render_view_layers",
                      "composite_view_layers", "save_view_layers_exr",
                      "composite_shadow_catcher",
                      "shadow_catcher_from_passes",
                      "write_exr", "read_exr", "read_exr_header",
                      "save_exr", "load_exr"],
        "example": "render_passes(make_scene([...]), width=640, height=360, "
                   "passes='full', aov_values={'heat': {'sphere': 0.9}})"
                   ".save_exr('passes.exr', compression='zip')",
    }


# ---------------------------------------------------------------------------
# Breadth wave: derived passes + pass algebra/analytics (pure array ops,
# work on PassResult fields, EXR channel dicts, or raw numpy arrays).
# ---------------------------------------------------------------------------

def _pass_arr(value, what="pass"):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim not in (2, 3) or 0 in a.shape:
        raise PassError(f"{what} must be HxW or HxWxC, got {a.shape}")
    return a


def depth_to_disparity(depth, focal_px=1000.0, baseline=0.1):
    """Stereo disparity px = focal*baseline/depth (sky/inf -> 0)."""
    if focal_px <= 0 or baseline <= 0:
        raise PassError("focal_px and baseline must be > 0")
    d = _pass_arr(depth, "depth")
    return np.where(np.isfinite(d) & (d > 0),
                    focal_px * baseline / np.maximum(d, 1e-9), 0.0)


def disparity_to_depth(disparity, focal_px=1000.0, baseline=0.1):
    """Inverse of depth_to_disparity (0 disparity -> inf/sky)."""
    if focal_px <= 0 or baseline <= 0:
        raise PassError("focal_px and baseline must be > 0")
    d = _pass_arr(disparity, "disparity")
    return np.where(d > 0, focal_px * baseline / np.maximum(d, 1e-9),
                    np.inf)


def mist_from_depth(depth, start=5.0, end=50.0, curve="linear"):
    """Blender mist pass from depth: 0 at start, 1 at end/sky.
    curve: linear | quadratic | inverse_quadratic (mist falloff modes)."""
    if end <= start:
        raise PassError("mist end must exceed start")
    d = _pass_arr(depth, "depth")
    t = np.clip((np.where(np.isfinite(d), d, end) - start) / (end - start),
                0.0, 1.0)
    if curve == "linear":
        return t.astype(np.float32)
    if curve == "quadratic":
        return (t * t).astype(np.float32)
    if curve == "inverse_quadratic":
        return (1.0 - (1.0 - t) ** 2).astype(np.float32)
    raise PassError(f"mist curve must be linear|quadratic|"
                    f"inverse_quadratic, got {curve!r}")


def encode_normal_octahedral(normal):
    """HxWx3 unit normals -> HxWx2 octahedral encoding (sky 0 -> (0.5,0.5)
    flagged by exact centre; decode of centre returns +Z)."""
    n = _pass_arr(normal, "normal")
    if n.shape[2] != 3:
        raise PassError("normal must be HxWx3")
    length = np.linalg.norm(n, axis=2, keepdims=True)
    u = np.where(length > 0, n / np.maximum(length, 1e-12),
                 np.array([0.0, 0.0, 1.0]))
    denom = np.abs(u).sum(axis=2, keepdims=True)
    p = u[..., :2] / np.maximum(denom, 1e-12)
    below = u[..., 2] < 0
    folded = (1.0 - np.abs(p[..., ::-1])) * np.sign(
        np.where(p == 0, 1.0, p))
    p = np.where(below[..., None], folded, p)
    return (p * 0.5 + 0.5).astype(np.float32)


def decode_normal_octahedral(encoded):
    """Inverse of encode_normal_octahedral -> HxWx3 unit normals."""
    e = _pass_arr(encoded, "encoded normal")
    if e.shape[2] != 2:
        raise PassError("encoded normal must be HxWx2")
    p = e * 2.0 - 1.0
    z = 1.0 - np.abs(p).sum(axis=2)
    xy = np.where(z[..., None] < 0,
                  (1.0 - np.abs(p[..., ::-1])) * np.sign(
                      np.where(p == 0, 1.0, p)), p)
    n = np.concatenate([xy, z[..., None]], axis=2)
    return (n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True),
                           1e-12)).astype(np.float32)


def position_from_depth(depth, eye=(0.0, 0.0, 0.0), forward=(0.0, 1.0, 0.0),
                        up=(0.0, 0.0, 1.0), fov_deg=50.0):
    """Reconstruct world position pass from depth + camera (Z-up, metres).
    Depth is ray distance (as render_passes emits); sky/inf -> eye point
    flagged by depth itself, position = 0 there to match the pass."""
    d = _pass_arr(depth, "depth")
    h, w = d.shape[:2]
    eye_v = np.asarray(eye, float); fwd = np.asarray(forward, float)
    up_v = np.asarray(up, float)
    if eye_v.shape != (3,) or fwd.shape != (3,) or up_v.shape != (3,):
        raise PassError("eye/forward/up must be 3-vectors")
    fwd = fwd / max(np.linalg.norm(fwd), 1e-12)
    right = np.cross(fwd, up_v)
    if np.linalg.norm(right) < 1e-9:
        raise PassError("forward parallel to up")
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    tan_half = math.tan(math.radians(fov_deg) / 2.0)
    aspect = w / h
    xs = (2.0 * (np.arange(w) + 0.5) / w - 1.0) * tan_half * aspect
    ys = (1.0 - 2.0 * (np.arange(h) + 0.5) / h) * tan_half
    dirs = (fwd[None, None, :] + xs[None, :, None] * right[None, None, :]
            + ys[:, None, None] * true_up[None, None, :])
    dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
    finite = np.isfinite(d) & (d > 0)
    pos = eye_v[None, None, :] + dirs * np.where(finite, d, 0)[..., None]
    return np.where(finite[..., None], pos, 0.0).astype(np.float32)


def normal_from_depth(depth, eye=(0.0, 0.0, 0.0), forward=(0.0, 1.0, 0.0),
                      up=(0.0, 0.0, 1.0), fov_deg=50.0):
    """Face normals from depth via position finite differences (sky = 0).
    Oriented toward the camera; silhouette pixels are approximate."""
    pos = position_from_depth(depth, eye, forward, up, fov_deg).astype(
        np.float64)
    d = _pass_arr(depth, "depth")
    dx = np.gradient(pos, axis=1); dy = np.gradient(pos, axis=0)
    n = np.cross(dy, dx)
    length = np.linalg.norm(n, axis=2, keepdims=True)
    n = np.where(length > 0, n / np.maximum(length, 1e-12), 0.0)
    view = np.asarray(eye, float)[None, None, :] - pos
    flip = np.sum(n * view, axis=2, keepdims=True) < 0
    n = np.where(flip, -n, n)
    finite = (np.isfinite(d) & (d > 0))[..., None]
    return np.where(finite, n, 0.0).astype(np.float32)


def fresnel_from_normal(normal, view_dir=(0.0, -1.0, 0.0), f0=0.04):
    """Schlick fresnel HxW from normal pass + view_dir = direction from
    surface toward camera (default -Y: camera in front of a -Y face)."""
    n = _pass_arr(normal, "normal")
    if n.shape[2] != 3 or not 0.0 <= f0 <= 1.0:
        raise PassError("normal HxWx3 and f0 0..1 required")
    v = np.asarray(view_dir, float)
    v = v / max(np.linalg.norm(v), 1e-12)
    cos_t = np.clip(np.sum(n * v, axis=2), 0.0, 1.0)
    sky = np.linalg.norm(n, axis=2) == 0
    return np.where(sky, 0.0, f0 + (1 - f0) * (1 - cos_t) ** 5
                    ).astype(np.float32)


def edge_mask(depth=None, normal=None, depth_threshold=0.1,
              normal_threshold=0.3):
    """Silhouette/crease mask HxW 0..1 from depth and/or normal jumps
    (toon outlines, holdout dilation seed, denoise guide check)."""
    if depth is None and normal is None:
        raise PassError("edge_mask needs depth= and/or normal=")
    mask = None
    if depth is not None:
        d = _pass_arr(depth, "depth")
        finite = np.where(np.isfinite(d), d, np.nanmax(
            d[np.isfinite(d)]) if np.isfinite(d).any() else 0.0)
        gx = np.abs(np.gradient(finite, axis=1))
        gy = np.abs(np.gradient(finite, axis=0))
        rel = np.maximum(gx, gy) / np.maximum(finite, 1e-6)
        mask = np.clip(rel / max(depth_threshold, 1e-9), 0, 1)
        sky = ~np.isfinite(d)  # geometry/sky silhouette is always an edge
        sky_edge = sky.copy()
        sky_edge[:, 1:] |= sky[:, :-1] != sky[:, 1:]
        sky_edge[:, :-1] |= sky[:, :-1] != sky[:, 1:]
        sky_edge[1:, :] |= sky[:-1, :] != sky[1:, :]
        sky_edge[:-1, :] |= sky[:-1, :] != sky[1:, :]
        mask = np.where(sky_edge & ~sky, 1.0, mask)
    if normal is not None:
        n = _pass_arr(normal, "normal")
        gx = np.linalg.norm(np.gradient(n, axis=1), axis=2)
        gy = np.linalg.norm(np.gradient(n, axis=0), axis=2)
        m2 = np.clip(np.maximum(gx, gy) / max(normal_threshold, 1e-9), 0, 1)
        mask = m2 if mask is None else np.maximum(mask, m2)
    return mask.astype(np.float32)


def id_to_color(object_id, seed=0):
    """Deterministic flat colour per id (object-index preview), HxWx3
    float32 0..1; id 0 = black. Same id -> same colour, any frame."""
    ids = np.asarray(object_id)
    if ids.ndim != 2:
        raise PassError("object_id must be HxW")
    out = np.zeros(ids.shape + (3,), np.float32)
    for ident in np.unique(ids):
        if ident == 0:
            continue
        # splitmix-style hash -> hue-ish spread, stable across runs
        h = (int(ident) * 2654435761 + int(seed) * 40503) & 0xFFFFFFFF
        rgb = [((h >> shift) & 0xFF) / 255.0 for shift in (0, 8, 16)]
        out[ids == ident] = [0.25 + 0.75 * c for c in rgb]
    return out


def remap_ids(object_id, mapping, default=0):
    """Relabel an id pass through {old: new}; unmapped -> default
    (default=None keeps unmapped ids unchanged)."""
    ids = np.asarray(object_id)
    if ids.ndim != 2:
        raise PassError("object_id must be HxW")
    out = ids.copy() if default is None else np.full_like(ids, default)
    for old, new in mapping.items():
        out[ids == old] = new
    return out


def uv_checker(uv, scale=8.0, color_a=(1.0, 1.0, 1.0),
               color_b=(0.1, 0.1, 0.1)):
    """Checkerboard from a UV pass (UV-distortion debug view), HxWx3."""
    a = _pass_arr(uv, "uv")
    if a.shape[2] != 2 or scale <= 0:
        raise PassError("uv must be HxWx2 and scale > 0")
    cell = (np.floor(a[..., 0] * scale)
            + np.floor(a[..., 1] * scale)) % 2
    ca, cb = np.asarray(color_a, float), np.asarray(color_b, float)
    return np.where(cell[..., None] > 0, cb, ca).astype(np.float32)


def normalize_pass(value, percentile=99.0, invert=False):
    """Scale a pass to 0..1 by a robust percentile (preview/grading).
    invert=True flips (near=white depth previews)."""
    a = _pass_arr(value)
    finite = a[np.isfinite(a)]
    if not finite.size:
        raise PassError("pass has no finite values")
    hi = np.percentile(finite, percentile)
    lo = np.percentile(finite, 100.0 - percentile) \
        if percentile > 50 else finite.min()
    out = np.clip((np.where(np.isfinite(a), a, hi) - lo)
                  / max(hi - lo, 1e-12), 0, 1)
    return (1.0 - out if invert else out).astype(np.float32)


def pass_stats(value):
    """JSON-able stats for any pass array (finite-aware)."""
    a = _pass_arr(value)
    finite = a[np.isfinite(a)]
    if not finite.size:
        return {"shape": list(a.shape), "finite": 0}
    return {"shape": list(a.shape), "finite": int(finite.size),
            "min": float(finite.min()), "max": float(finite.max()),
            "mean": float(finite.mean()),
            "p50": float(np.percentile(finite, 50)),
            "p99": float(np.percentile(finite, 99)),
            "zeros": int((finite == 0).sum())}


def compare_passes(a, b):
    """Diff analytics between two same-shape passes (regression checks):
    max/mean abs error, RMSE, PSNR (peak = max |b|), exact-match flag."""
    x, y = _pass_arr(a, "a"), _pass_arr(b, "b")
    if x.shape != y.shape:
        raise PassError(f"shapes differ {x.shape} vs {y.shape}")
    diff = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) \
        - np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    mse = float(np.mean(diff ** 2))
    peak = float(np.max(np.abs(y[np.isfinite(y)]))) if np.isfinite(y).any() \
        else 1.0
    return {"shape": list(x.shape), "max_abs": float(np.max(np.abs(diff))),
            "mean_abs": float(np.mean(np.abs(diff))),
            "rmse": math.sqrt(mse),
            "psnr_db": float(10 * math.log10(peak * peak / mse))
            if mse > 0 else float("inf"),
            "exact": bool(np.array_equal(
                np.where(np.isfinite(x), x, 0), np.where(np.isfinite(y), y, 0)))}


def stack_passes(passes):
    """Dict of HxW/HxWxC passes -> (HxWxN float32, channel_names) tensor
    for ML/denoiser input; names like 'depth', 'normal.X'."""
    if not passes:
        raise PassError("stack_passes needs at least one pass")
    names, cols, shape = [], [], None
    for name, value in passes.items():
        a = _pass_arr(value, name)
        if shape is None:
            shape = a.shape[:2]
        elif a.shape[:2] != shape:
            raise PassError(f"pass {name!r} shape {a.shape[:2]} != {shape}")
        if a.ndim == 2:
            names.append(name); cols.append(a)
        else:
            for i in range(a.shape[2]):
                names.append(f"{name}.{'XYZW'[i] if i < 4 else i}")
                cols.append(a[..., i])
    return np.stack(cols, axis=2).astype(np.float32), names


def unstack_passes(tensor, names):
    """Inverse of stack_passes: tensor + names -> dict of passes."""
    t = _pass_arr(tensor, "tensor")
    if t.ndim != 3 or t.shape[2] != len(names):
        raise PassError("tensor channels must match names")
    out: dict[str, Any] = {}
    for i, name in enumerate(names):
        base, _, _ = name.partition(".")
        out.setdefault(base, []).append(t[..., i])
    return {k: (v[0] if len(v) == 1 else np.stack(v, axis=2))
            for k, v in out.items()}


def breadth_selftest():
    """Deterministic proof: derived passes on a synthetic depth/normal."""
    yy, xx = np.mgrid[0:36, 0:48]
    depth = (5.0 + xx * 0.05).astype(np.float32)
    depth[:, 40:] = np.inf                      # sky strip
    normal = np.zeros((36, 48, 3), np.float32)
    normal[..., 1] = -1.0; normal[:, 40:] = 0   # facing camera (-Y look)
    checks = {}
    disp = depth_to_disparity(depth)
    checks["disparity"] = bool(np.allclose(
        disparity_to_depth(disp)[:, :40], depth[:, :40], rtol=1e-5)
        and disp[:, 45].max() == 0)
    mist = mist_from_depth(depth, 5, 7)
    checks["mist"] = bool(mist[0, 0] == 0 and mist[0, 45] == 1
                          and mist_from_depth(depth, 5, 7, "quadratic")
                          [0, 20] < mist[0, 20])
    enc = encode_normal_octahedral(normal)
    dec = decode_normal_octahedral(enc)
    checks["octahedral"] = bool(np.allclose(dec[:, :40], normal[:, :40],
                                            atol=1e-5))
    pos = position_from_depth(depth, eye=(0, -6, 1.6))
    dist = np.linalg.norm(pos[:, :40] - np.array([0, -6, 1.6]), axis=2)
    checks["position"] = bool(np.allclose(dist, depth[:, :40], atol=1e-4)
                              and pos[:, 45].max() == 0)
    nfd = normal_from_depth(depth, eye=(0, -6, 1.6))
    checks["normal_from_depth"] = bool(
        np.linalg.norm(nfd[18, 20]) > 0.99 and nfd[18, 45].max() == 0)
    checks["fresnel_edge"] = bool(
        abs(float(fresnel_from_normal(normal)[18, 20]) - 0.04) < 1e-5
        and edge_mask(depth=depth)[:, 39].max() > 0.5)
    ids = np.zeros((36, 48), np.int32); ids[5:20, 5:20] = 3
    ids[10:30, 25:40] = 7
    checks["ids"] = bool(id_to_color(ids)[10, 10].max() > 0
                         and id_to_color(ids)[0, 0].max() == 0
                         and remap_ids(ids, {3: 9})[10, 10] == 9
                         and remap_ids(ids, {3: 9})[15, 30] == 0)
    uv = np.stack([xx / 48, yy / 36], axis=2).astype(np.float32)
    checks["uv_norm"] = bool(len(np.unique(
        uv_checker(uv, 4).reshape(-1, 3), axis=0)) == 2
        and normalize_pass(depth).max() == 1.0)
    tensor, names = stack_passes({"depth": depth, "normal": normal})
    back = unstack_passes(tensor, names)
    checks["stack"] = bool(tensor.shape == (36, 48, 4)
                           and np.allclose(back["normal"], normal)
                           and compare_passes(depth, depth)["exact"]
                           and pass_stats(depth)["finite"] == 36 * 40)
    assert all(checks.values()), checks
    return {"module": "passes", "checks": checks,
            "channels": names, "depth_stats": pass_stats(depth)}


__all__ += ["depth_to_disparity", "disparity_to_depth", "mist_from_depth",
            "encode_normal_octahedral", "decode_normal_octahedral",
            "position_from_depth", "normal_from_depth",
            "fresnel_from_normal", "edge_mask", "id_to_color", "remap_ids",
            "uv_checker", "normalize_pass", "pass_stats", "compare_passes",
            "stack_passes", "unstack_passes", "breadth_selftest"]
