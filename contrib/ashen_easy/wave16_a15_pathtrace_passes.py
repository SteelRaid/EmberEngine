"""wave16_a15_pathtrace_passes -- pathtrace light passes + compositor compose.

The missing join between three existing pieces: ``pathtrace`` (beauty +
albedo/normal/depth AOVs), its new same-sample light passes
(``render(..., return_passes=True)`` -> ``Image.passes``), and
``compositor`` (Blend/Denoise/Glare/ColorBalance/Vignette nodes).

    bundle = render_pass_bundle(scene, camera, 1280, 720, spp=8,
                                adaptive=True, workers=4)
    bundle.beauty            # HxWx3 float64 linear HDR
    bundle.passes["glossy"]  # HxWx3, one per pathtrace.PASS_NAMES
    bundle.albedo / .normal / .depth / .alpha
    bundle.reconstruction_error()   # max |sum(passes) - beauty| ~ 1e-15

    raw   = compose(bundle)                          # == beauty
    warm  = compose(bundle, gains={"glossy": 1.6, "environment": 0.7})
    final = compose(bundle, gains=..., grade=True)   # + compositor
            # Denoise(albedo/normal/depth guides) -> Glare ->
            # ColorBalance -> Vignette, all real compositor nodes
    save_exr(bundle, "proof/wave16_a15_passes.exr")  # multilayer EXR

Pass attribution is pathtrace's documented Cycles-collapsed rule
(direct primary split diffuse/glossy, camera emission/environment,
volume in-scatter, everything after the first bounce in that lobe;
no direct/indirect split). Passes are raw/pre-denoise, Python-path
only (HDRI/textured scenes already render there; Rust raises on
return_passes rather than faking it). ``compose`` sums the gained
passes through compositor Blend(mode="add", factor=1) nodes -- not a
private numpy sum -- so the node graph is the thing being proven;
gains are applied to the pass arrays before the nodes (Blend factor
is capped at 1 by design, so it cannot carry a >1 relight gain).

Honest limits: no direct/indirect or per-light-group split, no
cryptomatte/object-id from the pathtracer (passes.py rasteriser has
those for EasyScene), denoise is classical a-trous, EXR is float32
(half=False) via passes.write_exr.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import compositor as _comp  # noqa: E402
import pathtrace as _pt  # noqa: E402

__all__ = ["PASS_NAMES", "PassBundle", "render_pass_bundle", "compose",
           "save_exr", "describe"]

PASS_NAMES = _pt.PASS_NAMES


@dataclass
class PassBundle:
    """One pathtrace render: beauty + light passes + AOV guides."""
    width: int
    height: int
    beauty: Any                       # HxWx3 float64 linear HDR
    passes: dict                      # PASS_NAMES -> HxWx3 float64
    albedo: Any = None                # HxWx3
    normal: Any = None                # HxWx3
    depth: Any = None                 # HxW, inf = sky
    meta: dict = field(default_factory=dict)

    @property
    def alpha(self):
        """HxW float64: 1 where a primary ray hit, 0 on sky."""
        if self.depth is None:
            return np.ones((self.height, self.width))
        return np.isfinite(self.depth).astype(np.float64)

    def reconstruction_error(self) -> dict:
        """|sum(passes) - beauty|: max abs, mean abs, relative to mean
        beauty luminance. Same-sample accumulation makes this ~1e-15."""
        total = np.zeros_like(self.beauty)
        for name in PASS_NAMES:
            total = total + self.passes[name]
        err = np.abs(total - self.beauty)
        return {"max_abs": float(err.max()),
                "mean_abs": float(err.mean()),
                "mean_beauty": float(self.beauty.mean())}

    def pass_stats(self) -> dict:
        """Per-pass mean RGB, share of beauty energy, finite flag."""
        beauty_energy = float(self.beauty.sum()) or 1.0
        out = {}
        for name in PASS_NAMES:
            arr = self.passes[name]
            out[name] = {
                "mean_rgb": [round(float(c), 5)
                             for c in arr.mean(axis=(0, 1))],
                "energy_share_pct": round(
                    100.0 * float(arr.sum()) / beauty_energy, 2),
                "finite": bool(np.all(np.isfinite(arr))),
                "nonzero_pct": round(
                    100.0 * float((np.abs(arr).sum(axis=2) > 0).mean()), 2),
            }
        return out


def render_pass_bundle(scene, camera, width=640, height=360, *,
                       spp=8, max_depth=5, seed=1, adaptive=False,
                       adaptive_threshold=0.02, adaptive_min_spp=4,
                       clamp=0.0, workers=1, mis=True, caustics=True,
                       light_path=None) -> PassBundle:
    """Path-trace beauty + light passes + AOVs in one call.

    Same knobs as pathtrace.render (minus denoiser: passes must stay
    raw; denoise in compose(grade=True) instead). AOVs are primary-ray
    albedo/normal/depth from pathtrace.render_aovs (texture-aware on
    the Python path). Raises ValueError with the fix on bad input.
    """
    img = _pt.render(scene, camera, width=width, height=height, spp=spp,
                     max_depth=max_depth, seed=seed, adaptive=adaptive,
                     adaptive_threshold=adaptive_threshold,
                     adaptive_min_spp=adaptive_min_spp, clamp=clamp,
                     workers=workers, mis=mis, caustics=caustics,
                     light_path=light_path, backend="auto",
                     return_passes=True)
    if img.passes is None:  # pragma: no cover - render guarantees it
        raise RuntimeError("pathtrace returned no passes; backend was "
                           f"{img.backend!r}, expected the Python path")
    h, w = height, width

    def grid(pixels):
        return np.asarray(pixels, dtype=np.float64).reshape(h, w, 3)

    beauty = grid(img.pixels)
    passes = {name: grid(img.passes[name]) for name in PASS_NAMES}
    meta = {"backend": img.backend, "rays": img.rays,
            "elapsed_ms": round(img.elapsed_ms, 1),
            "mean_spp": (round(img.mean_spp, 3)
                         if img.mean_spp is not None else spp),
            "spp_cap": spp, "adaptive": bool(adaptive),
            "max_depth": max_depth, "seed": seed, "clamp": clamp,
            "workers": workers}
    del img  # free pixel/pass lists before AOV lists exist (720p RSS)
    aovs = _pt.render_aovs(scene, camera, width, height, backend="auto")
    bundle = PassBundle(
        width=w, height=h, beauty=beauty, passes=passes,
        albedo=grid(aovs["albedo"]), normal=grid(aovs["normal"]),
        depth=np.asarray(aovs["depth"], dtype=np.float64).reshape(h, w),
        meta=meta)
    del aovs
    return bundle


def _validate_gains(gains: Optional[Mapping[str, float]]) -> dict:
    out = {name: 1.0 for name in PASS_NAMES}
    if gains is None:
        return out
    if not isinstance(gains, Mapping):
        raise ValueError(f"gains must be a dict like {{'glossy': 1.6}}, "
                         f"got {gains!r}")
    for name, value in gains.items():
        if name not in PASS_NAMES:
            raise ValueError(f"unknown pass gain {name!r}; valid passes "
                             f"are {list(PASS_NAMES)}")
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"gain for {name!r} must be a finite number "
                             f">= 0, got {value!r}. Example: 1.6.")
        out[name] = float(value)
    return out


def compose(bundle: PassBundle, gains: Optional[Mapping[str, float]] = None,
            *, grade: bool = False, denoise_quality: str = "high",
            glare_strength: float = 0.35, glare_threshold: float = 0.85,
            temperature: float = 0.12, saturation: float = 1.06,
            vignette_strength: float = 0.32):
    """Sum gained passes through compositor Blend(add) nodes.

    gains=None (all 1) reconstructs bundle.beauty exactly (float
    rounding only). grade=True then runs the compositor finishing
    chain Denoise(AOV guides) -> Glare -> ColorBalance -> Vignette.
    Returns HxWx3 float64 linear HDR (tonemap on save).
    """
    if not isinstance(bundle, PassBundle):
        raise ValueError("compose needs a PassBundle from "
                         "render_pass_bundle(), got "
                         f"{type(bundle).__name__}")
    gains = _validate_gains(gains)
    names = [n for n in PASS_NAMES if gains[n] > 0.0]
    if not names:
        return np.zeros_like(bundle.beauty)
    out = bundle.passes[names[0]] * gains[names[0]]
    for name in names[1:]:
        out = _comp.comp(out, [_comp.Blend(
            other=bundle.passes[name] * gains[name],
            mode="add", factor=1.0)])
    out = np.asarray(out, dtype=np.float64)
    if grade:
        nodes = [_comp.Denoise(quality=denoise_quality, albedo=bundle.albedo,
                               normal=bundle.normal, depth=bundle.depth),
                 _comp.Glare(strength=glare_strength, radius=10.0,
                             threshold=glare_threshold, mode="add"),
                 _comp.ColorBalance(temperature=temperature,
                                    saturation=saturation),
                 _comp.Vignette(strength=vignette_strength)]
        out = np.asarray(_comp.comp(out, nodes), dtype=np.float64)
    return out


def save_exr(bundle: PassBundle, path) -> str:
    """Multilayer float EXR: beauty/diffuse/.../environment + albedo/
    normal/depth/alpha channels (passes.write_exr, zip)."""
    import passes as _passes
    channels = {}
    def rgb(name, arr):
        for c, suffix in enumerate("RGB"):
            channels[f"{name}.{suffix}"] = np.ascontiguousarray(
                arr[..., c], dtype=np.float32)
    rgb("beauty", bundle.beauty)
    for name in PASS_NAMES:
        rgb(name, bundle.passes[name])
    if bundle.albedo is not None:
        rgb("albedo", bundle.albedo)
    if bundle.normal is not None:
        rgb("normal", bundle.normal)
    if bundle.depth is not None:
        channels["depth.Z"] = np.where(np.isfinite(bundle.depth),
                                       bundle.depth, 0.0)
    channels["alpha"] = bundle.alpha
    _passes.write_exr(str(path), channels, compression="zip")
    return str(path)


def describe() -> dict:
    return {
        "module": "wave16_a15_pathtrace_passes",
        "passes": list(PASS_NAMES),
        "attribution": "Cycles-collapsed first-lobe (see pathtrace "
                       "docstring); no direct/indirect split",
        "api": ["render_pass_bundle(scene, camera, w, h, spp=, "
                "adaptive=, workers=) -> PassBundle",
                "compose(bundle, gains={'glossy': 1.6}, grade=True)",
                "bundle.reconstruction_error() / .pass_stats()",
                "save_exr(bundle, path)"],
        "compositor_nodes_used": ["Blend(mode='add', factor=1) x5",
                                  "Denoise(albedo/normal/depth)",
                                  "Glare", "ColorBalance", "Vignette"],
        "limits": ["passes raw/pre-denoise, Python path only",
                   "no per-light groups / cryptomatte from pathtracer",
                   "classical a-trous denoise, not OIDN"],
    }
