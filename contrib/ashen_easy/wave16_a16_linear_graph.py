"""Wave16 A16: linear-framebuffer AgX core + custom AOV/cryptomatte graph.

Closes the stated A16 limit of the earlier hero proof ("AgX covers surface
radiance; sky/fog/transmission/mirror stay display-referred; compositor
grades post-AgX because the GL path has no linear framebuffer export"):

* The real Ashen Core GL renderer is re-targeted, in-process and without
  editing upstream files, to RGBA16F linear framebuffers.  Surface, plain
  and sky fragment shaders are text-patched so *no* tonemap/gamma runs in
  the scene pass: surface radiance, sky + HDR sun disc, fog inscatter
  (``mix(horizon, rgb, exp(-fog*d))`` on linear rgb), screen-space
  transmission (the captured scene texture is linear, attenuation tint is
  linear) and the mirror capture/blend are all scene-linear HDR.  Alpha
  blending also happens in linear light.
* One declared DAG then runs, in topological order: GL linear core ->
  CPU passes node for the *same* scene/camera (object/material id, depth,
  normal, per-object custom AOVs, object + material cryptomatte) ->
  alignment validation -> cryptomatte-matte + custom-AOV grade *in linear*
  -> HDR-threshold bloom in linear -> exactly one AgX view transform.
  Custom AOVs and cryptomatte are graph inputs that change the picture,
  not sidecar files.
* Every node is timed, every retained buffer is byte-accounted, and a
  predeclared wall/RSS/buffer budget is enforced by the graph executor.

Honest limits: the AOV/cryptomatte node is the CPU rasteriser in
``passes.py`` over the same scene/camera, not a second MRT attachment of
the GL draw (Core's vertex format carries no object id, and opaque groups
merge objects).  Alignment is therefore validated numerically (object
coverage, AOV-inside-object, matte sums) rather than assumed.  GL beauty
is samples=1 (no MSAA resolve into the linear target).  AgX math matches
``color_management.agx`` (tested); horizon/zenith/fog colours are treated
as scene-linear radiance, which is the point of the change.
"""
from __future__ import annotations

import json
import math
import os
import re
import resource
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

__all__ = [
    "Budget", "BudgetError", "Graph", "GraphError", "Node",
    "patch_surface_linear", "patch_plain_linear", "patch_sky_linear",
    "agx_array", "bloom_linear", "matte_aov_grade",
    "validate_alignment", "LinearCoreRenderer", "hero_scene",
    "run_a16_graph", "A16Result", "describe",
]

# --------------------------------------------------------------------------
# Budget + graph executor
# --------------------------------------------------------------------------


class GraphError(ValueError):
    """Graph declaration/execution mistake, with the fix in the message."""


class BudgetError(GraphError):
    """A predeclared budget was exceeded (measured, never estimated)."""


@dataclass(frozen=True)
class Budget:
    """Predeclared limits, asserted by Graph.execute after the run."""

    wall_s: float = 90.0
    rss_mib: float = 900.0
    buffer_mib: float = 256.0

    def __post_init__(self):
        for name in ("wall_s", "rss_mib", "buffer_mib"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or isinstance(v, bool) \
                    or not math.isfinite(v) or v <= 0:
                raise GraphError(f"Budget.{name} must be > 0, got {v!r}.")

    def to_dict(self):
        return {"wall_s_max": self.wall_s, "rss_mib_max": self.rss_mib,
                "buffer_mib_max": self.buffer_mib}


def peak_rss_mib() -> float:
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    mib = max(mib, int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(float(mib), 1)


def _buffer_bytes(value: Any, _seen=None) -> int:
    """Retained ndarray bytes under a node output (shared arrays once)."""
    if _seen is None:
        _seen = set()
    if isinstance(value, np.ndarray):
        if id(value) in _seen:
            return 0
        _seen.add(id(value))
        return int(value.nbytes)
    if isinstance(value, Mapping):
        return sum(_buffer_bytes(v, _seen) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_buffer_bytes(v, _seen) for v in value)
    # CryptomatteResult / PassResult-like containers.
    total = 0
    for attr in ("layers", "extra_aovs", "light_groups"):
        sub = getattr(value, attr, None)
        if isinstance(sub, Mapping):
            total += _buffer_bytes(sub, _seen)
    for attr in ("color", "depth", "normal", "object_id", "material_id",
                 "emission"):
        sub = getattr(value, attr, None)
        if isinstance(sub, np.ndarray):
            total += _buffer_bytes(sub, _seen)
    return total


@dataclass
class Node:
    name: str
    inputs: tuple
    fn: Callable
    kind: str = "compute"


class Graph:
    """Tiny declared DAG: add nodes, execute outputs, get provenance.

    ``fn`` receives ``{input_name: output}`` and returns any value.
    Execution is topological, each node runs once, cycles and missing
    inputs fail before anything runs, and the budget is checked against
    measured wall time / peak RSS / retained buffer bytes.
    """

    def __init__(self, budget: Optional[Budget] = None):
        self.budget = budget or Budget()
        self.nodes: dict[str, Node] = {}
        self.report: dict[str, Any] = {}

    def add(self, name: str, inputs: Sequence[str], fn: Callable,
            kind: str = "compute") -> "Graph":
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise GraphError(f"node name must be snake_case, got {name!r}.")
        if name in self.nodes:
            raise GraphError(f"duplicate graph node {name!r}.")
        if not callable(fn):
            raise GraphError(f"node {name!r} fn is not callable.")
        self.nodes[name] = Node(name, tuple(inputs), fn, kind)
        return self

    def _order(self, outputs: Sequence[str]) -> list[str]:
        order, state = [], {}

        def visit(name, stack):
            if name not in self.nodes:
                raise GraphError(
                    f"graph input/output {name!r} has no node. "
                    f"Declared: {sorted(self.nodes)}.")
            mark = state.get(name)
            if mark == "done":
                return
            if mark == "open":
                raise GraphError(
                    "graph cycle: " + " -> ".join(stack + [name]) + ".")
            state[name] = "open"
            for dep in self.nodes[name].inputs:
                visit(dep, stack + [name])
            state[name] = "done"
            order.append(name)

        for out in outputs:
            visit(out, [])
        return order

    def execute(self, outputs: Sequence[str]) -> dict[str, Any]:
        order = self._order(outputs)
        results: dict[str, Any] = {}
        node_report = []
        t_start = time.perf_counter()
        for name in order:
            node = self.nodes[name]
            t0 = time.perf_counter()
            value = node.fn({dep: results[dep] for dep in node.inputs})
            ms = (time.perf_counter() - t0) * 1000.0
            results[name] = value
            node_report.append({
                "node": name, "kind": node.kind,
                "inputs": list(node.inputs),
                "ms": round(ms, 1),
                "buffer_mib": round(_buffer_bytes(value) / 1048576.0, 2),
            })
        wall_s = time.perf_counter() - t_start
        # Retained = union of all node outputs still held by the graph.
        seen: set = set()
        retained = sum(_buffer_bytes(results[n], seen) for n in order)
        rss = peak_rss_mib()
        self.report = {
            "order": order, "nodes": node_report,
            "budget_predeclared": self.budget.to_dict(),
            "measured": {
                "wall_s": round(wall_s, 2),
                "peak_rss_mib": rss,
                "retained_buffer_mib": round(retained / 1048576.0, 2),
            },
        }
        checks = {
            "wall_within_budget": wall_s <= self.budget.wall_s,
            "rss_within_budget": rss <= self.budget.rss_mib,
            "buffer_within_budget": retained / 1048576.0
            <= self.budget.buffer_mib,
        }
        self.report["budget_checks"] = checks
        if not all(checks.values()):
            raise BudgetError(
                f"graph budget exceeded: measured {self.report['measured']} "
                f"vs predeclared {self.budget.to_dict()} ({checks}).")
        return results


# --------------------------------------------------------------------------
# Shader patchers: scene pass outputs scene-linear radiance, nothing else
# --------------------------------------------------------------------------

_TONEMAP_BLOCK = re.compile(
    r"vec3 tonemapped = 1\.0-exp\(-max\(radiance,vec3\(0\)\)\);\n"
    r"(?:[ \t]*//[^\n]*\n)*"
    r"[ \t]*vec3 ts = sqrt\(tonemapped\);\n"
    r"[ \t]*vec3 rgb = ts\*\(1\.259852\+ts\*\(-0\.629925\+ts\*"
    r"\(0\.591581-0\.222326\*ts\)\)\);")
# The ASHEN_PIXEL_COMPAT (#else) main in surface.frag/plain.frag carries
# the upstream one-line form of the same display transform.  Both mains
# must be stripped: whichever branch the compiler selects, the scene
# pass outputs linear radiance and nothing else.
_COMPAT_TONEMAP = re.compile(
    r"vec3 rgb = pow\(1\.0-exp\(-max\(radiance,vec3\(0\)\)\),"
    r"\s*vec3\(1\.0/2\.2\)\);")


def _patch_surface_like(source: str, label: str) -> str:
    if "wave16_a16 linear" in source:
        raise GraphError(f"{label} shader already linear-patched; patch "
                         "the stock upstream text, not a patched copy.")
    patched, n_fast = _TONEMAP_BLOCK.subn(
        "// wave16_a16 linear: radiance stays scene-linear HDR; the\n"
        "    // single AgX view transform runs after the whole graph.\n"
        "    vec3 rgb = max(radiance, vec3(0.0));", source)
    patched, n_compat = _COMPAT_TONEMAP.subn(
        "// wave16_a16 linear (compat main): linear radiance, as above.\n"
        "    vec3 rgb = max(radiance, vec3(0.0));", patched)
    if n_fast > 1 or n_compat > 1 or n_fast + n_compat == 0:
        raise GraphError(
            f"stock tonemap block not found in {label} shader "
            f"({n_fast} fast + {n_compat} compat matches); upstream "
            "changed. Fix: update _TONEMAP_BLOCK/_COMPAT_TONEMAP in "
            "wave16_a16_linear_graph.py.")
    # Transmission attenuation tint was gamma-lifted for display blending;
    # in a linear framebuffer the tint itself must stay linear.
    patched = patched.replace("vec3 tint = pow(mix(", "vec3 tint = mix(")
    patched = patched.replace(
        "1.0-exp(-pbr_b_v.w*1.5)),vec3(1.0/2.2));",
        "1.0-exp(-pbr_b_v.w*1.5));")
    for bad in ("1.0-exp(-max(radiance", "vec3(1.0/2.2)"):
        if bad in patched:
            raise GraphError(f"{label} shader still contains display "
                             f"transform {bad!r} after linear patch.")
    return patched


def patch_surface_linear(source: str) -> str:
    """surface.frag -> linear radiance out (fog/transmission/mirror too).

    Fog, transmission and mirror lines are intentionally unchanged: they
    now blend linear rgb with a linear horizon, a linear captured scene
    texture and a linear mirror capture respectively.
    """
    out = _patch_surface_like(source, "surface")
    for anchor in ("rgb = mix(horizon,rgb,exp(-fog_density*eye_dist))",
                   "textureLod(scene_map", "texture(mirror_map"):
        if anchor not in out:
            raise GraphError(f"surface shader lost {anchor!r}; fog/"
                             "transmission/mirror must stay in the "
                             "linear scene pass.")
    return out


def patch_plain_linear(source: str) -> str:
    """plain.frag -> linear radiance out (fog/mirror blend in linear)."""
    out = _patch_surface_like(source, "plain")
    if "rgb = mix(horizon,rgb,exp(-fog_density*eye_dist))" not in out:
        raise GraphError("plain shader lost its fog line; fog must stay "
                         "in the linear scene pass.")
    return out


def patch_sky_linear(source: str) -> str:
    """sky.frag -> linear sky radiance with an HDR sun disc (>1)."""
    if "wave16_a16 linear" in source:
        raise GraphError("sky shader already linear-patched.")
    out = source.replace(
        "sky += vec3(.25,.17,.08)*(s8*s8*s8)\n"
        "             + vec3(.6,.51,.32)*smoothstep(.9994,.99983,sun);",
        "// wave16_a16 linear: HDR sun glow/disc, AgX rolls it off.\n"
        "        sky += vec3(1.20,.80,.40)*(s8*s8*s8)\n"
        "             + vec3(6.0,5.0,3.5)*smoothstep(.9994,.99983,sun);")
    # ASHEN_PIXEL_COMPAT (#else) main: same HDR glow/disc, pow form.
    out = out.replace(
        "sky += vec3(.25,.17,.08)*pow(sun,24.0)"
        "+vec3(.6,.51,.32)*smoothstep(.9994,.99983,sun);",
        "// wave16_a16 linear (compat main): HDR sun glow/disc.\n"
        "    sky += vec3(1.20,.80,.40)*pow(sun,24.0)"
        "+vec3(6.0,5.0,3.5)*smoothstep(.9994,.99983,sun);")
    if out == source or "vec3(6.0,5.0,3.5)" not in out:
        raise GraphError("stock sky sun-disc block not found; upstream "
                         "sky.frag changed. Fix: update patch_sky_linear.")
    if "vec3(.6,.51,.32)" in out or "vec3(.25,.17,.08)" in out:
        raise GraphError("sky shader still contains the LDR sun disc "
                         "after linear patch; a branch was missed. Fix: "
                         "update patch_sky_linear.")
    return out


# --------------------------------------------------------------------------
# Vectorised AgX (same matrices/sigmoid as color_management.agx)
# --------------------------------------------------------------------------

_AGX_INSET = np.array(
    ((0.842479062253094, 0.0784335999999992, 0.0792237451477643),
     (0.0423282422610123, 0.878468636469772, 0.0791661274605434),
     (0.0423756549057051, 0.0784336, 0.879142973793104)))
_AGX_OUTSET = np.array(
    ((1.19687900512017, -0.0980208811401368, -0.0990297440797205),
     (-0.0528968517574562, 1.15190312990417, -0.0989611768448433),
     (-0.0529716355144438, -0.0980434501171241, 1.15107367264116)))
_LOG_MIN_EV, _LOG_RANGE = -12.47393, 16.5


def agx_array(linear_rgb: np.ndarray, exposure: float = 0.0) -> np.ndarray:
    """HxWx3 scene-linear HDR -> HxWx3 display-encoded AgX float 0..1."""
    arr = np.asarray(linear_rgb, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3 or not np.isfinite(arr).all():
        raise GraphError(f"agx_array needs finite HxWx3, got {arr.shape}.")
    if not math.isfinite(exposure):
        raise GraphError(f"exposure must be finite stops, got {exposure!r}.")
    inset = np.maximum(arr, 0.0) * (2.0 ** exposure) @ _AGX_INSET.T
    with np.errstate(divide="ignore"):
        x = np.where(inset > 0,
                     (np.log2(np.maximum(inset, 1e-30)) - _LOG_MIN_EV)
                     / _LOG_RANGE, 0.0)
    x = np.clip(x, 0.0, 1.0)
    x2, x4 = x * x, x ** 4
    coded = np.clip(15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4
                    - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232,
                    0.0, 1.0)
    return np.clip(coded @ _AGX_OUTSET.T, 0.0, 1.0)


def _box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Separable box blur via cumulative sums (edge-clamped)."""
    if radius < 1:
        return img.copy()
    out = img
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="edge")
        csum = np.cumsum(padded, axis=axis, dtype=np.float64)
        csum = np.pad(csum, [(1, 0) if i == axis else (0, 0)
                             for i in range(out.ndim)], mode="constant")
        hi = [slice(None)] * out.ndim
        lo = [slice(None)] * out.ndim
        hi[axis] = slice(2 * radius + 1, None)
        lo[axis] = slice(None, -(2 * radius + 1))
        out = (csum[tuple(hi)] - csum[tuple(lo)]) / (2 * radius + 1)
    return out


def bloom_linear(linear_rgb: np.ndarray, threshold: float = 1.0,
                 strength: float = 0.35, radius: int = 12) -> np.ndarray:
    """HDR bloom in linear light: only radiance above ``threshold``
    (impossible after a display transform) contributes."""
    arr = np.asarray(linear_rgb, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise GraphError(f"bloom_linear needs HxWx3, got {arr.shape}.")
    excess = np.maximum(arr - float(threshold), 0.0)
    glow = _box_blur(_box_blur(excess, radius), radius)
    return arr + glow * float(strength)


def matte_aov_grade(linear_rgb: np.ndarray, matte: np.ndarray,
                    heat_aov: Optional[np.ndarray] = None,
                    matte_saturation: float = 1.35,
                    matte_exposure: float = 0.25,
                    heat_strength: float = 0.30) -> np.ndarray:
    """Grade in linear light, driven by a cryptomatte matte + heat AOV.

    Inside the matte: exposure + saturation.  Everywhere the custom
    ``heat`` AOV is present: warm linear lift proportional to the AOV.
    Pixels outside both are returned bit-identical.
    """
    arr = np.asarray(linear_rgb, dtype=np.float64)
    m = np.asarray(matte, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3 or m.shape != arr.shape[:2]:
        raise GraphError(f"matte_aov_grade shapes {arr.shape} vs {m.shape}.")
    if m.min() < -1e-6 or m.max() > 1.0 + 1e-6:
        raise GraphError("cryptomatte matte must be coverage 0..1.")
    m = np.clip(m, 0.0, 1.0)[..., None]
    luma = (arr @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    graded = (luma + (arr - luma) * matte_saturation) \
        * (2.0 ** matte_exposure)
    out = arr * (1.0 - m) + graded * m
    if heat_aov is not None:
        heat = np.asarray(heat_aov, dtype=np.float64)
        if heat.shape != arr.shape[:2]:
            raise GraphError(f"heat AOV shape {heat.shape} != {arr.shape[:2]}.")
        out = out + np.clip(heat, 0.0, None)[..., None] \
            * np.array([1.0, 0.45, 0.12]) * float(heat_strength)
    return out


def validate_alignment(linear_rgb: np.ndarray, object_id: np.ndarray,
                       names: Sequence[str], aovs: Mapping[str, Any],
                       crypto_mattes: Mapping[str, np.ndarray],
                       allow_occluded: Sequence[str] = ()) -> dict:
    """Numeric alignment proof between GL beauty and the AOV/crypto node."""
    oid = np.asarray(object_id)
    if np.asarray(linear_rgb).shape[:2] != oid.shape:
        raise GraphError(f"linear {np.asarray(linear_rgb).shape} vs "
                         f"object_id {oid.shape} misaligned.")
    counts = {names[i - 1]: int((oid == i).sum())
              for i in range(1, len(names) + 1)}
    sky = int((oid == 0).sum())
    occluded = set(allow_occluded)
    checks: dict[str, bool] = {
        # e.g. an emissive core inside transmission glass: visible in GL
        # beauty through the glass, correctly absent from object_id.
        "every_named_object_visible": all(
            c > 0 for n, c in counts.items() if n not in occluded),
        "occluded_as_declared": all(counts.get(n, 0) == 0
                                    for n in occluded),
        "sky_present": sky > 0,
        "linear_finite": bool(np.isfinite(linear_rgb).all()),
        "linear_has_hdr_over_1": bool((np.asarray(linear_rgb) > 1).any()),
    }
    # A value AOV must be exactly 0 where no object covers the pixel.
    for aov_name, arr in aovs.items():
        a = np.asarray(arr)
        if a.ndim == 2:
            checks[f"aov_{aov_name}_zero_on_sky"] = bool(
                (np.abs(a[oid == 0]) < 1e-6).all())
            checks[f"aov_{aov_name}_nonzero_on_objects"] = bool(
                (np.abs(a[oid > 0]) > 1e-6).any())
    matte_sums = {}
    for name, matte in crypto_mattes.items():
        matte_sums[name] = round(float(np.asarray(matte).sum()), 1)
        expected = counts.get(name)
        if expected is not None:
            # Alpha-scaled coverage: matte sum <= pixel count, and close
            # for opaque objects (glass/alpha objects may sit below).
            checks[f"crypto_{name}_within_object_pixels"] = bool(
                matte_sums[name] <= expected + 1.0
                and matte_sums[name] > 0.25 * expected)
    return {"object_pixels": counts, "sky_pixels": sky,
            "crypto_matte_sums": matte_sums, "checks": checks,
            "all_checks_pass": all(checks.values())}


# --------------------------------------------------------------------------
# Linear Core renderer (RGBA16F targets + patched programs, upstream intact)
# --------------------------------------------------------------------------

_SURFACE_UNIFORMS = (
    "sun_matrix", "camera_matrix", "light_dir", "light_color",
    "horizon", "power", "ambient", "fog_density", "shadows_on",
    "shadow_map", "mirror_map", "mirror_enabled", "surface_time",
    "plane_z", "viewport_px", "caster_slope_map", "eye",
    "cam_right", "cam_up", "mirror_pass", "transmission_on",
    "albedo_map", "emissive_map", "normal_map", "ao_map",
    "alpha_map", "scene_map", "textured", "albedo_srgb",
    "shadow_min_map", "shadow_earlyout", "caster_depth_map",
    "shadow_size_f", "shadow_unscale", "shadow_valid_range",
    "shadow_inv_size", "shadow_grad_u", "shadow_grad_v",
    "shadow_grad_w", "shadow_grad_k", "has_emissive_map",
    "emissive_srgb", "has_normal_map", "has_ao_map", "has_alpha_map",
    "alpha_mode", "wrap_mode",
    "roughness_map", "metallic_map", "has_roughness_map",
    "has_metallic_map", "triplanar_on", "triplanar_scale",
    "triplanar_blend", "proc_on", "proc_kind", "proc_detail",
    "proc_scale", "proc_distortion", "proc_bump", "proc_offset",
    "proc_color_a", "proc_color_b", "proc_rough", "proc_metal")
_PLAIN_UNIFORMS = (
    "sun_matrix", "camera_matrix", "light_dir", "light_color",
    "horizon", "power", "ambient", "fog_density", "shadows_on",
    "shadow_map", "mirror_map", "mirror_enabled", "surface_time",
    "plane_z", "viewport_px", "caster_slope_map", "eye",
    "mirror_pass", "shadow_min_map", "shadow_earlyout",
    "caster_depth_map", "shadow_size_f", "shadow_unscale",
    "shadow_valid_range", "shadow_inv_size", "shadow_grad_u",
    "shadow_grad_v", "shadow_grad_w", "shadow_grad_k")


class LinearCoreRenderer:
    """Ashen Core Renderer re-targeted to a linear RGBA16F framebuffer.

    Usage::

        with LinearCoreRenderer(1280, 720) as lin:
            frame = lin.render_linear(scene, camera)
        frame["beauty"]            # HxWx4 float32 scene-linear HDR
        frame["mirror_capture"]    # half-res linear reflection capture
        frame["scene_capture"]     # linear transmission capture
    """

    def __init__(self, width: int = 1280, height: int = 720,
                 shadow_size: int = 1024):
        self.width, self.height = int(width), int(height)
        self.shadow_size = int(shadow_size)
        self.renderer = None

    def __enter__(self):
        import moderngl as gl
        from importlib.resources import files
        from ashen_core.renderer import Renderer, _uniforms

        os.environ.setdefault("ASHEN_RUST_PACK", "0")
        r = Renderer(self.width, self.height,
                     shadow_size=self.shadow_size, samples=1)
        self.renderer = r
        ctx = r.ctx
        shaders = files("ashen_core").joinpath("shaders")

        def program(stem, frag_text, defines=()):
            vertex = shaders.joinpath(stem + ".vert").read_text()
            head, sep, body = frag_text.partition("#version 330\n")
            extra = "".join(f"#define {d}\n" for d in defines)
            extra += "#define ASHEN_FULL_RANGE\n"
            try:
                return r._keep(ctx.program(
                    vertex_shader=vertex,
                    fragment_shader=head + "#version 400\n"
                    "#define ASHEN_GATHER\n" + extra + body))
            except Exception:
                return r._keep(ctx.program(
                    vertex_shader=vertex,
                    fragment_shader=head + sep + extra + body))

        surface_frag = patch_surface_linear(
            shaders.joinpath("surface.frag").read_text())
        plain_frag = patch_plain_linear(
            shaders.joinpath("plain.frag").read_text())
        sky_frag = patch_sky_linear(
            shaders.joinpath("sky.frag").read_text())
        r.surface = program("surface", surface_frag)
        r.plain = program("plain", plain_frag)
        r.plain_nomirror = program("plain", plain_frag, ("ASHEN_NO_MIRROR",))
        r.sky = program("sky", sky_frag)
        r.background = r._keep(ctx.vertex_array(r.sky, []))
        r._u_surface = _uniforms(r.surface, _SURFACE_UNIFORMS)
        r._u_plain = _uniforms(r.plain, _PLAIN_UNIFORMS)
        r._u_plain_nomirror = _uniforms(r.plain_nomirror, _PLAIN_UNIFORMS)
        r._u_sky = _uniforms(r.sky, ("inverse_camera", "eye", "light_dir",
                                     "zenith", "horizon", "sun_disc_on"))
        r._gpu_cache.clear()

        def float_target(size, mipmaps=False):
            tex = r._keep(ctx.texture(size, 4, dtype="f2"))
            tex.repeat_x = tex.repeat_y = False
            tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR) if mipmaps \
                else (gl.LINEAR, gl.LINEAR)
            depth = r._keep(ctx.depth_renderbuffer(size))
            return tex, r._keep(ctx.framebuffer([tex], depth))

        # Beauty: target is resolved (samples=1), both names one FBO.
        self.linear_texture, target = float_target((self.width, self.height))
        r.target = r.resolved = target
        r._ms_texture = None
        # Mirror capture (half res, as stock) + transmission capture,
        # pre-created float so Renderer.render never allocates uint8 ones.
        mirror_size = (max(1, self.width // 2), max(1, self.height // 2))
        r.mirror_texture, r.mirror_target = float_target(mirror_size)
        r.scene_texture, r.scene_target = float_target(
            (self.width, self.height), mipmaps=True)
        return self

    def __exit__(self, *exc):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    @property
    def device(self):
        return {k: str(v) for k, v in self.renderer.device.items()}

    @staticmethod
    def _read(framebuffer) -> np.ndarray:
        w, h = framebuffer.size
        raw = framebuffer.read(components=4, dtype="f2")
        img = np.frombuffer(raw, dtype="<f2").reshape(h, w, 4)
        return np.ascontiguousarray(img[::-1], dtype=np.float32)

    def render_linear(self, scene, camera) -> dict[str, Any]:
        if self.renderer is None:
            raise GraphError("LinearCoreRenderer used outside `with`.")
        # Stock render drives shadow/mirror/transmission/main passes into
        # the float targets; its uint8 readback is a clamped preview and
        # is deliberately discarded.
        self.renderer.render(scene, camera)
        return {
            "beauty": self._read(self.renderer.target),
            "mirror_capture": self._read(self.renderer.mirror_target),
            "scene_capture": self._read(self.renderer.scene_target),
            "device": self.device,
            "renderer_stats": dict(self.renderer.stats),
        }


# --------------------------------------------------------------------------
# Hero scene + one-graph A16 run
# --------------------------------------------------------------------------


def _sphere(radius, rows=25, sides=48):
    from ashen_core.geometry import lathe
    profile = []
    for i in range(rows):
        a = math.pi * i / (rows - 1)
        profile.append((max(radius * math.sin(a), 0.001),
                        radius * (1.0 - math.cos(a))))
    return lathe(profile, sides=sides)


def hero_scene():
    """Scene exercising every leg: HDR sky/sun, fog towers, transmission
    glass over an emissive core, mirror floor, alpha panel, emissive bars.

    Returns (scene, camera, names, material_labels, aov_values,
    emission, transmission) with names in scene-object order.
    """
    from ashen_core import Camera, Material, Scene, Sun
    from ashen_core.geometry import box, cylinder, ring

    scene = Scene(
        sun=Sun(direction=(-0.38, 0.52, 0.76), power=3.2,
                color=(1.0, 0.82, 0.62)),
        ambient=0.25, fog=0.018,
        horizon=(0.18, 0.28, 0.38), zenith=(0.02, 0.07, 0.28),
        reflection_z=0.0, surface_time=0.7)
    add = scene.add
    add(box(20, 16, 0.3), Material("#16202a", roughness=0.18, metallic=0.35, grain=0.25,
                                   reflection=0.88),
        position=(0, 1.0, -0.3), casts_shadow=False)          # mirror_floor
    add(box(1.6, 1.2, 6.5), Material("#2a4a63", roughness=0.85, grain=0.45),
        position=(-4.6, 6.5, 0))                              # tower_left
    add(box(2.0, 1.4, 8.0), Material("#5e3d28", roughness=0.85, grain=0.45),
        position=(0.4, 8.0, 0))                               # tower_centre
    add(box(1.5, 1.2, 5.2), Material("#256355", roughness=0.85, grain=0.45),
        position=(4.8, 6.2, 0))                               # tower_right
    add(cylinder(1.7, 0.45, sides=56),
        Material("#7d838c", roughness=0.6, metallic=0.2, grain=0.35),
        position=(0, 0, 0))                                   # plinth
    add(_sphere(0.62), Material("#e8c04a", roughness=0.3, metallic=0.85, grain=0.12),
        position=(-2.35, -0.75, 0.0))                         # gold_orb
    add(_sphere(0.5), Material("#c0272d", roughness=0.25, metallic=0.0, grain=0.12),
        position=(2.4, -0.6, 0.0))                            # red_orb
    add(_sphere(0.52), Material("#1a0d02", roughness=0.4,
                                emissive="#ff7a1a", emissive_strength=7.0),
        position=(0, 0, 1.03))                                # emissive_core
    add(_sphere(1.08), Material("#ffffff", roughness=0.06, metallic=0.0,
                                transmission=0.96, ior=1.5, thickness=1.2,
                                attenuation_color="#7fd4ff"),
        position=(0, 0, 0.47))                                # glass_orb
    add(ring(1.65, 0.07, segments=96, sides=14),
        Material("#02141a", roughness=0.3, emissive="#19d3ff",
                 emissive_strength=3.0),
        position=(0, 0, 1.55), rotation=(90, 0, 0))           # cyan_ring
    add(box(0.22, 0.18, 3.2), Material("#111111", emissive="#ff3d9a",
                                       emissive_strength=2.6),
        position=(-3.4, 1.6, 0))                              # bar_left
    add(box(0.22, 0.18, 3.2), Material("#111111", emissive="#3da9ff",
                                       emissive_strength=2.6),
        position=(3.4, 1.6, 0))                               # bar_right
    add(box(1.5, 0.06, 2.4), Material("#19d3ff", roughness=0.15, alpha=0.35,
                                      alpha_mode="blend"),
        position=(-2.9, 0.9, 0.4), rotation=(0, 0, 18))        # alpha_panel
    names = ["mirror_floor", "tower_left", "tower_centre", "tower_right",
             "plinth", "gold_orb", "red_orb", "emissive_core", "glass_orb",
             "cyan_ring", "bar_left", "bar_right", "alpha_panel"]
    labels = {"mirror_floor": "mirror", "tower_left": "stone",
              "tower_centre": "stone", "tower_right": "stone",
              "plinth": "stone", "gold_orb": "metal", "red_orb": "gloss",
              "emissive_core": "emissive", "glass_orb": "glass",
              "cyan_ring": "emissive", "bar_left": "emissive",
              "bar_right": "emissive", "alpha_panel": "glass"}
    aov_values = {
        "heat": {"emissive_core": 1.0, "cyan_ring": 0.7, "bar_left": 0.8,
                 "bar_right": 0.8, "glass_orb": 0.25},
        "tint": {"gold_orb": (1.0, 0.75, 0.1), "red_orb": (1.0, 0.1, 0.1),
                 "glass_orb": (0.2, 0.7, 1.0),
                 "emissive_core": (1.0, 0.45, 0.05)},
        "roughness_proxy": {"mirror_floor": 0.18, "glass_orb": 0.06,
                            "plinth": 0.6, "tower_centre": 0.85},
    }
    emission = {"emissive_core": ("#ff7a1a", 7.0),
                "cyan_ring": ("#19d3ff", 3.0),
                "bar_left": ("#ff3d9a", 2.6), "bar_right": ("#3da9ff", 2.6)}
    transmission = {"glass_orb": 0.96}
    camera = Camera.look_at((4.6, -7.8, 3.4), (0, 0.6, 1.5), fov=42)
    return scene, camera, names, labels, aov_values, emission, transmission


@dataclass
class A16Result:
    display: np.ndarray                 # HxWx3 uint8, AgX applied once
    linear: np.ndarray                  # HxWx3 float32 scene-linear beauty
    graded_linear: np.ndarray           # HxWx3 float64 after linear grade
    aovs: dict = field(default_factory=dict)
    crypto_object: Any = None
    crypto_material: Any = None
    passes: Any = None
    core: dict = field(default_factory=dict)
    alignment: dict = field(default_factory=dict)
    graph_report: dict = field(default_factory=dict)
    width: int = 0
    height: int = 0

    def stats(self) -> dict:
        lin = self.linear.astype(np.float64)
        return {
            "size": [self.width, self.height],
            "linear_max_rgb": [round(float(v), 3)
                               for v in lin.reshape(-1, 3).max(axis=0)],
            "linear_mean_rgb": [round(float(v), 4)
                                for v in lin.reshape(-1, 3).mean(axis=0)],
            "linear_hdr_pixels_over_1": int((lin > 1).any(axis=2).sum()),
            "linear_hdr_frac": round(float((lin > 1).any(axis=2).mean()), 4),
            "display_unique_colours": int(
                len(np.unique(self.display.reshape(-1, 3), axis=0))),
            "display_clipped_frac": round(
                float((self.display.max(axis=2) >= 254).mean()), 4),
            "display_black_frac": round(
                float((self.display.max(axis=2) <= 4).mean()), 4),
            "mirror_capture_max": round(
                float(self.core["mirror_capture"][..., :3].max()), 3),
            "scene_capture_max": round(
                float(self.core["scene_capture"][..., :3].max()), 3),
            "custom_aovs": {k: {"shape": list(np.asarray(v).shape),
                                "max": round(float(np.asarray(v).max()), 3),
                                "nonzero_px": int(
                                    (np.abs(np.asarray(v)).max(axis=-1)
                                     > 1e-6).sum())
                                if np.asarray(v).ndim == 3 else int(
                                    (np.abs(np.asarray(v)) > 1e-6).sum())}
                            for k, v in self.aovs.items()},
            "crypto_object_names": self.crypto_object.names,
            "crypto_material_names": self.crypto_material.names,
            "alignment": self.alignment,
            "graph": self.graph_report,
            "device": self.core.get("device", {}),
        }


def run_a16_graph(scene, camera, names, labels, aov_values, emission,
                  transmission, width: int = 1280, height: int = 720,
                  budget: Optional[Budget] = None,
                  exposure: float = 0.0,
                  allow_occluded: Sequence[str] = ()) -> A16Result:
    """Execute the whole A16 graph once; budget enforced, AgX once."""
    try:
        import cryptomatte as crypto_mod
        import passes as passes_mod
    except ImportError:  # package import
        from . import cryptomatte as crypto_mod  # type: ignore
        from . import passes as passes_mod  # type: ignore

    graph = Graph(budget)

    def core_node(_inputs):
        with LinearCoreRenderer(width, height) as lin:
            return lin.render_linear(scene, camera)

    def passes_node(_inputs):
        result = passes_mod.render_passes(
            (scene, camera), width=width, height=height,
            passes=["color", "depth", "object_id", "material_id"],
            names=list(names), emission=emission,
            transmission=transmission, material_labels=labels,
            aov_values=aov_values)
        crypto_obj = crypto_mod.cryptomatte_from_passes(result, levels=2)
        crypto_mat = crypto_mod.cryptomatte_from_passes(
            result, kind="material", labels=labels, levels=1)
        return {"result": result, "crypto_object": crypto_obj,
                "crypto_material": crypto_mat,
                "matte_hero": crypto_obj.matte(
                    [n for n in ("glass_orb", "emissive_core")
                     if n in crypto_obj.names]
                    or crypto_obj.names[:1])}

    def alignment_node(inputs):
        core, pas = inputs["core_linear"], inputs["passes_aov_crypto"]
        result = pas["result"]
        mattes = {n: pas["crypto_object"].matte(n)
                  for n in ("glass_orb", "emissive_core", "gold_orb")
                  if n in pas["crypto_object"].names}
        return validate_alignment(
            core["beauty"][..., :3], result.object_id, list(names),
            result.extra_aovs, mattes, allow_occluded=allow_occluded)

    def grade_node(inputs):
        core, pas = inputs["core_linear"], inputs["passes_aov_crypto"]
        linear = core["beauty"][..., :3].astype(np.float64)
        heat = pas["result"].extra_aovs.get("heat")
        return matte_aov_grade(linear, pas["matte_hero"], heat_aov=heat)

    def bloom_node(inputs):
        return bloom_linear(inputs["matte_aov_grade"],
                            threshold=1.0, strength=0.35, radius=12)

    def agx_node(inputs):
        display = agx_array(inputs["linear_bloom"], exposure=exposure)
        return (np.clip(display, 0, 1) * 255).round().astype(np.uint8)

    graph.add("core_linear", [], core_node, kind="gl_rgba16f")
    graph.add("passes_aov_crypto", [], passes_node, kind="cpu_aov_crypto")
    graph.add("alignment", ["core_linear", "passes_aov_crypto"],
              alignment_node, kind="validate")
    graph.add("matte_aov_grade", ["core_linear", "passes_aov_crypto"],
              grade_node, kind="linear_grade")
    graph.add("linear_bloom", ["matte_aov_grade"], bloom_node,
              kind="linear_grade")
    graph.add("agx_display", ["linear_bloom"], agx_node, kind="view")
    out = graph.execute(["alignment", "agx_display"])
    core, pas = out["core_linear"], out["passes_aov_crypto"]
    return A16Result(
        display=out["agx_display"],
        linear=np.ascontiguousarray(core["beauty"][..., :3]),
        graded_linear=out["linear_bloom"],
        aovs=dict(pas["result"].extra_aovs),
        crypto_object=pas["crypto_object"],
        crypto_material=pas["crypto_material"],
        passes=pas["result"], core=core, alignment=out["alignment"],
        graph_report=graph.report, width=width, height=height)


def describe() -> dict:
    return {
        "graph": ["core_linear (GL RGBA16F: surface+sky+fog+"
                  "transmission+mirror, all scene-linear)",
                  "passes_aov_crypto (same scene/camera: ids, depth, "
                  "custom AOVs, object+material cryptomatte)",
                  "alignment (numeric validation)",
                  "matte_aov_grade (cryptomatte + heat AOV, in linear)",
                  "linear_bloom (HDR threshold 1.0, in linear)",
                  "agx_display (exactly one AgX)"],
        "api": ["LinearCoreRenderer(w,h).render_linear(scene,camera)",
                "run_a16_graph(scene,camera,names,labels,aov_values,"
                "emission,transmission,width=1280,height=720,budget=...)",
                "Graph(Budget(...)).add(name,inputs,fn).execute([...])",
                "patch_surface_linear/patch_plain_linear/"
                "patch_sky_linear(shader_text)",
                "agx_array(linear_hxw3, exposure=stops)"],
        "limits": "AOV/cryptomatte node is CPU raster of same scene/"
                  "camera (Core vertex format has no object id); "
                  "alignment validated numerically. GL samples=1.",
        "example": "scene,cam,names,labels,aovs,em,tr = hero_scene(); "
                   "r = run_a16_graph(scene,cam,names,labels,aovs,em,tr); "
                   "r.display, r.linear, r.aovs['heat'], "
                   "r.crypto_object.matte('glass_orb')",
    }
