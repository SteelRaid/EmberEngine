"""Wave23 easy API probes: Volumes + Raster (Eevee-like), 12 rows.

All 12 were API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL areas
13 (Volumes) and 14 (Raster Rendering) through the wave19 recount,
and none appear in any wave20/21/22 breadth JSON (asserted by the
proof script). Baseline breadth 608 (wave22 checkpoint) -> 620
candidate if all 12 flip; other wave23 slots excluded.

One call per row, plain dicts out (JSON-serialisable)::

    from ashen_easy.wave23_volumes_raster import run_all, ROWS
    report = run_all()
    assert report["checks_all_true"]

Every probe runs the real volumes.py / scene_easy.py / materials.py /
cli_easy.py API on small grids and raises on mismatch. Existing API
only; no shared file edited. CHECKLIST-FINAL NOT edited. Local only.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

try:  # package import (contrib/ on sys.path)
    from . import cli_easy as _cli
    from . import materials as _m
    from . import scene_easy as _se
    from . import volumes as _V
except ImportError:  # standalone beside the modules
    import cli_easy as _cli  # type: ignore
    import materials as _m  # type: ignore
    import scene_easy as _se  # type: ignore
    import volumes as _V  # type: ignore

__all__ = ["ROWS", "run_all", "boundary_clamp", "diffusion_conserves",
           "dissipation_decay", "wind_moves", "hot_rises_cold_not",
           "campfire_chimney_emitters", "render_png_path",
           "renderer_missing_explains", "flag_map_construct",
           "rigs_construct_scene", "preview_counts_plan",
           "preview_writes_nothing"]

# (parent, sub-feature, parent tally if flipped, api, named test)
ROWS = [
    ("Voxel volume core", "boundary clamp", "2/6 -> 3/6",
     "Volume.sample/_clamp", "test_wave23_boundary_clamp"),
    ("Volume step solver", "diffusion conserves", "0/6 -> 1/6",
     "Volume.step/stats", "test_wave23_diffusion_conserves"),
    ("Volume step solver", "dissipation decay", "1/6 -> 2/6",
     "Volume.step/stats", "test_wave23_dissipation_decay"),
    ("Volume step solver", "wind moves", "2/6 -> 3/6",
     "Volume(wind=)/stats", "test_wave23_wind_moves"),
    ("Volume step solver", "hot rises cold not", "3/6 -> 4/6",
     "Volume.puff/step", "test_wave23_hot_rises_cold_not"),
    ("Volume presets", "campfire chimney emitters", "1/6 -> 2/6",
     "campfire/chimney_smoke", "test_wave23_campfire_chimney_emitters"),
    ("Raster render PNG", "render_png path", "0/6 -> 1/6",
     "scene_easy.render_png", "test_wave23_render_png_path"),
    ("Raster render PNG", "renderer missing explains", "1/6 -> 2/6",
     "scene_easy.render_png", "test_wave23_renderer_missing_explains"),
    ("Raster materials shading", "flag map construct", "3/6 -> 4/6",
     "materials.flag_palette/country_fills/map_material",
     "test_wave23_flag_map_construct"),
    ("Raster materials shading", "rigs construct scene", "4/6 -> 5/6",
     "materials.list_rigs/light_rig.to_scene",
     "test_wave23_rigs_construct_scene"),
    ("Preview render", "preview counts plan", "0/6 -> 1/6",
     "cli_easy.preview_spec", "test_wave23_preview_counts_plan"),
    ("Preview render", "preview writes nothing", "1/6 -> 2/6",
     "cli_easy.main preview", "test_wave23_preview_writes_nothing"),
]

GOOD = {
    "name": "shot", "lighting": "sunset", "ground": "sand",
    "camera": {"view": "hero", "distance": 10},
    "width": 800, "height": 600, "output": "out.png",
    "items": [
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta",
         "name": "plinth"},
        {"shape": "sphere", "radius": 0.5, "at": [0, 0, 1],
         "material": "gold"},
        {"shape": "column", "height": 3, "at": [3, 0, 0]},
    ],
}


def _small(**kw):
    kw.setdefault("size", (4.0, 4.0, 4.0))
    kw.setdefault("resolution", (12, 12, 12))
    return _V.Volume(**kw)


def _slice(v, z=2.0):
    return [[round(float(c), 4) for c in row] for row in v.slice_z(z)]


def _core_scene():
    """Real Ashen Core scene.py (Material/Sun/Scene), loaded by path."""
    root = Path(__file__).resolve().parents[2]
    path = root / "Ashen Core" / "src" / "ashen_core" / "scene.py"
    if not path.exists():
        raise RuntimeError(f"Ashen Core scene.py not found at {path}")
    spec = importlib.util.spec_from_file_location(
        "ashen_core_scene_wave23", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def boundary_clamp() -> dict[str, Any]:
    closed = _small(boundary="closed")
    closed.fill(0.7)
    opened = _small(boundary="open")
    opened.fill(0.7)
    m = {"fill": 0.7,
         "closed_centre": closed.sample((0, 0, 2)),
         "closed_edge": closed.sample((2, 0, 2)),
         "closed_far_outside": closed.sample((50, 0, 2)),
         "open_far_outside": opened.sample((50, 0, 2)),
         "slice": _slice(closed)}
    assert abs(m["closed_far_outside"] - 0.7) < 1e-6, m
    assert abs(m["closed_edge"] - 0.7) < 1e-6, m
    assert m["open_far_outside"] == 0.0, m
    return m


def diffusion_conserves() -> dict[str, Any]:
    v = _small(boundary="closed", diffusion=0.05, dissipation=0.0,
               buoyancy=0.0, turbulence=0.0)
    v.puff((0, 0, 2), radius=0.5, density=2.0)
    before = v.stats()
    slice_before = _slice(v)
    for _ in range(24):
        v.step(1 / 24)
    after = v.stats()
    m = {"steps": 24,
         "total_before": round(before.total_density, 4),
         "total_after": round(after.total_density, 4),
         "max_before": round(before.max_density, 4),
         "max_after": round(after.max_density, 4),
         "sample_x1_after": round(v.sample((1.0, 0, 2)), 4),
         "slice_before": slice_before, "slice": _slice(v)}
    assert after.max_density < before.max_density, m
    assert abs(after.total_density - before.total_density) < 0.02, m
    assert m["sample_x1_after"] > 0.0, m
    return m


def dissipation_decay() -> dict[str, Any]:
    v = _small(diffusion=0.0, dissipation=0.8, cooling=1.5,
               buoyancy=0.0, turbulence=0.0)
    v.puff((0, 0, 2), radius=1.0, density=1.0, temperature=1200.0)
    peak_d, peak_t = v.stats().max_density, v.stats().max_temperature
    v.step(1.0)
    s = v.stats()
    m = {"peak_density": round(peak_d, 4),
         "density_after_1s": round(s.max_density, 4),
         "peak_temperature_K": round(peak_t, 1),
         "temperature_after_1s_K": round(s.max_temperature, 1),
         "ambient_K": v.ambient, "slice": _slice(v)}
    assert s.max_density < peak_d * 0.6, m
    assert v.ambient < s.max_temperature < peak_t, m
    return m


def wind_moves() -> dict[str, Any]:
    v = _small(wind=(1.5, 0, 0), diffusion=0.0, dissipation=0.0,
               buoyancy=0.0, turbulence=0.0)
    v.puff((-1, 0, 2), radius=0.6, density=1.0)
    x0 = v.stats().centroid[0]
    for _ in range(24):
        v.step(1 / 24)
    x1 = v.stats().centroid[0]
    m = {"wind": [1.5, 0, 0], "steps": 24,
         "centroid_x_before": round(x0, 4),
         "centroid_x_after": round(x1, 4),
         "moved": round(x1 - x0, 4), "slice": _slice(v)}
    assert x1 > x0 + 0.5, m
    return m


def hot_rises_cold_not() -> dict[str, Any]:
    def run(temperature):
        v = _small(diffusion=0.002, dissipation=0.0, turbulence=0.0)
        v.puff((0, 0, 1), radius=0.6, density=1.0,
               temperature=temperature)
        for _ in range(24):
            v.step(1 / 24)
        return v
    hot, cold = run(1100.0), run(293.15)
    hz, cz = hot.stats().centroid[2], cold.stats().centroid[2]
    m = {"steps": 24, "hot_centroid_z": round(hz, 4),
         "cold_centroid_z": round(cz, 4),
         "rise_gap": round(hz - cz, 4),
         "slice_hot": _slice(hot, 2.0), "slice_cold": _slice(cold, 1.0)}
    assert hz > cz + 0.3, m
    return m


def campfire_chimney_emitters() -> dict[str, Any]:
    fire = _V.campfire()
    chimney = _V.chimney_smoke(seed=1)
    chimney.prewarm(2.0)
    cent = chimney.stats().centroid
    m = {"campfire_emitters": [
             {"position": list(e.position), "rate": e.rate,
              "temperature_K": e.temperature} for e in fire.emitters],
         "chimney_emitters": len(chimney.emitters),
         "chimney_centroid_after_2s": [round(c, 4) for c in cent],
         "slice": _slice(chimney, 1.0)}
    assert len(fire.emitters) == 2, m
    assert cent[0] > 0.3, m  # bent downwind
    return m


def _error(fn) -> str:
    try:
        fn()
    except Exception as exc:  # EasyError expected
        return f"{type(exc).__name__}: {exc}"
    raise AssertionError("expected an error, call succeeded")


def render_png_path() -> dict[str, Any]:
    jpg = _error(lambda: _se.render_png(_se.make_scene([]), "shot.jpg"))
    bad = _error(lambda: _se.render_png("nope", "shot.png"))
    m = {"jpg_rejected": jpg, "bad_input_rejected": bad,
         "valid_suffix": ".png"}
    assert ".png" in jpg and "shot.jpg" in jpg, m
    assert "(scene, camera)" in bad, m
    return m


def renderer_missing_explains() -> dict[str, Any]:
    scene, camera = _se.make_scene([])
    try:
        import moderngl  # noqa: F401
        present = True
    except ImportError:
        present = False
    err = "" if present else _error(
        lambda: _se.render_png((scene, camera), "shot.png"))
    m = {"moderngl_present": present,
         "scene_type": type(scene).__name__,
         "camera_type": type(camera).__name__,
         "error": err}
    if not present:
        assert "moderngl" in err, m
        assert "Scene building works without it" in err, m
    return m


def flag_map_construct() -> dict[str, Any]:
    specs = (_m.flag_palette("india") + _m.country_fills(6)
             + [_m.map_material(role) for role in
                ("country", "highlight", "outline", "ocean", "route")])
    scene = _core_scene()
    built = [scene.Material(**spec.kwargs()) for spec in specs]
    m = {"spec_count": len(specs), "constructed": len(built),
         "names": [s.name for s in specs],
         "colors": [s.kwargs()["color"] for s in specs]}
    assert len(specs) == 15 and len(built) == 15, m
    return m


def rigs_construct_scene() -> dict[str, Any]:
    scene = _core_scene()
    rows = []
    for name in _m.list_rigs():
        rig = _m.light_rig(name)
        world = rig.to_scene(scene_cls=scene.Scene, sun_cls=scene.Sun)
        assert world.ambient == rig.ambient, name
        assert world.fog == rig.fog, name
        assert tuple(world.horizon) == rig.horizon, name
        assert tuple(world.zenith) == rig.zenith, name
        assert world.sun.power == rig.sun_power, name
        assert tuple(world.sun.color) == rig.sun_color, name
        rows.append({"name": name, "ambient": rig.ambient,
                     "fog": rig.fog, "sun_power": rig.sun_power,
                     "horizon": list(rig.horizon),
                     "zenith": list(rig.zenith)})
    m = {"rig_count": len(rows), "rigs": rows}
    assert len(rows) == 7, m
    return m


def preview_counts_plan() -> dict[str, Any]:
    p = _cli.preview_spec(GOOD)
    m = {"items": p["items"], "by_shape": p["by_shape"],
         "scene_objects": p["scene_objects"], "bounds": p["bounds"],
         "render": p["render"], "lighting": p["lighting"]}
    assert p["items"] == 3 and p["scene_objects"] == 6, m
    assert p["render"] == {"output": "out.png", "width": 800,
                           "height": 600}, m
    return m


def preview_writes_nothing() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        spec_path = os.path.join(tmp, "scene.json")
        with open(spec_path, "w", encoding="utf-8") as fh:
            json.dump(GOOD, fh)
        before = sorted(os.listdir(tmp))
        cwd = os.getcwd()
        try:
            os.chdir(tmp)
            outs = []
            for argv in (["preview", "--json", spec_path],
                         ["preview", spec_path]):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), \
                        contextlib.redirect_stderr(err):
                    code = _cli.main(argv)
                outs.append({"argv": argv[:-1], "code": code,
                             "stdout_head": out.getvalue()[:160]})
                assert code == 0, err.getvalue()
        finally:
            os.chdir(cwd)
        after = sorted(os.listdir(tmp))
    m = {"files_before": before, "files_after": after,
         "out_png_written": "out.png" in after, "runs": outs}
    assert before == after == ["scene.json"], m
    assert not m["out_png_written"], m
    return m


_PROBES = [boundary_clamp, diffusion_conserves, dissipation_decay,
           wind_moves, hot_rises_cold_not, campfire_chimney_emitters,
           render_png_path, renderer_missing_explains,
           flag_map_construct, rigs_construct_scene,
           preview_counts_plan, preview_writes_nothing]


def run_all() -> dict[str, Any]:
    rows = []
    for (parent, sub, tally, api, test), probe in zip(ROWS, _PROBES):
        rows.append({"parent": parent, "sub_feature": sub,
                     "parent_tally_if_flipped": tally, "api": api,
                     "named_test": test, "metrics": probe(),
                     "prior_status": "API+TEST, NO INSPECTED PROOF"})
    return {"rows": rows, "row_count": len(rows),
            "checks_all_true": len(rows) == 12}
