"""ashen_easy -- one-call, self-fixing scene builder over Ashen Core.

Golden path (start here, docs in GOLDEN.md):

    from ashen_easy import make_scene, make_video, check, preview, help
    spec = {"lighting": "sunset", "items": [
        {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1], "color": "gold"}]}
    assert check(spec)["ok"]
    scene, camera = make_scene(spec)        # dict | list | JSON | .json path
    make_video(spec, "shot.mp4", seconds=2, fps=12, move="orbit")

Every export is lazy (PEP 562, wave27 RAM): ``import ashen_easy``
loads no submodule at all -- not golden/scene_easy (which pull the
core scene/geometry stack and numpy), not text3d/mesh_ops/modifiers,
not the advanced submodules.  Each name loads its owning submodule
on first access and is cached in the package namespace, so
``from ashen_easy import make_scene``, ``ashen_easy.make_scene`` and
``from ashen_easy import *`` behave exactly as before; only the
import-time RAM changes (measured in proof/wave27_ram.json).
Advanced submodule names stay module-scoped on purpose -- flattening
would collide (e.g. ``volumetrics.make_material``/``MATERIAL_PRESETS``
vs the golden-path ones).  Full module map: CHEAT_SHEET.md section 8.
"""
import importlib as _importlib

__all__ = [
    "COLORS", "LIGHTING_PRESETS", "MATERIAL_PRESETS", "SHAPES", "VIEW_PRESETS",
    "EasyError", "EasyScene", "cheat_sheet", "make_camera", "make_material",
    "make_scene", "make_video", "check", "preview", "describe", "help",
    "help_easy", "load_spec", "fix_spec", "preset_scene", "render_png",
    "text_object", "text_mesh", "TextObject", "TextMesh", "Font",
    "find_font", "load_font", "available_fonts",
    "boolean", "remesh", "subdivide", "mesh_volume", "is_closed",
    "manifold_report", "MeshOpError",
    "Modifier", "MODIFIER_TYPES",
    "SceneGraph", "SceneObject", "SceneCollection", "IndexedMesh",
    "MaterialSlot", "Transform", "box_mesh", "plane_mesh",
    "cylinder_mesh", "sphere_mesh",
    # Lazy advanced submodules (loaded on first access, see __getattr__).
    "sss_advanced", "volumetrics", "fbx_io", "rust_scatter",
    "fluid_volume", "volumes", "vdb_io",
    "pbr_raster", "raster_scene", "raster_hero", "lightprobes",
    "perf_render", "recovery",
    # Phase 6 production: stable-API registry + plugin system (lazy).
    "api_stability", "plugins", "infra", "__version__", "API_VERSION",
    # AI-native: agent memory + frame metrics + self-correction (lazy).
    "ai_native",
    # Wave26 SDK: typed builder/client + JSON schema/protocol (lazy).
    "sdk", "scene_schema",
    # Wave26 AI sim control + digital twin (lazy).
    "ai_twin",
    # Wave26 AI director: shot planning/env/film/procedural world (lazy).
    "ai_director",
    # A17-3 unified runtime external-library registry (lazy).
    "extlib",
    # Wave33/34 unified agent loop: module + entry points (lazy).
    "agent_runtime", "AgentSession", "AgentPolicy", "AgentRuntimeError",
    "roadmap_audit", "verify_transcript",
]

# Export name -> owning submodule.  Loaded on first access only.
_LAZY_ATTRS = {}
for _mod, _names in (
    ("api_stability", ("API_VERSION", "__version__")),
    ("golden", ("check", "describe", "fix_spec", "help", "help_easy",
                "load_spec", "make_scene", "make_video", "preview")),
    ("scene_graph", ("IndexedMesh", "MaterialSlot", "SceneCollection",
                     "SceneGraph", "SceneObject", "Transform", "box_mesh",
                     "cylinder_mesh", "plane_mesh", "sphere_mesh")),
    ("modifiers", ("MODIFIER_TYPES", "Modifier")),
    ("text3d", ("Font", "TextMesh", "TextObject", "available_fonts",
                "find_font", "load_font", "text_mesh", "text_object")),
    ("mesh_ops", ("MeshOpError", "boolean", "is_closed",
                  "manifold_report", "mesh_volume", "remesh", "subdivide")),
    ("agent_runtime", ("AgentPolicy", "AgentRuntimeError", "AgentSession",
                       "roadmap_audit", "verify_transcript")),
    ("scene_easy", ("COLORS", "LIGHTING_PRESETS", "MATERIAL_PRESETS",
                    "SHAPES", "VIEW_PRESETS", "EasyError", "EasyScene",
                    "cheat_sheet", "make_camera", "make_material",
                    "preset_scene", "render_png")),
):
    for _name in _names:
        _LAZY_ATTRS[_name] = _mod
del _mod, _names, _name

_LAZY_MODULES = frozenset(
    {"sss_advanced", "volumetrics", "fbx_io", "rust_scatter",
     "fluid_volume", "volumes", "vdb_io", "pbr_raster",
     "raster_scene", "raster_hero", "lightprobes", "perf_render",
     "api_stability", "plugins", "recovery", "infra", "ai_native",
     "sdk", "scene_schema", "ai_twin", "ai_director", "extlib",
     "agent_runtime"})


def __getattr__(name):
    if name in _LAZY_MODULES:
        module = _importlib.import_module(f".{name}", __name__)
        globals()[name] = module  # cache: later access skips __getattr__
        return module
    owner = _LAZY_ATTRS.get(name)
    if owner is not None:
        value = getattr(_importlib.import_module(f".{owner}", __name__), name)
        globals()[name] = value  # cache: later access skips __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
