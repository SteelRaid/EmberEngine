"""ashen_easy -- one-call, self-fixing scene builder over Ashen Core.

Golden path (start here, docs in GOLDEN.md):

    from ashen_easy import make_scene, make_video, check, preview, help
    spec = {"lighting": "sunset", "items": [
        {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1], "color": "gold"}]}
    assert check(spec)["ok"]
    scene, camera = make_scene(spec)        # dict | list | JSON | .json path
    make_video(spec, "shot.mp4", seconds=2, fps=12, move="orbit")

Advanced submodules are exported lazily (PEP 562), so importing the
golden path does not load them (or the Rust scatter lib) until used:
``from ashen_easy import sss_advanced, volumetrics, fbx_io,
rust_scatter`` loads each on first access.  Their names stay module-scoped on purpose -- flattening would
collide (e.g. ``volumetrics.make_material``/``MATERIAL_PRESETS`` vs the
golden-path ones).  Full module map: CHEAT_SHEET.md section 8.
"""
import importlib as _importlib
from .golden import (
    check,
    describe,
    fix_spec,
    help,
    help_easy,
    load_spec,
    make_video,
    preview,
)
from .golden import make_scene
from .scene_graph import (
    IndexedMesh,
    MaterialSlot,
    SceneCollection,
    SceneGraph,
    SceneObject,
    Transform,
    box_mesh,
    cylinder_mesh,
    plane_mesh,
    sphere_mesh,
)
from .modifiers import MODIFIER_TYPES, Modifier
from .text3d import (
    Font,
    TextMesh,
    TextObject,
    available_fonts,
    find_font,
    load_font,
    text_mesh,
    text_object,
)
from .mesh_ops import (
    MeshOpError,
    boolean,
    is_closed,
    manifold_report,
    mesh_volume,
    remesh,
    subdivide,
)
from .scene_easy import (
    COLORS,
    LIGHTING_PRESETS,
    MATERIAL_PRESETS,
    SHAPES,
    VIEW_PRESETS,
    EasyError,
    EasyScene,
    cheat_sheet,
    make_camera,
    make_material,
    preset_scene,
    render_png,
)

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
]

_LAZY_MODULES = frozenset(
    {"sss_advanced", "volumetrics", "fbx_io", "rust_scatter"})


def __getattr__(name):
    if name in _LAZY_MODULES:
        module = _importlib.import_module(f".{name}", __name__)
        globals()[name] = module  # cache: later access skips __getattr__
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
