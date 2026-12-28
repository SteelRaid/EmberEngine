"""Ashen Core public API (lazy, wave27 RAM).

``import ashen_core`` loads nothing heavy: scene/geometry (numpy),
output (Pillow) and renderer (moderngl) each load only when one of
their names is first accessed, then cache in the package namespace.
``from ashen_core import Scene, Renderer`` and attribute access
behave exactly as the eager version did; a scene-building process
that never renders never pays for moderngl/Pillow, and a process
that only imports the package pays for none of it.  No name was
removed -- ``__all__`` is unchanged apart from the fork's existing
ProceduralNode/Texture additions.
"""
import importlib as _importlib

__all__ = ["Camera", "Material", "Mesh", "ProceduralNode", "Scene", "Sun",
           "Texture", "Renderer", "box", "cylinder", "lathe", "prism",
           "ring", "triangles", "render_sequence", "save_png"]

_LAZY_ATTRS = {}
for _mod, _names in (
    ("scene", ("Camera", "Material", "Mesh", "ProceduralNode", "Scene",
               "Sun", "Texture")),
    ("geometry", ("box", "cylinder", "lathe", "prism", "ring", "triangles")),
    ("output", ("render_sequence", "save_png")),
    ("renderer", ("Renderer",)),
):
    for _name in _names:
        _LAZY_ATTRS[_name] = _mod
del _mod, _names, _name


def __getattr__(name):
    owner = _LAZY_ATTRS.get(name)
    if owner is not None:
        value = getattr(_importlib.import_module(f".{owner}", __name__), name)
        globals()[name] = value  # cache: later access skips __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
