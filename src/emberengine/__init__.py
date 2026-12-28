"""EmberEngine: easy 3D filmmaking API for AI agents.

The real API is :mod:`ashen_easy` (shipped in this wheel from
``contrib/ashen_easy``). This shim only exposes the version and lazily
re-exports the golden path, so ``import emberengine`` stays cheap and
never loads the renderer / native accelerators until actually used.
"""
from importlib import import_module as _import_module

try:  # installed distribution metadata is the single version source
    from importlib.metadata import version as _dist_version

    __version__ = _dist_version("emberengine")
except Exception:  # noqa: BLE001 -- source tree, not installed
    __version__ = "0.1.0"

__all__ = ["__version__", "check", "help", "make_scene", "make_video", "preview"]

_GOLDEN = {"make_scene", "make_video", "check", "preview", "help"}


def __getattr__(name):  # PEP 562 lazy re-export of the golden path
    if name in _GOLDEN:
        return getattr(_import_module("ashen_easy"), name)
    raise AttributeError(f"module 'emberengine' has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
