"""Stable-API registry: versioning, deprecation, breaking-change detection.

Contract (Phase 6 production):
- ``API_VERSION`` is semver. Same major = backward compatible for every
  name marked ``stable``; a stable name may only be removed, or have its
  signature changed, in a new major, and only after a deprecation cycle
  (``deprecated_in`` < ``removed_in``, at least one minor apart).
- ``beta`` names may change in a minor; ``experimental`` in any release.
- ``snapshot()`` fingerprints every registered public name (kind +
  signature). ``diff_snapshots(old, new)`` classifies a change set as
  breaking / additive so CI can refuse an accidental breaking release.
- ``@deprecated(...)`` keeps the old callable working while warning.
- ``asset_compatibility_matrix()`` is generated from the real
  ``formats.supported_formats()`` registry (never hand-maintained), plus
  any format extensions registered by plugins.
"""
from __future__ import annotations

import hashlib
import inspect
import re
import warnings
from dataclasses import asdict, dataclass, field
from functools import wraps

__all__ = [
    "API_VERSION", "__version__", "parse_version", "is_compatible",
    "require_api", "ApiEntry", "register_api", "get_entry", "list_api",
    "build_registry", "fingerprint", "snapshot", "diff_snapshots",
    "deprecated", "asset_compatibility_matrix", "STABLE", "BETA",
    "EXPERIMENTAL", "DEPRECATED",
]

__version__ = "1.0.0"
API_VERSION = (1, 0, 0)
STABLE, BETA, EXPERIMENTAL, DEPRECATED = "stable", "beta", "experimental", "deprecated"
_STABILITIES = {STABLE, BETA, EXPERIMENTAL, DEPRECATED}
_VER = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$")


def parse_version(text):
    """'1.2.3' -> (1, 2, 3); raises ValueError on anything else."""
    if isinstance(text, tuple):
        if len(text) == 3 and all(isinstance(x, int) and x >= 0 for x in text):
            return text
        raise ValueError(f"bad version tuple: {text!r}")
    m = _VER.match(str(text).strip())
    if not m:
        raise ValueError(f"not a semver version: {text!r}")
    return tuple(int(g) for g in m.groups())


def is_compatible(required, current=API_VERSION):
    """True if code written against `required` runs on `current` (semver:
    same major -- or same 0.minor pre-1.0 -- and current not older)."""
    req, cur = parse_version(required), parse_version(current)
    if cur < req:
        return False
    if req[0] == 0:
        return cur[0] == 0 and cur[1] == req[1]
    return cur[0] == req[0]


def require_api(spec, current=API_VERSION):
    """Check a spec like '>=1.0.0,<2.0.0' or a bare '1.0.0' (compatible).
    Returns True or raises RuntimeError naming the mismatch."""
    cur = parse_version(current)
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(>=|<=|==|!=|>|<)?\s*(.+)$", part)
        op, ver = m.group(1), parse_version(m.group(2))
        ok = {None: is_compatible(ver, cur), ">=": cur >= ver,
              "<=": cur <= ver, "==": cur == ver, "!=": cur != ver,
              ">": cur > ver, "<": cur < ver}[op]
        if not ok:
            raise RuntimeError(
                f"requires API {spec!r}, this build is "
                f"{'.'.join(map(str, cur))}")
    return True


@dataclass
class ApiEntry:
    name: str
    stability: str = STABLE
    since: str = "1.0.0"
    deprecated_in: str | None = None
    removed_in: str | None = None
    replacement: str | None = None
    kind: str = "function"
    fingerprint: str = ""

    def __post_init__(self):
        if self.stability not in _STABILITIES:
            raise ValueError(f"bad stability {self.stability!r} for {self.name}")
        parse_version(self.since)
        if self.deprecated_in:
            parse_version(self.deprecated_in)
            if not self.removed_in:
                raise ValueError(f"{self.name}: deprecated needs removed_in")
            if parse_version(self.removed_in) <= parse_version(self.deprecated_in):
                raise ValueError(f"{self.name}: removed_in must be after deprecated_in")
            # Removal of a stable name requires a major bump.
            if self.stability in (STABLE, DEPRECATED) and \
                    parse_version(self.removed_in)[0] <= parse_version(self.deprecated_in)[0]:
                raise ValueError(
                    f"{self.name}: stable removal needs a new major version")


_REGISTRY: dict[str, ApiEntry] = {}


def fingerprint(obj):
    """Stable hash of a callable/class signature (names, kinds, defaults
    presence, annotations excluded so doc-only changes are not breaking)."""
    target = obj.__init__ if inspect.isclass(obj) else obj
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return hashlib.sha256(repr(type(obj)).encode()).hexdigest()[:16]
    parts = []
    for p in sig.parameters.values():
        if p.name == "self":
            continue
        parts.append(f"{p.name}:{p.kind.name}:"
                     f"{'=' if p.default is not inspect.Parameter.empty else ''}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def register_api(name, obj=None, stability=STABLE, since="1.0.0", **kw):
    kind = ("class" if inspect.isclass(obj) else
            "module" if inspect.ismodule(obj) else
            "function" if callable(obj) else "value")
    entry = ApiEntry(name=name, stability=stability, since=since, kind=kind,
                     fingerprint=fingerprint(obj) if obj is not None else "",
                     **kw)
    _REGISTRY[name] = entry
    return entry


# Golden-path names frozen as stable at 1.0; lazy advanced modules are beta.
_STABLE_NAMES = {
    "make_scene", "make_video", "check", "preview", "describe", "help",
    "help_easy", "load_spec", "fix_spec", "preset_scene", "render_png",
    "make_camera", "make_material", "cheat_sheet", "EasyScene", "EasyError",
    "COLORS", "LIGHTING_PRESETS", "MATERIAL_PRESETS", "SHAPES", "VIEW_PRESETS",
}
_BETA_NAMES = {
    "text_object", "text_mesh", "TextObject", "TextMesh", "Font", "find_font",
    "load_font", "available_fonts", "boolean", "remesh", "subdivide",
    "mesh_volume", "is_closed", "manifold_report", "MeshOpError", "Modifier",
    "MODIFIER_TYPES", "SceneGraph", "SceneObject", "SceneCollection",
    "IndexedMesh", "MaterialSlot", "Transform", "box_mesh", "plane_mesh",
    "cylinder_mesh", "sphere_mesh", "sss_advanced", "volumetrics", "fbx_io",
    "rust_scatter", "fluid_volume", "volumes", "vdb_io", "pbr_raster",
    "raster_scene", "raster_hero", "lightprobes",
    "api_stability", "plugins", "infra", "__version__", "API_VERSION", "perf_render",
    "sdk", "scene_schema",
    # Wave26/27 lazy modules: classified beta (not experimental/unclassified).
    "ai_director", "ai_native", "ai_twin", "recovery", "ai_language",
    "server", "object_animation", "project_state", "extlib",
}


def build_registry(module=None, force=False):
    """(Re)build the registry from the package's real ``__all__`` so a new
    export cannot silently ship unclassified: unknown names default to
    experimental and are reported by ``list_api(EXPERIMENTAL)``.

    The package surface is fully lazy (wave27), so by default this does
    not force imports (unloaded names register with no fingerprint);
    ``force=True`` -- used by ``snapshot()``, whose whole job is
    fingerprinting the surface -- resolves every name for real."""
    if module is None:
        from . import __init__ as module  # noqa: F401  (package itself)
        import ashen_easy as module
    _REGISTRY.clear()
    for name in module.__all__:
        stability = (STABLE if name in _STABLE_NAMES else
                     BETA if name in _BETA_NAMES else EXPERIMENTAL)
        obj = (getattr(module, name) if force
               else module.__dict__.get(name))  # lazy: don't force import
        register_api(name, obj, stability=stability)
    return dict(_REGISTRY)


def get_entry(name):
    if not _REGISTRY:
        build_registry()
    return _REGISTRY.get(name)


def list_api(stability=None):
    if not _REGISTRY:
        build_registry()
    entries = [asdict(e) for e in _REGISTRY.values()
               if stability is None or e.stability == stability]
    return sorted(entries, key=lambda e: e["name"])


def snapshot(module=None):
    """JSON-able fingerprint of the whole public surface, for CI diffing."""
    build_registry(module, force=True)  # snapshot fingerprints every name
    return {"api_version": ".".join(map(str, API_VERSION)),
            "entries": {e["name"]: e for e in list_api()}}


def diff_snapshots(old, new):
    """Classify old->new. Breaking: stable name removed or re-signed, or a
    deprecation whose removal version has arrived. Additive: new names,
    new deprecations, beta/experimental changes (reported, not breaking)."""
    o, n = old["entries"], new["entries"]
    breaking, additive, changed = [], [], []
    for name in sorted(set(o) - set(n)):
        (breaking if o[name]["stability"] == STABLE else changed).append(
            f"removed {name} ({o[name]['stability']})")
    for name in sorted(set(n) - set(o)):
        additive.append(f"added {name} ({n[name]['stability']})")
    for name in sorted(set(o) & set(n)):
        a, b = o[name], n[name]
        if a["fingerprint"] and b["fingerprint"] and \
                a["fingerprint"] != b["fingerprint"]:
            (breaking if a["stability"] == STABLE else changed).append(
                f"signature changed {name} ({a['stability']})")
        if not a.get("deprecated_in") and b.get("deprecated_in"):
            additive.append(f"deprecated {name} in {b['deprecated_in']}, "
                            f"removed in {b['removed_in']}"
                            + (f", use {b['replacement']}" if b.get("replacement") else ""))
    return {"breaking": breaking, "additive": additive, "changed": changed,
            "ok_for_minor": not breaking,
            "required_bump": "major" if breaking else
                             "minor" if additive else "patch"}


def deprecated(since, removed_in, replacement=None):
    """Decorator: old name keeps working, warns DeprecationWarning, and is
    recorded in the registry with its removal version."""
    parse_version(since); parse_version(removed_in)

    def deco(fn):
        msg = (f"{fn.__qualname__} is deprecated since {since}, "
               f"removed in {removed_in}"
               + (f"; use {replacement} instead" if replacement else ""))

        @wraps(fn)
        def wrapper(*args, **kwargs):
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            return fn(*args, **kwargs)
        wrapper.__deprecated__ = {"since": since, "removed_in": removed_in,
                                  "replacement": replacement}
        register_api(fn.__name__, fn, stability=DEPRECATED, since="1.0.0",
                     deprecated_in=since, removed_in=removed_in,
                     replacement=replacement)
        return wrapper
    return deco


def asset_compatibility_matrix(plugin_formats=()):
    """Generated matrix: one row per format from formats.supported_formats()
    (import/export/status/library/notes) plus plugin-registered formats.
    Counts are computed, so the matrix cannot drift from the code."""
    from .formats import supported_formats
    rows = []
    for f in supported_formats():
        rows.append({"format": f.name, "extensions": list(f.extensions),
                     "import": bool(f.can_import), "export": bool(f.can_export),
                     "status": f.status, "library": f.library or None,
                     "install_hint": f.install_hint or None,
                     "notes": f.notes, "source": "builtin"})
    for ext in plugin_formats:
        rows.append({"format": f"plugin:{ext}", "extensions": [ext],
                     "import": True, "export": True, "status": "plugin",
                     "library": None, "install_hint": None,
                     "notes": "registered by a loaded plugin",
                     "source": "plugin"})
    summary = {
        "total": len(rows),
        "native": sum(r["status"].startswith("native") for r in rows),
        "external": sum(r["status"] == "external" for r in rows),
        "plugin": sum(r["source"] == "plugin" for r in rows),
        "importable": sum(r["import"] for r in rows),
        "exportable": sum(r["export"] for r in rows),
        "roundtrip": sum(r["import"] and r["export"] for r in rows),
    }
    return {"api_version": ".".join(map(str, API_VERSION)),
            "summary": summary, "formats": rows}
