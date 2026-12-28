"""ashen_easy.extlib -- A17-3 unified runtime external-library registry.

One registry for the real third-party libraries EmberEngine can use
when the user has them installed, and must gracefully do without when
they do not:

    assimp    Blend/FBX/... import + exporters        (BSD-3)
    pxr       OpenUSD binary USDC read/write           (Modified Apache-2.0)
    oidn      Intel Open Image Denoise                 (Apache-2.0)
    openvdb   sparse volume grids                      (MPL-2.0)
    embree    Intel ray-tracing kernels                (Apache-2.0)
    alembic   Alembic C++ Ogawa/HDF5 .abc              (BSD-3)
    openexr   OpenEXR HDR images (Imath dependency)    (BSD-3)
    blender   Blender headless (bpy): modern .blend,   (GPL-3.0)
              Alembic/FBX/USDC import+export

Wave34 (frozen set FBX/Alembic/Blend/USDC): assimp's Blend importer
only reads pre-2.8 uncompressed DNA -- a modern zstd-compressed
.blend fails there (measured).  Blender itself is the portable
route for Blend, and its bundled Alembic C++ is the portable
Alembic route: standalone Alembic has no apt library package and
no PyPI wheel (both ``alembic`` packages are SQLAlchemy), so the
only alternatives were a source build + abc_tool or Blender.
``apt install blender`` / the official tarball needs neither.

Nothing is vendored and nothing is auto-installed.  Vendoring these
would break the 100 MB repo cap many times over (pxr alone measured
~156 MB installed, OIDN ~107 MB, libopenvdb ~58 MB, libembree4
~28 MB -- see EXTLIB.md); this module ships only discovery + thin
functional shims (kilobytes) and finds *optional system / user
installs at runtime*:

* system library dirs + ``ctypes.util.find_library`` + ``PATH``,
* ``EMBER_EXTLIB_HOME`` / ``EMBER_EXTLIB_SEARCH_PATHS`` (``:``-joined
  prefixes; ``lib/``, ``bin/`` and the prefix itself are searched),
* per-library overrides ``EMBER_EXTLIB_<NAME>_LIB`` / ``_BIN`` /
  ``_HOME`` plus the wave28 names (``EMBER_EXTLIB_ASSIMP_LIB``,
  ``EMBER_EXTLIB_ALEMBIC_TOOL``, ``EMBER_EXTLIB_USD_HOME``,
  ``OIDN_DENOISE_BIN``, ``OIDN_HOME``),
* well-known user installs under ``~/workspace/tools/*`` (OIDN
  tarballs), ``~/workspace/wave27_external`` (pxr/pyassimp pylibs,
  Alembic install + ``abc_tool``) and Blender bundles
  (``~/workspace/*/tools/blender-*/lib`` + its bundled Python, which
  ships ``openvdb``/``OpenEXR`` modules).  These are *discovery
  hints only*: every hit is verified on disk, and absence is normal.

Contract:

* ``detect()`` never raises and imports nothing heavy.  Per library
  it reports ``available``, ``route``, the concrete ``path`` found,
  ``version`` when cheaply known, on-disk ``bytes``, ``capabilities``
  this shim can really drive, and an ``install_hint``.
* ``load(name)`` returns a handle with real functional methods, or
  raises :class:`ExtLibUnavailable` with the install hint.  It never
  substitutes a native parser and calls it the library (native
  parsers live in ``formats.py``/``usd_abc.py``/``vdb_io.py`` and are
  labelled native there).
* ``EMBER_EXTLIB_DISABLE=assimp,pxr`` forces libraries to report
  unavailable (used by tests to prove the graceful path).
* ``register(api)`` plugs into ``ashen_easy.plugins``: each available
  library registers ``importer``/``exporter``/``format`` extensions
  named ``extlib:<name>``; missing ones are logged, not faked.

CLI: ``python -m ashen_easy.extlib [detect|require NAME|selftest]``
(or run this file directly).  Docs + measured proof: ``EXTLIB.md``,
``proof_a17_3_extlib.py`` -> ``proof/a17_3_extlib.json``.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import glob
import importlib
import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["ExtLibUnavailable", "ExtLib", "SPECS", "ALIASES", "detect",
           "require", "load", "available", "describe", "register",
           "PLUGIN", "main"]

HERE = Path(__file__).resolve().parent
HOME = Path.home()


class ExtLibUnavailable(RuntimeError):
    """The real external library is not installed; nothing was faked."""


@dataclass(frozen=True)
class Spec:
    name: str
    title: str
    licence: str
    purpose: str
    lib_patterns: tuple = ()       # shared-library filename globs
    find_library: tuple = ()       # ctypes.util.find_library names
    cli_names: tuple = ()
    python_modules: tuple = ()     # importable in this interpreter
    python_files: tuple = ()       # module dir/file names in a pylibs root
    env_lib: str = ""
    env_bin: str = ""
    env_home: str = ""
    capabilities: tuple = ()
    install_hint: str = ""
    plugin_kinds: tuple = ("importer",)


SPECS: dict[str, Spec] = {s.name: s for s in (
    Spec("assimp", "Assimp", "BSD-3",
         "Blend/FBX/DAE/... import and many exporters",
         lib_patterns=("libassimp.so*", "libassimp*.dylib", "assimp*.dll"),
         find_library=("assimp",), cli_names=("assimp",),
         python_modules=("pyassimp",), python_files=("pyassimp",),
         env_lib="EMBER_EXTLIB_ASSIMP_LIB",
         capabilities=("load_mesh", "export", "extensions",
                       "export_formats"),
         install_hint="apt install libassimp5 assimp-utils "
                      "(pyassimp optional: pip install pyassimp)",
         plugin_kinds=("importer", "exporter", "format")),
    Spec("pxr", "OpenUSD (pxr)", "Modified Apache-2.0",
         "binary USDC/USDZ stage read/write",
         cli_names=("usdcat",),
         python_modules=("pxr",), python_files=("pxr",),
         env_home="EMBER_EXTLIB_USD_HOME",
         capabilities=("load_mesh", "export_mesh"),
         install_hint="pip install usd-core (~156MB installed; "
                      "external only, never vendored under 100MB cap)",
         plugin_kinds=("importer", "exporter", "format")),
    Spec("oidn", "Intel Open Image Denoise", "Apache-2.0",
         "AI denoising of path-traced frames (oidnDenoise)",
         lib_patterns=("libOpenImageDenoise.so*",),
         find_library=("OpenImageDenoise",),
         cli_names=("oidnDenoise", "oidn-denoise"),
         env_bin="OIDN_DENOISE_BIN", env_home="OIDN_HOME",
         capabilities=("denoise", "version"),
         install_hint="install the Intel OIDN release tarball to "
                      "~/workspace/tools/ or PATH, or set "
                      "OIDN_DENOISE_BIN / OIDN_HOME",
         plugin_kinds=("node",)),
    Spec("openvdb", "OpenVDB", "MPL-2.0",
         "sparse volume grids (.vdb)",
         lib_patterns=("libopenvdb.so*", "libopenvdb*.dylib"),
         find_library=("openvdb",),
         python_modules=("openvdb", "pyopenvdb"),
         python_files=("openvdb", "pyopenvdb"),
         capabilities=("initialize", "create_level_set_sphere",
                       "write_grid", "read_grid_info"),
         install_hint="apt install libopenvdb-dev / pip install "
                      "openvdb, or a Blender bundle (its Python "
                      "ships the openvdb module)",
         plugin_kinds=("importer", "exporter", "format")),
    Spec("embree", "Intel Embree", "Apache-2.0",
         "CPU ray-tracing kernels (BVH intersect/occlusion)",
         lib_patterns=("libembree4.so*", "libembree3.so*",
                       "libembree*.dylib"),
         find_library=("embree4", "embree3", "embree"),
         capabilities=("version", "intersect_triangles"),
         install_hint="apt install libembree-dev, the Intel Embree "
                      "release tarball, or a Blender bundle "
                      "(lib/libembree4.so)",
         plugin_kinds=("node",)),
    Spec("alembic", "Alembic C++", "BSD-3",
         "Alembic .abc archives (Ogawa; HDF5 if built that way)",
         lib_patterns=("libAlembic.so*", "libAlembic*.dylib"),
         cli_names=("abc_tool", "ember_abc_tool", "abcecho", "AbcEcho"),
         env_bin="EMBER_EXTLIB_ALEMBIC_TOOL",
         capabilities=("dump", "write_cube", "convert"),
         install_hint="apt install blender (its bundled Alembic "
                      "C++ is the portable route; no source build) "
                      "or build Alembic C++ from source + an "
                      "abc_tool helper and set "
                      "EMBER_EXTLIB_ALEMBIC_TOOL=<tool> "
                      "(pip 'alembic' is SQLAlchemy, NOT this; "
                      "no apt libalembic / PyPI wheel exists)",
         plugin_kinds=("importer", "exporter", "format")),
    Spec("openexr", "OpenEXR", "BSD-3",
         "HDR multi-channel images (.exr), Imath dependency",
         lib_patterns=("libOpenEXRCore.so*", "libOpenEXR.so*",
                       "libOpenEXR*.dylib"),
         find_library=("OpenEXRCore", "OpenEXR"),
         cli_names=("exrinfo", "exrheader"),
         python_modules=("OpenEXR",), python_files=("OpenEXR",),
         capabilities=("version", "read_header", "write_rgb",
                       "read_rgb"),
         install_hint="pip install OpenEXR / apt install "
                      "libopenexr-dev, or a Blender bundle "
                      "(libOpenEXRCore + Python OpenEXR module)",
         plugin_kinds=("importer", "exporter", "format")),
    Spec("blender", "Blender (headless bpy)", "GPL-3.0",
         "modern .blend read/write + Alembic/FBX/USDC/glTF "
         "import/export via real Blender",
         cli_names=("blender",),
         env_bin="EMBER_EXTLIB_BLENDER_BIN",
         env_home="EMBER_EXTLIB_BLENDER_HOME",
         capabilities=("load_blend", "convert", "alembic_export",
                       "dump_abc", "version"),
         install_hint="apt install blender, or the official "
                      "Blender tarball unpacked under "
                      "~/workspace/tools/ (or set "
                      "EMBER_EXTLIB_BLENDER_BIN=<blender>)",
         plugin_kinds=("importer", "exporter", "format")),
)}

ALIASES = {"usd": "pxr", "usd-core": "pxr", "openusd": "pxr",
           "denoise": "oidn", "vdb": "openvdb", "exr": "openexr",
           "abc": "alembic", "alembic_cpp": "alembic",
           "blend": "blender", "bpy": "blender"}


def _canon(name: str) -> str:
    key = ALIASES.get(str(name).strip().lower(), str(name).strip().lower())
    if key not in SPECS:
        raise KeyError(f"unknown extlib {name!r}; known: "
                       f"{sorted(SPECS)} (aliases: {sorted(ALIASES)})")
    return key


def _disabled() -> set:
    raw = os.environ.get("EMBER_EXTLIB_DISABLE", "")
    return {ALIASES.get(p.strip().lower(), p.strip().lower())
            for p in raw.split(",") if p.strip()}


# ------------------------------------------------------------ discovery
def _env_roots() -> list[Path]:
    roots = []
    for var in ("EMBER_EXTLIB_HOME", "EMBER_EXTLIB_SEARCH_PATHS"):
        for part in os.environ.get(var, "").split(os.pathsep):
            if part.strip():
                roots.append(Path(part.strip()).expanduser())
    return roots


def _lib_dirs() -> list[Path]:
    dirs = [Path(p) for p in (
        "/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
        "/usr/lib", "/usr/local/lib", "/opt/homebrew/lib")]
    dirs.append(HOME / ".local" / "lib")
    for root in _env_roots():
        dirs += [root / "lib", root]
    # Well-known user installs (verified on disk by the caller).
    for pat in ("workspace/tools/*/lib",
                "workspace/wave27_external/install-abc/lib",
                "workspace/*/tools/blender-*/lib"):
        dirs += [Path(p) for p in sorted(glob.glob(str(HOME / pat)))]
    seen, out = set(), []
    for d in dirs:
        if str(d) not in seen:
            seen.add(str(d))
            out.append(d)
    return out


def _bin_dirs() -> list[Path]:
    dirs = [HOME / ".local" / "bin", Path("/usr/local/bin")]
    for root in _env_roots():
        dirs += [root / "bin", root]
    for pat in ("workspace/tools/*/bin", "workspace/wave27_external",
                "workspace/wave27_external/install-abc/bin"):
        dirs += [Path(p) for p in sorted(glob.glob(str(HOME / pat)))]
    return dirs


def _pylib_roots() -> list[Path]:
    roots = list(_env_roots())
    for pat in ("workspace/wave27_external/pylibs",
                "workspace/tools/*/lib/python*/site-packages",
                "workspace/*/tools/blender-*/"
                "*/python/lib/python*/site-packages"):
        roots += [Path(p) for p in sorted(glob.glob(str(HOME / pat)))]
    return roots


def _blender_python() -> Path | None:
    for pat in ("workspace/*/tools/blender-*/*/python/bin/python3*",
                "workspace/tools/blender-*/*/python/bin/python3*"):
        hits = [Path(p) for p in sorted(glob.glob(str(HOME / pat)))
                if Path(p).is_file() and os.access(p, os.X_OK)]
        # Prefer the versioned binary (python3.13) over symlinks.
        hits.sort(key=lambda p: (len(p.name), p.name), reverse=True)
        if hits:
            return hits[0]
    return None


def _find_blender() -> Path | None:
    """Real Blender executable: env override, PATH, then official
    tarball bundles under ~/workspace (verified executable)."""
    for var in ("EMBER_EXTLIB_BLENDER_BIN", "EMBER_EXTLIB_BLENDER_HOME"):
        env = os.environ.get(var)
        if env:
            cand = Path(env).expanduser()
            if cand.is_dir():
                cand = cand / "blender"
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    found = shutil.which("blender")
    if found:
        return Path(found)
    for pat in ("workspace/*/tools/blender-*/blender",
                "workspace/tools/blender-*/blender",
                "workspace/tools/blender/blender"):
        hits = [Path(h) for h in sorted(glob.glob(str(HOME / pat)))
                if Path(h).is_file() and os.access(h, os.X_OK)]
        if hits:
            return hits[-1]  # newest bundle name sorts last
    for cand in (Path("/usr/bin/blender"), Path("/snap/bin/blender"),
                 Path("/opt/blender/blender")):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _bytes(p: Path | None) -> int | None:
    try:
        return p.stat().st_size if p and p.is_file() else None
    except OSError:
        return None


def _find_shared_lib(spec: Spec) -> Path | None:
    if spec.env_lib:
        env = os.environ.get(spec.env_lib)
        if env and Path(env).expanduser().is_file():
            return Path(env).expanduser()
    generic = os.environ.get(f"EMBER_EXTLIB_{spec.name.upper()}_LIB")
    if generic and Path(generic).expanduser().is_file():
        return Path(generic).expanduser()
    for name in spec.find_library:
        found = ctypes.util.find_library(name)
        if found:
            for d in _lib_dirs():
                cand = d / found
                if cand.is_file():
                    return cand
    for d in _lib_dirs():
        if not d.is_dir():
            continue
        for pat in spec.lib_patterns:
            hits = sorted(d.glob(pat), reverse=True)
            # Prefer the real versioned file over the bare symlink.
            hits.sort(key=lambda p: (p.is_symlink(), -len(p.name)))
            for hit in hits:
                if hit.is_file():
                    return hit
    return None


def _find_cli(spec: Spec) -> Path | None:
    for var in (spec.env_bin,
                f"EMBER_EXTLIB_{spec.name.upper()}_BIN"):
        if var:
            env = os.environ.get(var)
            if env and Path(env).expanduser().is_file():
                return Path(env).expanduser()
    if spec.env_home:
        home = os.environ.get(spec.env_home)
        if home:
            for name in spec.cli_names:
                cand = Path(home).expanduser() / "bin" / name
                if cand.is_file():
                    return cand
    for name in spec.cli_names:
        found = shutil.which(name)
        if found:
            return Path(found)
    for d in _bin_dirs():
        for name in spec.cli_names:
            cand = d / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    return None


def _find_python_root(spec: Spec) -> Path | None:
    """A directory containing the library's Python package/module,
    not necessarily on sys.path (pxr/pyassimp pylibs, Blender's
    site-packages).  Existence only -- nothing is imported here."""
    if spec.env_home:
        home = os.environ.get(spec.env_home)
        if home:
            root = Path(home).expanduser()
            for cand in [root] + sorted(
                    root.glob("lib/python*/site-packages")):
                if any((cand / m).exists()
                       for m in spec.python_files):
                    return cand
    for root in _pylib_roots():
        if not root.is_dir():
            continue
        for mod in spec.python_files:
            if (root / mod).is_dir():
                return root
            if list(root.glob(mod + "*.so")) or \
                    list(root.glob(mod + "/__init__.py")):
                return root
    return None


def _python_module_here(spec: Spec) -> str | None:
    for mod in spec.python_modules:
        try:
            if importlib.util.find_spec(mod) is not None:
                return mod
        except (ImportError, ValueError):
            pass
    return None


def _version_hint(spec: Spec, lib: Path | None, cli: Path | None,
                  pyroot: Path | None) -> str | None:
    import re
    for cand in (lib, cli):
        if cand:
            m = re.search(r"blender-(\d+\.\d+\.\d+)", str(cand)) or \
                re.search(r"\.so\.(\d+(?:\.\d+){1,3})$", cand.name) or \
                re.search(r"(?:oidn|embree|openvdb|alembic|assimp)"
                          r"[-_]?(\d+\.\d+(?:\.\d+)?)", str(cand), re.I)
            if m:
                v = m.group(1)
                # OpenEXR soname is libOpenEXRCore.so.33.3.4.10 for
                # release 3.4.10 (leading component is the ABI rev).
                if spec.name == "openexr" and v.count(".") == 3:
                    v = ".".join(v.split(".")[1:])
                return v
    if pyroot:
        wanted = {"pxr": {"usd-core", "usd_core"},
                  "assimp": {"pyassimp"},
                  "openexr": {"openexr"},
                  "openvdb": {"openvdb", "pyopenvdb"}}.get(
                      spec.name, {spec.name})
        for dist in sorted(pyroot.glob("*.dist-info")):
            m = re.match(r"(.+?)-(\d[\w.]*)\.dist-info", dist.name)
            if m and m.group(1).lower() in wanted:
                return m.group(2)
    return None


def _missing_deps(cli: Path | None) -> list[str]:
    """Shared libraries ``ldd`` cannot resolve for a tool binary,
    after adding every registry lib dir to LD_LIBRARY_PATH."""
    if not cli or not shutil.which("ldd"):
        return []
    try:
        proc = subprocess.run(["ldd", str(cli)], capture_output=True,
                              text=True, timeout=30, env=_tool_env())
    except (OSError, subprocess.TimeoutExpired):
        return []
    missing = []
    for line in proc.stdout.splitlines():
        if "not found" in line:
            missing.append(line.split("=>")[0].strip())
    return missing


def _tool_env() -> dict:
    env = dict(os.environ)
    extra = [str(d) for d in _lib_dirs() if d.is_dir()]
    if extra:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            extra + ([env["LD_LIBRARY_PATH"]]
                     if env.get("LD_LIBRARY_PATH") else []))
    return env


def _detect_one(name: str) -> dict[str, Any]:
    spec = SPECS[name]
    base = {"name": name, "title": spec.title, "licence": spec.licence,
            "purpose": spec.purpose,
            "capabilities": list(spec.capabilities),
            "install_hint": spec.install_hint, "vendored": False}
    if name in _disabled():
        return {**base, "available": False, "route": None,
                "path": None, "version": None, "bytes": None,
                "missing_reason": "disabled via EMBER_EXTLIB_DISABLE"}
    lib = _find_shared_lib(spec)
    cli = _find_cli(spec)
    pymod = _python_module_here(spec)
    pyroot = _find_python_root(spec)
    blender_py = _blender_python() if name in ("openvdb", "openexr") \
        else None
    # Availability is per-library honest: a Python wrapper without its
    # native library (pyassimp without libassimp) is NOT available.
    if name == "assimp":
        available = bool(lib or cli)
        route = ("ctypes-libassimp" if lib else
                 "cli-only" if cli else None)
        path = lib or cli
    elif name == "pxr":
        available = bool(pymod or pyroot)
        route = "pxr-python" if available else None
        path = (pyroot / "pxr") if pyroot else None
    elif name == "oidn":
        available = bool(cli or lib)
        route = "oidnDenoise-cli" if cli else \
            "shared-lib-only" if lib else None
        path = cli or lib
    elif name == "blender":
        cli = _find_blender()
        available = bool(cli)
        route = "blender-headless-bpy" if available else None
        path = cli
    elif name == "alembic":
        available = bool(cli and cli.name in
                         ("abc_tool", "ember_abc_tool"))
        # A tool whose shared-lib deps are missing (e.g. libImath
        # after a system reset) is NOT available -- say so instead
        # of claiming it and failing at call time.
        missing_deps = _missing_deps(cli) if available else []
        if missing_deps:
            available = False
        route = "abc-tool-subprocess" if available else None
        path = cli if available else lib
        if (not available or os.environ.get(
                "EMBER_EXTLIB_ALEMBIC_ROUTE") == "blender") \
                and "blender" not in _disabled():
            # Portable route (wave34): Blender bundles real Alembic
            # C++; apt/tarball install, no source build.  Never
            # claimed when Blender is absent/disabled.
            blender_bin = _find_blender()
            if blender_bin:
                available = True
                route = "blender-alembic"
                path = blender_bin
                cli = blender_bin
    elif name in ("openvdb", "openexr"):
        available = bool(pymod or pyroot or lib)
        route = ("python-module" if pymod else
                 "blender-python" if (pyroot and blender_py) else
                 "ctypes-shared-lib" if lib else None)
        path = lib or pyroot
    else:  # embree
        available = bool(lib)
        route = "ctypes-shared-lib" if lib else None
        path = lib
    out = {**base, "available": available, "route": route,
           "path": str(path) if path else None,
           "shared_lib": str(lib) if lib else None,
           "shared_lib_bytes": _bytes(lib),
           "cli": str(cli) if cli else None,
           "python_module": pymod,
           "python_root": str(pyroot) if pyroot else None,
           "blender_python": str(blender_py) if blender_py else None,
           "version": _version_hint(spec, lib, cli, pyroot)
           if available else None,
           "bytes": _bytes(path) if path and path.is_file() else None}
    if route == "blender-alembic":
        # Version is Blender's (its bundled Alembic C++), never the
        # unrelated source-build libAlembic that may also be on disk.
        import re as _re
        m = _re.search(r"blender-(\d+\.\d+\.\d+)", str(path))
        out["version"] = m.group(1) if m else None
        out["version_is"] = "Blender (bundled Alembic C++)"
    if not available:
        bits = []
        if pymod or pyroot:
            bits.append("python wrapper present but native library "
                        "missing")
        if name == "alembic" and cli and _missing_deps(cli):
            bits.append(f"abc_tool present but shared-lib deps "
                        f"missing: {', '.join(_missing_deps(cli))}")
        elif lib and name == "alembic":
            bits.append("libAlembic present but no abc_tool helper")
        out["missing_reason"] = "; ".join(bits) or \
            "not found in system dirs, PATH, env overrides or " \
            "well-known user installs"
    return out


_CACHE: dict[str, dict] = {}


def detect(name: str | None = None, *, refresh: bool = False):
    """Report what is really installed.  Never raises, imports
    nothing heavy.  ``detect()`` -> {name: entry} for all eight;
    ``detect("embree")`` -> one entry."""
    if name is not None:
        key = _canon(name)
        if refresh or key not in _CACHE:
            _CACHE[key] = _detect_one(key)
        return dict(_CACHE[key])
    return {n: detect(n, refresh=refresh) for n in SPECS}


def available(name: str) -> bool:
    return bool(detect(name)["available"])


def require(name: str) -> dict:
    entry = detect(name)
    if not entry["available"]:
        spec = SPECS[entry["name"]]
        raise ExtLibUnavailable(
            f"{spec.title} not installed ({entry.get('missing_reason')}"
            f"); install: {spec.install_hint}. Native parsers are "
            f"not substituted for the real library.")
    return entry


def describe() -> dict[str, Any]:
    d = detect()
    return {"module": "extlib (A17-3 unified runtime extlib registry)",
            "libraries": sorted(SPECS),
            "available": {k: v["available"] for k, v in d.items()},
            "routes": {k: v["route"] for k, v in d.items()},
            "vendored": False}


# ------------------------------------------------------------- siblings
def _sibling(mod_name: str):
    if __package__:
        try:
            return importlib.import_module(f".{mod_name}", __package__)
        except ImportError:
            pass
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        spec = importlib.util.spec_from_file_location(
            f"ashen_easy_{mod_name}", HERE / f"{mod_name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


def _ensure_pyroot(entry: dict) -> None:
    root = entry.get("python_root")
    if root and root not in sys.path:
        sys.path.insert(0, root)


# --------------------------------------------------------------- handle
_BLENDER_JOB = r'''
"""Headless Blender job for extlib (run inside real Blender/bpy)."""
import json, sys, traceback
import bpy

job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
result = {"ok": False, "blender_version": bpy.app.version_string}


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_src(src):
    ext = src.rsplit(".", 1)[-1].lower()
    if ext == "blend":
        return  # opened by Blender argv before this script
    clear_scene()
    if ext == "fbx":
        bpy.ops.import_scene.fbx(filepath=src)
    elif ext == "abc":
        bpy.ops.wm.alembic_import(filepath=src)
    elif ext in ("usd", "usdc", "usda", "usdz"):
        bpy.ops.wm.usd_import(filepath=src)
    elif ext in ("glb", "gltf"):
        bpy.ops.import_scene.gltf(filepath=src)
    elif ext == "obj":
        bpy.ops.wm.obj_import(filepath=src)
    elif ext == "stl":
        bpy.ops.wm.stl_import(filepath=src)
    elif ext == "ply":
        bpy.ops.wm.ply_import(filepath=src)
    elif ext == "dae":
        bpy.ops.wm.collada_import(filepath=src)
    else:
        raise ValueError("blender convert: unsupported src ." + ext)


def export_dst(dst):
    ext = dst.rsplit(".", 1)[-1].lower()
    if ext == "blend":
        bpy.ops.wm.save_as_mainfile(filepath=dst)
    elif ext == "abc":
        # Real Alembic C++ bundled with Blender (Ogawa).
        try:
            bpy.ops.wm.alembic_export(filepath=dst, selected=False,
                                      flatten=True)
        except TypeError:
            bpy.ops.wm.alembic_export(filepath=dst)
    elif ext == "fbx":
        bpy.ops.export_scene.fbx(filepath=dst)
    elif ext in ("usd", "usdc", "usda", "usdz"):
        bpy.ops.wm.usd_export(filepath=dst)
    elif ext in ("glb", "gltf"):
        bpy.ops.export_scene.gltf(
            filepath=dst,
            export_format="GLB" if ext == "glb" else "GLTF_SEPARATE")
    elif ext == "obj":
        bpy.ops.wm.obj_export(filepath=dst)
    elif ext == "stl":
        bpy.ops.wm.stl_export(filepath=dst)
    elif ext == "ply":
        bpy.ops.wm.ply_export(filepath=dst)
    elif ext == "dae":
        bpy.ops.wm.collada_export(filepath=dst)
    else:
        raise ValueError("blender convert: unsupported dst ." + ext)


def inspect():
    dg = bpy.context.evaluated_depsgraph_get()
    verts, faces, face_mats, materials = [], [], [], []
    mat_index = {}
    objects, cameras, lights = [], [], []
    for obj in bpy.context.scene.objects:
        if obj.type == "CAMERA":
            cameras.append(obj.name)
        elif obj.type == "LIGHT":
            lights.append(obj.name)
        elif obj.type == "MESH":
            ev = obj.evaluated_get(dg)
            mesh = ev.to_mesh()
            mesh.calc_loop_triangles()
            base = len(verts)
            mw = obj.matrix_world
            for v in mesh.vertices:
                w = mw @ v.co
                verts.append([w.x, w.y, w.z])
            local_mats = []
            for slot in obj.material_slots:
                mat = slot.material
                if mat is None:
                    local_mats.append(None)
                    continue
                if mat.name not in mat_index:
                    col = list(mat.diffuse_color)
                    mat_index[mat.name] = len(materials)
                    materials.append({"name": mat.name,
                                      "base_color": col})
                local_mats.append(mat_index[mat.name])
            for tri in mesh.loop_triangles:
                faces.append([base + i for i in tri.vertices])
                mi = tri.material_index
                face_mats.append(local_mats[mi]
                                 if mi < len(local_mats) else None)
            objects.append({"name": obj.name,
                            "verts": len(mesh.vertices),
                            "faces": len(mesh.loop_triangles)})
            ev.to_mesh_clear()
    result.update(vertices=verts, faces=faces,
                  face_materials=face_mats, materials=materials,
                  objects=objects, cameras=cameras, lights=lights,
                  via="Blender " + bpy.app.version_string +
                      " headless bpy (evaluated depsgraph)")


try:
    if job["mode"] == "inspect":
        import_src(job["src"])
        inspect()
    elif job["mode"] == "convert":
        if job["src"] == "cube":
            clear_scene()
            bpy.ops.mesh.primitive_cube_add(size=2.0)
            bpy.context.object.name = "cube"
        else:
            import_src(job["src"])
        export_dst(job["dst"])
        inspect()
    else:
        raise ValueError("unknown mode " + job["mode"])
    result["ok"] = True
except Exception:
    result["error"] = traceback.format_exc()[-1500:]
json.dump(result, open(job["out"], "w"))
'''


@dataclass
class ExtLib:
    """A loaded external library.  Methods dispatch to the real
    library; unsupported-for-this-library calls raise AttributeError
    listing what it can do."""
    name: str
    entry: dict
    _lib: Any = field(default=None, repr=False)

    @property
    def version(self):
        return self.entry.get("version")

    @property
    def route(self):
        return self.entry.get("route")

    def __getattr__(self, item):
        caps = SPECS[self.name].capabilities
        raise AttributeError(
            f"extlib {self.name!r} has no {item!r}; capabilities: "
            f"{list(caps)}")

    # -- assimp / pxr / alembic via the proven wave28 shims ----------
    def _wave28(self):
        if self.name == "assimp" and self.entry.get("shared_lib"):
            os.environ.setdefault("EMBER_EXTLIB_ASSIMP_LIB",
                                  self.entry["shared_lib"])
        if self.name == "pxr" and self.entry.get("python_root"):
            os.environ.setdefault("EMBER_EXTLIB_USD_HOME",
                                  self.entry["python_root"])
            _ensure_pyroot(self.entry)
        if self.name == "alembic" and self.entry.get("cli"):
            os.environ.setdefault("EMBER_EXTLIB_ALEMBIC_TOOL",
                                  self.entry["cli"])
        return _sibling("wave28_extlib")

    def load_mesh(self, path):
        """assimp/pxr/blender: load geometry via the real library."""
        if self.name == "blender":
            return self.load_blend(path)
        w = self._wave28()
        return w.assimp_load(path) if self.name == "assimp" \
            else w.pxr_load(path)

    def export(self, src, dst, format_id=None):
        """assimp: import src, export dst with assimp's exporter."""
        return self._wave28().assimp_export(src, dst, format_id)

    def export_mesh(self, mesh, path):
        """pxr: write an ExtMesh as USD/USDC via real pxr."""
        return self._wave28().pxr_export(mesh, path)

    def extensions(self):
        return self._wave28().assimp_extensions()

    def export_formats(self):
        return self._wave28().assimp_export_formats()

    def _abc_tool(self, *args):
        cli = self.entry.get("cli")
        if not cli:
            raise ExtLibUnavailable(
                f"Alembic C++ tool not installed; install: "
                f"{SPECS['alembic'].install_hint}")
        proc = subprocess.run([cli, *args], capture_output=True,
                              text=True, timeout=120, env=_tool_env())
        if proc.returncode != 0:
            raise RuntimeError(
                f"abc_tool {args} failed rc={proc.returncode}: "
                f"{(proc.stderr or proc.stdout).strip()[:400]}")
        return proc.stdout

    def dump(self, path):
        """alembic: dump an .abc via the Alembic C++ tool, or via
        Blender's bundled Alembic C++ when no abc_tool exists."""
        if self.entry.get("route") == "blender-alembic":
            return self.dump_abc(path)
        text = self._abc_tool("dump", str(path))
        meshes, verts, faces = [], 0, 0
        for line in text.splitlines():
            if line.startswith("polymesh ") and "verts=" in line:
                kv = dict(p.split("=", 1) for p in line.split()[2:]
                          if "=" in p)
                meshes.append({"name": line.split()[1],
                               "verts": int(kv["verts"]),
                               "faces": int(kv["faces"]),
                               "samples": int(kv.get("samples", 1))})
                verts += int(kv["verts"])
                faces += int(kv["faces"])
        return {"via": "Alembic C++ (abc_tool subprocess)",
                "ogawa": "core=Ogawa" in text, "meshes": meshes,
                "total_verts": verts, "total_faces": faces,
                "raw": text}

    def write_cube(self, path):
        """alembic: write a cube via Alembic Ogawa (abc_tool, or
        Blender's Alembic C++ on the portable route)."""
        if self.entry.get("route") == "blender-alembic":
            self.convert("cube", path)
            return Path(path)
        self._abc_tool("write", str(path))
        if not Path(path).is_file():
            raise RuntimeError(f"abc_tool write produced no {path}")
        return Path(path)

    # -- blender (wave34: portable Blend + Alembic route) -------------
    def _blender_bin(self) -> str:
        cli = self.entry.get("cli") or self.entry.get("path")
        if not cli or Path(cli).name != "blender":
            found = _find_blender()
            cli = str(found) if found else None
        if not cli:
            raise ExtLibUnavailable(
                f"Blender not installed; install: "
                f"{SPECS['blender'].install_hint}")
        return cli

    def _run_blender(self, job: dict) -> dict:
        """Run one headless Blender job (real bpy) and return its
        JSON result.  ``job``: {mode: inspect|convert, src, dst}.
        A .blend src is opened by Blender itself (modern zstd DNA
        included); other src formats go through bpy importers."""
        blender = self._blender_bin()
        with tempfile.TemporaryDirectory(prefix="ember_blender_") as td:
            td = Path(td)
            script = td / "job.py"
            script.write_text(_BLENDER_JOB)
            job = {**job, "out": str(td / "result.json")}
            (td / "job.json").write_text(json.dumps(job))
            cmd = [blender, "-b", "--factory-startup"]
            src = job.get("src") or ""
            if src.lower().endswith(".blend"):
                cmd.append(src)
            cmd += ["--python", str(script), "--", str(td / "job.json")]
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=600)
            result_file = td / "result.json"
            if not result_file.is_file():
                raise RuntimeError(
                    f"blender job {job.get('mode')} produced no "
                    f"result rc={proc.returncode}: "
                    f"{(proc.stdout + proc.stderr).strip()[-600:]}")
            result = json.loads(result_file.read_text())
            if not result.get("ok"):
                raise RuntimeError(
                    f"blender job {job.get('mode')} failed: "
                    f"{result.get('error')}")
            result["blender"] = blender
            return result

    def load_blend(self, path):
        """blender: open a .blend (any DNA version Blender reads,
        incl. zstd-compressed) and return evaluated geometry:
        {vertices, faces, face_materials, materials, objects,
        cameras, lights, blender_version, via}."""
        return self._run_blender(
            {"mode": "inspect", "src": str(Path(path).resolve())})

    def convert_inspect(self, path):
        """blender: import any Blender-readable file (.blend/.abc/
        .fbx/.usdc/.glb/...) and return evaluated geometry, same
        shape as load_blend."""
        return self._run_blender(
            {"mode": "inspect", "src": str(Path(path).resolve())})

    def dump_abc(self, path):
        """blender/alembic: import an .abc through Blender's real
        Alembic C++ and report mesh counts."""
        r = self._run_blender(
            {"mode": "inspect", "src": str(Path(path).resolve())})
        return {"via": f"Alembic C++ (Blender {r['blender_version']} "
                       f"bpy.ops.wm.alembic_import)",
                "meshes": r["objects"], "total_verts": len(r["vertices"]),
                "total_faces": len(r["faces"]),
                "blender_version": r["blender_version"]}

    def convert(self, src, dst):
        """blender/alembic: convert src -> dst with real Blender
        importers/exporters (.blend/.abc/.fbx/.usdc/.usd/.glb/
        .gltf/.obj/.stl/.ply/.dae).  ``src='cube'`` builds the
        default cube (Alembic write_cube fallback)."""
        dst = Path(dst).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        r = self._run_blender(
            {"mode": "convert",
             "src": src if src == "cube"
             else str(Path(src).resolve()),
             "dst": str(dst)})
        if not dst.is_file() or dst.stat().st_size == 0:
            raise RuntimeError(f"blender convert produced no {dst}")
        r["dst"] = str(dst)
        r["dst_bytes"] = dst.stat().st_size
        return r

    def alembic_export(self, src, dst):
        """blender: export src (.blend or importable mesh) to .abc
        via Blender's bundled Alembic C++ (Ogawa)."""
        if not str(dst).lower().endswith(".abc"):
            raise ValueError("alembic_export dst must end .abc")
        return self.convert(src, dst)

    def blender_version(self) -> str:
        proc = subprocess.run([self._blender_bin(), "--version"],
                              capture_output=True, text=True,
                              timeout=120)
        for line in proc.stdout.splitlines():
            if line.startswith("Blender "):
                return line.split()[1]
        raise RuntimeError(f"cannot parse blender --version: "
                           f"{proc.stdout[:200]}")

    # -- oidn ---------------------------------------------------------
    def denoise(self, image, albedo=None, normal=None, *,
                quality="default"):
        """oidn: denoise an HxWx3 image (nested list or numpy array)
        with the real oidnDenoise binary over PFM.  Returns the same
        kind (numpy in -> numpy out, list in -> list out)."""
        cli = self.entry.get("cli")
        if not cli:
            raise ExtLibUnavailable(
                "OIDN shared lib found but no oidnDenoise binary; "
                f"install: {SPECS['oidn'].install_hint}")
        is_numpy = type(image).__module__ == "numpy"
        rows = image.tolist() if is_numpy else image
        h, w = len(rows), len(rows[0])

        def write_pfm(path, img):
            with open(path, "wb") as fh:
                fh.write(f"PF\n{w} {h}\n-1.0\n".encode())
                for row in reversed(img):  # PFM is bottom-up
                    for px in row:
                        fh.write(struct.pack("<3f", *px[:3]))

        def read_pfm(path):
            data = Path(path).read_bytes()
            head, _, body = data.partition(b"\n")
            dims, _, body = body.partition(b"\n")
            _scale, _, body = body.partition(b"\n")
            assert head == b"PF", head
            pw, ph = (int(x) for x in dims.split())
            vals = struct.unpack(f"<{pw * ph * 3}f",
                                 body[:pw * ph * 3 * 4])
            out = [[list(vals[(y * pw + x) * 3:(y * pw + x) * 3 + 3])
                    for x in range(pw)] for y in range(ph)]
            return list(reversed(out))

        with tempfile.TemporaryDirectory(prefix="ember_oidn_") as td:
            td = Path(td)
            write_pfm(td / "in.pfm", rows)
            cmd = [cli, "-d", "cpu", "--hdr", str(td / "in.pfm")]
            if albedo is not None:
                write_pfm(td / "alb.pfm",
                          albedo.tolist() if type(albedo).__module__
                          == "numpy" else albedo)
                cmd += ["--alb", str(td / "alb.pfm")]
            if normal is not None:
                write_pfm(td / "nrm.pfm",
                          normal.tolist() if type(normal).__module__
                          == "numpy" else normal)
                cmd += ["--nrm", str(td / "nrm.pfm")]
            if quality not in ("default", "high", "balanced", "fast"):
                raise ValueError(f"oidn quality {quality!r}")
            if quality != "default":
                cmd += ["-q", quality]
            cmd += ["-o", str(td / "out.pfm")]
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=300)
            if proc.returncode != 0 or not (td / "out.pfm").is_file():
                raise RuntimeError(
                    f"oidnDenoise failed rc={proc.returncode}: "
                    f"{(proc.stderr or proc.stdout).strip()[:400]}")
            result = read_pfm(td / "out.pfm")
        if is_numpy:
            import numpy as np
            return np.asarray(result, dtype=np.float32)
        return result

    # -- embree -------------------------------------------------------
    def _embree(self):
        if self._lib is None:
            lib = ctypes.CDLL(self.entry["shared_lib"],
                              mode=ctypes.RTLD_GLOBAL)
            lib.rtcNewDevice.restype = ctypes.c_void_p
            lib.rtcNewScene.restype = ctypes.c_void_p
            lib.rtcNewGeometry.restype = ctypes.c_void_p
            lib.rtcSetNewGeometryBuffer.restype = ctypes.c_void_p
            lib.rtcGetDeviceProperty.restype = ctypes.c_ssize_t
            lib.rtcGetDeviceError.restype = ctypes.c_int
            lib.rtcAttachGeometry.restype = ctypes.c_uint
            self._lib = lib
        return self._lib

    def embree_version(self) -> str:
        lib = self._embree()
        dev = lib.rtcNewDevice(None)
        if not dev:
            raise RuntimeError("rtcNewDevice returned NULL")
        try:
            # RTC_DEVICE_PROPERTY_VERSION = 0, two digits/component.
            v = lib.rtcGetDeviceProperty(dev, 0)
        finally:
            lib.rtcReleaseDevice(dev)
        return f"{v // 10000}.{(v // 100) % 100}.{v % 100}"

    def intersect_triangles(self, vertices, faces, origin, direction,
                            tnear=0.0, tfar=math.inf):
        """embree: closest hit of one ray against a triangle mesh.
        Returns {hit, t, u, v, prim_id, geom_id, normal}."""
        lib = self._embree()
        dev = lib.rtcNewDevice(None)
        if not dev:
            raise RuntimeError("rtcNewDevice returned NULL")
        scene = geom = None
        try:
            scene = lib.rtcNewScene(dev)
            # RTC_GEOMETRY_TYPE_TRIANGLE=0, BUFFER_TYPE_INDEX=0,
            # BUFFER_TYPE_VERTEX=1, FORMAT_UINT3=20483,
            # FORMAT_FLOAT3=36867 (embree4 rtcore headers).
            geom = lib.rtcNewGeometry(dev, 0)
            vp = lib.rtcSetNewGeometryBuffer(geom, 1, 0, 36867, 12,
                                             len(vertices))
            ip = lib.rtcSetNewGeometryBuffer(geom, 0, 0, 20483, 12,
                                             len(faces))
            if not vp or not ip:
                raise RuntimeError(
                    f"rtcSetNewGeometryBuffer failed, device error "
                    f"{lib.rtcGetDeviceError(dev)}")
            flat_v = (ctypes.c_float * (3 * len(vertices)))(
                *[float(c) for v in vertices for c in v[:3]])
            flat_i = (ctypes.c_uint * (3 * len(faces)))(
                *[int(i) for f in faces for i in f[:3]])
            ctypes.memmove(vp, flat_v, ctypes.sizeof(flat_v))
            ctypes.memmove(ip, flat_i, ctypes.sizeof(flat_i))
            lib.rtcCommitGeometry(geom)
            geom_id = lib.rtcAttachGeometry(scene, geom)
            lib.rtcReleaseGeometry(geom)
            geom = None
            lib.rtcCommitScene(scene)

            class RayHit(ctypes.Structure):
                _fields_ = (
                    [(n, ctypes.c_float) for n in
                     ("org_x", "org_y", "org_z", "tnear", "dir_x",
                      "dir_y", "dir_z", "time", "tfar")] +
                    [("mask", ctypes.c_uint), ("id", ctypes.c_uint),
                     ("flags", ctypes.c_uint)] +
                    [(n, ctypes.c_float) for n in
                     ("Ng_x", "Ng_y", "Ng_z", "u", "v")] +
                    [("primID", ctypes.c_uint),
                     ("geomID", ctypes.c_uint),
                     ("instID", ctypes.c_uint * 4)])

            rh = RayHit(float(origin[0]), float(origin[1]),
                        float(origin[2]), float(tnear),
                        float(direction[0]), float(direction[1]),
                        float(direction[2]), 0.0, float(tfar),
                        0xFFFFFFFF, 0, 0, 0, 0, 0, 0, 0,
                        0xFFFFFFFF, 0xFFFFFFFF,
                        (ctypes.c_uint * 4)(0xFFFFFFFF, 0xFFFFFFFF,
                                            0xFFFFFFFF, 0xFFFFFFFF))
            # Embree 4: rtcIntersect1(scene, rayhit, args=NULL).
            # The NULL third argument is required from C -- omitting
            # it passes garbage and segfaults (proven in A17-3).
            lib.rtcIntersect1(scene, ctypes.byref(rh), None)
            hit = rh.geomID != 0xFFFFFFFF
            return {"hit": hit,
                    "t": rh.tfar if hit else None,
                    "u": rh.u if hit else None,
                    "v": rh.v if hit else None,
                    "prim_id": rh.primID if hit else None,
                    "geom_id": rh.geomID if hit else None,
                    "attached_geom_id": geom_id,
                    "normal": (rh.Ng_x, rh.Ng_y, rh.Ng_z)
                    if hit else None}
        finally:
            if geom:
                lib.rtcReleaseGeometry(geom)
            if scene:
                lib.rtcReleaseScene(scene)
            lib.rtcReleaseDevice(dev)

    # -- openvdb ------------------------------------------------------
    def _vdb_python(self) -> str | None:
        if self.entry.get("python_module"):
            return sys.executable
        return self.entry.get("blender_python")

    def _run_python_json(self, code: str, payload: dict) -> dict:
        py = self._vdb_python() if self.name == "openvdb" else \
            (sys.executable if self.entry.get("python_module")
             else self.entry.get("blender_python"))
        if not py:
            raise ExtLibUnavailable(
                f"{self.name}: no Python module route (own "
                f"interpreter or Blender Python); install: "
                f"{SPECS[self.name].install_hint}")
        proc = subprocess.run(
            [py, "-c", code], input=json.dumps(payload),
            capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise RuntimeError(
                f"{self.name} python route failed rc="
                f"{proc.returncode}: {proc.stderr.strip()[-500:]}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def initialize(self):
        """openvdb: call openvdb::initialize() in the real library
        (mangled C++ symbol, versioned namespace v<major>_<minor>)."""
        lib_path = self.entry.get("shared_lib")
        if not lib_path:
            raise ExtLibUnavailable("libopenvdb shared lib not found")
        lib = ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
        import re
        m = re.search(r"libopenvdb\.so\.(\d+)\.(\d+)", lib_path)
        candidates = []
        if m:
            candidates.append(
                f"_ZN7openvdb5v{m.group(1)}_{m.group(2)}"
                f"10initializeEv")
        candidates.append("_ZN7openvdb10initializeEv")
        for sym in candidates:
            fn = getattr(lib, sym, None)
            if fn is not None:
                fn()
                return {"initialized": True, "symbol": sym,
                        "lib": lib_path}
        raise RuntimeError(f"no openvdb initialize symbol in {lib_path}"
                           f" (tried {candidates})")

    def create_level_set_sphere(self, radius=10.0, center=(0, 0, 0),
                                voxel_size=1.0, half_width=3.0,
                                out=None):
        """openvdb: real FloatGrid level-set sphere via the openvdb
        Python module; optionally writes ``out`` (.vdb) and reads it
        back.  Returns counts, never a fake grid."""
        code = (
            "import sys, json, openvdb\n"
            "p=json.load(sys.stdin)\n"
            "g=openvdb.createLevelSetSphere(p['radius'],"
            "tuple(p['center']),p['voxel_size'],p['half_width'])\n"
            "r={'active_voxel_count':g.activeVoxelCount(),"
            "'name':g.name,'grid_class':str(g.gridClass)}\n"
            "if p.get('out'):\n"
            "    openvdb.write(p['out'],[g])\n"
            "    grids,meta=openvdb.readAll(p['out'])\n"
            "    r['read_back']={'grids':len(grids),"
            "'active_voxel_count':grids[0].activeVoxelCount()}\n"
            "print(json.dumps(r))\n")
        return self._run_python_json(code, {
            "radius": float(radius), "center": list(center),
            "voxel_size": float(voxel_size),
            "half_width": float(half_width),
            "out": str(out) if out else None})

    def read_grid_info(self, path):
        code = (
            "import sys, json, openvdb\n"
            "p=json.load(sys.stdin)\n"
            "grids,meta=openvdb.readAll(p['path'])\n"
            "print(json.dumps({'grids':[{'name':g.name,"
            "'active_voxel_count':g.activeVoxelCount()} "
            "for g in grids]}))\n")
        return self._run_python_json(code, {"path": str(path)})

    # -- openexr ------------------------------------------------------
    def _exr_core(self):
        # Prefer libOpenEXRCore (C API); libOpenEXR depends on it.
        path = self.entry.get("shared_lib")
        if path and "Core" not in path:
            core = sorted(Path(path).parent.glob("libOpenEXRCore.so*"))
            core = [c for c in core if c.is_file()]
            if core:
                path = str(sorted(core, key=lambda p: len(p.name))[-1])
        if not path:
            raise ExtLibUnavailable("libOpenEXRCore not found")
        return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)

    def exr_version(self) -> str:
        lib = self._exr_core()
        maj, mi, pa = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        extra = ctypes.c_char_p()
        lib.exr_get_library_version(ctypes.byref(maj), ctypes.byref(mi),
                                    ctypes.byref(pa),
                                    ctypes.byref(extra))
        return f"{maj.value}.{mi.value}.{pa.value}"

    def read_header(self, path):
        """openexr: header via the real OpenEXRCore C API
        (exr_start_read with NULL initializer = defaults)."""
        lib = self._exr_core()
        ctx = ctypes.c_void_p()
        rv = lib.exr_start_read(ctypes.byref(ctx),
                                str(path).encode(), None)
        if rv != 0:
            raise ValueError(f"exr_start_read({path}) rv={rv}")
        try:
            class Box(ctypes.Structure):
                _fields_ = [(n, ctypes.c_int) for n in
                            ("minx", "miny", "maxx", "maxy")]
            count, chunks, comp = (ctypes.c_int(), ctypes.c_int(),
                                   ctypes.c_int())
            dw, dp = Box(), Box()
            lib.exr_get_count(ctx, ctypes.byref(count))
            lib.exr_get_data_window(ctx, 0, ctypes.byref(dw))
            lib.exr_get_display_window(ctx, 0, ctypes.byref(dp))
            lib.exr_get_chunk_count(ctx, 0, ctypes.byref(chunks))
            lib.exr_get_compression(ctx, 0, ctypes.byref(comp))
            return {"parts": count.value,
                    "data_window": [dw.minx, dw.miny, dw.maxx, dw.maxy],
                    "display_window": [dp.minx, dp.miny, dp.maxx,
                                       dp.maxy],
                    "width": dw.maxx - dw.minx + 1,
                    "height": dw.maxy - dw.miny + 1,
                    "chunk_count": chunks.value,
                    "compression": comp.value,
                    "via": "OpenEXRCore C API (ctypes)"}
        finally:
            lib.exr_finish(ctypes.byref(ctx))

    def write_rgb(self, path, rows):
        """openexr: write float RGB rows via the OpenEXR Python
        module (own interpreter or Blender Python)."""
        code = (
            "import sys, json, array, OpenEXR, Imath\n"
            "p=json.load(sys.stdin); rows=p['rows']\n"
            "h=len(rows); w=len(rows[0])\n"
            "hdr=OpenEXR.Header(w,h)\n"
            "hdr['channels']={c:Imath.Channel(Imath.PixelType("
            "Imath.PixelType.FLOAT)) for c in 'RGB'}\n"
            "out=OpenEXR.OutputFile(p['path'],hdr)\n"
            "ch={c:array.array('f',[rows[y][x][i] for y in range(h)"
            " for x in range(w)]).tobytes() "
            "for i,c in enumerate('RGB')}\n"
            "out.writePixels(ch); out.close()\n"
            "print(json.dumps({'width':w,'height':h,"
            "'version':OpenEXR.__version__}))\n")
        return self._run_python_json(
            code, {"path": str(path),
                   "rows": [[[float(c) for c in px[:3]] for px in row]
                            for row in rows]})

    def read_rgb(self, path):
        code = (
            "import sys, json, array, OpenEXR, Imath\n"
            "p=json.load(sys.stdin)\n"
            "f=OpenEXR.InputFile(p['path'])\n"
            "dw=f.header()['dataWindow']\n"
            "w=dw.max.x-dw.min.x+1; h=dw.max.y-dw.min.y+1\n"
            "pt=Imath.PixelType(Imath.PixelType.FLOAT)\n"
            "ch={c:array.array('f',f.channel(c,pt)) for c in 'RGB'}\n"
            "rows=[[[ch[c][y*w+x] for c in 'RGB'] for x in range(w)]"
            " for y in range(h)]\n"
            "print(json.dumps({'width':w,'height':h,'rows':rows,"
            "'version':OpenEXR.__version__}))\n")
        return self._run_python_json(code, {"path": str(path)})

    # version() unified
    def version_str(self):
        if self.name == "blender":
            return self.blender_version()
        if self.name == "embree":
            return self.embree_version()
        if self.name == "openexr":
            return self.exr_version()
        return self.entry.get("version")


def load(name: str) -> ExtLib:
    """Load a library handle, or raise ExtLibUnavailable with the
    install hint.  Never substitutes a native parser."""
    entry = require(name)
    return ExtLib(name=entry["name"], entry=entry)


# ------------------------------------------------------- plugin registry
PLUGIN = {"name": "extlib", "version": "1.0.0",
          "api": ">=1.0.0,<2.0.0", "entry": "extlib:register",
          "description": "A17-3 unified runtime external-library "
                         "registry (assimp/pxr/oidn/openvdb/embree/"
                         "alembic/openexr/blender, optional, "
                         "not vendored)"}


def register(api) -> dict:
    """ashen_easy.plugins entry point: register each *available*
    library as importer/exporter/format/node extension
    ``extlib:<name>`` holding its ExtLib handle; log the missing
    ones with install hints instead of registering fakes."""
    registered, missing = [], {}
    for name, spec in SPECS.items():
        entry = detect(name)
        if not entry["available"]:
            missing[name] = spec.install_hint
            api.log(f"extlib {name}: unavailable "
                    f"({entry.get('missing_reason')}); "
                    f"install: {spec.install_hint}")
            continue
        handle = ExtLib(name=name, entry=entry)
        for kind in spec.plugin_kinds:
            api.register_extension(kind, f"extlib:{name}", handle,
                                   replace=True)
        registered.append(name)
        api.log(f"extlib {name}: {entry['route']} "
                f"{entry.get('path')} v{entry.get('version')}")
    return {"registered": registered, "missing": missing}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "detect"
    if cmd == "detect":
        print(json.dumps(detect(refresh=True), indent=1, default=str))
        return 0
    if cmd == "require" and len(argv) == 2:
        try:
            print(json.dumps(require(argv[1]), indent=1, default=str))
            return 0
        except ExtLibUnavailable as e:
            print(str(e), file=sys.stderr)
            return 2
    if cmd == "selftest":
        d = detect(refresh=True)
        for name, e in d.items():
            print(f"{name:8} {'OK ' if e['available'] else 'NO '} "
                  f"{e['route'] or '-':22} v{e['version'] or '?'} "
                  f"{e['path'] or e.get('missing_reason', '')}")
        return 0
    print(__doc__.split("CLI:")[1].strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
