"""ashen_easy.wave28_extlib -- A17-3 real external libraries, optional.

Detection + loader shims for the real libraries behind the formats the
native parsers cannot honestly claim:

* assimp  (BSD-3)      -- Blend/FBX/... import, many exporters.
* Alembic C++ (BSD-3)  -- Ogawa (and HDF5 if built that way) .abc.
* OpenUSD pxr (Modified Apache-2.0) -- binary USDC read/write.
* OpenEXR / OIDN / Embree -- detection only here (no loader shim yet).

Nothing is vendored and nothing is auto-installed: vendoring pxr alone
(~156 MB, wave27 proof) breaks the 100 MB repo cap, so these stay
*optional system / user installs* discovered at runtime.  See
``wave28_extlib.md`` for the measured size tradeoff.

What actually runs depends on the machine.  ``detect()`` reports, per
library, exactly what was found (path, version if cheaply probeable,
on-disk bytes) without importing heavy packages.  Loaders raise
:class:`ExtLibUnavailable` with an install hint when their library is
absent -- they never fall back to a native parser and call it the
library.  (Native parsers live in ``formats.py`` / ``usd_abc.py`` and
are labelled native there.)

assimp route, in order: ``pyassimp`` if importable, else a direct
ctypes binding to system ``libassimp`` (no Python package needed --
this is the route proven in wave28, where libassimp 5.3 + the
``assimp`` CLI are installed but pyassimp/pxr are not), else the
``assimp`` CLI for file-to-file conversion only.

Overrides (env): ``EMBER_EXTLIB_ASSIMP_LIB`` (path to libassimp.so),
``EMBER_EXTLIB_ALEMBIC_TOOL`` (path to an abc dump/write tool such as
the wave27 ``wave27_abc_tool.cpp`` build), ``EMBER_EXTLIB_USD_HOME``
(prefix containing ``lib/python*/pxr`` -- added to sys.path on use).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import importlib.util
import os
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["ExtLibUnavailable", "ExtMesh", "detect", "describe",
           "assimp_load", "assimp_export", "assimp_cli_convert",
           "assimp_extensions", "assimp_export_formats",
           "alembic_dump", "alembic_write_cube", "pxr_load", "pxr_export",
           "SIZE_TRADEOFF"]

HERE = Path(__file__).resolve().parent


class ExtLibUnavailable(RuntimeError):
    """The real external library is not installed; nothing was faked."""


@dataclass
class ExtMesh:
    """Library-loaded geometry, merged across meshes, triangulated."""
    vertices: list[tuple[float, float, float]] = field(default_factory=list)
    faces: list[tuple[int, int, int]] = field(default_factory=list)
    normals: list[tuple[float, float, float]] = field(default_factory=list)
    uvs: list[tuple[float, float]] = field(default_factory=list)
    mesh_count: int = 0
    camera_count: int = 0
    light_count: int = 0
    material_count: int = 0
    via: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)

    @property
    def face_count(self) -> int:
        return len(self.faces)

    def bbox(self):
        if not self.vertices:
            return None
        lo = tuple(min(v[i] for v in self.vertices) for i in range(3))
        hi = tuple(max(v[i] for v in self.vertices) for i in range(3))
        return lo, hi


# --------------------------------------------------------------- sizes
# Measured numbers.  "wave28" = measured on this machine in the wave28
# proof run; "wave27 proof" = proof/wave27_final_gaps_libraries.json
# (external installs that are NOT on this machine's PATH/sys.path now).
SIZE_TRADEOFF = {
    "repo_cap_bytes": 100 * 1024 * 1024,
    "libassimp_so_bytes_wave27": 7_547_664,
    "pyassimp_mb_wave27": 1,
    "libalembic_so_bytes_wave27": 2_592_872,
    "alembic_install_mb_wave27": 5,
    "pxr_mb_wave27": 156,
    "pxr_pylibs_total_mb_wave27": 209,
    "verdict": (
        "assimp (+pyassimp) and Alembic C++ would each fit under the "
        "100MB cap if vendored, pxr alone (156MB, 209MB with its "
        "Python libs) would not; vendoring all three is impossible "
        "under the cap.  Policy: vendor none of them -- detect "
        "optional system/user installs at runtime, ship only these "
        "shims (kilobytes).  Cost: Blend/USDC/HDF5-Alembic work only "
        "where the user installed the library; native parsers cover "
        "the rest and are never relabelled as the library."),
}


def _bytes(p: Path | None) -> int | None:
    try:
        return p.stat().st_size if p and p.is_file() else None
    except OSError:
        return None


def _pkg_dir_bytes(spec) -> int | None:
    """Size of an installed python package dir (bounded walk)."""
    locs = list(spec.submodule_search_locations or []) if spec else []
    if not locs:
        return _bytes(Path(spec.origin)) if spec and spec.origin else None
    total, seen = 0, 0
    for root in locs:
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                seen += 1
                if seen > 20000:
                    return total
                total += _bytes(Path(dirpath) / f) or 0
    return total


def _find_libassimp() -> Path | None:
    env = os.environ.get("EMBER_EXTLIB_ASSIMP_LIB")
    if env and Path(env).is_file():
        return Path(env)
    found = ctypes.util.find_library("assimp")
    cands = []
    if found:
        cands += [Path("/lib/x86_64-linux-gnu") / found,
                  Path("/usr/lib/x86_64-linux-gnu") / found,
                  Path("/usr/lib") / found, Path("/usr/local/lib") / found]
    for d in ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
              "/usr/lib", "/usr/local/lib"):
        cands += sorted(Path(d).glob("libassimp.so*"), reverse=True)
    for c in cands:
        if c.is_file() and not c.is_symlink():
            return c
    for c in cands:
        if c.exists():
            return c
    return None


def _alembic_tool() -> Path | None:
    env = os.environ.get("EMBER_EXTLIB_ALEMBIC_TOOL")
    if env and Path(env).is_file():
        return Path(env)
    for name in ("abc_tool", "ember_abc_tool"):
        w = shutil.which(name)
        if w:
            return Path(w)
    return None


def detect() -> dict[str, Any]:
    """Report what is really installed.  Imports nothing heavy:
    find_spec + PATH + file stats + (assimp only) a ctypes version
    probe of the system shared library."""
    out: dict[str, Any] = {}

    lib = _find_libassimp()
    cli = shutil.which("assimp")
    py = importlib.util.find_spec("pyassimp")
    version = None
    if lib:
        try:
            version = _assimp_lib().version
        except Exception as e:  # present but unloadable: say so
            version = f"unloadable: {e}"
    out["assimp"] = {
        "available": bool(lib or cli or py),
        "route": ("pyassimp" if py else "ctypes-libassimp" if lib
                  else "cli-only" if cli else None),
        "libassimp": str(lib) if lib else None,
        "libassimp_bytes": _bytes(lib),
        "cli": cli, "cli_bytes": _bytes(Path(cli)) if cli else None,
        "pyassimp": bool(py),
        "pyassimp_bytes": _pkg_dir_bytes(py) if py else None,
        "version": version,
        "licence": "BSD-3",
        "install_hint": "apt install libassimp5 assimp-utils "
                        "(pyassimp optional: pip install pyassimp)",
    }

    tool = _alembic_tool()
    abc_lib = None
    for d in ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
              "/usr/lib", "/usr/local/lib"):
        hits = sorted(Path(d).glob("libAlembic.so*"), reverse=True)
        if hits:
            abc_lib = hits[0]
            break
    out["alembic_cpp"] = {
        "available": bool(tool),
        "route": "abc-tool-subprocess" if tool else None,
        "tool": str(tool) if tool else None,
        "tool_bytes": _bytes(tool),
        "libAlembic_system": str(abc_lib) if abc_lib else None,
        "libAlembic_bytes": _bytes(abc_lib),
        "python_alembic_note": "pip 'alembic' is SQLAlchemy migrations, "
                               "NOT this library; no PyPI wheel exists",
        "licence": "BSD-3",
        "install_hint": "build Alembic C++ from source (Ogawa; HDF5 "
                        "optional), build wave27_abc_tool.cpp against "
                        "it, set EMBER_EXTLIB_ALEMBIC_TOOL=<tool>",
    }

    pxr = importlib.util.find_spec("pxr")
    usd_home = os.environ.get("EMBER_EXTLIB_USD_HOME")
    out["pxr_usd_core"] = {
        "available": bool(pxr),
        "route": "pxr-python" if pxr else None,
        "pxr_origin": pxr.origin if pxr else None,
        "pxr_bytes": _pkg_dir_bytes(pxr) if pxr else None,
        "usdcat_cli": shutil.which("usdcat"),
        "usd_home_env": usd_home,
        "licence": "Modified Apache-2.0",
        "install_hint": "pip install usd-core (~156MB installed; "
                        "external only, never vendored under 100MB cap)",
    }

    for name, mod, libname, hint in (
            ("openexr", "OpenEXR", "OpenEXR",
             "pip install OpenEXR / apt install libopenexr-dev"),
            ("oidn", "oidn", "OpenImageDenoise",
             "Intel Open Image Denoise release tarball"),
            ("embree", "pyembree", "embree4",
             "Intel Embree release tarball")):
        spec = importlib.util.find_spec(mod)
        found = ctypes.util.find_library(libname)
        out[name] = {"available": bool(spec or found),
                     "python_module": bool(spec),
                     "shared_lib": found,
                     "route": "detection-only (no loader shim yet)",
                     "install_hint": hint}
    imath = ctypes.util.find_library("Imath")
    out["imath"] = {"available": bool(imath), "shared_lib": imath,
                    "route": "detection-only (Alembic/OpenEXR dependency)"}
    out["size_tradeoff"] = SIZE_TRADEOFF
    return out


# ------------------------------------------------- assimp via ctypes
class _Vec3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float),
                ("z", ctypes.c_float)]


class _Face(ctypes.Structure):
    _fields_ = [("mNumIndices", ctypes.c_uint),
                ("mIndices", ctypes.POINTER(ctypes.c_uint))]


class _AiString(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint), ("data", ctypes.c_char * 1024)]


class _Mesh(ctypes.Structure):
    _fields_ = [
        ("mPrimitiveTypes", ctypes.c_uint),
        ("mNumVertices", ctypes.c_uint),
        ("mNumFaces", ctypes.c_uint),
        ("mVertices", ctypes.POINTER(_Vec3)),
        ("mNormals", ctypes.POINTER(_Vec3)),
        ("mTangents", ctypes.POINTER(_Vec3)),
        ("mBitangents", ctypes.POINTER(_Vec3)),
        ("mColors", ctypes.c_void_p * 8),
        ("mTextureCoords", ctypes.POINTER(_Vec3) * 8),
        ("mNumUVComponents", ctypes.c_uint * 8),
        ("mFaces", ctypes.POINTER(_Face)),
        ("mNumBones", ctypes.c_uint),
        ("mBones", ctypes.c_void_p),
        ("mMaterialIndex", ctypes.c_uint),
        ("mName", _AiString),
        ("mNumAnimMeshes", ctypes.c_uint),
        ("mAnimMeshes", ctypes.c_void_p),
        ("mMethod", ctypes.c_uint),
    ]


class _Scene(ctypes.Structure):
    _fields_ = [
        ("mFlags", ctypes.c_uint),
        ("mRootNode", ctypes.c_void_p),
        ("mNumMeshes", ctypes.c_uint),
        ("mMeshes", ctypes.POINTER(ctypes.POINTER(_Mesh))),
        ("mNumMaterials", ctypes.c_uint),
        ("mMaterials", ctypes.c_void_p),
        ("mNumAnimations", ctypes.c_uint),
        ("mAnimations", ctypes.c_void_p),
        ("mNumTextures", ctypes.c_uint),
        ("mTextures", ctypes.c_void_p),
        ("mNumLights", ctypes.c_uint),
        ("mLights", ctypes.c_void_p),
        ("mNumCameras", ctypes.c_uint),
        ("mCameras", ctypes.c_void_p),
        ("mMetaData", ctypes.c_void_p),
        ("mName", _AiString),
        ("mNumSkeletons", ctypes.c_uint),
        ("mSkeletons", ctypes.c_void_p),
        ("mPrivate", ctypes.c_void_p),
    ]


class _ExportDesc(ctypes.Structure):
    _fields_ = [("id", ctypes.c_char_p),
                ("description", ctypes.c_char_p),
                ("fileExtension", ctypes.c_char_p)]


# aiPostProcessSteps (assimp/postprocess.h)
_PP_JOIN = 0x2
_PP_TRIANGULATE = 0x8
_PP_GEN_SMOOTH_NORMALS = 0x40
_PP_SORT_BY_PTYPE = 0x8000


class _Assimp:
    def __init__(self, path: Path):
        self.path = path
        self.lib = ctypes.CDLL(str(path))
        L = self.lib
        L.aiImportFile.restype = ctypes.POINTER(_Scene)
        L.aiImportFile.argtypes = [ctypes.c_char_p, ctypes.c_uint]
        L.aiReleaseImport.argtypes = [ctypes.POINTER(_Scene)]
        L.aiExportScene.restype = ctypes.c_int
        L.aiExportScene.argtypes = [ctypes.POINTER(_Scene),
                                    ctypes.c_char_p, ctypes.c_char_p,
                                    ctypes.c_uint]
        L.aiGetErrorString.restype = ctypes.c_char_p
        L.aiGetExtensionList.argtypes = [ctypes.POINTER(_AiString)]
        L.aiIsExtensionSupported.restype = ctypes.c_int
        L.aiIsExtensionSupported.argtypes = [ctypes.c_char_p]
        L.aiGetExportFormatCount.restype = ctypes.c_size_t
        L.aiGetExportFormatDescription.restype = ctypes.POINTER(_ExportDesc)
        L.aiGetExportFormatDescription.argtypes = [ctypes.c_size_t]
        self.version = ".".join(str(getattr(L, f"aiGetVersion{s}")())
                                for s in ("Major", "Minor", "Patch"))

    def _err(self) -> str:
        raw = self.lib.aiGetErrorString()
        return raw.decode("utf-8", "replace") if raw else "unknown error"

    def import_scene(self, path: str | Path):
        scene = self.lib.aiImportFile(
            str(path).encode(),
            _PP_JOIN | _PP_TRIANGULATE | _PP_GEN_SMOOTH_NORMALS
            | _PP_SORT_BY_PTYPE)
        if not scene:
            raise ValueError(f"assimp could not import {path}: {self._err()}")
        return scene

    def to_extmesh(self, scene) -> ExtMesh:
        s = scene.contents
        out = ExtMesh(mesh_count=s.mNumMeshes,
                      camera_count=s.mNumCameras,
                      light_count=s.mNumLights,
                      material_count=s.mNumMaterials,
                      via=f"assimp {self.version} (ctypes libassimp)")
        for mi in range(s.mNumMeshes):
            m = s.mMeshes[mi].contents
            base = len(out.vertices)
            for i in range(m.mNumVertices):
                v = m.mVertices[i]
                out.vertices.append((v.x, v.y, v.z))
                if m.mNormals:
                    n = m.mNormals[i]
                    out.normals.append((n.x, n.y, n.z))
                if m.mTextureCoords[0]:
                    t = m.mTextureCoords[0][i]
                    out.uvs.append((t.x, t.y))
            for fi in range(m.mNumFaces):
                f = m.mFaces[fi]
                if f.mNumIndices == 3:
                    out.faces.append(tuple(base + f.mIndices[k]
                                           for k in range(3)))
                elif f.mNumIndices > 3:  # fan, if triangulate missed it
                    idx = [base + f.mIndices[k]
                           for k in range(f.mNumIndices)]
                    out.faces += [(idx[0], idx[k], idx[k + 1])
                                  for k in range(1, len(idx) - 1)]
        return out


_ASSIMP: _Assimp | None = None


def _assimp_lib() -> _Assimp:
    global _ASSIMP
    if _ASSIMP is None:
        lib = _find_libassimp()
        if lib is None:
            raise ExtLibUnavailable(
                "assimp not installed (no libassimp, no pyassimp); "
                "install: apt install libassimp5 assimp-utils")
        _ASSIMP = _Assimp(lib)
    return _ASSIMP


def assimp_extensions() -> list[str]:
    """Import extensions the installed libassimp claims to support."""
    a = _assimp_lib()
    s = _AiString()
    a.lib.aiGetExtensionList(ctypes.byref(s))
    raw = s.data[:s.length].decode("utf-8", "replace")
    return sorted(e.lstrip("*.").lower() for e in raw.split(";") if e)


def assimp_export_formats() -> list[dict[str, str]]:
    a = _assimp_lib()
    out = []
    for i in range(a.lib.aiGetExportFormatCount()):
        d = a.lib.aiGetExportFormatDescription(i).contents
        out.append({"id": d.id.decode(), "ext": d.fileExtension.decode(),
                    "description": d.description.decode()})
    return out


def assimp_load(path: str | Path) -> ExtMesh:
    """Load any assimp-supported file (incl. .blend/.fbx) via the real
    library.  ctypes route; pyassimp not required."""
    a = _assimp_lib()
    scene = a.import_scene(path)
    try:
        mesh = a.to_extmesh(scene)
    finally:
        a.lib.aiReleaseImport(scene)
    if mesh.vertex_count == 0:
        raise ValueError(f"assimp found no vertices in {path}")
    return mesh


def assimp_export(src: str | Path, dst: str | Path,
                  format_id: str | None = None) -> Path:
    """Import ``src`` with assimp and export to ``dst`` with assimp's
    own exporter (format_id inferred from dst suffix if omitted)."""
    a = _assimp_lib()
    dst = Path(dst)
    if format_id is None:
        ext = dst.suffix.lstrip(".").lower()
        match = [f for f in assimp_export_formats() if f["ext"] == ext]
        if not match:
            raise ValueError(
                f"assimp has no exporter for .{ext}; have: "
                + ", ".join(f["id"] for f in assimp_export_formats()))
        # Prefer the plain variant (obj over objnomtl, gltf2/glb2).
        format_id = sorted(match, key=lambda f: len(f["id"]))[0]["id"]
        if ext == "gltf":
            format_id = "gltf2"
        if ext == "glb":
            format_id = "glb2"
    scene = a.import_scene(src)
    try:
        rc = a.lib.aiExportScene(scene, format_id.encode(),
                                 str(dst).encode(), 0)
    finally:
        a.lib.aiReleaseImport(scene)
    if rc != 0 or not dst.is_file() or dst.stat().st_size == 0:
        raise ValueError(f"assimp export {src} -> {dst} ({format_id}) "
                         f"failed rc={rc}: {a._err()}")
    return dst


def assimp_cli_convert(src: str | Path, dst: str | Path) -> Path:
    """CLI fallback (only route when libassimp .so is absent but the
    ``assimp`` binary exists).  File-to-file; no geometry returned."""
    cli = shutil.which("assimp")
    if not cli:
        raise ExtLibUnavailable("assimp CLI not on PATH; install: "
                                "apt install assimp-utils")
    r = subprocess.run([cli, "export", str(src), str(dst)],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not Path(dst).is_file():
        raise ValueError(f"assimp CLI export failed: "
                         f"{(r.stderr or r.stdout).strip()[:400]}")
    return Path(dst)


# ------------------------------------------------------- Alembic C++
def _run_abc_tool(*args: str) -> str:
    tool = _alembic_tool()
    if tool is None:
        raise ExtLibUnavailable(
            "Alembic C++ tool not installed (no abc_tool on PATH, "
            "EMBER_EXTLIB_ALEMBIC_TOOL unset). Build Alembic 1.8.x "
            "from source + wave27_abc_tool.cpp; native Ogawa parsing "
            "in formats.py is NOT the Alembic library and is not "
            "substituted here.")
    r = subprocess.run([str(tool), *args], capture_output=True,
                       text=True, timeout=120)
    if r.returncode != 0:
        raise ValueError(f"abc_tool {args} failed rc={r.returncode}: "
                         f"{(r.stderr or r.stdout).strip()[:400]}")
    return r.stdout


def alembic_dump(path: str | Path) -> dict[str, Any]:
    """Dump an .abc archive via the real Alembic C++ library tool."""
    text = _run_abc_tool("dump", str(path))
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
            "total_verts": verts, "total_faces": faces, "raw": text}


def alembic_write_cube(path: str | Path) -> Path:
    """Write the tool's 8-vert/6-quad cube via Alembic Ogawa writer."""
    _run_abc_tool("write", str(path))
    if not Path(path).is_file():
        raise ValueError(f"abc_tool write produced no file at {path}")
    return Path(path)


# ------------------------------------------------------------- pxr
def _import_pxr():
    home = os.environ.get("EMBER_EXTLIB_USD_HOME")
    if home:
        for cand in sorted(Path(home).glob("lib/python*/site-packages")) \
                + [Path(home) / "lib" / "python", Path(home)]:
            if (cand / "pxr").is_dir() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
                break
    try:
        from pxr import Usd, UsdGeom  # noqa: F401
    except ImportError as e:
        raise ExtLibUnavailable(
            "OpenUSD pxr not installed; install: pip install usd-core "
            "(~156MB, external only). Native USDA parsing in "
            "formats.py is NOT pxr and is not substituted here.") from e
    return Usd, UsdGeom


def pxr_load(path: str | Path) -> ExtMesh:
    """Load USD/USDC/USDZ via real pxr.  Error contract (wave34):
    pxr absent -> ExtLibUnavailable with install hint; pxr present
    but the file corrupt/unreadable (pxr Tf.ErrorException at open
    or traversal) -> ValueError naming pxr, never a raw
    ErrorException."""
    if not Path(path).exists():
        raise FileNotFoundError(f"model file not found: {path}")
    try:
        return _pxr_load_inner(path)
    except (ValueError, ExtLibUnavailable, FileNotFoundError):
        raise
    except Exception as e:
        if type(e).__name__ == "ErrorException" or \
                type(e).__module__.startswith("pxr"):
            raise ValueError(
                f"pxr (usd-core) could not read {path} "
                f"(corrupt or unsupported USD file): {e}") from e
        raise


def _pxr_load_inner(path: str | Path) -> ExtMesh:
    Usd, UsdGeom = _import_pxr()
    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise ValueError(f"pxr could not open {path}")
    out = ExtMesh(via="pxr (usd-core)")
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get() or []
        counts = mesh.GetFaceVertexCountsAttr().Get() or []
        idx = mesh.GetFaceVertexIndicesAttr().Get() or []
        base = len(out.vertices)
        out.vertices += [(float(p[0]), float(p[1]), float(p[2]))
                         for p in pts]
        pos = 0
        for c in counts:
            face = [base + int(idx[pos + k]) for k in range(c)]
            pos += c
            out.faces += [(face[0], face[k], face[k + 1])
                          for k in range(1, len(face) - 1)]
        out.mesh_count += 1
    if out.vertex_count == 0:
        raise ValueError(f"pxr found no mesh points in {path}")
    return out


def pxr_export(mesh: ExtMesh, path: str | Path) -> Path:
    """Write ExtMesh as USD/USDC via real pxr (suffix picks flavour)."""
    Usd, UsdGeom = _import_pxr()
    stage = Usd.Stage.CreateNew(str(path))
    m = UsdGeom.Mesh.Define(stage, "/Mesh")
    m.CreatePointsAttr([tuple(v) for v in mesh.vertices])
    m.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    m.CreateFaceVertexIndicesAttr([i for f in mesh.faces for i in f])
    stage.GetRootLayer().Save()
    return Path(path)


def describe() -> dict[str, Any]:
    d = detect()
    return {"module": "wave28_extlib (A17-3 optional external libs)",
            "available": {k: v.get("available") for k, v in d.items()
                          if isinstance(v, dict) and "available" in v},
            "routes": {k: v.get("route") for k, v in d.items()
                       if isinstance(v, dict) and "route" in v},
            "vendored": False}
