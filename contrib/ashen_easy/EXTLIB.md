# A17-3 — unified runtime external-library registry (`extlib.py`)

One registry for the eight real third-party libraries EmberEngine can
use when installed, and must gracefully do without when not:
**assimp, pxr (OpenUSD), OIDN, OpenVDB, Embree, Alembic, OpenEXR,
Blender (headless bpy, wave34)**.
Nothing is vendored, nothing is auto-installed; only discovery +
thin functional shims ship (kilobytes). Native parsers
(`formats.py`, `usd_abc.py`, `vdb_io.py`) are never relabelled as
these libraries.

```python
from ashen_easy import extlib
extlib.detect()                 # {name: entry} -- never raises
extlib.detect("embree")         # one entry: available/route/path/…
extlib.available("pxr")         # bool
emb = extlib.load("embree")     # handle, or ExtLibUnavailable+hint
emb.intersect_triangles(verts, faces, origin, direction)
extlib.load("oidn").denoise(image)            # list or numpy HxWx3
extlib.load("pxr").load_mesh("scene.usdc")    # real pxr
extlib.load("assimp").load_mesh("model.blend")
extlib.load("openvdb").create_level_set_sphere(10, (0,0,0), 1, 3,
                                               out="sphere.vdb")
extlib.load("openexr").read_header("frame.exr")
extlib.load("alembic").dump("cache.abc")
extlib.load("blender").load_blend("scene.blend")  # modern zstd DNA
extlib.load("blender").convert("scene.blend", "cache.abc")
```

CLI: `python -m ashen_easy.extlib selftest|detect|require NAME`.

## Discovery (runtime only)

System lib dirs + `find_library` + `PATH`; `EMBER_EXTLIB_HOME` /
`EMBER_EXTLIB_SEARCH_PATHS` prefixes; per-library
`EMBER_EXTLIB_<NAME>_LIB|_BIN|_HOME` plus wave28 names
(`EMBER_EXTLIB_ASSIMP_LIB`, `EMBER_EXTLIB_ALEMBIC_TOOL`,
`EMBER_EXTLIB_USD_HOME`, `OIDN_DENOISE_BIN`, `OIDN_HOME`); and
well-known user installs, each verified on disk: `~/workspace/tools/*`
(OIDN tarballs), `~/workspace/wave27_external` (pxr/pyassimp pylibs,
Alembic install + `abc_tool`), Blender bundles
(`~/workspace/*/tools/blender-*/lib` + its bundled Python, which
ships `openvdb`/`OpenEXR` modules).
`EMBER_EXTLIB_DISABLE=assimp,pxr` forces graceful-missing (tests).

Honesty rules: a Python wrapper without its native library
(pyassimp without libassimp) is **not** available; an `abc_tool`
whose shared-lib deps `ldd` cannot resolve is **not** available;
`load()` raises `ExtLibUnavailable` with the install hint instead of
substituting a native parser.

## Plugin registry

`extlib.register(api)` plugs into `ashen_easy.plugins`
(`plugins.manager.load_module(extlib)`): each available library
registers `importer`/`exporter`/`format`/`node` extensions named
`extlib:<name>` holding its handle; missing ones are logged with
install hints, never registered as fakes.

## Routes per library

| Library | Route when present | Functional shim |
|---|---|---|
| assimp | ctypes libassimp (wave28), CLI fallback | `load_mesh`, `export`, `extensions`, `export_formats` |
| pxr | pxr Python (system or pylibs root added to `sys.path` on load) | `load_mesh`, `export_mesh` (USDC) |
| oidn | `oidnDenoise` CLI over PFM (`-d cpu --hdr … --alb/--nrm -o`) | `denoise` (list/numpy, guides optional) |
| openvdb | `openvdb` Python module (own interpreter or Blender Python subprocess) + ctypes `openvdb::initialize()` | `initialize`, `create_level_set_sphere`, `read_grid_info` |
| embree | ctypes libembree4 (triangle=0, index buf=0, vertex buf=1, UINT3=20483, FLOAT3=36867; `rtcIntersect1(scene, rayhit, NULL)` — the NULL third arg is required from C) | `version_str`, `intersect_triangles` |
| alembic | `abc_tool` subprocess, else Blender's bundled Alembic C++ (`blender-alembic`, portable; `EMBER_EXTLIB_ALEMBIC_ROUTE=blender` forces) | `dump`, `write_cube`, `convert` |
| blender | headless `blender -b --python` (PATH, `EMBER_EXTLIB_BLENDER_BIN`, tarball bundles) | `load_blend`, `convert`, `alembic_export`, `dump_abc`, `version` |
| openexr | OpenEXRCore C API via ctypes (`exr_start_read(…, NULL)`) + `OpenEXR` Python module for pixels | `exr_version`, `read_header`, `write_rgb`, `read_rgb` |

## Why not vendored (100 MB cap)

Measured on this machine / wave27–28 proofs: pxr ~156 MB installed
(209 MB with Python libs), OIDN install ~107 MB, libopenvdb
58,241,856 B, libembree4 27,806,856 B, libassimp 7,547,664 B,
libAlembic 2,592,872 B. Vendoring all seven is impossible under the
cap; vendoring any subset buys platform-specific binaries and stale
versions. Policy: vendor none, detect optional installs at runtime.
Cost, stated plainly: Blend/USDC/Alembic/OIDN/VDB/Embree/EXR-library
features work only where the user installed the library; elsewhere
the registry refuses with a hint and native parsers cover what they
honestly cover.

## Proof (this machine, `proof_a17_3_extlib.py`)

Measured run in `proof/a17_3_extlib.json`; tests in
`tests/test_extlib_registry.py`. Summary of the wave32 run (7/7 PASS;
wave31 was 5/7 with assimp/Alembic graceful-NO after a VM reset):

| Library | Verdict | Evidence |
|---|---|---|
| assimp | PASS (wave32) | system `libassimp5 5.3.1+ds-2build1` back (apt download 2.27MB); box OBJ 12 faces dims [2,3,4] → GLB → re-import 12 faces, 70 import extensions / 22 export formats via ctypes libassimp 5.3.0 (detect version label 5.2.5 is the pyassimp dist-info). pip pyassimp 5.2.5 (101KB sdist) also roundtrips in a venv but needs system libassimp + setuptools on Python 3.12 (distutils). |
| pxr 26.11 | PASS | cube → USDC (`PXR-USDC` magic) → load 8 verts/12 faces; third-party elephant USDC loads |
| oidn 2.5.1 | PASS | 64×64 noisy gradient denoise, MSE vs clean drops >2× (measured in JSON) |
| openvdb 13.0.0 | PASS | `openvdb::v13_0::initialize()` called; level-set sphere 7,674 active voxels, .vdb write/read-back count equal |
| embree 4.4.1 | PASS | device version probe; triangle hit t=1.0, u=0.25, v=0.5 exact; miss ray no hit; clean process exit |
| alembic | PASS (wave32) | libAlembic 1.8.8 + `abc_tool` (wave27 build, outside repo) resolve again now that system `libimath-3-1-29t64 3.1.9` is installed; Ogawa cube write → dump 8 verts/6 faces. No apt/pip Alembic C++ exists (both `alembic` packages are SQLAlchemy migrations, verified); fresh machines need a source build + `EMBER_EXTLIB_ALEMBIC_TOOL`, else graceful refusal. |
| openexr 3.4.10 | PASS | write RGB EXR via Python module, header via OpenEXRCore C API (8×6), read back exact; existing proof EXR header read |

Registry checks: all 7 registered, plugin extensions only for
available libraries, `EMBER_EXTLIB_DISABLE` probe `False False`,
added bytes ≪ 100 MB cap, `vendored: false`.

## Wave34 — frozen set FBX/Alembic/Blend/USDC (portable route)

Measured before: modern zstd-compressed `.blend` **fails** in assimp
("BLENDER magic bytes are missing"); Alembic only via a non-portable
source build. Standalone Alembic has no apt library package
(`libalembic-dev`: no apt entry; `alembic` apt/pip = SQLAlchemy) and
no PyPI wheel — that is the exact blocker for a standalone route.
Fix: Blender registered as the 8th library. `apt install blender`
(noble candidate 4.0.2) or the official tarball gives, with no
source build: modern Blend import/export, Alembic import/export
(bundled Alembic C++), FBX and USDC export. `formats.load_model`
now routes `.blend` to Blender (assimp fallback), `via="blender"`
forces it, and `save_model` writes `.blend`/`.usdc` through
Blender. Proof: `proof_wave34_a17_3.py` -> `proof/wave34_a17_3.md`
(10/10: assimp-blend failure recorded, Blend 3909v/7700f/5 mats,
Blend+USDC roundtrips cross-read by pxr, FBX cross-read by
assimp+native, Alembic cross-read by Blender+native Ogawa+abc_tool,
graceful refusal). Limits: evaluated geometry+materials only (no
armature/animation/node graph); Autodesk FBX SDK still absent;
Blender bundle ~1.3GB external, never vendored.
