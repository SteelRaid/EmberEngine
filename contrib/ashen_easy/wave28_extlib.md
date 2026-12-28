# Wave28 A17-3 — real external libraries (optional, not vendored)

Files: `wave28_extlib.py` (detection + loader shims, 23,865 B),
`wave28_extlib_proof.py`, `proof/wave28_extlib.json` (measured run).

## What really runs on this machine (wave28 proof, all checks pass)

| Library | Detected | Route | Proof |
|---|---|---|---|
| assimp 5.3.0 (lib) / 5.3.1 (apt pkg), BSD-3 | yes: `/lib/x86_64-linux-gnu/libassimp.so.5.3.0` (7,547,664 B) + `/usr/bin/assimp` CLI (117,096 B); **pyassimp NOT installed** | direct ctypes binding to libassimp (new: `formats.py via="assimp"` still requires pyassimp, so it cannot run here; this shim can) | 70 import extensions claimed by the lib incl. `blend`, `fbx`; **not** `abc`/`usd`/`usdc`. 22 exporters. Box 2×3×4 OBJ → load (20 verts after UV/normal splits, 12 faces, dims exact) → export + re-import via assimp for **stl, ply, glb, gltf, fbx, dae, obj, 3ds, x3d — all 9 keep 12 faces and exact 2/3/4 dims**. CLI convert also proven. Native `formats.load_model` reads the assimp-written GLB/FBX/OBJ (12 faces each) — interop, labelled native. |
| Alembic C++ 1.8.8, BSD-3 | **no** (no `abc_tool` on PATH, no system `libAlembic`, env unset) | subprocess shim for a `wave27_abc_tool.cpp`-style dump/write tool (`EMBER_EXTLIB_ALEMBIC_TOOL`) | Honest `ExtLibUnavailable` refusal asserted. Wave27 built it externally and proved Ogawa dump/write (`proof/wave27_final_gaps_libraries.json`); that install is not on this machine's PATH in wave28, so it was **not re-run** here. Native Ogawa parsing is never substituted. |
| OpenUSD pxr, Modified Apache-2.0 | **no** (no `pxr` module, no `usdcat`) | `pxr_load`/`pxr_export` shim (`EMBER_EXTLIB_USD_HOME` supported) | Honest refusal asserted; shim code is **untested in wave28** (wave26/27 proved pxr USDC read/write externally). Native USDA parsing is never substituted. |
| OpenEXR / OIDN / Embree | no | detection only, no loader shim yet | Reported absent. |
| Imath | yes (system lib) | detection only | Alembic/OpenEXR dependency, not a loader by itself. |

No `.blend` file was loaded in wave28 (extension support is the
library's own claim; Blend loading was proven in wave26/27 via
pyassimp on the same libassimp). No HDF5-flavour Alembic anywhere
(wave27 build was Ogawa-only). Autodesk FBX SDK itself: not installed;
assimp's FBX importer/exporter is the library route.

## Size tradeoff (100 MB repo cap = 104,857,600 B)

Measured wave27 external installs (`wave27_final_gaps_libraries.json`),
re-confirmed for libassimp in wave28:

- libassimp.so 7,547,664 B + pyassimp ~1 MB → would fit if vendored.
- Alembic install ~5 MB (libAlembic.so 2,592,872 B) → would fit.
- pxr ~156 MB (209 MB with its Python libs) → **breaks the cap alone**.
- All three ≈ 170 MB → impossible under the cap.

Policy: vendor none. Ship only the 24 KB shim; detect optional
system/user installs at runtime (`detect()` imports nothing heavy).
Cost, stated plainly: Blend/USDC/HDF5-Alembic work only where the
user installed the library; everywhere else the shims refuse with an
install hint and the native parsers cover what they honestly cover.
Vendoring assimp+Alembic (~13 MB) is technically possible but buys
platform-specific binaries, licence-notice upkeep and stale versions
for formats the native parsers mostly cover — not worth it; pxr can
never be vendored under this cap regardless.

## Integration note (not done here — other workers' files)

`formats.py::_load_assimp` requires pyassimp. Wiring it to fall back
to `wave28_extlib.assimp_load` when pyassimp is absent would make
`load_model(..., via="assimp")` work on any machine with just
libassimp installed, as proven here. Left for the formats owner.
