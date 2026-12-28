# EmberEngine

**Toward Blender-level 3D filmmaking for AI agents — very easy Python API, Rust-accelerated core, fast main render. Not Blender parity yet (see honest status).**

EmberEngine is a fork/extension of [Ashen Engine](https://github.com/nkieswetter/ashen-engine) (Apache-2.0, see root `LICENSE`, `NOTICE`, `NOTICES.md`, `CC-BY-4.0.txt` and `Ashen Core/LICENSE.txt`; upstream README preserved as `UPSTREAM-ASHEN-README.md`). Built for AI agents: no GUI, no modelling, no 2D — full 3D only.

## Honest status (2026-12-28)
- Breadth **874/1,038 sub-features (84.3%)** confirmed, advanced **104/120 (86.7%)** confirmed. Wave25 adjudicated: +134 flips of ~210 candidates (~76 rejected: duplicates already PASS, oidn external stand-in with no OIDN binary, exr sequence command-only, non-frozen/proof-absent rows). Not Blender parity yet: A14 beauty still NO by eye, A18 realtime 4K60 still NO, RAM still not below Ashen main (reduction last). Formats 39 native import / 38 export incl GLB/OBJ/FBX. Speed wave25: geometry 1.6-11.5x vs main, Material construct 0.959x still <1 (named), linear_rgb 23.4x, Mesh 2.65x, scene load courtyard 4.28x/mobile 9.01x; Rust matrix 3.5-758x (tiny physics gated ~1.0x, image blur/resize no Rust kernel). Main render 3.06-4.41x vs Ashen was wave15 ABBA, stale until rerun on current tree.
- Main render **3.06–4.41× faster than Ashen main** (720p ABBA, wave15, all measured scenes ≥3×; main render only, not every operation, not re-measured in wave22/23).
- RAM is **not yet below main** — fork-easy peak RSS (VmHWM) +4.0% (colonnade) to +17.4% (meridian) vs upstream in `proof/ram_baseline.md`; RAM reduction is the last phase, not claimed done. Do not claim lower RAM.
- Repo ~41.52MB / 1,399 files (<100MB), proof compressed/selected (raw proof + Rust target/ excluded), no feature removed.

## Features
Animation (keyframes/NLA/drivers/camera paths), rigging/IK/skinning, physics, cloth/soft-body/hair, liquid, destruction, force fields, volumes (smoke/fire/fog), pathtracing + denoiser, PBR raster, SSS, geometry nodes, scatter/instancing (100k), materials/textures/HDRI, multilight + shadow atlas, light probes/DDGI, compositor, passes/AOV/cryptomatte/EXR, baking, Freestyle, camera DOF/motion blur/distortion, tracking/matchmove, VSE + audio, OCIO/AgX, encoder pipe (9:16 Shorts 60fps, batch resume), text3D, curves, assets, CLI.

Formats: 14 import/export formats roundtrip-proved in `proof/formats_roundtrip.md` — **GLB/glTF, OBJ** (native), STL, PLY, OFF (native, with limits: STL geometry-only, OFF normals-only), and native-basic **FBX** (binary 7.x + ASCII subset: mesh/normals/UVs/materials/skin/Lcl animation, no blend shapes, SDK interop unverified), DAE, 3DS (geometry-only), X3D, USDA/USDZ (not USDC), Alembic-Ogawa (not HDF5 `.abc`), BVH (skeleton-only). `.blend` and USDC need external libraries and are not supported natively.

Animation note: keyframes/NLA/drivers/camera paths are in `animation.py` (proof: `proof/animation_depth.json`); `make_video` moves the camera only — object animation needs your frame loop, video capped 720p/900 frames (see `docs/CHEAT_SHEET.md` §9).

## Quick start
See `docs/CHEAT_SHEET.md`, `docs/EXAMPLES.md`, `docs/GOLDEN.md` (30-line unseen film; identical copies in `contrib/ashen_easy/`), `docs/STATUS.md` for counts/speed/RAM, and `contrib/ashen_rust/README.md` for the Rust core.

```python
# Easy API lives in contrib/ashen_easy — see CHEAT_SHEET.md for exact calls
```

## Layout
- `Ashen Core/` — upstream core + fast renderer changes
- `contrib/ashen_easy/` — easy AI-agent API (Python)
- `contrib/ashen_rust/` — Rust acceleration crates
- `proof/` — compressed best proof + JSON records (`proof/PROOF_INDEX.md`)
- `docs/` — full documentation

## Licence
Apache-2.0 for eligible original software/guide text (upstream + additions) — see root `LICENSE` and `NOTICE`. CC BY 4.0 for named upstream pictures/textures (`CC-BY-4.0.txt`, `NOTICES.md`). USGS terrain and dependencies keep their own terms. Keep notices/attribution.
