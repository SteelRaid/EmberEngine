# EmberEngine

**Blender-level 3D filmmaking for AI agents — very easy Python API, Rust-accelerated core, fast main render.**

EmberEngine is a fork/extension of [Ashen Engine](https://github.com/nkieswetter/ashen-engine) (Apache-2.0, see `Ashen Core/LICENSE.txt`, `NOTICE`, `NOTICES.md`; upstream README preserved as `UPSTREAM-ASHEN-README.md`). Built for AI agents: no GUI, no modelling, no 2D — full 3D only.

## Honest status (2026-12-28)
- Breadth **572/1,038 sub-features (55.1%)**, advanced **101/120 (84.2%)** — strict proof counts, not Blender parity yet.
- Main render **3.06–4.41× faster than Ashen main** (720p ABBA, all scenes ≥3×).
- RAM is **not yet below main** (+17% measured) — RAM reduction is the last phase, not claimed done.
- ~196k lines added vs upstream ~2,251 lines. Repo kept under 100MB: proof compressed/selected in `proof/`, no feature removed.

## Features
Animation (keyframes/NLA/drivers/camera paths), rigging/IK/skinning, physics, cloth/soft-body/hair, liquid, destruction, force fields, volumes (smoke/fire/fog), pathtracing + denoiser, PBR raster, SSS, geometry nodes, scatter/instancing (100k), materials/textures/HDRI, multilight + shadow atlas, light probes/DDGI, compositor, passes/AOV/cryptomatte/EXR, baking, Freestyle, camera DOF/motion blur/distortion, tracking/matchmove, VSE + audio, OCIO/AgX, encoder pipe (9:16 Shorts 60fps, batch resume), text3D, curves, assets, CLI.

Formats: 14 native import incl. **GLB/glTF, OBJ, FBX**, STL, PLY, DAE, 3DS, X3D, USD/USDA/USDZ, Alembic, BVH, OFF; exporters included.

## Quick start
See `contrib/ashen_easy/CHEAT_SHEET.md`, `EXAMPLES.md`, `GOLDEN.md` (30-line unseen film), and `contrib/ashen_rust/README.md` for the Rust core.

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
Apache-2.0 for eligible original software/guide text (upstream + additions). CC BY 4.0 for named upstream pictures/textures. USGS terrain and dependencies keep their own terms. Keep notices/attribution.
