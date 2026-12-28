# EmberEngine

**Toward Blender-level 3D filmmaking for AI agents — very easy Python API, Rust-accelerated core, fast main render. Not Blender parity yet (see honest status).**

EmberEngine is a fork/extension of [Ashen Engine](https://github.com/nkieswetter/ashen-engine) (Apache-2.0, see root `LICENSE`, `NOTICE`, `NOTICES.md`, `CC-BY-4.0.txt` and `Ashen Core/LICENSE.txt`; upstream README preserved as `UPSTREAM-ASHEN-README.md`). Built for AI agents: no GUI, no modelling, no 2D — full 3D only.

## Honest status (2026-12-28, wave39 publish sync)
- Breadth **1,036/1,038 sub-features (99.8%) confirmed**, advanced **118/120 (98.3%) confirmed** (A14-2 beauty PASS by Heitik's eye, 2026-12-28 15:45 IST, on the wave38 candidate) — reported separately, candidate ≠ confirmed, **not Blender parity**. Candidate breadth 1,037/1,038 is pixel-identical rendering via opt-in `Renderer(pixel_compat=True)` (default off): wave36 measured it pixel-identical but only ~1.05× hero / 0.95–1.09× main scenes vs Ashen main (not ≥3×) and it ignores fork-only material features by design, so it stays opt-in, not the default.
- Remaining NO, exactly: breadth — real Celeron N3060 hardware proof; advanced — **A18-4** realtime 4K60 (wave36 best median 49.882 fps native 3840×2160, gap **1.203×** to 60; wave39 measured all remaining routes — lookahead-threads, segment-parallel, alt codecs, pipe/FFI bound — none proven, none shipped; HW encoder / more CPU / accepted quality tradeoff needed), **A20-4** real N3060. A14-2 beauty is confirmed PASS by Heitik's eye (2026-12-28, wave38 candidate). A20-2 is confirmed (wave35: hero 3.563× precompiled / 3.601× cold). N3060 kit is one-command (`bash contrib/ashen_easy/run_n3060_kit.sh`, auto-install + one send-back zip); sims are NOT real N3060/HD 400 proof. Regression wave39: 3,764 tests, 3,760 pass, 0 fail, 4 skip.
- Main render ≥3× vs Ashen main is the standing confirmed leg (A20-2 above); do not read it as "every operation ≥3×" or "every scene median ≥3×". Wave38 matrix: 46/46 comparable ops >1× paired. Wave39 courtyard sequence pooled ABBA (frame cache OFF): mean 3.114× / median 2.502× / min 7.255× — mean/min >3×, median below 3× on llvmpipe bimodal frames (disclosed; needs quiet box / real GPU). Wave39 fix: frame memo now reachable in `render_sequence` (static-scene sequence median 100.0ms -> 4.5ms memo ON, cache win named as cache, not raw render speed). Cold single-object packing fix wave37-late: 0.822× → ~1.02× paired, packed output bit-identical.
- RAM (wave36 hero, VmHWM, frame cache off): fork default **0.9675×** upstream, pixel_compat 0.9964× — a thin, scene-specific margin, not a blanket "lower RAM everywhere" claim; RAM reduction remains the last phase.
- Formats **39 native import / 38 native export** incl. GLB/OBJ/FBX (wave38: DAE + USDA/USDZ skin/animation/texture round-trip fixed, assimp-verified; corrupt files raise named ValueError). `.blend`/USDC still need external Blender/pxr (probe only, not counted); FBX ASCII carries texture filenames only, no blend shapes / STEP / cubic tangents.
- Agent runtime is a rule-grammar parser + classical CV — no LLM/vision model. Wave38: `export_scene` tool (glb/gltf/obj/stl/ply, policy-capped), exercised roadmap audit 16 present / 1 partial (visual) / 0 missing, state export/import as session+server tools.
- Size: **79.99 MB / 1,984 files** measured wave39 publish sync (<100 MB cap, compressed best proof, raw proof/target excluded, no feature removed).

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
Apache-2.0 for eligible original software/guide text (upstream + Ashen Core additions) — see root `LICENSE` and `NOTICE`. contrib/ Rust crates dual MIT OR Apache-2.0 (`LICENSE-MIT`). CC BY 4.0 for named upstream pictures/textures (`CC-BY-4.0.txt`, `NOTICES.md`). USGS terrain and dependencies keep their own terms. Keep notices/attribution.
