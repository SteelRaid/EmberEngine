# Status (2026-12-28, wave25 adjudicated)

- Breadth **874/1,038 (84.3%)** confirmed (+134 wave25), advanced **104/120 (86.7%)** confirmed (+0). Wave25 candidates ~210, ~76 rejected: duplicates already PASS (lights 4/4, softsim 5/6, physics/materials/geometry/easyapi repeats), oidn external stand-in (no OIDN binary), exr sequence command-only, non-frozen/proof-absent rows. Tests spot-run: 138 wave25 tests OK + physics proof 26/26.
- Not Blender parity yet. A14 beauty NO by eye, A18 4K60 realtime NO, RAM not below main yet (reduction last).
- Speed wave25 vs Ashen main: geometry 1.6-11.5x, Material construct **0.959x still <1 (named)**, linear_rgb 23.4x, Mesh 2.65x, scene load courtyard 4.28x/mobile 9.01x (SPEED-A fork-vs-itself scene-load bug corrected). Rust vs Python 3.5-758x, tiny physics gated ~1.0x, image blur/resize no Rust kernel (named). Main render 3.06-4.41x is wave15, stale, not rerun.
- Proof compressed in `proof/` (wave25 included), under 100MB total, no feature removed.
- Repo ~41.52MB / 1,399 files (<100MB), proof compressed/selected (raw proof + Rust target/ excluded), no feature removed.
