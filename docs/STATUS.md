# Status (2026-12-28, wave23 counts)

- Breadth candidate **740/1,038 sub-features (71.3%)** = 608 strict (wave22) + 132 wave23 (11 groups x 12: animation, easyapi, formats, lights/materials, output/assets, pathtrace/comp, rigging, scene/camera, sim, textures/scatter, volumes/raster; no exact duplicates), advanced **103/120 (85.8%)** (101 + A05.6 external PBR texture set + A20.3 structured self-fix errors). Wave23 counts are candidate/pending final checklist adjudication — **not Blender parity yet**. Proof: `proof/wave23*.json` + compressed `proof/wave23*.jpg`, scripts `contrib/ashen_easy/proof_wave23_*.py`, tests `contrib/ashen_easy/tests/test_wave23_*.py`.
- Main render **3.06-4.41x vs Ashen main** (720p ABBA, wave15, all measured scenes >=3x; main render only, not re-measured in wave22/23).
- RAM **not yet below main**: fork-easy peak RSS +4.0% (colonnade) to +17.4% (meridian) vs upstream (`proof/ram_baseline.md`). RAM reduction is the last phase — do not claim lower RAM.
- Animation: keyframes/NLA/drivers/camera paths in `animation.py`; `make_video` is camera-only, object animation via frame loop, 720p/900-frame cap.
- Formats: 14 import/export roundtrip-proved (`proof/formats_roundtrip.md`) incl. GLB/glTF + OBJ native, FBX native-basic subset (no blend shapes, SDK interop unverified), USDA/USDZ not USDC, Alembic-Ogawa not HDF5, `.blend` unsupported natively.
- Licence: root `LICENSE` (Apache-2.0), `NOTICE`, `NOTICES.md`, `CC-BY-4.0.txt`; upstream copies in `Ashen Core/`.
- Repo ~38.2MB / 1,277 files (<100MB), proof compressed/selected (raw ~430MB proof + Rust target/ excluded), no feature removed.
