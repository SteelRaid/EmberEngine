# Wave 6 SPEED — quiet ABBA vs main (2026-12-27, 19:44–20:07 IST)

Verdict: **no reliable speed claim either way.** Machine never got quiet;
ratios flip sign between runs. Do not claim faster-than-main from this.
Rerun on a quiet machine / real N3060 before any claim. Freeze 21:15 kept
(stopped rendering 20:07, no core edits).

## Method
- A = upstream main HEAD `5a0eb6f` (git archive to /tmp, unmodified).
  B = fork working tree, `git diff` sha256
  `a4826956…af364c1`, identical before/after all runs. B core = main +
  UV-texture grouping (15-float verts); `fast_geometry` cache is NOT in
  the core render path, so prior 1.04–1.12× (fast_cached prototype)
  does not apply to B as shipped.
- 1280×720, shadow 1536, samples 4, Mesa llvmpipe, `LP_NUM_THREADS=2`,
  sequential single process, ABBA ×2 blocks/scene, same t=2.5+i/24
  frames, 2 warmup/block. Run1 5 fr/block, run2 4 (load-gated ≤2.5),
  run3 3 (load-gated). Existing /tmp venv, no installs.
- Pixel-identical: one sha256 per scene across A/B and all 3 runs
  (meridian `57e627ba…`, colonnade `bdb78111…`, mobile `8a166e42…`).

## Median / max ms per frame (n per mode)

| run | scene | main med | main max | fork med | fork max | fork× | n |
|---|---|---|---|---|---|---|---|
| 1 | meridian | 492.6 | 1560.7 | 478.3 | 823.3 | 1.03 | 20 |
| 1 | colonnade | 581.9 | 828.1 | 673.7 | 906.4 | 0.86 | 20 |
| 1 | mobile | 658.9 | 1281.0 | 796.1 | 1320.0 | 0.83 | 20 |
| 2 | meridian | 1010.3 | 1794.3 | 1394.9 | 2998.5 | 0.72 | 16 |
| 2 | colonnade | 592.3 | 924.1 | 581.7 | 993.4 | 1.02 | 16 |
| 2 | mobile | 1353.5 | 2226.7 | 1004.2 | 2799.5 | 1.35 | 16 |
| 3 | meridian | 3308.8 | 6111.9 | 3946.6 | 5093.5 | 0.84 | 12 |
| 3 | colonnade | 815.7 | 1096.8 | 658.2 | 827.0 | 1.24 | 12 |
| 3 | mobile | 844.5 | 1219.3 | 794.4 | 1109.8 | 1.06 | 12 |

## Why unusable
- Load average swung 0.3–8.2 during blocks (other swarm agents);
  available RAM 211 MB → 3.7 GB mid-run.
- Absolute times 3–10× the prior quiet numbers (459/138/130 ms) and
  worsened run over run despite load gating — CPU-quota throttling
  not visible in loadavg. Block medians drift more than any A/B gap.
- Every scene's ratio crosses 1.0 across runs. ABBA cancels linear
  drift only; this noise is neither linear nor small.

Raw samples, block medians, loadavg, hashes: `wave6_speed_abba.json`.
