# Wave16 render speed — ABBA vs upstream main (2026-12-28 IST)

Verdict: **no new >=3x median claim from wave16 runs.** Wave15's
quiet-window ABBA already measured >=3x median on every built-in
scene (LP=1 medians 3.06-4.41x, LP=2 3.10-4.47x;
`wave15_speed_abba.md`). Wave16 adds small exact-pixel wins on top
(pixel-identical vs the wave15 tree on all 4 scenes, below), but
every wave16 ABBA run was on a contended / host-slow VM (other
wave16 workers; upstream mobile 302-416 ms vs 187 ms in wave15's
run, fork min 99-110 ms vs 49 ms), so wave16 medians are
compressed and must not be quoted as a gate pass. Rerun on a quiet
machine before claiming.

## Profile (slowest scene first)
Wave14 slowest was mobile sequence 2.19x median (LP=1); wave15
closed it to 3.06x median / 3.70x min, still the tightest.
Stage timing (fork, mobile sequence, llvmpipe): main opaque+sky
pass dominates, MSAA resolve ~10 ms, shadow region redraw +
geometry pack/upload + readback are single-digit ms. samples=1
min was ~3x faster than samples=4: per-sample fragment shading on
llvmpipe is the floor. Shader ablations (grain / visibility /
spec pow / tonemap+fog off) each moved min by only a few ms;
depth prepass was not a win (median worse, pixdiff max 33-66);
gathering caster depth from the depth texture instead of the
R32F target was not faster and differed on 4 px (depth24
quantisation) — rejected.

## What changed (wave16, main render path only)
- `Ashen Core/src/ashen_core/renderer.py`: last-written uniform
  value cache (`_set`/`_write_matrix` skip identical glUniform
  writes; fresh program = fresh uniform objects = miss);
  MSAA resolve shader unrolled vec3 fetch/average (alpha never
  read back); plain-flag vertex scan deferred past GPU-cache
  hits; plain-float shadow-gradient cross products; exact
  box-extremes shadow scissor bounds; reused changed-mask and
  prev-casters buffers.
- `shaders/plain.frag`, `shaders/surface.frag`: specular
  exp2/log2 skipped for ndh<=0.05 (shine <=3e-7, <1 LSB).
- `shaders/plain.frag` (no-mirror variant), `shaders/sky.frag`,
  `shaders/depth.frag`: `layout(early_fragment_tests)` — none of
  these discard in those variants, so depth-decided writes are
  unchanged.
- `Ashen Core/tests/test_gl_perf.py`: +2 tests (uniform-cache
  invalidation, resolve samples 2/4).

## Pixel diff
Vs pre-wave16 tree, same frame, all 4 built-in scenes:
**max 0, n 0 — pixel-identical.**
Vs upstream (ABBA last frames): not pixel-identical, unchanged
from wave15 — meridian max 87 n 223221/921600, colonnade max 52
n 158390, mobile max 66 n 134215, courtyard max 57 n 162903
(mostly 1 LSB tonemap/sky polynomial + shadow-edge PCF pixels).

## Wave16 ABBA (LP=1, 5 frames x 3 rounds, 1280x720, shadow
1536, samples 4) — CONTENDED, ratios compressed
| scene | mode | upstream med/min | fork med/min | median x | min x |
|---|---|---|---|---|---|
| mobile | seq | 307.8/290.3 | 185.8/99.3 | 1.66 | 2.92 |
| mobile | same | 302.7/280.0 | 124.8/102.3 | 2.42 | 2.74 |
| courtyard | seq | 308.8/293.2 | 176.2/105.5 | 1.75 | 2.78 |
| courtyard | same | 305.2/289.2 | 155.8/103.5 | 1.96 | 2.79 |
| colonnade | seq | 318.3/285.9 | 175.5/106.9 | 1.81 | 2.67 |
| colonnade | same | 313.8/289.0 | 130.3/110.3 | 2.41 | 2.62 |
| meridian | seq | 830.9/748.2 | 281.2/245.1 | 2.95 | 3.05 |
| meridian | same | 850.0/789.5 | 273.9/233.4 | 3.10 | 3.38 |

Fork-only old-vs-new mobile sequence (alternating, same host):
old medians 181.9/181.4/180.2 ms, new 177.8/178.9/179.1 ms
(~1-2% faster, mins mixed) — wave16 did not regress the wave15
result; it also did not prove a bigger margin on this host.

## Tests
Core: 37 unittest OK (Ashen Core/tests, +2 wave16). Contrib
instancing + multilight + shadow_atlas + golden: OK.
