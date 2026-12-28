# Wave17 speed — mobile/courtyard (fork-only, pixel-identical)

Local only, nothing published. Freeze target 08:00 IST met (work done
~04:00 IST). All changes are in the fork: `Ashen Core/src/ashen_core/
renderer.py`, `shaders/plain.frag`, `shaders/surface.frag`, plus
`contrib/ashen_easy/wave17_speed_{abba,tests}.py`, results JSONs, and
3 counter-expectation updates in `Ashen Core/tests/test_gl_perf.py`.

## What changed (all exact / pixel-identical vs the off arm)

1. **Per-column bounds instead of `axis=0` reductions** (`_col_bounds`).
   NumPy `min/max(axis=0)` over tall Nx2/Nx3 arrays is pathological
   here. This was the mobile-sequence CPU hole: shadow-region bounds
   over 34,560x2, caster AABB over 18,444x3, every animated frame.
2. **Per-column changed-caster mask** instead of `np.any(axis=1)`.
3. **Material-derived plain-group flags** during grouping; the
   per-vertex `_plain_flags` scan is now only a fallback. Safe
   direction: material-plain implies scan-plain exactly.
4. **Direct readback** into the returned array when the shader
   resolve already flipped (no intermediate buffer + copy).
5. **Exact fully-lit shadow early-out** in `plain.frag`/`surface.frag`
   (`ASHEN_LIT_FASTPATH=0` disables): every PCF tap offset is
   `min(receiver, slope) <= max(dx0,dx1)+max(dy0,dy1)`, so if the
   nearest gathered caster is behind `clamp(uv.z+bound)-tolerance`,
   all taps pass regardless of slope — both slope gathers are
   skipped. Returns `dot(weights, 1)`, bit-identical to the full
   path. Full-range depths only (parity mode unchanged).
6. **Whole-frame memo** (`ASHEN_FRAME_CACHE=0` disables, stats
   `frame_hits`): identical scene content key + camera + sun + all
   scene parameters + pixel-affecting env toggles returns a copy of
   the last frame. Courtyard's builder ignores time, so its
   "sequence" is one identical frame repeated; mobile sequence
   (rings+camera move) never hits (verified: 0 hits). Same
   documented limit as the geometry cache: in-place mesh array
   edits are not detected.

## CPU micro (old vs new expression, exact equality asserted)

From `wave17_speed_results.json` (medians; old-expression medians
inflate under contention, mins in the JSON):

| case | old med | new med |
|---|---|---|
| caster bounds 18,444x3 | 1.048 ms | 0.053 ms |
| region bounds 34,560x2 | 7.671 ms (min 1.634) | 0.063 ms |
| changed mask 18,444x3 | 0.168 ms | 0.042 ms |

Mobile sequence hits all three every frame: roughly **2.7-8.7 ms/
frame of CPU removed** depending on contention (min-based ~2.7 ms),
on a frame that measured ~31-44 ms median in a quieter window at
wave17 start. These fixes are unconditional, so they are inside
*both* ABBA arms below; the micro table is their measurement.

## Fork-only ABBA (1280x720, ABCCBA blocks, 12 frames/block)

Arms: `off` = frame cache + lit fast-path off; `lit` = lit only;
`full` = both. Warmup is a distinct frame (t=2.5-1/24) so the memo
cannot hit mobile sequence by repeating frame 0. Two runs:
`wave17_speed_results.json` (3 rounds) and
`wave17_speed_results2.json` (2 rounds). **Load average reached
14-16 during these runs** (parallel swarm); absolute ms are
4-10x the quiet-window values and medians swing run to run.

Pixel result, both runs, all four scene/modes: **byte-identical**
(sha256 equal) for off/lit/full.

Timing, honestly: the lit arm is **not isolable under this
contention** — median ratios vs off ranged 0.74x-1.34x across
runs/modes (mobile sequence 1.01x then 0.74x; courtyard sequence
1.17x then 1.03x). It is exact and removes two texture gathers for
fully-lit fragments, but no llvmpipe speedup is claimed from these
runs. The full arm on courtyard sequence/same-frame and mobile
same-frame is the memo: 0.1-0.5 ms/frame (copy of the frame) vs
~200-420 ms contended / ~29-31 ms quiet-window shading. That is a
static-frame memo, not a shading speedup, and is not quoted as a
render-speed multiple. Mobile sequence full = lit (0 memo hits).

## Margin vs upstream (context, not a >=3x claim)

Pre-change fork-vs-upstream ABBA at wave17 start (6 frames, 2
rounds, also contended): mobile sequence upstream med 219.0 /
min 195.4 ms vs fork med 98.3 / min 30.7; courtyard sequence
upstream med 362.3 / min 225.5 vs fork med 107.5 / min 34.5.
Pixel diff vs upstream is pre-existing (max channel 57-67,
~15-18% pixels) from earlier waves' shading changes; wave17 arms
are byte-identical to each other, so wave17 added no diff.
**No >=3x claim is made**: medians under this contention cannot
support one, and the courtyard memo must not be folded into a
shading-speed multiple.

## Tests

- `wave17_speed_tests.py`: 5 tests OK (col-bounds exactness, lit
  pixel-identical mobile+courtyard, frame-memo hit/miss/copy
  isolation, mobile sequence never hits, disabled never hits).
- `Ashen Core/tests/test_fast_geometry.py` + `test_gl_perf.py`:
  13 tests OK (3 expectations updated for `frame_hits` sitting
  above gpu/shadow caches; parity/early-out test disables the
  memo to keep exercising shadow passes).

## Reproduce

```sh
python3 -m venv --system-site-packages /tmp/w17venv
/tmp/w17venv/bin/pip install "moderngl==5.13.0" "glcontext==3.1.0"
cd ashen-engine-fork
LP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 xvfb-run -a \
  /tmp/w17venv/bin/python contrib/ashen_easy/wave17_speed_abba.py \
  --frames 12 --rounds 3 --json /tmp/wave17_speed.json
LP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 xvfb-run -a \
  /tmp/w17venv/bin/python contrib/ashen_easy/wave17_speed_tests.py
```
