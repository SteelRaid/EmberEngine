# Wave28 main render speed re-proof — ABBA vs upstream Ashen (2026-12-28 IST)

Verdict, stated plainly:

- **Frame-cache-off (shipped geometry/GPU/shadow caches on,
  `ASHEN_FRAME_CACHE=0`): >=3x median on all 8 scene/modes**
  (3.10–4.43x median, 3.96–4.79x min), on a contended shared VM.
- **All-caches-off (strictest, no fork cache help at all):
  5/8 >=3x median, 3 cells below** (mobile same-frame 2.93x,
  courtyard sequence 2.84x, courtyard same-frame 2.97x);
  **min >=3.66x on every cell.** Medians were compressed by
  contention (below), so this run neither re-proves a clean
  all-off >=3x median gate nor shows a regression: fork mins
  (55.6–230.2 ms) sit at/near the wave15 quiet-window mins,
  while fork medians are inflated ~1.6x vs wave15 quiet.

## Method (same as wave15/16/26)

`contrib/ashen_easy/wave28_speed_abba.py` over
`benchmark_abba.py`: upstream = git HEAD `5a0eb6f` extracted
verbatim (`git archive`, only the resources package name
patched), fork = current working tree. Identical fork-built
Scene/Camera objects fed to both renderers. Scenes
meridian/colonnade/mobile/courtyard, sequence
(`t=2.5+i/24`) + same-frame, 1280x720, 5 frames/block,
ABBA blocks x3 rounds, 1 warmup/block, n=30 timed frames per
side per cell, `LP_NUM_THREADS=1`, `nice -n 10`, Mesa
llvmpipe software GL (ratios are the result; absolute ms do
not transfer to a real GPU).

Cache state is named per run and verified in the JSON stats:
all-off = `ASHEN_GEOMETRY_CACHE=0 ASHEN_GPU_CACHE=0
ASHEN_SHADOW_CACHE=0 ASHEN_FRAME_CACHE=0` (fork stats:
gpu_hits 0, shadow_hits 0, frame_hits 0 in every cell);
frame-off = shipped defaults for geometry/GPU/shadow,
`ASHEN_FRAME_CACHE=0` only (gpu/shadow hits present,
frame_hits 0 — no trivial frame hits claimed). Full
cache-on was not run/reported.

Contention: other wave28 workers shared the box. Load
average 0.76/2.36/2.55 at all-off start, 1.66/1.69/2.20 at
its end / frame-off start, 2.06/1.87/2.18 at frame-off end.
Upstream medians ~245–271 ms on the small scenes vs
185–192 ms in wave15's quiet window; fork medians 83–91 ms
vs 50–61 ms quiet, fork mins 55.6–64.0 ms vs 48.5–54.6 ms
quiet. An earlier all-off attempt under heavier contention
(upstream meridian median 2199.8 ms) lost its Xvfb display
on the last cell (7/8 done, medians 2.73–3.96x); it was
discarded and re-run in full — the runner now flushes JSON
after every cell and supports `--resume`.

## All-caches-off (`proof/wave28_speed_render.json`)

| scene | mode | upstream med/min ms | fork med/min ms | median x | min x | pixdiff max/n |
|---|---|---|---|---|---|---|
| meridian | seq | 977.3/844.8 | 293.0/225.2 | 3.34 | 3.75 | 87 / 223221 |
| meridian | same | 1435.5/888.7 | 427.8/230.2 | 3.36 | 3.86 | 86 / 221345 |
| colonnade | seq | 268.3/238.7 | 87.4/61.3 | 3.07 | 3.90 | 52 / 158390 |
| colonnade | same | 270.1/241.5 | 88.5/62.6 | 3.05 | 3.86 | 52 / 158390 |
| mobile | seq | 251.8/229.9 | 83.0/55.6 | 3.04 | 4.13 | 66 / 134215 |
| mobile | same | 245.5/229.9 | 83.8/58.3 | **2.93** | 3.94 | 63 / 132884 |
| courtyard | seq | 258.3/236.4 | 90.9/63.7 | **2.84** | 3.71 | 57 / 162903 |
| courtyard | same | 270.9/234.5 | 91.1/64.0 | **2.97** | 3.66 | 57 / 162903 |

## Frame-cache-off only (`proof/wave28_speed_render_framecache_off.json`)

| scene | mode | upstream med/min ms | fork med/min ms | median x | min x | pixdiff max/n |
|---|---|---|---|---|---|---|
| meridian | seq | 898.9/836.4 | 203.1/198.4 | 4.43 | 4.21 | 87 / 223221 |
| meridian | same | 864.3/819.1 | 199.2/194.3 | 4.34 | 4.22 | 86 / 221345 |
| colonnade | seq | 267.9/237.5 | 77.5/50.1 | 3.46 | 4.74 | 52 / 158390 |
| colonnade | same | 271.2/237.3 | 75.8/49.5 | 3.58 | 4.79 | 52 / 158390 |
| mobile | seq | 261.4/230.7 | 84.2/58.3 | 3.10 | 3.96 | 66 / 134215 |
| mobile | same | 262.8/236.0 | 77.0/49.7 | 3.41 | 4.75 | 63 / 132884 |
| courtyard | seq | 266.4/239.8 | 81.8/55.2 | 3.26 | 4.34 | 57 / 162903 |
| courtyard | same | 263.7/235.7 | 81.0/55.3 | 3.25 | 4.26 | 57 / 162903 |

## Notes

- Pixel diff vs upstream is byte-for-byte the same counts as
  wave15/16/26 in every cell (max 52–87, mostly 1-LSB
  tonemap/sky + shadow-edge pixels): no visual change since
  those waves, and not pixel-identical to upstream — as
  before, do not claim otherwise.
- Against the 3x gate: shipped-cache render (frame hits
  excluded) passes median+min on all 8 cells even contended.
  The strictest all-off median gate is **not** re-proven by
  this run (3 cells 2.84–2.97x median under contention;
  mins all >=3.66x). Wave15's quiet-window run remains the
  clean all-off-style >=3x median proof (3.06–4.41x); a
  quiet-machine rerun is needed to re-prove it on the
  current tree. Nothing here shows a speed regression.
- Outputs owned by this worker: `wave28_speed_abba.py`,
  `proof/wave28_speed_render.json`,
  `proof/wave28_speed_render_framecache_off.json`,
  `proof/wave28_speed_abba.md`. No push.
