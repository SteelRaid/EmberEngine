# Wave28 RAM recheck — measure only (reduction LAST)

Upstream `5a0eb6f0e22d` (git archive verbatim) · fork snapshot `ae5711e126b6` (403 files) · load start [3.79, 2.01, 2.29] end [3.0, 3.44, 2.88] · Python 3.12.3

Peak RSS (ru_maxrss), fresh subprocess/run, ABBA blocks, LP/OMP=2. Hero = wave27 A20-2 scene/settings (1280×720, shadow 1024, samples 2, warmup+3 frames).

| Leg | Fork median (min–max) MiB | Upstream median (min–max) MiB | Δmedian | Ratio | Blocks fork below | Bootstrap 95% CI Δ |
|---|---:|---:|---:|---:|---:|---:|
| import ashen_easy (n=12/side) | 20.07 (20.07–20.07) | 39.26 (39.09–39.57) | -19.19 | 0.5112 | 6/6 | [-19.45, -19.09] |
| import ashen_core (n=12/side) | 20.44 (20.44–20.44) | 39.22 (38.80–39.57) | -18.78 | 0.5212 | 6/6 | [-18.92, -18.67] |
| scene build (n=12/side) | 35.37 (32.68–35.54) | 40.33 (39.84–40.46) | -4.96 | 0.8770 | 6/6 | [-5.06, -4.72] |
| hero (A20-2) (n=20/side) | 199.00 (197.96–199.89) | 195.94 (195.23–198.59) | +3.06 | 1.0156 | 0/10 | [+2.60, +3.41] |
| hero identical-scene (n=12/side) | 196.38 (195.51–196.93) | 195.88 (195.02–196.65) | +0.50 | 1.0026 | 1/6 | [-0.01, +0.96] |

Hero frame median: fork 175.56 ms vs upstream 388.2 ms (speedup 2.211×). Identical-scene frame median: fork 115.72 ms vs upstream 376.73 ms.
Hero PSS median (renderer alive): fork 132.88 vs upstream 139.35 MiB; Private_Dirty fork 108.44 vs upstream 107.57 MiB.
Scene sizes: hero fork 5 obj / 4980 verts, upstream 5 obj / 7860 verts; identical-scene fork 7860 verts.

Raw per-run data: `wave28_ram.json`. Re-run: `python3 contrib/ashen_easy/wave28_ram.py`.

Limits: llvmpipe software GL; absolute RSS does not transfer to a real GPU/N3060; A20-2 leg scenes differ (fork golden spec vs upstream hand-built; same 4 objects+ground+sunset) -- the identical-scene leg isolates that; bootstrap treats runs as iid; ABBA block diffs are the drift-robust check; concurrent swarm load on this box (see load averages); peak RSS is mostly load-insensitive, frame ms is not; measure only: no RAM-reduction change applied (reduction is the last phase; worker owns only wave28_ram* files).
