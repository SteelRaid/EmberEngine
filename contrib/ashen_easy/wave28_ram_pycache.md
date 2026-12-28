# Wave28 RAM recheck — measure only (reduction LAST)

Upstream `5a0eb6f0e22d` (git archive verbatim) · fork snapshot `7ba6c2762d25` (760 files) · load start [2.36, 3.26, 2.83] end [0.66, 2.26, 2.51] · Python 3.12.3

Peak RSS (ru_maxrss), fresh subprocess/run, ABBA blocks, LP/OMP=2. Hero = wave27 A20-2 scene/settings (1280×720, shadow 1024, samples 2, warmup+3 frames).

| Leg | Fork median (min–max) MiB | Upstream median (min–max) MiB | Δmedian | Ratio | Blocks fork below | Bootstrap 95% CI Δ |
|---|---:|---:|---:|---:|---:|---:|
| import ashen_easy (n=12/side) | 20.18 (20.18–20.18) | 38.77 (38.66–38.96) | -18.59 | 0.5205 | 6/6 | [-18.69, -18.52] |
| import ashen_core (n=12/side) | 20.55 (20.55–20.55) | 38.74 (38.61–38.98) | -18.19 | 0.5305 | 6/6 | [-18.27, -18.16] |
| scene build (n=12/side) | 34.34 (34.05–34.48) | 40.40 (40.04–40.55) | -6.06 | 0.8500 | 6/6 | [-6.28, -5.81] |
| hero (A20-2) (n=20/side) | 195.22 (193.77–195.82) | 196.05 (195.10–198.47) | -0.83 | 0.9958 | 10/10 | [-1.50, -0.70] |
| hero identical-scene (n=12/side) | 195.92 (195.09–196.43) | 195.88 (195.11–198.71) | +0.04 | 1.0002 | 4/6 | [-0.66, +0.45] |

Hero frame median: fork 104.78 ms vs upstream 270.56 ms (speedup 2.582×). Identical-scene frame median: fork 78.17 ms vs upstream 170.71 ms.
Hero PSS median (renderer alive): fork 143.95 vs upstream 150.1 MiB; Private_Dirty fork 104.37 vs upstream 107.62 MiB.
Scene sizes: hero fork 5 obj / 4980 verts, upstream 5 obj / 7860 verts; identical-scene fork 7860 verts.

Raw per-run data: `wave28_ram_pycache.json`. Re-run: `python3 contrib/ashen_easy/wave28_ram.py`.

Limits: llvmpipe software GL; absolute RSS does not transfer to a real GPU/N3060; A20-2 leg scenes differ (fork golden spec vs upstream hand-built; same 4 objects+ground+sunset) -- the identical-scene leg isolates that; bootstrap treats runs as iid; ABBA block diffs are the drift-robust check; concurrent swarm load on this box (see load averages); peak RSS is mostly load-insensitive, frame ms is not; measure only: no RAM-reduction change applied (reduction is the last phase; worker owns only wave28_ram* files).
