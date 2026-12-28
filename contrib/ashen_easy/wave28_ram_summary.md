# Wave28 RAM — A20-2 thin-margin recheck (measure only, reduction LAST)

Question: wave27 hero fork 193.24 vs upstream 193.78 MiB peak RSS
(median n=8/side, Δ −0.54 MiB / −0.28%, ranges overlapping) — real?

Answer: **the margin is real only under shipped-bytecode conditions,
and it flips sign on a cold source-compile run.** No source change
was made (worker F owns only `wave28_ram*`); candidates for the LAST
RAM phase are listed at the end, not applied.

## Method

Same scenes/settings as `proof_wave27_ram.py` (golden-spec fork hero
vs hand-built upstream hero, 1280×720, shadow 1024, samples 2,
warmup + 3 timed frames, LP/OMP threads=2, fresh subprocess per run,
peak RSS = ru_maxrss, ABBA blocks). Fork snapshotted + hashed before
measuring (concurrent swarm edits cannot drift a run); upstream =
`git archive HEAD` 5a0eb6f verbatim. Hero n=20/side (10 ABBA blocks),
import/scene/identical-scene n=12/side (6 blocks). Two bytecode arms,
because wave27 was asymmetric (fork live tree had `__pycache__`,
extracted upstream did not):

- **Precompiled both sides** (`wave28_ram_pycache.json/.md`) — the
  shipped/installed condition after first import.
- **Source-compile both sides** (`wave28_ram.json/.md`) — cold
  first-run / no-`__pycache__` condition.

Plus an **identical-scene leg**: same hand-built scene code on fork
core vs upstream core, isolating renderer/core RAM from the
easy-layer import + golden-spec scene difference (fork hero scene is
4,980 verts / 271 modules; upstream hand-built is 7,860 verts /
283 modules).

## Results — peak RSS median MiB (Δ = fork − upstream)

| Leg | Precompiled fork | Precompiled upstream | Δ (ratio) | Blocks fork below | Bootstrap 95% CI Δ |
|---|---:|---:|---:|---:|---:|
| import ashen_easy | 20.18 | 38.77 | −18.59 (0.52) | 6/6 | [−18.69, −18.52] |
| import ashen_core | 20.55 | 38.74 | −18.19 (0.53) | 6/6 | [−18.27, −18.16] |
| scene build | 34.34 | 40.40 | −6.06 (0.85) | 6/6 | [−6.28, −5.81] |
| **hero (A20-2)** | **195.22** | **196.05** | **−0.83 (0.996)** | **10/10** | **[−1.50, −0.70]** |
| hero identical-scene | 195.92 | 195.88 | +0.04 (1.000) | 4/6 | [−0.66, +0.45] |

| Leg | Source-compile fork | Source-compile upstream | Δ (ratio) | Blocks fork below | Bootstrap 95% CI Δ |
|---|---:|---:|---:|---:|---:|
| import ashen_easy | 20.07 | 39.26 | −19.19 (0.51) | 6/6 | [−19.45, −19.09] |
| scene build | 35.37 | 40.33 | −4.96 (0.88) | 6/6 | [−5.06, −4.72] |
| **hero (A20-2)** | **199.00** | **195.94** | **+3.06 (1.016)** | **0/10** | **[+2.60, +3.41]** |
| hero identical-scene | 196.38 | 195.88 | +0.50 (1.003) | 1/6 | [−0.01, +0.96] |

Hero PSS median (renderer alive): precompiled fork 143.95 vs
upstream 150.10 MiB, Private_Dirty 104.37 vs 107.62; source-compile
PSS 132.88 vs 139.35, Private_Dirty 108.44 vs 107.57. PSS moves with
concurrent sharers on this swarm-loaded box — direction only.

## Reading

- **A20-2 RAM < main: holds precompiled, fails cold.** Precompiled
  Δ −0.83 MiB, every one of 10 ABBA blocks fork-below, CI excludes
  zero — same order as wave27's −0.54, so wave27 was not a fluke.
  But source-compiling both sides, fork is **+3.06 MiB above**
  upstream, 0/10 blocks, CI excludes zero the other way. The swing
  is fork-side: 199.00 → 195.22 MiB when bytecode is precompiled
  (upstream barely moves, 195.94 → 196.05). Compiling the fork's
  large easy-layer modules (e.g. `scene_easy.py` 88 KB) from source
  sets a peak the render itself does not.
- **Renderer core is at parity, not below.** Identical-scene Δ
  +0.04 MiB precompiled (CI includes zero). The whole A20-2 margin
  comes from the easy layer importing less than upstream's eager
  `__init__` and the golden scene being smaller (4,980 vs 7,860
  verts) — not from the fork renderer using less RAM.
- **Import/scene-build wins are large and robust** in both arms
  (−18.6 / −6.1 MiB precompiled, 6/6 blocks): the lazy-`__init__`
  work is real.
- Absolute RSS shifted +2…+6 MiB vs wave27 (193.2/193.8 → ~195–199)
  with box state/shared-page residency (hero PSS ~144–150 vs RSS
  ~195: ~50 MiB shared Mesa/llvmpipe pages). Only the paired ABBA
  differences are trustworthy; absolutes are not portable to a real
  GPU/N3060. Frame times were swarm-inflated (load 2.4–3.8; fork
  hero median 105–176 ms vs wave27's 30 ms) — speedup 2.2–2.6× in
  these runs, not a clean speed measurement.

## Candidates for the LAST RAM phase (not applied)

1. Ship/generate bytecode at install (compileall in install.sh /
   wheel) — worth ~3.8 MiB peak on cold hero runs, flips A20-2
   cold-run sign; zero feature loss.
2. Split/defer `scene_easy.py` (88 KB) and other large easy modules
   so `make_scene` compiles/imports less; or lazy-load per-shape
   builders.
3. Core renderer parity → below: geometry cache bounds / vertex
   format (30 vs 13 floats/vert, see `proof/ram_baseline.md`) are
   where identical-scene RAM would actually come down.

## Files / re-run

`wave28_ram.py` (harness), `wave28_ram.json` + `wave28_ram.md`
(source-compile arm), `wave28_ram_pycache.json` +
`wave28_ram_pycache.md` (precompiled arm), this summary.
Re-run: `python3 contrib/ashen_easy/wave28_ram.py` and
`python3 contrib/ashen_easy/wave28_ram.py --precompile --suffix _pycache`.
