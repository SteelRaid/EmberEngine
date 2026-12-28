# RAM baseline — upstream vs fork (measure only, 2026-12-27)

Baseline for the later RAM-reduction phase (Heitik: RAM reduction LAST).
Nothing was optimised and no reduction is claimed; the fork currently
uses **more** RAM than upstream on every render scene measured.

Harness: `ram_baseline.py` (same folder) · Raw data: `ram_baseline.json`
(45 child runs, per-run values included).

## Method

- Arms, identical scene code/frames, fresh child process per run,
  5 runs per arm per scene, interleaved with rotating order:
  - `upstream` — git HEAD `5a0eb6f` `Ashen Core/src` only (`git archive`)
  - `fork-core` — working-tree `Ashen Core/src` only (frozen snapshot)
  - `fork-easy` — working-tree core + `import ashen_easy` (frozen snapshot;
    snapshot sha256 in the JSON, so concurrent edits cannot drift a run)
- Scenes: `import` (import only, no GL), `colonnade` (25 objects,
  15,540 verts), `meridian` (748 objects, 133,104 verts, reflection).
  Render scenes: `Renderer()` defaults (1280×720, shadow 1536,
  samples 4), 3 frames, scene rebuilt per frame at t=2.5+i/24
  (the `render_sequence` pattern), no PNG save. Frame mean identical
  across arms in every run (colonnade 141.0412, meridian 131.4606).
- Metrics from `/proc/self` in the child, renderer alive (last scene
  held): VmHWM (peak RSS) from `status`, PSS + Private_Dirty from
  `smaps_rollup`. Also recorded after `close()`+gc in the JSON.
- Env: Python 3.12.3, numpy 1.26.4, moderngl 5.13.0, Mesa llvmpipe
  (software GL, GL 4.5), `LP_NUM_THREADS=2`,
  `PYTHONDONTWRITEBYTECODE=1` (both arms compile from source),
  Xvfb. Software-GL numbers include Mesa CPU-side buffers — a baseline
  for this VM, not a GPU machine. PSS divides shared pages among
  sharers, so it moves with concurrent processes; VmHWM and
  Private_Dirty are the stable columns.

## Results — median (max) MiB, renderer alive, n=5

| Scene | Arm | VmHWM | PSS | Private_Dirty | ΔVmHWM vs upstream | ΔPSS vs upstream |
|---|---|---:|---:|---:|---:|---:|
| import | upstream | 41.3 (41.7) | 31.9 (32.9) | 22.2 (22.2) | — | — |
| import | fork-core | 42.0 (42.4) | 31.2 (32.7) | 22.8 (22.8) | +1.8% | −2.1% |
| import | fork-easy | 47.3 (47.5) | 34.5 (37.7) | 27.5 (27.6) | +14.5% (+6.0 MiB) | +8.0% |
| colonnade | upstream | 208.4 (209.1) | 180.1 (183.3) | 120.1 (120.2) | — | — |
| colonnade | fork-core | 213.4 (216.4) | 185.4 (188.0) | 124.4 (127.0) | +2.4% | +3.0% |
| colonnade | fork-easy | 216.7 (217.1) | 186.7 (190.4) | 128.0 (128.1) | +4.0% (+8.2 MiB) | +3.7% |
| meridian | upstream | 237.7 (237.7) | 205.4 (206.0) | 148.5 (148.7) | — | — |
| meridian | fork-core | 276.3 (276.5) | 244.1 (245.2) | 187.2 (187.3) | +16.3% (+38.6 MiB) | +18.8% |
| meridian | fork-easy | 279.0 (279.2) | 246.6 (247.9) | 189.6 (189.8) | +17.4% (+41.3 MiB) | +20.1% |

After `close()`+gc, median PSS: colonnade 124.7 / 130.0 / 131.1 MiB,
meridian 149.7 / 142.6 / 145.4 MiB (upstream / fork-core / fork-easy) —
the fork's extra meridian memory is released on close, not retained.

## Reading (observation, not attribution proof)

- `import ashen_easy` costs ≈ +5.3 MiB VmHWM over fork-core
  (47.3 vs 42.0); core changes alone ≈ +0.7 MiB at import.
- The big fork delta is meridian render (+38.6 MiB fork-core), almost
  all Private_Dirty, i.e. real allocations, not shared-page accounting.
  Plausible contributors for the later phase to verify: fork vertex
  format is 30 floats/vert vs upstream 13 (133k verts ⇒ ≈16.0 vs
  6.9 MiB per packed copy), the renderer's `_geometry_cache` holding
  packed chunks across frames, and the extra `scene_target` capture.
  Colonnade (15.5k verts) delta is only +4.9 MiB, consistent with a
  per-vertex cost.
- One outlier: colonnade fork-core rep2 VmHWM 160.3 MiB / PSS 133.6
  with normal Private_Dirty (126.9 MiB) and identical frame — shared
  library pages simply not resident that run. Median/max unaffected.
- VmHWM spread within an arm is ≤1.1 MiB except that outlier;
  PSS spread is wider (concurrent swarm processes share Mesa/Python
  pages). Re-run on a quiet machine before claiming small deltas.

## Re-run

```bash
LP_NUM_THREADS=2 xvfb-run -a python contrib/ashen_easy/proof/ram_baseline.py \
    --runs 5 --out contrib/ashen_easy/proof/ram_baseline.json
```

(venv with moderngl/numpy/Pillow; run from repo root. Local only —
nothing pushed.)
