# ashen_pathtrace (Rust hot path)

Rust implementation of the hot path of `../../pathtrace.py`:

- BVH build (16-bin SAH over all centroid axes, leaf ≤8 unless SAH
  prefers a leaf up to 16, median fallback for degenerate centroids)
  and iterative slab traversal with best-t pruning, near child first;
  any-hit occlusion exits on the first blocker. `Scene.bvh_stats()`
  reports nodes/leaves/depth; `Scene.intersect_batch(rays)` fires a
  whole batch in one ctypes call (per-ray calls cap ~150k rays/s)
- Ray/sphere, ray/triangle (Möller–Trumbore, double/single-sided) and
  ray/plane intersection, closest-hit and occlusion, in f64 with the
  same formulas as Python (hit distances agree to < 1e-9)
- The full Monte Carlo render loop: cosine diffuse + jittered
  specular, Schlick/GGX sun with shadow transmittance (glass tints
  shadows), principled lobes (subsurface/coat/sheen/anisotropy/
  specular tint/thin film), dielectric transmission + absorption,
  MIS emissive-sphere area lights (uniform solid-angle cone sampling
  toward the sphere — no back-face waste; uniform-area fallback
  inside the light), Henyey–Greenstein volumetrics, sun disc,
  adaptive sampling, per-sample firefly clamp (`render(clamp=)`) —
  row-parallel over std threads, deterministic per seed
- Primary-ray AOV export (albedo/normal/depth) feeding the denoiser
  hook: `render(..., denoiser="balanced")` runs the edge-aware
  a-trous filter from `../../denoiser.py`, or pass a callable
  `hook(image, aovs)`. `pathtrace.render_aovs()` exposes the AOVs

Std-only, no external crates, C ABI. Python loads it with ctypes, so
there is no PyO3/maturin dependency and the build works offline.
Textured materials and HDRI environments still render on the Python
path (their intersect/occlusion rays still go through Rust);
`pathtrace.backend_info()` reports what loaded, and
`pathtrace.benchmark_rust_vs_python()` measures both sides.

## Build

```sh
cd contrib/ashen_easy/rust/ashen_pathtrace
cargo build --release
cp target/release/libashen_pathtrace.so ../../_ashen_pathtrace.so
# or: ./build.sh   (does both, from anywhere)
```

`pathtrace.py` looks for the library at `$ASHEN_PATHTRACE_LIB`,
`_ashen_pathtrace.so` / `libashen_pathtrace.so` beside itself, then
`rust/ashen_pathtrace/target/release/`. If none loads, everything
falls back to the Python reference — same API, slower.

Force a side per scene/render or globally:

```python
Scene(..., backend="rust" | "python" | "auto")
render(scene, cam, backend="rust", threads=4)
# ASHEN_PATHTRACE_BACKEND=python python ...
```

Explicit `backend="rust"` with no library (or a textured/HDRI scene)
raises instead of silently falling back; `Image.backend` always says
who rendered.

## Notes

- The Rust RNG is MT19937 with CPython's seeding and `random()`
  construction, consumed in the same order as `_trace`, so same-seed
  renders match the Python backend to float rounding (~ulps).
  Intersect hit distances agree to < 1e-9.
- The Python `Scene` is treated as immutable once built (the Rust
  side copies geometry/materials); build a new Scene to change it.
- `Scene.bvh` (Python) is built lazily on first access for
  inspection/back-compat; with the Rust backend the hot BVH is here.
- Older `.so` builds without the advanced exports (stats/batch/AOVs/
  clamp slot) still load; `backend_info()["rust_features"]` lists
  what the loaded build actually has, and clamp/AOV requests degrade
  explicitly instead of silently misrendering.
- Proof: `python ../../proof_pathtrace_rust.py` (unseen scene,
  PSNR vs independent-seed reference, BVH/Rust-vs-Python benchmarks).
