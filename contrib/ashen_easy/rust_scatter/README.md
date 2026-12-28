# rust_scatter — Rust scatter/instancing for ashen_easy

Zero-dependency cdylib (C ABI, ctypes from `../rust_scatter.py`) that
accelerates the 100k-instance path: `scatter.scatter_points`,
`scatter.instance_on_points` draws, `ashen_core.Scene.add` transforms,
`instancing._pack_instances` (36-float rows) and
`instancing.visible_mask`.

Build:

```sh
cd rust_scatter && cargo build --release   # or ./build.sh
```

Semantics are identical to Python, including the RNG: the kernel
reimplements CPython's `random.Random(int_seed)` MT19937 seeding and
draw order, so the same seed produces bit-identical points, variant
picks, scales and rotations. The only algorithmic change is
`min_distance` rejection: a dense spatial grid (cell = min_distance,
3×3 neighbourhood, hash-grid fallback for huge extents) instead of
Python's O(n²) scan — same accept/reject predicate, same accepted set.

`scatter_points` (count ≥ 512, no callable mask/height, int seed) and
`instancing._pack_instances` (≥ 512 instances) use it automatically
when built; everything falls back to Python when not built or with
`ASHEN_RUST_SCATTER=0`. For arrays end-to-end (no per-instance Python
objects) use `ashen_easy.rust_scatter.scatter_to_rows`.

Proof/benchmark: `../bench_scatter_100k.py` →
`../proof/scatter_100k.{json,md}`. Tests:
`../tests/test_rust_scatter.py`, plus `cargo test --release` here.
