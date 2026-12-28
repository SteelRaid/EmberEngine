# Wave16 Rust formats bridge (binary STL)

PyO3 extension wiring the one formats/instancing/scatter hot path that
was not Rust-backed yet: **binary STL load/save** in `../formats.py`.
Scatter (`rust_scatter`) and instancing pack36 were already Rust;
`formats.load_model` / `save_model` were pure-Python `struct` loops.

Easy API unchanged: same `load_model("x.stl")` / `save_model(model,
"x.stl")`, same `Model` shapes, byte-identical output. Above
`MIN_FACES = 256` triangles the Rust kernels run; below that, when
unbuilt, or with `ASHEN_WAVE16_RUST=0`, the original Python loops run.
Anything Rust refuses (negative face indices, string components,
out-of-range indices, f32-overflow values) falls back to Python,
which reproduces its own result or exception type exactly.

## Why PyO3, not ctypes

`Model.vertices`/`faces` are lists of tuples. A ctypes kernel needs
numpy buffers, and list-of-tuples <-> ndarray conversion costs more
than the kernel saves (measured at 100k triangles, conversion
included: save 599ms Python vs 273ms ctypes+numpy; load 208ms vs
157ms). PyO3 reads/builds the Python lists directly in Rust. The
older `rust_pack` STL kernel also computes face normals in f32, so
its bytes differ from Python's in ~91% of records; this kernel
mirrors `formats._face_normal` in f64, operation for operation, and
is byte-identical (degenerate, -0.0, inf, nan, subnormal cases in
the tests).

Load is allocation-bound (300k vertex tuples + 900k floats at 100k
triangles must exist either way), so its speedup is honestly small
(~1.1-2x); save is loop-bound and gains ~11-23x. The parse kernel
pauses cyclic GC during bulk tuple creation (acyclic float/int
tuples only; prior GC state restored exactly) — that alone measured
~45% of parse time at 100k triangles.

## Build / test / bench

```sh
./build.sh                 # cargo build --release + copy .so beside bridge
python3 ../tests/test_wave16_rust_formats.py
python3 ../bench_wave16_rust_formats.py   # -> ../proof/wave16_rust_formats_bench.json
```

Needs cargo and (first build only) crates.io access for pyo3 0.25 —
same pin as `contrib/ashen_rust/crates/ashen_rust_py`. No maturin:
plain cargo cdylib, abi3 (CPython >= 3.10), loaded by
`../wave16_rust_formats.py` via importlib. `ASHEN_WAVE16_RUST_LIB`
overrides the .so path; `wave16_rust_formats.status()` reports
availability and how many calls Rust actually served.

No RAM claim (RAM pass is last, per plan): the pack kernel holds one
`Vec<[f64;3]>` copy of vertices plus the output bytes; parse holds
only the resulting Model lists.
