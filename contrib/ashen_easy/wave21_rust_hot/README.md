# Wave21 Rust hot paths

PyO3 bridge (`../wave21_rust_hot.py`) wiring the remaining
pure-Python loops on large models to Rust, behind the unchanged
easy API. Wave16 wired binary STL; scatter/instancing pack36 and
core vertex packing were already Rust.

Wired in wave21:

- `formats.load_model` / `save_model`: OBJ (incl. mtllib/usemtl,
  groups, vertex colours, negative indices, quads/ngons, `w`,
  continuations), PLY ascii + binary LE/BE (generic elements/props,
  colours, `s`/`t` uvs), OFF/NOFF/STOFF/COFF/CNOFF, ascii STL.
- `Model.computed_normals` (exact, incl. CPython 3.12+ compensated
  `sum()` mirroring) and `Model.to_ashen_mesh` expanded packing.
- `instancing._morton_order`; `visible_mask` /
  `shadow_relevant_mask` now call the existing `rust_scatter`
  kernel (it existed but instancing never used it).

Contract: value/byte-identical to the Python implementations
(`format(x, ".9g")` mirrored and fuzz-checked); anything the
kernel does not handle exactly raises and the caller falls back
to Python, reproducing its result or exception. Thresholds:
32 KiB input for parsers, 1024 faces for packers/normals,
8192 centres for Morton, 4096 instances for masks.
`ASHEN_WAVE21_RUST=0` forces Python.

Build: `./build.sh` (cargo + copy `.so` beside the bridge).
Tests: `../tests/test_wave21_rust_hot.py`.
Bench: `../bench_wave21_rust.py` -> `../proof/wave21_rust_bench.json`.
