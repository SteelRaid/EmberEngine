# ashen_rust — Rust core + Python easy API

Direction (Heitik, 2026-12-27): **Rust core, Python easy API.**
`contrib/ashen_easy` stays the agent-facing surface (dicts in, video
out). Hot kernels move to Rust one at a time, each with the same
contract as its Python twin, A/B benchmarked before wiring into core.
Nothing here edits Ashen Core yet.

## Toolchain (verified 2026-12-27 on this VM)

| Piece | State |
|---|---|
| cargo / rustc | **1.100.1** via rustup at `~/.cargo/bin` — NOT on default PATH. Use `export PATH="$HOME/.cargo/bin:$PATH"` (apt cargo 1.75 also exists, do not use). |
| Python | 3.12.3, numpy 1.26.4 |
| maturin | not installed; **1.17.1 available on PyPI** (`pip index versions maturin`) |
| PyO3 | not a pip package (pip lookup correctly fails) — it is a crates.io dependency, fetched by cargo at maturin build time. Pinned `0.25` in Cargo.toml, verify at first build. |
| RAM note | VM had ~0.5 GB free at scaffold time — core is zero-dependency so `cargo test` stays light; do the first maturin/PyO3 build when RAM is free (BistroClips freeze). |

## Layout

```
Cargo.toml            zero-dep core (cargo test --offline)
src/lib.rs            crate root, kernel roadmap
src/pack.rs           kernel 1: geometry packing (Nx13 f32 + casters)
crates/ashen_rust_py/  PyO3 bindings crate (maturin manifest-path)
tests/pack_test.rs    contract tests (scale/translate/normal, singular, empty)
benches/pack_bench.rs std-only bench, meridian-sized (133k verts), no criterion
pyproject.toml        maturin backend, module ashen_rust._core
python/ashen_rust/    easy wrapper; HAVE_RUST=False -> ashen_easy fallback
bench_compare.py      A/B: naive vs fast_numpy vs rust, interleaved, JSON
```

## Kernel 1 contract (mirrors ashen_easy/benchmark.py)

`pos = T·p + position`, `normal = normalize(inv(T)ᵀ·n)`, float64 math,
vertex = `[pos3, normal3, attrs7]` as f32, casters for shadow casters.
One exact-size allocation per output. Degenerate normal -> (0,0,0)
instead of NaN (documented divergence). Singular transform -> error.

## Build / test (light first)

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cd contrib/ashen_rust
cargo test                 # zero deps, offline, seconds
cargo bench --bench pack_bench
PYTHONPATH="contrib:contrib/ashen_rust/python" \
  python3 contrib/ashen_rust/bench_compare.py   # from repo root
```

Python extension (heavier: downloads PyO3, compiles — schedule it):

```bash
pip install "maturin>=1.7,<2"        # or pipx / venv
cd contrib/ashen_rust && maturin develop --release
# then bench_compare.py automatically includes the rust mode
```

## Binding plan

1. **Now:** flat lists in/out (`pack_flat`), wrapper hides PyO3,
   fallback keeps everything working unbuilt. `HAVE_RUST` is the
   honesty flag — never claim Rust speed when False.
2. **Next:** single scene-level call + zero-copy numpy buffers
   (`numpy` crate / buffer protocol), release the GIL
   (`Python::allow_threads`) around packing; target: beat
   `fast_geometry` median on bench_compare.py, max-abs-diff 0.
3. **Then, kernel by kernel** (each: Rust + twin test + A/B row):
   mesh_ops (volume/manifold/subdivide), scatter/instancing,
   pathtrace inner loop, formats parsers (OBJ/STL/PLY first).
   Renderer/GL stays Python until packing is proven in the real
   meridian scene, then buffer-reuse core change is proposed with
   numbers, not vibes.
4. **Packaging:** maturin wheels per platform; `ashen_easy` imports
   `ashen_rust` optionally so source-only installs never break.
