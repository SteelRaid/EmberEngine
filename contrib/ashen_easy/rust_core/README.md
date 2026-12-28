# Ashen Rust solver core

Rust hot loops for `ashen_easy` physics / cloth / soft body / hair /
liquid / image blur+resize, behind the
exact same Python API. Zero dependencies: a `cdylib` with a plain C
ABI, loaded by `../rust_accel.py` via `ctypes` (no PyO3, no pip
install, builds offline).

## What runs in Rust

| Python call | Rust kernel | Notes |
|---|---|---|
| `physics.World.step(dt, substeps)` | `ashen_physics_step` | integrate + plane/sphere/box statics + body-body impulse + sleep; collision events returned in the same order |
| `cloth.Cloth.step(dt, substeps, iterations)` | `ashen_cloth_step` | whole step incl. substeps: wind aero, XPBD constraints, colliders + positional friction, self-collision, tearing |
| `soft_hair.SoftBody.step(dt, substeps, iterations)` | `ashen_soft_step` | XPBD springs (structural/shear/bend compliance), volume-preservation pressure, goal stiffness/weights, ground friction + sphere colliders, plastic rest-length creep |
| `soft_hair.Hair.step(dt, substeps)` | `ashen_hair_step` | XPBD guide chains (segment + bend), clump neighbours (4 nearest roots, found in Rust), scalp-sphere collision, wind/damping |
| `liquid.Liquid.step` (SPH) | `ashen_sph_step` | spatial-hash neighbours, poly6 density + wall correction, Tait EOS, spiky pressure, viscosity, XSPH, anti-clumping |
| `liquid.Liquid.step` (FLIP) | `ashen_flip_step` | P2G transfer, MAC pressure projection (Jacobi-PCG), PIC/FLIP blend, advect |
| `compositor._blur` / `_blur_axis` / `_blur_xy` | `ashen_image_blur` | separable gaussian, edge-replicate, caller-computed kernel weights; float64 HxWxC >= 1024 elements, smaller stays on numpy |
| `compositor.resize` | `ashen_image_resize` | bilinear edge-clamped / nearest round-half-even (Python `round` semantics), kind-preserving |

Everything else (construction, presets, scatter, emitters, stats,
export, hair children/tube meshing) stays in Python. Liquid particle
buffers are numpy arrays passed zero-copy; physics/cloth/soft/hair
marshal flat `array('d')` buffers once per `step()` call (all
substeps run inside Rust).

## Fallback & switches

- No `.so`/`.dylib`/`.dll`, wrong platform, or load failure → the
  original Python/numpy solver runs. Nothing breaks.
- `ASHEN_RUST=0` forces the Python solver (equivalence tests and the
  benchmark use this).
- `ASHEN_RUST_LIB=/path/to/lib` loads a specific build.
- `import rust_accel; rust_accel.status()` says what is active.

## Determinism / equivalence

Physics, cloth, soft body and hair mirror the Python operation order
exactly and are **bit-identical** to the Python solver (verified in
`tests/test_rust_accel.py` and `tests/test_rust_soft_hair.py`,
including collision event order, sleep state, tearing, plastic rest
lengths and hair prev/vel state; the soft volume denominator and hair
clump centre mirror CPython's Neumaier-compensated `sum()`). SPH/FLIP agree to floating-point reduction-order
noise (~1e-12 on final positions in the proof run) because numpy's
pairwise/`add.at` summation order differs from the sequential Rust
loops. Image blur/resize mirror the compositor operation order and
are **bit-identical** to the fallback (wave26,
`tests/test_wave26_speed.py`). Single-threaded: no
thread-count-dependent results.

## Build

```sh
./build.sh          # cargo build --release + copy lib beside rust_accel.py
```

A prebuilt Linux x86-64 `libashen_rust_core.so` is checked in beside
`rust_accel.py` so it works out of the box here; rebuild on other
platforms. Requires a Rust toolchain (`cargo`); no network needed
(the crate has no dependencies).

## Proof

```sh
python3 ../benchmark_rust.py     # Python vs Rust, same workloads,
                                 # checksums compared, writes
                                 # ../proof/rust_benchmark.json
python3 ../tests/test_rust_accel.py
python3 ../tests/test_rust_soft_hair.py
# proof frames (flag/drape/jelly/hair, Rust-stepped, software-shaded):
python3 contrib/ashen_easy/proof/cloth_soft_hair_rust_proof.py
```
