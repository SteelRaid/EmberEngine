# ashen_rust_pack — Rust geometry/instancing/formats hot paths

No-dependency Rust crate (cdylib + rlib + bench bin) mirroring the exact
layouts of the Python/main pack paths, called from Python via ctypes on
NumPy buffers (`../rust_pack.py`, zero copy in, preallocated out).
If unbuilt, `rust_pack.available()` is False and callers keep NumPy.

```sh
cargo build --release        # libashen_rust_pack.so (415 KB)
cargo test --release         # 8 tests
./target/release/ashen_pack_bench
python3 ../bench_rust_pack.py --json bench_vs_python.json
```

| Rust fn | Python/main path replaced |
|---|---|
| `pack15` / `pack15_transformed` | `renderer._geometry` Nx15 chunk (pos3 normal3 attrs7 uv2), world transform + `normals @ inv(T)` renormalised |
| `pack30_transformed` | current core `renderer._geometry` Nx30 chunk (pos3 normal3 attrs7 uv2 pbr15) + shadow casters + centroid; **integrated in core render path** (auto-detected cdylib, NumPy fallback, whole-scene cache; `ASHEN_RUST_PACK=0/1`, `ASHEN_GEOMETRY_CACHE=0`) — proof `../proof/rust_pack_core.md` |
| `expand_indexed` | `geometry._expanded/triangles` (flat normals, degenerate = error) |
| `pack_instances` | `instancing._pack_instances` Nx20 rows + centres + radii (largest singular value via Jacobi eigen of AᵀA, no LAPACK) |
| `visible_mask` | `instancing.visible_mask` frustum sphere test |
| `pack_glb_blob` | `formats.py` glTF binary blob (`struct.pack` joins) — byte-exact |
| `pack_binary_stl` / `parse_binary_stl` | `formats._save_stl/_load_stl` binary — byte-exact write |
| `parse_obj` | OBJ `v`/`f` read (fan triangulation, negative indices); text writers stay Python |

## Measured (min-of-reps ms, shared swarm box, load ~1–12; see bench_vs_python.json)

150k verts / 100k tris / 10k instances. Python absolutes are
contention-inflated; ratios are same-process, same-estimator.

| path | Python/main | Rust | speedup |
|---|---:|---:|---:|
| pack15 150k v | 21.73 | 0.310 | 70× |
| pack15_transformed 150k v | 113.87 | 1.405 | 81× |
| expand_indexed 100k tris | 31.90 | 0.879 | 36× |
| pack_instances 10k (inv+det+SVD) | 194.01 | 0.861 | 225× |
| visible_mask 10k | 0.277 | 0.059 | 4.7× |
| glb_blob struct.pack 150k/100k | 505.38 | 0.384 | 1316× |
| glb_blob numpy-tobytes (best Py) | 0.688 | 0.384 | 1.8× |
| binary STL write 100k | 2591.89 | 0.802 | 3232× |
| binary STL parse 100k | 1088.84 | 0.222 | 4905× |

Correctness: pack15/GLB/STL byte-exact vs Python; transformed/expand/
instances/visible allclose (radii vs NumPy SVD atol 1e-9). Bench asserts
all of this before timing. Note `tobytes()` on a fresh 9 MB buffer cost
16–85 ms under swarm memory pressure and is excluded from pack rows —
it is the same memcpy on both sides; pass the Rust array straight to
`ctx.buffer(...)`/`.write(...)` instead.
