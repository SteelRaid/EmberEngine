# Rust pack30 + scene cache in core render path (2026-12-27)

Integration: `renderer._geometry` packs per instance via Rust `ashen_pack30_transformed` (contrib/ashen_easy/rust_pack, Nx30 pos3/normal3/attrs7/uv2/pbr15 + casters + centroid) into preallocated group slices; NumPy fallback identical layout; whole-scene cache in Renderer for camera-only frames. Toggles: ASHEN_RUST_PACK=0/1, ASHEN_GEOMETRY_CACHE=0, ASHEN_RUST_PACK_LIB=path.

Device: llvmpipe (LLVM 20.1.2, 256 bits); loadavg (3.62109375, 2.9130859375, 3.0908203125) -> (3.4912109375, 2.8974609375, 3.0849609375) (shared box, modes interleaved; treat ratios as indicative).

| scene | obj | verts | pack numpy med ms | rust med ms (x) | cached med ms (x) | vertex floats differing | pixels differing |
|---|---:|---:|---:|---:|---:|---:|---:|
| meridian | 748 | 133104 | 25.344 | 5.66 (4.48x) | 0.629 (40.29x) | 360/4296744 (max 9.09e-17) | 0 |
| colonnade | 25 | 15540 | 1.365 | 0.316 (4.32x) | 0.018 (75.83x) | 0/512712 (max 0.00e+00) | 0 |
| mobile | 6 | 18444 | 1.233 | 0.244 (5.05x) | 0.008 (154.12x) | 0/608652 (max 0.00e+00) | 0 |
| mixed_opaque_mask_blend_transmission | 5 | 180 | 0.148 | 0.072 (2.06x) | 0.006 (24.67x) | 0/5616 (max 0.00e+00) | 0 |

Pixel proof: 480x270, shadow 512, samples 1, sha256 per mode in rust_pack_core.json; all modes byte-identical frames.
Vertex arrays are not byte-identical on meridian: f64 summation/inverse order differs at ~1e-16 on near-zero components; no pixel changed.
Cache contract: meshes/materials immutable once rendered (replace Mesh/arrays to change shape); transform/position/shadow-flag changes invalidate. Cached arrays read-only.
