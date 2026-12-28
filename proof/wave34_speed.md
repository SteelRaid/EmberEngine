# Wave34 SPEED/RAM — every comparable operation vs Ashen main

Upstream `5a0eb6f` · proof: `proof_wave34_speed.py`
(`--main` / `--ram` / `--render`) · JSON: `wave34_speed_main.json`,
`wave34_ram_import.json`, `wave34_speed_render.json`

## Comparable-op matrix: 46/46 > 1x

Expanded from wave26's 17 ops to every upstream-comparable
operation (geometry small/default/large, Mesh/vector/unit/Camera/
Sun/Scene construct+add, Material incl. cold colour, packing,
`_sun_matrix`, 4 scene loads, `save_png`). ABBA, headline =
median per-round paired ratio; block-median and min ratios in JSON.

- Below 1x: **none** on paired median, block median, or min.
  Slowest: Camera.look_at 1.147x paired (1.125 median, 1.113 min),
  Camera direct 1.163x, cylinder sides256 1.194x paired
  (5.046 median — steal bursts), Mesh 36verts 1.244x,
  save_png noise 1.307x, prism hexagon 1.425x paired.
- Fastest: linear_rgb 25.840x, _sun_matrix 100k 22.100x,
  ring large 18.193x, triangles 7938tri Rust expand 14.698x paired
  (11.022 median), scene load mobile 14.675x.
- Fork also builds corner UVs on every primitive and packs
  30 floats/vert vs upstream 13; ratios are despite that.
- Checksums: triangles/cylinder/lathe/ring positions+normals
  bit-identical to upstream; box/prism positions identical,
  normals max diff 0 / 6e-8; save_png pixels identical.

## Wave34 fixes (slowest ops found by the expanded matrix)

1. **Rust expand wired in**: `ashen_expand_indexed` (existing kernel,
   + finite check) now backs `geometry._expanded` for >=4096 faces
   via lazy `ashen_core/_rustpack.py`. Bit-identical output,
   same degenerate/finite errors. Size gate keeps the Rust library
   unloaded for small scenes (wave33 RAM leg margin is <1 MiB).
   triangles 7938tri: 14.698x paired vs upstream.
2. **Rust transform_uvs**: new `ashen_transform_uvs[_f32]` kernels
   back `Texture.transform_uvs` for >=8192 UVs, identical f64 math.
   Fork-only 10k: ~975us (wave26, over 1000us budget under load)
   -> 22.0us median.
3. **Cold colour**: `_hex_cached` via lazy 256-entry channel table,
   identical values. Material+linear_rgb cold colour was ~0.99x
   upstream -> 2.904x paired.
4. **save_png**: zlib level-1 + Up filter instead of PIL default
   (was identical code to upstream, ~1.0x). Noise 640x360 1.307x,
   smooth 720p 4.457x paired; pixels identical; files larger
   (smooth 8343 -> 24845 bytes; noise 692546 -> 691838).
   `ASHEN_PNG_FAST=0` restores PIL.
5. **Camera/Sun slots + hand-written Camera.__init__**: Camera
   direct/look_at were 0.94-0.99x (identical dataclass) ->
   1.163x / 1.147x paired. Same signature/eq/hash/repr/replace.

Fork-only budgets all pass: transform_uvs 10k 22.0us,
triangles+uvs 7938tri 111.5us, triangles+uvs 1058tri 141.5us,
Texture construct 21.4us, textured packing 61.6us,
full-PBR Material 6.7us median (3.6 min).

## RAM / import leg (fresh subprocess ABBA x16/side)

- VmHWM after import + Scene + box + Material: fork 32,514 KiB
  vs upstream 38,062 KiB median = **0.8542x** (below main).
- Bare import: fork 0.28ms vs upstream 207.51ms median (lazy
  package vs eager moderngl/Pillow; moderngl stubbed both sides).
- Import+scene+box total: 1.093x faster fork.
- Wave33 hero RAM leg unchanged in structure: Rust library still
  size-gated out of small scenes; not re-measured this wave.

## Render ABBA 1280x720 (EGL llvmpipe, frame cache off, load ~6.7)

Median speedup 2.438-4.074x across 4 scenes x sequence/same-frame;
3/8 below the 3x median bar under parallel-swarm load
(colonnade seq 2.787, colonnade same 2.906, mobile seq 2.438),
min speedup 4.941-10.097x (all >3). Not a quiet-box claim:
rerun `--render` quiet for the A20-2 speed leg. Xvfb unusable
(/tmp 100% full), EGL llvmpipe used for both renderers.

## Tests

- Rust `cargo test --release --lib`: 9/9 (incl. new transform_uvs
  + NaN-expand tests). Doctest leg fails only on full /tmp.
- `test_wave34_speed.py`: 6/6 (Rust expand/transform identity +
  rejection, cold colour values, fast PNG pixels + opt-out).
- `test_wave26_speed.py`: 11/11. `test_fast_geometry.py`: 4/4.
- `test_uv_texture.py`: 2/3, 1 error = XOpenDisplay (env, /tmp full).

Nothing pushed.
