# ashen_pbr_raster

Rust tile-parallel f32 backend for `contrib/ashen_easy/pbr_raster.py`:
the full deferred pipeline (PCF shadow map, G-buffer raster, SSAO,
Cook-Torrance GGX direct + split-sum IBL, SSR, fog, bloom, ACES/sRGB)
mirrored formula-for-formula in f32, cut into 64x64 tiles with
work-stealing across std threads. Deterministic for any thread count.
Std-only, C ABI via ctypes — no PyO3/maturin, no network to build.

## Build

```sh
sh build.sh        # cargo build --release -> ../../_ashen_pbr_raster.so
```

## Use

```python
from pbr_raster_rust import render_rust, available
out = render_rust(scene, camera, width=960, height=540)  # same dict as render()
```

## Proof

`python3 proof_pbr_raster_rust.py` (in `contrib/ashen_easy/`) renders
the same 640x360 scene with both backends, interleaved timing, and
writes `proof/pbr_raster_rust.json` + contact sheet. Measured
2026-12-27: Python median 2.03 s, Rust 0.160 s (**12.7x**, 7.1x
single-threaded), 99.859% pixels exact, mean |diff| 0.0015 code
values, PSNR 61.5 dB. The environment split-sum data is built once by
the Python side and cached, as in the pure-Python path.
