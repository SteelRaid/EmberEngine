# wave26_rust_yuv

rgb24 -> yuv420p (BT.709 limited range) Rust kernel for the EmberEngine
4K60 encoder pipe (A18-4). Feeding ffmpeg yuv420p halves pipe bytes
(12.4 MB vs 24.9 MB per 3840x2160 frame) and removes ffmpeg's
rgb->yuv conversion from the encode stage.

Build: `./build.sh` (cargo release, copies `libwave26_rust_yuv.so`
beside `wave26_4k60.py`). Python side: `wave26_4k60.rgb24_to_yuv420p`
(ctypes, numpy fallback with identical equations, <=1 LSB).

C ABI: `ember_rgb24_to_yuv420p(src, w, h, dst, threads) -> 0/-1`,
even dimensions, chroma = 2x2 box average then BT.709 conversion.
