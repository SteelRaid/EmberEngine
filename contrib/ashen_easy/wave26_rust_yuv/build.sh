#!/bin/sh
# Build the wave26 rgb24->yuv420p Rust kernel, place .so beside wave26_4k60.py.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
for lib in libwave26_rust_yuv.so libwave26_rust_yuv.dylib; do
    if [ -f "target/release/$lib" ]; then
        cp "target/release/$lib" ../libwave26_rust_yuv.so
        echo "installed ../libwave26_rust_yuv.so"
    fi
done
