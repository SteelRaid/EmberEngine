#!/bin/sh
# Build wave21 PyO3 kernels, place extension beside wave21_rust_hot.py.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
for lib in lib_wave21_rust_hot.so lib_wave21_rust_hot.dylib; do
    if [ -f "target/release/$lib" ]; then
        cp "target/release/$lib" ../_wave21_rust_hot.abi3.so
        echo "installed ../_wave21_rust_hot.abi3.so"
    fi
done
