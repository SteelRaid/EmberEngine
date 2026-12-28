#!/bin/sh
# Build the wave16 PyO3 binary-STL kernels and place the extension
# beside wave16_rust_formats.py (the bridge also finds target/release/).
# Needs cargo + crates.io access for pyo3 (first build only); no maturin.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
for lib in lib_wave16_rust_formats.so lib_wave16_rust_formats.dylib; do
    if [ -f "target/release/$lib" ]; then
        cp "target/release/$lib" ../_wave16_rust_formats.abi3.so
        echo "installed ../_wave16_rust_formats.abi3.so"
    fi
done
