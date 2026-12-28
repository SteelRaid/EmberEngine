#!/bin/sh
# Build the Rust scatter/instancing kernels and place the library
# beside rust_scatter.py (the bridge also finds target/release/).
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
for lib in libashen_rust_scatter.so libashen_rust_scatter.dylib ashen_rust_scatter.dll; do
    if [ -f "target/release/$lib" ]; then
        cp "target/release/$lib" ..
        echo "installed ../$lib"
    fi
done
