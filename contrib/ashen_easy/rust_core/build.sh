#!/bin/sh
# Build the Rust solver core and place the library beside rust_accel.py.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
for lib in libashen_rust_core.so libashen_rust_core.dylib ashen_rust_core.dll; do
    if [ -f "target/release/$lib" ]; then
        cp "target/release/$lib" ..
        echo "installed ../$lib"
    fi
done
