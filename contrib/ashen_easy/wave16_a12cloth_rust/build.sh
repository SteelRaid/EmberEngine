#!/bin/sh
# Build the Wave16 A12 cloth Rust core and place it beside
# wave16_a12cloth_character.py (the loader also finds target/release/).
# Zero dependencies: no crates.io access needed.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
for lib in libwave16_a12cloth.so libwave16_a12cloth.dylib; do
    if [ -f "target/release/$lib" ]; then
        cp "target/release/$lib" "../$lib"
        echo "installed ../$lib"
    fi
done
