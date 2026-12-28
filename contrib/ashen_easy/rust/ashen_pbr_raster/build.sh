#!/bin/sh
# Build the Rust pbr_raster hot path and install the shared library
# beside pbr_raster.py, where pbr_raster_rust.py's ctypes loader looks.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
for lib in libashen_pbr_raster.so libashen_pbr_raster.dylib; do
    if [ -f "target/release/$lib" ]; then
        cp "target/release/$lib" "../../_ashen_pbr_raster.so"
        echo "installed ../../_ashen_pbr_raster.so (from $lib)"
        exit 0
    fi
done
echo "no shared library found in target/release/" >&2
exit 1
