#!/bin/sh
# Build the Rust pathtrace hot path and install the shared library
# beside pathtrace.py, where its ctypes loader looks first.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
for lib in libashen_pathtrace.so libashen_pathtrace.dylib; do
    if [ -f "target/release/$lib" ]; then
        cp "target/release/$lib" "../../_ashen_pathtrace.so"
        echo "installed ../../_ashen_pathtrace.so (from $lib)"
        exit 0
    fi
done
echo "no shared library found in target/release/" >&2
exit 1
