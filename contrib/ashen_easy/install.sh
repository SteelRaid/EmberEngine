#!/bin/sh
# EmberEngine (ashen_easy) install for Debian 13 / Elogos / Ubuntu.
# Usage: sh install.sh [--check] [--venv DIR]
#   --check   report python/deps only, install nothing
#   --venv    venv dir (default: ./.venv-ember)
set -eu
VENV="./.venv-ember"; CHECK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK=1 ;;
    --venv) shift; VENV="$1" ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done
PY="$(command -v python3 || true)"
[ -n "$PY" ] || { echo "python3 missing: sudo apt install python3 python3-venv" >&2; exit 1; }
"$PY" - <<'PYEOF'
import sys
print("python", sys.version.split()[0])
assert sys.version_info >= (3, 10), "need python >= 3.10"
for mod in ("numpy", "PIL"):
    try:
        __import__(mod); print(mod, "ok")
    except ImportError:
        print(mod, "MISSING (pip install numpy pillow)")
PYEOF
command -v ffmpeg >/dev/null && echo "ffmpeg ok" || echo "ffmpeg MISSING (sudo apt install ffmpeg)"
if [ "$CHECK" = 1 ]; then echo "check only; nothing installed"; exit 0; fi
"$PY" -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip numpy pillow moderngl
# Ship bytecode (wave31 A20-2): compiling the easy/core modules from
# source inside a render process sets a peak the render itself does
# not (~3.8 MiB on the hero leg); precompiling at install makes the
# shipped condition the measured precompiled arm.  Best-effort: a
# read-only tree still works, it just compiles on first import.
HERE="$(cd "$(dirname "$0")" && pwd)"
"$VENV/bin/python" -m compileall -q "$HERE" \
  "$HERE/../../Ashen Core/src" 2>/dev/null || \
  echo "note: bytecode precompile skipped (read-only tree?)"
echo "installed into $VENV"
echo "run: PYTHONPATH=contrib $VENV/bin/python -c \"from ashen_easy import help; print(help())\""
