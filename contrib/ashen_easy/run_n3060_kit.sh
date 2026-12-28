#!/usr/bin/env bash
# EmberEngine N3060 proof kit (wave38) -- TRUE ONE COMMAND, from anywhere:
#   bash contrib/ashen_easy/run_n3060_kit.sh
# It does everything itself, no manual steps, no sudo:
#   [1/4] check python3 + core deps (numpy/moderngl/glcontext)
#   [2/4] if deps missing: install core deps + Pillow (upstream leg
#         imports PIL; binary wheels only) into repo-local
#         .venv-n3060; if venv or
#         ensurepip is unavailable (Debian w/o python3-venv) or the
#         system python is externally managed, fall back to pip
#         --user (then --user --break-system-packages). Network is
#         used only in this stage, only when deps are missing.
#         --no-install (or N3060_NO_INSTALL=1) = old offline behaviour.
#   [3/4] render proof (Xvfb automatically when headless, Wayland-only,
#         or DISPLAY is set but not answering -- probed via stdlib
#         socket, no xdpyinfo needed; N3060_FORCE_XVFB=1 forces it)
#   [4/4] pack ONE send-back file: <out>/n3060_report.zip (proof JSON
#         + summary + hero PNG + install/run logs + checksums) and
#         print its absolute path. The zip is produced even when the
#         install or render fails, or the kit crashes.
# Args pass through to the kit: --quick, --out DIR, --frames N,
# --rounds N, --child-timeout S, --overall-timeout S, --upstream-src P.
# --self-test / --check-deps run directly (no install, no render).
# PYTHON=/path/to/python overrides the interpreter choice.
# Exit: 0=PASS (real N3060 candidate) 1=FAIL (real N3060 budget/deps)
#       3=NOT_N3060 (other CPU, rows stay NO) 2=no python3.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
REPO="$PWD"
KIT="contrib/ashen_easy/n3060_kit.py"
export PYTHONDONTWRITEBYTECODE=1
export N3060_WRAPPER="wave38"

# ---- parse wrapper-level args (strip --no-install, find --out) ----
NO_INSTALL="${N3060_NO_INSTALL:-0}"
OUT="n3060_proof_out"
ARGS=()
prev=""
for a in "$@"; do
  case "$a" in
    --no-install) NO_INSTALL=1 ;;
    --out=*) OUT="${a#--out=}"; ARGS+=("$a") ;;
    *) ARGS+=("$a"); [ "$prev" = "--out" ] && OUT="$a" ;;
  esac
  prev="$a"
done
case "$OUT" in /*) ;; *) OUT="$REPO/$OUT" ;; esac

# ---- no python3 at all: still leave a sendable report ----
if ! command -v "${PYTHON:-python3}" >/dev/null 2>&1; then
  echo "FAIL: python3 not found. Install Python 3.11+ first (see contrib/ashen_easy/N3060_KIT.md), then rerun this same command."
  mkdir -p "$OUT" 2>/dev/null || true
  {
    echo "EmberEngine N3060 proof kit -- FAIL (no python3)"
    echo "breadth-n3060: NO   A20-4: NO"
    echo "Reason: python3 not found on PATH; nothing was run."
    uname -a 2>/dev/null || true
    grep -m1 "model name" /proc/cpuinfo 2>/dev/null || true
  } > "$OUT/n3060_summary.txt" 2>/dev/null || true
  if command -v tar >/dev/null 2>&1; then
    (cd "$OUT" && tar -czf n3060_report.tar.gz n3060_summary.txt) 2>/dev/null \
      && echo "[n3060-kit] SEND THIS ONE FILE BACK: $OUT/n3060_report.tar.gz"
  else
    echo "[n3060-kit] SEND THIS ONE FILE BACK: $OUT/n3060_summary.txt"
  fi
  exit 2
fi
SYS_PY="${PYTHON:-python3}"

# --self-test / --check-deps: direct, never install
for a in "${ARGS[@]:-}"; do
  case "$a" in
    --self-test|--check-deps|--help|-h) exec "$SYS_PY" "$KIT" "${ARGS[@]}" ;;
  esac
done

mkdir -p "$OUT" || { echo "FAIL: cannot create output dir $OUT"; exit 1; }
INSTALL_LOG="$OUT/n3060_install.log"
RUN_LOG="$OUT/n3060_run.log"
: > "$INSTALL_LOG"
export N3060_INSTALL_LOG="n3060_install.log"
log_install() { echo "[n3060-kit] $*" | tee -a "$INSTALL_LOG"; }
PY=""
make_bundle() {
  # stdlib-only; try the chosen python, then system python
  "${PY:-$SYS_PY}" "$KIT" --make-bundle "$OUT" \
      --bundle-extra "$INSTALL_LOG" --bundle-extra "$RUN_LOG" 2>/dev/null \
    || "$SYS_PY" "$KIT" --make-bundle "$OUT" \
      --bundle-extra "$INSTALL_LOG" --bundle-extra "$RUN_LOG"
}
interrupted() {
  echo "[n3060-kit] interrupted; packing whatever evidence exists ..."
  echo "interrupted by user/signal" >> "$RUN_LOG"
  make_bundle || true
  exit 130
}
trap interrupted INT TERM

deps_ok() { "$1" "$KIT" --check-deps >/dev/null 2>&1; }
# full = core + Pillow (upstream Ashen child imports PIL; a core-only
# venv from an earlier kit must be topped up, not reused as-is)
deps_full_ok() { deps_ok "$1" && "$1" -c "import PIL" >/dev/null 2>&1; }
py_version() { "$1" -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null; }
py_ge_311() { "$1" -c 'import sys;raise SystemExit(0 if sys.version_info>=(3,11) else 1)' 2>/dev/null; }

# ---- [1/4] + [2/4] choose python, install core deps if missing ----
echo "[n3060-kit] [1/4] checking python + core deps ..."
METHOD=""
VENV="$REPO/.venv-n3060"
VENV_PY="$VENV/bin/python"
if [ -n "${PYTHON:-}" ]; then
  PY="$SYS_PY"
  if deps_full_ok "$PY"; then METHOD="explicit-python"
  elif [ "$NO_INSTALL" = "1" ]; then METHOD="skipped-no-install"
  elif ! py_ge_311 "$PY"; then METHOD="skipped-python-too-old"
  else
    log_install "[2/4] deps missing/incomplete for PYTHON=$PY; installing core deps into it ..."
    mapfile -t SPEC < <("$PY" "$KIT" --print-install-spec)
    export N3060_PIP_ATTEMPTED=1 N3060_NETWORK_USED=1
    if "$PY" -m pip install --only-binary=:all: --timeout 30 --retries 2 \
         --progress-bar off "${SPEC[@]}" >>"$INSTALL_LOG" 2>&1 \
       && deps_full_ok "$PY"; then
      METHOD="explicit-python"
    else
      METHOD="install-failed"
      log_install "install into PYTHON=$PY failed; see n3060_install.log in the zip. Running kit anyway so the failure is recorded."
    fi
  fi
elif [ -x "$VENV_PY" ] && deps_full_ok "$VENV_PY"; then
  PY="$VENV_PY"; METHOD="existing-venv"
elif deps_full_ok "$SYS_PY"; then
  PY="$SYS_PY"; METHOD="already-installed"
elif [ -n "${PYTHONNOUSERSITE:-}" ] \
     && ( unset PYTHONNOUSERSITE; deps_full_ok "$SYS_PY" ); then
  # deps exist in user-site but PYTHONNOUSERSITE hides them (seen on
  # the dev VM): unhide, no install, no network
  unset PYTHONNOUSERSITE
  PY="$SYS_PY"; METHOD="already-installed-usersite"
elif [ "$NO_INSTALL" = "1" ]; then
  PY="$SYS_PY"; METHOD="skipped-no-install"
  log_install "[2/4] deps missing and --no-install given; running offline, kit will record the failure."
elif ! py_ge_311 "$SYS_PY"; then
  PY="$SYS_PY"; METHOD="skipped-python-too-old"
  log_install "[2/4] python3 is $(py_version "$SYS_PY") (<3.11); not installing. Install Python 3.11+, then rerun this same command."
else
  mapfile -t SPEC < <("$SYS_PY" "$KIT" --print-install-spec)
  log_install "[2/4] deps missing/incomplete; installing ${SPEC[*]} (binary wheels only, no sudo) ..."
  export N3060_PIP_ATTEMPTED=1 N3060_NETWORK_USED=1
  # Route A: repo-local venv (clean, does not touch system python).
  # Never delete a .venv-n3060 we did not create (marker file).
  if [ -e "$VENV" ] && [ ! -e "$VENV/.n3060-kit-venv" ] && [ ! -x "$VENV_PY" ]; then
    log_install ".venv-n3060 exists but was not created by this kit and has no python; leaving it untouched, trying pip --user instead."
  else
    if [ -e "$VENV" ] && [ -e "$VENV/.n3060-kit-venv" ] && [ ! -x "$VENV_PY" ]; then
      log_install "removing broken kit venv .venv-n3060 and recreating it ..."
      rm -rf "$VENV"
    fi
    if [ ! -x "$VENV_PY" ]; then
      if "$SYS_PY" -m venv "$VENV" >>"$INSTALL_LOG" 2>&1; then
        touch "$VENV/.n3060-kit-venv"
      else
        log_install "venv creation failed (python3-venv/ensurepip missing?); falling back to pip --user."
        [ -e "$VENV/.n3060-kit-venv" ] && rm -rf "$VENV"
        # half-created venv without our marker: only remove if it has
        # no python and looks like a venv skeleton we just made
        if [ -d "$VENV" ] && [ ! -x "$VENV_PY" ] && [ -f "$VENV/pyvenv.cfg" ]; then
          rm -rf "$VENV"
        fi
      fi
    fi
    if [ -x "$VENV_PY" ]; then
      touch "$VENV/.n3060-kit-venv" 2>/dev/null || true
      if "$VENV_PY" -m pip install --only-binary=:all: --timeout 30 \
           --retries 2 --progress-bar off "${SPEC[@]}" \
           >>"$INSTALL_LOG" 2>&1 && deps_full_ok "$VENV_PY"; then
        PY="$VENV_PY"; METHOD="venv"
      else
        log_install "venv pip install failed or deps still not importable; falling back to pip --user."
      fi
    fi
  fi
  # Route B: pip --user (ensurepip first if pip itself is missing;
  # --break-system-packages only as the last resort on PEP 668
  # externally-managed systems, still --user scope, never sudo).
  if [ -z "$PY" ]; then
    if ! "$SYS_PY" -m pip --version >/dev/null 2>&1; then
      "$SYS_PY" -m ensurepip --user >>"$INSTALL_LOG" 2>&1 || true
    fi
    unset PYTHONNOUSERSITE
    if "$SYS_PY" -m pip install --user --only-binary=:all: --timeout 30 \
         --retries 2 --progress-bar off "${SPEC[@]}" \
         >>"$INSTALL_LOG" 2>&1 && deps_full_ok "$SYS_PY"; then
      PY="$SYS_PY"; METHOD="pip-user"
    elif "$SYS_PY" -m pip install --user --break-system-packages \
         --only-binary=:all: --timeout 30 --retries 2 \
         --progress-bar off "${SPEC[@]}" >>"$INSTALL_LOG" 2>&1 \
         && deps_full_ok "$SYS_PY"; then
      PY="$SYS_PY"; METHOD="pip-user-break-system-packages"
    else
      PY="$SYS_PY"; METHOD="install-failed"
      log_install "ALL install routes failed (network down? no wheel for this python/arch?). Running kit anyway so the failure + this log land in the send-back zip."
    fi
  fi
fi
export N3060_INSTALL_METHOD="$METHOD"
case "$METHOD" in
  already-installed|already-installed-usersite|existing-venv|explicit-python)
    echo "[n3060-kit] [2/4] deps already present; nothing to install (no network)." ;;
esac
echo "[n3060-kit] python: $PY ($(py_version "$PY"))  install_method=$METHOD"

# ---- [3/4] display decision + render ----
use_xvfb=0
if command -v xvfb-run >/dev/null 2>&1; then
  if [ "${N3060_FORCE_XVFB:-0}" = "1" ]; then
    use_xvfb=1
  elif [ -z "${DISPLAY:-}" ]; then
    # headless OR Wayland-only: glcontext's standalone context needs
    # an X display, WAYLAND_DISPLAY alone is not enough
    use_xvfb=1
  elif ! "$SYS_PY" "$KIT" --display-reachable >/dev/null 2>&1; then
    echo "[n3060-kit] DISPLAY=$DISPLAY is set but not answering; falling back to xvfb-run."
    use_xvfb=1
  fi
elif [ "${N3060_FORCE_XVFB:-0}" = "1" ] || [ -z "${DISPLAY:-}" ]; then
  echo "[n3060-kit] no xvfb-run and no reachable DISPLAY; running directly, GL failure (if any) is recorded in the zip."
fi

echo "[n3060-kit] [3/4] rendering proof (this is the slow part on N3060) ..."
: > "$RUN_LOG"
if [ "$use_xvfb" = "1" ]; then
  xvfb-run -a "$PY" "$KIT" "${ARGS[@]}" 2>&1 | tee "$RUN_LOG"
else
  "$PY" "$KIT" "${ARGS[@]}" 2>&1 | tee "$RUN_LOG"
fi
rc=${PIPESTATUS[0]}
trap - INT TERM
if [ "$rc" != "0" ] && [ "$rc" != "1" ] && [ "$rc" != "3" ]; then
  echo "[n3060-kit] kit exited abnormally (rc=$rc); packing logs as evidence." | tee -a "$RUN_LOG"
fi

# ---- [4/4] one send-back file (always) ----
echo "[n3060-kit] [4/4] packing send-back zip ..."
make_bundle || echo "[n3060-kit] WARNING: bundle failed; send the whole folder: $OUT"
echo "[n3060-kit] done, exit=$rc (0=PASS-candidate 1=FAIL 3=NOT_N3060)"
exit "$rc"
