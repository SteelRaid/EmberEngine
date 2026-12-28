"""EmberEngine N3060 proof kit (wave38) -- run this ON the real machine.

ONE command from the repo root (see N3060_KIT.md for the fresh-clone
one-liner):

    bash contrib/ashen_easy/run_n3060_kit.sh

That wrapper does everything, in order: (1) checks Python + core deps,
(2) if deps are missing, installs the core deps + Pillow (numpy/
moderngl/glcontext/Pillow, binary wheels only; Pillow is for the
upstream Ashen leg, which imports PIL) into repo-local ``.venv-n3060`` --
falling back to a pip ``--user`` install when venv/ensurepip is absent
(Debian without python3-venv) or the system Python is externally
managed; no sudo, ever -- (3) renders, under Xvfb automatically when
there is no reachable X display (headless, Wayland-only, or a stale
DISPLAY), and (4) packs ONE send-back file,
``n3060_proof_out/n3060_report.zip`` (proof JSON + summary + hero PNG
+ install/run logs + checksums), and prints its absolute path. Send
that one zip back, even on FAIL. ``--no-install`` restores the old
fully-offline behaviour; running this .py directly never installs.

Collects CPU / RAM / OS / GL info, renders the predeclared A20 hero
scene (1280x720, shadow 1024, samples=2 -- same scene and budget as
proof_wave27_ram.py) with the EmberEngine fork and with upstream Ashen
main (``git archive HEAD`` when a .git checkout is present), in fresh
subprocesses, alternating fork/upstream, and writes:

    n3060_proof_out/n3060_report.zip      <-- SEND THIS ONE FILE
    n3060_proof_out/n3060_proof.json      every number + verdict fields
    n3060_proof_out/n3060_hero_1280x720.png   fork hero frame
    n3060_proof_out/n3060_summary.txt     short human summary
    n3060_proof_out/n3060_install.log     wrapper install stage log
    n3060_proof_out/n3060_run.log         wrapper run log

Honesty rules baked in:
* ``is_n3060`` is detected from the real CPU model string. On any other
  machine the run is labelled NOT_N3060 and the breadth-n3060 / A20-4
  rows stay "NO" no matter how good the numbers look.
* A candidate additionally requires the row's actual hardware shape
  (Celeron + approx-4GB RAM, not just an N3060 string on a big-RAM
  box), the hero PNG actually written, and GL/non-blank agreement
  across ALL fork rounds (wave37, wave36 audit gaps 2/3/5).
* Provenance pins the fork code itself: aggregate SHA-256 over the
  importable ``ashen_easy`` top-level .py/.so files and the whole
  ``ashen_core`` tree, plus git dirty-state (wave37, gap 1). Idle RSS,
  import/renderer-creation/first-frame times and the parent+Xvfb
  footprint are recorded too (gaps 4/6).
* Even on a real N3060 this script only reports
  CANDIDATE_PASS_PENDING_ADJUDICATION -- it never flips a row itself.
* If upstream Ashen cannot be extracted (no .git, no --upstream-src),
  the speed-vs-Ashen leg is recorded as skipped with the reason; fork
  numbers are still reported. Nothing is estimated or filled in.
* No hostname in the output. Network is used ONLY by the wrapper's
  pip install stage when core deps are missing (recorded truthfully
  in ``deps.pip_attempted`` / ``deps.network_used`` /
  ``one_command.install_method``; ``--no-install`` = zero network).
  Failures -- missing deps, failed install, GL failure, even a kit
  crash caught by the wrapper -- still produce the send-back zip with
  the error, so a failed run is itself sendable evidence.

Budget (predeclared in wave24/wave27, unchanged): peak RSS <= 1536 MiB
(fits 4GB with OS headroom), hero median frame <= 30 s, frame non-blank.
Speed vs Ashen main is reported as a ratio; >= 1.0x is noted, not
required for the A20-4 budget verdict (that is the A20-2 speed row).

Kit result + exit code (also ``verdict.kit_result`` in the JSON):
  PASS       exit 0  real N3060, proof-grade, budget met -- still only
                     CANDIDATE_PASS_PENDING_ADJUDICATION for the rows
  FAIL       exit 1  real N3060 but deps/render/budget/proof-shape failed
  NOT_N3060  exit 3  any other CPU; numbers never transfer, rows stay NO
This .py never installs anything and makes no network call; the
wrapper shell script owns the optional pip stage and tells this file
what it did via N3060_* environment variables, which are recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent          # contrib/ashen_easy
ROOT = HERE.parents[1]                          # repo root
BUNDLE_NAME = "n3060_report.zip"   # the ONE file to send back (wave38)
BUDGET = {"rss_mib_max": 1536, "hero_frame_s_max": 30,
          "target": "Celeron N3060/4GB class: fits 4GB with OS headroom"}
SPEC = {"lighting": "sunset", "camera": "hero", "items": [
    {"shape": "box", "size": [3, 3, 0.4], "at": [0, 0, 0],
     "color": "terracotta"},
    {"shape": "sphere", "radius": 0.8, "at": [-1.2, 0, 0.4],
     "material": "gold"},
    {"shape": "cylinder", "radius": 0.45, "height": 1.8,
     "at": [1.3, 0.4, 0.4], "color": "teal"},
    {"shape": "box", "size": [0.7, 0.7, 2.4], "at": [0.2, 1.4, 0.4],
     "color": "sand"}]}


# ------------------------------------------------------------------ info
def cpu_model(cpuinfo_text=None):
    if cpuinfo_text is None:
        try:
            cpuinfo_text = Path("/proc/cpuinfo").read_text(errors="replace")
        except OSError:
            cpuinfo_text = ""
    m = re.search(r"^model name\s*:\s*(.+)$", cpuinfo_text, re.M)
    if m:
        return m.group(1).strip()
    return platform.processor() or platform.machine() or "unknown"


def is_n3060(model):
    return bool(re.search(r"\bN3060\b", model or "", re.I))


def is_celeron(model):
    return bool(re.search(r"\bCeleron\b", model or "", re.I))


def is_hd400(text):
    """Intel HD Graphics 400 (Braswell Gen8, the N3060's iGPU).

    Matches GL renderer strings such as
    'Mesa Intel(R) HD Graphics 400 (BSW)' / 'Intel HD Graphics 400';
    llvmpipe / other Intel HD models (440/500/...) do not match."""
    t = text or ""
    return bool(re.search(r"HD\s*Graphics\s*400\b", t, re.I)
                or re.search(r"\bHD\s*400\b", t, re.I))


def install_spec(version_info=None):
    """Pip requirements for the wrapper's install stage, chosen by
    Python version (wave38): the core trio (numpy/moderngl/glcontext)
    PLUS Pillow -- not gated for the fork hero render, but the
    upstream Ashen child imports PIL at package import, so a
    core-only venv silently loses the speed-vs-main leg (caught by
    the wave38 fresh-venv sim: upstream child died on
    ``ModuleNotFoundError: PIL``). Pillow gets a compatible RANGE,
    not the linux-requirements Pillow==13 pin, so a pin with no
    wheel for this Python cannot sink the whole install (the old
    manual ``pip install -r linux-requirements.txt`` could fail
    that way). 3.11/3.12 get the community-tested exact core pins;
    3.14 gets the upstream pyproject pins; 3.13 gets compatible
    ranges (exact installed versions are recorded in the proof
    JSON either way). Returns [] for Python < 3.11 -- too old, do
    not waste an install; the kit still writes a send-back bundle
    saying so."""
    v = tuple((version_info or sys.version_info)[:2])
    if v < (3, 11):
        return []
    if v <= (3, 12):
        return ["numpy==1.26.4", "moderngl==5.13.0", "glcontext==3.1.0",
                "Pillow>=10.4,<12"]
    if v >= (3, 14):
        return ["numpy==2.5.4", "moderngl==5.13.0", "glcontext==3.1.0",
                "Pillow==13.0.0"]
    return ["numpy>=2.1,<3", "moderngl==5.13.0", "glcontext>=3.1,<4",
            "Pillow>=11,<14"]


def parse_display(display):
    """Parse an X DISPLAY string -> (host_or_None, display_number)
    or None if unparseable. '' / ':0' / 'unix:0' are local."""
    m = re.match(r"^(?:([^:/]+))?:(\d+)(?:\.\d+)?$", (display or "").strip())
    if not m:
        return None
    host = m.group(1)
    if host in (None, "", "unix", "localhost"):
        host = None
    return host, int(m.group(2))


def display_reachable(display=None, timeout_s=1.0):
    """Stdlib-only X display probe (wave38): True/False, or None when
    DISPLAY is unset/unparseable (caller decides). Replaces the old
    xdpyinfo-only stale-DISPLAY detection, which silently did nothing
    when xdpyinfo was not installed -- a stale DISPLAY then failed the
    GL context instead of falling back to Xvfb. Local displays are
    probed via the /tmp/.X11-unix socket, remote via TCP 6000+n."""
    import socket
    if display is None:
        display = os.environ.get("DISPLAY", "")
    parsed = parse_display(display)
    if parsed is None:
        return None
    host, num = parsed
    sock = None
    try:
        if host is None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(timeout_s)
            sock.connect(f"/tmp/.X11-unix/X{num}")
        else:
            sock = socket.create_connection((host, 6000 + num),
                                            timeout=timeout_s)
        return True
    except OSError:
        return False
    finally:
        if sock is not None:
            sock.close()


def one_command_info():
    """What the wrapper did before this process started (wave38),
    from N3060_* env vars. Direct .py runs record wrapper_used=False
    and install_method='none-direct-python' -- never invented."""
    return {
        "wrapper_used": os.environ.get("N3060_WRAPPER") == "wave38",
        "install_method": os.environ.get(
            "N3060_INSTALL_METHOD", "none-direct-python"),
        "install_log": os.environ.get("N3060_INSTALL_LOG") or None,
        "send_back_bundle": BUNDLE_NAME,
        "note": "install_method values: already-installed / "
                "already-installed-usersite / existing-venv / venv / "
                "pip-user / "
                "pip-user-break-system-packages / explicit-python / "
                "skipped-no-install / skipped-python-too-old / "
                "install-failed (see n3060_install.log in the zip)",
    }


def deps_report(out_dir=None):
    """Dependency check: import + version only in THIS process, never
    pip, never network. ``pip_attempted`` / ``network_used`` report
    what the wrapper did before launching the kit (env vars, wave38)
    so the JSON never claims offline after an install. Core =
    python>=3.11, numpy, moderngl, glcontext (moderngl's
    create_standalone_context backend -- the hero render cannot start
    without it). Pillow is checked and reported but not core: only
    ashen_core.output imports it, the hero path does not, and the kit
    writes its PNG with the stdlib. Optional tools (git/xvfb-run/
    lspci) only affect upstream extraction / headless display / GPU
    hint, and are reported, not required."""
    import importlib
    pip_attempted = os.environ.get("N3060_PIP_ATTEMPTED") == "1"
    rep = {"offline": not pip_attempted,
           "network_used": os.environ.get("N3060_NETWORK_USED") == "1",
           "pip_attempted": pip_attempted,
           "install_spec_core_only": install_spec(),
           "python": platform.python_version(),
           "python_ok": sys.version_info >= (3, 11),
           "python_executable": sys.executable, "core": {},
           "also_checked_not_core": {},
           "optional_tools": {t: shutil.which(t)
                              for t in ("git", "xvfb-run", "lspci")},
           "dev_dri_present": Path("/dev/dri").exists(),
           "display_env_set": bool(os.environ.get("DISPLAY")
                                   or os.environ.get("WAYLAND_DISPLAY"))}
    for bucket, names in (("core", ("numpy", "moderngl", "glcontext")),
                          ("also_checked_not_core", ("PIL",))):
        for name in names:
            try:
                mod = importlib.import_module(name)
                rep[bucket][name] = {"ok": True,
                                     "version": getattr(
                                         mod, "__version__", "unknown")}
            except Exception as exc:  # missing/broken: evidence
                rep[bucket][name] = {"ok": False,
                                     "error": f"{type(exc).__name__}: "
                                              f"{exc}"}
    rep["also_checked_note"] = ("PIL/Pillow not on the fork hero path "
                                "(reported, not gated) but the "
                                "upstream Ashen child imports it, so "
                                "the wrapper install stage includes "
                                "it (compatible range, wave38)")
    # Common false-missing: installed in user-site but hidden by
    # PYTHONNOUSERSITE=1 (seen on the dev VM). Hint, do not mutate env.
    if not all(v["ok"] for v in rep["core"].values()):
        try:
            import site
            user_site = site.getusersitepackages()
        except Exception:
            user_site = None
        if user_site and Path(user_site).is_dir() and any(
                (Path(user_site) / n).exists()
                for n in ("numpy", "moderngl", "glcontext")):
            rep["user_site_hint"] = (
                f"deps may exist in user-site {user_site} but are not "
                "importable (PYTHONNOUSERSITE set?); retry with "
                f"PYTHONPATH={user_site} or unset PYTHONNOUSERSITE")
    if out_dir is not None:
        try:
            rep["out_dir_free_mib"] = round(
                shutil.disk_usage(out_dir).free / 1048576, 1)
        except OSError as exc:
            rep["out_dir_free_mib"] = None
            rep["out_dir_error"] = str(exc)
    rep["core_ok"] = bool(rep["python_ok"]
                          and all(v["ok"] for v in rep["core"].values()))
    if not rep["core_ok"]:
        rep["install_hint"] = (
            "rerun the ONE command (it auto-installs core deps into "
            ".venv-n3060, needs network only for that stage): bash "
            "contrib/ashen_easy/run_n3060_kit.sh"
            if rep["python_ok"] else
            "Python >= 3.11 required; install a newer python3, then "
            "rerun: bash contrib/ashen_easy/run_n3060_kit.sh")
    return rep


def _tree_hash(files):
    """Aggregate SHA-256 over (relative path, per-file SHA-256) pairs,
    sorted by path. Returns (hexdigest, n_files, total_bytes); an
    unreadable file is hashed as its path + error marker so the
    aggregate still changes rather than silently skipping it."""
    agg = hashlib.sha256()
    total = 0
    for rel, path in sorted(files):
        try:
            data_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            total += path.stat().st_size
        except OSError as exc:
            data_hash = f"UNREADABLE:{type(exc).__name__}"
        agg.update(f"{rel}\0{data_hash}\n".encode())
    return agg.hexdigest(), len(files), total


def provenance(repo_root):
    """Proof-grade provenance: kit file hash + repo HEAD + aggregate
    hashes of the exact fork code that renders + git dirty-state
    (best effort, short timeouts, no network).

    The fork lives largely in untracked working-tree files, so HEAD
    alone cannot pin it (wave36 audit gap 1). The trees hashed are
    the importable surface: ``contrib/ashen_easy`` top-level .py/.so
    (subdirs are proof/tests/rust sources, not imported by the hero
    path) and the whole ``Ashen Core/src/ashen_core`` tree (shaders
    and assets included -- the renderer loads them)."""
    repo_root = Path(repo_root)
    out = {"kit_file": Path(__file__).name,
           "kit_sha256": hashlib.sha256(
               Path(__file__).read_bytes()).hexdigest(),
           "tree_hash_method": "sha256 over sorted "
                               "'<relpath>\\0<file sha256>\\n' lines"}
    easy = repo_root / "contrib" / "ashen_easy"
    trees = {
        "ashen_easy_top_level_py_so": [
            (f"contrib/ashen_easy/{p.name}", p)
            for p in easy.iterdir()
            if p.is_file() and p.suffix in (".py", ".so")]
        if easy.is_dir() else [],
        "ashen_core_tree": [
            (str(p.relative_to(repo_root)), p)
            for p in (repo_root / "Ashen Core" / "src"
                      / "ashen_core").rglob("*")
            if p.is_file() and "__pycache__" not in p.parts]
        if (repo_root / "Ashen Core" / "src"
                / "ashen_core").is_dir() else [],
    }
    out["source_trees"] = {}
    for name, files in trees.items():
        digest, n, total = _tree_hash(files)
        out["source_trees"][name] = {"sha256": digest, "n_files": n,
                                     "total_bytes": total}
    if shutil.which("git") and (repo_root / ".git").exists():
        try:
            out["repo_head"] = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repo_root,
                capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            out["repo_head"] = None
        try:
            porcelain = subprocess.run(
                ["git", "status", "--porcelain"], cwd=repo_root,
                capture_output=True, text=True, timeout=30).stdout
            lines = [ln for ln in porcelain.splitlines() if ln.strip()]
            out["git_dirty"] = {
                "n_changed_or_untracked": len(lines),
                "porcelain_sha256": hashlib.sha256(
                    porcelain.encode()).hexdigest(),
                "note": "paths/status only, no file contents; the "
                        "source_trees hashes above pin the code"}
        except (OSError, subprocess.TimeoutExpired):
            out["git_dirty"] = None
    return out


def gpu_info():
    """Best-effort GPU identity with zero dependencies: DRM sysfs
    vendor/device ids, plus lspci text only if already installed.
    The authoritative string is the GL device the child reports."""
    cards = []
    try:
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
            if "-" in card.name:      # connector entries, not cards
                continue
            dev = card / "device"
            entry = {"card": card.name}
            for key in ("vendor", "device"):
                try:
                    entry[key] = (dev / key).read_text().strip()
                except OSError:
                    pass
            if len(entry) > 1:
                cards.append(entry)
    except OSError:
        pass
    lspci_vga = None
    if shutil.which("lspci"):
        try:
            out = subprocess.run(["lspci"], capture_output=True,
                                 text=True, timeout=5).stdout
            lspci_vga = [ln.strip() for ln in out.splitlines()
                         if re.search(r"VGA|3D controller|Display",
                                      ln)] or None
        except (OSError, subprocess.TimeoutExpired):
            lspci_vga = None
    hint = " ".join(lspci_vga or [])
    return {"drm_cards": cards, "lspci_display": lspci_vga,
            "intel_vendor_present": any(
                c.get("vendor", "").lower() == "0x8086" for c in cards),
            "hd400_hint_from_lspci": is_hd400(hint) if hint else None,
            "hd400_note": "authoritative HD400 check is the GL "
                          "renderer string (gl_is_hd400); DRM ids + "
                          "lspci are hints only"}


def meminfo():
    out = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            if k in ("MemTotal", "MemAvailable", "SwapTotal",
                     "SwapFree"):
                out[k] = round(int(v.split()[0]) / 1024.0, 1)  # MiB
    except (OSError, ValueError, IndexError):
        pass
    return out


def cpu_freq_info():
    """Best-effort cpufreq context (governor / current / max, cpu0)
    so a throttled or powersave-governor run is visible in evidence
    rather than silently slow. Absent sysfs entries -> empty dict."""
    base = Path("/sys/devices/system/cpu/cpu0/cpufreq")
    out = {}
    for key, fname in (("governor", "scaling_governor"),
                       ("cur_khz", "scaling_cur_freq"),
                       ("max_khz", "cpuinfo_max_freq"),
                       ("min_khz", "cpuinfo_min_freq")):
        try:
            raw = (base / fname).read_text().strip()
            out[key] = int(raw) if raw.isdigit() else raw
        except OSError:
            pass
    return out


def current_rss_mib(pid=None):
    """Current (not peak) RSS from /proc/<pid>/status VmRSS, MiB;
    None when unreadable. Peak RSS stays ru_maxrss in the child."""
    try:
        for line in Path(f"/proc/{pid or 'self'}/status") \
                .read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 2)
    except (OSError, ValueError, IndexError):
        pass
    return None


def peak_rss_mib():
    """This process's peak RSS (ru_maxrss; KiB on Linux, bytes macOS)."""
    import resource
    div = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                 / div, 2)


def xvfb_footprint():
    """RSS of running Xvfb servers (best effort /proc scan). The
    wrapper's xvfb-run Xvfb is part of the real 4GB footprint but
    invisible to the render child's ru_maxrss (gap 6). It is the
    kit's sibling (both children of xvfb-run), so ``likely_ours``
    marks PPid == the kit's parent pid; unrelated Xvfb servers
    (other sessions on a shared box) are recorded but excluded
    from the combined footprint."""
    servers = []
    try:
        pids = [p for p in Path("/proc").iterdir() if p.name.isdigit()]
    except OSError:
        return servers
    for proc in pids:
        try:
            if (proc / "comm").read_text().strip() != "Xvfb":
                continue
            ppid = None
            for line in (proc / "status").read_text().splitlines():
                if line.startswith("PPid:"):
                    ppid = int(line.split()[1])
        except (OSError, ValueError, IndexError):
            continue
        servers.append({"pid": int(proc.name), "ppid": ppid,
                        "likely_ours": ppid == os.getppid(),
                        "rss_mib": current_rss_mib(proc.name)})
    return servers


def os_info():
    info = {"system": platform.system(), "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version()}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                info["distro"] = line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return info


def system_info():
    model = cpu_model()
    mem = meminfo()
    total = mem.get("MemTotal")
    return {
        "cpu_model": model,
        "is_n3060": is_n3060(model),
        "cpu_is_celeron": is_celeron(model),
        "gpu": gpu_info(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_mib": total,
        "ram_available_mib_at_start": mem.get("MemAvailable"),
        "swap_total_mib": mem.get("SwapTotal"),
        "swap_used_mib_at_start": (
            round(mem["SwapTotal"] - mem["SwapFree"], 1)
            if "SwapTotal" in mem and "SwapFree" in mem else None),
        "cpu_freq_at_start": cpu_freq_info(),
        "ram_approx_4gb": bool(total and 3000 <= total <= 4600),
        "load_average_at_start": [round(x, 2) for x in os.getloadavg()]
        if hasattr(os, "getloadavg") else None,
        "os": os_info(),
        "display_env_set": bool(os.environ.get("DISPLAY")
                                or os.environ.get("WAYLAND_DISPLAY")),
    }


def system_at_end(fork_peak_rss_mib=None):
    """Post-run context: memory/swap/load/freq after the children,
    plus the kit parent's own footprint (and any Xvfb server), which
    the render child's peak RSS does not include (gaps 6/7). The
    combined figure is parent peak + worst fork child peak + Xvfb
    current RSS -- an upper-bound style sum of peaks that did not
    necessarily coincide, reported for the adjudicator; the
    predeclared 1536 MiB budget still gates the child peak alone."""
    mem = meminfo()
    parent_peak = peak_rss_mib()
    xvfb = xvfb_footprint()
    xvfb_rss = sum(s["rss_mib"] or 0 for s in xvfb
                   if s.get("likely_ours"))
    combined = None
    if fork_peak_rss_mib is not None:
        combined = round(parent_peak + fork_peak_rss_mib + xvfb_rss, 2)
    return {
        "ram_available_mib_at_end": mem.get("MemAvailable"),
        "swap_used_mib_at_end": (
            round(mem["SwapTotal"] - mem["SwapFree"], 1)
            if "SwapTotal" in mem and "SwapFree" in mem else None),
        "load_average_at_end": [round(x, 2) for x in os.getloadavg()]
        if hasattr(os, "getloadavg") else None,
        "cpu_freq_at_end": cpu_freq_info(),
        "kit_parent_peak_rss_mib": parent_peak,
        "kit_parent_current_rss_mib": current_rss_mib(),
        "xvfb_servers": xvfb,
        "combined_peak_footprint_mib_upper_bound": combined,
        "combined_note": "parent peak + worst fork child peak + "
                         "likely-ours Xvfb current RSS (unrelated "
                         "Xvfb servers recorded in xvfb_servers but "
                         "excluded); peaks may not coincide. "
                         "Budget gate remains child peak <= 1536 MiB",
    }


# ------------------------------------------------------------------ png
def write_png(path, rgb, width, height):
    """Minimal stdlib PNG writer (rgb = bytes, row-major, 3 bytes/px)."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    stride = width * 3
    raw = b"".join(b"\x00" + rgb[y * stride:(y + 1) * stride]
                   for y in range(height))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height,
                                        8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    Path(path).write_bytes(png)
    return len(png)


# ------------------------------------------------------------------ child
def _fork_scene(shift):
    import copy
    from ashen_easy import make_scene
    spec = copy.deepcopy(SPEC)
    spec["items"][1]["at"][0] += shift
    return make_scene(spec)


def _upstream_scene(shift):
    import math
    from ashen_upstream import (Camera, Material, Scene, Sun, box,
                                cylinder, lathe)
    scene = Scene(sun=Sun((-1.0, 0.25, 0.28), 1.9, (1, 0.62, 0.38)),
                  ambient=0.3, fog=0.012, horizon=(0.95, 0.62, 0.42),
                  zenith=(0.18, 0.22, 0.42))
    scene.add(box(24, 24, 0.2), Material("#8a9a8b", roughness=0.9),
              (0, 0, -0.2), casts_shadow=False)
    scene.add(box(3, 3, 0.4), Material("#bc552c", roughness=0.9),
              (0, 0, 0.2))
    profile = [(max(0.8 * math.sin(a), 0.02), 0.8 - 0.8 * math.cos(a))
               for a in [i * math.pi / 24 for i in range(25)]]
    scene.add(lathe(profile, 48),
              Material("#efb049", roughness=0.25, metallic=1.0),
              (-1.2 + shift, 0, 0.4))
    scene.add(cylinder(0.45, 1.8, 48), Material("#448380", roughness=0.9),
              (1.3, 0.4, 0.4))
    scene.add(box(0.7, 0.7, 2.4), Material("#d9c29a", roughness=0.9),
              (0.2, 1.4, 1.6))
    return scene, Camera.look_at((6.4, -6.4, 4.2), (0, 0, 0.7), 40)


def child(mode, width, height, frames, raw_path):
    """One fresh process: warmup + timed frames, sphere shifted per
    frame so no frame-cache hit; reports own peak RSS plus the
    startup phases (gap 4): import time, idle RSS after imports
    (before any renderer/GL context exists), renderer-creation
    time, RSS after creation, and first-frame (warmup scene build +
    render) time. Whatever phases completed are reported even when
    a later phase fails."""
    t0 = time.perf_counter()
    out = {"mode": mode}
    try:
        import numpy
        out["numpy"] = numpy.__version__
        if mode == "fork":
            from ashen_core import Renderer
            build = _fork_scene
        else:
            from ashen_upstream import Renderer
            build = _upstream_scene
        out["import_s"] = round(time.perf_counter() - t0, 3)
        out["idle_rss_mib_after_imports"] = current_rss_mib()
        t_create = time.perf_counter()
        renderer = Renderer(width, height, 1024, samples=2)
        out["renderer_create_s"] = round(
            time.perf_counter() - t_create, 3)
        out["rss_mib_after_renderer_create"] = current_rss_mib()
        t_warm = time.perf_counter()
        image = renderer.render(*build(0.0))  # warmup / first frame
        out["first_frame_warmup_s"] = round(
            time.perf_counter() - t_warm, 3)
        out["startup_to_first_frame_s"] = round(
            time.perf_counter() - t0, 3)
        device = getattr(renderer, "device", "unknown")
        if isinstance(device, dict):   # moderngl info dict
            out["gl_info"] = {k: str(v) for k, v in device.items()}
            device = device.get("GL_RENDERER", "unknown")
        out["gl_device"] = str(device)
        samples = []
        for i in range(frames):
            scene, cam = build(0.1 * (i + 1))
            start = time.perf_counter()
            image = renderer.render(scene, cam)
            samples.append((time.perf_counter() - start) * 1000.0)
        renderer.close()
        out["frame_ms"] = [round(s, 2) for s in samples]
        out["shape"] = list(image.shape)
        flat = image.reshape(-1, 3)
        out["mean_rgb"] = [round(float(v), 2) for v in flat.mean(axis=0)]
        out["std_rgb"] = [round(float(v), 2) for v in flat.std(axis=0)]
        out["sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
        if raw_path:
            Path(raw_path).write_bytes(image.tobytes())
        out["ok"] = True
    except Exception as exc:  # reported, never hidden
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["wall_s"] = round(time.perf_counter() - t0, 3)
    out["peak_rss_mib"] = peak_rss_mib()
    print("KIT_CHILD " + json.dumps(out))
    return 0 if out["ok"] else 1


# ------------------------------------------------------------------ parent
def extract_upstream(repo_root, upstream_src, timeout_s=120):
    """Return (pkg_parent_dir, how) or (None, reason). ``timeout_s``
    bounds the git-archive leg so extraction cannot eat past the
    kit's overall deadline (gap 7); the caller passes the remaining
    overall budget, capped at the usual 120 s."""
    import tarfile
    import tempfile
    from io import BytesIO
    tmp = Path(tempfile.mkdtemp(prefix="n3060-kit-upstream-"))
    pkg_root = tmp / "pkg"
    pkg_root.mkdir()
    if upstream_src:
        src = Path(upstream_src)
        if not (src / "renderer.py").is_file():
            return None, f"--upstream-src {src} has no renderer.py"
        shutil.copytree(src, pkg_root / "ashen_upstream",
                        ignore=shutil.ignore_patterns("__pycache__"))
        how = f"copied from --upstream-src {src}"
    elif (repo_root / ".git").exists() and shutil.which("git"):
        try:
            proc = subprocess.run(
                ["git", "archive", "HEAD", "Ashen Core/src/ashen_core"],
                cwd=repo_root, capture_output=True,
                timeout=max(1, timeout_s))
        except subprocess.TimeoutExpired:
            return None, (f"git archive HEAD timed out after "
                          f"{max(1, timeout_s)}s")
        if proc.returncode != 0:
            return None, ("git archive HEAD failed: "
                          + proc.stderr.decode(errors="replace")[:300])
        with tarfile.open(fileobj=BytesIO(proc.stdout)) as tar:
            try:
                tar.extractall(tmp, filter="data")
            except TypeError:      # very old Python without PEP 706
                tar.extractall(tmp)
        (tmp / "Ashen Core/src/ashen_core").rename(
            pkg_root / "ashen_upstream")
        try:
            head = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                  cwd=repo_root, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            head = "unknown"
        how = f"git archive HEAD ({head}) = upstream Ashen main"
    else:
        return None, ("no .git checkout and no --upstream-src given; "
                      "speed-vs-Ashen leg skipped, not estimated")
    renderer = pkg_root / "ashen_upstream/renderer.py"
    renderer.write_text(renderer.read_text().replace(
        'files("ashen_core")', 'files("ashen_upstream")'))
    return pkg_root, how


def run_child(mode, repo_root, upstream_pkg, width, height, frames,
              raw_path=None, timeout_s=900):
    env = dict(os.environ)
    paths = [str(repo_root / "contrib"), str(repo_root / "Ashen Core/src")]
    if upstream_pkg:
        paths.append(str(upstream_pkg))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("LP_NUM_THREADS", "2")   # llvmpipe / 2-core friendly
    env.setdefault("OMP_NUM_THREADS", "2")
    cmd = [sys.executable, str(Path(__file__).resolve()),
           "--child", mode, "--width", str(width), "--height", str(height),
           "--frames", str(frames)]
    if raw_path:
        cmd += ["--raw", str(raw_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              env=env, cwd=repo_root, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        # A hung render on the real machine must still produce a JSON.
        return {"mode": mode, "ok": False,
                "error": f"child timed out after {timeout_s}s "
                         "(killed; no frame completed in time)"}
    for line in proc.stdout.splitlines():
        if line.startswith("KIT_CHILD "):
            return json.loads(line[len("KIT_CHILD "):])
    return {"mode": mode, "ok": False,
            "error": (f"child exit {proc.returncode}: "
                      + (proc.stderr or proc.stdout)[-500:])}


def summarise(runs):
    ok = [r for r in runs if r.get("ok")]
    if not ok:
        return {"ok": False, "all_runs_ok": False,
                "n_runs": len(runs), "n_ok": 0, "runs": runs}
    ms = [m for r in ok for m in r["frame_ms"]]
    median = statistics.median(ms)

    def agg(key, fn):
        vals = [r[key] for r in ok if isinstance(r.get(key),
                                                  (int, float))]
        return round(fn(vals), 3) if vals else None

    # GL identity and non-blank must hold in EVERY ok round, not just
    # the first (gap 5): one HD 400 round + one llvmpipe round is not
    # an HD 400 result, and one blank round is not non-blank proof.
    devices = [str(r.get("gl_device")) for r in ok]
    return {
        "ok": True, "all_runs_ok": len(ok) == len(runs),
        "n_runs": len(runs), "n_ok": len(ok), "runs": runs,
        "gl_devices": sorted(set(devices)),
        "gl_device_agreement_all_rounds": len(set(devices)) == 1,
        "median_frame_ms": round(median, 2),
        "min_frame_ms": round(min(ms), 2),
        "max_frame_ms": round(max(ms), 2),
        "render_fps_at_median": round(1000.0 / median, 3),
        "peak_rss_mib_max": max(r["peak_rss_mib"] for r in ok),
        "idle_rss_mib_max": agg("idle_rss_mib_after_imports", max),
        "rss_after_renderer_create_mib_max": agg(
            "rss_mib_after_renderer_create", max),
        "import_s_median": agg("import_s", statistics.median),
        "renderer_create_s_median": agg("renderer_create_s",
                                        statistics.median),
        "first_frame_warmup_s_median": agg("first_frame_warmup_s",
                                           statistics.median),
        "startup_to_first_frame_s_median": agg(
            "startup_to_first_frame_s", statistics.median),
        "gl_device": ok[0].get("gl_device"),
        "gl_is_hd400": all(is_hd400(r.get("gl_device")) for r in ok),
        "gl_is_hd400_any_round": any(is_hd400(r.get("gl_device"))
                                     for r in ok),
        "gl_is_software": any(re.search(
            r"llvmpipe|softpipe|swiftshader",
            r.get("gl_device") or "", re.I) for r in ok),
        "gl_is_software_all_rounds": all(re.search(
            r"llvmpipe|softpipe|swiftshader",
            r.get("gl_device") or "", re.I) for r in ok),
        "non_blank": all(bool(r.get("std_rgb")
                              and max(r["std_rgb"]) > 1.0) for r in ok),
        "non_blank_any_round": any(bool(r.get("std_rgb")
                                        and max(r["std_rgb"]) > 1.0)
                                   for r in ok),
    }


def proof_grade(width, height, frames, rounds, quick):
    """Only the predeclared shape counts as proof: 1280x720 hero,
    >=5 timed frames, >=2 children/side, not --quick. A smaller or
    shorter run (even on a real N3060) can never become a candidate."""
    return bool(not quick and width >= 1280 and height >= 720
                and frames >= 5 and rounds >= 2)


def verdict(system, fork, upstream, is_proof_grade=True,
            hero_png_ok=None):
    """Rows stay NO unless this is a real N3060 meeting the budget in a
    proof-grade run; even then only a candidate pending adjudication.

    Candidate gates beyond the render budget (wave37): the hardware
    shape the rows are defined on -- Celeron + approx-4GB RAM, not
    merely an N3060 string on a big-RAM box (gap 2) -- and the hero
    PNG actually written, since it is required send-back evidence
    (gap 3). ``hero_png_ok=None`` means the caller did not supply
    PNG state (legacy/unit callers): recorded as null in checks and
    not gated; main() always passes an explicit bool. Missing
    cpu_is_celeron / ram_approx_4gb keys are derived from the CPU
    model / RAM total when present, never assumed true."""
    celeron = system.get("cpu_is_celeron")
    if celeron is None:
        celeron = is_celeron(system.get("cpu_model"))
    ram_4gb = system.get("ram_approx_4gb")
    if ram_4gb is None:
        total = system.get("ram_total_mib")
        ram_4gb = bool(total and 3000 <= total <= 4600)
    checks = {
        "fork_render_ok": bool(fork.get("ok")),
        "fork_all_rounds_ok": bool(fork.get("all_runs_ok", True)),
        "rss_within_1536_mib": bool(fork.get("ok") and
            fork["peak_rss_mib_max"] <= BUDGET["rss_mib_max"]),
        "hero_frame_within_30s": bool(fork.get("ok") and
            fork["median_frame_ms"] <= BUDGET["hero_frame_s_max"] * 1000),
        "frame_non_blank": bool(fork.get("non_blank")),
        "is_real_n3060": bool(system["is_n3060"]),
        "cpu_is_celeron": bool(celeron),
        "ram_approx_4gb": bool(ram_4gb),
        "hardware_shape_n3060_4gb": bool(system["is_n3060"]
                                         and celeron and ram_4gb),
        "hero_png_written": (None if hero_png_ok is None
                             else bool(hero_png_ok)),
        "proof_grade_shape": bool(is_proof_grade),
        # Reported for the adjudicator, not a gate: llvmpipe fallback
        # on a real N3060 still proves the CPU/RAM budget, but the
        # HD 400 itself was then not exercised -- see reason text.
        "gl_is_hd400": bool(fork.get("gl_is_hd400")),
        "gl_is_software": bool(fork.get("gl_is_software")),
    }
    budget_met = all(checks[k] for k in
                     ("fork_render_ok", "fork_all_rounds_ok",
                      "rss_within_1536_mib", "hero_frame_within_30s",
                      "frame_non_blank"))
    if not system["is_n3060"]:
        row, reason = "NO", ("not run on a Celeron N3060 "
                             f"(CPU: {system['cpu_model']}); numbers are "
                             "local/other-machine only and do not "
                             "transfer to N3060 hardware")
    elif not is_proof_grade:
        row, reason = "NO", ("real N3060 but not a proof-grade run "
                             "(need 1280x720, >=5 frames, >=2 rounds, "
                             "not --quick); rerun the plain one command")
    elif not checks["hardware_shape_n3060_4gb"]:
        row, reason = "NO", ("N3060 string present but hardware shape "
                             "is not Celeron N3060/approx-4GB "
                             f"(celeron={checks['cpu_is_celeron']}, "
                             f"ram_approx_4gb={checks['ram_approx_4gb']}, "
                             f"ram_total_mib="
                             f"{system.get('ram_total_mib')}); the rows "
                             "are defined on the 4GB machine")
    elif not budget_met:
        row, reason = "NO", "real N3060 but predeclared budget not met"
    elif hero_png_ok is False:
        row, reason = "NO", ("real N3060 and budget met but the hero "
                             "PNG was not written (raw frame missing "
                             "or size mismatch); it is required "
                             "send-back evidence -- rerun the kit")
    else:
        row, reason = ("CANDIDATE_PASS_PENDING_ADJUDICATION",
                       "real N3060, budget met; adjudicator flips the row")
        if checks["gl_is_software"]:
            reason += ("; NOTE GL was software rendering, HD 400 not "
                       "exercised -- adjudicator decides if that counts")
        elif not checks["gl_is_hd400"]:
            reason += (f"; NOTE GL device is not HD 400 "
                       f"({fork.get('gl_device')})")
    speed = None
    if fork.get("ok") and upstream and upstream.get("ok"):
        speed = round(upstream["median_frame_ms"]
                      / fork["median_frame_ms"], 3)
    kit_result = ("NOT_N3060" if not system["is_n3060"] else
                  "PASS" if row.startswith("CANDIDATE") else "FAIL")
    return {"kit_result": kit_result,
            "breadth_n3060": row, "A20-4": row, "reason": reason,
            "budget_predeclared": BUDGET, "checks": checks,
            "budget_met_on_this_machine": budget_met,
            "speed_vs_ashen_main_median_x": speed,
            "speed_ge_main": (speed >= 1.0) if speed is not None else None}


def _bundle_selftest():
    """Bundle a fake failed run in a temp dir; the zip must carry
    JSON+summary+log+checksums and never itself (wave38)."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        (out / "n3060_proof.json").write_text('{"label": "NOT_N3060"}\n')
        (out / "n3060_summary.txt").write_text("FAIL example\n")
        (out / "n3060_install.log").write_text("pip log\n")
        (out / "_fork_hero.rgb").write_bytes(b"\x00" * 12)
        zip_path, members = bundle_report(out)
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            sums = zf.read("SHA256SUMS.txt").decode()
        return (zip_path.name == BUNDLE_NAME
                and "n3060_proof.json" in names
                and "n3060_install.log" in names
                and "SEND_THIS_FIRST.txt" in names
                and BUNDLE_NAME not in names
                and "_fork_hero.rgb" not in names
                and "n3060_proof.json" in sums
                and set(members) == set(names))


def self_test():
    """Stdlib-only logic check (no numpy/moderngl, no render): CPU/GPU
    detection strings + verdict gates on synthetic inputs. Synthetic
    N3060 cases test the logic only -- they are not hardware proof."""
    fork_ok = {"ok": True, "all_runs_ok": True, "peak_rss_mib_max": 400,
               "median_frame_ms": 5000, "non_blank": True,
               "gl_device": "Mesa Intel(R) HD Graphics 400 (BSW)",
               "gl_is_hd400": True, "gl_is_software": False}
    sys_n3060 = {"cpu_model": "Intel(R) Celeron(R) CPU N3060 @ 1.60GHz",
                 "is_n3060": True, "cpu_is_celeron": True,
                 "ram_approx_4gb": True}
    sys_other = dict(sys_n3060, cpu_model="AMD EPYC 9D25",
                     is_n3060=False, cpu_is_celeron=False,
                     ram_approx_4gb=False)
    cases = [
        ("n3060 model", is_n3060(sys_n3060["cpu_model"])),
        ("celeron", is_celeron(sys_n3060["cpu_model"])),
        ("epyc not n3060", not is_n3060("AMD EPYC 9D25")),
        ("n30600 not n3060", not is_n3060("CPU N30600")),
        ("hd400 mesa", is_hd400("Mesa Intel(R) HD Graphics 400 (BSW)")),
        ("hd400 short", is_hd400("Intel HD 400")),
        ("hd440 not hd400", not is_hd400("Intel HD Graphics 440")),
        ("llvmpipe not hd400", not is_hd400("llvmpipe (LLVM 20.1.2)")),
        ("proof shape ok", proof_grade(1280, 720, 5, 2, False)),
        ("quick not proof", not proof_grade(640, 360, 3, 1, True)),
        ("small not proof", not proof_grade(640, 360, 5, 2, False)),
        ("few frames not proof", not proof_grade(1280, 720, 3, 2, False)),
        ("other cpu -> NO",
         verdict(sys_other, fork_ok, None)["A20-4"] == "NO"),
        ("n3060 quick -> NO",
         verdict(sys_n3060, fork_ok, None,
                 is_proof_grade=False)["A20-4"] == "NO"),
        ("n3060 proof -> candidate only",
         verdict(sys_n3060, fork_ok, None)["A20-4"]
         == "CANDIDATE_PASS_PENDING_ADJUDICATION"),
        ("n3060 over rss -> NO",
         verdict(sys_n3060, dict(fork_ok, peak_rss_mib_max=2000),
                 None)["A20-4"] == "NO"),
        ("other cpu kit_result NOT_N3060",
         verdict(sys_other, fork_ok, None)["kit_result"] == "NOT_N3060"),
        ("n3060 candidate kit_result PASS",
         verdict(sys_n3060, fork_ok, None)["kit_result"] == "PASS"),
        ("n3060 over rss kit_result FAIL",
         verdict(sys_n3060, dict(fork_ok, peak_rss_mib_max=2000),
                 None)["kit_result"] == "FAIL"),
        ("partial rounds not budget",
         not verdict(sys_n3060, dict(fork_ok, all_runs_ok=False),
                     None)["budget_met_on_this_machine"]),
        ("n3060 16gb not candidate (gap2)",
         verdict(dict(sys_n3060, ram_approx_4gb=False,
                      ram_total_mib=16000), fork_ok, None,
                 hero_png_ok=True)["A20-4"] == "NO"),
        ("n3060 non-celeron string not candidate (gap2)",
         verdict(dict(sys_n3060, cpu_is_celeron=False), fork_ok, None,
                 hero_png_ok=True)["A20-4"] == "NO"),
        ("n3060 png missing not candidate (gap3)",
         verdict(sys_n3060, fork_ok, None,
                 hero_png_ok=False)["A20-4"] == "NO"),
        ("n3060 png written candidate (gap3)",
         verdict(sys_n3060, fork_ok, None, hero_png_ok=True)["A20-4"]
         == "CANDIDATE_PASS_PENDING_ADJUDICATION"),
        ("summarise gl disagreement not hd400 (gap5)",
         summarise([
             {"ok": True, "frame_ms": [1.0], "peak_rss_mib": 1,
              "gl_device": "Mesa Intel(R) HD Graphics 400 (BSW)",
              "std_rgb": [9, 9, 9]},
             {"ok": True, "frame_ms": [1.0], "peak_rss_mib": 1,
              "gl_device": "llvmpipe (LLVM 20.1.2)",
              "std_rgb": [9, 9, 9]}])["gl_is_hd400"] is False),
        ("summarise one blank round not non-blank (gap5)",
         summarise([
             {"ok": True, "frame_ms": [1.0], "peak_rss_mib": 1,
              "gl_device": "x", "std_rgb": [9, 9, 9]},
             {"ok": True, "frame_ms": [1.0], "peak_rss_mib": 1,
              "gl_device": "x", "std_rgb": [0, 0, 0]}]
         )["non_blank"] is False),
        ("summarise idle/startup aggregates (gap4)",
         summarise([
             {"ok": True, "frame_ms": [1.0], "peak_rss_mib": 10,
              "gl_device": "x", "std_rgb": [9, 9, 9],
              "idle_rss_mib_after_imports": 40.0, "import_s": 0.5,
              "startup_to_first_frame_s": 2.0},
             {"ok": True, "frame_ms": [1.0], "peak_rss_mib": 10,
              "gl_device": "x", "std_rgb": [9, 9, 9],
              "idle_rss_mib_after_imports": 44.0, "import_s": 0.7,
              "startup_to_first_frame_s": 3.0}]
         )["idle_rss_mib_max"] == 44.0),
        ("tree hash pins content (gap1)",
         _tree_hash([("a.py", Path(__file__))])[1] == 1
         and len(_tree_hash([("a.py", Path(__file__))])[0]) == 64),
        ("deps glcontext core, pillow reported (gap7)",
         "glcontext" in deps_report()["core"]
         and "PIL" in deps_report()["also_checked_not_core"]),
        ("deps offline shape",
         deps_report()["offline"] and not deps_report()["network_used"]
         and not deps_report()["pip_attempted"]),
        ("summarise partial flagged",
         summarise([{"ok": True, "frame_ms": [1.0],
                     "peak_rss_mib": 1, "gl_device": "x",
                     "std_rgb": [9, 9, 9]},
                    {"ok": False}])["all_runs_ok"] is False),
        ("cpuinfo parse", cpu_model(
            "model name\t: Intel(R) Celeron(R) CPU N3060 @ 1.60GHz\n")
            .endswith("1.60GHz")),
        ("install spec 3.12 core pins + pillow range (wave38)",
         install_spec((3, 12)) == ["numpy==1.26.4",
                                   "moderngl==5.13.0",
                                   "glcontext==3.1.0",
                                   "Pillow>=10.4,<12"]),
        ("install spec 3.14 upstream pins (wave38)",
         install_spec((3, 14))[0] == "numpy==2.5.4"),
        ("install spec old python empty (wave38)",
         install_spec((3, 10)) == []),
        ("install spec pillow for upstream leg (wave38)",
         all(any(s.startswith("Pillow") for s in install_spec(v))
             for v in ((3, 11), (3, 12), (3, 13), (3, 14)))),
        ("display parse local/remote/bad (wave38)",
         parse_display(":0") == (None, 0)
         and parse_display("host.example:10.0") == ("host.example", 10)
         and parse_display("") is None
         and parse_display("garbage") is None),
        ("display probe bogus local is False (wave38)",
         display_reachable(":987") is False),
        ("display probe unset is None (wave38)",
         display_reachable("") is None),
        ("send-back bundle contents (wave38)", _bundle_selftest()),
        ("one-command info shape (wave38)",
         one_command_info()["send_back_bundle"] == BUNDLE_NAME),
    ]
    failed = [name for name, ok in cases if not ok]
    for name, ok in cases:
        print(f"[n3060-kit self-test] {'PASS' if ok else 'FAIL'} {name}")
    here = system_info()
    print(f"[n3060-kit self-test] this machine: {here['cpu_model']} "
          f"is_n3060={here['is_n3060']} "
          f"label={'REAL_N3060' if here['is_n3060'] else 'NOT_N3060'}")
    print(f"[n3060-kit self-test] {len(cases) - len(failed)}/"
          f"{len(cases)} passed")
    return 1 if failed else 0


def bundle_report(out_dir, extra_files=()):
    """Pack the ONE send-back file ``n3060_report.zip`` (wave38):
    proof JSON + summary + hero PNG(s) + install/run logs (whatever
    of those exist -- a failed run's zip is still evidence) +
    SEND_THIS_FIRST.txt + SHA256SUMS.txt over the payload. Stdlib
    only, so the wrapper can rebuild it after a kit crash with any
    python3. Returns (zip_path, [member names]). The zip never
    contains itself, the raw .rgb scratch, or tmp files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {}
    for name in ("n3060_proof.json", "n3060_summary.txt",
                 "n3060_install.log", "n3060_run.log"):
        p = out_dir / name
        if p.is_file():
            payload[name] = p
    for p in sorted(out_dir.glob("n3060_hero_*.png")):
        payload[p.name] = p
    for extra in extra_files or ():
        p = Path(extra)
        if p.is_file() and p.name != BUNDLE_NAME:
            payload.setdefault(p.name, p)
    send_this = (
        "EmberEngine N3060 proof kit -- send-back bundle\n"
        "================================================\n"
        "Send ONLY the n3060_report.zip file this text came in.\n"
        "It contains everything needed to adjudicate the\n"
        "breadth-n3060 / A20-4 rows, even if the run FAILED:\n\n"
        + "".join(f"  {name}\n" for name in sorted(payload))
        + "  SEND_THIS_FIRST.txt (this file)\n"
          "  SHA256SUMS.txt (checksums of the files above)\n\n"
          "Rows stay NO unless this ran on a real Celeron\n"
          "N3060/4GB/HD400 and the adjudicator flips them from\n"
          "n3060_proof.json + the hero PNG. The kit never flips\n"
          "a row itself.\n")
    sums = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {name}\n"
        for name, p in sorted(payload.items()))
    zip_path = out_dir / BUNDLE_NAME
    tmp = out_dir / ("." + BUNDLE_NAME + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, p in sorted(payload.items()):
            zf.write(p, name)
        zf.writestr("SEND_THIS_FIRST.txt", send_this)
        zf.writestr("SHA256SUMS.txt", sums)
    os.replace(tmp, zip_path)
    members = sorted(payload) + ["SEND_THIS_FIRST.txt", "SHA256SUMS.txt"]
    return zip_path, members


def _print_send_back(zip_path):
    size = zip_path.stat().st_size
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    print("=" * 64)
    print("[n3060-kit] SEND THIS ONE FILE BACK:")
    print(f"[n3060-kit]   {zip_path.resolve()}")
    print(f"[n3060-kit]   ({size} bytes, sha256 {digest})")
    if os.environ.get("N3060_WRAPPER") == "wave38":
        print("[n3060-kit]   (wrapper repacks this zip at [4/4] with "
              "the full run log; the hash printed there is final)")
    print("=" * 64)


def _write_outputs(out_dir, report, lines):
    """Atomic JSON (tmp+rename) + summary + send-back zip; prints
    the one file to send. The wrapper rebuilds the zip afterwards
    to include the complete run log."""
    json_path = out_dir / "n3060_proof.json"
    tmp = out_dir / ".n3060_proof.json.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, json_path)
    summary = "\n".join(x for x in lines if x) + "\n"
    (out_dir / "n3060_summary.txt").write_text(summary)
    print("\n" + summary)
    zip_path, _members = bundle_report(out_dir)
    _print_send_back(zip_path)
    return json_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--child", choices=("fork", "upstream"), default=None,
                   help=argparse.SUPPRESS)
    p.add_argument("--raw", default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default="n3060_proof_out",
                   help="output directory (default ./n3060_proof_out)")
    p.add_argument("--repo-root", default=str(ROOT))
    p.add_argument("--upstream-src", default=None,
                   help="path to an extracted upstream ashen_core/ dir "
                        "(only needed without a .git checkout)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--frames", type=int, default=5,
                   help="timed frames per child (after 1 warmup)")
    p.add_argument("--rounds", type=int, default=2,
                   help="children per side, alternating fork/upstream")
    p.add_argument("--quick", action="store_true",
                   help="640x360, 3 frames, 1 round (smoke test only; "
                        "labelled quick in the JSON, not proof-grade)")
    p.add_argument("--child-timeout", type=int, default=900,
                   help="seconds before a hung child is killed and "
                        "recorded as an error (default 900)")
    p.add_argument("--overall-timeout", type=int, default=3600,
                   help="seconds for the whole kit; children get the "
                        "remaining budget (default 3600)")
    p.add_argument("--check-deps", action="store_true",
                   help="offline deps + CPU label check only; "
                        "exit 0 iff core deps import, no render")
    p.add_argument("--self-test", action="store_true",
                   help="stdlib-only detection/verdict logic check; "
                        "no render, no numpy/moderngl needed")
    p.add_argument("--print-install-spec", action="store_true",
                   help=argparse.SUPPRESS)   # wrapper install stage
    p.add_argument("--display-reachable", action="store_true",
                   help=argparse.SUPPRESS)   # wrapper Xvfb decision
    p.add_argument("--make-bundle", default=None, metavar="OUT_DIR",
                   help=argparse.SUPPRESS)   # wrapper final zip
    p.add_argument("--bundle-extra", action="append", default=[],
                   help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.print_install_spec:
        for spec in install_spec():
            print(spec)
        return 0
    if args.display_reachable:
        reachable = display_reachable()
        print(f"[n3060-kit] DISPLAY={os.environ.get('DISPLAY', '')!r} "
              f"reachable={reachable}")
        return 0 if reachable else 1
    if args.make_bundle:
        zip_path, members = bundle_report(args.make_bundle,
                                          args.bundle_extra)
        print(f"[n3060-kit] bundle members: {', '.join(members)}")
        _print_send_back(zip_path)
        return 0
    if args.self_test:
        return self_test()
    if args.check_deps:
        deps = deps_report()
        system = system_info()
        label = "REAL_N3060" if system["is_n3060"] else "NOT_N3060"
        print(f"[n3060-kit] CPU: {system['cpu_model']}  label={label}")
        print("[n3060-kit] deps (check only, nothing installed by "
              "this flag): " + json.dumps(deps, indent=2))
        print(f"[n3060-kit] deps {'OK' if deps['core_ok'] else 'MISSING'}"
              f"  label={label}")
        if not deps["core_ok"]:
            print("[n3060-kit] The plain one command auto-installs "
                  "them: bash contrib/ashen_easy/run_n3060_kit.sh")
        return 0 if deps["core_ok"] else 1
    if args.frames < 1 or args.rounds < 1 or args.width < 16 \
            or args.height < 16 or args.child_timeout < 10 \
            or args.overall_timeout < 30:
        p.error("--frames/--rounds must be >=1, --width/--height >=16, "
                "--child-timeout >=10, --overall-timeout >=30")
    if args.child:
        return child(args.child, args.width, args.height, args.frames,
                     args.raw)
    if args.quick:
        args.width, args.height, args.frames, args.rounds = 640, 360, 3, 1

    repo_root = Path(args.repo_root).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.overall_timeout
    system = system_info()
    label = "REAL_N3060" if system["is_n3060"] else "NOT_N3060"
    deps = deps_report(out_dir)
    print(f"[n3060-kit] CPU: {system['cpu_model']}  label={label}")
    print(f"[n3060-kit] deps core_ok={deps['core_ok']} "
          f"(install_method={one_command_info()['install_method']}; "
          f"numpy={deps['core']['numpy']} "
          f"moderngl={deps['core']['moderngl']})")
    if not deps["core_ok"]:
        fork = {"ok": False, "all_runs_ok": False, "runs": [],
                "error": "core deps missing; render not attempted"}
        upstream = {"ok": False, "skipped": "deps missing"}
        v = verdict(system, fork, upstream, is_proof_grade=False,
                    hero_png_ok=False)
        report = {"kit": "EmberEngine wave38 N3060 proof kit",
                  "label": label, "quick_smoke_only": bool(args.quick),
                  "proof_grade": False,
                  "timestamp_utc": time.strftime(
                      "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "one_command": one_command_info(),
                  "system": system, "system_at_end": system_at_end(),
                  "deps": deps,
                  "provenance": provenance(repo_root),
                  "fork_emberengine": fork,
                  "upstream_ashen_main": upstream, "hero_png": None,
                  "hero_png_missing_reason": "deps missing; render "
                                             "not attempted",
                  "verdict": v}
        _write_outputs(out_dir, report, [
            f"EmberEngine N3060 proof kit -- {v['kit_result']} ({label})",
            f"CPU: {system['cpu_model']}",
            "Core deps missing; render not attempted: "
            + json.dumps(deps["core"]),
            deps.get("user_site_hint", ""),
            deps.get("install_hint", ""),
            f"breadth-n3060: {v['breadth_n3060']}   A20-4: {v['A20-4']}",
            f"Reason: {v['reason']}",
            f"SEND THIS ONE FILE: {out_dir / BUNDLE_NAME}"])
        return 3 if v["kit_result"] == "NOT_N3060" else 1

    print(f"[n3060-kit] RAM total MiB: {system['ram_total_mib']}  "
          f"scene {args.width}x{args.height} shadow1024 samples2, "
          f"{args.rounds} child(ren)/side x {args.frames} frames")
    remaining = int(deadline - time.monotonic())
    if remaining < 10:
        upstream_pkg, upstream_how = None, (
            f"overall timeout {args.overall_timeout}s exhausted "
            "before upstream extraction; speed leg skipped, "
            "not estimated")
    else:
        upstream_pkg, upstream_how = extract_upstream(
            repo_root, args.upstream_src,
            timeout_s=min(120, remaining))
    print(f"[n3060-kit] upstream Ashen: {upstream_how}")
    runs = {"fork": [], "upstream": []}
    raw_path = out_dir / "_fork_hero.rgb"
    order = []
    for _ in range(args.rounds):
        order += ["fork", "upstream"] if upstream_pkg else ["fork"]
    for i, mode in enumerate(order):
        print(f"[n3060-kit] child {i + 1}/{len(order)}: {mode} ...",
              flush=True)
        remaining = int(deadline - time.monotonic())
        if remaining < 10:
            runs[mode].append({"mode": mode, "ok": False, "error":
                f"overall timeout {args.overall_timeout}s exhausted "
                "before this child started"})
        else:
            runs[mode].append(run_child(
                mode, repo_root, upstream_pkg, args.width, args.height,
                args.frames,
                raw_path=raw_path if mode == "fork" else None,
                timeout_s=min(args.child_timeout, remaining)))
        r = runs[mode][-1]
        print(f"    ok={r.get('ok')} frame_ms={r.get('frame_ms')} "
              f"peak_rss_mib={r.get('peak_rss_mib')} "
              f"{r.get('error', '')}")

    if upstream_pkg:      # extracted copy is scratch, not evidence
        shutil.rmtree(upstream_pkg.parent, ignore_errors=True)
    fork = summarise(runs["fork"])
    upstream = summarise(runs["upstream"]) if upstream_pkg else {
        "ok": False, "skipped": upstream_how}
    png = None
    png_missing_reason = None
    if fork.get("ok") and raw_path.is_file() and \
            raw_path.stat().st_size == args.width * args.height * 3:
        png_path = out_dir / f"n3060_hero_{args.width}x{args.height}.png"
        size = write_png(png_path, raw_path.read_bytes(),
                         args.width, args.height)
        png = {"file": png_path.name, "bytes": size,
               "sha256": hashlib.sha256(png_path.read_bytes()).hexdigest()}
        raw_path.unlink()
    elif not fork.get("ok"):
        png_missing_reason = "fork render failed; no hero frame"
    elif not raw_path.is_file():
        png_missing_reason = "fork child wrote no raw hero frame"
    else:
        png_missing_reason = (
            f"raw hero frame size {raw_path.stat().st_size} != "
            f"expected {args.width * args.height * 3} "
            f"({args.width}x{args.height}x3)")

    report = {
        "kit": "EmberEngine wave38 N3060 proof kit",
        "label": label,
        "quick_smoke_only": bool(args.quick),
        "proof_grade": proof_grade(args.width, args.height,
                                   args.frames, args.rounds,
                                   args.quick),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "one_command": one_command_info(),
        "system": system,
        "system_at_end": system_at_end(
            fork.get("peak_rss_mib_max") if fork.get("ok") else None),
        "deps": deps,
        "provenance": provenance(repo_root),
        "timeouts_s": {"child": args.child_timeout,
                       "overall": args.overall_timeout},
        "scene": {"spec": SPEC, "width": args.width, "height": args.height,
                  "shadow_size": 1024, "samples": 2,
                  "frames_per_child": args.frames,
                  "rounds_per_side": args.rounds,
                  "note": "same hero scene/budget as proof_wave27_ram.py; "
                          "sphere shifted per frame (no frame-cache hit)"},
        "upstream_ashen_source": upstream_how,
        "fork_emberengine": fork,
        "upstream_ashen_main": upstream,
        "hero_png": png,
        "hero_png_missing_reason": png_missing_reason,
        "verdict": verdict(system, fork, upstream,
                           is_proof_grade=proof_grade(
                               args.width, args.height, args.frames,
                               args.rounds, args.quick),
                           hero_png_ok=png is not None),
    }
    json_path = out_dir / "n3060_proof.json"

    v = report["verdict"]
    lines = [
        f"EmberEngine N3060 proof kit -- {v['kit_result']} ({label})",
        f"CPU: {system['cpu_model']}  RAM MiB: {system['ram_total_mib']}",
        f"OS: {system['os'].get('distro', system['os']['system'])}  "
        f"Python {system['os']['python']}",
    ]
    if fork.get("ok"):
        lines += [
            f"Fork hero {args.width}x{args.height}: median "
            f"{fork['median_frame_ms']} ms/frame "
            f"({fork['render_fps_at_median']} fps), peak RSS "
            f"{fork['peak_rss_mib_max']} MiB, GL: {fork['gl_device']} "
            f"(HD400={fork['gl_is_hd400']}, "
            f"software={fork['gl_is_software']})",
            f"Fork idle RSS after imports (max): "
            f"{fork['idle_rss_mib_max']} MiB; startup to first frame "
            f"(median): {fork['startup_to_first_frame_s_median']} s "
            f"(import {fork['import_s_median']} s, renderer create "
            f"{fork['renderer_create_s_median']} s, first frame "
            f"{fork['first_frame_warmup_s_median']} s)",
            "Combined peak footprint upper bound (parent+child+Xvfb): "
            + str(report["system_at_end"]
                  ["combined_peak_footprint_mib_upper_bound"])
            + " MiB"]
    else:
        lines.append(f"Fork render FAILED: {runs['fork'][-1].get('error')}")
    if upstream.get("ok"):
        lines.append(
            f"Ashen main same scene: median "
            f"{upstream['median_frame_ms']} ms/frame "
            f"({upstream['render_fps_at_median']} fps), peak RSS "
            f"{upstream['peak_rss_mib_max']} MiB")
        lines.append(f"Speed vs Ashen main: "
                     f"{v['speed_vs_ashen_main_median_x']}x median")
    else:
        up_err = upstream.get("skipped") or next(
            (r.get("error") for r in upstream.get("runs", [])
             if r.get("error")), "failed")
        lines.append(f"Ashen main leg: {up_err}")
    if png is None:
        lines.append(f"Hero PNG NOT written: {png_missing_reason}")
    lines += [f"breadth-n3060: {v['breadth_n3060']}   A20-4: {v['A20-4']}",
              f"Reason: {v['reason']}",
              f"SEND THIS ONE FILE: {out_dir / BUNDLE_NAME}"]
    _write_outputs(out_dir, report, lines)
    return {"PASS": 0, "FAIL": 1, "NOT_N3060": 3}[v["kit_result"]]


if __name__ == "__main__":
    raise SystemExit(main())
