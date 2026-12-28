"""wave27 EasyAPI (AREA20): plain-English builder, RAM measurement,
platform probes, one-call all-systems film, real-footage tracking.

Stdlib-only at import (numpy/PIL/moderngl load lazily inside calls), so
this module itself is usable in a bare Debian 13 python3 and does not
inflate idle RAM.  RAM functions MEASURE; they do not claim a reduction
(RAM reduction is last, per plan) -- ``ram_vs_main`` reports the honest
ratio either way.

    from ashen_easy.wave27_easyapi import build_from_english, film_one_call
    scene, camera, spec = build_from_english(
        "a big gold sphere on a terracotta box at sunset, two stone columns")
    report = film_one_call("gold sphere at sunset, camera orbits",
                           "film.mp4", seconds=2, fps=12, width=320, height=180)
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time

__all__ = [
    "parse_plain_english", "build_from_english", "english_vocabulary",
    "peak_ram_mb", "current_ram_mb", "measure_ram", "ram_median_max",
    "ram_vs_main", "idle_ram_report", "scene_ram_budget",
    "clear_memory_caches", "platform_report", "is_debian13",
    "headless_render", "llvmpipe_render", "install_script",
    "write_install_script", "film_one_call", "track_real_footage",
    "cg_lock_overlay", "cheat_sheet",
]

# --------------------------------------------------------------------------
# 1. Plain-English builder (AREA20 "plain english builder")
# Deterministic grammar -> golden spec dict.  No LLM, no guessing: words
# outside the vocabulary are reported in spec["_unparsed"] (stripped
# before golden.check) and a sentence with no shape raises with a fix.
# --------------------------------------------------------------------------
_SHAPES = ("box", "cube", "cylinder", "cone", "sphere", "ball", "torus",
           "ring", "vase", "column", "prism", "roof")
_SHAPE_ALIASES = {"orb": "sphere", "pillar": "column", "block": "box",
                  "doughnut": "torus", "donut": "torus"}
_COLORS = ("red", "orange", "terracotta", "gold", "yellow", "cream",
           "white", "black", "grey", "gray", "sage", "green", "teal",
           "blue", "sky", "lapis", "purple", "pink", "brown", "sand",
           "stone", "copper", "silver", "charcoal")
_MATERIALS = ("matte", "plastic", "glossy", "metal", "gold", "copper",
              "silver", "wood", "stone", "clay", "mirror")
_MATERIAL_ALIASES = {"wooden": "wood", "golden": "gold",
                     "metallic": "metal", "shiny": "glossy"}
_LIGHTING = {"sunset": "sunset", "golden hour": "sunset", "dusk": "sunset",
             "morning": "morning", "dawn": "morning", "sunrise": "morning",
             "noon": "noon", "midday": "noon", "overcast": "overcast",
             "cloudy": "overcast", "studio": "studio",
             "dramatic": "dramatic", "night": "dramatic"}
_MOVES = {"orbit": "orbit", "orbits": "orbit", "circle around": "orbit",
          "push in": "push", "pushes in": "push", "zoom in": "zoom_in",
          "zoom out": "zoom_out", "pull back": "pull", "dolly in": "dolly_in",
          "crane up": "crane_up", "rise up": "crane_up",
          "crane down": "crane_down", "fly over": "flyover",
          "flyover": "flyover", "pan left": "pan_left",
          "pan right": "pan_right", "track left": "track_left",
          "track right": "track_right", "handheld": "handheld",
          "still": "still", "static": "still"}
_SHOTS = {"close up": "close_up", "close-up": "close_up",
          "extreme close": "extreme_close", "wide shot": "wide",
          "wide": "wide", "medium shot": "medium", "medium": "medium",
          "top down": "top_down", "aerial": "aerial",
          "low angle": "low_angle", "full shot": "full"}
_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
            "five": 5, "six": 6, "seven": 7, "eight": 8}
_SIZE = {"tiny": 0.45, "small": 0.65, "big": 1.6, "large": 1.6,
         "huge": 2.2, "tall": 1.0, "short": 0.6}
_POS = {"left": (-2.4, 0.0), "right": (2.4, 0.0), "center": (0.0, 0.0),
        "centre": (0.0, 0.0), "middle": (0.0, 0.0),
        "behind": (0.0, 1.8), "front": (0.0, -1.6)}
_FILLER = set("the and with on at in of to camera scene shot please make "
              "build create render film video a an".split())


def english_vocabulary():
    """The exact words the builder understands (no hidden magic)."""
    return {"shapes": list(_SHAPES) + sorted(_SHAPE_ALIASES),
            "colors": list(_COLORS), "materials": list(_MATERIALS),
            "lighting": sorted(_LIGHTING), "moves": sorted(_MOVES),
            "shots": sorted(_SHOTS), "sizes": sorted(_SIZE),
            "positions": sorted(_POS), "counts": sorted(_NUMBERS)}


def _find_phrase(text, table):
    for phrase in sorted(table, key=len, reverse=True):
        if re.search(r"\b" + re.escape(phrase) + r"\b", text):
            return table[phrase], phrase
    return None, None


def parse_plain_english(text):
    """Sentence -> golden spec dict (validated shape, see golden.check).

    Understands counts (``two stone columns``), size adjectives, colour /
    material adjectives before a shape, ``on a <shape>`` stacking,
    left/right/center/behind/front placement, lighting, ground colour
    (``sand ground``), camera move + shot, ``3 seconds`` / ``24 fps``.
    Unknown content words land in ``_unparsed``; no shape -> ValueError
    with a try-this example.  Deterministic: same sentence, same spec.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("plain-English builder needs a sentence, e.g. "
                         "'a gold sphere on a box at sunset'")
    low = " " + re.sub(r"[^a-z0-9.\- ]", " ", text.lower()) + " "
    spec = {"name": "english_scene", "items": []}
    used = set()

    lighting, phrase = _find_phrase(low, _LIGHTING)
    if lighting:
        spec["lighting"] = lighting
        used.update(phrase.split())
    move, phrase = _find_phrase(low, _MOVES)
    shot, sphrase = _find_phrase(low, _SHOTS)
    seconds = re.search(r"(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\b", low)
    fps = re.search(r"(\d+)\s*fps\b", low)
    if move or shot or seconds or fps:
        film = {}
        if shot:
            film["shot"] = shot
            used.update(sphrase.replace("-", " ").split())
        if move:
            film["move"] = move
            used.update(phrase.split())
        if seconds:
            film["seconds"] = float(seconds.group(1))
        if fps:
            film["fps"] = int(fps.group(1))
        spec["film"] = film
    ground = re.search(r"\b(" + "|".join(_COLORS) + r")\s+ground\b", low)
    if ground:
        spec["ground"] = ground.group(1)
        used.update([ground.group(1), "ground"])

    # Item clauses: [count] [size] [color|material]* shape [position]
    shape_re = re.compile(
        r"\b(?P<count>one|two|three|four|five|six|seven|eight|\d+|a|an)?\s*"
        r"(?P<adjs>(?:(?:" + "|".join(_SIZE) + r"|" + "|".join(_COLORS) +
        r"|" + "|".join(_MATERIALS) + r"|" +
        "|".join(_MATERIAL_ALIASES) + r")\s+)*)"
        r"(?P<shape>" + "|".join(_SHAPES + tuple(_SHAPE_ALIASES)) + r")s?\b"
        r"(?P<tail>(?:\s+(?:on\s+the|to\s+the|at\s+the))?\s*"
        r"(?:left|right|center|centre|middle|behind|front)?\b)")
    slot = 0
    stack_base = None
    for m in shape_re.finditer(low):
        shape = _SHAPE_ALIASES.get(m.group("shape"), m.group("shape"))
        adjs = m.group("adjs").split()
        used.update(adjs)
        used.add(m.group("shape")); used.add(m.group("shape") + "s")
        count = _NUMBERS.get(m.group("count") or "a", None)
        if count is None:
            count = int(m.group("count"))
        if m.group("count"):
            used.add(m.group("count"))
        scale = 1.0
        tall = False
        for adj in adjs:
            if adj in _SIZE:
                scale *= _SIZE[adj]
                tall = tall or adj == "tall"
        color = next((a for a in adjs if a in _COLORS
                      and a not in _MATERIALS), None)
        material = next((_MATERIAL_ALIASES.get(a, a) for a in adjs
                         if a in _MATERIALS or a in _MATERIAL_ALIASES), None)
        tail = m.group("tail") or ""
        pos_word = next((p for p in _POS
                         if re.search(r"\b" + p + r"\b", tail)), None)
        # "X on a Y": Y is the base, the PREVIOUS item sits on Y.
        on_base = bool(re.search(r"\bon\s+(?:a|an|the)?\s*$",
                                 low[:m.start()][-16:])) and slot > 0
        for k in range(count):
            if on_base and k == 0 and spec["items"]:
                prev_at = spec["items"][-1]["at"]
                at = [prev_at[0], prev_at[1], 0.0]
            elif pos_word and count == 1:
                at = [_POS[pos_word][0], _POS[pos_word][1], 0.0]
                used.add(pos_word)
            elif count > 1:
                at = [(k - (count - 1) / 2.0) * 2.2, 1.2, 0.0]
            elif slot == 0:
                at = [0.0, 0.0, 0.0]
            else:
                at = [(-1 if slot % 2 else 1) * (1.8 + 0.7 * slot), 0.6, 0.0]
            item = {"shape": shape, "at": at}
            if material:
                item["material"] = material
            if color:
                item["color"] = color
            if shape in ("sphere", "ball"):
                item["radius"] = round(0.65 * scale, 3)
                top = at[2] + 2 * item["radius"]
            elif shape in ("cylinder", "cone", "column", "vase"):
                item["radius"] = round(0.32 * scale, 3)
                item["height"] = round((2.6 if tall else 1.8) * scale, 3)
                top = at[2] + item["height"]
            elif shape in ("torus", "ring"):
                item["radius"] = round(0.7 * scale, 3)
                item["tube"] = round(0.18 * scale, 3)
                top = at[2] + 2 * (item["radius"] + item["tube"])
            else:  # box-like
                h = round((1.6 if tall else 0.9) * scale, 3)
                item["size"] = [round(1.4 * scale, 3),
                                round(1.4 * scale, 3), h]
                top = at[2] + h
            spec["items"].append(item)
            if on_base and k == 0 and len(spec["items"]) >= 2:
                prev = spec["items"][-2]
                prev["at"] = [at[0], at[1], top]
            if k == 0:
                stack_base = (at[0], at[1], top)
            slot += 1
    if not spec["items"]:
        raise ValueError(
            f"no shape found in {text!r}; shapes: {', '.join(_SHAPES)}. "
            "Try: 'a big gold sphere on a terracotta box at sunset'")
    words = [w for w in re.findall(r"[a-z]+", low)
             if w not in used and w not in _FILLER
             and w not in ("seconds", "second", "fps", "ground", "on")]
    spec["_unparsed"] = sorted(set(words))
    return spec


def build_from_english(text):
    """Sentence -> (core Scene, Camera, spec) via golden.make_scene.

    The spec is checked with golden.check first; a failed check raises
    with the structured errors, never a half-built scene."""
    from . import golden
    spec = parse_plain_english(text)
    clean = {k: v for k, v in spec.items() if not k.startswith("_")}
    verdict = golden.check(clean)
    if not verdict["ok"]:
        raise ValueError(f"english spec failed check: {verdict['errors']}")
    scene, camera = golden.make_scene(clean)
    return scene, camera, spec


# --------------------------------------------------------------------------
# 2. RAM measurement (AREA20 RAM rows: measure, median/max, vs main,
#    idle target, scene budget, cache clear).  Measurement only.
# --------------------------------------------------------------------------
def _status_kb(field):
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def current_ram_mb():
    """Current resident set size of this process, MiB (VmRSS)."""
    kb = _status_kb("VmRSS")
    if kb is None:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(kb / 1024.0, 2)


def peak_ram_mb():
    """Peak resident set size of this process, MiB (VmHWM / ru_maxrss)."""
    kb = _status_kb("VmHWM")
    if kb is None:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            kb //= 1024
    return round(kb / 1024.0, 2)


def measure_ram(fn, *args, **kwargs):
    """Run fn, return (result, {rss_before/after_mb, peak_mb, delta_mb})."""
    before = current_ram_mb()
    result = fn(*args, **kwargs)
    after = current_ram_mb()
    return result, {"rss_before_mb": before, "rss_after_mb": after,
                    "peak_mb": peak_ram_mb(),
                    "delta_mb": round(after - before, 2)}


_CHILD = (
    "import json,sys;"
    "sys.path.insert(0, sys.argv[1]);"
    "exec(sys.argv[2]);"
    "from ashen_easy.wave27_easyapi import peak_ram_mb, current_ram_mb;"
    "print(json.dumps({'peak_mb': peak_ram_mb(),"
    " 'rss_mb': current_ram_mb()}))"
)


def _child_ram(code, timeout=120):
    contrib = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run([sys.executable, "-c", _CHILD, contrib, code],
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"RAM child failed: {proc.stderr[-500:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def ram_median_max(code, runs=5):
    """Peak RAM of ``code`` in fresh subprocesses: median + max + samples.

    Fresh processes because VmHWM never shrinks inside one process --
    in-process repeats would report the first run's peak forever."""
    if runs < 1:
        raise ValueError("runs must be >= 1")
    samples = [_child_ram(code)["peak_mb"] for _ in range(runs)]
    return {"runs": runs, "samples_peak_mb": samples,
            "median_peak_mb": round(statistics.median(samples), 2),
            "max_peak_mb": round(max(samples), 2),
            "min_peak_mb": round(min(samples), 2)}


# Upstream's eager __init__ imports renderer->moderngl even for a
# scene build; stub it only when absent, identically both sides.
_RAM_VS_MAIN_CHILD = """
import json, sys, types
sys.path.insert(0, sys.argv[1])
try:
    import moderngl  # noqa: F401
except ImportError:
    sys.modules["moderngl"] = types.ModuleType("moderngl")
pkg = __import__(sys.argv[2])
Scene, Material, Sun, Camera = pkg.Scene, pkg.Material, pkg.Sun, pkg.Camera
box, cylinder = pkg.box, pkg.cylinder
s = Scene(sun=Sun((-1.0, 0.25, 0.28), 1.9, (1, 0.62, 0.38)), ambient=0.3,
          fog=0.012, horizon=(0.95, 0.62, 0.42), zenith=(0.18, 0.22, 0.42))
s.add(box(24, 24, 0.2), Material("#8a9a8b", roughness=0.9, grain=0.4),
      (0, 0, -0.2), casts_shadow=False)
m = Material("#cb7545", roughness=0.6, metallic=0.2, grain=0.3)
for i in range(8):
    s.add(box(1, 1, 1), m, position=(i * 1.5, 0, 0))
for i in range(8):
    s.add(cylinder(0.5, 1, 48), m, position=(i * 1.5, 0, 1))
cam = Camera.look_at((6.4, -6.4, 4.2), (0, 0, 0.7), 40)
verts = sum(len(o.mesh.positions) for o in s.objects)
peak = rss = None
for line in open("/proc/self/status"):
    if line.startswith("VmHWM:"):
        peak = int(line.split()[1]) / 1024
    if line.startswith("VmRSS:"):
        rss = int(line.split()[1]) / 1024
print(json.dumps({"peak_mb": round(peak, 2), "rss_mb": round(rss, 2),
                  "objects": len(s.objects), "vertices": int(verts),
                  "modules": len(sys.modules)}))
"""


def ram_vs_main(runs=3, bytecode="precompiled"):
    """Peak RAM: fork Ashen Core vs upstream Ashen main, same scene.

    Wave30 fix: the wave27 version compared fork core vs fork easy
    API on different scenes and labelled it "vs main" (wave29
    adjudication REJECT, ratio 1.012).  This version extracts
    upstream verbatim from ``git archive HEAD`` as ``ashen_upstream``
    (only the importlib.resources package name patched, as in
    benchmark_abba.py), copies the fork ``ashen_core`` beside it, and
    runs byte-identical child code (package name aside) building the
    identical 17-object scene (ground + 8 boxes + 8 cylinders, same
    materials/sun/camera) in fresh subprocesses, ABBA order, peak
    VmHWM.  ``bytecode="precompiled"`` compileall's both trees first
    (steady state); ``"cold"`` gives each child a fresh
    PYTHONPYCACHEPREFIX (both compile from source).  Measurement
    only -- RAM reduction is last, and ``below_main_claimed`` needs
    fork max < upstream min AND ratio <= 0.98, so a thin/parity
    margin is never claimed as below main."""
    if runs < 1:
        raise ValueError("runs must be >= 1")
    if bytecode not in ("precompiled", "cold"):
        raise ValueError("bytecode must be 'precompiled' or 'cold'")
    import shutil
    import tarfile
    import tempfile
    from io import BytesIO
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    fork_src = os.path.join(root, "Ashen Core", "src", "ashen_core")
    try:
        commit = subprocess.run(
            ["git", "-C", root, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=30,
            check=True).stdout.strip()
        archive = subprocess.run(
            ["git", "-C", root, "archive", "HEAD",
             "Ashen Core/src/ashen_core"],
            capture_output=True, timeout=60, check=True).stdout
    except Exception as exc:  # no git/upstream: say so, don't fake
        return {"ok": False,
                "error": f"upstream extraction failed: {exc}"}
    tmp = tempfile.mkdtemp(prefix="ram-vs-main-")
    try:
        with tarfile.open(fileobj=BytesIO(archive)) as tar:
            tar.extractall(tmp, filter="data")
        up_root = os.path.join(tmp, "up_pkg")
        os.makedirs(up_root)
        os.rename(os.path.join(tmp, "Ashen Core", "src", "ashen_core"),
                  os.path.join(up_root, "ashen_upstream"))
        renderer = os.path.join(up_root, "ashen_upstream", "renderer.py")
        with open(renderer) as fh:
            src = fh.read()
        with open(renderer, "w") as fh:
            fh.write(src.replace('files("ashen_core")',
                                 'files("ashen_upstream")'))
        fork_root = os.path.join(tmp, "fork_pkg")
        shutil.copytree(fork_src, os.path.join(fork_root, "ashen_core"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        if bytecode == "precompiled":
            for tree in (up_root, fork_root):
                subprocess.run([sys.executable, "-m", "compileall", "-q",
                                tree], capture_output=True, timeout=300,
                               check=True)
        sides = {"upstream_main": (up_root, "ashen_upstream"),
                 "fork": (fork_root, "ashen_core")}
        rows = {"upstream_main": [], "fork": []}
        for i in range(runs):  # ABBA: up,fork / fork,up / up,fork ...
            order = (("upstream_main", "fork") if i % 2 == 0
                     else ("fork", "upstream_main"))
            for side in order:
                pkg_root, pkg = sides[side]
                env = dict(os.environ)
                env.pop("PYTHONPATH", None)
                if bytecode == "precompiled":
                    env["PYTHONDONTWRITEBYTECODE"] = "1"
                    env.pop("PYTHONPYCACHEPREFIX", None)
                else:
                    env["PYTHONPYCACHEPREFIX"] = os.path.join(
                        tmp, f"pycache-{side}-{i}")
                    env.pop("PYTHONDONTWRITEBYTECODE", None)
                proc = subprocess.run(
                    [sys.executable, "-c", _RAM_VS_MAIN_CHILD,
                     pkg_root, pkg],
                    capture_output=True, text=True, timeout=300, env=env)
                if proc.returncode != 0:
                    return {"ok": False,
                            "error": f"{side} child failed: "
                                     f"{proc.stderr[-500:]}"}
                rows[side].append(
                    json.loads(proc.stdout.strip().splitlines()[-1]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    summary = {}
    for side, samples in rows.items():
        peaks = [r["peak_mb"] for r in samples]
        summary[side] = {
            "runs": runs, "samples_peak_mb": peaks,
            "median_peak_mb": round(statistics.median(peaks), 2),
            "max_peak_mb": round(max(peaks), 2),
            "min_peak_mb": round(min(peaks), 2),
            "objects": samples[0]["objects"],
            "vertices": samples[0]["vertices"],
            "modules_median": statistics.median(
                [r["modules"] for r in samples])}
    fork_med = summary["fork"]["median_peak_mb"]
    up_med = summary["upstream_main"]["median_peak_mb"]
    ratio = round(fork_med / up_med, 4) if up_med else None
    claimed = bool(ratio is not None and ratio <= 0.98
                   and summary["fork"]["max_peak_mb"]
                   < summary["upstream_main"]["min_peak_mb"])
    return {
        "ok": True, "upstream_commit": commit, "bytecode": bytecode,
        "scene": "identical child code both sides: ground box + "
                 "8x box(1,1,1) + 8x cylinder(0.5,1,48), same "
                 "Material('#cb7545',roughness=0.6,metallic=0.2,"
                 "grain=0.3), same Sun/ambient/fog/horizon/zenith/"
                 "Camera.look_at; scene build only, no render",
        "method": "fresh subprocess per sample, ABBA order, peak "
                  "VmHWM MiB; upstream = git archive HEAD verbatim "
                  "as ashen_upstream (renderer resources name "
                  "patched only), fork = working-tree ashen_core "
                  "copy; moderngl stubbed only if absent, both "
                  "sides (upstream eager __init__ imports it, fork "
                  "lazy __init__ does not -- that import difference "
                  "is part of the measured shipped cost); bytecode="
                  + bytecode,
        "scene_identical": (
            summary["fork"]["objects"]
            == summary["upstream_main"]["objects"]
            and summary["fork"]["vertices"]
            == summary["upstream_main"]["vertices"]),
        "upstream_main": summary["upstream_main"],
        "fork": summary["fork"],
        "fork_over_main_median": ratio,
        "fork_below_main_measured": bool(ratio is not None
                                         and ratio < 1.0),
        "below_main_claimed": claimed,
        "note": "measurement only; RAM reduction is last. "
                "below_main_claimed requires ratio<=0.98 and fork "
                "max < upstream min; a thin/parity margin is "
                "reported as measured, not claimed."}


IDLE_RAM_TARGET_MB = 64.0


def idle_ram_report(target_mb=IDLE_RAM_TARGET_MB, runs=3):
    """Idle import RAM vs target: bare python, `import ashen_easy`,
    and this module alone, each in fresh subprocesses."""
    bare = ram_median_max("pass", runs=runs)
    pkg = ram_median_max("import ashen_easy", runs=runs)
    mod = ram_median_max("import ashen_easy.wave27_easyapi", runs=runs)
    return {"target_mb": target_mb, "bare_python": bare,
            "import_ashen_easy": pkg, "import_wave27_easyapi": mod,
            "package_over_bare_mb": round(
                pkg["median_peak_mb"] - bare["median_peak_mb"], 2),
            "meets_target": pkg["median_peak_mb"] <= target_mb}


def scene_ram_budget(spec, budget_mb=256.0):
    """Build a golden spec, measure peak delta, verdict vs budget."""
    from . import golden
    before_peak = peak_ram_mb()
    scene, _camera = golden.make_scene(spec)
    peak = peak_ram_mb()
    objects = len(getattr(scene, "objects", []))
    return {"objects": objects, "budget_mb": budget_mb,
            "peak_mb": peak, "peak_before_mb": before_peak,
            "peak_growth_mb": round(peak - before_peak, 2),
            "within_budget": peak <= budget_mb}


def clear_memory_caches():
    """Drop known caches + gc + malloc_trim; return RSS before/after.

    Clears benchmark.GeometryCache instances registered by callers via
    ``clear_memory_caches.caches`` plus gc; RSS may not fall if the
    allocator keeps arenas -- the numbers say what happened."""
    before = current_ram_mb()
    cleared = []
    for cache in list(getattr(clear_memory_caches, "caches", [])):
        clear = getattr(cache, "clear", None)
        if callable(clear):
            clear()
            cleared.append(type(cache).__name__)
    collected = gc.collect()
    trimmed = None
    try:
        import ctypes
        trimmed = bool(ctypes.CDLL("libc.so.6").malloc_trim(0))
    except Exception:
        trimmed = None
    after = current_ram_mb()
    return {"rss_before_mb": before, "rss_after_mb": after,
            "freed_mb": round(before - after, 2),
            "caches_cleared": cleared, "gc_collected": collected,
            "malloc_trim": trimmed}


clear_memory_caches.caches = []

# --------------------------------------------------------------------------
# 3. Platform (AREA20 Linux/Elogos rows).  Probes report what THIS box
#    is; debian13/qemu/n3060 are never claimed from a different box.
# --------------------------------------------------------------------------
def platform_report():
    info = {"python": sys.version.split()[0], "platform": sys.platform,
            "display": os.environ.get("DISPLAY"),
            "os_release": {}}
    try:
        with open("/etc/os-release") as fh:
            for line in fh:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    info["os_release"][k] = v.strip('"')
    except OSError:
        pass
    info["is_debian13"] = is_debian13(info["os_release"])
    info["cpu"] = _cpu_model()
    info["is_n3060"] = "N3060" in (info["cpu"] or "")
    return info


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def is_debian13(os_release=None):
    if os_release is None:
        os_release = platform_report()["os_release"]
    return (os_release.get("ID") == "debian"
            and os_release.get("VERSION_ID", "").startswith("13"))


def headless_render(out_png, width=320, height=180):
    """Render one PBR frame with NO display (CPU rasterizer).

    Works with DISPLAY unset; returns stats + the PNG path.  This is
    the headless path an Elogos/N3060 box without a GPU session uses."""
    from .pbr_raster import (Camera, DirectionalLight, PBRMaterial, Scene,
                             box, plane, render, save_png, sphere)
    scene = Scene(light=DirectionalLight(direction=(-0.6, 0.4, 0.8),
                                         color=(1.0, 0.75, 0.55),
                                         intensity=3.0, shadows=True))
    scene.add(plane(30), PBRMaterial(color="#d9c29a", roughness=0.95))
    scene.add(box((2.2, 0.5, 2.2)),
              PBRMaterial(color="#bc552c", roughness=0.85), (0, 0.25, 0))
    scene.add(sphere(0.7, segments=24, rings=16),
              PBRMaterial(color="#efb049", roughness=0.25, metallic=0.9),
              (0, 1.2, 0))
    cam = Camera(position=(4.0, 2.6, 9.0), look_at=(0, 1.0, 0), fov_deg=40)
    img = render(scene, cam, width=width, height=height,
                 bloom=False, ssao=False, ssr=False)["image"]
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    save_png(img, out_png)
    return {"png": out_png, "width": width, "height": height,
            "display": os.environ.get("DISPLAY"),
            "mean_rgb": [round(float(img[..., i].mean()), 2)
                         for i in range(3)],
            "nonblack_pct": round(float((img.max(axis=2) > 16).mean())
                                  * 100, 2),
            "bytes": os.path.getsize(out_png)}


def llvmpipe_render(out_png, width=320, height=180, spec=None):
    """Render a REAL engine scene through GL; report the renderer string.

    Wave31 fix: this used to draw a standalone moderngl cube with its
    own shader, which proved only that Mesa exists -- not that the
    engine renders on llvmpipe.  Now the scene is built with
    ``golden.make_scene`` (real ``ashen_core.Scene``/``Camera``) and
    drawn by ``ashen_core.renderer.Renderer``; the reported
    ``gl_renderer`` comes from ``Renderer.device`` -- the very context
    that produced the pixels, never a side probe.  On a GPU-less
    Linux box with ``LIBGL_ALWAYS_SOFTWARE=1`` Mesa gives llvmpipe;
    ``is_llvmpipe`` is computed from the reported string, never
    assumed.  Needs moderngl + a display (xvfb-run headless)."""
    # Must be set before Mesa/libGL loads; respect an explicit caller
    # value (e.g. "0" to prove the string changes / is not faked).
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    try:
        import moderngl  # noqa: F401  (fail early with the fix)
    except ImportError as exc:
        raise RuntimeError(
            "moderngl not installed; fix: pip install moderngl "
            "(headless: xvfb-run -a, LIBGL_ALWAYS_SOFTWARE=1 for "
            "llvmpipe)") from exc
    if spec is None:
        spec = {"items": [
            {"shape": "sphere", "color": "gold", "radius": 0.85,
             "at": [0, 0, 0.85]},
            {"shape": "box", "color": "terracotta",
             "size": [2.4, 1.6, 0.5], "at": [0, 0, 0]},
            {"shape": "column", "color": "stone", "at": [-2.4, 0.8, 0]},
            {"shape": "column", "color": "stone", "at": [2.4, 0.8, 0]},
            {"shape": "cone", "color": "teal", "at": [-1.5, -1.2, 0]},
            {"shape": "cylinder", "color": "copper",
             "at": [1.6, -1.1, 0]}],
            "lighting": "sunset", "camera": "hero"}
    from . import golden
    scene, camera = golden.make_scene(spec)
    # Locate Ashen Core the same way scene_easy.render_png does.
    if "ashen_core" not in sys.modules:
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in (os.environ.get("ASHEN_CORE_SRC"),
                     os.path.join(here, "..", "..", "Ashen Core", "src"),
                     os.path.join(here, "..", "..", "src")):
            if cand and os.path.isfile(os.path.join(
                    cand, "ashen_core", "renderer.py")):
                sys.path.insert(0, os.path.normpath(cand))
                break
    from ashen_core.output import save_png
    from ashen_core.renderer import Renderer
    # RAM-light: small shadow map, no MSAA; still the full engine
    # surface/sky/shadow pipeline.
    with Renderer(width=width, height=height, shadow_size=512,
                  samples=1) as renderer:
        device = renderer.device
        img = renderer.render(scene, camera)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)),
                exist_ok=True)
    save_png(out_png, img)
    import hashlib
    vertices = int(sum(len(o.mesh.positions) for o in scene.objects))
    renderer_name = str(device.get("GL_RENDERER", ""))
    return {"png": out_png, "width": width, "height": height,
            "engine_scene": True,
            "renderer_class": "ashen_core.renderer.Renderer",
            "scene_builder": "ashen_easy.golden.make_scene",
            "spec": spec,
            "scene_objects": len(scene.objects),
            "scene_vertices": vertices,
            "scene_triangles": vertices // 3,
            "device": {k: str(v) for k, v in device.items()},
            "gl_renderer": renderer_name,
            "gl_vendor": str(device.get("GL_VENDOR", "")),
            "gl_version": str(device.get("GL_VERSION", "")),
            "is_llvmpipe": "llvmpipe" in renderer_name.lower(),
            "libgl_always_software":
                os.environ.get("LIBGL_ALWAYS_SOFTWARE"),
            "mean_rgb": [round(float(img[..., i].mean()), 2)
                         for i in range(3)],
            "std_rgb": [round(float(img[..., i].std()), 2)
                        for i in range(3)],
            "unique_colors_sampled_step7": int(len({
                tuple(px) for px in img.reshape(-1, 3)[::7]})),
            "nonblack_pct": round(
                float((img.max(axis=2) > 16).mean()) * 100, 2),
            "sha256": hashlib.sha256(
                open(out_png, "rb").read()).hexdigest(),
            "bytes": os.path.getsize(out_png)}

_INSTALL_SH = """#!/bin/sh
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
echo "installed into $VENV"
echo "run: PYTHONPATH=contrib $VENV/bin/python -c \\"from ashen_easy import help; print(help())\\""
"""


def install_script():
    """The install.sh text (single source; write_install_script saves)."""
    return _INSTALL_SH


def write_install_script(path):
    with open(path, "w") as fh:
        fh.write(_INSTALL_SH)
    os.chmod(path, 0o755)
    return path

# --------------------------------------------------------------------------
# 4. A20-5: one call composing the engine's real systems into a film.
#    Wave29 adjudication rejected the first version: it hardcoded a
#    plane+box+sphere+columns scene, ignored spec items, and hand-rolled
#    scatter/cloth/motes/fog/grade/audio inside the function.  This
#    version composes the actual systems, each driven by the spec:
#
#      spec items      scene_easy._validate_item/_shape_parts (Ashen Core
#                      geometry: box/cylinder/lathe/prism/ring/text)
#      materials       materials.material / flag_material -> PBRMaterial
#      textures        textures.procedural (item "texture" names)
#      lights/sky      materials.light_rig -> DirectionalLight +
#                      pbr_raster.Environment.procedural_sky
#      scatter         scatter.scatter_instances (named variants, mask)
#      cloth           cloth.flag stepped with dt, mesh_data() surface
#      rigid physics   physics.World ball bouncing on the ground plane
#      particles       physics.Emitter (sparks/snow/rain) positions()
#      animation       animation.Track hero bob/spin, sampled per frame
#      camera          scene_easy.camera_path (move) + VIEW_PRESETS/shot
#      fog/volume      volumetrics.fog_field + fog_material, ray-marched
#                      per frame, composited via transmittance/scattering
#      grade           compositor.apply_preset (node-graph preset)
#      audio           synth pad source -> audio_render.mix_audio mix
#      encode          encoder_pipe.encode_frames (streaming pipe, audio
#                      muxed in the same encode)
#      render          pbr_raster.render (PBR raster, shadows, bloom)
#
#    Engine systems are Z-up; pbr_raster is Y-up.  The only glue here is
#    the (x, y, z) -> (x, z, -y) adapter and MaterialSpec -> PBRMaterial.
#    Per-system config lives in spec["systems"][name]; every system is
#    toggleable via systems={name: False} for ablation.
# --------------------------------------------------------------------------
_FILM_SYSTEMS = ("scatter", "cloth", "particles", "physics", "animation",
                 "fog", "grade", "title", "audio")


def _zup_to_yup(points):
    """(n,3) Z-up engine coords -> Y-up raster coords (rotation, det +1)."""
    import numpy as np
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)


def _film_hex(color, default="#cccccc"):
    """Colour name / hex / rgb tuple -> '#rrggbb' (scene_easy palette)."""
    if color is None:
        return default
    if isinstance(color, (list, tuple)) and len(color) == 3:
        return "#%02x%02x%02x" % tuple(
            max(0, min(255, int(round(c * 255 if c <= 1 else c))))
            for c in color)
    text = str(color).strip().lower()
    if text.startswith("#"):
        return text
    from .scene_easy import COLORS
    if text in COLORS:
        return COLORS[text]
    raise ValueError(f"unknown colour {color!r}; names: {sorted(COLORS)} "
                     "or '#rrggbb'")


def _film_material(item):
    """Spec item -> pbr_raster.PBRMaterial via materials.material()."""
    from . import materials as _materials
    from .pbr_raster import PBRMaterial
    spec_mat = item.get("material")
    overrides = {}
    if isinstance(spec_mat, dict):
        name = spec_mat.get("name", "matte")
        overrides = {k: v for k, v in spec_mat.items() if k != "name"}
    else:
        name = spec_mat or "matte"
    color = item.get("color", overrides.pop("color", None))
    # scene_easy preset names -> materials.py names (same finish intent)
    name = {"glossy": "plastic", "metal": "steel",
            "clay": "matte"}.get(name, name)
    mspec = _materials.material(name, color=_film_hex(color)
                                if color is not None else None)
    tex = None
    tex_name = item.get("texture")
    if isinstance(tex_name, str) and tex_name:
        from . import textures as _textures
        import numpy as np
        texture = _textures.procedural(tex_name)
        tex = np.frombuffer(texture.data, dtype=np.uint8).reshape(
            texture.height, texture.width, texture.channels)[..., :3].copy()
    return PBRMaterial(
        color=mspec.color,
        roughness=float(overrides.get("roughness", mspec.roughness)),
        metallic=float(overrides.get("metallic", mspec.metallic)),
        emissive=_film_hex(overrides.get("emissive"), "#000000"),
        emissive_strength=float(overrides.get("emissive_strength", 0.0)),
        base_color_texture=tex)


def _film_item_meshes(item, at=None, rotate=None, scale=None, z_offset=0.0):
    """One spec item -> [(pbr Mesh in world Y-up coords, material)].

    Geometry comes from scene_easy._shape_parts (Ashen Core geometry,
    same semantics as golden.make_scene: ``at`` is the base, Z-up).
    ``at``/``rotate``/``scale`` override the item's own (scatter
    instances, hero animation)."""
    import numpy as np
    from .pbr_raster import Mesh
    from .scene_easy import _shape_parts, _validate_item
    shape, params = _validate_item(
        {k: v for k, v in item.items()
         if k not in ("at", "rotate", "scale", "color", "material",
                      "name", "shadow", "texture")})
    at = np.asarray(at if at is not None else item.get("at", (0, 0, 0)),
                    dtype=float)
    at = at + np.array([0.0, 0.0, z_offset])
    rotate = rotate if rotate is not None else item.get("rotate", (0, 0, 0))
    scale = scale if scale is not None else item.get("scale", 1.0)
    scale = (np.asarray(scale, dtype=float) if isinstance(scale, (list, tuple))
             else np.array([scale, scale, scale], dtype=float))
    rx, ry, rz = (math.radians(float(a)) for a in rotate)
    cx, sx, cy, sy, cz, sz = (math.cos(rx), math.sin(rx), math.cos(ry),
                              math.sin(ry), math.cos(rz), math.sin(rz))
    rot = (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
           @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
           @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))
    material = _film_material(item)
    out = []
    for core_mesh, z_lift, _height in _shape_parts(shape, params):
        pos = np.asarray(core_mesh.positions, dtype=float)
        pos = pos + np.array([0.0, 0.0, z_lift])
        pos = (pos * scale) @ rot.T + at
        nrm = np.asarray(core_mesh.normals, dtype=float) @ rot.T
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True),
                               1e-12)
        indices = np.arange(len(pos), dtype=np.int64).reshape(-1, 3)
        uvs = (np.asarray(core_mesh.uvs, dtype=float)
               if getattr(core_mesh, "uvs", None) is not None else None)
        out.append((Mesh(_zup_to_yup(pos), _zup_to_yup(nrm), indices, uvs),
                    material))
    return out


def _film_cloth_mesh(cloth_obj):
    """cloth.Cloth mesh_data() surface -> pbr Mesh (world Y-up)."""
    import numpy as np
    from .pbr_raster import Mesh
    data = cloth_obj.mesh_data(double_sided=True)
    pos = np.asarray(data.vertices, dtype=float)
    faces = np.asarray(data.faces, dtype=np.int64)
    tris = pos[faces]
    face_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm = np.zeros_like(pos)
    for corner in range(3):
        np.add.at(nrm, faces[:, corner], face_n)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return Mesh(_zup_to_yup(pos), _zup_to_yup(nrm), faces)


def film_one_call(text_or_spec, out_mp4, seconds=None, fps=None, width=320,
                  height=180, seed=7, systems=None, return_frames=False):
    """THE one call: sentence/spec -> finished MP4 with audio, composing
    the engine systems listed at the top of this section.

    The spec drives everything: items (shape/at/size/radius/color/
    material/texture/rotate/scale), lighting, ground, camera view/
    target/distance/fov, film{move,shot,seconds,fps}, and per-system
    config under spec["systems"] (scatter count/variants, cloth
    color/wind/at, particles preset/rate, physics ball, animation
    bob/spin, fog density, grade preset, audio notes, title text).
    ``systems={name: False}`` ablates a system (scatter, cloth,
    particles, physics, animation, fog, grade, title, audio).
    Returns a report dict with per-system evidence numbers; with
    ``return_frames=True`` it also carries ``frame_arrays`` (uint8 RGB)
    for pixel-diff ablation checks."""
    import numpy as np
    from PIL import Image, ImageDraw
    from . import (animation as _animation, cloth as _cloth,
                   compositor as _compositor, encoder_pipe as _encoder,
                   materials as _materials, physics as _physics,
                   scatter as _scatter, volumetrics as _volumetrics)
    from .pbr_raster import (Camera, DirectionalLight, Environment,
                             PBRMaterial, Scene, cylinder, plane, render,
                             sphere)
    from .scene_easy import VIEW_PRESETS, camera_path, shot_plan

    on = {name: True for name in _FILM_SYSTEMS}
    if systems:
        unknown = set(systems) - set(on)
        if unknown:
            raise ValueError(f"unknown systems {sorted(unknown)}; "
                             f"known: {sorted(on)}")
        on.update(systems)
    if isinstance(text_or_spec, str):
        spec = parse_plain_english(text_or_spec)
        title_text = text_or_spec[:64]
    else:
        spec = dict(text_or_spec)
        title_text = str(spec.get("name", "ember film"))[:64]
    cfg = spec.get("systems") or {}
    if not isinstance(cfg, dict):
        raise ValueError("spec['systems'] must be a dict of per-system "
                         "config, e.g. {'scatter': {'count': 80}}")
    clean = {k: v for k, v in spec.items()
             if not k.startswith("_") and k != "systems"}
    from . import golden as _golden
    verdict = _golden.check(clean)
    if not verdict["ok"]:
        raise ValueError(f"film spec failed golden.check: "
                         f"{verdict['errors']}")
    items = clean.get("items") or clean.get("objects") or []
    if not items:
        raise ValueError("film spec needs items, e.g. {'items': "
                         "[{'shape': 'sphere', 'color': 'gold'}]}")
    film = clean.get("film") or {}
    seconds = float(seconds if seconds is not None
                    else film.get("seconds", 2.0))
    fps = int(fps if fps is not None else film.get("fps", 12))
    n_frames = max(2, int(round(seconds * fps)))
    dt = 1.0 / fps

    # --- lights / sky from the lighting preset (materials.light_rig) ---
    lighting = clean.get("lighting", "sunset")
    # scene_easy lighting names -> materials.light_rig names
    rig = _materials.light_rig(
        {"morning": "dawn", "dramatic": "night"}.get(lighting, lighting))
    sun_yup = tuple(_zup_to_yup([rig.sun_direction])[0])
    env = Environment.procedural_sky(
        sun_dir=sun_yup, zenith=rig.zenith, horizon=rig.horizon, width=256)

    # --- camera: view preset / shot plan -> camera_path move ---
    cam_cfg = clean.get("camera") if isinstance(clean.get("camera"), dict) \
        else {}
    view = cam_cfg.get("view") or (clean.get("camera")
                                   if isinstance(clean.get("camera"), str)
                                   else "hero")
    if view not in VIEW_PRESETS:
        raise ValueError(f"unknown camera view {view!r}; "
                         f"known: {sorted(VIEW_PRESETS)}")
    target = tuple(cam_cfg.get("target", clean.get("target", (0, 0, 0.9))))
    distance = float(cam_cfg.get("distance", clean.get("distance", 9.0)))
    fov = float(cam_cfg.get("fov", clean.get("fov",
                                             VIEW_PRESETS[view]["fov"])))
    if film.get("shot") and "camera" not in clean:
        plan = shot_plan(film["shot"],
                         subject_height=film.get("subject_height", 1.8),
                         aspect=film.get("aspect", "16:9"),
                         at=film.get("at", (0, 0, 0)))
        view, target = plan["view"], tuple(plan["target"])
        distance, fov = float(plan["distance"]), float(plan["fov"])
    offset = np.asarray(VIEW_PRESETS[view]["offset"], dtype=float)
    eye = tuple(np.asarray(target, dtype=float)
                + distance * offset / np.linalg.norm(offset))
    if cam_cfg.get("eye"):
        eye = tuple(cam_cfg["eye"])
    move = film.get("move", "orbit")
    path = camera_path(move, eye=eye, target=target, seconds=seconds,
                       fps=fps, fov=fov)
    while len(path) < n_frames:
        path.append(path[-1])

    # --- scatter instances (scatter.scatter_instances) ---
    scatter_cfg = cfg.get("scatter") or {}
    instances = []
    if on["scatter"]:
        variants = scatter_cfg.get("variants") or {
            "tuft": {"shape": "cone", "radius": 0.09, "height": 0.36,
                     "sides": 7, "color": "green"},
            "rock": {"shape": "box", "size": [0.24, 0.19, 0.15],
                     "color": "stone"}}
        weights = scatter_cfg.get("weights") or (
            {"tuft": 3, "rock": 1} if set(variants) == {"tuft", "rock"}
            else None)
        result = _scatter.scatter_instances(
            count=int(scatter_cfg.get("count", 60)),
            seed=int(scatter_cfg.get("seed", seed)),
            size=tuple(scatter_cfg.get("size", (14.0, 9.0))),
            variants=variants, weights=weights,
            mask=_scatter.clearing_mask(
                center=(0, 0),
                radius=float(scatter_cfg.get("clearing", 1.7)),
                softness=1.2))
        for inst in result.instances:
            item = dict(variants[inst.variant])
            instances.extend(_film_item_meshes(
                item, at=inst.position,
                rotate=(0, 0, inst.rotation[2]), scale=inst.scale))

    # --- cloth flag (cloth.flag, stepped) + pole ---
    cloth_cfg = cfg.get("cloth") or {}
    flag = None
    flag_mat = pole = None
    if on["cloth"]:
        flag_at = tuple(cloth_cfg.get("at", (-3.1, 0.4, 2.0)))
        flag_w = float(cloth_cfg.get("width", 1.5))
        flag = _cloth.flag(
            width=flag_w, height=float(cloth_cfg.get("height", 0.95)),
            at=flag_at, wind=tuple(cloth_cfg.get("wind", (4.0, 2.0, 0.2))),
            cols=int(cloth_cfg.get("cols", 13)),
            rows=int(cloth_cfg.get("rows", 9)))
        mspec = _materials.flag_material(
            _film_hex(cloth_cfg.get("color", "red")))
        flag_mat = PBRMaterial(color=mspec.color, roughness=mspec.roughness,
                               double_sided=True)
        pole_h = flag_at[2] + float(cloth_cfg.get("height", 0.95)) / 2 + 0.25
        pole = (cylinder(0.035, pole_h, segments=8),
                PBRMaterial(color="#5a4632", roughness=0.8),
                (flag_at[0] - flag_w / 2, pole_h / 2, -flag_at[1]))
        for _ in range(6):  # pre-roll so the flag is already waving
            flag.step(dt)

    # --- rigid-body ball (physics.World) ---
    phys_cfg = cfg.get("physics") or {}
    world = ball = None
    ball_trail = []
    if on["physics"]:
        world = _physics.World()
        ball = world.ball(
            tuple(phys_cfg.get("at", (2.1, 0.9, 3.1))),
            radius=float(phys_cfg.get("radius", 0.32)),
            velocity=tuple(phys_cfg.get("velocity", (-0.7, -0.1, 0.0))),
            bounciness=float(phys_cfg.get("bounciness", 0.55)))
    ball_mesh = sphere(float(phys_cfg.get("radius", 0.32)),
                       segments=20, rings=14)
    ball_mat = _film_material({"material": phys_cfg.get("material", "glossy"),
                               "color": phys_cfg.get("color", "teal")})

    # --- particles (physics.Emitter) ---
    part_cfg = cfg.get("particles") or {}
    emitter = None
    particle_peak = 0
    if on["particles"]:
        preset = part_cfg.get("preset", "sparks")
        factory = {"sparks": _physics.Emitter.sparks,
                   "snow": _physics.Emitter.snow,
                   "rain": _physics.Emitter.rain}.get(preset)
        if factory is None:
            raise ValueError(f"unknown particles preset {preset!r}; "
                             "known: sparks, snow, rain")
        origin = tuple(part_cfg.get("origin", (0.0, 0.0, 1.6)))
        if preset == "sparks":
            emitter = factory(origin=origin,
                              rate=float(part_cfg.get("rate", 90)),
                              seed=int(part_cfg.get("seed", seed)))
        else:
            emitter = factory(center=(origin[0], origin[1],
                                      origin[2] + 2.4),
                              rate=float(part_cfg.get("rate", 90)),
                              seed=int(part_cfg.get("seed", seed)))
        for _ in range(max(1, fps // 2)):  # prewarm half a second
            emitter.step(dt)
    particle_mesh = sphere(float(part_cfg.get("size", 0.028)),
                           segments=8, rings=6)
    particle_mat = PBRMaterial(
        color="#ffffff",
        emissive=_film_hex(part_cfg.get("color", "gold")),
        emissive_strength=2.2)

    # --- hero animation tracks (animation.Track) ---
    anim_cfg = cfg.get("animation") or {}
    hero_index = int(anim_cfg.get("hero", 0))
    bob_amp = float(anim_cfg.get("bob", 0.18))
    spin_deg = float(anim_cfg.get("spin_deg", 140.0))
    bob_track = _animation.Track(
        "hero_bob", [(0.0, 0.0), (seconds / 2, bob_amp), (seconds, 0.0)])
    spin_track = _animation.Track(
        "hero_spin", [(0.0, 0.0), (seconds, spin_deg)])
    hero_trail = []

    # --- fog volume (volumetrics ray-march, half res) ---
    fog_cfg = cfg.get("fog") or {}
    fog_field = fog_mat = None
    fog_stats = []
    if on["fog"]:
        fog_field = _volumetrics.fog_field()
        density = float(fog_cfg.get(
            "density", min(0.5, max(0.02, rig.fog * 5.0))))
        fog_mat = _volumetrics.fog_material(density=density)

    grade_preset = (cfg.get("grade") or {}).get("preset") or {
        "sunset": "warm_film", "morning": "clean", "noon": "clean",
        "overcast": "cool_night", "dramatic": "cinematic",
        "studio": "soft_glow"}.get(lighting, "warm_film")
    title_cfg = cfg.get("title") or {}
    title_text = str(title_cfg.get("text", title_text))[:64]

    ground = clean.get("ground", "sage")
    ground_mat = None
    if ground is not None:
        ground_mat = _film_material(
            {"material": "matte", "color": ground})
    ground_mesh = plane(float(clean.get("ground_size", 40.0)))

    static_meshes = []
    for index, item in enumerate(items):
        if index != hero_index or not on["animation"]:
            static_meshes.extend(_film_item_meshes(item))

    frames = []
    for fi in range(n_frames):
        t_sec = fi * dt
        scene = Scene(light=DirectionalLight(
            direction=sun_yup, color=rig.sun_color,
            intensity=rig.sun_power, shadows=True))
        scene.env = env
        if ground_mat is not None:
            scene.add(ground_mesh, ground_mat)
        for mesh, mat in static_meshes:
            scene.add(mesh, mat)
        if on["animation"]:
            bob = bob_track.sample(t_sec)
            spin = spin_track.sample(t_sec)
            hero_trail.append(round(bob, 4))
            hero = dict(items[hero_index])
            base_rotate = hero.get("rotate", (0, 0, 0))
            for mesh, mat in _film_item_meshes(
                    hero, rotate=(base_rotate[0], base_rotate[1],
                                  base_rotate[2] + spin),
                    z_offset=bob):
                scene.add(mesh, mat)
        for mesh, mat in instances:
            scene.add(mesh, mat)
        if flag is not None:
            flag.step(dt)
            scene.add(_film_cloth_mesh(flag), flag_mat)
            scene.add(pole[0], pole[1], pole[2])
        if ball is not None:
            world.step(dt, substeps=2)
            ball_trail.append([round(float(v), 4) for v in ball.position])
            scene.add(ball_mesh, ball_mat,
                      tuple(_zup_to_yup([ball.position])[0]))
        if emitter is not None:
            emitter.step(dt)
            positions = emitter.positions()[:140]
            particle_peak = max(particle_peak, len(positions))
            for pos in _zup_to_yup(positions):
                scene.add(particle_mesh, particle_mat, tuple(pos))
        step = path[fi]
        eye_yup = tuple(_zup_to_yup([step["eye"]])[0])
        target_yup = tuple(_zup_to_yup([step["target"]])[0])
        cam = Camera(position=eye_yup, look_at=target_yup,
                     fov_deg=float(step["fov"]))
        img = render(scene, cam, width=width, height=height, bloom=True,
                     ssao=False, ssr=False,
                     shadow_size=min(384, max(192, width)))["image"]
        if fog_field is not None:
            vol = _volumetrics.render(
                fog_field, fog_mat,
                _volumetrics.Camera(position=tuple(step["eye"]),
                                    look_at=tuple(step["target"]),
                                    fov_deg=float(step["fov"])),
                width=max(32, width // 2), height=max(18, height // 2),
                sun_dir=tuple(rig.sun_direction), sun_color=rig.sun_color,
                steps=int(fog_cfg.get("steps", 16)), shadow_steps=2,
                bake_resolution=(28, 28, 36))
            fog_stats.append(round(float(vol.stats["mean_transmittance"]),
                                   4))
            trans = np.asarray(Image.fromarray(
                (np.clip(vol.transmittance, 0, 1) * 255).astype(np.uint8)
            ).resize((width, height), Image.BILINEAR), dtype=float) / 255.0
            inscatter = np.asarray(Image.fromarray(
                (np.clip(vol.scattering + vol.emission, 0, 1)
                 * 255).astype(np.uint8)
            ).resize((width, height), Image.BILINEAR), dtype=float) / 255.0
            img = np.clip(img.astype(float) * trans
                          + inscatter * 255.0 * 0.65, 0, 255)
        frame = np.clip(img, 0, 255).astype(np.uint8)
        if on["grade"]:
            frame = np.asarray(
                _compositor.apply_preset(frame, grade_preset),
                dtype=np.uint8)
        if on["title"] and fi < max(2, fps // 2):
            pil = Image.fromarray(frame)
            draw = ImageDraw.Draw(pil, "RGBA")
            bar = max(14, min(24, height // 6))
            draw.rectangle([0, height - bar, width, height],
                           fill=(0, 0, 0, 150))
            draw.text((8, height - bar + 3), title_text,
                      fill=(255, 255, 255))
            frame = np.asarray(pil)
        frames.append(frame)

    # --- audio: synth pad source -> audio_render mix -> encoder mux ---
    audio_cfg = cfg.get("audio") or {}
    wav_path = None
    audio_info = None
    if on["audio"]:
        from . import audio_render as _audio
        base = os.path.splitext(out_mp4)[0]
        pad_path = base + "_pad.wav"
        wav_path = base + "_audio.wav"
        _write_pad_wav(pad_path, seconds,
                       notes=audio_cfg.get("notes", (220.0, 330.0, 440.0)))
        audio_info = _audio.mix_audio(
            wav_path, music=pad_path, seconds=seconds,
            music_db=float(audio_cfg.get("music_db", -14.0)),
            duck_db=None, loudnorm=None,
            music_fade_in_seconds=min(0.3, seconds / 4),
            music_fade_out_seconds=min(0.4, seconds / 3))
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    encode_info = _encoder.encode_frames(
        frames, out_mp4, width, height, fps=fps, crf=20,
        audio=wav_path)
    report = {
        "ok": True, "out": out_mp4, "seconds": seconds, "fps": fps,
        "frames": n_frames, "width": width, "height": height,
        "bytes": os.path.getsize(out_mp4), "spec": clean,
        "systems": {
            "scene_items": [{"shape": item.get("shape", "box"),
                             "at": item.get("at", [0, 0, 0]),
                             "color": item.get("color"),
                             "material": item.get("material")}
                            for item in items],
            "scene_materials_lights": {
                "lighting": lighting, "sun_direction": list(rig.sun_direction),
                "sun_power": rig.sun_power, "sun_color": list(rig.sun_color),
                "module": "materials.light_rig + materials.material"},
            "camera": {"move": move, "view": view, "fov": fov,
                       "eye_first": list(path[0]["eye"]),
                       "eye_last": list(path[n_frames - 1]["eye"]),
                       "module": "scene_easy.camera_path"},
            "scatter_instances": len(instances) // 1 if on["scatter"] else 0,
            "scatter": {"on": on["scatter"],
                        "instances": int(scatter_cfg.get("count", 60))
                        if on["scatter"] else 0,
                        "meshes": len(instances),
                        "module": "scatter.scatter_instances"},
            "cloth_flag": bool(flag is not None),
            "cloth": {"on": on["cloth"],
                      "particles": flag.particle_count if flag else 0,
                      "module": "cloth.flag"},
            "particles_motes": particle_peak,
            "particles": {"on": on["particles"], "peak_alive": particle_peak,
                          "preset": part_cfg.get("preset", "sparks"),
                          "module": "physics.Emitter"},
            "physics_ball": {"on": on["physics"], "trail": ball_trail,
                             "module": "physics.World"},
            "animation_hero_bob_m": hero_trail,
            "animation": {"on": on["animation"], "hero": hero_index,
                          "bob_m": bob_amp, "spin_deg": spin_deg,
                          "module": "animation.Track"},
            "fog_volume": on["fog"],
            "fog": {"on": on["fog"],
                    "mean_transmittance": fog_stats,
                    "module": "volumetrics.fog_field/render"},
            "compositor_grade": on["grade"],
            "grade": {"on": on["grade"], "preset": grade_preset,
                      "module": "compositor.apply_preset"},
            "title": on["title"],
            "audio_wav": wav_path,
            "audio": {"on": on["audio"], "mix": audio_info,
                      "module": "audio_render.mix_audio"},
            "encoder": {"module": "encoder_pipe.encode_frames",
                        "result": encode_info},
            "renderer": {"module": "pbr_raster.render"},
        }}
    if return_frames:
        report["frame_arrays"] = frames
    return report


def _write_pad_wav(path, seconds, rate=22050, notes=(220.0, 330.0, 440.0)):
    """Synth pad source (the audio system's input signal, spec notes)."""
    import struct
    import wave
    notes = [float(n) for n in notes] or [220.0]
    n = int(seconds * rate)
    frames = bytearray()
    for i in range(n):
        t = i / rate
        env = min(1.0, t * 4, max(0.0, (seconds - t) * 2))
        v = env * 0.32 * sum(
            (0.6 ** k) * math.sin(2 * math.pi * freq * t)
            for k, freq in enumerate(notes))
        frames += struct.pack("<h", int(max(-1, min(1, v)) * 32767))
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(frames))
    return path

# --------------------------------------------------------------------------
# 5. A20-6: motion tracking / camera solve on REAL footage.
#    Planar track (tracking.track_planar: KLT + RANSAC homography) on a
#    named-licence clip, held-out reprojection error, CG quad locked to
#    the tracked plane every frame.  Footage provenance is the caller's
#    report field -- this code never invents a licence.
# --------------------------------------------------------------------------
def track_real_footage(frames, quad, max_features=90):
    """Track a real-world plane through real frames.

    frames: list of HxW / HxWx3 arrays (decoded footage).  quad: 4
    (x, y) corners of a physical plane in frame 0 (e.g. platform
    screen doors).  Returns per-frame corners/homographies/inliers/
    RMSE plus held-out reprojection: features NOT used to fit each
    homography are reprojected and their error measured (the fit set
    is re-derived with half the features, the other half is held out).
    """
    from .tracking import (detect_features, estimate_homography,
                           klt_track, track_planar, warp_points)
    frames = [_to_luma(f) for f in frames]
    if len(frames) < 2:
        raise ValueError("track_real_footage needs >= 2 frames")
    planar = track_planar(frames, quad, max_features=max_features)
    # held-out check on the last tracked frame
    held = {"frame": None, "held_out_points": 0, "rmse_px": None}
    feats = detect_features(frames[0], max_features=max_features,
                            quality=0.01, min_distance=6.0, region=quad)
    origin = [f.position for f in feats]
    current, alive = list(origin), list(range(len(origin)))
    for fi in range(1, len(frames)):
        if len(alive) < 8:
            break
        result = klt_track(frames[fi - 1], frames[fi],
                           [current[i] for i in alive])
        kept = []
        for idx, pos, ok in zip(alive, result.positions, result.status):
            if ok:
                current[idx] = pos
                kept.append(idx)
        alive = kept
        if planar.corners[fi] is not None and len(alive) >= 16:
            fit_idx, test_idx = alive[::2], alive[1::2]
            est = estimate_homography([origin[i] for i in fit_idx],
                                      [current[i] for i in fit_idx])
            pred = warp_points(est.matrix, [origin[i] for i in test_idx])
            errs = [math.dist(p, current[i]) for p, i in zip(pred, test_idx)
                    if p is not None]
            if errs:
                held = {"frame": fi, "held_out_points": len(errs),
                        "rmse_px": round(math.sqrt(
                            sum(e * e for e in errs) / len(errs)), 3),
                        "median_px": round(statistics.median(errs), 3),
                        "max_px": round(max(errs), 3)}
    summary = planar.summary()
    return {"frames": len(frames), "quad_frame0": [list(c) for c in quad],
            "corners": [[list(c) if c else None for c in frame_corners]
                        if frame_corners else None
                        for frame_corners in planar.corners],
            "inliers": planar.inliers, "rmse_px": planar.rmse_px,
            "tracked": summary["tracked"],
            "mean_inliers": summary["mean_inliers"],
            "mean_rmse_px": summary["mean_rmse_px"],
            "held_out_reprojection": held}


def _to_luma(frame):
    """RGB/RGBA/gray array or rows -> grayscale rows for tracking.py."""
    try:
        import numpy as np
        arr = np.asarray(frame, dtype=float)
        if arr.ndim == 3:
            arr = (0.299 * arr[..., 0] + 0.587 * arr[..., 1]
                   + 0.114 * arr[..., 2])
        return arr.tolist()
    except Exception:
        return frame


def cg_lock_overlay(frames, corners_per_frame, label="EMBER CG LOCK"):
    """Draw a CG sign quad locked to tracked corners on every frame.

    The quad is filled translucent, outlined, with a diagonal cross and
    label -- if tracking drifts, the sign visibly leaves the plane.
    Returns list of uint8 RGB arrays."""
    import numpy as np
    from PIL import Image, ImageDraw
    out = []
    for frame, corners in zip(frames, corners_per_frame):
        img = Image.fromarray(np.asarray(frame)[..., :3].astype(np.uint8)) \
            .convert("RGBA")
        if corners and all(c is not None for c in corners):
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            pts = [(float(x), float(y)) for x, y in corners]
            draw.polygon(pts, fill=(255, 140, 0, 90))
            draw.line(pts + [pts[0]], fill=(255, 170, 0, 255), width=3)
            draw.line([pts[0], pts[2]], fill=(255, 255, 255, 200), width=2)
            draw.line([pts[1], pts[3]], fill=(255, 255, 255, 200), width=2)
            cx = sum(p[0] for p in pts) / 4
            cy = sum(p[1] for p in pts) / 4
            draw.rectangle([cx - 52, cy - 10, cx + 52, cy + 10],
                           fill=(0, 0, 0, 190))
            draw.text((cx - 46, cy - 6), label, fill=(255, 200, 80, 255))
            img = Image.alpha_composite(img, overlay)
        out.append(np.asarray(img.convert("RGB")))
    return out


def cheat_sheet():
    return """wave27_easyapi -- AREA20 EasyAPI/platform (stdlib import)
  build_from_english("a big gold sphere on a box at sunset, camera orbits")
  parse_plain_english(text) -> golden spec (+_unparsed); english_vocabulary()
  film_one_call(text_or_spec, "film.mp4")  # A20-5: spec items/materials/
    lights/scatter/cloth/physics/particles/animation/camera/volume-fog/
    compositor/audio/encoder composed; spec["systems"] configures each,
    systems={name: False} ablates
  track_real_footage(frames, quad) + cg_lock_overlay(frames, corners)  # A20-6
  peak_ram_mb() current_ram_mb() measure_ram(fn) ram_median_max(code, runs)
  ram_vs_main() idle_ram_report() scene_ram_budget(spec, budget_mb)
  clear_memory_caches()  # measurement only, RAM reduction last
  platform_report() is_debian13() headless_render(png) llvmpipe_render(png)
  install_script() write_install_script("install.sh")"""
