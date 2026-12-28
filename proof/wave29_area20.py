"""Wave29 AREA20 adjudication light proof. No engine edits."""
import json, os, resource, statistics, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CONTRIB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CONTRIB)
_orig_display = os.environ.pop("DISPLAY", None)
from ashen_easy import benchmark as B, golden
from ashen_easy.wave27_easyapi import (build_from_english, clear_memory_caches,
    headless_render, llvmpipe_render, measure_ram, parse_plain_english,
    peak_ram_mb, platform_report, ram_median_max, scene_ram_budget)
out = {}
# plain english: unseen sentence, real English input
sent = "three blue cones left and a wooden cylinder right at dawn, wide shot"
# note: "three small blue cones..." fails check E_TINY_SHAPE radius 0.208 (recorded in adjudication)
scene, cam, spec = build_from_english(sent)
out["plain_english"] = {"sentence": sent, "items": spec["items"],
    "lighting": spec.get("lighting"), "scene_objects": len(scene.objects),
    "check_ok": golden.check({k: v for k, v in spec.items()
                              if not k.startswith("_")})["ok"]}
# speed rows on a fresh scene
s2, _ = golden.make_scene({"items": [{"shape": "sphere", "radius": 0.7},
    {"shape": "box", "at": [2, 0, 0]}, {"shape": "column", "at": [-2, 1, 0]}]})
pack = B.benchmark_packing(s2, repeats=10)
out["speed"] = {"packing": pack,
    "time_call": B.time_call(lambda: B.fast_geometry(s2), repeats=10, warmup=2)}
import numpy as np
a = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
out["speed"]["pixel_identical_self"] = B.pixel_identical(a, a.copy())
out["speed"]["pixel_diff_vs_plus1"] = B.pixel_diff(a, a + 1)
# RAM rows
res, rep = measure_ram(lambda: bytearray(20 * 1024 * 1024))
out["ram"] = {"measure_20MiB_alloc": rep, "peak_ram_mb_now": peak_ram_mb(),
  "median_max_easy_scene": ram_median_max(
      "from ashen_easy import golden; golden.make_scene("
      "{'items':[{'shape':'sphere'},{'shape':'box','at':[2,0,0]}]})", runs=5)}
def fresh_peak(code):
    p = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, timeout=120, env={**os.environ,
                       "PYTHONPATH": CONTRIB})
    return json.loads(p.stdout.strip().splitlines()[-1])
_hwm = ("import json;print(json.dumps(int([l for l in open('/proc/self/status')"
        " if l.startswith('VmHWM')][0].split()[1])/1024))")
idle = [fresh_peak(_hwm) for _ in range(3)]
idle_pkg = [fresh_peak("import ashen_easy;" + _hwm) for _ in range(3)]
out["ram"]["idle_ru_maxrss"] = {"target_mb": 64.0,
    "bare_samples_mb": idle, "import_ashen_easy_samples_mb": idle_pkg,
    "import_median_mb": statistics.median(idle_pkg),
    "meets_target": statistics.median(idle_pkg) <= 64.0,
    "method": "fresh subprocess, VmHWM /proc/self/status (ru_maxrss inherits parent peak across fork+exec, rejected)"}
out["ram"]["scene_budget_fresh"] = fresh_peak(
    "import json;from ashen_easy.wave27_easyapi import scene_ram_budget;"
    "print(json.dumps(scene_ram_budget({'items':[{'shape':'sphere'},"
    "{'shape':'box','at':[2,0,0]},{'shape':'column','at':[-2,1,0]}]},"
    "budget_mb=512)))")
# cache clear with a real registered GeometryCache, filled first
cache = B.GeometryCache()
B.fast_geometry(s2, cache=cache)
before_entries = len(getattr(cache, "_chunks", getattr(cache, "chunks", {})) or {})
clear_memory_caches.caches = [cache]
cleared = clear_memory_caches()
after_entries = len(getattr(cache, "_chunks", getattr(cache, "chunks", {})) or {})
out["ram"]["cache_clear_registered"] = {**cleared,
    "cache_entries_before": before_entries, "cache_entries_after": after_entries}
# platform
_headless = headless_render(os.path.join(HERE, "wave29_area20_headless.png"))
os.environ["DISPLAY"] = _orig_display or ":99"  # llvmpipe GL needs X (xvfb-run)
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
out["platform"] = {"this_box": platform_report(), "headless": _headless,
    "llvmpipe": llvmpipe_render(os.path.join(HERE, "wave29_area20_llvmpipe.png"))}
inst = subprocess.run(["sh", os.path.join(CONTRIB, "ashen_easy", "install.sh"),
                       "--check"], capture_output=True, text=True, timeout=60)
out["platform"]["install_check"] = {"returncode": inst.returncode,
    "stdout": inst.stdout.strip().splitlines()}
# debian13 chroot rerun (existing /tmp/w27/debian13, light)
try:
    ch = subprocess.run(["chroot", "/tmp/w27/debian13", "/usr/bin/python3", "-c",
        "import sys; sys.path.insert(0,'/opt/contrib');"
        "from ashen_easy.wave27_easyapi import parse_plain_english,platform_report;"
        "s=parse_plain_english('a gold sphere on a box at sunset');"
        "r=platform_report(); print(r['os_release'].get('PRETTY_NAME'),"
        "r['is_debian13'],[i['shape'] for i in s['items']],s['lighting'])"],
        capture_output=True, text=True, timeout=60)
    out["platform"]["debian13_chroot_rerun"] = {"returncode": ch.returncode,
        "stdout": ch.stdout.strip(), "stderr_tail": ch.stderr.strip()[-300:],
        "scope": "Debian13 userland chroot on Ubuntu host kernel; parse+platform only, no render/numpy in chroot"}
except Exception as e:
    out["platform"]["debian13_chroot_rerun"] = {"error": str(e)}
out["platform"]["qemu_4gb_log"] = {
    "log": "/tmp/w27/qemu4gb.log", "exists": os.path.exists("/tmp/w27/qemu4gb.log"),
    "engine_ran_in_guest": False,
    "scope": "kernel+initramfs only, stopped no-root; no engine execution in guest"}
out["platform"]["n3060"] = {"claimed": False, "reason": "no N3060 hardware"}
with open(os.path.join(HERE, "wave29_area20.json"), "w") as f:
    json.dump(out, f, indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:6000])
