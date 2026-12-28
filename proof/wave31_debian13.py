#!/usr/bin/env python3
"""Wave31 Debian 13 userland proof: real GL scene render + core tests in chroot.

Prior state (wave27/29): Debian 13 chroot existed but only parse+platform ran
(no numpy, no render). This closes that: a debootstrap trixie userland with
Debian's own python3/numpy/Pillow/moderngl + Mesa llvmpipe under Xvfb
(glcontext's default Linux backend is X11; engine unmodified)
renders an engine scene and runs the full Ashen Core test suite.

Host usage (root, chroot already debootstrapped):
  debootstrap --variant=minbase --components=main \
    --include=python3,python3-numpy,python3-pil,python3-moderngl,libegl-mesa0,libgl1-mesa-dri,libgl1,libegl1,xvfb \
    trixie <rootfs> http://deb.debian.org/debian
  python3 wave31_debian13.py <rootfs>

Scope honesty: Debian 13 *userland* on the host kernel (chroot), Mesa
llvmpipe software GL. Not a Debian kernel boot, not N3060 hardware.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CORE = REPO / "Ashen Core"

INNER = r'''
import hashlib, json, os, resource, sys, time
sys.path.insert(0, "/opt/ember/src")
out = {}
out["os_release"] = dict(
    line.split("=", 1) for line in open("/etc/os-release").read().splitlines() if "=" in line)
out["os_release"] = {k: v.strip('"') for k, v in out["os_release"].items()}
out["python"] = sys.version.split()[0]
import numpy, PIL, moderngl
out["versions"] = {"numpy": numpy.__version__, "Pillow": PIL.__version__,
                   "moderngl": moderngl.__version__}
from ashen_core import Renderer, save_png
from ashen_core.examples import meridian
t0 = time.perf_counter()
with Renderer(640, 360, shadow_size=1024, samples=1) as r:
    out["gl"] = {k: str(r.ctx.info.get(k)) for k in
                 ("GL_VENDOR", "GL_RENDERER", "GL_VERSION")}
    scene, cam = meridian(2.5)
    out["scene_objects"] = len(scene.objects)
    img = r.render(scene, cam)
out["render_s"] = round(time.perf_counter() - t0, 3)
save_png("/opt/ember/wave31_debian13.png", img)
data = open("/opt/ember/wave31_debian13.png", "rb").read()
out["image"] = {"shape": list(img.shape), "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "mean_rgb": [round(float(img[..., i].mean()), 2) for i in range(3)],
                "std": round(float(img.std()), 2),
                "unique_colors": int(len(numpy.unique(img.reshape(-1, 3), axis=0))),
                "nonblack_frac": round(float((img.sum(axis=2) > 30).mean()), 4)}
out["peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
print("INNER_JSON " + json.dumps(out))
'''


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


WRAP = ("mkdir -p /tmp/.X11-unix; "
        "Xvfb :99 -screen 0 1024x768x24 -nolisten tcp >/tmp/xvfb.log 2>&1 & pid=$!; "
        "for i in 1 2 3 4 5 6 7 8 9 10; do [ -S /tmp/.X11-unix/X99 ] && break; sleep 0.5; done; "
        "cd /opt/ember && DISPLAY=:99 \"$@\"; rc=$?; kill $pid 2>/dev/null; exit $rc")


def run_chroot(rootfs, env, args, timeout=900):
    return run(["chroot", str(rootfs), "/usr/bin/env", "-i",
                *[f"{k}={v}" for k, v in env.items()],
                "/bin/sh", "-c", WRAP, "sh", *args], timeout=timeout)


def main():
    rootfs = Path(sys.argv[1]).resolve()
    assert (rootfs / "etc/os-release").exists(), rootfs
    dest = rootfs / "opt/ember"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copytree(CORE / "src", dest / "src",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(CORE / "tests", dest / "tests",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(CORE / "test_ordered.py", dest / "test_ordered.py")
    (dest / "inner.py").write_text(INNER)

    mounts = []
    for src, name in (("/proc", "proc"), ("/dev", "dev"), ("/sys", "sys")):
        target = rootfs / name
        if run(["mountpoint", "-q", str(target)]).returncode != 0:
            r = run(["mount", "--bind", src, str(target)])
            if r.returncode == 0:
                mounts.append(target)
    env = {"PATH": "/usr/bin:/bin", "HOME": "/root",
           "PYTHONDONTWRITEBYTECODE": "1", "LIBGL_ALWAYS_SOFTWARE": "1",
           "OMP_NUM_THREADS": "2",
           "LP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    proof = {"wave": 31, "worker": "DEBIAN13",
             "method": "debootstrap trixie minbase + Debian python3/numpy/Pillow/"
                       "moderngl + Mesa llvmpipe under Xvfb (glcontext X11 default), chroot",
             "scope": "Debian 13 userland on host kernel; software GL; "
                      "not kernel boot, not N3060 hardware",
             "fixes": [
                 "renderer._vertex_array: bind only attributes the linked "
                 "program kept (Debian Mesa optimizes out unused mirror "
                 "in plain_nomirror; moderngl 5.12 KeyError, 42 test errors)",
                 "renderer._old_mesa + ASHEN_SHADOW_TOLERANCE=0.002 on "
                 "Mesa<25.2 only: Debian Mesa 25.0.7 llvmpipe centroid+MSAA "
                 "shadow acne (7 subtest failures; samples=1/host Mesa "
                 "25.2.8 clean, centroid removal breaks facet joins)"]}
    try:
        t0 = time.perf_counter()
        r = run_chroot(rootfs, env, ["/usr/bin/python3", "/opt/ember/inner.py"],
                       timeout=600)
        proof["render"] = {"returncode": r.returncode,
                           "wall_s": round(time.perf_counter() - t0, 2),
                           "stderr_tail": r.stderr.strip().splitlines()[-5:]}
        for line in r.stdout.splitlines():
            if line.startswith("INNER_JSON "):
                proof["render"].update(json.loads(line[11:]))
        png_src = dest / "wave31_debian13.png"
        if png_src.exists():
            shutil.copy(png_src, HERE / "wave31_debian13.png")

        tests = {}
        for name, args in (
                ("core_discover", ["-m", "unittest", "discover", "-s", "tests"]),
                ("ordered", ["-m", "unittest", "test_ordered", "-v"])):
            t0 = time.perf_counter()
            r = run_chroot(rootfs, {**env, "PYTHONPATH": "/opt/ember/src:/opt/ember"},
                           ["/usr/bin/python3", *args], timeout=900)
            tail = (r.stderr + r.stdout).strip().splitlines()
            tests[name] = {"returncode": r.returncode,
                           "wall_s": round(time.perf_counter() - t0, 2),
                           "tail": tail[-4:]}
        proof["tests"] = tests
    finally:
        for target in reversed(mounts):
            run(["umount", str(target)])

    ok = (proof["render"].get("returncode") == 0
          and proof["render"].get("os_release", {}).get("VERSION_ID") == "13"
          and proof["render"].get("image", {}).get("unique_colors", 0) > 1000
          and all(t["returncode"] == 0 for t in proof["tests"].values()))
    proof["verdict"] = "PASS" if ok else "NO"
    (HERE / "wave31_debian13.json").write_text(json.dumps(proof, indent=1))
    print(json.dumps(proof, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
