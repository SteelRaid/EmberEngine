# Wave35 — N3060/4GB budget simulation (NO FLIP)

Rows: breadth "n3060 real" + advanced A20 sub4 "N3060/4GB budget
stated+met". **Neither flips.** There is no real Celeron N3060 / HD 400
hardware on this VM; what follows is a constrained simulation plus the
exact commands Heitik runs on the real machine to flip both rows.
Proof: `proof/wave35_n3060_sim.json`, bench `proof/wave35_n3060_bench.py`
(same script both places), hero `proof/wave35_n3060_hero720.png`,
film `proof/wave35_n3060_golden_film_720p.mp4`.

## Budget (predeclared, wave24 + film leg)

| Leg | Budget | Sim result | Headroom |
|---|---|---|---|
| Peak RSS (hero+film, self+children) | ≤1536 MiB | **248.6–268.9 MiB** | 5.7–6.2× |
| Hero 1280×720 cold (1st render) | ≤30 s | 0.81–5.73 s | ≥5× |
| Golden film 1280×720, 2 s @12 fps, 24 f | ≤300 s | 11.7–26.0 s | ≥11× |
| Same, 20%-duty-cycle CPU sensitivity | same | hero cold 14.28 s, film 55.29 s, RSS 250.5 MiB | still inside |

~250 MiB process peak leaves ~3.7 GB of a 4 GB machine for
OS + KDE + cache. Hero: 1280×720, 2,644 colours, black_frac 0.0,
sha256 `ba46bd22…07dd3b`. Film: h264 1280×720 12 fps 24 frames
(ffprobe-verified), 101,580 bytes, sha256 `db2774fe…a7312ab`.

## How the simulation was constrained

Host: AMD EPYC 9D25 VM (4 vCPU, 8 GB), Ubuntu 24.04, Python 3.12.3,
Mesa 25.2.8, shared swarm load avg ~4.9 (times vary; ranges above, no
cherry-picked run). Constraints per run: `taskset -c 0,1` (2 cores =
N3060 thread count), `LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
LP_NUM_THREADS=2`, OMP/OPENBLAS threads = 2, `nice -n 10`, Xvfb display.
GL renderer confirmed `llvmpipe (LLVM 20.1.2, 256 bits)`.

Memory caps (`prlimit --as`, address space): **passes at 1 GiB and
1.5 GiB, fails at 768 MiB** (numpy frame-copy allocation) and 512 MiB
(framebuffer incomplete). AS includes llvmpipe JIT arenas, so AS ≠ RSS;
the floor is a software-GL artefact, reported as measured.
`systemd-run --user` (no bus) and writable cgroup v2 (none exposed)
were unavailable — stated, not worked around silently. /tmp was 100%
full from other workers; TMPDIR was redirected, nothing deleted.

Duty-cycle leg: SIGSTOP/SIGCONT at 20% duty on the 2 pinned cores —
a crude slower-CPU sensitivity check, **not** N3060 equivalence. Even
at 1/5 throughput, hero + film stay inside budget.

## Honest limits (why this cannot flip the rows)

- EPYC per-core + AVX-512 llvmpipe ≫ Braswell N3060 (no AVX, SSE4.2
  only, 6 W TDP). Sim times are an optimistic lower bound, not a
  prediction. Real raster should run on the HD Graphics 400 GPU
  (Mesa i915/crocus) — a different path, unmeasured either way.
- RAM is the transferable number: identical
  Python/numpy/Pillow/moderngl stack, ~250 MiB peak, completes under a
  hard 1 GiB address-space cap.
- Unmeasured: single-channel DDR3L bandwidth, thermal throttling,
  KDE desktop RAM on Elogos, Debian 13 driver behaviour.
- A20 sub2 (speed+RAM vs main) untouched; RAM reduction still last.
  No breadth/advanced count change claimed.

## First boot on the real N3060 — exact commands to flip the rows

Run inside the KDE desktop session (so GL can reach the HD 400 through
XWayland; `xvfb-run` alone would force llvmpipe). Plug in power, close
browser/heavy apps first.

```bash
# 1. Prove the machine
lscpu | grep -E "Model name|CPU\(s\)"; free -h; echo "DISPLAY=$DISPLAY WAYLAND=$WAYLAND_DISPLAY"
sudo apt update && sudo apt install -y git python3-venv ffmpeg mesa-utils time
glxinfo -B    # want: Mesa Intel HD Graphics 400 (BSW) -- NOT llvmpipe

# 2. Get EmberEngine + deps (wheels only: numpy/Pillow/moderngl/glcontext)
git clone https://github.com/SteelRaid/EmberEngine.git
cd EmberEngine
python3 -m venv .venv-n3060
.venv-n3060/bin/pip install -U pip
.venv-n3060/bin/pip install "numpy>=1.26" "Pillow>=10" "moderngl>=5.10" "glcontext>=3.0"

# 3. GPU leg (the clean flip): no software-GL forcing
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /usr/bin/time -v \
  .venv-n3060/bin/python proof/wave35_n3060_bench.py 2>&1 | tee w35_gpu.log

# 4. Software-GL leg (labelled, for comparison)
LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=2 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 W35_OUT=$PWD/w35_out_llvmpipe \
  .venv-n3060/bin/python proof/wave35_n3060_bench.py 2>&1 | tee w35_llvmpipe.log

# 5. Collect evidence to send back
cat w35_out/w35_result.json; sha256sum w35_out/hero720_0.png w35_out/golden_film_720p.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames \
  -of default=noprint_wrappers=1 w35_out/golden_film_720p.mp4
```

Flip criteria: `lscpu` = Celeron N3060, ~4 GB RAM; GPU-leg GL renderer
contains Intel HD Graphics 400 (llvmpipe-only = software leg, parent
adjudicates breadth wording); hero cold ≤30 s, film ≤300 s, peak RSS
≤1536 MiB, hero 1280×720 non-black, film h264/24 frames. Send back
`w35_result.json` + `glxinfo -B` + `lscpu`/`free -h` output + hero
sha256, and both rows flip on that evidence — not before.
