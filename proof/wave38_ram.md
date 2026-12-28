# Wave38 RAM — fresh ABBA VmHWM (measure only)

Upstream `5a0eb6f0e22d` · fork snapshot `b9d36d89fe20` (439 files) · load [3.6, 4.95, 3.85] -> [1.63, 4.16, 3.65]

Frame cache OFF (`ASHEN_FRAME_CACHE=0`, named, every arm). EGL llvmpipe both sides, LP/OMP threads=2. Hero: wave28 scene/settings 1280x720 shadow1024 samples2 warmup+3, fresh subprocess per run, palindromic ABBA (U D C G G C D U), cold source both sides, VmHWM renderer-alive.

## Hero (n=12/arm)

| arm | VmHWM med MiB (min–max) | ratio vs upstream | frame med ms (min–max) | speedup med | speedup min-frame | pixel = upstream |
|---|---:|---:|---:|---:|---:|---|
| upstream | 194.81 (194.45–195.38) | 1.0 | 200.84 (81.6–338.13) | 1.0x | 1.0x | - |
| fork_default_identical | 188.98 (188.33–189.51) | 0.9701 | 66.55 (24.0–158.15) | 3.018x | 3.4x | False |
| fork_compat_identical | 194.45 (194.14–196.05) | 0.9982 | 193.0 (91.02–305.33) | 1.041x | 0.897x | True |
| fork_compat_golden | 194.36 (194.06–195.09) | 0.9977 | 199.76 (82.73–302.96) | 1.005x | 0.986x | False |

Wave36 reference ratios: fork default 0.9675, compat identical 0.9964, compat golden 0.9975 (upstream med 196.32 MiB).

Checks: `{"n_ge_8_per_arm": true, "frame_cache_off_all_arms": true, "fork_default_vmhwm_below_upstream": true, "fork_compat_vmhwm_below_upstream": true, "fork_compat_golden_vmhwm_below_upstream": true, "compat_pixel_identical_to_upstream": true}`
