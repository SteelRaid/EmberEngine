# Wave36 PIXEL — pixel_compat as default? (measure only)

Upstream `5a0eb6f0e22d` · fork snapshot `7174dae01c93` (436 files) · load [3.57, 3.03, 2.58] -> [3.44, 3.37, 2.76]

Frame cache OFF (`ASHEN_FRAME_CACHE=0`, named, every arm). EGL llvmpipe both sides. Hero: wave28 scene/settings, fresh subprocess palindromic ABBA, cold source both sides, VmHWM renderer-alive. Main render: wave34 scenes sequence 1280x720 shadow1536 samples4, palindromic ABBA.

## Hero (n=12/arm)

| arm | VmHWM med MiB | ratio vs upstream | frame med ms | speedup med | speedup min-frame | pixel = upstream |
|---|---:|---:|---:|---:|---:|---|
| upstream | 196.32 | 1.0 | 195.78 | 1.0x | 1.0x | - |
| fork_compat_identical | 195.61 | 0.9964 | 186.0 | 1.053x | 1.017x | True |
| fork_default_identical | 189.94 | 0.9675 | 39.83 | 4.915x | 2.84x | False |
| fork_compat_golden | 195.82 | 0.9975 | 189.6 | 1.033x | 0.843x | False |

## Main render 1280x720 sequence

| scene | upstream med ms | compat med ms | compat speedup | default med ms | default speedup | compat pixdiff max |
|---|---:|---:|---:|---:|---:|---:|
| meridian | 435.54 | 457.15 | 0.953x | 99.47 | 4.379x | 0 |
| colonnade | 130.41 | 122.98 | 1.06x | 26.52 | 4.917x | 0 |
| mobile | 187.07 | 172.42 | 1.085x | 69.12 | 2.706x | 0 |
| courtyard | 129.42 | 124.98 | 1.036x | 29.04 | 4.457x | 0 |

Checks: `{"hero_compat_speedup_median_ge_3": false, "hero_compat_vmhwm_below_upstream": true, "hero_compat_pixel_identical": true, "main_compat_speedup_median_ge_3_all_scenes": false, "main_compat_pixel_identical_all_scenes": true, "safe_as_default_static": false, "safe_note": "compat ignores fork-only material features (maps/emissive/AO/alpha/transmission/procedural) by design; default-on would silently drop them for every Renderer() caller that does not opt out"}`

**Flip default: NO** (bar: compat >=3x hero + every main scene, hero VmHWM < upstream, pixel-identical, safe as default).
