# Wave30 AREA20 speed/RAM (wave29 REJECTs)

## Pixel identical check: REJECT (honest, root-caused)

Fork renders are not pixel-identical to upstream Ashen main in any existing settings/shader mode. Causes: tonemap gamma polynomial (max 1 alone), grain-hash reassociation, shadow 3x3 box PCF -> 2x2 bilinear PCF, sky polynomial. The check is sound (both sides self-deterministic) and now tied to real upstream renders by `test_wave30_speed_ram.TestPixelIdenticalWave30`.

| case | max diff | differing px | % |
|---|---|---|---|
| builtin_meridian_640x360_samples1_shadow1024 | 104 | 55523/230400 | 24.1 |
| builtin_colonnade_640x360_samples1_shadow1024 | 63 | 38879/230400 | 16.87 |
| builtin_mobile_640x360_samples1_shadow1024 | 63 | 34248/230400 | 14.86 |
| builtin_courtyard_640x360_samples1_shadow1024 | 83 | 41418/230400 | 17.98 |
| builtin_colonnade_1280x720_samples4_shadow1536_wave26 | 52 | 158390/921600 | 17.19 |
| builtin_colonnade_all_exact_env_off | 63 | 38879/230400 | 16.87 |
| grain0_shadows_on | 23 | 108973/230400 | 47.3 |
| grain0.5_shadows_on | 24 | 68860/230400 | 29.89 |
| grain0_shadows_off | 1 | 113656/230400 | 49.33 |
| grain0.5_shadows_off | 11 | 68859/230400 | 29.89 |
| grain0_shadows_off_fog_metal | 1 | 51638/230400 | 22.41 |
| sky_only | 1 | 2/230400 | 0.0 |

Contact sheet: `wave30_speed_ram_contact.png` (upstream / fork / |diff| x8).

## RAM vs main compare: API fixed, measurement only

Fork Ashen Core vs upstream Ashen main (git archive HEAD), identical scene + child code, fresh subprocesses ABBA, peak VmHWM MiB. Below-main claimed only if ratio<=0.98 and fork max < upstream min, scoped per leg. RAM reduction is last; no general below-main claim.

| leg | fork median (min-max) | upstream median (min-max) | ratio | below claimed |
|---|---|---|---|---|
| scene-build precompiled | fork 32.54 (32.35-32.66) | upstream 37.56 (37.52-38.02) | 0.8663 | True |
| scene-build cold bytecode | fork 42.71 (42.68-42.89) | upstream 47.27 (47.22-47.41) | 0.9035 | True |
| render 640x360 samples1 | fork 153.41 (153.21-153.46) | upstream 150.44 (150.36-150.85) | 1.0197 | False |

Named test: `test_wave30_speed_ram.TestRamVsMainWave30.test_ram_vs_main_fork_vs_upstream_same_scene`.
