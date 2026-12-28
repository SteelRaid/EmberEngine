# Wave14 render speed — ABBA vs upstream main (2026-12-27/28 IST)

Verdict: **faster on every built-in scene, but not a clean 3x median
on all scenes under this VM's CPU quota.** Min-frame ratios are
>=2.9x everywhere (LP=2) and meridian/colonnade medians are ~3-3.7x;
mobile/courtyard medians are 2.2-2.5x. The VM caps shared CPU at
1.5 cores: with LP_NUM_THREADS=2 the fork's short frames alternate
fast/throttled (period-2/3 pattern, e.g. colonnade 35/57 ms), which
inflates fork medians while upstream's ~120 ms frames span quota
periods and stay stable. LP=1 medians are steadier and are the
better capability measure here. Absolute ms do not transfer to a
real GPU (Mesa llvmpipe, MSAA shades per sample).

## Method
1280x720, shadow 1536, samples 4, ABBA blocks, same frames
t=2.5+i/24 (sequence) or repeated t=2.5 (same-frame), upstream =
git HEAD 5a0eb6f extracted unmodified, fork = working tree.
`contrib/ashen_easy/benchmark_abba.py` (now reports median/min/max).

## Before wave14 (LP=2, 5 frames x 2 rounds, sequence median)
meridian 3.74x (772.8 -> 206.8 ms), colonnade 1.67x (137.6 -> 82.6),
mobile 1.65x (120.4 -> 73.1), courtyard 1.70x (122.7 -> 72.2).
Pixdiff vs upstream then: max 16-86, n 8-1505 px.

## After wave14, LP=1 (5 frames x 3 rounds)
| scene | mode | upstream med/min/max | fork med/min/max | median x | min x | pixdiff max/n |
|---|---|---|---|---|---|---|
| meridian | seq | 646.2/630.1/686.2 | 176.7/171.7/342.7 | 3.66 | 3.67 | 87 / 33367 |
| meridian | same | 640.3/632.9/676.1 | 171.5/169.8/221.5 | 3.73 | 3.73 | 86 / 33084 |
| colonnade | seq | 195.7/191.4/225.0 | 66.5/61.4/106.1 | 2.94 | 3.12 | 53 / 4990 |
| colonnade | same | 192.2/189.4/205.7 | 64.5/60.9/94.0 | 2.98 | 3.11 | 53 / 4990 |
| mobile | seq | 184.1/182.0/193.6 | 84.1/64.2/131.8 | 2.19 | 2.83 | 64 / 12507 |
| mobile | same | 185.0/180.9/208.6 | 68.7/64.6/98.4 | 2.69 | 2.80 | 64 / 12562 |
| courtyard | seq | 189.6/186.5/203.8 | 76.2/69.9/105.2 | 2.49 | 2.67 | 57 / 9723 |
| courtyard | same | 191.8/186.1/235.0 | 75.3/70.5/122.8 | 2.55 | 2.64 | 57 / 9723 |

## After wave14, LP=2 (5 frames x 2 rounds)
meridian seq 3.75x med / 3.95x min (451.9/411.9/494.5 -> 120.4/104.4/184.3);
colonnade seq 2.51/3.40 (125.7/113.8/182.2 -> 50.1/33.5/70.7), same 3.14/3.42;
mobile seq 2.50/3.19 (120.2/111.0/188.9 -> 48.0/34.9/71.0), same 2.34/3.06;
courtyard seq 2.17/3.03 (124.5/114.4/188.4 -> 57.5/37.7/73.7), same 2.33/2.92.

A post-restart rerun on a slower host (upstream LP=1 ~300 ms vs
~190 ms before) gave compressed ratios 1.44-2.73x median; not used
above. Rerun on a quiet machine / real GPU before claiming 3x.

## Pixel diff / quality
Not pixel-identical vs upstream. Most differing pixels are 1 LSB
(flat material interpolants, grain strength reduction); the larger
maxima (53-87) are shadow-edge pixels from the PCF change below.
Wave14-internal A/B checks (each optimisation vs the previous fork)
were pixel-identical (max 0) for: plane-aware bounds early-out,
block bounds, caster RG packing, sky ray varying, RGB targets,
parity shadow depths (after the uv.z range-check fix).

Quality-affecting change, deliberate: shadow PCF is now 2x2
bilinear (1-texel smooth penumbra) instead of 3x3 box (2-texel
steppier penumbra). Edge pixels differ from upstream; penumbra is
narrower/sharper, not obviously worse. Everything else is exact or
1-LSB.

## What changed (wave14)
- Flat material interpolants (plain+surface+instancing), vec3
  light_clip (ortho sun w=1), grain strength reduction, eye-dist
  reuse, sky ray as varying + exp2 gradient.
- Caster texture RG32F (exact f32 depth + slope*256 half pair,
  cheap branchless unpack) instead of RGBA32F.
- Plane-aware exact shadow early-out: quarter-res block bounds
  (min/max caster-plane e, max depth, slope range); fires for
  coplanar self-shadowing where depth-range bounds never did.
- 2x2 bilinear PCF taps (subset of early-out neighbourhood).
- Parity shadow depths: animated shadows alternate depth
  half-ranges, no 1536^2 colour+depth clear per draw; static
  shadows redraw once full-range. Scissor raster to caster bounds.
- No-mirror plain program variant (early-z), RGB framebuffers,
  readback into reused buffer, caster AABB cache, pure-math
  vector/view_matrix, scene-key bytes join.
- benchmark_abba.py reports max/p25.

## Tests
Core: 33 unittest OK (Ashen Core/tests). Contrib: instancing +
multilight + shadow_atlas 64 OK (7 skipped), golden OK.
