# Wave15 render speed — ABBA vs upstream main (2026-12-28 IST)

Verdict: **>=3x median on every built-in scene, LP=1 and LP=2.**
Wave14 left mobile/courtyard/colonnade medians at 2.19-2.98x (LP=1);
wave15 closes the gap without touching the 2x2 bilinear PCF filter,
shadow size, MSAA samples, or resolution. Absolute ms are Mesa
llvmpipe on this VM (1.5-core CPU quota); ratios are the result.

## Method
Same as wave14: 1280x720, shadow 1536, samples 4, ABBA blocks,
`contrib/ashen_easy/benchmark_abba.py`, upstream = git HEAD 5a0eb6f
unmodified, fork = working tree. LP=1: 5 frames x 3 rounds.
LP=2: 5 frames x 2 rounds.

## After wave15, LP=1
| scene | mode | upstream med/min/max | fork med/min/max | median x | min x | pixdiff vs upstream max/n |
|---|---|---|---|---|---|---|
| meridian | seq | 645.9/629.5/676.9 | 146.4/143.8/151.6 | 4.41 | 4.38 | 87 / 223221 |
| meridian | same | 641.3/627.3/701.7 | 146.1/143.3/163.7 | 4.39 | 4.38 | 86 / 221345 |
| colonnade | seq | 191.5/189.0/218.9 | 50.4/49.5/62.0 | 3.80 | 3.82 | 52 / 158390 |
| colonnade | same | 192.0/187.3/212.2 | 50.1/49.3/51.2 | 3.83 | 3.80 | 52 / 158390 |
| mobile | seq | 187.3/181.6/220.6 | 61.1/49.1/77.3 | 3.06 | 3.70 | 66 / 134215 |
| mobile | same | 184.9/181.4/218.3 | 50.2/48.5/54.3 | 3.68 | 3.74 | 63 / 132884 |
| courtyard | seq | 190.4/187.8/207.1 | 55.6/54.6/60.3 | 3.43 | 3.44 | 57 / 162903 |
| courtyard | same | 190.0/184.2/210.3 | 55.9/54.2/61.5 | 3.40 | 3.40 | 57 / 162903 |

Mobile sequence is the tightest: geometry repack/upload + shadow
redraw per frame, plus CPU-quota throttling after upstream blocks
(fork max 77 ms vs min 49 ms in the same run). An earlier run in
the same session, before the final sky/grain/tonemap items, had
mobile seq at 2.94x median (186.3 -> 63.5); host variance moves
mobile seq by roughly +-0.1x.

## After wave15, LP=2 (5 frames x 2 rounds)
mobile seq 3.10x med / 4.28x min (119.6 -> 38.5), same 4.46/4.33;
courtyard seq 4.04/4.00 (122.5 -> 30.4), same 3.73/4.03;
colonnade seq 4.47/4.26 (125.0 -> 27.9), same 3.50/4.29;
meridian seq 4.30/4.38 (432.3 -> 100.4), same 4.37/4.28.

## Pixel diff vs prior fork (wave14 tree, same frame t=2.5+7/24)
mobile max 75, n 132101, mean 0.161; courtyard max 21, n 161495,
mean 0.069; colonnade max 9, n 155920, mean 0.068; meridian max 63,
n 213846, mean 0.107. Most differing pixels are 1 LSB (tonemap
polynomial below); the maxima are shadow-edge pixels (animated
AABB snap + interpolated-normal gradient, below). Before the
tonemap/grain items the same comparison was max <=7 on static
scenes (mean <=0.02), i.e. the structural changes are near-exact.

## What changed (wave15)
- Shader MSAA resolve + fused vertical flip instead of
  glBlitFramebuffer (llvmpipe blit resolve ~15 ms at 720p4x;
  shader resolve ~7 ms less). Sample averaging matches the blit
  within 1 LSB. ASHEN_SHADER_RESOLVE=0 restores the blit; compile
  failure also falls back.
- Visibility: textureGather per channel (GLSL 400, 330 loop
  fallback) over split caster targets (R32F depth + RG16F slope,
  MRT depth pass, same 8 B/texel); scalar weights/offsets;
  full-range compile variant (no parity branches by default);
  analytic receiver-depth gradient from vertex normal + sun-basis
  uniforms, interpolated (replaces dFdx/dFdy plane, ~3 ms).
- Shadow scheduling: full-range depths by default; parity
  half-ranges and plane-aware early-out are opt-in
  (ASHEN_SHADOW_PARITY=1 / ASHEN_SHADOW_EARLYOUT=1, read at
  Renderer init). Early-out measured net-negative on llvmpipe
  (+4 ms courtyard, neutral elsewhere); the static-switch redraw
  and wasted parity bounds build polluted short-sequence medians.
- Region shadow redraw for animated casters: scissor-clear +
  redraw only moved triangles' old+new light-space bounds;
  caster AABB snapped to a span/32 grid once animation is
  detected so the sun matrix is stable (static scenes keep the
  exact AABB). ASHEN_SHADOW_REGION=0 disables.
- Compact plain vertex buffers (52 B stride vs 120 B; less upload
  and fetch, less RAM).
- pow -> exp2/log2 (spec), tonemap x^(1/2.2) as sqrt*cubic
  (max error 0.0042, ~1 LSB), sky gradient pow(z,.58) as
  sqrt*cubic (max mix-factor error 0.0033), sky sun-disc uniform
  skip, manual inversesqrt normalize, shared-corner grain algebra
  (exact math; float reassociation can shift individual hash
  values, same noise statistics).
- contrib instancing updated to the new shader interface
  (shadow_grad varying, split caster textures, gather/full-range
  defines).

## Tests
Core: 35 unittest OK (Ashen Core/tests; +2 wave15: region redraw
matches full redraw <=1 LSB, parity/early-out opt-ins render
within 3 LSB). Contrib: instancing + multilight + shadow_atlas +
golden + wave14 shadow AOV = 105 OK.

## Caveats
- Tonemap/sky polynomials and grain reassociation are deliberate
  ~1 LSB approximations, documented in the shaders.
- Animated-scene shadow texels are ~3% larger on average (AABB
  snap) and the depth gradient uses the interpolated normal
  (exact for planar receivers, approximate on curved ones);
  shadow-edge pixels can flip vs wave14.
- Early-out/parity defaults flipped to opt-in; env vars are read
  at Renderer init (compile-time defines), not per frame.
- Real-GPU behaviour unproven; gather/resolve fallbacks keep
  GLSL 330 / blit paths working.
