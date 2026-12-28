# Wave16 A12 liquid refraction

Closes the A12 hero's recorded limit — `pbr_raster` liquid was glossy
opaque PBR and did not bend light — without editing the shared
renderer. All files are `wave16_a12liquid_*` (parallel-wave safe).

## API (one parameter block)

```python
from wave16_a12liquid import (LiquidRefractionParams,
                              make_wave16_liquid,
                              rasterize_wave16_liquid,
                              apply_wave16_refraction)

params = LiquidRefractionParams(
    ior=1.333,                 # water
    thickness=0.55,            # m: slab travel for the bend +
                               # Beer-Lambert fallback path
    attenuation_color="#6fb7cc",
    attenuation_distance=1.1,  # m (inf = clear)
    roughness=0.05,            # frosts the transmitted sample
    dispersion=0.04,           # per-channel bend split, 0 = off
    pressure_pa=101325.0,      # ambient; hydrostatic field +
                               # Gladstone-Dale IOR shift on top
    viscosity=0.004,           # kinematic m^2/s (water 1e-6;
                               # shot values are exaggerated)
)
sim = make_wave16_liquid(params, size=(2.2, 1.5, 1.35),
                         resolution=(44, 30, 27))
sim.fill_box(...); sim.fill_sphere(...)
for _ in range(30):
    sim.step(1 / 24)
mesh = surface_mesh(sim)       # liquid_surface, Z-up -> convert Y-up
buffers = rasterize_wave16_liquid(pos_yup, nor_yup, faces, camera,
                                  1280, 720)
hdr, stats, passes = apply_wave16_refraction(
    bg_hdr, bg_depth, buffers, camera, params, env=scene.env)
```

- Render the background scene **without** the liquid; pass
  `passes["hdr_pre_bloom"]` + `passes["depth"]` from `pbr_raster`.
  Apply bloom/ACES after compositing, identically for on/off.
- `enabled=False` returns the background bit-identical (the off
  switch). Pixels outside the liquid mask are never touched;
  foreground-occluded liquid pixels are depth-tested out.
- `passes` carries per-pixel thickness (measured front-to-back
  where the closed surface covers it), pressure, `ior_eff`,
  fresnel, and bend `offset_px`. `stats` reports mean/p95 bend,
  guarded (depth-guard) pixels, measured-thickness fraction,
  transmittance, pressure/IOR ranges.
- Helpers: `snell_refract`, `fresnel_dielectric` (exact, not
  Schlick), `beer_lambert`, `hydrostatic_pressure`,
  `particle_pressure(sim, params)` (ambient + hydrostatic + dynamic
  head; a shading/export field, not the solver's internal pressure).

## Parameter honesty

- **Thickness**: absorption uses the *measured* front-to-back path
  per pixel; `thickness` is the slab travel distance that sets bend
  magnitude and the fallback path at silhouettes. Both are reported.
- **Pressure**: pressure→IOR is physical order (dn/dP ≈ 1.6e-10/Pa):
  1 m of water shifts n by ~1.6e-6 (invisible), +10 MPa by 0.0016
  (measurable in the field). Ambient pressure does not change the
  incompressible FLIP solve (gauge invariance).
- **Viscosity**: one kinematic parameter mapped to FLIP
  `flip_viscosity` directly and SPH dynamic `mu = density * nu`.
  The solver effect pre-existed; the unified parameter is new.

## Limits

Screen-space single front interface + thin-slab exit: no back-face
refraction solve, no total-internal-reflection path, no caustics
(use `pathtrace` `Material.glass` for those); only on-screen
background is visible through the liquid; the depth guard trades
bend for correctness at foreground edges; reflection is env
prefilter + sun glint, not SSR; foam/spray composite after, not
refracted.

## Proof / tests

- `proof_wave16_a12liquid.py` → `proof/wave16_a12liquid_on.png`,
  `_off.png`, `_contact.png`, `.json` (predeclared budget in the
  docstring: 1280×720 on/off, wall/RSS, mask/bend/diff thresholds,
  thickness/IOR/attenuation/pressure/viscosity sweeps).
- `tests/test_wave16_a12liquid.py` — analytic Snell/Fresnel/Beer,
  parameter effects, depth guard, on/off identity, solver mapping.
