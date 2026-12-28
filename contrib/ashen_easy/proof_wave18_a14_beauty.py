"""Wave18 A14 beauty hero: eye-quality pass over wave17, 1080p vs original.

Wave18 changes (eye first, judged on preview frames vs wave17 hero):
  * Lighting env is the wave17 EXTERNAL CC0 HDRI (Poly Haven Studio
    Small 09, proof/wave17_external_studio_small_09_1k.hdr, licence
    record proof/wave17_external_LICENSE.md) used for IBL diffuse +
    GGX specular reflections, warm-tinted; background=False because a
    photo studio must not be the lagoon sky -- core gradient sky is
    regraded deep teal->peach instead of wave17 flat mauve + seam.
  * Camera closer/lower/offset (pavilion fills frame, less empty sky),
    MSAA 4 + 2048 shadows (wave17: MSAA 2 / 1536).
  * Copper roof/sails: brighter metal + radial roof ribs + gold eave;
    glass drum more visible teal transmission; core gets form via
    orbiting rings + deeper orange (wave17: flat yellow disc);
    layered 3-tier pines, dark green shore (wave17: grey slabs +
    single cones); broader gentler water ripple (less banding);
    bluer separated ridges, less fog; gentler vignette/glare.

Scene (new, not upstream temple/armillary, not a prior proof):
"Aurora glass pavilion on a dawn lagoon" -- marble colonnade + glass
dome with a glowing core over mirror water, copper sail fins, basalt
stepping slabs with amber edge lights, lanterns, teal crystal clusters,
pine shores and layered misty ridges. PBR: procedural marble / basalt /
stone-tile albedo+normal+AO maps, polished gold, brushed copper,
chrome, transmission glass, emissive lanterns/crystals, alpha sheer
panels, planar water reflection (core reflection_z).
Lighting: external CC0 HDRI baked to SH + GGX prefilter IBL
(background off, see above), plus 7 Kelvin/watt
lights (sun/area/spot/points) via wave16_a03 install().
Compositor (ashen_easy.compositor): fog-glow glare -> colour balance
-> RGB S-curve -> HSV -> vignette. Raw frame is saved too, and the
contact sheet proves IBL-off / lights-off / no-compositor toggles.
Quality claim is measured, not asserted: metrics vs upstream
original.jpg (800x450) and vs hero downscaled to 800x450 (fair):
pixels, unique colours, colour entropy, Laplacian sharpness,
saturation, luminance percentiles / dynamic range, edge density.

PREDECLARED BUDGET (declared before running, asserted in JSON):
  HDRI bake (SH + 6-level GGX prefilter)        <= 20 s
  steady hero frame (2nd render, 1920x1080, MSAA 4) <= 90 s
  (shared llvmpipe swarm cell; 1st frame pays shader/shadow compile)
  total wall (bake + 4 frames + comp + sheets)  <= 900 s
  peak RSS (ru_maxrss / VmHWM)                  <= 1500 MiB (1080p llvmpipe buffers + float comp)
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).

Run: xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
  PYTHONDONTWRITEBYTECODE=1 python contrib/ashen_easy/proof_wave18_a14_beauty.py
Preview: same + --width 960 --height 540 --preview (no budget asserts)
"""
import argparse
import json
import math
import os
import resource
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # contrib/
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ashen_core.geometry import box, cylinder, prism, ring, triangles
from ashen_core.renderer import Renderer
from ashen_core.scene import Camera, Material, Mesh, Scene, Sun, Texture
from ashen_easy import compositor as comp_mod
from ashen_easy import wave16_a03_hdri_kelvin as w16
from ashen_easy.textures import EnvironmentTexture

W, H = 1920, 1080
BUDGET_BAKE_S = 20.0
BUDGET_HERO_MEDIAN_S = 90.0
BUDGET_WALL_S = 900.0
BUDGET_RSS_MIB = 1500.0
OUT = HERE / "proof"
ORIGINAL = HERE.parents[1] / "Ashen Core" / "pictures" / "original.jpg"
IST = timezone(timedelta(hours=5, minutes=30))
SUN_DIR = (0.62, 0.55, 0.42)      # toward the low dawn sun, back-right
HDRI = HERE / "proof" / "wave17_external_studio_small_09_1k.hdr"  # CC0, wave17
HDRI_SHA256 = "e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45"
WAVE17_HERO = HERE / "proof" / "wave17_a14_hero_1080p.png"


# ------------------------------------------------------------------ meshes
def smooth_lathe(profile, sides=64):
    """Lathe with smooth normals (core lathe is flat-faceted)."""
    prof = [(float(r), float(z)) for r, z in profile]
    verts, norms, uvs, faces = [], [], [], []
    for i, (r, z) in enumerate(prof):
        r0, z0 = prof[max(i - 1, 0)]
        r1, z1 = prof[min(i + 1, len(prof) - 1)]
        dr, dz = r1 - r0, z1 - z0
        ln = math.hypot(dr, dz) or 1.0
        nr, nz = dz / ln, -dr / ln          # outward profile normal
        if nr < 0 and abs(nz) < 0.2:
            nr, nz = -nr, -nz
        for j in range(sides):
            a = math.tau * j / sides
            verts.append((r * math.cos(a), r * math.sin(a), z))
            n = np.array([nr * math.cos(a), nr * math.sin(a), nz])
            norms.append(tuple(n / (np.linalg.norm(n) or 1)))
            uvs.append((j / sides, i / (len(prof) - 1)))
    for i in range(len(prof) - 1):
        for j in range(sides):
            a = i * sides + j
            b = i * sides + (j + 1) % sides
            faces += [(a, b, b + sides), (a, b + sides, a + sides)]
    ids = np.asarray(faces).ravel()
    return Mesh(np.asarray(verts)[ids], np.asarray(norms)[ids],
                np.asarray(uvs, dtype="f4")[ids])


def sphere(radius, rows=36, sides=64):
    prof = []
    for i in range(rows + 1):
        t = math.pi * i / rows
        prof.append((max(radius * math.sin(t), 0.001),
                     radius * (1 - math.cos(t)) - radius))
    return smooth_lathe(prof, sides=sides)


def ridge(width, depth, seed, peak):
    """Layered mountain ridge strip (flat-shaded, fog does the rest)."""
    rng = np.random.default_rng(seed)
    n = 90
    xs = np.linspace(-width / 2, width / 2, n)
    hs = peak * (0.22 + 0.78 * np.abs(np.sin(xs * 0.075 + seed)) ** 1.6
                 * (0.55 + 0.45 * np.abs(np.sin(xs * 0.23 + seed * 2))))
    hs = np.convolve(hs, [0.25, 0.5, 0.25], mode="same")
    verts, faces = [], []
    for i, x in enumerate(xs):
        verts += [(x, 0, -1.0), (x, depth * 0.45, hs[i]),
                  (x, depth, hs[i] * 0.55)]
    for i in range(n - 1):
        a, b = i * 3, (i + 1) * 3
        faces += [(a, b, b + 1), (a, b + 1, a + 1),
                  (a + 1, b + 1, b + 2), (a + 1, b + 2, a + 2)]
    return triangles(verts, faces)


def crystal(radius, height, sides=6):
    prof = [(radius, 0), (radius * 0.82, height * 0.62),
            (0.02, height)]
    from ashen_core.geometry import lathe
    return lathe(prof, sides=sides)


# ---------------------------------------------------------------- textures
def _tex(arr, ch, space, uv=(1, 1)):
    a = np.clip(arr, 0, 255).astype("u1")
    return Texture(a.shape[1], a.shape[0], a.tobytes(), channels=ch,
                   color_space=space, uv_scale=uv, anisotropy=8)


def _normal_from_height(height, strength=2.0):
    gy, gx = np.gradient(height)
    n = np.dstack([-gx * strength, gy * strength, np.ones_like(height)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return (n * 0.5 + 0.5) * 255


def marble_maps(size=512, uv=(2, 1)):
    y, x = np.mgrid[0:size, 0:size].astype(float)
    rng = np.random.default_rng(11)
    warp = sum(np.sin((x * fx + y * fy) / size * math.tau + p)
               for fx, fy, p in ((3, 1, 0.7), (7, 5, 2.1), (13, 11, 4.0)))
    vein = np.abs(np.sin((x * 0.9 + y * 2.6 + warp * 26) / size * math.pi))
    vein = np.clip(1 - vein * 3.2, 0, 1) ** 2
    grain = rng.random((size, size)) * 14
    base = np.dstack([238 - vein * 105 + grain,
                      233 - vein * 96 + grain,
                      224 - vein * 78 + grain * 0.7])
    height = 0.85 - vein * 0.25 + rng.random((size, size)) * 0.05
    ao = np.full((size, size), 242.0)
    return (_tex(base, 3, "srgb", uv),
            _tex(_normal_from_height(height, 1.2), 3, "linear", uv),
            _tex(ao, 1, "linear", uv))


def stone_maps(size=512, uv=(6, 6), tint=(168, 152, 132)):
    y, x = np.mgrid[0:size, 0:size].astype(float)
    rng = np.random.default_rng(23)
    row = (y // 64).astype(int)
    mortar = ((y % 64) < 4) | (((x + (row % 2) * 64) % 128) < 4)
    noise = rng.random((size, size))
    blotch = 0.5 + 0.5 * np.sin(x / size * 9 + np.sin(y / size * 7) * 2)
    shade = 0.78 + noise * 0.30 + blotch * 0.12
    base = np.dstack([tint[0] * shade, tint[1] * shade,
                      tint[2] * shade])
    base[mortar] = (74, 68, 60)
    height = np.where(mortar, 0.12, 0.72 + noise * 0.28)
    ao = np.where(mortar, 82, 232).astype(float)
    return (_tex(base, 3, "srgb", uv),
            _tex(_normal_from_height(height, 2.4), 3, "linear", uv),
            _tex(ao, 1, "linear", uv))


def basalt_maps(size=512, uv=(3, 3)):
    return stone_maps(size=size, uv=uv, tint=(46, 54, 64))


def ripple_normal(size=256, uv=(13, 13)):
    y, x = np.mgrid[0:size, 0:size].astype(float)
    h = (np.sin(x / size * math.tau * 6 + np.sin(y / size * math.tau * 3) * 2)
         + np.sin(y / size * math.tau * 8 + x / size * 4)) * 0.5
    return _tex(_normal_from_height(h, 0.55), 3, "linear", uv)


# ------------------------------------------------------------------- world
def build_world(out_dir=OUT):
    """External CC0 HDRI (wave17 asset) as IBL env; no procedural env.

    Strength: studio mean radiance ~0.73, peak 526 (softboxes), vs
    wave17 procedural mean ~0.18 -- so strength 0.16 + warm 5200K tint
    lands diffuse near wave17 while softbox speculars stay crisp on
    chrome/gold/glass. Background is NOT drawn (install
    background=False): a studio interior is not a lagoon sky.
    """
    import hashlib
    digest = hashlib.sha256(HDRI.read_bytes()).hexdigest()
    assert digest == HDRI_SHA256, f"CC0 HDRI hash drift: {digest}"
    loaded = w16.hdri_world(str(HDRI), strength=0.16, rotation_deg=35.0,
                            kelvin=5200, background_strength=0.0,
                            diffuse_strength=1.0, specular_strength=1.0,
                            name="studio_small_09_cc0")
    return loaded, HDRI


def rig():
    return [
        w16.kelvin_light("sun", name="dawn_sun_3900k", kelvin=3900,
                         power=2.0, direction=SUN_DIR),
        w16.kelvin_light("area", name="sky_fill_7000k", kelvin=7000,
                         power=130, at=(-9, -8, 9), target=(0, 2, 2),
                         size=(7, 4), cast_shadow=False),
        w16.kelvin_light("spot", name="dome_spot_3200k", kelvin=3200,
                         power=110, at=(7, -7, 10), target=(0, 2.5, 4.6),
                         cone_deg=34, blend=0.6, radius=0.2),
        w16.kelvin_light("point", name="core_2400k", kelvin=2400,
                         power=55, at=(0, 2.5, 4.9), radius=0.3,
                         cast_shadow=False),
        w16.kelvin_light("point", name="lantern_l_2200k", kelvin=2200,
                         power=42, at=(-5.6, -3.4, 2.3), radius=0.12),
        w16.kelvin_light("point", name="lantern_r_2200k", kelvin=2200,
                         power=42, at=(5.6, -3.4, 2.3), radius=0.12),
        w16.kelvin_light("point", name="crystal_6500k", kelvin=6500,
                         power=26, at=(-4.4, 0.4, 1.2), radius=0.15,
                         cast_shadow=False),
    ]


# ------------------------------------------------------------------- scene
def build_scene():
    marble_a, marble_n, marble_ao = marble_maps()
    stone_a, stone_n, stone_ao = stone_maps()
    basalt_a, basalt_n, basalt_ao = basalt_maps()
    marble = Material("#ddd5c6", roughness=0.38, texture=marble_a,
                      normal_map=marble_n, normal_strength=0.7,
                      ao_map=marble_ao)
    stone = Material("#ffffff", roughness=0.88, texture=stone_a,
                     normal_map=stone_n, normal_strength=1.5,
                     ao_map=stone_ao)
    basalt = Material("#ffffff", roughness=0.62, texture=basalt_a,
                      normal_map=basalt_n, normal_strength=1.6,
                      ao_map=basalt_ao)
    gold = Material("#f0b84a", roughness=0.16, metallic=1.0)
    copper = Material("#6e3d22", roughness=0.55, metallic=0.78, grain=0.3)
    chrome = Material("#f4f6f8", roughness=0.05, metallic=1.0)
    dark_metal = Material("#232a33", roughness=0.42, metallic=0.9)
    glass = Material("#8fd8de", roughness=0.08, metallic=0.0,
                     transmission=0.82, ior=1.5, thickness=0.55,
                     attenuation_color="#2fa8b4", double_sided=True)
    sheer = Material("#ffd9b0", roughness=0.6, alpha=0.30,
                     alpha_mode="blend", double_sided=True)
    warm_glow = Material("#2a1503", roughness=0.4, emissive="#ff9a2e",
                         emissive_strength=1.7)
    core_glow = Material("#b35c12", roughness=0.30, metallic=0.6,
                         emissive="#ff7a14", emissive_strength=0.55)
    teal_glow = Material("#04262b", roughness=0.25, emissive="#17e0d0",
                         emissive_strength=1.5)
    crystal_mat = Material("#9fe8e2", roughness=0.12, transmission=0.75,
                           ior=1.55, thickness=0.8,
                           attenuation_color="#1fb8ad",
                           emissive="#0a5a54", emissive_strength=0.55)
    pine = Material("#123c34", roughness=0.95, grain=0.5)
    pine_hi = Material("#1a5244", roughness=0.95, grain=0.5)
    trunk = Material("#3a2a1e", roughness=0.95)
    water = Material("#07303f", roughness=0.06, metallic=0.25,
                     reflection=1.0, normal_map=ripple_normal(),
                     normal_strength=0.42)

    scene = Scene(sun=Sun(direction=SUN_DIR, power=2.45,
                          color=(1.0, 0.72, 0.46)),
                  ambient=0.20, fog=0.0024,
                  horizon=(0.50, 0.34, 0.28), zenith=(0.005, 0.12, 0.38),
                  reflection_z=0.0, surface_time=1.7)
    add = scene.add

    # Water + distant ridges + pine shores
    add(box(240, 240, 0.2), water, position=(0, 30, -0.2),
        casts_shadow=False)
    for (y, peak, seed, col) in ((64, 17, 3, "#5a6f96"),
                                 (48, 12, 7, "#3d5278"),
                                 (36, 8, 13, "#2a3d5c")):
        add(ridge(190, 16, seed, peak),
            Material(col, roughness=0.95, grain=0.35),
            position=(0, y, 0), casts_shadow=False)
    rng = np.random.default_rng(5)
    cone = smooth_lathe([(0.02, 2.6), (0.55, 1.5), (0.95, 0.4),
                         (1.05, 0.0)], sides=20)
    tiers = [smooth_lathe([(0.02, 1.15), (0.62, 0.35), (0.78, 0.0)], sides=18),
             smooth_lathe([(0.02, 1.05), (0.50, 0.30), (0.63, 0.0)], sides=18),
             smooth_lathe([(0.02, 0.95), (0.36, 0.26), (0.46, 0.0)], sides=18)]
    for sx in (-1, 1):
        add(box(17, 26, 0.7), Material("#1c2f2a", roughness=0.95, grain=0.55), position=(sx * 20, 14, -0.42),
            rotation=(0, 0, sx * -8), casts_shadow=False)
        for i in range(17):
            x = sx * (14.5 + rng.random() * 13)
            y = 7 + rng.random() * 19
            s = 0.55 + rng.random() * 0.95
            add(cylinder(0.09, 0.7, sides=8), trunk,
                position=(x, y, 0.2), scale=(s, s, s), casts_shadow=False)
            for ti, tier in enumerate(tiers):
                add(tier, pine_hi if ti == 2 else pine,
                    position=(x, y, 0.45 + ti * 0.78 * s),
                    scale=(s, s, s * 1.15), casts_shadow=False)

    # Island: stepped stone discs + gold inlay rings
    for r, z, h, mat in ((7.4, -0.55, 0.75, basalt), (6.7, 0.2, 0.42, basalt),
                         (6.05, 0.62, 0.30, marble)):
        add(smooth_lathe([(r, 0), (r, h)], sides=72), mat,
            position=(0, 2.5, z))
    add(ring(7.42, 0.035, segments=128, sides=8), warm_glow,
        position=(0, 2.5, 0.02), casts_shadow=False)  # waterline glow
    for r, z in ((6.68, 0.63), (5.2, 0.93)):
        add(ring(r, 0.045, segments=128, sides=10), gold,
            position=(0, 2.5, z), casts_shadow=False)

    # Foreground stepping slabs (leading line) + amber edge lights
    for i in range(7):
        t = i / 6
        x = -4.6 + t * 3.4
        y = -10.5 + t * 7.6
        add(box(2.5 - t * 0.5, 1.25, 0.34), basalt,
            position=(x, y, -0.05 + t * 0.35), rotation=(0, 0, 14))
        add(box(2.5 - t * 0.5, 0.07, 0.07), warm_glow,
            position=(x - 0.16, y - 0.62, 0.16 + t * 0.35),
            rotation=(0, 0, 14), casts_shadow=False)

    # Pavilion: 10 marble columns, entablature, glass drum + dome
    col_profile = [(0.30, 0), (0.30, 0.14), (0.21, 0.30), (0.175, 0.45),
                   (0.175, 3.02), (0.21, 3.22), (0.29, 3.38), (0.29, 3.55)]
    column = smooth_lathe(col_profile, sides=32)
    for i in range(10):
        a = math.tau * i / 10 + math.pi / 10
        x, y = 3.35 * math.cos(a), 2.5 + 3.35 * math.sin(a)
        add(column, marble, position=(x, y, 0.92))
        add(sphere(0.13, rows=18, sides=28), gold,
            position=(x, y, 4.62), casts_shadow=False)
    add(smooth_lathe([(3.85, 0), (3.85, 0.30), (3.62, 0.46)], sides=96),
        marble, position=(0, 2.5, 4.47))
    add(ring(3.86, 0.06, segments=128, sides=10), copper,
        position=(0, 2.5, 4.50), casts_shadow=False)
    # glass drum between columns (open cylinder, mullions over it)
    add(smooth_lathe([(3.18, 0), (3.18, 3.5)], sides=96), glass,
        position=(0, 2.5, 0.95), casts_shadow=False)
    for i in range(20):
        a = math.tau * i / 20
        add(box(0.07, 0.07, 3.5), dark_metal,
            position=(3.19 * math.cos(a), 2.5 + 3.19 * math.sin(a), 0.95),
            casts_shadow=False)
    # sheer alpha curtains on two bays
    for a_deg in (205, 335):
        a = math.radians(a_deg)
        add(box(1.7, 0.03, 2.9), sheer,
            position=(3.05 * math.cos(a), 2.5 + 3.05 * math.sin(a), 1.15),
            rotation=(0, 0, a_deg + 90), casts_shadow=False)
    # inner plinth + glowing core + orbiting gold ring
    add(smooth_lathe([(1.25, 0), (1.25, 0.35), (0.95, 0.62)], sides=64),
        basalt, position=(0, 2.5, 0.92))
    add(cylinder(0.16, 1.5, sides=24), dark_metal, position=(0, 2.5, 1.5))
    add(sphere(0.72, rows=40, sides=64), core_glow, position=(0, 2.5, 3.35),
        casts_shadow=False)
    add(ring(1.25, 0.05, segments=110, sides=12), gold,
        position=(0, 2.5, 3.35), rotation=(72, 0, 24), casts_shadow=False)
    add(ring(1.5, 0.035, segments=110, sides=12), copper,
        position=(0, 2.5, 3.35), rotation=(104, 0, -30),
        casts_shadow=False)
    for rz, rr in ((3.35, 0.74), (3.02, 0.62), (3.68, 0.62)):
        add(ring(rr, 0.028, segments=80, sides=8), dark_metal,
            position=(0, 2.5, rz), casts_shadow=False)  # core latitude form
    # copper roof cone (curved lathe) over dome ring + glass dome + finial
    add(smooth_lathe([(3.95, 0), (3.55, 0.42), (2.6, 0.95), (1.5, 1.32),
                      (0.55, 1.52), (0.30, 1.58)], sides=96), copper,
        position=(0, 2.5, 4.93))
    add(ring(2.62, 0.05, segments=110, sides=10), gold,
        position=(0, 2.5, 5.88), casts_shadow=False)
    add(ring(3.94, 0.07, segments=128, sides=10), gold,
        position=(0, 2.5, 4.96), casts_shadow=False)
    for rr, rz in ((3.30, 5.50), (1.50, 6.26)):
        add(ring(rr, 0.022, segments=120, sides=8), copper,
            position=(0, 2.5, rz), casts_shadow=False)  # roof contour rings
    add(sphere(1.05, rows=36, sides=64), glass, position=(0, 2.5, 6.55),
        scale=(1, 1, 0.82), casts_shadow=False)
    add(sphere(0.34, rows=28, sides=48), core_glow, position=(0, 2.5, 6.62),
        casts_shadow=False)
    add(cylinder(0.045, 1.15, sides=12), gold, position=(0, 2.5, 7.25))
    add(sphere(0.17, rows=24, sides=40), chrome, position=(0, 2.5, 8.5),
        casts_shadow=False)

    # Copper sail fins behind pavilion
    sail = prism([(-0.12, 0), (0.55, 0.4), (0.95, 2.4), (0.72, 4.6),
                  (0.05, 6.1), (-0.28, 4.2), (-0.30, 1.6)], 0.14)
    for sx, rz in ((-1, -13), (1, 13)):
        add(sail, copper, position=(sx * 6.1, 6.4, 0.1),
            rotation=(0, sx * 18, rz))
        add(box(1.3, 1.1, 0.55), basalt, position=(sx * 6.1, 6.4, -0.1))

    # Lanterns: dark posts, warm glass heads, gold caps
    for sx in (-1, 1):
        for (lx, ly, lh) in ((5.6, -3.4, 2.3), (6.9, 1.8, 2.7)):
            x = sx * lx
            add(cylinder(0.07, lh, sides=14), dark_metal,
                position=(x, ly, -0.1))
            add(box(0.34, 0.34, 0.46), warm_glow,
                position=(x, ly, lh - 0.05), casts_shadow=False)
            add(smooth_lathe([(0.38, 0), (0.05, 0.34)], sides=4), gold,
                position=(x, ly, lh + 0.5), rotation=(0, 0, 45))
            add(cylinder(0.30, 0.30, sides=24), basalt,
                position=(x, ly, -0.25))

    # Crystal clusters + ornament spheres + floating orbs
    for (cx, cy) in ((-4.6, -0.6), (4.7, -0.2), (-5.3, 4.6), (5.4, 5.0)):
        for k, (dx, dy, h, tilt) in enumerate(
                ((0, 0, 1.5, 6), (0.42, 0.15, 1.0, 18),
                 (-0.38, 0.22, 0.8, -15), (0.12, -0.4, 0.62, 24))):
            add(crystal(0.20 - k * 0.03, h), crystal_mat,
                position=(cx + dx, cy + dy, 0.55),
                rotation=(tilt, tilt * 0.6, k * 40), casts_shadow=False)
    for (x, y, r, mat) in ((-3.1, -2.2, 0.42, chrome), (3.2, -2.0, 0.36, gold),
                           (-2.2, -3.1, 0.27, copper), (2.4, -3.2, 0.30, chrome)):
        add(cylinder(r * 0.8, 0.5, sides=28), basalt, position=(x, y, 0.0))
        add(sphere(r, rows=36, sides=56), mat, position=(x, y, 0.5 + r))
    for i in range(8):
        a = i * 2.39996
        r = 4.6 + (i % 4) * 0.9
        add(sphere(0.045 + (i % 3) * 0.015, rows=12, sides=16),
            teal_glow if i % 2 else warm_glow,
            position=(r * math.cos(a), 2.5 + r * math.sin(a) * 0.8,
                      0.9 + (i % 4) * 0.45), casts_shadow=False)
    camera = Camera.look_at((-4.6, -16.2, 3.7), (0.35, 2.4, 3.05), fov=40)
    return scene, camera


# -------------------------------------------------------------- compositor
def compositor_chain(img):
    """Glare + balance + S-curve + HSV + vignette (uint8 -> uint8)."""
    return comp_mod.comp(img, [
        comp_mod.glare(glare_type="bloom", strength=0.34, radius=6,
                       threshold=0.62),
        comp_mod.color_balance(temperature=0.0, saturation=1.0,
                               contrast=1.04, lift=(0.010, 0.008, 0.014)),
        comp_mod.rgb_curves(master=[(0, 0.012), (0.25, 0.235),
                                    (0.55, 0.575), (0.82, 0.855), (1, 1)]),
        comp_mod.hue_saturation_value(saturation=1.02, value=1.04),
        comp_mod.vignette(strength=0.25, radius=0.68, softness=0.6),
    ], clamp=True)


# ----------------------------------------------------------------- metrics
def image_metrics(img):
    a = np.asarray(img).astype(np.float64)
    lum = a @ np.array([0.2126, 0.7152, 0.0722])
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0)
    lap = (-4 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1]
           + lum[1:-1, :-2] + lum[1:-1, 2:])
    gx = np.abs(np.diff(lum, axis=1))
    hist = np.histogram(lum, bins=64, range=(0, 255))[0].astype(float)
    p = hist / max(hist.sum(), 1)
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    q = np.percentile(lum, [1, 5, 50, 95, 99])
    return {
        "size": [int(a.shape[1]), int(a.shape[0])],
        "pixels": int(a.shape[0] * a.shape[1]),
        "unique_colours": int(len(np.unique(
            np.asarray(img).reshape(-1, 3), axis=0))),
        "luminance_entropy_bits": round(entropy, 3),
        "laplacian_variance": round(float(lap.var()), 2),
        "mean_saturation": round(float(sat.mean()), 4),
        "edge_density_gt12": round(float((gx > 12).mean()), 4),
        "luminance_p1_p5_p50_p95_p99": [round(float(v), 1) for v in q],
        "dynamic_range_p99_p1": round(float(q[4] - q[0]), 1),
        "clipped_frac": round(float((mx >= 254).mean()), 4),
        "black_frac": round(float((mx <= 4).mean()), 4),
        "mean_rgb": [round(float(v), 1) for v in a.reshape(-1, 3).mean(0)],
    }


def diff_stats(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"changed_px_gt8": int((d.max(axis=2) > 8).sum()),
            "changed_frac_gt8": round(float((d.max(axis=2) > 8).mean()), 4),
            "mean_abs_diff": round(float(d.mean()), 2)}


def peak_rss_mib():
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                mib = max(mib, int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(mib, 1)


def _font(size=26):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)


def contact_sheet(tiles, path, cols=2, tile_w=880):
    rows = math.ceil(len(tiles) / cols)
    th = int(tile_w * tiles[0][1].shape[0] / tiles[0][1].shape[1])
    sheet = Image.new("RGB", (cols * tile_w, rows * (th + 44)), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(tiles):
        x, y = (i % cols) * tile_w, (i // cols) * (th + 44)
        sheet.paste(Image.fromarray(img).resize((tile_w, th)), (x, y + 44))
        draw.text((x + 14, y + 10), label, fill=(240, 240, 240),
                  font=_font(24))
    sheet.save(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=W)
    ap.add_argument("--height", type=int, default=H)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    width, height = args.width, args.height
    OUT.mkdir(exist_ok=True)
    started = datetime.now(IST)
    t_wall = time.perf_counter()

    world, hdr_path = build_world()
    t0 = time.perf_counter()
    baked = world.bake()
    bake_s = time.perf_counter() - t0

    # Core whole-frame memo key does not cover installed IBL/lights
    # program state, so toggle renders would serve the cached hero;
    # disable it for honest toggle + steady-frame timing proof.
    os.environ["ASHEN_FRAME_CACHE"] = "0"
    scene, camera = build_scene()
    lights = rig()
    frames, times = {}, {}
    with Renderer(width, height, shadow_size=2048, samples=4) as renderer:
        device = renderer.device
        with w16.install(renderer, world, lights, shadows=True,
                         background=False) as handle:
            for name in ("hero_raw", "hero_raw2"):
                t0 = time.perf_counter()
                frames[name] = renderer.render(scene, camera)
                times[name] = time.perf_counter() - t0
            handle.set_ibl(False)
            frames["ibl_off"] = renderer.render(scene, camera)
            handle.set_ibl(True)
            handle.set_lights_enabled(False)
            frames["lights_off"] = renderer.render(scene, camera)
            handle.set_lights_enabled(True)
    raw = frames["hero_raw"]
    deterministic = bool(np.array_equal(raw, frames.pop("hero_raw2")))
    t0 = time.perf_counter()
    hero = compositor_chain(raw)
    comp_s = time.perf_counter() - t0
    ibl_off = frames["ibl_off"]
    lights_off = frames["lights_off"]

    suffix = "_preview" if args.preview else "_1080p"
    hero_path = OUT / f"wave18_a14_hero{suffix}.png"
    raw_path = OUT / f"wave18_a14_raw{suffix}.png"
    Image.fromarray(hero).save(hero_path)
    Image.fromarray(raw).save(raw_path)
    contact = contact_sheet(
        [("HERO 1080p  PBR+CC0 HDRI IBL+compositor", hero),
         ("RAW (no compositor)", raw),
         ("IBL OFF raw (CC0 HDRI proof)", ibl_off),
         ("LIGHTS OFF raw (Kelvin rig proof)", lights_off)],
        OUT / f"wave18_a14_contact{suffix}.png")
    original = np.asarray(Image.open(ORIGINAL).convert("RGB"))
    vs = contact_sheet(
        [("UPSTREAM original.jpg 800x450", original),
         ("WAVE18 A14 hero (downscaled tile)", hero)],
        OUT / f"wave18_a14_vs_original{suffix}.png", cols=1, tile_w=1100)

    hero_small = np.asarray(Image.fromarray(hero).resize((800, 450),
                                                         Image.LANCZOS))
    wave17 = np.asarray(Image.open(WAVE17_HERO).convert("RGB")) \
        if WAVE17_HERO.exists() else None
    wave17_small = np.asarray(Image.fromarray(wave17).resize(
        (800, 450), Image.LANCZOS)) if wave17 is not None else None
    m_hero, m_orig = image_metrics(hero), image_metrics(original)
    m_small = image_metrics(hero_small)
    beats = {
        "pixels_x": round(m_hero["pixels"] / m_orig["pixels"], 2),
        "unique_colours_hero_gt_original":
            m_hero["unique_colours"] > m_orig["unique_colours"],
        "unique_colours_at_800x450_gt_original":
            m_small["unique_colours"] > m_orig["unique_colours"],
        "entropy_at_800x450_gt_original":
            m_small["luminance_entropy_bits"] > m_orig["luminance_entropy_bits"],
        "sharpness_at_800x450_gt_original":
            m_small["laplacian_variance"] > m_orig["laplacian_variance"],
        "saturation_at_800x450_gt_original":
            m_small["mean_saturation"] > m_orig["mean_saturation"],
        "dynamic_range_at_800x450_gt_original":
            m_small["dynamic_range_p99_p1"] > m_orig["dynamic_range_p99_p1"],
        "edge_density_at_800x450_gt_original":
            m_small["edge_density_gt12"] > m_orig["edge_density_gt12"],
    }
    hero_median = statistics.median(
        [times["hero_raw2"]])
    wall_s = time.perf_counter() - t_wall
    finished = datetime.now(IST)
    freeze = finished.replace(hour=8, minute=0, second=0, microsecond=0)
    if freeze <= started:
        freeze += timedelta(days=1)
    checks = {
        "hero_is_1080p": [width, height] == [1920, 1080],
        "deterministic_repeat": deterministic,
        "ibl_toggle_moves_pixels": diff_stats(raw, ibl_off)["changed_frac_gt8"] > 0.05,
        "lights_toggle_moves_pixels": diff_stats(raw, lights_off)["changed_frac_gt8"] > 0.05,
        "compositor_moves_pixels": diff_stats(hero, raw)["changed_frac_gt8"] > 0.05,
        "not_clipped_out": m_hero["clipped_frac"] < 0.05,
        "not_black": m_hero["black_frac"] < 0.10,
        "beats_original_majority": sum(
            v for k, v in beats.items() if isinstance(v, bool)) >= 5,
        "finished_before_0800_ist": finished < freeze,
    }
    budget = {
        "bake_s": round(bake_s, 3), "bake_budget_s": BUDGET_BAKE_S,
        "hero_frame_times_s": {k: round(v, 3) for k, v in times.items()},
        "hero_median_s": round(hero_median, 3),
        "hero_median_budget_s": BUDGET_HERO_MEDIAN_S,
        "compositor_s": round(comp_s, 3),
        "wall_s": round(wall_s, 3), "wall_budget_s": BUDGET_WALL_S,
        "peak_rss_mib": peak_rss_mib(), "rss_budget_mib": BUDGET_RSS_MIB,
    }
    budget_ok = (bake_s <= BUDGET_BAKE_S and hero_median <= BUDGET_HERO_MEDIAN_S
                 and wall_s <= BUDGET_WALL_S
                 and budget["peak_rss_mib"] <= BUDGET_RSS_MIB)
    report = {
        "wave": "wave18_a14_beauty_hero",
        "scene": "Aurora glass pavilion on a dawn lagoon (unseen)",
        "started_ist": started.isoformat(), "finished_ist": finished.isoformat(),
        "freeze_0800_ist": freeze.isoformat(),
        "device": device, "objects": len(scene.objects),
        "lights": w16.power_report(lights), "world": world.to_dict(),
        "ibl_stats": baked.stats, "hdr_file": str(hdr_path),
        "compositor": ["glare fog_glow", "color_balance", "rgb_curves",
                       "hue_saturation_value", "vignette"],
        "external_hdri": {"file": str(HDRI), "sha256": HDRI_SHA256,
                          "licence": "CC0 1.0 (Poly Haven Studio Small 09)",
                          "licence_record": "proof/wave17_external_LICENSE.md",
                          "use": "IBL diffuse+specular only, background=False"},
        "metrics": {"hero_1080p": m_hero, "hero_at_800x450": m_small,
                    "upstream_original": m_orig,
                    "wave17_hero_1080p": image_metrics(wave17) if wave17 is not None else None,
                    "wave17_at_800x450": image_metrics(wave17_small) if wave17_small is not None else None},
        "beats_original": beats,
        "diffs": {"hero_vs_raw": diff_stats(hero, raw),
                  "raw_vs_ibl_off": diff_stats(raw, ibl_off),
                  "raw_vs_lights_off": diff_stats(raw, lights_off)},
        "checks": checks, "budget": budget, "budget_ok": budget_ok,
        "files": [str(hero_path), str(raw_path), str(contact), str(vs)],
        "honest_limits": [
            "Beauty is judged by eye; metrics are supporting evidence, "
            "not a substitute for looking at the hero PNG.",
            "HDRI is the external CC0 Poly Haven Studio Small 09 "
            "(wave17 asset, hash in JSON) used for IBL/reflections "
            "only; background=False, sky is the core gradient -- a "
            "studio interior is not drawn as the lagoon sky.",
            "Glass is core screen-space transmission, not ray-traced "
            "refraction; water is planar reflection + normal ripple.",
            "llvmpipe software GL timing; a real GPU will differ.",
        ],
    }
    json_path = OUT / f"wave18_a14_proof{suffix}.json"
    json_path.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({"hero": str(hero_path), "contact": str(contact),
                      "vs_original": str(vs), "json": str(json_path),
                      "checks": checks, "beats": beats,
                      "budget": budget, "budget_ok": budget_ok,
                      "metrics_hero": m_hero, "metrics_original": m_orig,
                      "metrics_hero_800": m_small}, indent=2))
    if not args.preview and not (all(checks.values()) and budget_ok):
        raise SystemExit("wave18_a14 checks/budget FAILED (see JSON)")


if __name__ == "__main__":
    main()
