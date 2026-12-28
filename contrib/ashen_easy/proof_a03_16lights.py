"""A03 proof: 16 lights + full shadow atlas, unseen hero scene, 1080p GL.

Scene (new, not a prior proof): "crystal observatory" -- standing torus
ring + orb, column arc, cones, pedestal spheres, steps, vase, prism on
dark ground, near-white materials so the 16 coloured lights paint it.
Wave14 composition leg (same 1920x1080 frame, ADVANCED-BAR criterion 5):
stone PBR maps (albedo + tangent normal + AO) on steps/columns/prisms,
a transmission-glass sphere with an emissive core in front, an emissive
ring inside the silver torus + emissive bars, 240 instanced scatter
crystals sharing one mesh, AgX view transform in the surface shader
(color_management.patch_agx_fragment) and a compositor grade
(glare bloom -> color_balance -> rgb_curves -> vignette) on top.
Hero + shadows-off both go through AgX + grade, so the shadow-pixel
diff is like-for-like; the ungraded AgX frame is saved too.

PREDECLARED BUDGET (declared here before running, asserted below):
  hero frame median (of 5, 1920x1080, samples=4, llvmpipe) <= 20 s
  total wall (scene + all renders + LOO + 2 grades)         <= 420 s
  peak RSS (ru_maxrss / VmHWM)                              <= 900 MiB

Rig = the uniform-array maximum, every light type, atlas exactly full:
  1 sun (stock Core shadow map, 0 atlas tiles)
  1 point (6 cube-face tiles) + 5 spots (5) + 5 areas/PCSS (5) = 16/16
  2 fill points + 2 rim spots with cast_shadow=False (opt-out, not dropped)
Honest limit: 16 lights cannot ALL atlas-shadow when a point is present
(point alone takes 6 of 16 tiles); 11 atlas-shadow + sun stock-shadow +
4 unshadowed fills is the fullest all-types rig. dropped must be [].

Renders hero (1920x1080, shadows on), same frame shadows-off (diff =
shadow pixels), atlas depth panel, and a 480x270 leave-one-out pass
proving each of the 16 lights changes pixels. Median hero frame time
over 5 renders after warmup. Writes proof/proof_a03_* + JSON, exit 1
on any failed check.

Run: xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
  PYTHONDONTWRITEBYTECODE=1 python contrib/ashen_easy/proof_a03_16lights.py
"""
import json
import math
import resource
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # contrib/
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ashen_core.geometry import box as core_box, lathe
from ashen_core.output import save_png
from ashen_core.renderer import Renderer
from ashen_core.scene import Camera, Material, Texture
from ashen_easy import color_management, compositor
from ashen_easy.multilight import (install_multilight, normalize_lights,
                                   stock_shaders)
from ashen_easy.scene_easy import EasyScene
from ashen_easy.shadow_atlas import plan_atlas

W, H = 1920, 1080
BUDGET_HERO_MEDIAN_S = 20.0
BUDGET_WALL_S = 420.0
BUDGET_RSS_MIB = 900.0
SCATTER_COUNT = 240
OUT = HERE / "proof"
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)


def build_scene():
    easy = EasyScene(lighting="dramatic", ground="#454b58", ground_size=70,
                     camera="hero", target=(0, 0, 1.2), distance=11)
    # stepped plinth
    easy.box(size=(7.6, 4.6, 0.35), at=(0, 0.6, 0), color="grey")
    easy.box(size=(6.2, 3.6, 0.35), at=(0, 0.7, 0.35), color="white")
    easy.box(size=(4.8, 2.8, 0.35), at=(0, 0.8, 0.7), color="grey")
    # standing ring + orb (hero centre)
    easy.torus(radius=1.55, tube=0.26, at=(0, 1.5, 2.35), rotate=(90, 0, 0),
               material="silver")
    easy.sphere(radius=0.62, sides=64, at=(0, 1.5, 2.05), color="white",
                material="glossy")
    easy.cylinder(radius=0.16, height=1.05, at=(0, 1.5, 1.05),
                  material="gold")
    # column arc behind
    for i, x in enumerate((-4.4, -2.7, 2.7, 4.4)):
        easy.column(radius=0.30, sides=40, height=3.1 + 0.35 * (i % 2),
                    at=(x, 2.6, 0), color="white")
    easy.column(radius=0.34, sides=40, height=4.3, at=(-5.6, 1.2, 0), color="grey")
    easy.column(radius=0.34, sides=40, height=4.3, at=(5.6, 1.2, 0), color="grey")
    # cones + prism flanks
    easy.cone(radius=0.85, height=2.4, sides=56, at=(-3.6, -0.6, 0), color="white",
              material="plastic")
    easy.cone(radius=0.85, height=2.4, sides=56, at=(3.6, -0.6, 0), color="white",
              material="plastic")
    easy.prism(size=(1.7, 1.1, 1.5), at=(-2.2, 2.9, 0), color="grey")
    easy.prism(size=(1.7, 1.1, 1.5), at=(2.2, 2.9, 0), color="grey")
    # pedestal spheres front (shadow casters into the light pools)
    for x, r, mat in ((-2.5, 0.52, "glossy"), (2.5, 0.52, "metal"),
                      (-1.15, 0.36, "copper"), (1.15, 0.36, "gold")):
        easy.box(size=(0.62, 0.62, 0.8), at=(x, -1.7, 0), color="grey")
        easy.sphere(radius=r, sides=56, at=(x, -1.7, 0.8), color="white", material=mat)
    easy.vase(radius=0.42, height=1.35, sides=48, at=(-4.7, -1.9, 0), color="white",
              material="glossy")
    easy.vase(radius=0.42, height=1.35, sides=48, at=(4.7, -1.9, 0), color="white",
              material="glossy")
    easy.sphere(radius=0.45, sides=56, at=(0, -2.6, 0), color="white",
                material="mirror")
    scene, _cam = easy.build()
    scene.ambient = 0.03
    scene.zenith = (0.015, 0.025, 0.08)
    scene.horizon = (0.09, 0.07, 0.13)
    scene.fog = 0.0
    composition = add_composition(scene)
    camera = Camera.look_at((0.0, -10.6, 4.9), (0.0, 0.5, 1.55), fov=42)
    return scene, camera, composition


def stone_maps(size=256):
    """Brick albedo + matching tangent normal + AO (procedural, seeded)."""
    y, x = np.mgrid[0:size, 0:size].astype(float)
    row = (y // 32).astype(int)
    mortar = ((y % 32) < 3) | (((x + (row % 2) * 32) % 64) < 3)
    noise = np.random.default_rng(11).random((size, size)) * 0.25
    height = np.where(mortar, 0.15, 0.75 + noise)
    base = np.dstack([np.where(mortar, 74, 158 + noise * 110),
                      np.where(mortar, 70, 136 + noise * 85),
                      np.where(mortar, 66, 118 + noise * 65)]).clip(0, 255)
    gy, gx = np.gradient(height)
    normal = np.dstack([-gx * 2.2, gy * 2.2, np.ones_like(height)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    ao = np.where(mortar, 85, 238).astype(float)
    tex = lambda arr, ch, space: Texture(  # noqa: E731
        size, size, arr.astype("u1").tobytes(), channels=ch,
        color_space=space, uv_scale=(3, 3))
    return (tex(base, 3, "srgb"), tex((normal * 0.5 + 0.5) * 255, 3, "linear"),
            tex(ao, 1, "linear"))


def add_composition(scene):
    """PBR maps / glass / emissive / instanced scatter, in the same frame.

    Object order from EasyScene.build(): 0 ground, 1-3 steps, 4 torus,
    5 orb, 6 stem, 7-12 columns, 13-14 cones, 15-16 prisms, then
    pedestals/spheres/vases, last = front mirror sphere.
    """
    albedo, normal, ao = stone_maps()
    stone = Material("#ffffff", roughness=0.92, texture=albedo,
                     normal_map=normal, normal_strength=1.6,
                     ao_map=ao, ao_strength=1.0)
    pbr_objects = 0
    for index in (1, 2, 3, 7, 8, 9, 10, 11, 12, 15, 16):
        scene.objects[index].material = stone
        pbr_objects += 1
    # Front sphere becomes transmission glass with an emissive core.
    glass = scene.objects[-1]
    glass.material = Material("#ffffff", roughness=0.06, transmission=1.0,
                              ior=1.5, thickness=1.1,
                              attenuation_color="#bfe8ff")
    glass.casts_shadow = False
    orb_mesh = scene.objects[5].mesh
    scene.add(orb_mesh,
              Material("#1a0d02", roughness=0.4, emissive="#ff6a00",
                       emissive_strength=2.4),
              position=(0, -2.6, 0.45), scale=0.48, casts_shadow=False)
    # Emissive ring inside the silver torus + two emissive bars.
    scene.add(scene.objects[4].mesh,
              Material("#02141a", roughness=0.3, emissive="#19d3ff",
                       emissive_strength=2.6),
              position=(0, 1.5, 2.35), rotation=(90, 0, 24), scale=0.70,
              casts_shadow=False)
    bar = core_box(0.12, 0.12, 2.6)
    for sx, glow in ((-3.05, "#ffd23d"), (3.05, "#7dff5e")):
        scene.add(bar, Material("#111111", emissive=glow,
                                emissive_strength=2.0),
                  position=(sx, 1.9, 0.1), casts_shadow=False)
    # Instanced scatter: 240 crystals, ONE shared mesh, 3 materials.
    crystal = lathe([(0.10, 0.0), (0.055, 0.38), (0.001, 0.78)], sides=8)
    crystal_mats = [
        Material("#0b2b33", roughness=0.25, emissive="#19d3ff",
                 emissive_strength=0.55),
        Material("#241038", roughness=0.3, emissive="#8b3dff",
                 emissive_strength=0.45),
        Material("#33200b", roughness=0.35, metallic=0.4,
                 emissive="#ff9a3d", emissive_strength=0.35),
    ]
    rng = np.random.default_rng(20261228)
    placed = 0
    while placed < SCATTER_COUNT:
        x = float(rng.uniform(-7.6, 7.6))
        y = float(rng.uniform(-4.6, 4.6))
        if abs(x) < 4.3 and -2.1 < y < 3.4:
            continue                    # keep the plinth clear
        scene.add(crystal, crystal_mats[placed % 3], position=(x, y, 0.0),
                  rotation=(float(rng.uniform(-14, 14)),
                            float(rng.uniform(-14, 14)),
                            float(rng.uniform(0, 360))),
                  scale=float(rng.uniform(0.45, 1.5)), casts_shadow=True)
        placed += 1
    emissive_objects = sum(
        1 for o in scene.objects
        if o.material.emissive_strength > 0
        and o.material.emissive.lower() not in ("#000000", "black"))
    return {"pbr_map_objects": pbr_objects,
            "pbr_maps": ["albedo", "normal", "ao"],
            "glass_transmission_objects": sum(
                1 for o in scene.objects if o.material.transmission >= 0.9),
            "emissive_objects": emissive_objects,
            "scatter_instances": SCATTER_COUNT,
            "scatter_shared_mesh_objects": sum(
                1 for o in scene.objects if o.mesh is crystal),
            "scatter_materials": len(crystal_mats)}


def peak_rss_mib():
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                mib = max(mib, int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(mib, 1)


def apply_grade(frame_uint8):
    """Compositor grade: glare bloom -> balance -> curves -> vignette."""
    img = frame_uint8.astype(np.float64) / 255.0
    out = compositor.comp(img, [
        compositor.glare(glare_type="bloom", strength=0.5, radius=18,
                         threshold=0.72, soft_knee=0.25, mode="screen"),
        compositor.color_balance(temperature=0.2, saturation=1.08,
                                 contrast=1.04),
        compositor.rgb_curves(master=[(0.0, 0.0), (0.25, 0.23),
                                      (0.75, 0.78), (1.0, 1.0)]),
        compositor.vignette(strength=0.35, radius=0.55, softness=0.5),
    ], clamp=True)
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def rig():
    """16 lights: 1 sun + 1 shadow point + 5 shadow spots + 5 shadow
    areas (16/16 tiles) + 2 fill points + 2 rim spots (cast_shadow=False)."""
    return [
        {"type": "sun", "name": "moon_sun", "direction": (-0.45, -0.35, 0.82),
         "power": 0.2, "color": (1.0, 0.82, 0.60)},
        {"type": "point", "name": "magenta_point", "position": (-3.4, -2.6, 2.6),
         "power": 23.1, "color": (1.0, 0.10, 0.45), "radius": 0.14},
        {"type": "spot", "name": "cyan_spot", "position": (4.6, -3.2, 4.6),
         "target": (1.4, 0.2, 0.4), "cone_deg": 52, "blend": 0.5,
         "power": 82.5, "color": (0.05, 0.55, 1.0), "radius": 0.12},
        {"type": "spot", "name": "amber_spot", "position": (-5.2, 0.5, 5.2),
         "target": (-2.0, 1.2, 0.8), "cone_deg": 46, "blend": 0.55,
         "power": 71.5, "color": (1.0, 0.55, 0.10), "radius": 0.12},
        {"type": "spot", "name": "green_spot", "position": (5.4, 1.8, 3.4),
         "target": (3.2, 1.6, 0.2), "cone_deg": 48, "blend": 0.5,
         "power": 60.5, "color": (0.15, 1.0, 0.35), "radius": 0.12},
        {"type": "spot", "name": "violet_spot", "position": (0.0, 5.6, 6.0),
         "target": (0.0, 1.4, 1.6), "cone_deg": 44, "blend": 0.6,
         "power": 93.5, "color": (0.55, 0.25, 1.0), "radius": 0.12},
        {"type": "spot", "name": "red_spot", "position": (-1.8, -5.4, 3.0),
         "target": (-1.6, -0.8, 0.3), "cone_deg": 40, "blend": 0.5,
         "power": 49.5, "color": (1.0, 0.12, 0.08), "radius": 0.12},
        {"type": "area", "name": "soft_top", "position": (0.0, -3.6, 6.4),
         "target": (0.0, 0.6, 1.0), "width": 4.2, "height": 2.0,
         "power": 14.3, "color": (0.75, 0.85, 1.0)},
        {"type": "area", "name": "pink_left", "position": (-6.2, -2.2, 3.2),
         "target": (-2.4, 0.4, 0.8), "width": 2.6, "height": 1.6,
         "power": 11.0, "color": (1.0, 0.35, 0.70)},
        {"type": "area", "name": "teal_right", "position": (6.2, -2.2, 3.2),
         "target": (2.4, 0.4, 0.8), "width": 2.6, "height": 1.6,
         "power": 11.0, "color": (0.10, 0.90, 0.80)},
        {"type": "area", "name": "gold_back", "position": (-3.0, 5.2, 4.2),
         "target": (-1.2, 1.6, 1.2), "width": 3.0, "height": 1.8,
         "power": 12.1, "color": (1.0, 0.72, 0.25)},
        {"type": "area", "name": "blue_back", "position": (3.0, 5.2, 4.2),
         "target": (1.2, 1.6, 1.2), "width": 3.0, "height": 1.8,
         "power": 12.1, "color": (0.25, 0.45, 1.0)},
        {"type": "point", "name": "fill_warm", "position": (2.2, -4.6, 1.6),
         "power": 7.7, "color": (1.0, 0.75, 0.45), "radius": 0.2,
         "cast_shadow": False},
        {"type": "point", "name": "fill_cool", "position": (-2.2, -4.6, 1.6),
         "power": 7.7, "color": (0.55, 0.75, 1.0), "radius": 0.2,
         "cast_shadow": False},
        {"type": "spot", "name": "rim_left", "position": (-6.4, 4.4, 2.4),
         "target": (-3.4, 1.4, 1.4), "cone_deg": 42, "blend": 0.6,
         "power": 44.0, "color": (0.9, 0.95, 1.0), "radius": 0.12,
         "cast_shadow": False},
        {"type": "spot", "name": "rim_right", "position": (6.4, 4.4, 2.4),
         "target": (3.4, 1.4, 1.4), "cone_deg": 42, "blend": 0.6,
         "power": 44.0, "color": (1.0, 0.9, 0.8), "radius": 0.12,
         "cast_shadow": False},
    ]


def frame_stats(img):
    return {
        "size": [int(img.shape[1]), int(img.shape[0])],
        "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
        "mean_rgb": [round(float(v), 1) for v in img.reshape(-1, 3).mean(0)],
        "clipped_frac": round(float((img.max(axis=2) >= 254).mean()), 4),
        "black_frac": round(float((img.max(axis=2) <= 4).mean()), 4),
    }


def atlas_panel(depth, plan, lights):
    img = np.sqrt(np.clip((1.0 - depth) * 6.0, 0, 1))
    rgb = np.stack([img * 255, img * 200, 40 + img * 120], axis=2)
    panel = Image.fromarray(rgb.astype("uint8")).resize((768, 768))
    draw = ImageDraw.Draw(panel)
    scale = 768 / depth.shape[0]
    for tile, (index, face, x, y) in enumerate(plan.tiles):
        name = lights[index]["name"]
        label = f"{name[:9]}:{face}" if face >= 0 else name[:11]
        top = depth.shape[0] - y - plan.tile_size
        box = [x * scale, top * scale, (x + plan.tile_size) * scale - 1,
               (top + plan.tile_size) * scale - 1]
        draw.rectangle(box, outline=(255, 220, 80), width=2)
        draw.text((box[0] + 6, box[1] + 5), label, font=FONT,
                  fill=(255, 240, 180))
    return panel


def main():
    OUT.mkdir(exist_ok=True)
    t_wall = time.perf_counter()
    scene, camera, composition = build_scene()
    lights = rig()
    norm = normalize_lights(lights)
    plan = plan_atlas(lights)
    kinds = {}
    for n in norm:
        kinds[n["kind"]] = kinds.get(n["kind"], 0) + 1

    _vert, stock_frag = stock_shaders()
    agx_frag = color_management.patch_agx_fragment(stock_frag)
    with Renderer(width=W, height=H, shadow_size=1536, samples=4) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        t0 = time.perf_counter()
        stock = renderer.render(scene, camera)
        stock_ms = (time.perf_counter() - t0) * 1000
        with install_multilight(renderer, lights, shadows=True,
                                fragment_shader=agx_frag) as handle:
            hero_agx = renderer.render(scene, camera)      # warmup
            stats = dict(handle.stats)
            depth = handle.atlas.read_depth()
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                hero_agx = renderer.render(scene, camera)
                times.append((time.perf_counter() - t0) * 1000)
            stats = dict(handle.stats)
            shadows_off_agx = renderer.render(scene, camera, shadows=False)
        # Same rig/scene, stock exp/gamma tonemap: AgX on/off diff.
        with install_multilight(renderer, lights, shadows=True,
                                fragment_shader=stock_frag) as handle:
            hero_stock_tonemap = renderer.render(scene, camera)
    hero = apply_grade(hero_agx)
    shadows_off = apply_grade(shadows_off_agx)
    # leave-one-out at 480x270: every light must change pixels
    loo = {}
    with Renderer(width=480, height=270, shadow_size=1024,
                  samples=1) as small:
        with install_multilight(small, lights, shadows=True) as handle:
            base = small.render(scene, camera)
            for i, light in enumerate(lights):
                handle.set_lights(lights[:i] + lights[i + 1:])
                frame = small.render(scene, camera)
                changed = int((np.abs(base.astype(int)
                                       - frame.astype(int)).max(axis=2)
                               > 3).sum())
                loo[light["name"]] = changed
            handle.set_lights(lights)

    save_png(str(OUT / "proof_a03_hero_1080p.png"), hero)
    save_png(str(OUT / "proof_a03_agx_ungraded_1080p.png"), hero_agx)
    save_png(str(OUT / "proof_a03_shadows_off_1080p.png"), shadows_off)
    sheet = Image.new("RGB", (960, 540 + 34 + 768 + 34), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    sheet.paste(Image.fromarray(hero).resize((960, 540)), (0, 0))
    draw.text((10, 546),
              "A03 hero 1920x1080: 16 lights, atlas 16/16, PBR maps, glass,"
              " emissive, 240 scatter, AgX + compositor grade",
              font=FONT, fill=(235, 240, 250))
    sheet.paste(atlas_panel(depth, plan, norm), (96, 574))
    draw.text((10, 574 + 768 + 6),
              "shadow atlas depth 2048px, 16x512px tiles (point faces :0-5)",
              font=FONT, fill=(235, 240, 250))
    sheet.save(OUT / "proof_a03_contact.png")

    diff = shadows_off.astype(int) - hero.astype(int)
    shadow_px = int((diff.mean(axis=2) > 12).sum())
    # atlas occupancy per tile: fraction of texels holding a caster
    occupancy = []
    for _index, _face, x, y in plan.tiles:
        top = plan.atlas_size - y - plan.tile_size
        tile = depth[top:top + plan.tile_size, x:x + plan.tile_size]
        occupancy.append(round(float((tile < 0.999).mean()), 4))
    hero_stats = frame_stats(hero)
    hero_median_s = statistics.median(times) / 1000.0
    wall_s = time.perf_counter() - t_wall
    rss_mib = peak_rss_mib()
    agx_diff = float(np.abs(hero_agx.astype(float)
                            - hero_stock_tonemap.astype(float)).mean())
    grade_diff = float(np.abs(hero.astype(float)
                              - hero_agx.astype(float)).mean())
    checks = {
        "pbr_maps_on_11_objects": composition["pbr_map_objects"] == 11,
        "glass_transmission_in_frame":
            composition["glass_transmission_objects"] >= 1,
        "emissive_objects_ge_4": composition["emissive_objects"] >= 4,
        "scatter_240_shared_mesh":
            composition["scatter_instances"] == SCATTER_COUNT
            and composition["scatter_shared_mesh_objects"] == SCATTER_COUNT,
        "agx_changes_frame": agx_diff > 2.0,
        "compositor_grade_changes_frame": grade_diff > 1.0,
        "hero_median_within_budget": hero_median_s <= BUDGET_HERO_MEDIAN_S,
        "wall_within_budget": wall_s <= BUDGET_WALL_S,
        "peak_rss_within_budget": rss_mib <= BUDGET_RSS_MIB,
        "exactly_16_lights": len(norm) == 16,
        "all_types_present": kinds == {"sun": 1, "point": 3, "spot": 7,
                                       "area": 5},
        "atlas_16_of_16_no_dropped": stats["tiles_used"] == 16
            and stats["capacity"] == 16 and stats["dropped"] == [],
        "11_atlas_shadow_lights": len(stats["shadow_lights"]) == 11,
        "casters_rendered": stats["caster_vertices"] > 5000,
        "hero_1920x1080": hero.shape == (H, W, 3),
        "shadows_darken_gt_20000px": shadow_px > 20000,
        "every_light_contributes_loo_gt_50px": all(v > 50 for v in loo.values()),
        "atlas_tiles_mostly_occupied_ge_14": sum(o > 0.001 for o in occupancy) >= 14,
        "hero_rich_not_black": hero_stats["unique_colours"] > 20000
            and hero_stats["black_frac"] < 0.05,
        "hero_not_blown_out": hero_stats["clipped_frac"] < 0.08,
    }
    report = {
        "scene": "unseen crystal observatory: standing torus+orb, 6 columns, "
                 "2 cones, 2 prisms, 4 pedestal spheres, 2 vases, glass "
                 "sphere + emissive core, emissive ring/bars, stone PBR "
                 "maps, 240 scatter crystals, 3-step plinth, dark ground, "
                 "ambient 0.03; AgX + compositor grade on hero/shadows-off",
        "composition": composition,
        "budget_predeclared": {
            "hero_median_s_max": BUDGET_HERO_MEDIAN_S,
            "wall_s_max": BUDGET_WALL_S, "peak_rss_mib_max": BUDGET_RSS_MIB},
        "peak_rss_mib": rss_mib, "wall_s": round(wall_s, 1),
        "agx_vs_stock_tonemap_mean_abs_diff": round(agx_diff, 2),
        "grade_vs_agx_ungraded_mean_abs_diff": round(grade_diff, 2),
        "hero_agx_ungraded": frame_stats(hero_agx),
        "objects_in_scene": len(scene.objects),
        "lights_total": len(norm), "light_kinds": kinds,
        "lights": [f"{n['kind']}:{n['name']}"
                   + ("" if n["cast_shadow"] else " (no shadow)")
                   for n in norm],
        "atlas": {k: stats[k] for k in ("atlas_size", "tile_size",
                                         "tiles_used", "capacity",
                                         "shadow_lights", "dropped",
                                         "caster_vertices", "atlas_ms")},
        "atlas_tile_occupancy_frac": occupancy,
        "honest_limit": "16 lights cannot all atlas-shadow with a point "
                        "present (point=6/16 tiles): 11 atlas + sun stock "
                        "+ 4 cast_shadow=False fills; dropped=[]",
        "hero": hero_stats,
        "shadow_darkened_px_vs_off": shadow_px,
        "leave_one_out_changed_px_480x270": loo,
        "hero_frame_ms_median_of_5": round(statistics.median(times), 1),
        "hero_frame_ms_all": [round(t, 1) for t in times],
        "stock_1sun_first_frame_ms": round(stock_ms, 1),
        "device": device,
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "proof_a03.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
