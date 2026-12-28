"""Unseen advanced hero: "ember-moth oracle grove", 1920x1080, one frame.

Combines, in a single new scene/camera (not prior proofs):
  * 16-light multilight rig (sun+point+spots+areas, shadow atlas 16/16)
  * Geometry Nodes scatter x2 (crystals + mushrooms) evaluated as graphs,
    instances realised as Core objects at the GN positions/scales
  * SSS (sss_advanced shade_sss, wax/jade/marble presets) shaded over the
    three oracle orbs with chord thickness, backlit by the halo lights
  * Hair groom (soft_hair cap via hair_bsdf.cap_strands) shaded per-point
    by the hair BSDF (shade_strands), drawn aligned on the oracle orb
  * Volumetrics (volumetrics.render): ground fog + two fire bowls
    (CompositeField), composited via transmittance/scattering/emission AOVs
  * Compositor chain (compositor.comp): bloom glare + colour balance +
    RGB curves + vignette at full 1080p

Honest architecture: Core GL renders the 16-light base; SSS/hair/volume are
CPU modules in this repo (not in the GL shader), so they are shaded on the
same camera and layered in float before the compositor. Layer diffs are
measured so every stage must visibly change the frame. Median base frame
time over 5 renders + per-stage seconds in the JSON.

Run: xvfb-run -a env PYTHONPATH="contrib:contrib/ashen_easy:Ashen Core/src" \
  PYTHONDONTWRITEBYTECODE=1 python contrib/ashen_easy/proof_advanced_hero_unseen.py
"""
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE.parents[1] / "Ashen Core" / "src"):
    sys.path.insert(0, str(p))

import compositor as comp_mod          # noqa: E402
import volumetrics as V                 # noqa: E402
from ashen_core.output import save_png  # noqa: E402
from ashen_core.renderer import Renderer  # noqa: E402
from ashen_core.scene import Camera     # noqa: E402
from ashen_easy.geometry_nodes import GeometryNodes  # noqa: E402
from hair_bsdf import cap_strands, hair_material, shade_strands  # noqa: E402
from multilight import install_multilight, normalize_lights  # noqa: E402
from scene_easy import EasyScene        # noqa: E402
from shadow_atlas import plan_atlas     # noqa: E402
from sss_advanced import advanced_sss, shade_sss  # noqa: E402

W, H, FOV = 1920, 1080, 48.0
EYE, TARGET = (0.0, -11.0, 4.6), (0.0, 0.6, 1.7)
OUT = HERE / "proof"
ORBS = [  # centre, radius, preset, anisotropy, scale, light colour
    ((0.0, 0.8, 2.6), 0.85, "wax", 0.6, 2.0, (1.6, 1.05, 0.62)),
    ((-2.3, -1.2, 1.35), 0.45, "jade", 0.35, 1.4, (0.55, 1.35, 1.05)),
    ((2.3, -1.2, 1.35), 0.45, "marble", 0.2, 1.0, (1.25, 0.72, 1.35)),
]


def gn_scatter(name, count, seed, prim, scale_range, avoid):
    """Real GN graph: scatter -> store random scale -> instance_on_points."""
    g = GeometryNodes(name)
    pts = g.scatter(count=count, size=(17.0, 10.0), center=(0.0, 0.3, 0.0),
                    seed=seed, min_distance=0.55, avoid=avoid)
    pts = g.store_attribute(pts, name="scale", random=scale_range, seed=seed + 1)
    out = g.instance_on_points(pts, prim(g), scale_attribute="scale",
                               rotation_z=(0, 360), seed=seed + 2)
    geo = g.evaluate(out)
    return [(i.position, float(i.attributes.get("scale", 1.0)))
            for i in geo.instances]


def build_scene():
    crystals = gn_scatter(
        "crystals", 90, 17,
        lambda g: g.cone(radius=0.10, height=0.62, color="#37e0c8"),
        (0.6, 1.9), [(0.0, 0.6, 3.4), (-3.1, -2.6, 1.0), (3.1, -2.6, 1.0)])
    shrooms = gn_scatter(
        "mushrooms", 70, 29,
        lambda g: g.join(g.cylinder(radius=0.045, height=0.22, color="#e8dcc8"),
                         g.transform(g.cone(radius=0.16, height=0.16,
                                            color="#ff8a5c"),
                                     translate=(0, 0, 0.20))),
        (0.7, 1.7), [(0.0, 0.6, 3.1), (-3.1, -2.6, 0.9), (3.1, -2.6, 0.9)])

    easy = EasyScene(lighting="dramatic", ground="#1c2b2e", ground_size=80,
                     camera="hero", target=TARGET, distance=11)
    # stepped plinth + pedestal
    easy.box(size=(8.4, 5.2, 0.35), at=(0, 0.7, 0), color="#2c3a40")
    easy.box(size=(6.6, 4.2, 0.35), at=(0, 0.7, 0.35), color="#3d4c52")
    easy.box(size=(4.8, 3.2, 0.35), at=(0, 0.7, 0.7), color="#2c3a40")
    easy.cylinder(radius=0.55, height=0.75, sides=48, at=(0, 0.8, 1.05),
                  color="#54443a", material="glossy")
    # oracle orb (SSS wax) + halo torus + finial
    easy.sphere(radius=0.85, sides=72, at=(0, 0.8, 1.75), color="#f3e2c8",
                material="glossy")
    easy.torus(radius=1.72, tube=0.09, at=(0, 1.15, 2.62), rotate=(90, 0, 0),
               material="gold")
    easy.torus(radius=1.45, tube=0.045, at=(0, 1.15, 2.62), rotate=(90, 0, 18),
               material="copper")
    easy.sphere(radius=0.17, sides=40, at=(0, 1.15, 4.42), material="gold")
    # side SSS orbs on pedestals
    for x, col in ((-2.3, "#bfe8d8"), (2.3, "#e6d8f0")):
        easy.box(size=(0.72, 0.72, 0.9), at=(x, -1.2, 0), color="#33424a")
        easy.sphere(radius=0.45, sides=56, at=(x, -1.2, 0.9), color=col,
                    material="glossy")
    # columns + caps
    for x, h in ((-5.4, 4.6), (-3.5, 3.6), (3.5, 3.6), (5.4, 4.6)):
        easy.column(radius=0.32, sides=40, height=h, at=(x, 2.4, 0),
                    color="#cbbfa8")
        easy.sphere(radius=0.24, sides=36, at=(x, 2.4, h), material="copper")
    # fire bowls (volumetric fire sits here)
    for x in (-3.1, 3.1):
        easy.cylinder(radius=0.52, height=0.34, sides=40, at=(x, -2.6, 0),
                      color="#241a14", material="glossy")
        easy.torus(radius=0.52, tube=0.06, at=(x, -2.6, 0.34),
                   material="copper")
    # GN scatter realised
    for (x, y, _z), s in crystals:
        easy.cone(radius=0.10 * s, height=0.62 * s, sides=10, at=(x, y, 0),
                  color="#37e0c8", material="glossy")
    for (x, y, _z), s in shrooms:
        easy.cylinder(radius=0.045 * s, height=0.22 * s, sides=10,
                      at=(x, y, 0), color="#e8dcc8")
        easy.cone(radius=0.16 * s, height=0.16 * s, sides=14,
                  at=(x, y, 0.20 * s), color="#ff8a5c", material="glossy")
    scene, _cam = easy.build()
    scene.ambient = 0.04
    scene.zenith = (0.012, 0.03, 0.09)
    scene.horizon = (0.10, 0.07, 0.11)
    scene.fog = 0.0
    return scene, crystals, shrooms


def rig():
    """16 lights, atlas 16/16: sun + shadow point(6) + 5 spots + 5 areas
    + 2 fill points + 2 rim spots (cast_shadow=False)."""
    return [
        {"type": "sun", "name": "ember_sun", "direction": (-0.45, -0.35, 0.82),
         "power": 0.22, "color": (1.0, 0.78, 0.52)},
        {"type": "point", "name": "halo_point", "position": (0.0, 2.6, 3.1),
         "power": 26.0, "color": (1.0, 0.55, 0.18), "radius": 0.18},
        {"type": "spot", "name": "teal_spot", "position": (4.8, -3.4, 4.8),
         "target": (1.2, 0.2, 0.6), "cone_deg": 52, "blend": 0.5,
         "power": 85.0, "color": (0.05, 0.75, 0.85), "radius": 0.12},
        {"type": "spot", "name": "amber_spot", "position": (-5.4, 0.4, 5.4),
         "target": (-2.0, 1.0, 0.8), "cone_deg": 46, "blend": 0.55,
         "power": 74.0, "color": (1.0, 0.52, 0.10), "radius": 0.12},
        {"type": "spot", "name": "jade_spot", "position": (5.6, 1.8, 3.6),
         "target": (3.2, 1.6, 0.2), "cone_deg": 48, "blend": 0.5,
         "power": 62.0, "color": (0.15, 1.0, 0.45), "radius": 0.12},
        {"type": "spot", "name": "violet_spot", "position": (0.0, 5.8, 6.2),
         "target": (0.0, 1.2, 1.8), "cone_deg": 44, "blend": 0.6,
         "power": 96.0, "color": (0.55, 0.25, 1.0), "radius": 0.12},
        {"type": "spot", "name": "rose_spot", "position": (-1.9, -5.6, 3.2),
         "target": (-1.6, -0.8, 0.3), "cone_deg": 40, "blend": 0.5,
         "power": 52.0, "color": (1.0, 0.16, 0.34), "radius": 0.12},
        {"type": "area", "name": "moon_top", "position": (0.0, -3.8, 6.6),
         "target": (0.0, 0.6, 1.0), "width": 4.2, "height": 2.0,
         "power": 14.0, "color": (0.72, 0.84, 1.0)},
        {"type": "area", "name": "pink_left", "position": (-6.4, -2.4, 3.4),
         "target": (-2.4, 0.4, 0.8), "width": 2.6, "height": 1.6,
         "power": 11.0, "color": (1.0, 0.35, 0.70)},
        {"type": "area", "name": "teal_right", "position": (6.4, -2.4, 3.4),
         "target": (2.4, 0.4, 0.8), "width": 2.6, "height": 1.6,
         "power": 11.0, "color": (0.10, 0.90, 0.80)},
        {"type": "area", "name": "gold_back", "position": (-3.2, 5.4, 4.4),
         "target": (-1.2, 1.6, 1.2), "width": 3.0, "height": 1.8,
         "power": 12.0, "color": (1.0, 0.72, 0.25)},
        {"type": "area", "name": "blue_back", "position": (3.2, 5.4, 4.4),
         "target": (1.2, 1.6, 1.2), "width": 3.0, "height": 1.8,
         "power": 12.0, "color": (0.25, 0.45, 1.0)},
        {"type": "point", "name": "fire_fill_l", "position": (-3.1, -2.6, 1.1),
         "power": 9.0, "color": (1.0, 0.55, 0.22), "radius": 0.3,
         "cast_shadow": False},
        {"type": "point", "name": "fire_fill_r", "position": (3.1, -2.6, 1.1),
         "power": 9.0, "color": (1.0, 0.55, 0.22), "radius": 0.3,
         "cast_shadow": False},
        {"type": "spot", "name": "rim_left", "position": (-6.6, 4.6, 2.6),
         "target": (-3.4, 1.4, 1.4), "cone_deg": 42, "blend": 0.6,
         "power": 46.0, "color": (0.9, 0.95, 1.0), "radius": 0.12,
         "cast_shadow": False},
        {"type": "spot", "name": "rim_right", "position": (6.6, 4.6, 2.6),
         "target": (3.4, 1.4, 1.4), "cone_deg": 42, "blend": 0.6,
         "power": 46.0, "color": (1.0, 0.9, 0.8), "radius": 0.12,
         "cast_shadow": False},
    ]


def camera_basis():
    fwd = np.array(TARGET) - np.array(EYE)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, (0, 0, 1)); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    focal = 0.5 * H / math.tan(math.radians(FOV) / 2)
    return fwd, right, up, focal


def project(p, basis):
    fwd, right, up, focal = basis
    d = np.array(p, float) - np.array(EYE)
    z = float(d @ fwd)
    return (W / 2 + focal * float(d @ right) / z,
            H / 2 - focal * float(d @ up) / z, z)


def add_sss(img):
    """shade_sss over each orb disc (chord thickness, backlit)."""
    basis = camera_basis()
    out = img.copy()
    total = 0.0
    for centre, radius, preset, aniso, scale, lcol in ORBS:
        params = advanced_sss(preset, anisotropy=aniso, scale=scale)
        cx, cy, z = project(centre, basis)
        r_px = basis[3] * radius / z
        n = 220
        glow = np.zeros((n, n, 3))
        for j in range(n):
            for i in range(n):
                x, y = (i / n - 0.5) * 2.15, (0.5 - j / n) * 2.15
                r2 = x * x + y * y
                if r2 >= 1.0:
                    continue
                nz = math.sqrt(1 - r2)
                glow[j, i] = shade_sss((x, y, nz), (0, 0, 1),
                                       (0.18, 0.22, -0.96), params,
                                       thickness=2 * radius * nz * 0.02,
                                       light_color=lcol)
        total += float(glow.sum())
        size = int(r_px * 2.15)
        patch = np.asarray(Image.fromarray(
            (np.clip(glow, 0, 1.5) / 1.5 * 255).astype(np.uint8)
        ).resize((size, size), Image.BILINEAR), float) / 255 * 1.5
        x0, y0 = int(cx - size / 2), int(cy - size / 2)
        xs, xe = max(x0, 0), min(x0 + size, W)
        ys, ye = max(y0, 0), min(y0 + size, H)
        out[ys:ye, xs:xe] += patch[ys - y0:ye - y0, xs - x0:xe - x0] * 0.26
    return out, total


def add_hair(img):
    """soft_hair groom + hair-BSDF per-point shading, drawn on the orb."""
    strands = cap_strands(guides=150, children_per_guide=3, length=1.85,
                          seed=5, wind=(0.55, 0.0, 0.0), steps=22,
                          center=ORBS[0][0], radius=0.88)
    # mane only: keep roots on top/back hemisphere so the orb face shows
    cz, cy = ORBS[0][0][2], ORBS[0][0][1]
    strands = [s for s in strands if s[0][2] > cz + 0.05 or s[0][1] > cy + 0.25]
    cols = shade_strands(strands, hair_material("red"), EYE,
                         (-0.35, 0.55, 0.75), (1.7, 1.25, 0.9))
    basis = camera_basis()
    canvas = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    segments = 0
    for strand, scol in zip(strands, cols):
        pts = [project(p, basis) for p in strand]
        for k in range(len(pts) - 1):
            c = scol[k]
            rgb = tuple(int(255 * min(1.0, max(0.0, v)) ** (1 / 2.2))
                        for v in c)
            width = 2 if k < len(pts) // 2 else 1
            draw.line([pts[k][:2], pts[k + 1][:2]], fill=rgb, width=width)
            segments += 1
    return np.asarray(canvas, float) / 255.0, len(strands), segments


def add_volumetrics(img):
    """Fog + twin fire bowls via AOV composite: img*T + scatter + emission."""
    cam = V.Camera(EYE, TARGET, fov_deg=FOV)
    fog = V.render(
        V.fog_field(bounds=((-14, -6, 0), (14, 16, 7)), density=0.75,
                    height=1.55, patchiness=0.68, noise_scale=0.16,
                    wind=(0.6, 0, 0), time=0.8, seed=7),
        V.fog_material(density=0.052, anisotropy=0.6), cam,
        width=640, height=360, sun_dir=(-0.45, 0.55, 0.65),
        sun_color=(0.9, 0.62, 0.38), ambient=(0.10, 0.14, 0.22),
        ground_color=None, steps=40, shadow_steps=4,
        bake_resolution=(48, 48, 28))
    fire_field = V.CompositeField([
        V.fire_field(origin=(x, -2.6, 0.34), height=1.65, radius=0.48,
                     density=2.3, wind=(0.10, 0, 0), smoke_amount=0.55,
                     smoke_height=1.5, time=0.7, seed=4 + int(x > 0) * 6)
        for x in (-3.1, 3.1)])
    fire = V.render(
        fire_field, V.fire_material(), cam, width=640, height=360,
        sun_dir=(-0.45, 0.55, 0.65), sun_color=(0.5, 0.38, 0.28),
        ambient=(0.06, 0.08, 0.13), ground_color=None, steps=44,
        shadow_steps=4, bake_resolution=(56, 40, 56))

    def up(arr):
        return np.asarray(Image.fromarray(
            (np.clip(arr, 0, 2) / 2 * 255).astype(np.uint8)
        ).resize((W, H), Image.BILINEAR), float) / 255 * 2

    out = img * up(fog.transmittance) + up(fog.scattering) * 0.85
    out = out * up(fire.transmittance) + up(fire.scattering) * 0.5 \
        + up(fire.emission) * 1.5
    stats = {"fog": {k: round(v, 4) for k, v in fog.stats.items()
                     if isinstance(v, float)},
             "fire": {k: round(v, 4) for k, v in fire.stats.items()
                      if isinstance(v, float)}}
    return out, stats


def changed_px(a, b):
    return int((np.abs(np.clip(a, 0, 1) - np.clip(b, 0, 1)).max(axis=2)
                > 3 / 255).sum())


def frame_stats(img):
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return {"size": [W, H],
            "unique_colours": int(len(np.unique(u8.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1) for v in u8.reshape(-1, 3).mean(0)],
            "clipped_frac": round(float((u8.max(axis=2) >= 254).mean()), 4),
            "black_frac": round(float((u8.max(axis=2) <= 4).mean()), 4)}


def main():
    OUT.mkdir(exist_ok=True)
    t_all = time.perf_counter()
    stages = {}
    t0 = time.perf_counter()
    scene, crystals, shrooms = build_scene()
    lights = rig()
    norm, plan = normalize_lights(lights), plan_atlas(lights)
    stages["gn_scatter_and_scene_s"] = round(time.perf_counter() - t0, 3)

    camera = Camera.look_at(EYE, TARGET, fov=FOV)
    with Renderer(width=W, height=H, shadow_size=1536, samples=4) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        with install_multilight(renderer, lights, shadows=True) as handle:
            base_u8 = renderer.render(scene, camera)  # warmup
            stats = dict(handle.stats)
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                base_u8 = renderer.render(scene, camera)
                times.append((time.perf_counter() - t0) * 1000)
            stats = dict(handle.stats)
            shadows_off = renderer.render(scene, camera, shadows=False)
    img = base_u8.astype(float) / 255.0
    layers = {"base_16lights": img}
    save_png(str(OUT / "advanced_hero_unseen_base.png"), base_u8)

    t0 = time.perf_counter(); img, sss_total = add_sss(img)
    stages["sss_s"] = round(time.perf_counter() - t0, 3)
    layers["sss"] = img
    t0 = time.perf_counter(); img, n_strands, n_segments = add_hair(img)
    stages["hair_s"] = round(time.perf_counter() - t0, 3)
    layers["hair"] = img
    t0 = time.perf_counter(); img, vol_stats = add_volumetrics(img)
    stages["volumetrics_s"] = round(time.perf_counter() - t0, 3)
    layers["volumetrics"] = img
    t0 = time.perf_counter()
    img = np.asarray(comp_mod.comp(img, [
        comp_mod.glare(glare_type="bloom", strength=0.65, radius=20,
                       threshold=0.72, mode="add"),
        comp_mod.color_balance(lift=(-0.01, 0.0, 0.02), gamma=(1.02, 1.0, 0.98),
                               gain=(1.06, 1.0, 0.94)),
        comp_mod.rgb_curves(master=[(0.0, 0.0), (0.5, 0.53), (1.0, 1.0)]),
        comp_mod.vignette(strength=0.32),
    ]), float)
    stages["compositor_s"] = round(time.perf_counter() - t0, 3)
    layers["compositor"] = img

    final_u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    save_png(str(OUT / "advanced_hero_unseen_1080p.png"), final_u8)
    # contact sheet: base | final (half res each)
    sheet = Image.new("RGB", (960, 540 * 2 + 28), (14, 16, 22))
    sheet.paste(Image.fromarray(base_u8).resize((960, 540)), (0, 0))
    sheet.paste(Image.fromarray(final_u8).resize((960, 540)), (0, 568))
    ImageDraw.Draw(sheet).text(
        (10, 544), "base 16-light GL  |  final +SSS +hair +volume +comp",
        fill=(235, 240, 250))
    sheet.save(OUT / "advanced_hero_unseen_contact.png")

    names = list(layers)
    diffs = {f"{names[i]}->{names[i+1]}":
             changed_px(layers[names[i]], layers[names[i + 1]])
             for i in range(len(names) - 1)}
    kinds = {}
    for n in norm:
        kinds[n["kind"]] = kinds.get(n["kind"], 0) + 1
    shadow_px = int(((shadows_off.astype(int) - base_u8.astype(int))
                     .mean(axis=2) > 12).sum())
    fin = frame_stats(img)
    checks = {
        "exactly_16_lights": len(norm) == 16,
        "all_types": kinds == {"sun": 1, "point": 3, "spot": 7, "area": 5},
        "atlas_16_of_16_no_dropped": stats["tiles_used"] == 16
            and stats["capacity"] == 16 and stats["dropped"] == [],
        "gn_instances_160": len(crystals) == 90 and len(shrooms) == 70,
        "hair_strands_gt_200": n_strands > 200,
        "sss_glow_positive": sss_total > 1.0,
        "every_layer_changes_gt_5000px": all(v > 5000 for v in diffs.values()),
        "shadows_darken_gt_10000px": shadow_px > 10000,
        "final_1920x1080": final_u8.shape == (H, W, 3),
        "final_rich_not_black": fin["unique_colours"] > 20000
            and fin["black_frac"] < 0.05,
        "final_not_blown_out": fin["clipped_frac"] < 0.08,
    }
    report = {
        "scene": "unseen ember-moth oracle grove: wax oracle orb + gold halo, "
                 "jade/marble side orbs, 4 columns, twin fire bowls, "
                 "GN crystal+mushroom scatter, dark ground",
        "architecture": "Core GL 16-light base; SSS/hair/volumetrics are CPU "
                        "modules layered on the same camera (not in GL "
                        "shader); compositor chain last, all at 1920x1080 "
                        "(volume AOVs rendered 640x360, upscaled)",
        "objects_in_scene": len(scene.objects),
        "gn_scatter": {"crystals": len(crystals), "mushrooms": len(shrooms),
                       "graph": "scatter->store_attribute(scale)->"
                                "instance_on_points, realised as Core objects"},
        "lights_total": len(norm), "light_kinds": kinds,
        "lights": [f"{n['kind']}:{n['name']}" for n in norm],
        "atlas": {k: stats[k] for k in ("atlas_size", "tile_size",
                                         "tiles_used", "capacity",
                                         "shadow_lights", "dropped",
                                         "caster_vertices", "atlas_ms")},
        "sss": {"orbs": [f"{p} aniso={a} scale={s}" for _, _, p, a, s, _
                         in ORBS], "glow_sum": round(sss_total, 2)},
        "hair": {"strands": n_strands, "segments_drawn": n_segments,
                 "material": "red", "groom": "soft_hair cap, 150 guides x3, top/back roots kept (mane)"},
        "volumetrics": vol_stats,
        "compositor": ["glare bloom", "color_balance", "rgb_curves",
                       "vignette"],
        "layer_changed_px": diffs,
        "shadow_darkened_px_vs_off": shadow_px,
        "base_frame_ms_median_of_5": round(statistics.median(times), 1),
        "base_frame_ms_all": [round(t, 1) for t in times],
        "stage_seconds": stages,
        "total_seconds": round(time.perf_counter() - t_all, 2),
        "final": fin, "device": device,
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "advanced_hero_unseen.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
