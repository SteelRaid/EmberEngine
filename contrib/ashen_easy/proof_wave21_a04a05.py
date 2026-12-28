"""Wave21 A04/A05 advanced next subs, >=720p hero on/off, budget proof.

Targets (ADVANCED table positions):
  A04 sub3 node graph evaluates to render (2 procedural graphs baked via
    MaterialNodeGraph.evaluate_surface per-texel -> albedo+roughness maps
    on core-GL vase/sphere; graph_off = graph.compile() flat constant)
  A04 sub4 51 presets distinguishable at 720p in budget (core-GL grid,
    per-sphere ROI stats, pairwise distances; grey ablation)
  A04 sub5 materials compose with textures/lights/passes (core hero:
    maps+transmission+emission+sun/shadow; pbr hero passes albedo/normal/
    depth/roughness/ssao/ssr/bloom + point light)
  A04 sub6 Blender-exported material renders recognisably (Knight.glb,
    generator Khronos glTF Blender I/O, material knight_texture
    baseColorTexture metallic 0 roughness 0.5, CC0 KayKit)
  A05 sub2 textured detailed asset in hero, not checker (Knight, embedded
    1024 atlas, texture_off ablation)
  A05 sub4 4K textures/mips in stated RAM (4096^2 albedo+normal+roughness
    on core floor, mipmaps=True, RSS + byte accounting; mips_off and
    maps_off ablations)
  A05 sub5 maps compose with Principled+HDRI (pbr_raster GGX + external
    CC0 Poly Haven studio_small_09_1k.hdr IBL + mapped spheres + Knight;
    hdri_off ablation)

Budget predeclared: each 720p hero <=120 s, total wall <=300 s, peak RSS
stated (target <=2048 MiB; pbr float64 passes dominate), heavy work before 07:15 IST freeze.
Run: xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
  /tmp/ashen-venv/bin/python contrib/ashen_easy/proof_wave21_a04a05.py
"""
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ashen_core import (Camera, Material, Renderer, Scene, Sun, Texture,
                        box, cylinder, lathe, ring)
from ashen_easy import materials as mat
from ashen_easy.pbr_raster import (Camera as PCamera, DirectionalLight,
                                   Environment, Mesh, PBRMaterial,
                                   PointLight, Scene as PScene, plane,
                                   render as prender, sphere as psphere)
from ashen_easy.textures import load_environment
from ashen_easy.wave20_a10_hero_motion import Hero

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BUDGET = {"hero_s_max_each": 120, "wall_s_max": 300,
          "peak_rss_mib_max": 2048, "freeze_heavy_before": "07:15 IST"}


def rss_mib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def sphere_mesh(r=0.42, sides=48):
    prof = [(max(r * math.cos(a), 0.01), r + r * math.sin(a))
            for a in np.linspace(-math.pi / 2, math.pi / 2, 33)]
    return lathe(prof, sides=sides)


def stats(img):
    return {"size": [int(img.shape[1]), int(img.shape[0])],
            "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1) for v in img.mean(axis=(0, 1))],
            "black_frac": round(float((img.max(axis=2) < 8).mean()), 4)}


def diff(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"mean_abs_diff": round(float(d.mean()), 2),
            "changed_frac_gt8": round(float((d.max(axis=2) > 8).mean()), 4)}


# ---------------------------------------------------------------- presets
def presets_scene(grey=False):
    names = sorted(mat.list_materials())
    scene = Scene(ambient=0.45, fog=0.0, horizon=(0.16, 0.18, 0.22),
                  zenith=(0.05, 0.07, 0.12))
    scene.sun = Sun(direction=(-0.5, -0.45, 0.85), power=2.6)
    scene.add(box(12, 0.3, 9.5), Material("#232830", roughness=0.95),
              position=(0, 0.6, 2.4), casts_shadow=False)
    mesh = sphere_mesh(0.40, 64)
    centres = []
    for i, name in enumerate(names):
        col, row = i % 9, i // 9
        pos = ((col - 4) * 1.02, 0.0, 4.85 - row * 1.02)
        spec = mat.material(name)
        m = (Material("#808080", roughness=0.7) if grey
             else spec.to_ashen(Material))
        scene.add(mesh, m, position=pos)
        centres.append((name, pos))
    cam = Camera.look_at((0, -9.5, 2.7), (0, 0, 2.45), fov=40)
    return scene, cam, centres


def project(cam, pos, w, h):
    clip = cam.matrix(w / h) @ np.array([*pos, 1.0])
    ndc = clip[:3] / clip[3]
    return ((ndc[0] + 1) / 2 * w, (1 - ndc[1]) / 2 * h)


# ---------------------------------------------------------------- maps
def detailed_maps(n=4096, seed=21):
    """Detailed veined-stone 4K albedo/normal/roughness (not checker)."""
    rng = np.random.default_rng(seed)
    # multi-octave value noise via PIL upscales, float32, bounded RAM
    noise = np.zeros((n, n), np.float32)
    amp, total = 1.0, 0.0
    for size in (16, 32, 64, 128, 256, 512, 1024):
        small = (rng.random((size, size)) * 255).astype("u1")
        up = np.asarray(Image.fromarray(small).resize((n, n),
                                                       Image.BICUBIC),
                        np.float32) / 255.0
        noise += amp * up
        total += amp
        amp *= 0.55
    noise /= total
    grain = np.asarray(Image.fromarray(
        (rng.random((1024, 1024)) * 255).astype("u1")).resize(
        (n, n), Image.BILINEAR), np.float32) / 255.0
    albedo = np.empty((n, n, 3), "u1")
    rough = np.empty((n, n), "u1")
    height = np.empty((n, n), np.float32)
    xs = np.arange(n, dtype=np.float32)[None, :]
    for r0 in range(0, n, 512):  # row chunks: bounded peak RAM
        r1 = min(n, r0 + 512)
        ys = np.arange(r0, r1, dtype=np.float32)[:, None]
        vein = np.abs(np.sin((xs * 0.9 + ys * 2.1) / n * math.pi * 7
                             + noise[r0:r1] * 14.0))
        vein = np.power(vein, 6.0, dtype=np.float32)
        base = 0.38 + 0.42 * noise[r0:r1] + 0.08 * grain[r0:r1]
        alb = np.empty((r1 - r0, n, 3), np.float32)
        alb[..., 0] = base * 1.06
        alb[..., 1] = base * 0.96
        alb[..., 2] = base * 0.84
        alb *= (0.62 + 0.38 * vein)[..., None]
        albedo[r0:r1] = (np.clip(alb, 0, 1) * 255).astype("u1")
        rough[r0:r1] = (np.clip(0.85 - 0.45 * vein
                                + 0.2 * grain[r0:r1], 0.05, 1.0)
                        * 255).astype("u1")
        height[r0:r1] = base * vein + 0.15 * grain[r0:r1]
    del noise, grain
    gy, gx = np.gradient(height[::2, ::2])          # normal at half res
    del height
    normal_small = np.stack([-gx * 3.0, gy * 3.0,
                             np.ones_like(gx)], -1)
    del gx, gy
    normal_small /= np.linalg.norm(normal_small, axis=-1, keepdims=True)
    normal = np.asarray(Image.fromarray(
        ((normal_small * 0.5 + 0.5) * 255).astype("u1")).resize(
        (n, n), Image.BILINEAR))
    del normal_small
    return albedo, normal, rough


def core_tex(arr, mipmaps=True, linear=False, aniso=8.0):
    if arr.ndim == 2:
        return Texture(arr.shape[1], arr.shape[0], arr.tobytes(),
                       channels=1, color_space="linear",
                       mipmaps=mipmaps, anisotropy=aniso)
    return Texture(arr.shape[1], arr.shape[0], arr.tobytes(), channels=3,
                   color_space="linear" if linear else "srgb",
                   mipmaps=mipmaps, anisotropy=aniso)


# ---------------------------------------------------------------- node bake
def bake_graph(name, n=112):
    """MaterialNodeGraph.evaluate_surface per texel -> albedo+rough maps."""
    graph = mat.procedural_graph_preset(name)
    albedo = np.zeros((n, n, 3), "u1")
    rough = np.zeros((n, n), "u1")
    for iy in range(n):
        v = iy / (n - 1)
        for ix in range(n):
            u = ix / (n - 1)
            p = graph.evaluate_surface({
                "uv": (u, v), "object": (u * 2 - 1, v * 2 - 1, 0.0),
                "position": (u * 2 - 1, v * 2 - 1, 0.0),
                "normal": (0, 0, 1), "view": (0, 0, 1)})
            rgb = mat.hex_to_rgb(p.base_color)
            albedo[iy, ix] = [round(c * 255) for c in rgb]
            rough[iy, ix] = round(max(0.0, min(1.0, p.roughness)) * 255)
    flat = graph.compile()
    return albedo, rough, {"nodes": len(graph.nodes),
                           "flat_base_color": flat.base_color,
                           "flat_roughness": round(float(flat.roughness), 3),
                           "albedo_unique_colours": int(len(np.unique(
                               albedo.reshape(-1, 3), axis=0))),
                           "roughness_std": round(float(rough.std()), 2)}


# ---------------------------------------------------------------- core hero
def core_hero_scene(maps4k, baked, mode="full"):
    albedo4k, normal4k, rough4k = maps4k
    scene = Scene(ambient=0.42, fog=0.003, horizon=(0.55, 0.58, 0.62),
                  zenith=(0.10, 0.20, 0.38))
    scene.sun = Sun(direction=(-0.55, -0.45, 0.85), power=2.7)
    if mode == "maps_off":
        floor = Material("#6b6257", roughness=0.85)
    else:
        mip = mode != "mips_off"
        floor = Material("#ffffff", roughness=1.0,
                         texture=Texture(4096, 4096, albedo4k.tobytes(),
                                         mipmaps=mip, anisotropy=8.0,
                                         uv_scale=(2.0, 2.0)),
                         normal_map=core_tex(normal4k, mip, linear=True),
                         normal_strength=1.3,
                         roughness_map=core_tex(rough4k, mip))
    scene.add(box(18, 18, 0.2), floor, position=(0, 1.5, -0.1),
              casts_shadow=False)
    scene.add(box(18, 0.3, 8), Material("#3d4a5a", roughness=0.9),
              position=(0, 4.2, 0), casts_shadow=False)
    # node-graph vase + sphere (graph_off: flat compile() constant)
    vase_prof = [(0.34, 0), (0.55, 0.15), (0.66, 0.6), (0.56, 1.1),
                 (0.35, 1.5), (0.31, 1.85), (0.44, 2.05), (0.46, 2.15)]
    for (alb, rgh, info), pos, kind in (
            (baked["noise_ramp_bump"], (-2.3, 0.2, 0.0), "vase"),
            (baked["wave_rings_bump"], (0.1, -0.4, 0.0), "sphere")):
        if mode == "graph_off":
            m = Material(info["flat_base_color"],
                         roughness=info["flat_roughness"])
        else:
            m = Material("#ffffff", roughness=1.0,
                         texture=core_tex(alb), roughness_map=core_tex(rgh))
        if kind == "vase":
            scene.add(lathe(vase_prof, sides=96), m, position=pos)
        else:
            scene.add(sphere_mesh(0.85, 64), m,
                      position=(pos[0], pos[1], 0.85))
    # transmission glass + emissive ring + preset metals compose
    scene.add(sphere_mesh(0.72, 64),
              Material("#cfe8ef", roughness=0.05, transmission=0.92,
                       ior=1.5, thickness=0.8,
                       attenuation_color="#9fd4c8"),
              position=(2.2, -0.5, 0.72))
    scene.add(ring(0.62, 0.13, 96, 24),
              Material("#1a0d02", roughness=0.4, emissive="#ff7a1a",
                       emissive_strength=2.6),
              position=(3.4, 0.7, 1.25), rotation=(72, 0, 18))
    scene.add(sphere_mesh(0.55, 64), mat.material("gold").to_ashen(Material),
              position=(-3.9, -0.7, 0.55))
    scene.add(cylinder(0.8, 0.16, 64),
              mat.material("patina").to_ashen(Material),
              position=(-2.3, 0.2, 0.0))
    cam = Camera.look_at((4.6, -8.2, 3.2), (0, 0.2, 1.0), fov=42)
    return scene, cam


# ---------------------------------------------------------------- pbr hero
def stone_maps_small(n=512, seed=9):
    rng = np.random.default_rng(seed)
    noise = np.asarray(Image.fromarray(
        (rng.random((64, 64)) * 255).astype("u1")).resize(
        (n, n), Image.BICUBIC), np.float32) / 255.0
    grain = rng.random((n, n)).astype(np.float32) * 0.15
    base = 0.35 + 0.5 * noise + grain
    albedo = (np.clip(np.stack([base, base * 0.72, base * 0.5], -1),
                      0, 1) * 255).astype("u1")
    gy, gx = np.gradient(base)
    normal = np.stack([-gx * 2.5, gy * 2.5, np.ones_like(gx)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    mr = np.zeros((n, n, 3), "u1")
    mr[..., 1] = (np.clip(0.9 - 0.6 * noise, 0, 1) * 255).astype("u1")
    mr[..., 2] = (np.clip(noise * 1.2 - 0.2, 0, 1) * 255).astype("u1")
    return albedo, ((normal * 0.5 + 0.5) * 255).astype("u1"), mr


_KNIGHT_CACHE = {}


def knight_scene(mode="full"):
    if "hero" not in _KNIGHT_CACHE:
        hero = Hero()
        env_tex = load_environment(
            str(PROOF / "wave17_external_studio_small_09_1k.hdr"))
        equirect = np.asarray(env_tex.pixels, np.float64).reshape(
            env_tex.height, env_tex.width, 3)
        # 512x256 working copy: same HDRI, bounded prefilter cost
        small = equirect.reshape(256, 2, 512, 2, 3).mean(axis=(1, 3)) \
            if equirect.shape == (512, 1024, 3) else equirect
        env_tex.pixels = []  # free tuple list; equirect array is kept
        del equirect
        _KNIGHT_CACHE.update(hero=hero, posed=hero.evaluate(0.45),
                             env_tex=env_tex,
                             env=Environment(small * 0.55),
                             sky=Environment.procedural_sky(
                                 sun_dir=(0.45, 0.8, 0.55),
                                 ground=(0.09, 0.085, 0.08)))
    hero = _KNIGHT_CACHE["hero"]
    posed = _KNIGHT_CACHE["posed"]
    env_tex = _KNIGHT_CACHE["env_tex"]
    if mode == "hdri_off":
        scene = PScene(env=_KNIGHT_CACHE["sky"])
        scene.ibl_intensity = 0.25
    else:
        scene = PScene(env=_KNIGHT_CACHE["env"])
        scene.ibl_intensity = 0.85
    scene.light = DirectionalLight(direction=(0.45, 0.8, 0.55),
                                   intensity=1.5)
    scene.point_lights = [PointLight(position=(-1.6, 2.2, 2.2),
                                     color=(1.0, 0.55, 0.25), intensity=6.0)]
    alb, nor, mr = stone_maps_small()
    floor_mat = (PBRMaterial("#4a4640", roughness=0.96)
                 if mode == "texture_off" else
                 PBRMaterial("#ffffff", roughness=1.0, metallic=1.0,
                             base_color_texture=alb, normal_texture=nor,
                             metallic_roughness_texture=mr,
                             normal_scale=0.5))
    fl = plane(40.0)
    fl = Mesh(fl.positions, fl.normals, fl.indices,
              uvs=(fl.positions[:, [0, 2]] / 4.0))
    scene.add(fl, floor_mat, position=(0, -0.001, 0))
    mesh = Mesh(posed["positions"], posed["normals"],
                posed["indices"][:, [0, 2, 1]], uvs=posed["uvs"])
    kmat = PBRMaterial("#ffffff" if mode != "texture_off" else "#8a7a5a",
                       roughness=0.5, metallic=0.0, double_sided=True,
                       base_color_texture=(hero.texture
                                           if mode != "texture_off"
                                           else None))
    scene.add(mesh, kmat)
    # mapped Principled spheres beside the knight (HDRI reflections)
    for i, (rough, metal) in enumerate(((0.12, 1.0), (0.45, 0.0))):
        m = (PBRMaterial("#b87333", roughness=rough, metallic=metal)
             if mode == "texture_off" else
             PBRMaterial("#ffffff", roughness=rough, metallic=metal,
                         base_color_texture=alb, normal_texture=nor,
                         metallic_roughness_texture=mr,
                             normal_scale=0.5))
        sp = psphere(0.42, 48, 32)
        d = sp.normals
        uvs = np.stack([(np.arctan2(d[:, 2], d[:, 0]) / (2 * math.pi)
                         + 0.5) * 2, np.arccos(np.clip(d[:, 1], -1, 1))
                        / math.pi * 2], 1)
        sp = Mesh(sp.positions, sp.normals, sp.indices, uvs=uvs)
        scene.add(sp, m, position=(-1.25 + i * 2.5, 0.42, 0.9))
    cx = posed["travel_x"]
    cam = PCamera(position=(cx - 0.4, 1.55, 4.9),
                  look_at=(cx + 0.05, 0.95, 0), fov_deg=42)
    return scene, cam, {"hdri_size": [env_tex.width, env_tex.height],
                        "knight_texture_shape": list(hero.texture.shape),
                        "knight_tris": int(len(posed["indices"]))}


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.time()
    rss_start = rss_mib()
    timings = {}

    # --- A04 sub4 presets hero ---
    t = time.time()
    scene, cam, centres = presets_scene()
    renderer = Renderer(1280, 720, 1536, samples=4)
    presets_img = renderer.render(scene, cam)
    renderer.close()
    timings["presets_hero_s"] = round(time.time() - t, 2); print(timings, flush=True)
    Image.fromarray(presets_img).save(
        PROOF / "wave21_a04a05_presets_720p.png")
    roi = {}
    for name, pos in centres:
        cx, cy = project(cam, (pos[0], pos[1], pos[2] + 0.40), 1280, 720)
        x0, x1 = int(cx - 26), int(cx + 26)
        y0, y1 = int(cy - 26), int(cy + 26)
        patch = presets_img[y0:y1, x0:x1].reshape(-1, 3).astype(float)
        roi[name] = {"centre_px": [round(cx, 1), round(cy, 1)],
                     "mean_rgb": [round(float(v), 1)
                                  for v in patch.mean(0)],
                     "std_rgb": [round(float(v), 1) for v in patch.std(0)],
                     "p95_luma": round(float(np.percentile(
                         patch.mean(1), 95)), 1)}
    names = sorted(roi)
    feats = {n: np.array(roi[n]["mean_rgb"] + roi[n]["std_rgb"]
                         + [roi[n]["p95_luma"]]) for n in names}
    pair_dists = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pair_dists.append((float(np.linalg.norm(feats[a] - feats[b])),
                               a, b))
    pair_dists.sort()
    distinct = sum(1 for d, _, _ in pair_dists if d > 6.0)

    # --- 4K maps + node bakes ---
    t = time.time()
    maps4k = detailed_maps(4096)
    timings["maps4k_gen_s"] = round(time.time() - t, 2)
    map_bytes = {k: int(a.nbytes) for k, a in
                 zip(("albedo", "normal", "roughness"), maps4k)}
    mip_factor = 4.0 / 3.0
    t = time.time()
    baked = {name: bake_graph(name)
             for name in ("noise_ramp_bump", "wave_rings_bump")}
    timings["node_bake_s"] = round(time.time() - t, 2)

    # --- core composed hero ---
    t = time.time()
    scene, cam = core_hero_scene(maps4k, baked)
    renderer = Renderer(1280, 720, 1536, samples=4)
    hero_img = renderer.render(scene, cam)
    renderer.close()
    timings["core_hero_s"] = round(time.time() - t, 2); print(timings, flush=True)
    Image.fromarray(hero_img).save(PROOF / "wave21_a04a05_hero_720p.png")

    del maps4k  # free 112 MiB before pbr leg (peak-RAM budget)
    import gc; gc.collect()
    # --- knight + HDRI pbr hero ---
    t = time.time()
    kscene, kcam, kinfo = knight_scene()
    kout = prender(kscene, kcam, 1280, 720, exposure=0.9)
    timings["knight_hdri_hero_s"] = round(time.time() - t, 2)
    knight_img = kout["image"]
    Image.fromarray(knight_img).save(
        PROOF / "wave21_a04a05_knight_hdri_720p.png")
    passes = {k: {"mean": round(float(np.nanmean(
        np.where(np.isfinite(v), v, np.nan))), 4),
        "std": round(float(np.nanstd(
            np.where(np.isfinite(v), v, np.nan))), 4)}
        for k, v in kout["passes"].items()
        if isinstance(v, np.ndarray)}

    # --- ablations 640x360 ---
    abl = {}
    maps4k = detailed_maps(4096)  # deterministic regen for ablations
    small = Renderer(640, 360, 768, samples=2)
    s, c, _ = presets_scene(grey=True)
    abl["presets_grey"] = small.render(s, c)
    s, c, _ = presets_scene()
    abl["presets_full_small"] = small.render(s, c)
    for mode in ("full", "graph_off", "maps_off", "mips_off"):
        s, c = core_hero_scene(maps4k, baked, mode)
        abl[f"core_{mode}"] = small.render(s, c)
    small.close()
    del maps4k
    import gc; gc.collect()
    for mode in ("full", "hdri_off", "texture_off"):
        s, c, _ = knight_scene(mode)
        abl[f"knight_{mode}"] = prender(s, c, 640, 360, exposure=0.9)["image"]
    for key in ("presets_grey", "core_graph_off", "core_maps_off",
                "core_mips_off", "knight_hdri_off", "knight_texture_off"):
        Image.fromarray(abl[key]).save(
            PROOF / f"wave21_a04a05_{key}_640x360.png")
    diffs = {
        "presets_vs_grey": diff(abl["presets_full_small"],
                                abl["presets_grey"]),
        "graph_off": diff(abl["core_full"], abl["core_graph_off"]),
        "maps4k_off": diff(abl["core_full"], abl["core_maps_off"]),
        "mips_off": diff(abl["core_full"], abl["core_mips_off"]),
        "hdri_off": diff(abl["knight_full"], abl["knight_hdri_off"]),
        "knight_texture_off": diff(abl["knight_full"],
                                   abl["knight_texture_off"]),
    }

    # contact sheet
    tiles = [("presets 51 720p", presets_img), ("core hero 720p", hero_img),
             ("knight+HDRI 720p", knight_img),
             ("graph_off", abl["core_graph_off"]),
             ("hdri_off", abl["knight_hdri_off"]),
             ("texture_off", abl["knight_texture_off"])]
    tw, th = 426, 240
    contact = Image.new("RGB", (tw * 3, th * 2), (18, 18, 18))
    draw = ImageDraw.Draw(contact)
    for i, (label, img) in enumerate(tiles):
        x, y = (i % 3) * tw, (i // 3) * th
        contact.paste(Image.fromarray(img).resize((tw, th)), (x, y))
        draw.rectangle([x, y, x + 170, y + 16], fill=(0, 0, 0))
        draw.text((x + 4, y + 3), label, fill=(255, 255, 255))
    contact.save(PROOF / "wave21_a04a05_contact.png")

    wall = round(time.time() - t0, 2)
    checks = {
        "presets_51": len(names) == 51,
        "presets_hero_720p": presets_img.shape == (720, 1280, 3),
        "presets_pairwise_distinct_gt6_frac>=0.95":
            distinct / len(pair_dists) >= 0.95,
        "presets_vs_grey_moves": diffs["presets_vs_grey"][
            "changed_frac_gt8"] > 0.10,
        "core_hero_720p_rich": hero_img.shape == (720, 1280, 3)
        and stats(hero_img)["unique_colours"] > 20000,
        "graph_bake_varied": all(
            baked[n][2]["albedo_unique_colours"] > 200 for n in baked),
        "graph_off_moves": diffs["graph_off"]["changed_frac_gt8"] > 0.02,
        "maps4k_off_moves": diffs["maps4k_off"]["changed_frac_gt8"] > 0.05,
        "mips_off_moves": diffs["mips_off"]["mean_abs_diff"] > 0.01,
        "knight_hero_720p_rich": knight_img.shape == (720, 1280, 3)
        and stats(knight_img)["unique_colours"] > 10000,
        "hdri_off_moves": diffs["hdri_off"]["changed_frac_gt8"] > 0.05,
        "knight_texture_off_moves":
            diffs["knight_texture_off"]["changed_frac_gt8"] > 0.02,
        "passes_present": all(k in passes for k in
                              ("albedo", "normal", "depth", "roughness",
                               "ssao", "ssr", "bloom")),
        "heroes_within_budget": all(
            timings[k] <= BUDGET["hero_s_max_each"] for k in
            ("presets_hero_s", "core_hero_s", "knight_hdri_hero_s")),
        "wall_within_budget": wall <= BUDGET["wall_s_max"],
        "rss_within_budget": rss_mib() <= BUDGET["peak_rss_mib_max"],
    }
    proof = {
        "wave": 21, "agent": "A04/A05",
        "targets": ["A04 sub3 node graph", "A04 sub4 51 presets",
                    "A04 sub5 compose textures/lights/passes",
                    "A04 sub6 Blender-exported material",
                    "A05 sub2 textured detailed asset",
                    "A05 sub4 4K/mips RAM",
                    "A05 sub5 maps+Principled+HDRI"],
        "budget_predeclared": BUDGET,
        "timings_s": timings, "wall_s": wall,
        "rss_mib_start": rss_start, "rss_mib_peak": rss_mib(),
        "presets": {"count": len(names), "roi": roi,
                    "pairwise_pairs": len(pair_dists),
                    "pairs_dist_gt6": distinct,
                    "closest_pairs": [[round(d, 2), a, b]
                                      for d, a, b in pair_dists[:5]],
                    "hero": stats(presets_img)},
        "node_graphs": {n: baked[n][2] for n in baked},
        "maps4k": {"size": [4096, 4096], "bytes": map_bytes,
                   "total_mib": round(sum(map_bytes.values()) / 1048576, 1),
                   "with_mips_mib": round(
                       sum(map_bytes.values()) * mip_factor / 1048576, 1),
                   "mipmaps": True, "anisotropy": 8.0},
        "core_hero": stats(hero_img),
        "knight_hdri": {**kinfo, "hero": stats(knight_img),
                        "passes": passes,
                        "hdri": "Poly Haven studio_small_09_1k CC0 "
                                "(wave17 file)",
                        "knight_material": "knight_texture "
                        "baseColorTexture metallicFactor 0 "
                        "roughnessFactor 0.5 doubleSided (glTF, "
                        "Khronos glTF Blender I/O v1.7.33)"},
        "ablation_diffs_640x360": diffs,
        "checks": checks, "all_checks_pass": all(checks.values()),
        "honest_limits": [
            "node graphs are baked per-texel via evaluate_surface into "
            "albedo+roughness maps for core GL (bump/normal output of the "
            "graph is not baked); per-hit graph shading exists in "
            "pathtrace but not at 720p in budget",
            "51 presets are the shipped colour/rough/metal/grain/"
            "reflection specs: glass/glow presets remain opaque tints in "
            "the preset grid (real transmission/emission shown separately "
            "in core hero); distinguishability is measured, not realism",
            "4K maps are locally generated veined stone (detailed, not "
            "checker); RAM is byte accounting + process peak RSS, GPU "
            "mip memory is the 4/3 estimate, not driver-queried",
            "Knight texture is a 1024 gradient atlas (detailed asset, "
            "stylised); HDRI is 1k external CC0",
        ],
    }
    (PROOF / "wave21_a04a05_proof.json").write_text(
        json.dumps(proof, indent=2))
    print(json.dumps({k: proof[k] for k in
                      ("timings_s", "wall_s", "rss_mib_peak",
                       "ablation_diffs_640x360", "checks",
                       "all_checks_pass")}, indent=2))
    print("closest preset pairs", proof["presets"]["closest_pairs"])


if __name__ == "__main__":
    main()
