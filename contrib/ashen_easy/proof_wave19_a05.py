"""Wave19 A05 hero: core textures (normal+roughness+metallic maps),
triplanar mapping and procedural node, 720p.

Scene: voronoi-glaze lathe vase (ProceduralNode: colour/roughness/bump)
on a checker-procedural plinth, triplanar stone-tile floor + rotated
triplanar stone block (albedo/normal/roughness maps, no UV stretch),
ORM checker copper sphere (metallic_map.b + roughness_map.g), noise-
procedural backdrop slab. All maps generated locally in numpy (no
external assets); everything renders through stock core Renderer.

Run: xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
  /tmp/ashen-venv/bin/python contrib/ashen_easy/proof_wave19_a05.py
Outputs: proof/wave19_a05_hero_720p.png, wave19_a05_contact.png,
wave19_a05_{textures_off,triplanar_off,procedural_off}_320x180.png,
wave19_a05_proof.json. Budget: hero <= 120 s, freeze heavy 08:00 IST.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ashen_core import (Camera, Material, ProceduralNode, Renderer, Scene,
                        Sun, Texture, box, cylinder, lathe, ring)

PROOF = Path(__file__).parent / "proof"
CAM = Camera.look_at((5.2, -7.5, 3.4), (0, 0, 1.1), fov=42)


def stone_maps(n=512, tiles=4, seed=7):
    """Stone-tile albedo + tangent normal + roughness (mortar lines)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    cell = n // tiles
    tx, ty = xx // cell, yy // cell
    tint = rng.random((tiles, tiles))[ty, tx]
    grain = rng.random((n, n)) * 0.16
    mortar = ((xx % cell) < 5) | ((yy % cell) < 5)
    base = 0.42 + 0.30 * tint + grain
    albedo = np.stack([base * 1.05, base * 0.94, base * 0.80], axis=-1)
    albedo[mortar] = (0.23, 0.21, 0.19)
    height = np.where(mortar, 0.0, 0.6 + 0.4 * tint) + grain
    gy, gx = np.gradient(height)
    normal = np.stack([-gx * 2.2, gy * 2.2, np.ones_like(gx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    rough = np.where(mortar, 0.95, 0.35 + 0.45 * tint)
    to_tex = lambda a, **kw: Texture(  # noqa: E731
        n, n, (np.clip(a, 0, 1) * 255).astype("u1").tobytes(), **kw)
    return (to_tex(albedo), to_tex(normal * 0.5 + 0.5, color_space="linear"),
            Texture(n, n, (rough * 255).astype("u1").tobytes(), channels=1,
                    color_space="linear"))


def orm_checker(n=256, cells=16):
    """Packed ORM: G=roughness checker, B=metallic checker (offset)."""
    yy, xx = np.mgrid[0:n, 0:n]
    chk = ((xx * cells // n) + (yy * cells // n)) % 2
    orm = np.zeros((n, n, 3), dtype="u1")
    orm[..., 0] = 255                       # AO unused here
    orm[..., 1] = np.where(chk, 235, 35)    # roughness
    orm[..., 2] = np.where(chk, 30, 255)    # metallic
    return Texture(n, n, orm.tobytes(), color_space="linear",
                   filter="nearest")


def sphere(radius=0.62, sides=64):
    prof = [(max(radius * math.cos(a), 0.02), radius + radius * math.sin(a))
            for a in np.linspace(-math.pi / 2, math.pi / 2, 25)]
    return lathe(prof, sides=sides)


def build(mode="full"):
    """mode: full | textures_off | triplanar_off | procedural_off."""
    albedo, normal, rough = stone_maps()
    orm = orm_checker()
    mapping = "uv" if mode == "triplanar_off" else "triplanar"
    plain = mode == "textures_off"
    proc = None if mode in ("procedural_off", "textures_off") else True

    def stone(color, scale):
        if plain:
            return Material(color, roughness=0.8)
        return Material(color, roughness=1.0, texture=albedo,
                        normal_map=normal, normal_strength=1.4,
                        roughness_map=rough, mapping=mapping,
                        triplanar_scale=scale, triplanar_blend=6.0)

    scene = Scene(ambient=0.42, fog=0.004)
    scene.sun = Sun(direction=(-0.55, -0.45, 0.85), power=2.4)
    # Triplanar stone floor + backdrop + rotated block (UV would stretch).
    scene.add(box(16, 16, 0.2), stone("#ffffff", 0.32),
              position=(0, 0, -0.2), casts_shadow=False)
    scene.add(box(16, 0.3, 7), stone("#cfd8dc", 0.22),
              position=(0, 3.4, 0), casts_shadow=False)
    scene.add(box(1.5, 1.5, 1.5), stone("#ffe0b2", 0.8),
              position=(-2.5, 0.7, 0.75), rotation=(18, 0, 32))
    # Checker-procedural plinth.
    plinth = Material("#ffffff", roughness=0.55, procedural=(
        ProceduralNode("checker", scale=2.2, color_a="#263238",
                       color_b="#eceff1", roughness_a=0.25,
                       roughness_b=0.7, bump=0.25) if proc else None))
    scene.add(cylinder(1.05, 0.55, 64), plinth, position=(0, 0, 0))
    # Voronoi-glaze vase: procedural colour + roughness + bump, plus a
    # triplanar normal map for surface tooth.
    vase_prof = [(0.34, 0), (0.52, 0.12), (0.62, 0.55), (0.55, 1.05),
                 (0.34, 1.45), (0.30, 1.75), (0.42, 1.95), (0.44, 2.05)]
    glaze = Material("#ffffff", roughness=1.0,
                     normal_map=None if plain else normal,
                     normal_strength=0.35, mapping=mapping,
                     triplanar_scale=2.4,
                     procedural=ProceduralNode(
                         "voronoi", scale=3.2, distortion=0.35,
                         color_a="#0d5c63", color_b="#d9c9a3",
                         roughness_a=0.08, roughness_b=0.6, bump=0.5)
                     if proc else None)
    if plain:
        glaze = Material("#0d5c63", roughness=0.35)
    scene.add(lathe(vase_prof, sides=96), glaze, position=(0, 0, 0.55))
    # ORM copper sphere: roughness_map.g + metallic_map.b checker.
    copper = Material("#b87333", roughness=1.0, metallic=1.0,
                      roughness_map=None if plain else orm,
                      metallic_map=None if plain else orm)
    if plain:
        copper = Material("#b87333", roughness=0.35, metallic=0.9)
    scene.add(sphere(), copper, position=(2.35, -0.5, 0.62))
    scene.add(cylinder(0.75, 0.18, 48), stone("#ffffff", 0.9),
              position=(2.35, -0.5, 0))
    # Noise-procedural ring + wave-procedural slab.
    ring_mat = Material("#ffffff", roughness=0.4, metallic=0.65,
                        procedural=ProceduralNode(
                            "noise", scale=2.6, detail=5, distortion=0.6,
                            color_a="#37474f", color_b="#ffb300",
                            metallic_a=0.9, metallic_b=0.25, bump=0.6)
                        if proc else None)
    if plain:
        ring_mat = Material("#ffb300", roughness=0.4, metallic=0.65)
    scene.add(ring(0.62, 0.17, 96, 24), ring_mat,
              position=(-2.4, -1.15, 1.15), rotation=(72, 0, 18))
    wave_mat = Material("#ffffff", roughness=0.5, procedural=(
        ProceduralNode("wave", scale=1.8, distortion=0.8,
                       color_a="#1a237e", color_b="#80deea",
                       roughness_a=0.15, roughness_b=0.75, bump=0.8)
        if proc else None))
    if plain:
        wave_mat = Material("#1a237e", roughness=0.5)
    scene.add(box(1.7, 0.22, 2.3), wave_mat, position=(2.75, 1.15, 1.15),
              rotation=(0, 0, -24))
    return scene


def stats(img):
    return {"size": [int(img.shape[1]), int(img.shape[0])],
            "unique_colours": int(len(np.unique(
                img.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1) for v in img.mean(axis=(0, 1))],
            "black_frac": round(float((img.max(axis=2) < 8).mean()), 4)}


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.time()
    renderer = Renderer(1280, 720, 1536, samples=4)
    hero = renderer.render(build("full"), CAM)
    hero_s = time.time() - t0
    renderer.close()
    Image.fromarray(hero).save(PROOF / "wave19_a05_hero_720p.png")

    small = Renderer(320, 180, 512, samples=2)
    ablations = {}
    for mode in ("full", "textures_off", "triplanar_off", "procedural_off"):
        img = small.render(build(mode), CAM)
        ablations[mode] = img
        if mode != "full":
            Image.fromarray(img).save(PROOF / f"wave19_a05_{mode}_320x180.png")
    small.close()

    tiles = [("hero 720p (downscaled)", np.asarray(
        Image.fromarray(hero).resize((426, 240))))] + [
        (m, np.asarray(Image.fromarray(ablations[m]).resize((426, 240))))
        for m in ("textures_off", "triplanar_off", "procedural_off")]
    contact = Image.new("RGB", (426 * 2, 240 * 2 + 24), (18, 18, 18))
    draw = ImageDraw.Draw(contact)
    for i, (label, tile) in enumerate(tiles):
        x, y = (i % 2) * 426, (i // 2) * 240
        contact.paste(Image.fromarray(tile), (x, y))
        draw.rectangle([x, y, x + 190, y + 16], fill=(0, 0, 0))
        draw.text((x + 4, y + 3), label, fill=(255, 255, 255))
    contact.save(PROOF / "wave19_a05_contact.png")

    diffs = {}
    for mode in ("textures_off", "triplanar_off", "procedural_off"):
        d = np.abs(ablations["full"].astype(int)
                   - ablations[mode].astype(int))
        diffs[mode] = {"mean_abs_diff": round(float(d.mean()), 2),
                       "changed_frac_gt8": round(
                           float((d.max(axis=2) > 8).mean()), 4)}
    checks = {
        "hero_1280x720": hero.shape == (720, 1280, 3),
        "hero_rich_not_black": stats(hero)["unique_colours"] > 20000
        and stats(hero)["black_frac"] < 0.05,
        "hero_within_120s": hero_s <= 120,
        **{f"{m}_moves_pixels": diffs[m]["changed_frac_gt8"] > 0.03
           for m in diffs},
    }
    proof = {
        "wave": "wave19 A05 core textures normal/rough triplanar procedural",
        "scene": "voronoi-glaze vase (procedural colour/rough/bump + "
                 "triplanar normal) on checker-procedural plinth, "
                 "triplanar stone floor/backdrop/rotated block (albedo+"
                 "normal+roughness maps), ORM copper sphere "
                 "(roughness_map.g, metallic_map.b), noise-procedural "
                 "metal ring, wave-procedural slab; stock core GL, "
                 "sun+shadows, MSAA4",
        "maps": "all generated locally in numpy (stone 512, ORM 256); "
                "no external assets",
        "budget_predeclared": {"hero_s_max": 120, "freeze_heavy_before":
                               "08:00 IST"},
        "measured": {"hero_s_incl_renderer_init": round(hero_s, 2),
                     "wall_s": round(time.time() - t0, 2)},
        "hero": stats(hero),
        "ablation_diffs_vs_full_320": diffs,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "honest_limits": [
            "core PBR is the existing approx (Blinn-ish spec, ambient "
            "metal term): roughness/metallic maps modulate it, they do "
            "not turn it into GGX",
            "triplanar back-facing planes mirror the texture (standard "
            "whiteout-blend limit)",
            "procedural node is one node per material (no node graph / "
            "chaining in core); factor outputs are colour/rough/metal/"
            "bump only",
        ],
    }
    (PROOF / "wave19_a05_proof.json").write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
