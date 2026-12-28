"""ADVANCED hero still: sunset tide-temple, Ashen Core GL + ashen_easy multilight.

Run (headless):
  xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 \
    /tmp/ashen-venv/bin/python contrib/ashen_easy/proof/hero_advanced.py \
    --width 1280 --height 720 --out /tmp/hero_v1.png
Final: --width 3840 --height 2160 --shadow 4096 --downscale 1920x1080 --grade
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # contrib/
from ashen_core import Camera, Material, Renderer, Scene, Sun, box, cylinder, prism, ring, save_png
from ashen_core.scene import Mesh, Texture
from ashen_easy.lights import SunLight, PointLight, SpotLight, AreaLight
from ashen_easy.multilight import install_multilight

# ---------------- smooth geometry (Ashen Mesh API, smooth normals) ----------------
def smooth_sphere(radius=1.0, seg=96, rings=64):
    verts, norms, faces, uvs = [], [], [], []
    for j in range(rings + 1):
        phi = math.pi * j / rings
        for i in range(seg + 1):
            th = math.tau * i / seg
            n = (math.sin(phi) * math.cos(th), math.sin(phi) * math.sin(th), math.cos(phi))
            verts.append(tuple(radius * c for c in n)); norms.append(n)
            uvs.append((i / seg, 1 - j / rings))
    for j in range(rings):
        for i in range(seg):
            a = j * (seg + 1) + i; b = a + 1; c = a + seg + 1; d = c + 1
            faces += [(a, c, b), (b, c, d)]
    ids = np.asarray(faces).ravel()
    return Mesh(np.asarray(verts, 'f4')[ids], np.asarray(norms, 'f4')[ids],
                np.asarray(uvs, 'f4')[ids])

def smooth_lathe(profile, sides=128):
    """profile [(r,z)...] bottom->top, smooth side normals, flat caps."""
    verts, norms, uvs, faces = [], [], [], []
    prof = [(float(r), float(z)) for r, z in profile]
    for k, (r, z) in enumerate(prof):
        r0, z0 = prof[max(k - 1, 0)]; r1, z1 = prof[min(k + 1, len(prof) - 1)]
        dr, dz = r1 - r0, z1 - z0
        ln = math.hypot(dz, dr) or 1.0
        nr, nz = dz / ln, -dr / ln  # outward
        for i in range(sides + 1):
            a = math.tau * i / sides; ca, sa = math.cos(a), math.sin(a)
            verts.append((r * ca, r * sa, z)); norms.append((nr * ca, nr * sa, nz))
            uvs.append((i / sides, k / (len(prof) - 1)))
    for k in range(len(prof) - 1):
        for i in range(sides):
            a = k * (sides + 1) + i; b = a + 1; c = a + sides + 1; d = c + 1
            faces += [(a, b, c), (b, d, c)]
    ids = np.asarray(faces).ravel()
    return Mesh(np.asarray(verts, 'f4')[ids], np.asarray(norms, 'f4')[ids],
                np.asarray(uvs, 'f4')[ids])

def fin_mesh(w=0.34, h=4.0, depth=0.55):
    """Chamfered tapered fin profile in XZ, extruded in Y (prism)."""
    x = w / 2; c = min(0.09, x * 0.7)
    prof = [(-x, 0), (x, 0), (x * 0.72, h - c * 2), (x * 0.72 - c, h),
            (-x * 0.72 + c, h), (-x * 0.72, h - c * 2)]
    return prism(prof, depth)

# ---------------- procedural textures ----------------
def _noise(rng, size, cells):
    small = rng.random((cells, cells)).astype('f4')
    img = Image.fromarray((small * 255).astype('u1')).resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype='f4') / 255.0

def marble_texture(size=1024, base=(0.82, 0.80, 0.76), vein=(0.32, 0.36, 0.40), seed=7):
    rng = np.random.default_rng(seed)
    n = sum(_noise(rng, size, c) * w for c, w in [(4, .45), (8, .3), (16, .17), (32, .08)])
    yy, xx = np.mgrid[0:size, 0:size].astype('f4') / size
    veins = np.abs(np.sin((xx * 3.1 + yy * 1.7 + n * 4.2) * math.pi))
    veins = np.power(1 - veins, 14)
    mottle = 0.92 + 0.13 * n
    rgb = np.empty((size, size, 3), 'f4')
    for k in range(3):
        rgb[..., k] = base[k] * mottle * (1 - veins * 0.75) + vein[k] * veins * 0.75
    data = (np.clip(rgb, 0, 1) * 255).astype('u1')
    return Texture(size, size, data.tobytes(), channels=3, uv_scale=(2, 2), anisotropy=8)

def tile_texture(size=1024, seed=11):
    rng = np.random.default_rng(seed)
    n = sum(_noise(rng, size, c) * w for c, w in [(8, .5), (32, .3), (128, .2)])
    yy, xx = np.mgrid[0:size, 0:size]
    grout = ((xx % 256) < 7) | ((yy % 256) < 7)
    checker = (((xx // 256) + (yy // 256)) % 2) * 0.06
    base = 0.30 + 0.16 * n + checker
    rgb = np.stack([base * 0.96, base * 1.02, base * 1.10], -1)
    rgb[grout] *= 0.35
    data = (np.clip(rgb, 0, 1) * 255).astype('u1')
    return Texture(size, size, data.tobytes(), channels=3, uv_scale=(3, 10), anisotropy=8)

# ---------------- scene ----------------
SUN_DIR = (-0.68, 0.55, 0.26)

def build():
    scene = Scene(sun=Sun(SUN_DIR, 3.6, (1.0, 0.62, 0.34)), ambient=0.10,
                  horizon=(0.47, 0.39, 0.37), zenith=(0.0, 0.03, 0.20),
                  fog=0.010, reflection_z=0.0, surface_time=1.7)
    marble = Material("#ffffff", 0.32, 0.0, grain=0.08, texture=marble_texture(base=(0.42,0.40,0.38), vein=(0.24,0.27,0.30)))
    dark_marble = Material("#5a6672", 0.38, 0.05, grain=0.25,
                           texture=marble_texture(base=(0.36, 0.40, 0.45), vein=(0.10, 0.12, 0.15), seed=19))
    tiles = Material("#a89e92", 0.42, 0.0, grain=0.15, texture=tile_texture(), reflection=0.35)
    basalt = Material("#1d2b33", 0.92, 0.0, grain=0.85)
    basalt_far = Material("#22363f", 0.95, 0.0, grain=0.6)
    gold = Material("#7a520c", 0.07, 1.0)
    gold_sat = Material("#a87414", 0.18, 1.0)
    copper = Material("#6e3a1e", 0.16, 1.0, grain=0.18)
    teal = Material("#0a5f68", 0.26, 0.2, grain=0.12)
    teal_dark = Material("#073a44", 0.32, 0.15, grain=0.15)
    lapis = Material("#10245e", 0.10, 0.4, grain=0.5)
    red = Material("#c22e1c", 0.30, 0.1)
    water = Material("#062a3a", 0.08, 0.3, reflection=1.0)
    lamp = Material("#ffd9a0", 0.4, 0.0)

    # water + causeway leading in from foreground
    scene.add(box(220, 220, 0.2), water, (0, 30, -0.2), casts_shadow=False)
    scene.add(box(3.2, 22, 0.22), tiles, (2.9, -10.2, -0.10), rotation=(0, 0, 23))
    for sx in (-1, 1):  # gold causeway rails
        ox, oy = sx * 1.52 * math.cos(math.radians(23)), sx * 1.52 * math.sin(math.radians(23))
        scene.add(box(0.09, 22, 0.07), gold_sat, (2.9 + ox, -10.2 + oy, 0.12),
                  rotation=(0, 0, 23))

    # stepped circular plinth
    scene.add(cylinder(5.6, 0.5, 128), basalt, (0, 0, -0.25))
    scene.add(cylinder(4.9, 0.42, 128), dark_marble, (0, 0, 0.25))
    scene.add(ring(4.9, 0.055, 160, 12), gold, (0, 0, 0.67))
    scene.add(cylinder(4.15, 0.40, 128), marble, (0, 0, 0.67))
    scene.add(ring(4.15, 0.045, 160, 12), copper, (0, 0, 1.07))
    scene.add(cylinder(3.35, 0.34, 128), dark_marble, (0, 0, 1.07))
    top = 1.41
    for rr in (2.55, 3.05):
        scene.add(ring(rr, 0.028, 160, 8), gold_sat, (0, 0, top + 0.012))

    # enamel fin arc behind hero (tallest centre, travelling heights)
    for i in range(11):
        u = i / 10; ang = math.radians(-62 + 124 * u)
        h = 2.6 + 3.9 * math.sin(math.pi * u) ** 1.4
        x, y = 2.85 * math.sin(ang), 1.55 + 1.15 * math.cos(ang) * 0.55
        mat = teal if i % 2 == 0 else teal_dark
        scene.add(fin_mesh(0.36, h, 0.5), mat, (x, y, top), rotation=(0, 0, -math.degrees(ang) * 0.55))
        scene.add(box(0.07, 0.54, h * 0.92), copper, (x, y - 0.01, top + h * 0.04),
                  rotation=(0, 0, -math.degrees(ang) * 0.55))
        scene.add(box(0.30, 0.52, 0.10), gold, (x, y, top + h + 0.02),
                  rotation=(0, 0, -math.degrees(ang) * 0.55))

    # hero: copper ring (vertical, slight tilt) + gold sphere + lapis moon
    scene.add(ring(2.55, 0.20, 192, 24), copper, (0, 0.55, top + 2.75), rotation=(90, 0, -8))
    scene.add(ring(2.55, 0.055, 192, 12), gold, (0, 0.30, top + 2.75), rotation=(90, 0, -8))
    scene.add(smooth_sphere(1.02), gold, (0, 0.45, top + 2.75))
    scene.add(smooth_sphere(0.34, 64, 48), lapis, (1.85, -0.15, top + 3.85))
    scene.add(smooth_sphere(0.20, 64, 48), red, (-2.05, 0.1, top + 1.75))
    # pedestal vase under ring
    vase = smooth_lathe([(0.85, 0), (0.92, 0.14), (0.55, 0.42), (0.42, 0.95),
                         (0.52, 1.35), (0.78, 1.52), (0.80, 1.62)])
    scene.add(vase, dark_marble, (0, 0.45, top))
    scene.add(ring(0.80, 0.045, 96, 10), gold, (0, 0.45, top + 1.60))

    # flanking obelisks with gold pyramid caps (prism) + side spheres on plinths
    for sx in (-1, 1):
        scene.add(fin_mesh(0.85, 4.6, 0.85), basalt, (sx * 4.35, 1.7, 0.25))
        scene.add(box(0.95, 0.95, 0.30), marble, (sx * 4.35, 1.7, 0.10))
        scene.add(box(0.72, 0.72, 0.16), gold_sat, (sx * 4.35, 1.7, 4.78))
        scene.add(smooth_sphere(0.30, 56, 42), gold, (sx * 4.35, 1.7, 5.22))
        scene.add(cylinder(0.55, 0.9, 64), marble, (sx * 3.35, -1.9, 0.67))
        scene.add(smooth_sphere(0.46, 72, 54), lapis if sx < 0 else Material("#3f2010", 0.06, 1.0),
                  (sx * 3.35, -1.9, 2.10))

    # lantern posts along causeway (bright globes; point lights below)
    lantern_xy = []
    for i, t in enumerate((4.8, 7.8, 10.8)):
        for sx in (-1, 1):
            # point t metres from plinth along causeway axis, offset sideways
            ax, ay = math.sin(math.radians(23)), -math.cos(math.radians(23))
            px, py = math.cos(math.radians(23)), math.sin(math.radians(23))
            x = ax * t + sx * 2.0 * px; y = ay * t + sx * 2.0 * py
            scene.add(cylinder(0.055, 1.5, 16), basalt, (x, y, 0.0))
            scene.add(smooth_sphere(0.13, 40, 30), lamp, (x, y, 1.62))
            lantern_xy.append((x, y, 1.68))

    # background ruins + basalt ranges (fog silhouettes), reeds in water
    rng = np.random.default_rng(3)
    for i in range(44):
        x = -48 + i * 2.25 + rng.uniform(-0.5, 0.5)
        if abs(x) < 8: continue
        h = rng.uniform(1.8, 5.2) * (0.55 + abs(x) / 55); y = rng.uniform(42, 58)
        scene.add(fin_mesh(rng.uniform(1.8, 3.4), h, 2.4), basalt_far, (x, y, -0.3),
                  rotation=(0, 0, rng.uniform(-8, 8)), casts_shadow=False)
    for sx in (-1, 1):  # mid-distance islets with a lone fin
        scene.add(cylinder(2.6, 0.5, 64), basalt_far, (sx * 15.5, 11.5, -0.35), casts_shadow=False)
        scene.add(fin_mesh(0.7, 3.4, 0.7), basalt_far, (sx * 15.5, 11.5, 0.15),
                  rotation=(0, 0, sx * 10), casts_shadow=False)
        scene.add(smooth_sphere(0.42, 48, 36), copper, (sx * 14.4, 10.4, 0.55), casts_shadow=False)
    reed = cylinder(0.022, 1.0, 6)
    for i in range(0):
        x = rng.uniform(-16, 16); y = rng.uniform(-13, 12)
        if math.hypot(x, y) < 6.4 or abs(x - 0.6) < 2.4: continue
        scene.add(reed, teal_dark, (x, y, -0.15), rotation=(rng.uniform(-5, 5), rng.uniform(-5, 5), 0),
                  scale=(1, 1, rng.uniform(0.7, 1.7)), casts_shadow=False)

    camera = Camera.look_at((7.4, -18.0, 4.4), (-0.6, 0.8, 3.15), fov=38)
    lights = [
        SunLight(name="sunset_key", power=3.6, direction=SUN_DIR, color=(1.0, 0.62, 0.34)),
        AreaLight(name="cool_fill", power=85, position=(-10, -14, 9), target=(0, 0, 3),
                  color=(0.45, 0.62, 1.0), width=9, height=6),
        PointLight(name="warm_front", power=38, position=(9, -7, 6.5), color=(1.0, 0.72, 0.45), radius=0.6),
        SpotLight(name="teal_rim", power=520, position=(10, 12, 9), target=(0, 0.5, 4.2),
                  color=(0.25, 0.95, 0.95), cone_deg=42, blend=0.6),
        PointLight(name="ring_glow", power=8, position=(0, -1.6, top + 2.75), color=(1.0, 0.66, 0.30), radius=0.9),
        PointLight(name="lantern_L", power=14, position=lantern_xy[0], color=(1.0, 0.70, 0.38), radius=0.25),
        PointLight(name="lantern_R", power=14, position=lantern_xy[1], color=(1.0, 0.70, 0.38), radius=0.25),
    ]
    return scene, camera, lights

def grade(img):
    im = Image.fromarray(img)
    im = ImageEnhance.Color(im).enhance(1.12)
    im = ImageEnhance.Contrast(im).enhance(1.06)
    w, h = im.size
    yy, xx = np.mgrid[0:h, 0:w].astype('f4')
    d = np.sqrt(((xx - w / 2) / (w * 0.72)) ** 2 + ((yy - h / 2) / (h * 0.72)) ** 2)
    vig = np.clip(1 - 0.34 * np.clip(d - 0.45, 0, None) ** 2, 0.62, 1)
    return (np.asarray(im, 'f4') * vig[..., None]).clip(0, 255).astype('u1')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--shadow", type=int, default=2048)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--out", default="/tmp/hero.png")
    ap.add_argument("--downscale", default="")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--no-multilight", action="store_true")
    args = ap.parse_args()
    scene, camera, lights = build()
    tris = sum(len(o.mesh.positions) // 3 for o in scene.objects)
    t0 = time.time()
    with Renderer(width=args.width, height=args.height, shadow_size=args.shadow,
                  samples=args.samples) as r:
        device = r.device
        if args.no_multilight:
            img = r.render(scene, camera)
        else:
            try:
                handle = install_multilight(r, lights, shadows=True)
            except RuntimeError as exc:  # area_ltc table not fitted yet (concurrent work)
                print("multilight LTC fallback:", exc)
                import types
                stub = types.ModuleType("ashen_easy.area_ltc")
                stub.create_ltc_textures = lambda ctx: None
                stub.bind_ltc_textures = lambda prog, tex: None
                sys.modules["ashen_easy.area_ltc"] = stub
                import ashen_easy as _pkg; _pkg.area_ltc = stub
                lights = [SpotLight(name=l.name, power=l.power * 1.5, position=l.position,
                                    target=l.target, color=l.color, cone_deg=72, blend=0.9)
                          if isinstance(l, AreaLight) else l for l in lights]
                handle = install_multilight(r, lights, shadows=True)
            with handle:
                img = r.render(scene, camera)
    render_s = time.time() - t0
    raw_path = args.out
    save_png(raw_path, img)
    final = img
    if args.downscale:
        dw, dh = (int(v) for v in args.downscale.lower().split("x"))
        final = np.asarray(Image.fromarray(img).resize((dw, dh), Image.LANCZOS))
    if args.grade:
        final = grade(final)
    final_path = raw_path.replace(".png", "_final.png") if (args.downscale or args.grade) else raw_path
    if final_path != raw_path:
        save_png(final_path, final)
    info = dict(out=raw_path, final=final_path, render_size=[args.width, args.height],
                final_size=[int(final.shape[1]), int(final.shape[0])],
                shadow=args.shadow, samples=args.samples, objects=len(scene.objects),
                triangles=int(tris), lights=[l.name for l in lights],
                device=device, render_seconds=round(render_s, 2),
                mean_rgb=[round(float(v), 1) for v in img.reshape(-1, 3).mean(0)],
                clipped_white_frac=round(float((img > 250).all(-1).mean()), 4),
                near_black_frac=round(float((img < 8).all(-1).mean()), 4))
    print(json.dumps(info, indent=1))
    Path(raw_path.replace(".png", ".json")).write_text(json.dumps(info, indent=1))

if __name__ == "__main__":
    main()
