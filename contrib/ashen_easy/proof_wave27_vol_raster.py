"""Wave27 proof: AREA13 Volumes 13 rows + AREA14 Raster 11 rows.

Generates proof/wave27_vol_raster.png (contact sheet, inspected) and
proof/wave27_vol_raster.json (exact rows + metrics).  Baseline
868/1038 (REMAINING-164.md exact reconstruction); wave26 claimed no
breadth flips in these areas, so all 24 are first claims here and
none overlap the wave23 volumes-raster rows (asserted below).
"""
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image, ImageDraw

from ashen_easy import cli_easy as cli
from ashen_easy import pbr_raster as R
from ashen_easy import volumes as V

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [
    ("Voxel volume core", "temperature field", "Volume.temperature/stats", "test_wave27_temperature_field"),
    ("Voxel volume core", "sample density", "Volume.sample_density/sample", "test_wave27_sample_density"),
    ("Voxel volume core", "sample temperature", "Volume.sample_temperature", "test_wave27_sample_temperature"),
    ("Volume step solver", "advection step", "Volume.advect (new)", "test_wave27_advection_step"),
    ("Volume step solver", "numpy pure agree", "Volume.step numpy vs pure", "test_wave27_numpy_pure_agree"),
    ("Volume presets", "all presets build step", "make_volume x8 + step", "test_wave27_all_presets_build_step"),
    ("Volume presets", "explosion preset", "make_volume('explosion')", "test_wave27_explosion_preset"),
    ("Volume presets", "preset validation", "validate_preset/make_volume (new)", "test_wave27_preset_validation"),
    ("Volume presets", "preset params", "preset_params (new)", "test_wave27_preset_params"),
    ("Volume rendering march", "ray miss", "Volume.march", "test_wave27_ray_miss"),
    ("Volume rendering march", "points sprites capped", "Volume.points/sprites", "test_wave27_points_sprites_capped"),
    ("Volume rendering march", "slice ascii stats", "Volume.slice_z/ascii_slice/stats", "test_wave27_slice_ascii_stats"),
    ("Volume rendering march", "gradient sample", "Volume.gradient", "test_wave27_gradient_sample"),
    ("Raster render PNG", "render input forms", "pbr_raster.render_png x4 forms (new)", "test_wave27_render_input_forms"),
    ("Raster render PNG", "resolution width height", "render/render_png width,height", "test_wave27_resolution_width_height"),
    ("Raster render PNG", "transparent background", "render(transparent=True) RGBA (new)", "test_wave27_transparent_background"),
    ("Raster render PNG", "render seed", "render(seed=) SSAO kernel (new)", "test_wave27_render_seed"),
    ("Raster shadows", "contact shadow", "render(contact_shadows=True) wave26 API", "test_wave27_contact_shadow"),
    ("Raster shadows", "shadow softness", "render(shadow_softness=0..4) PCF radius (new)", "test_wave27_shadow_softness"),
    ("Screen-space effects", "volumetric light shafts", "light_shafts_pass/render(light_shafts=) (new)", "test_wave27_volumetric_light_shafts"),
    ("Preview render", "preview json human", "cli preview --json / human", "test_wave27_preview_json_human"),
    ("Preview render", "dry run validates", "cli render --dry-run", "test_wave27_dry_run_validates"),
    ("Preview render", "preview preset", "cli preview_spec preset", "test_wave27_preview_preset"),
    ("Preview render", "fast preview spp", "preview_spec(spp=)+preview_render spp (new)", "test_wave27_fast_preview_spp"),
]
WAVE23_ROWS = {("Voxel volume core", "boundary clamp"),
               ("Volume step solver", "diffusion conserves"),
               ("Volume step solver", "dissipation decay"),
               ("Volume step solver", "wind moves"),
               ("Volume step solver", "hot rises cold not"),
               ("Volume presets", "campfire chimney emitters"),
               ("Raster render PNG", "render_png path"),
               ("Raster render PNG", "renderer missing explains"),
               ("Raster materials shading", "flag map construct"),
               ("Raster materials shading", "rigs construct scene"),
               ("Preview render", "preview counts plan"),
               ("Preview render", "preview writes nothing")}
assert not ({(p, s) for p, s, _, _ in ROWS} & WAVE23_ROWS), "double-count vs wave23"
assert len(ROWS) == 24 and len({(p, s) for p, s, _, _ in ROWS}) == 24

M = {}
TILES = []  # (label, PIL image)


def tile(label, img):
    TILES.append((label, img.convert("RGB")))


def vol_slice_img(vol, z=None, size=(256, 144)):
    """Density+temperature slice coloured with volumes.shade."""
    if z is None:
        z = vol.stats().centroid[2]
    nx, ny, nz = vol.resolution
    k = max(0, min(nz - 1, int((z - vol.origin[2]) / vol.cell[2])))
    arr = np.zeros((ny, nx, 3), np.uint8)
    for j in range(ny):
        for i in range(nx):
            idx = vol.index(i, j, k)
            rgb = V.shade(vol.density[idx], vol.temperature[idx], vol.tint,
                          vol.ambient)
            glow = min(1.0, vol.density[idx])
            arr[ny - 1 - j, i] = [min(255, int(c * 255 * (0.15 + glow)))
                                  for c in rgb]
    return Image.fromarray(arr).resize(size, Image.NEAREST)


def small(**kw):
    kw.setdefault("size", (4.0, 4.0, 4.0))
    kw.setdefault("resolution", (20, 20, 20))
    return V.Volume(**kw)


# ---- volumes -------------------------------------------------------------
v = small()
v.puff((0, 0, 2), radius=0.9, density=1.5, temperature=1300.0)
M["temperature_field"] = {"cells": len(v.temperature),
                          "max_K": round(max(v.temperature), 1),
                          "ambient_K": v.ambient}
M["sample_density"] = {"centre": round(v.sample_density((0, 0, 2)), 4),
                       "edge_x1.5": round(v.sample((1.5, 0, 2)), 4),
                       "outside_open": v.sample((50, 0, 2))}
M["sample_temperature"] = {"centre_K": round(v.sample_temperature((0, 0, 2)), 1),
                           "outside_K": v.sample_temperature((50, 0, 2))}
tile("vol temp+density slice (1300K puff)", vol_slice_img(v, 2.0))

adv = small(wind=(1.5, 0, 0), diffusion=0.0, dissipation=0.0,
            buoyancy=0.0, turbulence=0.0)
adv.puff((-1, 0, 2), radius=0.6, density=1.2, temperature=900.0)
before = vol_slice_img(adv, 2.0, (128, 144))
x0, tot0 = adv.stats().centroid[0], adv.stats().total_density
adv.advect(0.5)
after = vol_slice_img(adv, 2.0, (128, 144))
pair = Image.new("RGB", (256, 144))
pair.paste(before, (0, 0)); pair.paste(after, (128, 0))
M["advection_step"] = {"centroid_x_before": round(x0, 3),
                       "centroid_x_after_0.5s": round(adv.stats().centroid[0], 3),
                       "total_before": round(tot0, 3),
                       "total_after": round(adv.stats().total_density, 3)}
tile("advect only: before | after 0.5s wind", pair)


def run_np_pure():
    def run():
        vol = V.Volume(size=(4, 4, 4), resolution=(16, 16, 16),
                       wind=(0.8, 0.2, 0), diffusion=0.01,
                       dissipation=0.05, turbulence=0.1, seed=3)
        vol.puff((-0.5, 0, 1.5), radius=0.7, density=1.2, temperature=900.0)
        for _ in range(8):
            vol.step(1 / 24)
        return vol
    a = run()
    saved = V._np
    try:
        V._np = None
        b = run()
    finally:
        V._np = saved
    return a, b


np_vol, pure_vol = run_np_pure()
M["numpy_pure_agree"] = {
    "max_density_diff": round(max(abs(x - y) for x, y in
                                  zip(np_vol.density, pure_vol.density)), 6),
    "centroid_x_numpy": round(np_vol.stats().centroid[0], 4),
    "centroid_x_pure": round(pure_vol.stats().centroid[0], 4)}
tile("numpy step slice (pure agrees, see JSON)", vol_slice_img(np_vol))

preset_imgs = []
M["all_presets"] = {}
for name in sorted(V.PRESETS):
    vol = V.make_volume(name, seed=1)
    vol.step(1 / 24)
    M["all_presets"][name] = {"max_density": round(vol.stats().max_density, 3),
                              "max_K": round(vol.stats().max_temperature, 0),
                              "emitters": len(vol.emitters)}
    preset_imgs.append((name, vol_slice_img(vol, size=(64, 72))))
grid = Image.new("RGB", (256, 144))
for n, (name, im) in enumerate(preset_imgs):
    grid.paste(im, ((n % 4) * 64, (n // 4) * 72))
tile("all 8 presets build+step", grid)

exp = V.make_volume("explosion", seed=2)
exp0 = vol_slice_img(exp, size=(128, 144))
peak_t, peak_d = exp.stats().max_temperature, exp.stats().max_density
for _ in range(48):
    exp.step(1 / 24)
pair = Image.new("RGB", (256, 144))
pair.paste(exp0, (0, 0)); pair.paste(vol_slice_img(exp, size=(128, 144)), (128, 0))
M["explosion_preset"] = {"emitters": len(exp.emitters),
                         "peak_K": round(peak_t, 0),
                         "K_after_2s": round(exp.stats().max_temperature, 0),
                         "peak_density": round(peak_d, 3),
                         "density_after_2s": round(exp.stats().max_density, 3)}
tile("explosion: blast | cooled 2s", pair)

errors = []
for bad in (lambda: V.make_volume("lava"), lambda: V.make_volume("smoke", bogus=1),
            lambda: V.make_volume("fire", radius=-1),
            lambda: V.make_volume("smoke", seed=1.5)):
    try:
        bad()
        errors.append("NO ERROR (BUG)")
    except ValueError as exc:
        errors.append(str(exc)[:110])
M["preset_validation"] = {"rejected": errors,
                          "normalised": V.validate_preset(" Ground Fog ")["preset"]}
M["preset_params"] = {"explosion_defaults": V.preset_params("explosion")["defaults"],
                      "presets": sorted(V.preset_params())}
text = Image.new("RGB", (512, 288), (18, 20, 26))
d = ImageDraw.Draw(text)
lines = ["preset validation rejects:"] + ["- " + e for e in errors] + [
    "", "preset_params('explosion').defaults:",
    json.dumps(M["preset_params"]["explosion_defaults"])]
for n, line in enumerate(lines):
    d.text((8, 8 + n * 22), line[:78], fill=(220, 225, 235))
tile("preset validation + params", text.resize((256, 144)))

march_vol = small()
march_vol.puff((0, 0, 2), radius=0.9, density=1.5, temperature=1100.0)
miss = march_vol.march((-10, 10, 2), (1, 0, 0))
hit = march_vol.march((-10, 0, 2), (1, 0, 0))
M["ray_miss"] = {"miss_opacity": miss.opacity, "miss_distance": miss.distance,
                 "hit_opacity": round(hit.opacity, 4),
                 "hit_transmittance": round(hit.transmittance, 4)}
filled = small()
filled.fill(0.8, temperature=800.0)
pts = filled.points(max_points=50)
sprites = filled.sprites(max_points=50)
M["points_sprites_capped"] = {"points": len(pts), "sprites": len(sprites),
                              "alpha_range": [round(min(s["alpha"] for s in sprites), 3),
                                              round(max(s["alpha"] for s in sprites), 3)]}
art = march_vol.ascii_slice(2.0)
M["slice_ascii_stats"] = {"ascii": art.splitlines(),
                          "filled": march_vol.stats().filled,
                          "cells": march_vol.stats().cells}
M["gradient_sample"] = {"east_flank": [round(c, 3) for c in march_vol.gradient((0.5, 0, 2))],
                        "centre": [round(c, 3) for c in march_vol.gradient((0, 0, 2))]}
text = Image.new("RGB", (512, 288), (18, 20, 26))
d = ImageDraw.Draw(text)
lines = [f"ray miss opacity={miss.opacity} dist={miss.distance} | hit opacity={hit.opacity:.3f}",
         f"points capped={len(pts)} sprites={len(sprites)}",
         f"gradient east={[round(c,2) for c in march_vol.gradient((0.5,0,2))]}",
         "ascii_slice:"] + art.splitlines()
for n, line in enumerate(lines):
    d.text((8, 6 + n * 13), line[:80], fill=(220, 225, 235))
tile("march miss/hit, cap, gradient, ascii", text.resize((256, 144)))

# ---- raster --------------------------------------------------------------
ENV = R.Environment.procedural_sky(sun_dir=(0.4, 0.6, 0.3))
CAM = R.Camera(position=(0, 1.6, 4.5), look_at=(0, 0.5, 0))


def raster_scene():
    s = R.Scene(env=ENV)
    s.add(R.sphere(0.5), R.PBRMaterial("#c9973f", roughness=0.3, metallic=0.8),
          position=(0, 0.5, 0))
    s.add(R.plane(20), R.PBRMaterial("#333840", roughness=0.6), position=(0, 0, 0))
    s.light = R.DirectionalLight(direction=(0.4, 0.6, 0.3), intensity=3.0)
    return s


KW = dict(width=256, height=144, ssr=False, shadow_size=384)
forms = {}
with tempfile.TemporaryDirectory() as tmp:
    for name, src in (("tuple", (raster_scene(), CAM)), ("bare", raster_scene()),
                      ("dict_scene", {"scene": raster_scene(), "camera": CAM}),
                      ("items", {"items": [
                          {"shape": "sphere", "radius": 0.5, "color": "#c9973f",
                           "position": [0, 0.5, 0]},
                          {"shape": "plane", "size": 20, "position": [0, 0, 0]}]})):
        path = os.path.join(tmp, name + ".png")
        R.render_png(src, path, width=128, height=72, ssr=False, ssao=False,
                     shadow_size=128)
        with Image.open(path) as im:
            forms[name] = {"size": list(im.size), "mode": im.mode}
M["render_input_forms"] = forms
base = R.render(raster_scene(), CAM, ssao=False, **KW)
tile("raster render (tuple form) 256x144", Image.fromarray(base["image"]))

res = {}
for w, h in ((160, 90), (90, 160)):
    out = R.render(raster_scene(), CAM, width=w, height=h, ssr=False,
                   ssao=False, shadow_size=128)
    res[f"{w}x{h}"] = list(out["image"].shape)
M["resolution_width_height"] = res

trans = R.render(raster_scene(), CAM, transparent=True, ssao=False, **KW)
rgba = Image.fromarray(trans["image"], "RGBA")
checker = Image.new("RGB", rgba.size, (200, 200, 200))
cd = ImageDraw.Draw(checker)
for yy in range(0, rgba.size[1], 16):
    for xx in range(0, rgba.size[0], 16):
        if (xx // 16 + yy // 16) % 2:
            cd.rectangle([xx, yy, xx + 15, yy + 15], fill=(120, 120, 120))
checker.paste(rgba, (0, 0), rgba)
M["transparent_background"] = {
    "shape": list(trans["image"].shape),
    "corner_alpha": int(trans["image"][0, 0, 3]),
    "centre_alpha": int(trans["image"][80, 128, 3]),
    "clear_frac": round(float((trans["passes"]["alpha"] == 0).mean()), 3)}
tile("transparent RGBA on checker", checker)

seed_a = R.render(raster_scene(), CAM, seed=1, **KW)
seed_b = R.render(raster_scene(), CAM, seed=1, **KW)
seed_c = R.render(raster_scene(), CAM, seed=2, **KW)
diff = np.clip(np.abs(seed_a["image"].astype(int)
                      - seed_c["image"].astype(int)) * 6, 0, 255).astype(np.uint8)
M["render_seed"] = {"same_seed_identical": bool((seed_a["image"] == seed_b["image"]).all()),
                    "diff_seed_changed_px": int((seed_a["image"] != seed_c["image"]).any(2).sum())}
tile("seed1 vs seed2 SSAO diff x6", Image.fromarray(diff))

contact_off = R.render(raster_scene(), CAM, contact_shadows=False, ssao=False, **KW)
contact_on = R.render(raster_scene(), CAM, contact_shadows=True, ssao=False, **KW)
M["contact_shadow"] = {"min_factor": round(float(contact_on["passes"]["contact_shadow"].min()), 3),
                       "mean_off": round(float(contact_off["image"].mean()), 2),
                       "mean_on": round(float(contact_on["image"].mean()), 2)}
tile("contact shadows ON", Image.fromarray(contact_on["image"]))

soft_frac = {}
soft_imgs = {}
for soft in (0, 3):
    out = R.render(raster_scene(), CAM, ssao=False, shadow_softness=soft, **KW)
    sh = out["passes"]["shadow"]
    soft_frac[str(soft)] = round(float(((sh > 0.05) & (sh < 0.95)).mean()), 4)
    soft_imgs[soft] = Image.fromarray((sh * 255).astype(np.uint8)).convert("RGB") \
        .resize((128, 144))
pair = Image.new("RGB", (256, 144))
pair.paste(soft_imgs[0], (0, 0)); pair.paste(soft_imgs[3], (128, 0))
M["shadow_softness"] = {"intermediate_frac_by_radius": soft_frac}
tile("shadow pass softness 0 | 3", pair)

shaft_scene = R.Scene(env=R.Environment.procedural_sky(sun_dir=(0, 0.35, -1)))
for x in (-1.2, -0.4, 0.4, 1.2):
    shaft_scene.add(R.box((0.35, 3, 0.35)), R.PBRMaterial("#22262c", roughness=0.8),
                    position=(x, 1.5, 0))
shaft_scene.add(R.plane(20), R.PBRMaterial("#333840", roughness=0.7), position=(0, 0, 0))
shaft_scene.light = R.DirectionalLight(direction=(0, 0.35, -1), intensity=3.0)
shaft_cam = R.Camera(position=(0, 1.6, 5), look_at=(0, 1.2, 0))
shafts_off = R.render(shaft_scene, shaft_cam, light_shafts=0.0, ssao=False, **KW)
shafts_on = R.render(shaft_scene, shaft_cam, light_shafts=1.0, ssao=False, **KW)
M["volumetric_light_shafts"] = {
    "shaft_mean_hdr": round(float(shafts_on["passes"]["light_shafts"].mean()), 4),
    "image_mean_off": round(float(shafts_off["image"].mean()), 2),
    "image_mean_on": round(float(shafts_on["image"].mean()), 2)}
tile("light shafts ON (bars, sun behind)", Image.fromarray(shafts_on["image"]))

# ---- preview ---------------------------------------------------------------
GOOD = {"lighting": "sunset", "ground": "sand",
        "camera": {"view": "hero", "distance": 10},
        "width": 1280, "height": 720, "output": "out.png",
        "items": [{"shape": "box", "size": [2, 2, 1], "color": "terracotta"},
                  {"shape": "sphere", "radius": 0.5, "at": [0, 0, 1],
                   "material": "gold"}]}
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "scene.json")
    with open(path, "w") as fh:
        json.dump(GOOD, fh)
    outs = {}
    for label, argv in (("json", ["preview", "--json", path]),
                        ("human", ["preview", path]),
                        ("dry_run", ["render", "--dry-run", path]),
                        ("fast", ["preview", "--fast", path])):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(argv)
        outs[label] = {"code": code, "head": buf.getvalue()[:300]}
    M["preview_cli"] = outs
    M["preview_files_written"] = sorted(os.listdir(tmp))
M["preview_preset"] = cli.preview_spec({"preset": "colonnade"})["scene_objects"]
M["fast_preview_spp"] = {"plan_spp4": cli.preview_spec(GOOD, spp=4)["preview"],
                         "plan_spp64": cli.preview_spec(GOOD, spp=64)["preview"]}
pv1 = R.preview_render((raster_scene(), CAM), width=256, height=144, spp=1)
pv4 = R.preview_render((raster_scene(), CAM), width=256, height=144, spp=4)
M["fast_preview_spp"]["render"] = {
    "spp1_ms": pv1["elapsed_ms"], "spp4_ms": pv4["elapsed_ms"],
    "spp4_render_size": [pv4["render_width"], pv4["render_height"]],
    "changed_px": int((pv1["image"] != pv4["image"]).any(2).sum())}
crop1 = Image.fromarray(pv1["image"]).crop((88, 32, 168, 112)).resize((128, 144), Image.NEAREST)
crop4 = Image.fromarray(pv4["image"]).crop((88, 32, 168, 112)).resize((128, 144), Image.NEAREST)
pair = Image.new("RGB", (256, 144))
pair.paste(crop1, (0, 0)); pair.paste(crop4, (128, 0))
tile("preview crop spp1 | spp4", pair)

text = Image.new("RGB", (512, 288), (18, 20, 26))
d = ImageDraw.Draw(text)
lines = ["preview human:"] + outs["human"]["head"].splitlines()[:5] + [
    "", "dry-run: " + outs["dry_run"]["head"].splitlines()[0],
    "fast: " + [ln for ln in outs["fast"]["head"].splitlines()
                if "preview:" in ln][0],
    f"preset colonnade objects={M['preview_preset']}"]
for n, line in enumerate(lines):
    d.text((8, 8 + n * 22), line[:78], fill=(220, 225, 235))
tile("preview json/human/dry/fast/preset", text.resize((256, 144)))

# ---- contact sheet + json --------------------------------------------------
cols, tw, th, label_h = 4, 256, 144, 18
rows_n = (len(TILES) + cols - 1) // cols
sheet = Image.new("RGB", (cols * tw, rows_n * (th + label_h)), (10, 10, 12))
d = ImageDraw.Draw(sheet)
for n, (label, im) in enumerate(TILES):
    x, y = (n % cols) * tw, (n // cols) * (th + label_h)
    sheet.paste(im.resize((tw, th)), (x, y + label_h))
    d.text((x + 4, y + 3), label[:52], fill=(255, 220, 120))
os.makedirs(os.path.join(HERE, "proof"), exist_ok=True)
sheet_path = os.path.join(HERE, "proof", "wave27_vol_raster.png")
sheet.save(sheet_path)

report = {
    "wave": "wave27_vol_raster",
    "areas": "13 Volumes (13) + 14 Raster Rendering (11)",
    "baseline_breadth": "868/1038 (REMAINING-164.md exact; 874 headline retired)",
    "candidate_flips": 24,
    "candidate_breadth_if_all_flip": "892/1038",
    "area13": "23/36 -> 36/36", "area14": "31/42 -> 42/42",
    "no_double": "wave26 claimed no breadth flips in these areas; "
                 "asserted disjoint from wave23 volumes-raster 12 rows; "
                 "all 24 are exact REMAINING-164 rows for areas 13/14",
    "rows": [{"parent": p, "sub_feature": s, "api": a, "named_test": t}
             for p, s, a, t in ROWS],
    "metrics": M,
    "contact_sheet": "proof/wave27_vol_raster.png",
    "tiles": [label for label, _ in TILES],
}
json_path = os.path.join(HERE, "proof", "wave27_vol_raster.json")
with open(json_path, "w") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps({"sheet": sheet_path, "json": json_path,
                  "tiles": len(TILES), "rows": len(ROWS)}, indent=1))
