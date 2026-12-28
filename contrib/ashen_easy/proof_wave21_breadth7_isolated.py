"""Wave21 breadth7 isolated proofs: geometry/scatter/GN/instancing.

12 frozen rows, unflipped at breadth 481 (CHECKLIST-FINAL 457 + wave20
+24; wave21 breadth1-3 rows are units/camera/materials, no overlap).
Parents at 5/6 first (Mesh data core, Instance on points, Forest),
then Instancing performance + Raster instancing/culling (4/6 -> 6/6),
Grid/ring/line distributions (2/6 -> 6/6), Rocks preset advance.
Each panel isolates one row, asserts numerically before writing.
New API this wave: Model.set_attribute/attribute, instancing.
occlusion_mask, instancing.lod_level/lod_levels, rocks(colors=...).
CHECKLIST-FINAL NOT edited. Local only, freeze 07:40 IST.
Writes proof/wave21_breadth7_*.png (12 + contact) + JSON.
Run: python3 proof_wave21_breadth7_isolated.py
"""
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import benchmark as bench  # noqa: E402
from ashen_easy import instancing as inst  # noqa: E402
from ashen_easy import scatter as sc  # noqa: E402
from ashen_easy.formats import Model  # noqa: E402
from ashen_easy.scene_easy import EasyScene  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = (80, 200, 255), (255, 200, 80), (110, 230, 140), (255, 110, 160)
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def save(img, slug):
    img.save(PROOF / f"wave21_breadth7_{slug}.png")
    return f"wave21_breadth7_{slug}.png"


def hexcol(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def topdown(d, pts, box, colors=None, r=7, outline=None, bounds=None):
    x0, y0, x1, y1 = box
    xs = [p[0] for p in pts] or [0]
    ys = [p[1] for p in pts] or [0]
    if bounds:
        lo_x, hi_x, lo_y, hi_y = bounds
    else:
        lo_x, hi_x = min(xs + [-1]), max(xs + [1])
        lo_y, hi_y = min(ys + [-1]), max(ys + [1])
    sx = (x1 - x0) / max(hi_x - lo_x, 1e-9)
    sy = (y1 - y0) / max(hi_y - lo_y, 1e-9)
    s = min(sx, sy)
    for i, p in enumerate(pts):
        cx = x0 + (p[0] - lo_x) * s
        cy = y1 - (p[1] - lo_y) * s
        col = colors[i] if colors else CYAN
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col,
                  outline=outline)
    return s


class FakeMaterial:
    def __init__(self, rgb=(0.5, 0.25, 0.125)):
        self._rgb = np.array(rgb)
        self.roughness, self.metallic = 0.7, 0.1
        self.grain, self.reflection = 0.2, 0.3

    def linear_rgb(self):
        return self._rgb.copy()

    def __hash__(self):
        return hash(tuple(self._rgb))

    def __eq__(self, other):
        return isinstance(other, FakeMaterial) and hash(self) == hash(other)


def fake_scene(count=10, seed=7):
    rng = np.random.default_rng(seed)
    objects = []
    for i in range(count):
        pos = rng.normal(size=(36, 3)).astype("f4")
        nor = rng.normal(size=(36, 3))
        nor /= np.linalg.norm(nor, axis=1, keepdims=True)
        objects.append(SimpleNamespace(
            mesh=SimpleNamespace(positions=pos, normals=nor.astype("f4")),
            material=FakeMaterial(), position=rng.normal(size=3),
            transform=np.eye(3), casts_shadow=bool(i % 3)))
    return SimpleNamespace(objects=objects)


def p01_custom_attributes(m):
    model = Model(vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
                  faces=[(0, 1, 2), (0, 1, 3)])
    model.set_attribute("heat", [0.0, 0.5, 1.0, 0.25])
    model.set_attribute("zone", ["a", "b"], domain="face")
    assert model.attribute("heat") == [0.0, 0.5, 1.0, 0.25]
    try:
        model.set_attribute("bad", [1, 2, 3])
        raise AssertionError("no raise")
    except ValueError as e:
        assert "needs 4 values" in str(e)
    img, d = canvas("01 MESH CORE: custom attributes (new API)",
                    "Model.set_attribute heat/point + zone/face; "
                    "wrong length raises with count")
    pts = [(140, 420), (480, 420), (310, 130), (700, 180)]
    heat = model.attribute("heat")
    for a, b in [(0, 1), (1, 2), (2, 0), (0, 3), (3, 1)]:
        d.line([pts[a], pts[b]], fill=GREY, width=2)
    for (x, y), hv in zip(pts, heat):
        col = (int(255 * hv), int(200 * (1 - hv)), 60)
        d.ellipse([x - 26, y - 26, x + 26, y + 26], fill=col)
        d.text((x - 18, y - 6), f"{hv:.2f}", fill=WHITE)
    d.text((560, 330), "zone face0='a' face1='b'", fill=CYAN)
    d.text((560, 360), "names: heat, zone", fill=GREEN)
    d.text((560, 390), "3 values -> ValueError needs 4", fill=AMBER)
    m["metrics"] = {"heat": heat, "zone": model.attribute("zone")}
    return save(img, "01_custom_attributes")


def p02_color_per_instance(m):
    cloud = sc.grid_points(rows=4, cols=5, spacing=2.0)
    cloud = cloud.with_attribute("t", lambda p, i: (p[0] + 4) / 8)
    cloud = sc.color_ramp_attribute(cloud, "t",
                                    stops=[(0, "#ff0000"), (1, "#00c8ff")])
    insts = sc.instance_on_points(
        cloud, variants={"cone": {"shape": "cone", "radius": 0.5,
                                  "height": 1.5, "color": "grey"}},
        seed=3, scale=1.0, rotation_z=0)
    items = insts.to_items()
    colors = [it["color"] for it in items]
    assert len(set(colors)) == 5 and "#ff0000" in colors
    img, d = canvas("02 INSTANCE ON POINTS: color per instance",
                    "color_ramp attribute -> item color; spec grey "
                    "overridden, 5 column colours")
    topdown(d, [it["at"] for it in items], (90, 90, 870, 450),
            colors=[hexcol(c) for c in colors], r=34)
    d.text((40, 490), "left #ff0000 -> right #00c8ff exact endpoints",
           fill=GREEN)
    m["metrics"] = {"instances": len(items),
                    "distinct_colors": len(set(colors))}
    return save(img, "02_color_per_instance")


def p03_add_forest(m):
    easy = EasyScene()
    trees = sc.add_forest(easy, count=20, seed=2)
    scene, _cam = easy.build()
    assert len(trees) == 20 and len(scene.objects) > 20
    assert all(math.hypot(x, y) >= 4 - 1e-9 for x, y, _ in trees.positions)
    img, d = canvas("03 FOREST: add_forest one call",
                    f"add_forest(easy,count=20) -> {len(scene.objects)} "
                    "scene objects, clearing r=4 empty (top-down)")
    cols = {"pine": (46, 93, 58), "oak": (110, 160, 80),
            "birch": (170, 200, 120)}
    bnd = (-17, 17, -12, 12)
    s = topdown(d, trees.positions, (180, 80, 780, 470),
                colors=[cols[i.variant] for i in trees], r=16, bounds=bnd)
    ccx = 180 + (0 - bnd[0]) * s
    ccy = 470 - (0 - bnd[2]) * s
    d.ellipse([ccx - 4 * s, ccy - 4 * s, ccx + 4 * s, ccy + 4 * s],
              outline=AMBER, width=3)
    d.text((ccx - 30, ccy + 4 * s + 6), "clearing r=4", fill=AMBER)
    d.text((40, 490), f"variants {trees.variant_counts()}", fill=CYAN)
    m["metrics"] = {"trees": len(trees), "scene_objects": len(scene.objects),
                    "variants": trees.variant_counts()}
    return save(img, "03_add_forest_one_call")


def p04_moved_repack(m):
    scene, cache = fake_scene(), bench.GeometryCache()
    bench.fast_geometry(scene, cache)
    before = [tuple(o.position) for o in scene.objects]
    scene.objects[3].position = np.array([10.0, 0.0, 0.0])
    vertices, _ = bench.fast_geometry(scene, cache)
    ref_v, _ = bench.naive_geometry(scene)
    assert np.allclose(vertices, ref_v, rtol=1e-5, atol=1e-5)
    assert cache.hits == 0 and cache.chunk_hits == 9
    img, d = canvas("04 INSTANCING PERF: moved object repack",
                    "GeometryCache: whole-scene miss, 9/10 chunks reused, "
                    "output = naive")
    bnd = (-3, 11, -3, 3)
    topdown(d, before, (60, 90, 440, 430), colors=[GREY] * 10, r=10,
            bounds=bnd)
    topdown(d, [tuple(o.position) for o in scene.objects],
            (520, 90, 900, 430),
            colors=[AMBER if i == 3 else GREEN for i in range(10)], r=10,
            bounds=bnd)
    d.text((60, 450), "before", fill=GREY)
    d.text((520, 450), "after: object3 -> (10,0,0)", fill=AMBER)
    d.text((40, 495), "hits=0 chunk_hits=9 max_err<1e-5 vs naive",
           fill=GREEN)
    m["metrics"] = {"hits": cache.hits, "chunk_hits": cache.chunk_hits}
    return save(img, "04_moved_object_repack")


def p05_material_miss(m):
    scene, cache = fake_scene(), bench.GeometryCache()
    before, _ = bench.fast_geometry(scene, cache)
    scene.objects[0].material = FakeMaterial(rgb=(1.0, 0.0, 0.0))
    after, _ = bench.fast_geometry(scene, cache)
    assert cache.hits == 0
    assert np.allclose(after[0, 6:9], [1, 0, 0], atol=1e-7)
    img, d = canvas("05 INSTANCING PERF: material change miss",
                    "material swap -> cache miss, packed colour row "
                    "updated, no stale hit")
    for i, (label, rgb) in enumerate(
            [("before (0.50,0.25,0.125)", before[0, 6:9]),
             ("after  (1.00,0.00,0.00)", after[0, 6:9])]):
        x = 80 + i * 440
        col = tuple(int(255 * float(c)) for c in rgb)
        d.rectangle([x, 110, x + 340, 380], fill=col, outline=GREY)
        d.text((x, 400), label, fill=WHITE)
    d.text((40, 470), "hits=0 (miss) vertex0 colour exact", fill=GREEN)
    m["metrics"] = {"hits": cache.hits,
                    "after_rgb": [float(c) for c in after[0, 6:9]]}
    return save(img, "05_material_change_miss")


def p06_occlusion(m):
    centres = [[0, 0, 10], [0, 0, 20], [5, 0, 20], [0, 0, 12]]
    radii = [2.0, 1.0, 1.0, 3.0]
    keep = inst.occlusion_mask(centres, radii, eye=[0, 0, 0])
    assert keep.tolist() == [True, False, True, True]
    img, d = canvas("06 RASTER CULLING: occlusion culling (new API)",
                    "fully covered sphere culled; partial/offset kept "
                    "(conservative, side view)")
    eye = (70, 270)
    d.ellipse([eye[0] - 8, eye[1] - 8, eye[0] + 8, eye[1] + 8], fill=WHITE)
    d.text((40, 295), "eye", fill=WHITE)
    # x = depth z, y = lateral x
    for (cx, _cy, cz), r, k in zip(centres, radii, keep):
        px, py, pr = 70 + cz * 36, 270 - cx * 36, r * 36
        d.line([eye, (px, py)], fill=GREY)
        d.ellipse([px - pr, py - pr, px + pr, py + pr],
                  fill=GREEN if k else (90, 40, 40),
                  outline=WHITE if k else PINK, width=2)
        d.text((px - 24, py + pr + 8), "keep" if k else "CULLED",
               fill=GREEN if k else PINK)
    m["metrics"] = {"keep": keep.tolist()}
    return save(img, "06_occlusion_culling")


def p07_lod(m):
    dists = [0, 5, 9.9, 10, 20, 25, 40, 60, 90]
    levels = [inst.lod_level(x) for x in dists]
    assert levels == [0, 0, 0, 1, 1, 2, 2, 3, 3]
    assert inst.lod_level(10.5, previous=0, hysteresis=0.1) == 0
    assert inst.lod_level(11.5, previous=0, hysteresis=0.1) == 1
    img, d = canvas("07 RASTER CULLING: lod switching (new API)",
                    "thresholds 10/25/60m -> LOD 0..3; hysteresis stops "
                    "boundary flicker")
    cols = [GREEN, CYAN, AMBER, PINK]
    bands = [(0, 10), (10, 25), (25, 60), (60, 100)]
    for lv, (a, b) in enumerate(bands):
        x0, x1 = 60 + a * 8.4, 60 + b * 8.4
        d.rectangle([x0, 150, x1, 330], fill=tuple(c // 3 for c in cols[lv]),
                    outline=cols[lv])
        d.text((x0 + 8, 165), f"LOD{lv}", fill=cols[lv])
        d.text((x0 + 8, 300), f"{a}m", fill=WHITE)
    for x, lv in zip(dists, levels):
        px = 60 + x * 8.4
        d.ellipse([px - 13, 225, px + 13, 251], fill=cols[lv])
        d.text((px - 14, 360), f"{x:g}", fill=WHITE)
    d.text((40, 430), "10.5m prev LOD0 +10% hysteresis -> stays LOD0; "
           "11.5m -> LOD1", fill=GREEN)
    m["metrics"] = {"distances": dists, "levels": levels}
    return save(img, "07_lod_switching")


def p08_grid(m):
    grid = sc.grid_points(rows=3, cols=4, spacing=2.0)
    assert len(grid) == 12
    assert sorted({p[0] for p in grid.positions}) == [-3.0, -1.0, 1.0, 3.0]
    img, d = canvas("08 DISTRIBUTIONS: grid distribution",
                    "grid_points(rows=3,cols=4,spacing=2): 12 exact "
                    "centred points")
    topdown(d, grid.positions, (140, 90, 820, 450), r=22)
    for p in grid.positions:
        pass
    d.text((40, 490), "x in {-3,-1,1,3}  y in {-2,0,2}  z=0", fill=GREEN)
    m["metrics"] = {"points": len(grid),
                    "xs": sorted({p[0] for p in grid.positions})}
    return save(img, "08_grid_distribution")


def p09_distribution_errors(m):
    msgs = []
    for fn in (lambda: sc.scatter_points(10, shape="hexagon"),
               lambda: sc.scatter_points(10, shape="ring", radius=5,
                                         inner_radius=6),
               lambda: sc.grid_points(rows=2, cols=2, spacing=0)):
        try:
            fn()
            raise AssertionError("no raise")
        except sc.ScatterError as e:
            msgs.append(str(e))
    assert "Unknown distribution" in msgs[0]
    img, d = canvas("09 DISTRIBUTIONS: distribution errors",
                    "bad shape/ring/spacing raise ScatterError with the fix")
    y = 100
    for msg in msgs:
        for i in range(0, len(msg), 72):
            d.text((50, y), msg[i:i + 72], fill=AMBER if i == 0 else WHITE)
            y += 24
        y += 28
    for i, name in enumerate(sc.DISTRIBUTIONS):
        x = 50 + i * 220
        d.rectangle([x, 430, x + 180, 480], outline=GREEN, width=2)
        d.text((x + 16, 445), f"valid: {name}", fill=GREEN)
    m["metrics"] = {"errors": [x[:60] for x in msgs]}
    return save(img, "09_distribution_errors")


def p10_spacing(m):
    wide = sc.grid_points(rows=2, cols=3, spacing=(3.0, 1.0))
    tall = sc.grid_points(rows=2, cols=3, spacing=(1.0, 3.0))
    assert sorted({p[0] for p in wide.positions}) == [-3.0, 0.0, 3.0]
    assert sorted({p[1] for p in tall.positions}) == [-1.5, 1.5]
    img, d = canvas("10 DISTRIBUTIONS: spacing control",
                    "spacing=(sx,sy) per-axis: (3,1) wide vs (1,3) tall, "
                    "same 2x3 grid")
    bnd = (-3.6, 3.6, -2.1, 2.1)  # shared scale: spacing is comparable
    topdown(d, wide.positions, (60, 110, 440, 420), r=18, bounds=bnd)
    topdown(d, tall.positions, (520, 110, 900, 420),
            colors=[AMBER] * 6, r=18, bounds=bnd)
    d.text((60, 445), "spacing (3,1): x -3..3, y -0.5..0.5", fill=CYAN)
    d.text((520, 445), "spacing (1,3): x -1..1, y -1.5..1.5", fill=AMBER)
    m["metrics"] = {"wide_xs": sorted({p[0] for p in wide.positions}),
                    "tall_ys": sorted({p[1] for p in tall.positions})}
    return save(img, "10_spacing_control")


def p11_jitter(m):
    plain = sc.grid_points(rows=4, cols=5, spacing=2.0)
    jit = sc.grid_points(rows=4, cols=5, spacing=2.0, jitter=0.45, seed=9)
    disp = [max(abs(a[0] - b[0]), abs(a[1] - b[1]))
            for a, b in zip(jit.positions, plain.positions)]
    assert max(disp) <= 0.45 + 1e-9 and max(disp) > 0.2
    assert jit.positions == sc.grid_points(
        rows=4, cols=5, spacing=2.0, jitter=0.45, seed=9).positions
    img, d = canvas("11 DISTRIBUTIONS: jitter amount",
                    "jitter=0.45 seeded: every point moves <=0.45m/axis, "
                    "repeat identical")
    # shared transform for overlay
    box = (120, 80, 840, 460)
    xs = [p[0] for p in plain.positions]
    ys = [p[1] for p in plain.positions]
    s = min((box[2] - box[0]) / (max(xs) - min(xs) + 2),
            (box[3] - box[1]) / (max(ys) - min(ys) + 2))

    def px(p):
        return (box[0] + (p[0] - min(xs) + 1) * s,
                box[3] - (p[1] - min(ys) + 1) * s)
    for a, b in zip(plain.positions, jit.positions):
        d.line([px(a), px(b)], fill=AMBER, width=2)
        x, y = px(a)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=GREY, width=2)
        x, y = px(b)
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=CYAN)
    d.text((40, 495), f"max axis displacement {max(disp):.3f}m <= 0.45",
           fill=GREEN)
    m["metrics"] = {"max_displacement": round(max(disp), 4), "jitter": 0.45}
    return save(img, "11_jitter_amount")


def p12_rock_color(m):
    boulders = sc.rocks(count=40, seed=11)
    colors = [i.attributes["color"] for i in boulders]
    assert len(set(colors)) >= 5
    flat = sc.rocks(count=40, seed=11, colors=False)
    assert boulders.positions == flat.positions
    img, d = canvas("12 ROCKS: rock color variation (new API)",
                    f"rocks(colors=palette): {len(set(colors))} colours "
                    "over 40 boulders, placement unchanged")
    topdown(d, boulders.positions, (90, 80, 700, 470),
            colors=[hexcol(c) for c in colors], r=20, outline=GREY)
    for i, c in enumerate(sorted(set(colors))):
        y = 100 + i * 44
        d.rectangle([740, y, 800, y + 30], fill=hexcol(c), outline=GREY)
        d.text((810, y + 6), c, fill=WHITE)
    d.text((40, 495), "colors=False -> flat grey/charcoal/sand, "
           "same positions", fill=GREEN)
    m["metrics"] = {"rocks": len(boulders),
                    "distinct_colors": len(set(colors))}
    return save(img, "12_rock_color_variation")


ROWS = [
    ("Mesh data core", "custom attributes", "GAP (new API)",
     "test_wave21_custom_attributes", "5/6 -> 6/6", p01_custom_attributes),
    ("Instance on points", "color per instance",
     "API+TEST, NO INSPECTED PROOF",
     "test_wave21_color_per_instance", "5/6 -> 6/6", p02_color_per_instance),
    ("Forest preset", "add_forest one call",
     "API+TEST, NO INSPECTED PROOF",
     "test_wave21_add_forest_one_call", "5/6 -> 6/6", p03_add_forest),
    ("Instancing performance", "moved object repack", "TEST ONLY",
     "test_wave21_moved_object_repack", "4/6 -> 5/6", p04_moved_repack),
    ("Instancing performance", "material change miss",
     "API+TEST, NO INSPECTED PROOF",
     "test_wave21_material_change_miss", "5/6 -> 6/6", p05_material_miss),
    ("Raster instancing / culling", "occlusion culling", "GAP (new API)",
     "test_wave21_occlusion_culling", "4/6 -> 5/6", p06_occlusion),
    ("Raster instancing / culling", "lod switching", "GAP (new API)",
     "test_wave21_lod_switching", "5/6 -> 6/6", p07_lod),
    ("Grid/ring/line distributions", "grid distribution", "GAP",
     "test_wave21_grid_distribution", "2/6 -> 3/6", p08_grid),
    ("Grid/ring/line distributions", "distribution errors",
     "API+TEST, NO INSPECTED PROOF",
     "test_wave21_distribution_errors", "3/6 -> 4/6", p09_distribution_errors),
    ("Grid/ring/line distributions", "spacing control", "GAP",
     "test_wave21_spacing_control", "4/6 -> 5/6", p10_spacing),
    ("Grid/ring/line distributions", "jitter amount", "GAP",
     "test_wave21_jitter_amount", "5/6 -> 6/6", p11_jitter),
    ("Rocks preset", "rock color variation", "GAP (new API)",
     "test_wave21_rock_color_variation", "3/6 -> 4/6", p12_rock_color),
]


def main():
    t0 = time.time()
    rows, panels = [], []
    for parent, sub, before, test, tally, fn in ROWS:
        m = {}
        png = fn(m)
        panels.append(png)
        rows.append({"parent": parent, "sub_feature": sub,
                     "checklist_status_before": before,
                     "parent_tally_if_flipped": tally,
                     "named_test": test, "metrics": m["metrics"],
                     "proof_png": png})
        print("ok", png)
    contact = Image.new("RGB", (W * 3 // 2, H * 2), BG)
    for i, png in enumerate(panels):
        contact.paste(Image.open(PROOF / png).resize((W // 2, H // 2)),
                      ((i % 3) * W // 2, (i // 3) * H // 2))
    contact.save(PROOF / "wave21_breadth7_contact.png")
    out = {"wave": "wave21_breadth7", "baseline_breadth": "481/1038",
           "rows": rows, "checks_all_true": True,
           "contact_png": "wave21_breadth7_contact.png",
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "freeze_ist": "07:40", "seconds": round(time.time() - t0, 2),
           "note": "CHECKLIST-FINAL not edited; parent tallies count "
                   "wave20 flips (481 baseline)"}
    (PROOF / "wave21_breadth7.json").write_text(json.dumps(out, indent=2))
    print("contact + json ok", out["seconds"], "s")


if __name__ == "__main__":
    main()
