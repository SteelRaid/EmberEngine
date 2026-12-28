"""Wave25 LIGHTS proof: 768x432 contact sheet (LIGHT, <=480p).

6 floor-pool tiles via multilight.shade_point (CPU reference of the
GL maths; IES/gobo/spread/portal now also baked/packed for GL):
disk size, faces target, disk area power, spread angle (4 frozen
Area-light candidate rows) + IES/gobo spot + portal (uncounted:
no unclaimed frozen row). Writes proof/wave25_lights.png + .json.
Run: python proof_wave25_lights.py
"""
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

import area_ltc as A
import lights as L
import multilight as M

HERE = Path(__file__).parent
W, H, TW, TH = 768, 432, 256, 216
ROWS = [
    ("Area light", "area size disk", "AreaLight(shape='disk',width=)",
     "test_area_size_disk"),
    ("Area light", "faces target", "AreaLight(target=) direction",
     "test_area_faces_target"),
    ("Area light", "disk area power", "radiance=power/(pi r^2) LTC",
     "test_disk_area_power"),
    ("Area light", "spread angle", "AreaLight(spread_deg=)+ml_extra GL",
     "test_spread_angle"),
]
UNCOUNTED = ["IES profile + gobo spot (GL factor textures baked)",
             "portal area light guides-not-emits (row claimed wave25 render)"]


def pool(lights_list, extent=3.2, gain=0.16):
    """Floor z=0 pool tile, x/y in +-extent, shade_point per pixel."""
    sw, sh = TW // 2, (TH - 18) // 2   # shade at half res, upscale
    img = Image.new("RGB", (sw, sh))
    px = []
    for y in range(sh):
        wy = extent - 2 * extent * y / (sh - 1)
        for x in range(sw):
            wx = -extent + 2 * extent * x / (sw - 1)
            rgb = M.shade_point((wx, wy, 0), (0, 0, 1), (0, -1, 1),
                                (0.85,) * 3, lights_list)
            px.append(tuple(int(255 * min(1.0, (c * gain) ** (1 / 2.2)))
                            for c in rgb))
    img.putdata(px)
    return img.resize((TW, TH - 18), Image.BILINEAR)


def split(left, right):
    img = Image.new("RGB", (TW, TH - 18))
    img.paste(left.resize((TW // 2, TH - 18)), (0, 0))
    img.paste(right.resize((TW // 2, TH - 18)), (TW // 2, 0))
    d = ImageDraw.Draw(img)
    d.line([(TW // 2, 0), (TW // 2, TH - 18)], fill=(255, 255, 0))
    return img


def main():
    def disk(w, **kw):
        kw.setdefault("power", 60)
        return L.area(shape="disk", width=w, at=(0, 0, 3),
                      target=(0, 0, 0), **kw)
    tiles = [
        ("disk size 0.5 | 3.0", split(pool([disk(0.5)]), pool([disk(3.0)]))),
        ("faces target L | R", split(
            pool([L.area(shape="disk", width=1, at=(0, 0, 3),
                         target=(-2, 0, 0), power=60)]),
            pool([L.area(shape="disk", width=1, at=(0, 0, 3),
                         target=(2, 0, 0), power=60)]))),
        ("disk power 30 | 120", split(pool([disk(2, power=30)]),
                                      pool([disk(2, power=120)]))),
        ("spread 30 | 180", split(pool([disk(1, spread_deg=30)]),
                                  pool([disk(1, spread_deg=180)]))),
        ("IES+gobo grid spot", pool(
            [L.spot(at=(0, 0, 5), target=(0, 0, 0), cone_deg=60,
                    power=220, ies="downlight", gobo="grid")], gain=0.10)),
        ("portal(dark) | normal", split(pool([disk(2, is_portal=True)]),
                                        pool([disk(2)]))),
    ]
    sheet = Image.new("RGB", (W, H), (18, 18, 22))
    d = ImageDraw.Draw(sheet)
    for i, (label, tile) in enumerate(tiles):
        x, y = (i % 3) * TW, (i // 3) * TH
        sheet.paste(tile, (x, y + 18))
        d.text((x + 6, y + 4), label, fill=(255, 255, 255))
    out = HERE / "proof" / "wave25_lights.png"
    sheet.save(out)
    portal = disk(2, is_portal=True)
    packed = M.pack_lights([L.spot(ies="downlight", gobo="grid"),
                            disk(1, spread_deg=30), portal])
    meta = {
        "wave": "wave25_lights", "size": [W, H],
        "rows": [{"parent": p, "sub_feature": s, "api": a, "test": t}
                 for p, s, a, t in ROWS],
        "uncounted": UNCOUNTED,
        "metrics": {
            "disk_area_w2": disk(2).area, "pi": math.pi,
            "disk_radiance_power60": A.ltc_components(
                (0, 0, 0), (0, 0, 1), (0, -1, 1), disk(2))["radiance"],
            "spread30_edge": M.shade_point((2.5, 0, 0), (0, 0, 1),
                                           (0, -1, 1), (0.8,) * 3,
                                           [disk(1, spread_deg=30)])[0],
            "spread180_edge": M.shade_point((2.5, 0, 0), (0, 0, 1),
                                            (0, -1, 1), (0.8,) * 3,
                                            [disk(1)])[0],
            "portal_emission": M.shade_point((0, 0, 0), (0, 0, 1),
                                             (0, -1, 1), (0.8,) * 3,
                                             [portal])[0],
            "portal_sampling_weight": A.portal_sampling_weight(
                portal, (0, 0, 0), (0, 0, 1)),
            "packed_extra_spread30": packed.extra[1],
            "packed_extra_portal": packed.extra[2],
            "ies_tex_bytes": len(packed.ies_data),
            "gobo_tex_bytes": len(packed.gobo_data),
            "glsl_ies_gobo": "ashen_ies_gobo" in M.GLSL_DECLARATIONS,
        },
    }
    (HERE / "proof" / "wave25_lights.json").write_text(
        json.dumps(meta, indent=1))
    print(out, sheet.size)
    print(json.dumps(meta["metrics"], indent=1))


if __name__ == "__main__":
    main()
