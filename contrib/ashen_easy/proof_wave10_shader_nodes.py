"""Wave10 proof: Glass / Transparent / Holdout / Volume / Geometry /
Object Info shader nodes, rendered per-pixel by pathtrace.

Each panel is a sphere with a red emissive ball behind it (so see-through
vs hole vs opaque is visible), shaded only by a MaterialNodeGraph:
 1 Glass BSDF          2 Transparent BSDF (red tint)  3 Holdout
 4 Principled Volume   5 Volume Absorption (green)    6 Volume Scatter
   + blackbody emission (no sun)
 7 Geometry position -> base colour
 8 Object Info random -> colour ramp (two spheres, different colours)
Writes proof/wave10_shader_nodes.png + .json with centre-pixel ground
truths and shadow-transmittance checks.  Run:
    python proof_wave10_shader_nodes.py
"""
import json
import math
import time
from pathlib import Path

from PIL import Image, ImageDraw

import materials as m
import pathtrace as pt

HERE = Path(__file__).parent
PROOF = HERE / "proof"
S = 96
CAM = pt.Camera(eye=(0, -6, 1.5), target=(0, 0, 1.2))


def graph(node_type, **inputs):
    g = m.MaterialNodeGraph(node_type)
    g.set_output(g.add_node(node_type, **inputs))
    return g


def geometry_graph():
    g = m.MaterialNodeGraph("geometry")
    geo = g.add_node("geometry")
    sh = g.add_node("principled", roughness=0.6)
    g.connect(geo, sh, "base_color", output="position")
    g.set_output(sh)
    return g


def object_info_graph():
    g = m.MaterialNodeGraph("object_info")
    oi = g.add_node("object_info")
    ramp = g.add_node("color_ramp", params={"stops": [
        (0.0, "#2255cc"), (0.5, "#22aa55"), (1.0, "#cc4422")]})
    g.connect(oi, ramp, "fac", output="random")
    sh = g.add_node("principled", roughness=0.5)
    g.connect(ramp, sh, "base_color")
    g.set_output(sh)
    return g


def render_panel(mat, sun_power=2.0, extra_spheres=()):
    scene = pt.Scene(
        spheres=[pt.Sphere((0, 0, 1.2), 1.0, mat),
                 pt.Sphere((0, 2.5, 1.2), 0.8,
                           pt.Material(albedo="#e03131",
                                       emission=(0.6, 0.0, 0.0))),
                 *extra_spheres],
        planes=[pt.Plane()], sun_power=sun_power)
    img = pt.render(scene, CAM, width=S, height=S, spp=4, max_depth=6,
                    seed=3)
    pil = Image.new("RGB", (S, S))
    pil.putdata([tuple(int(255 * min(1.0, max(0.0, c)) ** (1 / 2.2))
                        for c in img.pixels[y * S + x])
                 for y in range(S) for x in range(S)])
    centre = img.pixel(S // 2, S // 2)
    region = [img.pixel(x, y) for y in range(S // 2 - 4, S // 2 + 4)
              for x in range(S // 2 - 4, S // 2 + 4)]
    mean = tuple(sum(p[c] for p in region) / len(region) for c in range(3))
    return pil, centre, mean


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    oi_mat = pt.Material(shader_graph=object_info_graph())
    panels = [
        ("1 Glass BSDF", pt.Material(shader_graph=graph(
            "glass", color="#a8d8b9", ior=1.5)), {}),
        ("2 Transparent red", pt.Material(shader_graph=graph(
            "transparent", color="#ff5544")), {}),
        ("3 Holdout", pt.Material(shader_graph=graph("holdout")), {}),
        ("4 Principled Volume", pt.Material(shader_graph=graph(
            "principled_volume", density=1.2, anisotropy=0.5)), {}),
        ("5 Volume Absorption", pt.Material(shader_graph=graph(
            "volume_absorption", color="#00ff00", density=2.0)), {}),
        ("6 Scatter+blackbody", pt.Material(shader_graph=graph(
            "principled_volume", color="#33261f", density=0.8,
            absorption_color="#66554d", blackbody_intensity=2.0,
            temperature=1800.0)), {"sun_power": 0.0}),
        ("7 Geometry position", pt.Material(
            shader_graph=geometry_graph()), {}),
        ("8 ObjectInfo random", oi_mat,
         {"extra_spheres": (pt.Sphere((-1.6, 0.4, 0.7), 0.55, oi_mat),
                            pt.Sphere((1.6, 0.4, 0.7), 0.55, oi_mat))}),
    ]
    sheet = Image.new("RGB", (S * 4, S * 2), (10, 10, 12))
    draw = ImageDraw.Draw(sheet)
    results = {}
    for i, (label, mat, kw) in enumerate(panels):
        pil, centre, mean = render_panel(mat, **kw)
        x, y = (i % 4) * S, (i // 4) * S
        sheet.paste(pil, (x, y))
        draw.rectangle([x, y, x + 8 + 6 * len(label), y + 16], fill=(0, 0, 0))
        draw.text((x + 4, y + 4), label, fill=(255, 255, 255))
        results[label] = {"centre": [round(v, 4) for v in centre],
                          "centre_region_mean": [round(v, 4) for v in mean]}
        print(label, "centre", results[label]["centre"])

    # Numeric ground truths (asserted, not just printed).
    assert results["3 Holdout"]["centre"] == [0.0, 0.0, 0.0]
    assert results["2 Transparent red"]["centre"][0] > 0.5   # red behind
    assert results["1 Glass BSDF"]["centre"][0] > \
        results["1 Glass BSDF"]["centre"][1]                  # red via glass
    vol = results["4 Principled Volume"]["centre_region_mean"]
    assert sum(vol) > 1.0                                     # in-scatter
    absorb = results["5 Volume Absorption"]["centre_region_mean"]
    assert absorb[1] > absorb[0] and absorb[1] > absorb[2]    # green survives
    fire = results["6 Scatter+blackbody"]["centre_region_mean"]
    assert fire[0] > fire[2]                                  # warm, no sun

    def shadow(mat):
        scene = pt.Scene(spheres=[pt.Sphere((0, 0, 1.2), 1.0, mat)],
                         planes=[])
        return scene._shadow_transmittance((0, 0, -1.0), (0, 0, 1.0))

    shadows = {
        "transparent_red": shadow(pt.Material.transparent("#ff0000")),
        "holdout": shadow(pt.Material.holdout_shader()),
        "volume_absorption_green_d2": shadow(pt.Material.volume(
            2.0, color=(0, 0, 0), absorption_color="#00ff00")),
    }
    assert shadows["transparent_red"][0] == 1.0
    assert shadows["holdout"] == (0.0, 0.0, 0.0)
    assert abs(shadows["volume_absorption_green_d2"][0]
               - math.exp(-4.0)) < 1e-3  # sigma_t=2 over 2 m chord

    sheet.save(PROOF / "wave10_shader_nodes.png")
    payload = {"panels": results,
               "shadow_transmittance": {k: [round(v, 4) for v in vals]
                                        for k, vals in shadows.items()},
               "seconds": round(time.perf_counter() - t0, 1)}
    (PROOF / "wave10_shader_nodes.json").write_text(
        json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
