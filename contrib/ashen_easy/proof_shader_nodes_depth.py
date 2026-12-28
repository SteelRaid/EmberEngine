"""Proof: shader-node depth -- wave/gradient nodes and deeper noise /
voronoi / color-ramp / mix / bump / normal, rendered per-pixel.

Panels (sphere, graph-only shading):
 1 Noise ridged -> ramp      2 Voronoi edge (4D, w) -> ramp
 3 wave_rings_bump preset    4 gradient_mix preset
 5 Wave bands saw -> ramp    6 Gradient radial -> ramp
 7 Mix overlay (noise+wave)  8 NormalMap invert_green checker
Writes proof/shader_nodes_depth.png + .json with asserted kernel
ground truths and per-panel pixel stats.  Run:
    python proof_shader_nodes_depth.py
"""
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw

import materials as m
import pathtrace as pt

HERE = Path(__file__).parent
PROOF = HERE / "proof"
S = 96
CAM = pt.Camera(eye=(0, -6, 1.5), target=(0, 0, 1.2))


def ramp_graph(source_node, graph, stops, out="fac"):
    ramp = graph.add_node("color_ramp", params={"stops": stops})
    graph.connect(source_node, ramp, "fac", output=out)
    shader = graph.add_node("principled", roughness=0.5)
    graph.connect(ramp, shader, "base_color")
    graph.set_output(shader)
    return graph


def noise_ridged():
    g = m.MaterialNodeGraph("ridged")
    coord = g.add_node("tex_coord")
    noise = g.add_node("noise", scale=3.0, detail=5.0, params={
        "noise_type": "ridged_multifractal"})
    g.connect(coord, noise, "vector", output="object")
    return ramp_graph(noise, g, [(0.0, "#14213d"), (0.55, "#4361ee"),
                                 (1.0, "#fca311")])


def voronoi_edge():
    g = m.MaterialNodeGraph("voronoi_edge")
    coord = g.add_node("tex_coord")
    vor = g.add_node("voronoi", scale=3.0, w=0.7, params={
        "feature": "distance_to_edge", "dimension": 4})
    g.connect(coord, vor, "vector", output="object")
    return ramp_graph(vor, g, [(0.0, "#0b0b0b"), (0.12, "#e63946"),
                               (0.4, "#f1faee")], out="distance")


def wave_bands():
    g = m.MaterialNodeGraph("wave_bands")
    coord = g.add_node("tex_coord")
    wave = g.add_node("wave", scale=4.0, distortion=0.8, params={
        "wave_type": "bands", "bands_direction": "diagonal",
        "wave_profile": "saw"})
    g.connect(coord, wave, "vector", output="object")
    bump = g.add_node("bump", strength=2.0, params={"invert": True})
    g.connect(wave, bump, "height", output="fac")
    ramp = g.add_node("color_ramp", params={"stops": [
        (0.0, "#22223b"), (0.5, "#9a8c98"), (1.0, "#f2e9e4")]})
    g.connect(wave, ramp, "fac", output="fac")
    shader = g.add_node("principled", roughness=0.45)
    g.connect(ramp, shader, "base_color")
    g.connect(bump, shader, "normal")
    g.set_output(shader)
    return g


def gradient_radial():
    g = m.MaterialNodeGraph("gradient_radial")
    coord = g.add_node("tex_coord")
    grad = g.add_node("gradient", params={"gradient_type": "radial"})
    g.connect(coord, grad, "vector", output="uv")
    return ramp_graph(grad, g, [(0.0, "#d00000"), (0.33, "#ffba08"),
                                (0.66, "#3f88c5"), (1.0, "#d00000")])


def mix_overlay():
    g = m.MaterialNodeGraph("mix_overlay")
    coord = g.add_node("tex_coord")
    noise = g.add_node("noise", scale=3.0, detail=4.0, params={
        "noise_type": "hybrid_multifractal"})
    g.connect(coord, noise, "vector", output="object")
    wave = g.add_node("wave", scale=5.0, params={
        "wave_type": "rings", "rings_direction": "z"})
    g.connect(coord, wave, "vector", output="object")
    ramp = g.add_node("color_ramp", params={"stops": [
        (0.0, "#3a0ca3", 0.2), (1.0, "#4cc9f0", 1.0)]})
    g.connect(noise, ramp, "fac", output="fac")
    mix = g.add_node("mix_color", params={"blend_type": "overlay"})
    g.connect(ramp, mix, "color1")
    g.connect(wave, mix, "color2", output="color")
    g.connect(ramp, mix, "fac", output="alpha")   # ramp alpha drives mix
    shader = g.add_node("principled", roughness=0.4)
    g.connect(mix, shader, "base_color")
    g.set_output(shader)
    return g


def normal_map_invert():
    g = m.MaterialNodeGraph("normal_map_invert")
    coord = g.add_node("tex_coord")
    mapping = g.add_node("mapping", scale=(6, 6, 1))
    g.connect(coord, mapping, "vector", output="uv")
    pixels = [[(0.5, 0.9, 0.6), (0.5, 0.1, 0.6)] * 4] * 8
    img = g.add_node("image", params={"pixels": pixels,
                                      "color_space": "non-color",
                                      "interpolation": "closest"})
    g.connect(mapping, img, "vector")
    nmap = g.add_node("normal_map", strength=1.5,
                      params={"invert_green": True})
    g.connect(img, nmap, "color")
    shader = g.add_node("principled", base_color="#b8b2a4",
                        roughness=0.3)
    g.connect(nmap, shader, "normal")
    g.set_output(shader)
    return g


def render_panel(mat):
    scene = pt.Scene(spheres=[pt.Sphere((0, 0, 1.2), 1.0, mat)],
                     planes=[pt.Plane()], sun_power=2.2)
    img = pt.render(scene, CAM, width=S, height=S, spp=2, max_depth=2,
                    seed=3, backend="python")
    pil = Image.new("RGB", (S, S))
    pil.putdata([tuple(int(255 * min(1.0, max(0.0, c)) ** (1 / 2.2))
                        for c in img.pixels[y * S + x])
                 for y in range(S) for x in range(S)])
    row = [img.pixel(x, S // 2) for x in range(S // 4, 3 * S // 4)]
    unique = len({tuple(round(c, 3) for c in px) for px in row})
    centre = img.pixel(S // 2, S // 2)
    return pil, centre, unique


def kernel_truths():
    ctx = {"object": (0.3, -0.2, 0.1), "uv": (0.25, 0.75),
           "normal": (0, 0, 1), "view": (0, -1, 0.35)}
    g = m.MaterialNodeGraph("truths")
    wave = g.add_node("wave", scale=1.0)
    grad = g.add_node("gradient", params={"gradient_type": "spherical"})
    mix = g.add_node("mix_color", fac=1.0, color1=(0.25, 0.5, 0.75),
                     color2=(0.5, 0.5, 0.5),
                     params={"blend_type": "multiply"})
    ramp = g.add_node("color_ramp", fac=0.5, params={"stops": [
        (0.0, "#000000", 0.0), (1.0, "#ffffff", 1.0)]})
    vor = g.add_node("voronoi", scale=2.0)
    g.set_output(g.add_node("principled"))
    truths = {
        "wave_period_1": abs(
            g.evaluate_node(wave, dict(ctx, object=(0.3, 0, 0)),
                            output="fac")
            - g.evaluate_node(wave, dict(ctx, object=(1.3, 0, 0)),
                              output="fac")),
        "gradient_spherical_centre": g.evaluate_node(
            grad, dict(ctx, object=(0, 0, 0)), output="fac"),
        "mix_multiply": list(g.evaluate_node(mix, ctx)),
        "ramp_alpha_mid": g.evaluate_node(ramp, ctx, output="alpha"),
        "voronoi_radius_eq_f1": abs(
            g.evaluate_node(vor, ctx, output="radius")
            - g.evaluate_node(vor, ctx, output="distance")),
        "noise_types_fac": {},
    }
    for kind in m.NOISE_TYPES:
        node = g.add_node("noise", scale=3.0, detail=4.0,
                          params={"noise_type": kind})
        truths["noise_types_fac"][kind] = round(
            g.evaluate_node(node, ctx, output="fac"), 4)
    assert truths["wave_period_1"] < 1e-9
    assert truths["gradient_spherical_centre"] == 1.0
    assert truths["mix_multiply"] == [0.125, 0.25, 0.375]
    assert truths["ramp_alpha_mid"] == 0.5
    assert truths["voronoi_radius_eq_f1"] < 1e-9
    assert len(set(truths["noise_types_fac"].values())) > 3
    return truths


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    panels = [
        ("1 Noise ridged", noise_ridged()),
        ("2 Voronoi edge 4D", voronoi_edge()),
        ("3 wave_rings_bump", m.procedural_graph_preset("wave_rings_bump")),
        ("4 gradient_mix", m.procedural_graph_preset("gradient_mix")),
        ("5 Wave bands saw", wave_bands()),
        ("6 Gradient radial", gradient_radial()),
        ("7 Mix overlay", mix_overlay()),
        ("8 NormalMap invG", normal_map_invert()),
    ]
    sheet = Image.new("RGB", (S * 4, S * 2), (10, 10, 12))
    draw = ImageDraw.Draw(sheet)
    results = {}
    for i, (label, graph) in enumerate(panels):
        pil, centre, unique = render_panel(pt.Material(shader_graph=graph))
        x, y = (i % 4) * S, (i // 4) * S
        sheet.paste(pil, (x, y))
        draw.rectangle([x, y, x + 8 + 6 * len(label), y + 16], fill=(0, 0, 0))
        draw.text((x + 4, y + 4), label, fill=(255, 255, 255))
        results[label] = {"centre": [round(v, 4) for v in centre],
                          "unique_row_colours": unique}
        assert unique > 6, (label, unique)   # per-pixel, not flat
        print(label, results[label])
    sheet.save(PROOF / "shader_nodes_depth.png")
    payload = {"panels": results, "kernel_truths": kernel_truths(),
               "seconds": round(time.perf_counter() - t0, 1)}
    (PROOF / "shader_nodes_depth.json").write_text(
        json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
