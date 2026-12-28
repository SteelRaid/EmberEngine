"""Material node IR + SSS/coat/sheen proof sheet.

Run:  python3 proof/material_nodes_proof.py   (from contrib/ashen_easy/)
Writes proof/material_nodes.png + proof/material_nodes.json.

Tiles (left->right, top->bottom): wax SSS backlit, car_paint clearcoat,
velvet sheen, soap_bubble thin-film, brushed_steel anisotropy -- all
pathtrace renders of materials compiled from node graphs
(material_graph_preset -> compile -> pathtrace_kwargs) -- plus a
fresnel_mix graph evaluated PER FRAGMENT (compile per pixel normal/view
+ shade_principled), proving the IR is not just a static param dump.
JSON records per-tile mean/peak colour, graph JSON and lobe values.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import materials as m  # noqa: E402
import pathtrace as pt  # noqa: E402

HERE = Path(__file__).resolve().parent
TILE_W, TILE_H, LABEL_H, COLS = 220, 180, 26, 3


def _tile_pathtrace(name, sun, sun_power=2.6):
    graph = m.material_graph_preset(name)
    params = graph.compile()
    mat = pt.Material(**params.pathtrace_kwargs())
    scene = pt.Scene(
        spheres=[pt.Sphere((0, 0, 1), 1.0, mat)],
        planes=[pt.Plane(material=pt.Material(albedo="#5a6068",
                                              roughness=0.9))],
        sun_direction=sun, sun_power=sun_power,
        sky_horizon=(0.32, 0.38, 0.45), sky_zenith=(0.16, 0.22, 0.31))
    img = pt.render(scene, pt.Camera(eye=(0, -5.2, 2.0), target=(0, 0, 0.9)),
                    width=TILE_W, height=TILE_H, spp=16, max_depth=3,
                    seed=7, denoise_image=True)
    return img, graph, params


def _tile_graph_per_fragment():
    """Fresnel mix graph compiled per pixel: matte centre, glossy rim."""
    graph = m.fresnel_mix_graph(color_a="#46586b", color_b="#e8f2fa", roughness_a=0.75)
    pixels = []
    light = (-0.4, -0.3, 1.0)
    for y in range(TILE_H):
        for x in range(TILE_W):
            u = (x / TILE_W - 0.5) * 3.1
            v = (0.5 - y / TILE_H) * 2.55
            r2 = u * u + v * v
            if r2 > 1.0:
                shade = 0.16 + 0.1 * (1.0 - y / TILE_H)
                pixels.append((shade * 0.8, shade * 0.9, shade * 1.1))
                continue
            nz = math.sqrt(1.0 - r2)
            normal = (u, -nz, v)  # sphere facing camera at -Y, Z up
            view = (0.0, -1.0, 0.25)
            params = graph.compile({"normal": normal, "view": view,
                                    "light_dir": light})
            rgb = m.shade_principled(params, normal, view, light,
                                     light_color=(4.2, 4.0, 3.7))
            ambient = tuple(c * 0.55 for c in
                            m._linear_color(params.base_color))
            pixels.append(tuple(rgb[c] + ambient[c] for c in range(3)))
    img = pt.Image(TILE_W, TILE_H, pixels)
    return img, graph, graph.compile()


def main():
    tiles = [
        ("wax SSS backlit (subsurface)", _tile_pathtrace(
            "wax", sun=(0.25, 1.0, 0.45), sun_power=3.4)),
        ("car_paint (clearcoat)", _tile_pathtrace(
            "car_paint", sun=(-0.5, -0.4, 1.0))),
        ("velvet (sheen)", _tile_pathtrace(
            "velvet", sun=(-0.6, -0.2, 0.8))),
        ("oil_slick (thin film)", _tile_pathtrace(
            "oil_slick", sun=(-0.5, -0.4, 1.0))),
        ("brushed_steel (anisotropy)", _tile_pathtrace(
            "brushed_steel", sun=(-0.5, -0.4, 1.0))),
        ("fresnel_mix graph per-fragment", _tile_graph_per_fragment()),
    ]
    from PIL import Image, ImageDraw
    rows = math.ceil(len(tiles) / COLS)
    sheet = Image.new("RGB", (COLS * TILE_W, rows * (TILE_H + LABEL_H)),
                      (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    stats = {"tiles": []}
    for i, (label, (img, graph, params)) in enumerate(tiles):
        tmp = HERE / f"_tile_{i}.png"
        pt.save_png(img, str(tmp))
        tile = Image.open(tmp).convert("RGB")
        tmp.unlink()
        ox, oy = (i % COLS) * TILE_W, (i // COLS) * (TILE_H + LABEL_H)
        sheet.paste(tile, (ox, oy + LABEL_H))
        draw.text((ox + 6, oy + 7), label, fill=(240, 240, 240))
        mean = [round(sum(p[c] for p in img.pixels) / len(img.pixels), 4)
                for c in range(3)]
        peak = [round(max(p[c] for p in img.pixels), 4) for c in range(3)]
        stats["tiles"].append({
            "label": label, "mean_linear_rgb": mean, "peak_linear_rgb": peak,
            "rays": img.rays, "params": params.as_dict(),
            "graph": graph.to_dict()})
        print(label, "mean", mean, "peak", peak)
    out_png = HERE / "material_nodes.png"
    sheet.save(out_png)
    (HERE / "material_nodes.json").write_text(json.dumps(stats, indent=1))
    print("wrote", out_png, sheet.size)


if __name__ == "__main__":
    main()
