"""Proof: shader-node expansion shading per pixel in the pathtracer.

Three spheres + floor, every surface a materials.MaterialNodeGraph
evaluated at each hit (pathtrace.Material(shader_graph=...)):
  left   noise_ramp_bump  TexCoord(Object)->Mapping->Noise->ColorRamp
                          + Math roughness + Bump normal
  centre voronoi_cells    TexCoord(UV)->Mapping->Voronoi colour/distance
                          + Bump normal
  right  image+normalmap  TexCoord(UV)->Mapping->Image(pixels) base
                          colour, second Image -> NormalMap -> normal
  floor  noise_ramp_bump  (object-space, so it flows across the plane)

Writes proof/shader_nodes.png + proof/shader_nodes.json (unique-colour
counts per sphere, pixel diff vs the same scene in flat materials,
per-hit graph evaluation cost).  Deterministic seed.

    python proof/shader_nodes_proof.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import materials as m  # noqa: E402
import pathtrace as pt  # noqa: E402

CAMERA = pt.Camera(eye=(0, -7.5, 2.6), target=(0, 0, 0.9), fov_deg=42)


def image_normalmap_graph():
    graph = m.MaterialNodeGraph("image_normalmap")
    coord = graph.add_node("tex_coord")
    mapping = graph.add_node("mapping", scale=(5, 5, 1))
    graph.connect(coord, mapping, "vector", output="uv")
    size = 8
    checker = [[(0.85, 0.78, 0.66) if (x + y) % 2 else (0.16, 0.2, 0.3)
                for x in range(size)] for y in range(size)]
    image = graph.add_node("image", params={"pixels": checker})
    graph.connect(mapping, image, "vector")
    normals = [[(0.8, 0.5, 0.62), (0.2, 0.5, 0.62)] * 4] * 8
    normal_img = graph.add_node("image", params={
        "pixels": normals, "color_space": "non-color",
        "interpolation": "closest"})
    graph.connect(mapping, normal_img, "vector")
    normal_map = graph.add_node("normal_map", strength=1.6)
    graph.connect(normal_img, normal_map, "color")
    shader = graph.add_node("principled", roughness=0.35)
    graph.connect(image, shader, "base_color", output="color")
    graph.connect(normal_map, shader, "normal")
    graph.set_output(shader)
    return graph


def _floor_graph():
    graph = m.procedural_graph_preset("noise_ramp_bump")
    for node in graph.nodes.values():
        if node.type == "mapping":
            node.inputs["scale"] = (0.3, 0.3, 0.3)  # metre-scale stone
    graph._validated = False
    return graph


def build_scene(graphs=True):
    def mat(graph, flat):
        return pt.Material(shader_graph=graph) if graphs else flat
    return pt.Scene(
        spheres=[
            pt.Sphere((-2.3, 0, 1.0), 1.0, mat(
                m.procedural_graph_preset("noise_ramp_bump"),
                pt.Material(albedo="#7a7f87", roughness=0.65))),
            pt.Sphere((0, 0, 1.0), 1.0, mat(
                m.procedural_graph_preset("voronoi_cells"),
                pt.Material(albedo="#c96f2e", roughness=0.55))),
            pt.Sphere((2.3, 0, 1.0), 1.0, mat(
                image_normalmap_graph(),
                pt.Material(albedo="#b8b2a4", roughness=0.35))),
        ],
        planes=[pt.Plane(material=mat(
            _floor_graph(),
            pt.Material(albedo="#888888", roughness=0.8)))],
        sun_direction=(-0.4, -0.3, 1.0), sun_power=2.6)


def main():
    width, height, spp = 160, 90, 6
    started = time.perf_counter()
    img = pt.render(build_scene(True), CAMERA, width=width, height=height,
                    spp=spp, max_depth=2, seed=7, backend="python",
                    denoise_image=True)
    graph_s = time.perf_counter() - started
    flat = pt.render(build_scene(False), CAMERA, width=width, height=height,
                     spp=spp, max_depth=2, seed=7, backend="python",
                     denoise_image=True)
    proof_dir = os.path.dirname(os.path.abspath(__file__))
    pt.save_png(img, os.path.join(proof_dir, "shader_nodes.png"))
    pt.save_png(flat, os.path.join(proof_dir, "shader_nodes_flat.png"))

    def region_unique(x0, x1, y0=28, y1=58):
        return len({tuple(round(c, 3) for c in img.pixel(x, y))
                    for x in range(x0, x1) for y in range(y0, y1)})

    # Per-hit graph cost, measured on the heaviest preset.
    graph = m.procedural_graph_preset("noise_ramp_bump")
    ctx = {"uv": (0.3, 0.4), "object": (0.2, -0.5, 0.8),
           "point": (0.2, -0.5, 1.8), "normal": (0.2, -0.5, 0.84),
           "tangent": (1, 0, 0), "view": (0, -1, 0.2)}
    graph.evaluate_surface(ctx)
    t0 = time.perf_counter()
    for i in range(1000):
        varied = dict(ctx, object=(i % 89 / 89 - 0.5, -0.5, 0.8),
                      uv=(i % 97 / 97, 0.4))
        graph.evaluate_surface(varied)
    eval_ms = (time.perf_counter() - t0) / 1000 * 1000

    report = {
        "scene": "3 graph spheres (noise_ramp_bump, voronoi_cells, "
                 "image+normalmap) on noise_ramp_bump floor; flat "
                 "control in shader_nodes_flat.png",
        "size": [width, height], "spp": spp, "max_depth": 2, "seed": 7,
        "backend": img.backend, "rays": img.rays,
        "render_s": round(graph_s, 2),
        "unique_colours_total": len(
            {tuple(round(c, 3) for c in px) for px in img.pixels}),
        "unique_colours_left_sphere": region_unique(18, 52),
        "unique_colours_centre_sphere": region_unique(63, 97),
        "unique_colours_right_sphere": region_unique(108, 142),
        "mean_abs_pixel_diff_vs_flat": round(
            sum(abs(a[c] - b[c]) for a, b in zip(img.pixels, flat.pixels)
                for c in range(3)) / (len(img.pixels) * 3), 4),
        "graph_eval_ms_per_hit_noise_bump": round(eval_ms, 3),
        "nodes_exercised": ["tex_coord", "mapping", "image", "noise",
                            "voronoi", "color_ramp", "math", "bump",
                            "normal_map", "principled"],
    }
    with open(os.path.join(proof_dir, "shader_nodes.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
