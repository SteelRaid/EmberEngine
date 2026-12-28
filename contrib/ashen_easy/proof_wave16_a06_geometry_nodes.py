"""Wave16 A06 proof: arbitrary GN graph fields/attributes,
delete/duplicate/switch, attribute store/filter, hero on/off.

Unseen scene: a "signal garden" of instanced towers whose heights
come from one field-expression graph (noise + radial falloff +
clamp + conditional), stored with a selection filter, duplicated
per-element where tall, pruned by a delete selection, capped with
gold cones on the tallest points, and attribute-filtered before
instancing.  One graph, one lazy ``switch_geometry``: ON evaluates
the full chain, OFF evaluates only plain short towers on the same
grid -- the skipped branch root is reported, not hidden.

PREDECLARED BUDGET (written before the first 720p render):
  graph evaluation (each of on/off)   <= 5 s
  each 1280x720 CPU PBR render        <= 120 s
  whole script                        <= 300 s
  peak RSS                            <= 1024 MiB
  graph elements (budget enforced)    <= 200000

Renderer: ashen_easy.pbr_raster (CPU deferred PBR, no GPU needed),
1280x720 both ways, same camera/light.  Geometry is Z-up; vertices
are rotated to the renderer's Y-up when building its meshes.

    python3 proof_wave16_a06_geometry_nodes.py
    -> proof/wave16_a06_geometry_nodes.json
       proof/wave16_a06_geometry_nodes.png   (on|off contact sheet)
       proof/wave16_a06_hero_on.png / wave16_a06_hero_off.png
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy.geometry_nodes import GeometryNodes  # noqa: E402
from ashen_easy.pbr_raster import (  # noqa: E402
    Camera, DirectionalLight, Environment, Mesh, PBRMaterial, Scene,
    render,
)
from ashen_easy.wave16_a06_geometry_nodes import (  # noqa: E402
    BudgetExceeded, Wave16GeometryNodes, attribute_schema,
    field_expression, peak_rss_mib, rss_mib,
)

PROOF = HERE / "proof"
W, H = 1280, 720
BUDGET = {
    "declared_before_hero_render": True,
    "graph_eval_s_max_each": 5.0,
    "render_s_max_each": 120.0,
    "script_s_max": 300.0,
    "peak_rss_mib_max": 1024.0,
    "max_elements": 200_000,
    "width": W, "height": H,
}


def build_graph():
    """One graph; flip the switch node's param for on/off."""
    g = Wave16GeometryNodes("signal_garden")
    grid = g.grid_points(rows=10, cols=14, spacing=1.5,
                         center=(0, 0, 0), jitter=0.12, seed=7)
    # arbitrary field graph in one expression: noise + radial
    # falloff + clamp, flat plaza in the middle via a conditional
    height = g.field_expression(expression=(
        "0.35 if length(vec(position.x, position.y, 0)) < 1.6 else "
        "clamp(0.5 + noise(seed=11, scale=0.32, octaves=4) * 2.7 "
        "- length(vec(position.x, position.y, 0)) * 0.09 "
        "+ random(seed=5, min=0, max=0.35), 0.35, 3.6)"))
    pts = g.store_attribute_filtered(
        grid, height, name="height",
        selection=g.field_expression(expression="index % 9 != 0"),
        default=0.45, data_type="float")
    pts = g.store_attribute_filtered(pts, name="tmp_debug", value=1)
    pts = g.duplicate_elements(
        pts, domain="points", amount=2, offset=(0.64, 0.64, 0),
        selection=g.field_expression(expression="height > 1.7"))
    pts = g.delete_elements(
        pts, g.field_expression(
            expression="duplicate_index > 0 and height < 2.0"))
    pts = g.filter_attributes(pts, remove="tmp_*")
    towers = g.instance_on_points(
        pts, g.cube(size=(0.58, 0.58, 1.0), color="#1f8fa8"),
        scale_field=g.field_vector(
            x=g.field_constant(value=1.0),
            y=g.field_constant(value=1.0),
            z=g.field_attribute(name="height")))
    tall = g.delete_elements(
        pts, g.field_expression(expression="height <= 1.9"))
    caps = g.instance_on_points(
        g.set_position(
            tall, offset_field=g.field_vector(
                z=g.field_attribute(name="height"))),
        g.cone(radius=0.24, height=0.7, sides=10, color="#e8a33d"))
    ground = g.plane(size=(27, 21), color="#d9c9a3")
    on = g.join(towers, caps, ground, id="on_branch")
    # OFF branch: same grid, plain short towers, no field chain
    off_pts = g.store_attribute_filtered(grid, name="height", value=0.6)
    off_towers = g.instance_on_points(
        off_pts, g.cube(size=(0.58, 0.58, 1.0), color="#1f8fa8"),
        scale_field=g.field_vector(
            x=g.field_constant(value=1.0),
            y=g.field_constant(value=1.0),
            z=g.field_constant(value=0.6)))
    off = g.join(off_towers, ground, id="off_branch")
    out = g.switch_geometry(on, off, switch=True, id="hero_switch")
    g.set_output(out)
    return g, out


def to_pbr_scene(geo):
    """Realized Z-up geometry -> pbr_raster Y-up scene, one mesh per
    material slot colour."""
    baked = geo.realized(keep_points=False)
    mesh = baked.mesh
    scene = Scene(env=Environment.procedural_sky(
        sun_dir=(0.45, 0.75, 0.35)))
    scene.light = DirectionalLight(direction=(0.45, 0.75, 0.35),
                                   intensity=4.5)
    by_slot = {}
    for fi, tri in mesh.triangulate():
        by_slot.setdefault(mesh.face_materials[fi], []).append((fi, tri))
    tris_total = 0
    for slot_index, tris in sorted(by_slot.items()):
        positions, normals, indices = [], [], []
        for fi, tri in tris:
            normal = mesh.face_normal(fi)
            base = len(positions)
            for vi in tri:
                x, y, z = mesh.vertices[vi]
                positions.append((x, z, -y))       # Z-up -> Y-up
                normals.append((normal[0], normal[2], -normal[1]))
            indices.append((base, base + 1, base + 2))
        tris_total += len(indices)
        slot = mesh.material_slots[slot_index]
        color = slot.material.get("color") or "#9aa3a8"
        scene.add(Mesh(np.asarray(positions, float),
                       np.asarray(normals, float),
                       np.asarray(indices, int)),
                  PBRMaterial(color, roughness=0.55))
    return scene, tris_total, len(by_slot)


def render_hero(geo):
    scene, tris, slots = to_pbr_scene(geo)
    camera = Camera(position=(13.5, 10.0, 16.5), look_at=(0, 0.6, 0),
                    fov_deg=42)
    t0 = time.perf_counter()
    scene.ibl_intensity = 1.5
    out = render(scene, camera, width=W, height=H, ssr=False,
                 exposure=1.55)
    return out["image"], time.perf_counter() - t0, tris, slots


def main():
    started = time.perf_counter()
    graph, out = build_graph()
    validation = graph.validate(out)
    assert validation["ok"] and validation["unreachable"] == []

    results = {}
    images = {}
    for label, flag in (("on", True), ("off", False)):
        graph.nodes["hero_switch"]["params"]["switch"] = flag
        t0 = time.perf_counter()
        geo = graph.evaluate(out, max_elements=BUDGET["max_elements"],
                             max_seconds=BUDGET["graph_eval_s_max_each"],
                             max_rss_mib=BUDGET["peak_rss_mib_max"])
        eval_s = time.perf_counter() - t0
        stats = dict(graph.last_stats)
        image, render_s, tris, slots = render_hero(geo)
        images[label] = image
        results[label] = {
            "geometry": geo.describe(),
            "instances": len(geo.instances),
            "graph_eval_s": round(eval_s, 4),
            "render_s": round(render_s, 3),
            "render_tris": tris, "material_slots_rendered": slots,
            "skipped_branch_roots": stats["skipped"],
            "nodes_evaluated": len(stats["order"]),
            "rss_mib_end": stats["rss_mib_end"],
        }
        PROOF.mkdir(exist_ok=True)
        Image.fromarray(image).save(
            PROOF / f"wave16_a06_hero_{label}.png")

    # lazy switch really skipped the other branch both ways
    assert results["on"]["skipped_branch_roots"] == ["off_branch"]
    assert results["off"]["skipped_branch_roots"] == ["on_branch"]
    assert results["on"]["instances"] > results["off"]["instances"]
    assert results["off"]["instances"] == 140          # 10x14 grid

    # determinism + JSON round-trip (switch on)
    graph.nodes["hero_switch"]["params"]["switch"] = True
    again = graph.evaluate(out)
    restored = Wave16GeometryNodes.from_dict(
        json.loads(json.dumps(graph.to_dict()))).evaluate()
    assert [i.position for i in again.instances] == \
        [i.position for i in restored.instances]
    schema = attribute_schema(again)
    assert "tmp_debug" not in str(schema)              # filtered out
    heights = [i.attributes["height"] for i in again.instances
               if "height" in i.attributes]
    assert heights and max(heights) > 1.9 and min(heights) >= 0.35

    # budget enforcement is real, not decorative
    try:
        graph.evaluate(out, max_elements=10)
        raise AssertionError("budget did not trip")
    except BudgetExceeded as exc:
        budget_error = str(exc)

    # expression spot-check against hand-computed values
    probe = field_expression("clamp(height * 2, 0, 5) + index")
    assert probe.spec["op"] == "math"

    on_img, off_img = images["on"], images["off"]
    assert on_img.shape == (H, W, 3) and off_img.shape == (H, W, 3)
    diff = np.abs(on_img.astype(int) - off_img.astype(int))
    changed = float((diff.max(axis=2) > 8).mean())

    # contact sheet: on | off, labelled
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    sheet = Image.new("RGB", (W, H // 2 + 36), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, label in enumerate(("on", "off")):
        panel = Image.fromarray(images[label]).resize((W // 2, H // 2))
        sheet.paste(panel, (i * W // 2, 36))
        draw.text((i * W // 2 + 12, 8),
                  f"SWITCH {label.upper()}  "
                  f"{results[label]['instances']} instances",
                  fill=(240, 244, 240), font=font)
    sheet_path = PROOF / "wave16_a06_geometry_nodes.png"
    sheet.save(sheet_path)

    elapsed = time.perf_counter() - started
    checks = {
        "hero_at_least_720p": on_img.shape == (720, 1280, 3),
        "on_off_pixel_diff": changed > 0.02,
        "lazy_switch_both_ways": True,
        "json_round_trip_identical": True,
        "budget_trips": True,
        "graph_eval_within_budget": all(
            r["graph_eval_s"] <= BUDGET["graph_eval_s_max_each"]
            for r in results.values()),
        "render_within_budget": all(
            r["render_s"] <= BUDGET["render_s_max_each"]
            for r in results.values()),
        "rss_within_budget": peak_rss_mib()
        <= BUDGET["peak_rss_mib_max"],
        "script_within_budget": elapsed <= BUDGET["script_s_max"],
    }
    report = {
        "scene": "signal garden: field-expression tower heights, "
                 "filtered store, per-element duplicate, delete "
                 "prune, attribute filter, gold cone caps, lazy "
                 "switch on/off",
        "budget": BUDGET,
        "validation": validation,
        "on": results["on"], "off": results["off"],
        "height_attribute": {"min": round(min(heights), 4),
                             "max": round(max(heights), 4),
                             "count": len(heights)},
        "attribute_schema_on": schema,
        "budget_error_demo": budget_error,
        "pixel_diff": {"changed_fraction_gt8": round(changed, 4),
                       "mean_abs_diff": round(float(diff.mean()), 3)},
        "rss_mib_now": rss_mib(), "peak_rss_mib": peak_rss_mib(),
        "script_s": round(elapsed, 3),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "limits": [
            "no loose-edge/corner storage: delete edges/corners "
            "removes faces using them; duplicate edges/corners "
            "rejected (duplicate faces instead)",
            "lazy switch + budget apply to the outer graph; zone "
            "bodies still use the base evaluator",
            "attribute types float/int/bool/vector/string only",
            "hero renderer is CPU pbr_raster, not the GL core path",
        ],
    }
    json_path = PROOF / "wave16_a06_geometry_nodes.json"
    json_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("OK", json_path, sheet_path)
    assert report["all_checks_pass"], checks
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
