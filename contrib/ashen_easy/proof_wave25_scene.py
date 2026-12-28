"""Wave25 SCENE retry proof: six frozen GAP rows, light (<=480p).

Rows: ground auto-added / duplicate name warning / delete+duplicate /
origin pivot / apply transform bake / non-uniform scale normals.
Render: CPU z-buffer Lambert raster of the REAL build_core() triangles
(positions+normals+material colours), 640x360 + metrics strip = 640x480.
GL renderer unavailable in this Python (no moderngl) -- stated, not faked.
Run: PYTHONPATH=contrib:. python3 contrib/ashen_easy/proof_wave25_scene.py
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ashen_easy.scene_easy import DuplicateNameWarning, EasyScene, make_scene  # noqa: E402
from ashen_easy.scene_graph import IndexedMesh, SceneGraph  # noqa: E402

PROOF = os.path.join(HERE, "proof")
r3 = lambda v: [round(float(x), 4) for x in v]  # noqa: E731


def build():
    rows = {}
    # -- ground auto-added (one-call + graph) ------------------------------
    easy_scene, _ = make_scene([{"shape": "cube"}])
    rows["ground_auto_added"] = {
        "make_scene_objects": len(easy_scene.objects),
        "make_scene_ground_auto_added": bool(easy_scene.ground_auto_added),
        "explicit_ground_auto": EasyScene(ground="sage").ground_auto_added,
        "no_ground_objects": len(make_scene([{"shape": "cube"}],
                                            ground=None)[0].objects),
    }
    # -- scene exercising the other five rows ------------------------------
    g = SceneGraph(lighting="noon")
    g.add_box("Hero", size=(1, 1, 1), at=(-2.4, -0.6, 0), color="terracotta")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        second = g.add_box("Hero", size=(1, 1, 1), at=(-0.7, -0.6, 0),
                           color="teal")
        dup_warn = g.duplicate("Hero", new_name="Hero", at_offset=(3.4, 0, 0))
    rows["duplicate_name_warning"] = {
        "second_add_name": second.name,
        "duplicate_explicit_name": dup_warn.name,
        "warnings": [f"{w.category.__name__}: {w.message}" for w in caught],
        "objects": sorted(g.objects),
    }
    g.add_box("Temp", size=(1.4, 1.4, 1.4), at=(0, -2.2, 0), color="red")
    before_delete = sorted(g.objects)
    g.delete("Temp")
    rows["delete_and_duplicate"] = {
        "before_delete": before_delete, "after_delete": sorted(g.objects),
        "duplicate_linked_mesh_shared":
            g.duplicate("Hero", linked=True, at_offset=(0, 2.6, 0)).mesh
            == g.get("Hero").mesh,
    }
    # origin pivot: door swung about its hinge edge
    g.add_box("Door", size=(1.6, 0.15, 2.0), at=(2.5, 1.0, 0),
              pivot=(-0.8, 0, 0), rotate=(0, 0, -50), color="lapis")
    from ashen_easy.scene_graph import _mat_point
    hinge = _mat_point(g.world_matrix("Door"), (-0.8, 0, 0))
    rows["origin_pivot"] = {"hinge_world": r3(hinge),
                            "hinge_at_origin": hinge == (2.5, 1.0, 0.0)}
    # apply transform bake
    g.add_box("Baked", size=(1, 1, 1), at=(-2.2, 1.7, 0),
              rotate=(0, 0, 30), scale=(2, 1, 0.6), color="gold")
    bounds_before = g.object_bounds("Baked")
    g.apply_transform("Baked")
    t = g.get("Baked").transform
    rows["apply_transform_bake"] = {
        "transform_after": [r3(t.location), r3(t.rotation), r3(t.scale),
                            r3(t.pivot)],
        "bounds_preserved": all(
            abs(a - b) < 1e-5
            for pair in zip(bounds_before, g.object_bounds("Baked"))
            for a, b in zip(*pair)),
    }
    # non-uniform scale normals (exact slant + visible squashed cylinder)
    slant = IndexedMesh("Slant", [(0, 0, 0), (1, 1, 0), (1, 1, 1),
                                  (0, 0, 1)], [(0, 1, 2, 3)])
    g2 = SceneGraph()
    g2.add_object("Slant", mesh=slant, scale=(3, 1, 1))
    core, _ = g2.build_core(ground=None)
    rows["nonuniform_scale_normals"] = {
        "world_face_normal": r3(g2.world_face_normals("Slant")[0]),
        "renderer_normal": r3(core.objects[0].mesh.normals[0]),
        "expected_inverse_transpose": [0.3162, -0.9487, 0.0],
    }
    g.add_cylinder("Squash", radius=0.55, height=1.3, at=(0.9, 1.8, 0),
                   scale=(2.4, 1, 1), color="copper")
    g.add_camera("Cam", at=(6.5, -8.5, 5.2), target=(0, 0.4, 0.6), fov=40)
    scene, camera = g.build_core()  # ground auto-added here too
    rows["ground_auto_added"]["graph_objects"] = len(scene.objects)
    rows["ground_auto_added"]["graph_ground_auto_added"] = bool(
        scene.ground_auto_added)
    return rows, scene, camera



def _draw(img, zbuf, rel, depth, normal, base, right, up, tan_half, sun):
    height, width = img.shape[:2]
    sx = (0.5 + 0.5 * (rel @ right) / (depth * tan_half * width / height)) * width
    sy = (0.5 - 0.5 * (rel @ up) / (depth * tan_half)) * height
    x0, x1 = max(0, int(sx.min())), min(width - 1, int(sx.max()) + 1)
    y0, y1 = max(0, int(sy.min())), min(height - 1, int(sy.max()) + 1)
    if x1 < x0 or y1 < y0:
        return
    ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    den = (sy[1] - sy[2]) * (sx[0] - sx[2]) + (sx[2] - sx[1]) * (sy[0] - sy[2])
    if abs(den) < 1e-9:
        return
    a = ((sy[1] - sy[2]) * (xs - sx[2]) + (sx[2] - sx[1]) * (ys - sy[2])) / den
    b = ((sy[2] - sy[0]) * (xs - sx[2]) + (sx[0] - sx[2]) * (ys - sy[2])) / den
    inside = (a >= 0) & (b >= 0) & (1 - a - b >= 0)
    if not inside.any():
        return
    z = a * depth[0] + b * depth[1] + (1 - a - b) * depth[2]
    region = zbuf[y0:y1 + 1, x0:x1 + 1]
    hit = inside & (z < region)
    if not hit.any():
        return
    shade = 0.32 + 0.68 * max(0.0, float(normal @ sun))
    region[hit] = z[hit]
    img[y0:y1 + 1, x0:x1 + 1][hit] = np.clip(base * shade, 0, 255)


def raster(scene, camera, width=640, height=360):
    eye = np.array(camera.eye, float)
    fwd = np.array(camera.target, float) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    tan_half = math.tan(math.radians(camera.fov) / 2)
    sun = np.array([-0.45, -0.35, 0.82]); sun /= np.linalg.norm(sun)
    img = np.zeros((height, width, 3), np.uint8)
    img[:] = (168, 196, 220)  # sky
    zbuf = np.full((height, width), 1e18)
    tris = 0
    for obj in scene.objects:
        pos = np.asarray(obj.mesh.positions, float) + np.asarray(obj.position)
        nor = np.asarray(obj.mesh.normals, float)
        hexcol = obj.material.color.lstrip("#")
        base = np.array([int(hexcol[i:i + 2], 16) for i in (0, 2, 4)], float)
        for i in range(0, len(pos), 3):
            rel = pos[i:i + 3] - eye
            depth = rel @ fwd
            if (depth < 0.3).any():  # Sutherland-Hodgman vs near plane
                poly = list(zip(rel, depth))
                clipped = []
                for (p1, d1), (p2, d2) in zip(poly, poly[1:] + poly[:1]):
                    if d1 >= 0.3:
                        clipped.append((p1, d1))
                    if (d1 >= 0.3) != (d2 >= 0.3):
                        f = (0.3 - d1) / (d2 - d1)
                        clipped.append((p1 + f * (p2 - p1), 0.3))
                if len(clipped) < 3:
                    continue
                rel = np.array([c[0] for c in clipped])
                depth = np.array([c[1] for c in clipped])
                fan = [(0, k, k + 1) for k in range(1, len(clipped) - 1)]
            else:
                fan = [(0, 1, 2)]
            for idx in fan:
                _draw(img, zbuf, rel[list(idx)], depth[list(idx)], nor[i],
                      base, right, up, tan_half, sun)
                tris += 1
    return img, tris


def main():
    t0 = time.time()
    rows, scene, camera = build()
    img, tris = raster(scene, camera)
    checks = {
        "ground_auto_added": rows["ground_auto_added"][
            "make_scene_ground_auto_added"]
            and rows["ground_auto_added"]["graph_ground_auto_added"]
            and rows["ground_auto_added"]["no_ground_objects"] == 1,
        "duplicate_name_warning": len(
            rows["duplicate_name_warning"]["warnings"]) == 2
            and rows["duplicate_name_warning"]["second_add_name"] == "Hero.001",
        "delete_and_duplicate": "Temp" not in
            rows["delete_and_duplicate"]["after_delete"]
            and rows["delete_and_duplicate"]["duplicate_linked_mesh_shared"],
        "origin_pivot": rows["origin_pivot"]["hinge_at_origin"],
        "apply_transform_bake": rows["apply_transform_bake"][
            "bounds_preserved"],
        "nonuniform_scale_normals": rows["nonuniform_scale_normals"][
            "world_face_normal"] == [0.3162, -0.9487, 0.0],
        "render_not_blank": len(np.unique(img.reshape(-1, 3), axis=0)) > 20,
    }
    assert all(checks.values()), checks
    sheet = Image.new("RGB", (640, 480), (18, 20, 28))
    sheet.paste(Image.fromarray(img), (0, 0))
    d = ImageDraw.Draw(sheet)
    lines = [
        "wave25 SCENE 640x360 CPU raster of build_core tris (no moderngl)",
        f"ground auto-added: make_scene {rows['ground_auto_added']['make_scene_objects']} obj, "
        f"graph {rows['ground_auto_added']['graph_objects']} obj, ground=None 1 obj",
        "duplicate name: Hero -> Hero.001 + Hero.002, 2 DuplicateNameWarnings",
        f"delete Temp gone; duplicate linked shares mesh; objects {rows['delete_and_duplicate']['after_delete']}",
        f"origin pivot hinge at {rows['origin_pivot']['hinge_world']}; apply bake identity, bounds kept",
        f"non-uniform normal {rows['nonuniform_scale_normals']['world_face_normal']} "
        f"= renderer {rows['nonuniform_scale_normals']['renderer_normal']}",
        "visible: auto ground, Hero/Hero.001/Hero.002 row, swung Door (pivot),",
        "Baked gold slab (applied), Squash copper ellipse (scale 2.4,1,1)",
    ]
    for i, line in enumerate(lines):
        d.text((10, 368 + i * 13), line, fill=(225, 235, 245))
    os.makedirs(PROOF, exist_ok=True)
    png = os.path.join(PROOF, "wave25_scene_contact.png")
    sheet.save(png)
    out = {"wave": 25, "area": "1 Scene & Objects",
           "baseline_breadth": 740, "candidate_rows": 6,
           "rows": rows, "checks": checks, "checks_all_true": True,
           "render": {"size": [640, 360], "contact_sheet": [640, 480],
                      "triangles_drawn": tris,
                      "unique_colours": int(len(np.unique(
                          img.reshape(-1, 3), axis=0))),
                      "method": "CPU z-buffer Lambert of real build_core "
                                "triangles/normals; GL unavailable "
                                "(moderngl missing), not claimed"},
           "contact_sheet": "proof/wave25_scene_contact.png",
           "seconds": round(time.time() - t0, 3), "heavy_render": False,
           "github_push": False}
    with open(os.path.join(PROOF, "wave25_scene.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"rows": 6, "all_ok": True, "tris": tris,
                      "seconds": out["seconds"], "png": png}))


if __name__ == "__main__":
    main()
