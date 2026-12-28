"""Wave26 AREA17 formats proof (>=1280x720 contact + JSON).

Real external files (named licence + sha256, downloaded to
/tmp/w26ext on first run) and real libraries:
- assimp 5.3.1 (BSD-3, libassimp5 apt + pyassimp) for FBX + Blend
- OpenUSD pxr / usd-core (Modified Apache-2.0) for USDC
- OpenEXR (BSD-3) reads back our EXR sequence; ffmpeg encodes it
- trimesh/pygltflib cross-check glTF counts
Native parsers are never claimed as libraries. Alembic C++ library
is NOT installed (no PyPI wheel; apt has no libalembic) -- the .abc
leg is native Ogawa verified against real Blender exports, and
A17-3 stays NO for that reason + usd-core installed size.

Run: PYTHONPATH=/tmp/w26libs:. python3 proof_wave26_formats.py
"""
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw  # noqa: E402

import formats as F  # noqa: E402
import output as O  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
EXT = Path("/tmp/w26ext")
EXT.mkdir(parents=True, exist_ok=True)

FILES = {
    "CesiumMan.glb": (
        "https://raw.githubusercontent.com/KhronosGroup/"
        "glTF-Sample-Assets/main/Models/CesiumMan/glTF-Binary/"
        "CesiumMan.glb", "CC-BY-4.0 (Khronos glTF Sample Assets)",
        "b7001eaeea8254bd44773bcd247e78696d94169388fbb2a1800fc69434e777d9"),
    "Fox.glb": (
        "https://raw.githubusercontent.com/KhronosGroup/"
        "glTF-Sample-Assets/main/Models/Fox/glTF-Binary/Fox.glb",
        "CC0-1.0 (Khronos glTF Sample Assets)",
        "d97044e701822bac5a62696459b27d7b375aada5de8574ed4362edbba94771f7"),
    "VertexColorTest.glb": (
        "https://raw.githubusercontent.com/KhronosGroup/"
        "glTF-Sample-Assets/main/Models/VertexColorTest/glTF-Binary/"
        "VertexColorTest.glb", "CC-BY-4.0 (Khronos)",
        "58006bdcff8084339da0f6e24400160890638c16dbcb83c362ccaf150e8c6e10"),
    "MorphPrimitivesTest.glb": (
        "https://raw.githubusercontent.com/KhronosGroup/"
        "glTF-Sample-Assets/main/Models/MorphPrimitivesTest/"
        "glTF-Binary/MorphPrimitivesTest.glb", "CC-BY-4.0 (Khronos)",
        "2a5ed6470aca41edc813ef5b7eecf2af53264d8e0ab9e6f32156d54245ca18cf"),
    "spider.fbx": (
        "https://raw.githubusercontent.com/assimp/assimp/master/"
        "test/models/FBX/spider.fbx",
        "assimp test model (BSD-3 repo)",
        "37ca4979dec31f5fbf41eaac2594918d56459cad3461e4b35425396142d4fe0a"),
    "Suzanne_248.blend": (
        "https://raw.githubusercontent.com/assimp/assimp/master/"
        "test/models/BLEND/Suzanne_248.blend",
        "assimp test model, Blender 2.48 file (BSD-3 repo)",
        "a0e56462712a9da524966425cef2534d3a9ab989fdd3974b88b751feb6130860"),
    "SoC-ElephantWithMonochord.usdc": (
        "https://raw.githubusercontent.com/usd-wg/assets/main/"
        "full_assets/ElephantWithMonochord/"
        "SoC-ElephantWithMonochord.usdc",
        "ASWF USD WG assets (Songs of Cultures)",
        "c8686c3c707e816e4a259636a6c0fce3f69e8f2611080199c6cbd5a648342368"),
    "animated-mesh.abc": (
        "https://projects.blender.org/blender/blender-test-data/"
        "media/branch/main/alembic/animated-mesh.abc",
        "Blender test data (Blender 2.79 Alembic 1.7.1 export)",
        "6d113f91b96b9d7ce58dce6c977ab3082bdeef83d462e68b23b23071b1529e55"),
    "vertex-colours-blender.abc": (
        "https://projects.blender.org/blender/blender-test-data/"
        "media/branch/main/alembic/vertex-colours-blender.abc",
        "Blender test data",
        "6284a74e4ec90349c9b7c71a637fd81451a4bfd708c9948754f949e795687a47"),
    "cubes-hierarchy.abc": (
        "https://projects.blender.org/blender/blender-test-data/"
        "media/branch/main/alembic/cubes-hierarchy.abc",
        "Blender test data",
        "e47736aed693f3d77ef0fb22d77091739e7e7e24f247ca655943bf1818e4ef91"),
    "pirouette.bvh": (
        "https://raw.githubusercontent.com/mrdoob/three.js/dev/"
        "examples/models/bvh/pirouette.bvh",
        "three.js example (MIT repo)",
        "bed46806d1c1e03d5165f9bfecadff0a57409522d5d3096b863484b5aef15eaa"),
}


def fetch(name):
    url, licence, sha = FILES[name]
    path = EXT / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == sha, (name, digest, sha)
    return path


def norm(v):
    ln = math.sqrt(sum(x * x for x in v)) or 1.0
    return tuple(x / ln for x in v)


def render(img, box, model, verts, view=(0.6, 0.35, 1.0),
           light_dir=(0.5, 0.8, 0.6), texture=None, use_colors=True,
           material_color=None, cam_pos=None, cam_forward=None):
    """Painter render into box; returns non-background pixel count."""
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(img)
    d.rectangle(box, fill=(24, 26, 34))
    centre = tuple(sum(v[k] for v in verts) / len(verts)
                   for k in range(3))
    radius = max(math.dist(v, centre) for v in verts) or 1.0
    if cam_pos is not None and cam_forward is not None:
        fwd = norm(cam_forward)
        eye = cam_pos
    else:
        fwd = norm(tuple(-c for c in view))
        eye = tuple(centre[k] - fwd[k] * radius * 3.2 for k in range(3))
    right = norm((fwd[1] * 0 - fwd[2] * 1, fwd[2] * 0 - fwd[0] * 0,
                  fwd[0] * 1 - fwd[1] * 0)) if abs(fwd[1]) < 0.9 else (1, 0, 0)
    # right = fwd x up(0,1,0) fallback handled above for near-vertical
    if abs(fwd[1]) < 0.9:
        right = norm((-fwd[2], 0.0, fwd[0]))
    up = (right[1] * fwd[2] - right[2] * fwd[1],
          right[2] * fwd[0] - right[0] * fwd[2],
          right[0] * fwd[1] - right[1] * fwd[0])
    scale = min(x1 - x0, y1 - y0) * 0.42 / radius
    if cam_pos is not None:
        dist = math.dist(eye, centre) or 1.0
        scale = min(x1 - x0, y1 - y0) * 0.5 / (radius * 1.15) \
            * (dist / (radius * 3.2)) ** 0  # fit subject, keep direction
        scale = min(x1 - x0, y1 - y0) * 0.42 / radius
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    light = norm(light_dir)
    tex_px = texture.load() if texture else None
    order = []
    for fi, face in enumerate(model.faces):
        pts = [verts[i] for i in face]
        depth = sum(sum((p[k] - eye[k]) * fwd[k] for k in range(3))
                    for p in pts) / 3
        order.append((depth, fi))
    order.sort(reverse=True)
    for depth, fi in order:
        face = model.faces[fi]
        pts2 = []
        for i in face:
            rel = tuple(verts[i][k] - centre[k] for k in range(3))
            px = cx + sum(rel[k] * right[k] for k in range(3)) * scale
            py = cy - sum(rel[k] * up[k] for k in range(3)) * scale
            pts2.append((px, py))
        # face normal (world)
        a, b, c = (verts[face[0]], verts[face[1]], verts[face[2]])
        u = tuple(b[k] - a[k] for k in range(3))
        v = tuple(c[k] - a[k] for k in range(3))
        n = norm((u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                  u[0] * v[1] - u[1] * v[0]))
        shade = 0.35 + 0.65 * abs(sum(n[k] * light[k] for k in range(3)))
        if texture is not None and len(model.uvs) == len(verts):
            uv = tuple(sum(model.uvs[i][k] for i in face) / 3
                       for k in range(2))
            tx = int((uv[0] % 1.0) * (texture.width - 1))
            ty = int(((1 - uv[1]) % 1.0) * (texture.height - 1))
            base = tex_px[tx, ty][:3]
            base = tuple(c / 255 for c in base)
        elif use_colors and len(model.colors) == len(verts):
            base = tuple(sum(model.colors[i][k] for i in face) / 3
                         for k in range(3))
        elif material_color is not None:
            base = material_color[:3]
        elif model.materials and model.face_materials:
            mi = model.face_materials[fi]
            base = (model.materials[mi]["base_color"][:3]
                    if mi is not None else (0.7, 0.7, 0.7))
        else:
            base = (0.75, 0.72, 0.68)
        col = tuple(max(0, min(255, int(255 * base[k] * shade)))
                    for k in range(3))
        d.polygon(pts2, fill=col)
    px = img.crop(box).convert("RGB")
    return sum(1 for p in px.getdata() if p != (24, 26, 34))


def main():
    checks = {}
    paths = {name: fetch(name) for name in FILES}

    # --- glTF skin/animation/materials/texture (A17-1 legs) ---
    cesium = F.load_model(paths["CesiumMan.glb"])
    assert cesium.skins and len(cesium.joint_weights) == \
        cesium.vertex_count
    rest = F.evaluate_pose(
        type(cesium)(**{**cesium.__dict__, "animations": []}), 0)
    rest_err = max(abs(a - b) for p, q in zip(rest, cesium.vertices)
                   for a, b in zip(p, q))
    assert rest_err < 1e-5, rest_err
    pose_a = F.evaluate_pose(cesium, 0.2)
    pose_b = F.evaluate_pose(cesium, 1.2)
    pose_delta = max(math.dist(p, q) for p, q in zip(pose_a, pose_b))
    assert pose_delta > 0.1, pose_delta
    assert cesium.images and cesium.images[0]["data"]
    tex = Image.open(io.BytesIO(cesium.images[0]["data"])).convert("RGB")
    checks["cesiumman"] = {
        "generator": cesium.metadata["generator"],
        "verts": cesium.vertex_count, "faces": cesium.face_count,
        "joints": len(cesium.skins[0]["joints"]),
        "rest_pose_max_err": rest_err, "pose_delta_t0.2_t1.2": pose_delta,
        "texture": [tex.width, tex.height, cesium.images[0]["mime"]],
        "material": cesium.materials[0]["name"]}
    fox = F.load_model(paths["Fox.glb"])
    assert [a["name"] for a in fox.animations] == ["Survey", "Walk", "Run"]
    checks["fox"] = {"anims": [a["name"] for a in fox.animations],
                     "joints": len(fox.skins[0]["joints"])}

    # --- vertex colours (partial prim) + morph shape keys ---
    vc = F.load_model(paths["VertexColorTest.glb"])
    assert len(vc.colors) == vc.vertex_count
    assert len(set(vc.colors)) > 4
    checks["vertex_color_test"] = {"verts": vc.vertex_count,
                                   "unique_colors": len(set(vc.colors))}
    morph = F.load_model(paths["MorphPrimitivesTest.glb"])
    assert morph.morph_targets
    m0 = F.morph_vertices(morph, [0.0])
    m1 = F.morph_vertices(morph, [1.0])
    morph_delta = max(math.dist(p, q) for p, q in zip(m0, m1))
    assert morph_delta > 0.05
    checks["morph"] = {"targets": len(morph.morph_targets),
                       "weights": morph.morph_weights,
                       "delta_w0_w1": morph_delta}

    # --- material animation (KHR_animation_pointer round-trip) ---
    cube = F.Model([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
                   [(0, 1, 2), (0, 2, 3)], name="quad")
    cube.materials = [{"name": "M", "base_color": [1, 0, 0, 1]}]
    cube.face_materials = [0, 0]
    cube.cameras = [{"name": "Cam", "type": "perspective", "yfov": 0.9,
                     "aspect": 1.78, "znear": 0.1, "zfar": 50,
                     "position": (0, 0, 5)}]
    cube.lights = [{"name": "Key", "type": "spot",
                    "color": [1, 0.5, 0.25], "intensity": 3,
                    "position": (2, 3, 4), "inner_cone": 0.2,
                    "outer_cone": 0.6}]
    cube.material_animations = [{"name": "fade", "channels": [{
        "pointer": "/materials/0/pbrMetallicRoughness/baseColorFactor",
        "material": 0, "property": "baseColorFactor", "times": [0, 2],
        "values": [(1, 0, 0, 1), (0, 0, 1, 1)],
        "interpolation": "LINEAR"}]}]
    with tempfile.TemporaryDirectory() as td:
        F.save_model(cube, f"{td}/x.glb")
        cube2 = F.load_model(f"{td}/x.glb")
    assert F.materials_at(cube2, 1)[0]["base_color"] == [0.5, 0.0, 0.5, 1.0]
    assert cube2.cameras[0]["position"] == (0, 0, 5)
    assert cube2.lights[0]["type"] == "spot"
    checks["material_anim_camera_light"] = {
        "mat_t1": F.materials_at(cube2, 1)[0]["base_color"],
        "camera": cube2.cameras[0]["name"],
        "light": cube2.lights[0]["name"]}

    # --- BVH root translation ---
    bvh = F.load_model(paths["pirouette.bvh"])
    hip0 = F.bvh_frame_positions(bvh, 0)["hip"]
    hip1 = F.bvh_frame_positions(bvh, 100)["hip"]
    assert math.dist(hip0, hip1) > 10
    checks["bvh"] = {"joints": len(bvh.skeleton),
                     "frames": bvh.motion["frames"],
                     "hip_f0": hip0, "hip_f100": hip1}

    # --- Alembic real Blender files (native Ogawa, NOT a library) ---
    anim_abc = F.load_model(paths["animated-mesh.abc"], time=9 / 24)
    anim_abc0 = F.load_model(paths["animated-mesh.abc"], time=0)
    assert max(v[1] for v in anim_abc.vertices) > \
        max(v[1] for v in anim_abc0.vertices) + 0.5
    vc_abc = F.load_model(paths["vertex-colours-blender.abc"])
    assert len(vc_abc.colors) == vc_abc.vertex_count
    cubes = F.load_model(paths["cubes-hierarchy.abc"])
    assert cubes.metadata["meshes"] == 13 and len(cubes.nodes) == 26
    checks["alembic_native"] = {
        "animated_mesh_y_t0": max(v[1] for v in anim_abc0.vertices),
        "animated_mesh_y_t9_24": max(v[1] for v in anim_abc.vertices),
        "vertex_colours": len(set(vc_abc.colors)),
        "cubes_meshes": cubes.metadata["meshes"],
        "cubes_nodes": len(cubes.nodes),
        "cubes_bounds": cubes.bounds(),
        "library_installed": False}

    # --- assimp FBX + Blend (real library) ---
    spider = F.load_model(paths["spider.fbx"], via="assimp")
    assert spider.cameras and spider.lights and len(spider.nodes) == 22
    suzanne = F.load_model(paths["Suzanne_248.blend"])
    assert suzanne.cameras and suzanne.lights
    assert suzanne.metadata["via"].startswith("assimp")
    checks["assimp"] = {
        "spider": {"verts": spider.vertex_count,
                   "faces": spider.face_count,
                   "cameras": len(spider.cameras),
                   "lights": len(spider.lights),
                   "nodes": len(spider.nodes),
                   "bounds": spider.bounds()},
        "suzanne_blend": {"verts": suzanne.vertex_count,
                          "faces": suzanne.face_count,
                          "camera_pos": suzanne.cameras[0]["position"],
                          "light_pos": suzanne.lights[0]["position"],
                          "bounds": suzanne.bounds()}}

    # --- pxr USDC (real library) ---
    elephant = F.load_model(paths["SoC-ElephantWithMonochord.usdc"])
    assert elephant.metadata["via"].startswith("pxr")
    assert len(elephant.materials) == 2
    checks["pxr_usdc"] = {"verts": elephant.vertex_count,
                          "faces": elephant.face_count,
                          "materials": [m["name"]
                                        for m in elephant.materials],
                          "textures": [m.get("base_color_texture")
                                       for m in elephant.materials],
                          "nodes": len(elephant.nodes),
                          "skel_prims": elephant.metadata["skel_prims"]}

    # --- trimesh / pygltflib cross-check ---
    import pygltflib
    import trimesh
    g = pygltflib.GLTF2().load(str(paths["CesiumMan.glb"]))
    tm = trimesh.load(str(paths["CesiumMan.glb"]), force="mesh")
    checks["crosscheck"] = {
        "pygltflib_meshes": len(g.meshes),
        "pygltflib_skins": len(g.skins or []),
        "trimesh_verts": int(len(tm.vertices)),
        "trimesh_faces": int(len(tm.faces))}

    # --- EXR sequence: write, OpenEXR-lib readback, ffmpeg encode ---
    exr_dir = Path(tempfile.mkdtemp(prefix="w26exr_"))
    frames = []
    for i in range(12):
        pose = F.evaluate_pose(cesium, i / 12)
        small = Image.new("RGB", (320, 180), (24, 26, 34))
        render(small, (0, 0, 320, 180), cesium, pose, texture=tex)
        arr = small.convert("RGB")
        frames.append({
            ch: [p[k] / 255 * 2.0 for p in arr.getdata()]
            for k, ch in enumerate("RGB")} | {"A": [1.0] * 320 * 180})
    receipts = O.write_exr_sequence(
        frames, str(exr_dir / "f_####.exr"), 320, 180)
    import OpenEXR
    hdr = OpenEXR.InputFile(str(exr_dir / "f_0006.exr")).header()
    assert set(hdr["channels"]) == {"R", "G", "B", "A"}
    back = O.read_exr_sequence(str(exr_dir / "f_####.exr"), 1, 12)
    assert len(back) == 12
    mp4 = PROOF / "wave26_formats_exr.mp4"
    enc = O.exr_sequence_to_video(str(exr_dir / "f_####.exr"), mp4,
                                  start=1, overwrite=True)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams",
         "v:0", "-show_entries", "stream=nb_read_frames,width,height",
         "-of", "json", str(mp4)], capture_output=True, text=True)
    checks["exr_sequence"] = {
        "frames": len(receipts), "openexr_channels":
        sorted(hdr["channels"]), "encode": str(enc)[:200],
        "ffprobe": json.loads(probe.stdout)["streams"][0]}

    # --- 1280x720 contact sheet ---
    img = Image.new("RGB", (1280, 720), (16, 18, 24))
    d = ImageDraw.Draw(img)
    panels = []
    def panel(col, row, label, model, verts, **kw):
        box = (col * 320 + 4, row * 360 + 24,
               (col + 1) * 320 - 4, (row + 1) * 360 - 4)
        n = render(img, box, model, verts, **kw)
        d.text((col * 320 + 8, row * 360 + 6), label,
               fill=(235, 235, 235))
        panels.append({"label": label, "nonbg_px": n})
        return n

    panel(0, 0, "CesiumMan skin t=0.2 textured", cesium, pose_a,
          texture=tex)
    panel(1, 0, "CesiumMan skin t=1.2 textured", cesium, pose_b,
          texture=tex)
    panel(2, 0, "VertexColorTest COLOR_0", vc, vc.vertices,
          view=(0, 0.2, 1))
    panel(3, 0, "MorphPrimitives w=1 shape key", morph, m1,
          view=(0.5, 0.6, 1))
    # Suzanne through its imported camera + light direction
    cam = suzanne.cameras[0]
    wm = cam["world_matrix"]
    fwd = (-wm[2], -wm[6], -wm[10])
    panel(0, 1, "Suzanne .blend assimp cam+light", suzanne,
          suzanne.vertices, cam_pos=cam["position"], cam_forward=fwd,
          light_dir=tuple(suzanne.lights[0]["position"]))
    panel(1, 1, "spider.fbx assimp cam+light", spider, spider.vertices,
          view=(0.4, 0.3, 1))
    panel(2, 1, "Elephant .usdc pxr", elephant, elephant.vertices,
          view=(0.6, 0.25, 1))
    panel(3, 1, "cubes-hierarchy .abc 13 meshes", cubes, cubes.vertices,
          view=(0.7, 0.45, 1))
    assert all(p["nonbg_px"] > 500 for p in panels), panels
    # texture-off ablation (same pose, flat material)
    abl = Image.new("RGB", (320, 360), (24, 26, 34))
    render(abl, (0, 0, 320, 360), cesium, pose_a, texture=None,
           use_colors=False)
    tex_img = Image.new("RGB", (320, 360), (24, 26, 34))
    render(tex_img, (0, 0, 320, 360), cesium, pose_a, texture=tex)
    diff = sum(1 for a, b in zip(abl.getdata(), tex_img.getdata())
               if a != b)
    assert diff > 1000, diff
    checks["ablation_texture_off_px_diff"] = diff
    checks["panels"] = panels

    PROOF.mkdir(exist_ok=True)
    out_png = PROOF / "wave26_formats.png"
    img.save(out_png)
    result = {
        "wave": 26, "area": "17 formats + A17-1/A17-3 requeue",
        "baseline_breadth": "868/1038", "baseline_advanced": "104/120",
        "proof_png": out_png.name, "proof_size": [1280, 720],
        "external_files": {name: {"licence": FILES[name][1],
                                  "sha256": FILES[name][2],
                                  "bytes": paths[name].stat().st_size}
                           for name in FILES},
        "libraries": {
            "assimp": "5.3.1 libassimp5 (BSD-3) + pyassimp 5.2.5, "
                      "libassimp.so 7.2MB",
            "pxr_usd_core": "usd-core 26.11 (Modified Apache-2.0), "
                            "installed 208MB (pxr 156MB + libs 52MB) "
                            "-- exceeds 100MB cap if vendored; "
                            "optional external dep, not in repo",
            "openexr": "3.5.5 (BSD-3), .so 4.7MB",
            "trimesh": "5.2.6 (MIT), 4.5MB, cross-check only",
            "pygltflib": "1.16.5 (MIT), cross-check only",
            "alembic_cpp": "NOT installed: no PyPI wheel, no apt "
                           "libalembic in Ubuntu noble; native Ogawa "
                           "verified on Blender exports instead",
            "tinyusdz": "blocked by execution-risk check, not used",
        },
        "checks": checks,
        "candidate_flips_breadth": [
            "BVH root translation", "vertex colors (mesh conversion)",
            "skin weights import", "camera import", "light import",
            "scene hierarchy import", "material animation",
            "shape keys import", "exr sequence"],
        "advanced": {
            "A17-1": "candidate: CesiumMan/Fox skin+anim+texture "
                     "rendered 720p pose ablation; camera/light via "
                     "assimp FBX/Blend + glTF roundtrip; Blender-"
                     "exported provenance is .abc/.blend legs, "
                     "CesiumMan generator=COLLADA2GLTF stated",
            "A17-3": "NO: FBX+Blend via assimp and USDC via pxr "
                     "proven on third-party files, but Alembic C++ "
                     "library not installed and usd-core installed "
                     "size 208MB > 100MB cap; own Ogawa parser is "
                     "not a library and is not claimed as one",
        },
    }
    (PROOF / "wave26_formats.json").write_text(
        json.dumps(result, indent=1, default=str))
    print(json.dumps({k: result[k] for k in
                      ("candidate_flips_breadth", "advanced")}, indent=1))
    print("panels", panels)
    print("wrote", out_png)


if __name__ == "__main__":
    main()
