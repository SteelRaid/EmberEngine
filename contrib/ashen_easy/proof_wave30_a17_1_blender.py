"""Wave30 A17-1: author ONE asset in real Blender and export it as glTF.

Run INSIDE Blender (headless), not system python:
  blender -b --factory-startup -noaudio \
      --python proof_wave30_a17_1_blender.py

Why authored here: no existing single file carries all four A17-1 legs.
CesiumMan.glb generator is COLLADA2GLTF (wave26 proof JSON admits it),
Knight.glb is Khronos glTF Blender I/O v1.7.33 but has 0 cameras, Fox has
no camera. So this script builds a skinned, animated character with
materials+texture, a camera and lights in Blender itself, saves the
.blend source, exports .glb with Blender's own glTF exporter, and dumps
the pre-export source truth (evaluated skinned vertices per frame,
camera, materials, texture) that proof_wave30_a17_1.py then measures
the generic loader against. Licence: CC0-1.0 (authored for this proof).
"""
import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
PROOF = os.path.join(HERE, "proof")
os.makedirs(PROOF, exist_ok=True)
GLB = os.path.join(PROOF, "wave30_a17_1_asset.glb")
BLEND = os.path.join(PROOF, "wave30_a17_1_source.blend")
TRUTH = os.path.join(PROOF, "wave30_a17_1_source.json")
TEX_SRC = os.path.join(PROOF, "wave30_a17_1_texture_source.png")

FPS = 24
FRAMES = [1, 13, 25, 37, 49]          # t = 0, .5, 1, 1.5, 2 s

# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 1, 49
scene.unit_settings.system = "METRIC"

# ---------------------------------------------------------------- bones
# name: (head, tail, parent)  Blender Z-up, character faces -Y.
BONES = {
    "root":       ((0, 0, 0.95), (0, 0, 1.10), None),
    "spine":      ((0, 0, 1.10), (0, 0, 1.32), "root"),
    "chest":      ((0, 0, 1.32), (0, 0, 1.52), "spine"),
    "neck":       ((0, 0, 1.52), (0, 0, 1.62), "chest"),
    "head":       ((0, 0, 1.62), (0, 0, 1.86), "neck"),
    "upperarm.L": ((0.24, 0, 1.48), (0.52, 0, 1.30), "chest"),
    "forearm.L":  ((0.52, 0, 1.30), (0.74, 0, 1.16), "upperarm.L"),
    "hand.L":     ((0.74, 0, 1.16), (0.86, 0, 1.10), "forearm.L"),
    "upperarm.R": ((-0.24, 0, 1.48), (-0.52, 0, 1.30), "chest"),
    "forearm.R":  ((-0.52, 0, 1.30), (-0.74, 0, 1.16), "upperarm.R"),
    "hand.R":     ((-0.74, 0, 1.16), (-0.86, 0, 1.10), "forearm.R"),
    "thigh.L":    ((0.13, 0, 0.95), (0.15, 0, 0.52), "root"),
    "shin.L":     ((0.15, 0, 0.52), (0.16, 0, 0.12), "thigh.L"),
    "foot.L":     ((0.16, 0, 0.12), (0.16, -0.18, 0.04), "shin.L"),
    "thigh.R":    ((-0.13, 0, 0.95), (-0.15, 0, 0.52), "root"),
    "shin.R":     ((-0.15, 0, 0.52), (-0.16, 0, 0.12), "thigh.R"),
    "foot.R":     ((-0.16, 0, 0.12), (-0.16, -0.18, 0.04), "shin.R"),
}
arm_data = bpy.data.armatures.new("EmberKnightRig")
arm = bpy.data.objects.new("EmberKnightRig", arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
for name, (head, tail, parent) in BONES.items():
    eb = arm_data.edit_bones.new(name)
    eb.head, eb.tail = head, tail
    if parent:
        eb.parent = arm_data.edit_bones[parent]
        eb.use_connect = True
bpy.ops.object.mode_set(mode="OBJECT")

# ------------------------------------------------------------- materials
def make_material(name, base, metallic, roughness, emission=None,
                  emission_strength=1.0, double_sided=False, texture=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = not double_sided
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*base, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if texture:
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = texture
        mat.node_tree.links.new(tex.outputs["Color"],
                                bsdf.inputs["Base Color"])
    return mat

# Armour texture painted in Blender: steel panels, rivets, crimson stripe.
img = bpy.data.images.new("ArmourPanels", 256, 256, alpha=False)
px = []
for y in range(256):
    for x in range(256):
        panel = ((x // 64) + (y // 64)) % 2
        r, g, b = (0.62, 0.68, 0.78) if panel else (0.45, 0.52, 0.66)
        if x % 64 < 3 or y % 64 < 3:
            r, g, b = 0.16, 0.18, 0.24
        if 112 < x < 144:
            r, g, b = 0.72, 0.10, 0.12
        if (x % 64 in (8, 9, 54, 55)) and (y % 64 in (8, 9, 54, 55)):
            r, g, b = 0.95, 0.80, 0.35
        px += [r, g, b, 1.0]
img.pixels = px
img.filepath_raw = TEX_SRC
img.file_format = "PNG"
img.save()
img.pack()

MATS = {
    "ArmourSteel": make_material("ArmourSteel", (0.55, 0.62, 0.72),
                                 0.9, 0.34, texture=img),
    "ClothCrimson": make_material("ClothCrimson", (0.45, 0.03, 0.05),
                                  0.0, 0.85, double_sided=True),
    "GoldTrim": make_material("GoldTrim", (0.83, 0.55, 0.12), 1.0, 0.28),
    "VisorGlow": make_material("VisorGlow", (0.02, 0.05, 0.06), 0.2, 0.4,
                               emission=(0.10, 0.90, 0.85),
                               emission_strength=2.0),
    "LeatherDark": make_material("LeatherDark", (0.08, 0.06, 0.05),
                                 0.0, 0.9),
}

# ------------------------------------------------------------ mesh parts
def seg_dist(p, a, b):
    a, b, p = Vector(a), Vector(b), Vector(p)
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + ab * t)).length

def assign_weights(obj, candidates, power=6.0):
    """Smooth skin weights from distance to candidate bone segments."""
    groups = {n: obj.vertex_groups.new(name=n) for n in candidates}
    for v in obj.data.vertices:
        raw = []
        for n in candidates:
            d = seg_dist(v.co, BONES[n][0], BONES[n][1])
            raw.append((n, 1.0 / (d ** power + 1e-6)))
        raw.sort(key=lambda kv: -kv[1])
        top = raw[:4]
        total = sum(w for _, w in top)
        for n, w in top:
            if w / total > 0.001:
                groups[n].add([v.index], w / total, "REPLACE")

parts = []
def finish_part(obj, material, candidates, smooth=True):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.select_set(False)
    obj.data.materials.append(MATS[material])
    if smooth:
        for poly in obj.data.polygons:
            poly.use_smooth = True
    assign_weights(obj, candidates)
    parts.append(obj)
    return obj

def tube(name, a, b, r0, r1, material, candidates, rings=7, sides=14,
         squash_y=1.0):
    a, b = Vector(a), Vector(b)
    axis = (b - a).normalized()
    helper = Vector((0, 0, 1)) if abs(axis.z) < 0.9 else Vector((1, 0, 0))
    u = axis.cross(helper).normalized()
    w = axis.cross(u).normalized()
    verts, faces, uvs = [], [], []
    for i in range(rings):
        t = i / (rings - 1)
        c = a.lerp(b, t)
        r = r0 + (r1 - r0) * t
        for j in range(sides):
            th = 2 * math.pi * j / sides
            off = (u * math.cos(th) + w * math.sin(th)) * r
            off.y *= squash_y
            verts.append(tuple(c + off))
            uvs.append((j / sides, t * 2.0))
    for i in range(rings - 1):
        for j in range(sides):
            j2 = (j + 1) % sides
            faces.append((i * sides + j, i * sides + j2,
                          (i + 1) * sides + j2, (i + 1) * sides + j))
    ca, cb = len(verts), len(verts) + 1
    verts += [tuple(a), tuple(b)]
    uvs += [(0.5, 0.0), (0.5, 2.0)]
    for j in range(sides):
        j2 = (j + 1) % sides
        faces.append((ca, j2, j))
        faces.append((cb, (rings - 1) * sides + j,
                      (rings - 1) * sides + j2))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    uv = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        uv.data[loop.index].uv = uvs[loop.vertex_index]
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return finish_part(obj, material, candidates)

def sphere(name, loc, scale, material, candidates):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=16, radius=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    return finish_part(obj, material, candidates)

def box(name, loc, scale, material, candidates, smooth=False):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    return finish_part(obj, material, candidates, smooth=smooth)

# torso / pelvis / chest
tube("Torso", (0, 0, 0.98), (0, 0, 1.52), 0.27, 0.21, "ArmourSteel",
     ["root", "spine", "chest"], rings=9, sides=18, squash_y=0.74)
sphere("Pelvis", (0, 0, 1.00), (0.25, 0.18, 0.17), "LeatherDark",
       ["root", "thigh.L", "thigh.R"])
sphere("ChestPlate", (0, -0.02, 1.44), (0.31, 0.21, 0.25), "ArmourSteel",
       ["chest", "spine"])
bpy.ops.mesh.primitive_torus_add(major_radius=0.255, minor_radius=0.032,
                                 major_segments=28, minor_segments=10,
                                 location=(0, 0, 1.13))
belt = bpy.context.active_object
belt.name = "Belt"
belt.scale = (1.0, 0.76, 1.0)
finish_part(belt, "GoldTrim", ["root", "spine"])
# head / helmet / visor / crest
sphere("Head", (0, 0, 1.74), (0.165, 0.155, 0.185), "ArmourSteel",
       ["head", "neck"])
box("Visor", (0, -0.145, 1.76), (0.105, 0.018, 0.028), "VisorGlow",
    ["head"])
box("Crest", (0, 0.01, 1.93), (0.016, 0.16, 0.085), "ClothCrimson",
    ["head"])
# arms + pauldrons + hands
for side in "LR":
    s = 1 if side == "L" else -1
    sphere(f"Pauldron.{side}", (s * 0.30, 0, 1.50), (0.15, 0.15, 0.13),
           "GoldTrim", [f"upperarm.{side}", "chest"])
    tube(f"UpperArm.{side}", BONES[f"upperarm.{side}"][0],
         BONES[f"upperarm.{side}"][1], 0.092, 0.078, "ArmourSteel",
         [f"upperarm.{side}", f"forearm.{side}", "chest"])
    tube(f"Forearm.{side}", BONES[f"forearm.{side}"][0],
         BONES[f"forearm.{side}"][1], 0.078, 0.062, "ArmourSteel",
         [f"forearm.{side}", f"upperarm.{side}", f"hand.{side}"])
    sphere(f"Hand.{side}", (s * 0.80, 0, 1.13), (0.07, 0.07, 0.08),
           "GoldTrim", [f"hand.{side}", f"forearm.{side}"])
    tube(f"Thigh.{side}", BONES[f"thigh.{side}"][0],
         BONES[f"thigh.{side}"][1], 0.115, 0.09, "LeatherDark",
         [f"thigh.{side}", f"shin.{side}", "root"])
    tube(f"Shin.{side}", BONES[f"shin.{side}"][0],
         BONES[f"shin.{side}"][1], 0.09, 0.068, "ArmourSteel",
         [f"shin.{side}", f"thigh.{side}", f"foot.{side}"])
    box(f"Foot.{side}", (s * 0.16, -0.07, 0.045), (0.068, 0.15, 0.045),
        "LeatherDark", [f"foot.{side}", f"shin.{side}"])
# cape: curved grid behind the body (+Y), crimson, double-sided
verts, faces, uvs = [], [], []
COLS, ROWS = 9, 11
for i in range(ROWS):
    t = i / (ROWS - 1)                      # 0 top -> 1 bottom
    z = 1.56 - 1.06 * t
    half = 0.30 + 0.10 * t
    for j in range(COLS):
        u = j / (COLS - 1) * 2 - 1
        verts.append((u * half, 0.20 + 0.10 * t + 0.05 * u * u, z))
        uvs.append((j / (COLS - 1), 1 - t))
for i in range(ROWS - 1):
    for j in range(COLS - 1):
        a = i * COLS + j
        faces.append((a, a + 1, a + COLS + 1, a + COLS))
cape_mesh = bpy.data.meshes.new("Cape")
cape_mesh.from_pydata(verts, [], faces)
cape_mesh.update()
uv = cape_mesh.uv_layers.new(name="UVMap")
for loop in cape_mesh.loops:
    uv.data[loop.index].uv = uvs[loop.vertex_index]
cape = bpy.data.objects.new("Cape", cape_mesh)
scene.collection.objects.link(cape)
finish_part(cape, "ClothCrimson", ["chest", "spine", "root"])

# join into one skinned mesh
for obj in parts:
    obj.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
bpy.ops.object.join()
body = bpy.context.active_object
body.name = "EmberKnight"
body.parent = arm
mod = body.modifiers.new("Armature", "ARMATURE")
mod.object = arm

# --------------------------------------------------------- camera/lights
cam_data = bpy.data.cameras.new("HeroCamera")
cam_data.lens = 40.0
cam_data.sensor_width = 36.0
cam_data.sensor_height = 24.0
cam_data.sensor_fit = "VERTICAL"
cam_data.clip_start, cam_data.clip_end = 0.1, 100.0
cam = bpy.data.objects.new("HeroCamera", cam_data)
scene.collection.objects.link(cam)
cam.location = (2.6, -4.6, 1.9)
target = Vector((0, 0, 1.05))
cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam

sun_data = bpy.data.lights.new("KeySun", "SUN")
sun_data.energy = 3.0
sun_data.color = (1.0, 0.92, 0.80)
sun = bpy.data.objects.new("KeySun", sun_data)
scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(-35))

pt_data = bpy.data.lights.new("RimPoint", "POINT")
pt_data.energy = 60.0
pt_data.color = (0.45, 0.65, 1.0)
pt = bpy.data.objects.new("RimPoint", pt_data)
scene.collection.objects.link(pt)
pt.location = (-2.2, 1.8, 2.4)

# -------------------------------------------------------------- animation
def world_rotate(pb, axis, angle):
    """Set pose-bone basis so the bone rotates by `angle` about a world
    axis (parents already posed): q_basis = M^-1 * q_world * M."""
    bpy.context.view_layer.update()
    m_rot = pb.matrix.to_quaternion()
    q_world = Quaternion(Vector(axis).normalized(), angle)
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = m_rot.inverted() @ q_world @ m_rot

def key_all(frame):
    for pb in arm.pose.bones:
        pb.keyframe_insert("rotation_quaternion", frame=frame)
    arm.pose.bones["root"].keyframe_insert("location", frame=frame)

def reset_pose():
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)

# frame 1: rest
reset_pose()
key_all(1)
# frame 25 (t=1s): salute -- right arm raised+bent, head turned, spine
# bowed, left leg stepped forward, root bobbed up/forward.
reset_pose()
pb = arm.pose.bones
world_rotate(pb["spine"], (1, 0, 0), 0.22)
world_rotate(pb["chest"], (0, 0, 1), 0.18)
world_rotate(pb["head"], (0, 0, 1), -0.55)
world_rotate(pb["upperarm.R"], (0, 1, 0), 1.80)   # raise out/up
world_rotate(pb["forearm.R"], (0, 1, 0), 0.55)    # bend up
world_rotate(pb["upperarm.L"], (1, 0, 0), 0.55)    # swing back
world_rotate(pb["thigh.L"], (1, 0, 0), -0.62)      # step forward
world_rotate(pb["shin.L"], (1, 0, 0), 0.45)
world_rotate(pb["thigh.R"], (1, 0, 0), 0.30)
pb["root"].location = (0, -0.06, 0.05)
key_all(25)
# frame 49 (t=2s): both arms out, head other way, slight crouch.
reset_pose()
world_rotate(pb["spine"], (1, 0, 0), -0.10)
world_rotate(pb["head"], (0, 0, 1), 0.45)
world_rotate(pb["upperarm.R"], (0, 1, 0), 1.15)
world_rotate(pb["upperarm.L"], (0, 1, 0), -1.15)
world_rotate(pb["forearm.L"], (1, 0, 0), -0.5)
world_rotate(pb["thigh.L"], (1, 0, 0), -0.25)
world_rotate(pb["thigh.R"], (1, 0, 0), -0.25)
world_rotate(pb["shin.L"], (1, 0, 0), 0.35)
world_rotate(pb["shin.R"], (1, 0, 0), 0.35)
pb["root"].location = (0, 0, -0.07)
key_all(49)
if arm.animation_data and arm.animation_data.action:
    arm.animation_data.action.name = "Wave30Salute"

# ------------------------------------------------------------ source truth
def evaluated_verts(frame):
    scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    mesh = ev.to_mesh()
    verts = [tuple(ev.matrix_world @ v.co) for v in mesh.vertices]
    tris = sum(len(p.vertices) - 2 for p in mesh.polygons)
    ev.to_mesh_clear()
    return verts, tris

truth = {
    "blender_version": bpy.app.version_string,
    "blender_build": bpy.app.build_commit_timestamp,
    "licence": "CC0-1.0 (authored in Blender for EmberEngine wave30 "
               "A17-1 proof; source .blend shipped beside the .glb)",
    "fps": FPS,
    "frames": FRAMES,
    "times_s": [(f - 1) / FPS for f in FRAMES],
    "action": "Wave30Salute",
    "bones": {n: {"head": list(h), "tail": list(t), "parent": p}
              for n, (h, t, p) in BONES.items()},
    "camera": {
        "name": cam.name,
        "location": list(cam.location),
        "rotation_quaternion": list(cam.rotation_euler.to_quaternion()),
        "forward": list(cam.matrix_world.to_quaternion()
                        @ Vector((0, 0, -1))),
        "lens_mm": cam_data.lens,
        "sensor_width_mm": cam_data.sensor_width,
        "sensor_height_mm": cam_data.sensor_height,
        "sensor_fit": cam_data.sensor_fit,
        "angle_y_rad": cam_data.angle_y,
        "angle_x_rad": cam_data.angle_x,
        "clip_start": cam_data.clip_start,
        "clip_end": cam_data.clip_end,
    },
    "lights": [
        {"name": "KeySun", "type": "SUN", "energy": sun_data.energy,
         "color": list(sun_data.color)},
        {"name": "RimPoint", "type": "POINT", "energy": pt_data.energy,
         "color": list(pt_data.color), "location": list(pt.location)},
    ],
    "materials": {},
    "texture": {"name": img.name, "size": list(img.size),
                "source_png": os.path.basename(TEX_SRC)},
    "evaluated": {},
}
for name, mat in MATS.items():
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    truth["materials"][name] = {
        "base_color": list(bsdf.inputs["Base Color"].default_value),
        "metallic": bsdf.inputs["Metallic"].default_value,
        "roughness": bsdf.inputs["Roughness"].default_value,
        "emission_color": list(
            bsdf.inputs["Emission Color"].default_value),
        "emission_strength": bsdf.inputs["Emission Strength"].default_value,
        "double_sided": not mat.use_backface_culling,
        "has_texture": name == "ArmourSteel",
    }
for frame in FRAMES:
    verts, tris = evaluated_verts(frame)
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    truth["evaluated"][str(frame)] = {
        "time_s": (frame - 1) / FPS,
        "vertex_count": len(verts),
        "triangle_count": tris,
        "vertices": [[round(c, 6) for c in v] for v in verts],
        "bone_heads": {pb.name: [round(c, 6) for c in pb.head]
                       for pb in arm.pose.bones},
    }
    print(f"frame {frame}: {len(verts)} verts, {tris} tris, "
          f"hand.R head {tuple(round(c,3) for c in arm.pose.bones['hand.R'].head)}")

# ----------------------------------------------------------------- export
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=True)
kwargs = dict(
    filepath=GLB, export_format="GLB", export_cameras=True,
    export_lights=True, export_animations=True, export_skins=True,
    export_apply=False, export_yup=True, export_materials="EXPORT",
    export_animation_mode="ACTIONS", export_anim_slide_to_zero=True,
    export_optimize_animation_size=False, export_bake_animation=False,
)
try:
    bpy.ops.export_scene.gltf(export_image_format="PNG", **kwargs)
    truth["export_image_format"] = "PNG"
except TypeError:
    bpy.ops.export_scene.gltf(export_image_format="AUTO", **kwargs)
    truth["export_image_format"] = "AUTO"
truth["export_kwargs"] = {k: str(v) for k, v in kwargs.items()}
with open(TRUTH, "w") as fh:
    json.dump(truth, fh, indent=1)
print("WAVE30_A17_1_EXPORTED", GLB, os.path.getsize(GLB),
      BLEND, os.path.getsize(BLEND), TRUTH, os.path.getsize(TRUTH))
