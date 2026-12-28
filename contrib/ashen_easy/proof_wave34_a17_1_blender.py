"""Wave34 A17-1: export the wave30 Blender asset to FBX + USDA + USDC.

Run inside Blender (not plain Python):
  blender -b proof/wave30_a17_1_source.blend \\
      --python proof_wave34_a17_1_blender.py
Writes proof/wave34_a17_1_asset.{fbx,usda,usdc} plus texture
sidecars (wave34_a17_1_asset.fbm/, textures/) beside the source
.blend.  Same scene as the wave30 glTF leg: one mesh, 17-bone
armature, Wave30Salute action frames 1-49 @24fps, HeroCamera,
KeySun + RimPoint, 5 Principled materials, 1 texture.
"""
import os

import bpy

HERE = os.path.dirname(os.path.abspath(bpy.data.filepath))
BASE = os.path.join(HERE, "wave34_a17_1_asset")

bpy.ops.export_scene.fbx(
    filepath=BASE + ".fbx", use_selection=False, apply_unit_scale=True,
    apply_scale_options='FBX_SCALE_ALL', bake_space_transform=False,
    object_types={'ARMATURE', 'CAMERA', 'LIGHT', 'MESH', 'EMPTY'},
    use_mesh_modifiers=True, use_mesh_modifiers_render=True,
    mesh_smooth_type='OFF', use_subsurf=False, use_mesh_edges=False,
    use_tspace=False, use_custom_props=False, add_leaf_bones=False,
    primary_bone_axis='Y', secondary_bone_axis='X',
    use_armature_deform_only=False, armature_nodetype='NULL',
    bake_anim=True, bake_anim_use_all_bones=True,
    bake_anim_use_nla_strips=False, bake_anim_use_all_actions=False,
    bake_anim_force_startend_keying=True, bake_anim_step=1.0,
    bake_anim_simplify_factor=0.0, path_mode='COPY',
    embed_textures=False, batch_mode='OFF',
    axis_forward='-Z', axis_up='Y')
print("FBX", BASE + ".fbx", os.path.getsize(BASE + ".fbx"))

USD_KW = dict(
    selected_objects_only=False, export_animation=True,
    export_hair=False, export_uvmaps=True, export_normals=True,
    export_materials=True, export_cameras=True, export_lights=True,
    export_armatures=True, export_shapekeys=True, use_instancing=True,
    evaluation_mode='RENDER', generate_preview_surface=True,
    generate_materialx_network=False, convert_world_material=True,
    export_textures_mode='NEW', overwrite_textures=True,
    relative_paths=True, root_prim_path="/root", xform_op_mode='TRS',
    export_subdivision='BEST_MATCH', convert_orientation=True,
    export_global_up_selection='Y',
    export_global_forward_selection='NEGATIVE_Z',
    convert_scene_units='METERS', meters_per_unit=1.0,
    triangulate_meshes=True)
for ext in ("usda", "usdc"):
    bpy.ops.wm.usd_export(filepath=f"{BASE}.{ext}", **USD_KW)
    print(ext.upper(), f"{BASE}.{ext}", os.path.getsize(f"{BASE}.{ext}"),
          open(f"{BASE}.{ext}", "rb").read(8))
