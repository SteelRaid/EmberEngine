# Wave38 formats proof

assimp: /usr/bin/assimp
registry: {'native_import': 39, 'native_export': 38, 'ok': True}

| leg | v | f | mats | fm | img bytes | joints | anims | pose moves |
|---|---|---|---|---|---|---|---|---|
| native_glb | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| assimp_info_glb | assimp rc=0 | Meshes:             2; Animations:         1; Textures (embed.):  2; Materials:          2; Bones:              4; Meshes:  (name) [vertices / bones / faces | primitive_types] |
| native_gltf | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| native_fbx | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| assimp_info_fbx | assimp rc=0 | Meshes:             2; Animations:         1; Textures (embed.):  2; Materials:          2; Bones:              4; Meshes:  (name) [vertices / bones / faces | primitive_types] |
| native_obj | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | [] | 0 | False |
| assimp_info_obj | assimp rc=0 | Meshes:             2; Animations:         0; Textures (embed.):  0; Materials:          2; Bones:              0; Meshes:  (name) [vertices / bones / faces | primitive_types] |
| native_usda | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| native_usdz | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| native_dae | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| assimp_info_dae | assimp rc=0 | Meshes:             2; Animations:         1; Textures (embed.):  0; Materials:          2; Bones:              3; Meshes:  (name) [vertices / bones / faces | primitive_types] |
| glb_to_dae | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| glb_to_usda | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| glb_to_usdz | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| glb_to_fbx | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| glb_to_obj | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | [] | 0 | False |
| assimp_collada_import | 8 | 4 | 2 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 0 | False |
| assimp_fbxa_import | 8 | 4 | 3 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |
| assimp_obj_import | 8 | 4 | 2 | [0, 0, 1, 1] | 0 | [] | 0 | False |
| assimp_gltf2_import | 8 | 4 | 3 | [0, 0, 1, 1] | 2 | ['root', 'tip'] | 1 | True |

## Corrupt files

- empty.usda: ValueError: empty USDA layer in /tmp/w38proof_604y_rw7/empty.usda (0 bytes, no prims)
- trunc.glb: ValueError: truncated GLB /tmp/w38proof_604y_rw7/trunc.glb: b'JSON' chunk claims 3548 bytes, only 2240 remain
- oob.obj: ValueError: vertex index 99 out of range in OBJ /tmp/w38proof_604y_rw7/oob.obj (3 vertexs defined so far)
- trunc.usda: ValueError: truncated/corrupt USDA in /tmp/w38proof_604y_rw7/trunc.usda: unbalanced {} (1 vs 0)
- garbage.dae: ValueError: corrupt DAE XML in /tmp/w38proof_604y_rw7/garbage.dae: unclosed token: line 1, column 9
- garbage.usdz: ValueError: corrupt USDZ (not a zip package) in /tmp/w38proof_604y_rw7/garbage.usdz: File is not a zip file
