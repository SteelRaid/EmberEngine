# Wave37 formats — GLB/OBJ/FBX external-style round-trip

Registry: 39 native import / 38 native export (unchanged).
External tool: assimp 5.3 CLI. Sources: hand-built spec GLB
(interleaved attrs, normalized COLOR_0, embedded PNG,
2-joint skin, rotation/translation/STEP animation),
Blender-style OBJ+MTL+PNG, assimp conversions of both.

## Before (measured) -> after

- GLB->GLB embedded texture: assimp Textures(embed.) 0 -> 1,
  image bytes exact on native reimport.
- GLB->OBJ: `map_Kd checker` with no file -> checker.png
  written beside OBJ, map_Kd checker.png.
- GLB/OBJ->FBX: no Texture object -> Texture+Video with
  embedded Content; assimp Textures(embed.)=1 (Cropping
  must be 4 values or assimp drops the texture).
- assimp FBX import: texture `*0` bytes lost -> checker.png
  + exact PNG bytes; alpha 0.0 -> 1.0/0.5 (Opacity);
  metallic 1.0 -> 0.0 (Reflectivity); roughness 0.069 ->
  0.35 (Shininess>100 = assimp x1000 scale); anim times
  0/500/1000s -> 0/0.5/1s (assimp KeyTime 1000x stack).
- Ember FBX in assimp: alpha/roughness 1.0/1.0 -> 0.5/0.35
  (Opacity + ShininessExponent props written).
- CUBICSPLINE midpoint: identity (in-tangent sampled) ->
  correct Hermite 90-degree quat.

## Checks

- PASS glb_embedded_texture_kept
- PASS glb_to_fbx_embedded_texture_in_assimp
- PASS glb_to_obj_texture_file
- PASS assimp_fbx_embedded_texture_extracted
- PASS assimp_fbx_anim_times_seconds
- PASS obj_texture_to_glb_fbx_embedded
- PASS registry_39_38

## Limits

- assimp interop only: Blender/Autodesk FBX SDK not installed, their import unverified this wave.
- OBJ carries no skin/animation/vertex-colour alpha (format limit).
- FBX ASCII carries texture filename only, no embedded Content; FBX STEP/CUBICSPLINE tangents not encoded (key values only).
- FBX metallic has no assimp mapping (Reflectivity written/read natively; assimp glTF metallic stays 0).
- FBX Shininess scale is ambiguous across writers: <=100 read as Blender x100, >100 as assimp x1000.
- .blend/USDC native geometry unchanged: probe only, external Blender/pxr (wave34).
