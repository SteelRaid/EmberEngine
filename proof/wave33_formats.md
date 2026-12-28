# Wave33 formats — FBX interoperability vs assimp 5.3

Registry: 39 native import / 38 native export.

## Before (measured)

- ember_binary_fbx_in_assimp: REJECTED: FBX-DOM failed to parse ID, expected L(ong) (IDs written int32 'I')
- ember_ascii_fbx_in_assimp: loaded but Meshes=0 Materials=0 Vertices=0 (LayerElement* nodes had no index property)
- vertex_colours: not written to FBX at all

## Fixes

- fbx_io: object/connection IDs + KeyTime as int64 'L'/'l' (_Long)
- fbx_io: LayerElementNormal/UV/Color/Material index property 0
- fbx_io: LayerElementColor writer + formats _save_fbx passes Model.colors
- fbx_io: GlobalSettings Properties70 axes/unit

## Checks

- PASS glb_obj_fbx_native_5v_4f
- PASS assimp_reads_ember_binary_fbx
- PASS assimp_reads_ember_ascii_fbx
- PASS ember_fbx_assimp_glb_ember_exact
- PASS ember_reads_assimp_binary_and_ascii_fbx
- PASS skin_anim_native_roundtrip

## Limits

- assimp interop only: Autodesk FBX SDK and Blender not installed here, so their import is still unverified.
- Skin/animation FBX: native roundtrip exact, but assimp reports Bones=0 Animations=0 for our file (geometry/materials import fine) -- cluster/bind-pose/take structure still below assimp's bar.
- .blend native and USDC native remain gaps (external assimp/pxr routes only); not touched this wave.
- OBJ vertex colours are RGB-only (alpha lost) -- format limit.
