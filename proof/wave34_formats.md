# Wave34 formats — FBX skin/animation vs assimp 5.3

Registry: 39 native import / 38 native export.

Before (wave33): assimp Bones=0 Animations=0. After: Bones=4 Animations=1 (binary and ASCII).

## Fixes

- fbx_io writer: joint hierarchy from joint_nodes.parent (was flattened to root)
- fbx_io writer: NodeAttribute LimbNode TypeFlags=Skeleton per joint
- fbx_io writer: cluster Transform (inverse bind) + TransformLink (bind world), SkinningType, UserData
- fbx_io writer: Pose BindPose (mesh + joints)
- fbx_io writer: AnimationStack LocalStart/LocalStop/ReferenceStart/ReferenceStop, layer Weight, Takes, Definitions ObjectType counts, GlobalSettings timespan
- fbx_io writer: animation channels targeted at joint models (was mesh model), rotation quat->euler degrees, curve KeyAttrFlags/KeyAttrDataFloat/KeyAttrRefCount
- fbx_io reader: joint hierarchy/TRS, inverse bind matrices, target_joint, stack names, euler->quat
- blend_usdc_probe: native .blend container/SDNA/ID + modern zstd header probe, USDC bootstrap/TOC probe with exact blockers (geometry still external)

## Checks

- PASS registry_39_38
- PASS assimp_bones_gt0_binary_ascii
- PASS assimp_animations_1_channels_2
- PASS assimp_glb_keeps_skin_channels
- PASS native_hierarchy_ibm_quat
- PASS blend_probe_modern_zstd_blocker
- PASS usdc_probe_toc_blocker
- PASS formats_self_test_ok

## Limits

- assimp interop only: Autodesk FBX SDK not installed, its import is still unverified.
- .blend geometry: native probe only (classic BHead/SDNA/ID inventory; modern Blender 5.x zstd header recognised) -- geometry needs Blender bpy (assimp pre-2.8 DNA only, rejects modern compressed files, measured).
- .usdc geometry: native bootstrap/TOC probe only -- spec decoding needs pxr/Blender; export USDA/USDZ natively.
- FBX writer: single skin, Lcl T/R/S channels only; blend shapes/constraints/NURBS not written.
