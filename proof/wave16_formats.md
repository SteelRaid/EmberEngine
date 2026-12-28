# Wave16 formats — glTF/USD/OBJ fidelity

Hero: 430 verts, 796 faces, 4 materials. Environment: pxr=False, trimesh=False, assimp=False, pyassimp=False, blender_binary=None, usdcat_binary=None.

| format | bytes | v/f | pos err | colour err | area err | face-mat agree |
|---|---|---|---|---|---|---|
| gltf | 43870 | 430/796 | 4.77e-08 | 2.86e-08 | 4.23e-07 | 1.000 |
| glb | 32868 | 430/796 | 4.77e-08 | 2.86e-08 | 4.23e-07 | 1.000 |
| obj | 78731 | 430/796 | 4.94e-10 | 4.07e-10 | 2.37e-09 | 1.000 |
| usda | 76037 | 430/796 | 4.94e-10 | 4.07e-10 | 2.37e-09 | 1.000 |
| usdz | 76185 | 430/796 | 4.94e-10 | 4.07e-10 | 2.37e-09 | 1.000 |
| chain_gltf_obj_usda | - | 430/796 | 5e-08 | nan | 4.46e-07 | 1.000 |

Limits:
- No Blender/pxr/trimesh/assimp here: nothing was exported or validated by them; writers checked against the glTF 2.0 / USD / USDZ / OBJ-MTL specs and hand-authored exporter-layout fixtures.
- OBJ vertex colours are RGB-only (alpha not carried); USD material names are identifier-normalised (spaces -> _); glTF groups faces per material primitive (face order changes, assignment kept).
- .blend/USDC refuse (FormatUnavailable), never faked; FBX untouched this wave.
- Emissive strength (2.5) and alphaCutoff (0.33) are glTF-only here: OBJ/MTL and UsdPreviewSurface have no standard field, so those panels render the window darker (measured in roundtrips rows).

Refusals:
- x.blend: FormatUnavailable: Blender import needs an external library (trimesh + blender); install: install Blender and export glTF/OBJ, or pip install trimesh with blender on PATH.
- x.usdc: FormatUnavailable: USD binary (USDC) import needs an external library (pxr (usd-core)); install: pip install usd-core.
