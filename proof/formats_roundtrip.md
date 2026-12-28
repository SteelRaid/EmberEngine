# Ashen formats roundtrip report (wave 4)

Source: `proof_rocket` — 306 vertices, 556 faces. Exported to each native format, re-imported, rendered (contact sheet), re-exported and re-imported again for stability.

| format | status | bytes | verts | faces | normals | uvs | bounds err | 2nd RT stable |
|---|---|---|---|---|---|---|---|---|
| gltf | native | 23254 | 306 | 556 | 306 | 306 | 4.77e-08 | True |
| glb | native | 17436 | 306 | 556 | 306 | 306 | 4.77e-08 | True |
| obj | native | 49203 | 306 | 556 | 306 | 306 | 3.46e-10 | True |
| stl | native | 27884 | 1668 | 556 | 0 | 0 | 4.77e-08 | True |
| ply | native | 34772 | 306 | 556 | 306 | 306 | 3.46e-10 | True |
| dae | native-basic | 47162 | 306 | 556 | 306 | 306 | 3.46e-10 | True |
| 3ds | native-basic | 8173 | 306 | 556 | 0 | 0 | 4.77e-08 | True |
| x3d | native-basic | 35294 | 306 | 556 | 306 | 306 | 3.46e-10 | True |
| usda | native-basic | 41217 | 306 | 556 | 306 | 306 | 3.46e-10 | True |
| usdz | native-basic | 41349 | 306 | 556 | 306 | 306 | 3.46e-10 | True |
| off | native | 27945 | 306 | 556 | 306 | 0 | 3.46e-10 | True |
| fbx | native-basic | 41522 | 306 | 556 | 306 | 306 | 0.00e+00 | True |
| abc | native-basic | 20829 | 306 | 556 | 306 | 306 | 4.77e-08 | True |
| bvh | native-basic | 1669 | 16 joints | 0 (skeleton) | – | – | – | motion match: True |

External (not native, honest hint): usdc=FormatUnavailable, blend=FormatUnavailable

Limits: STL/3DS geometry-only; OFF normals-only; BVH skeleton-only. Contact sheet: `formats_contact_sheet.png`.
