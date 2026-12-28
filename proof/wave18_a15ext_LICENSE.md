# Wave18 A15 external texture/model — licence record

Truly external assets (not procedural, not generated locally, not
copied from another Ashen proof), downloaded 2026-12-28 ~04:11 IST
from Poly Haven (`dl.polyhaven.org`), all CC0 1.0.

Licence: CC0 1.0 (public domain dedication). Poly Haven states every
asset in its library is CC0: use for anything, commercial included,
no attribution required, redistribution allowed.
Licence page: https://polyhaven.com/license
Attribution below is courtesy only; CC0 does not require it. The CC0
grant covers the assets themselves, not Poly Haven logos/site
content (none used here).

## 1. External model: Ceramic Vase 01 (glTF 1K bundle)

- Asset page slug: `ceramic_vase_01`, author James Ray Cock (All).
- Files (renamed with the `wave18_a15ext_` proof prefix):
  - `wave18_a15ext_ceramic_vase_01_1k.gltf` — 2735 bytes on disk
    (2706 bytes upstream; URI rewrite below lengthened it).
    Upstream: https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/ceramic_vase_01/ceramic_vase_01_1k.gltf
    Upstream MD5 (Poly Haven API) `8f11b5472424578c2c505dee271a0868`,
    upstream SHA-256 `4e2c69eb5bbccf86e9fbf92af438464669d804c1f0eae041ee28651a5b57d91e`.
    ON-DISK COPY DIFFERS ONLY IN 4 URI STRINGS (rewritten from
    `textures/ceramic_vase_01_*.jpg` / `ceramic_vase_01.bin` to the
    prefixed flat filenames beside it, so the bundle loads from this
    directory); no geometry/material data changed.
    On-disk SHA-256 `c744a4c37c9a73e1dbf69d5c70e768995369861d24fb70e7160c60ad4a64c0e5`.
  - `wave18_a15ext_ceramic_vase_01.bin` — 272656 bytes (matches the
    glTF `buffers[0].byteLength`), bytes unchanged.
    Upstream: https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/ceramic_vase_01/ceramic_vase_01.bin
    SHA-256 `56ffadcafff3f56538d04b0b43c06c9704baeec2ac3ec286ef01c313c82906f0`,
    MD5 `73f8a0f911f2d377e3b925b0ae9c7d4c` (bin is referenced by the
    glTF, not listed separately in the Poly Haven files API).
  - `wave18_a15ext_ceramic_vase_01_diff_1k.jpg` — 32351 bytes, 1024x1024.
    Upstream: https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/ceramic_vase_01/ceramic_vase_01_diff_1k.jpg
    MD5 `52337c4fedc46490476d46a8950e1d6b` (matches Poly Haven API),
    SHA-256 `5f7d22178b74a59fe92aa0ccc958b897e2fb80df514eb28b97000097c0e71beb`.
  - `wave18_a15ext_ceramic_vase_01_nor_gl_1k.jpg` — 36504 bytes, 1024x1024.
    Upstream: https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/ceramic_vase_01/ceramic_vase_01_nor_gl_1k.jpg
    MD5 `46081f52a4e9bb58d706477318627a22` (matches API),
    SHA-256 `c35b59d15e0f08db44b0bc8a5870bc65ae781819e5abf0447996d0faf05b7722`.
  - `wave18_a15ext_ceramic_vase_01_rough_1k.jpg` — 54396 bytes, 1024x1024.
    Upstream: https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/ceramic_vase_01/ceramic_vase_01_rough_1k.jpg
    MD5 `468e6fcbcf12bff685d225d9e3f803d4` (matches API),
    SHA-256 `2f6e631a389ef2c751e089ae033a5b8dc4d4c370afee3f0b4868cc3b8da49f6b`.
  - `wave18_a15ext_ceramic_vase_01_arm_1k.jpg` — 74240 bytes, 1024x1024,
    the packed AO/Rough/Metal map the glTF itself references; kept so
    the bundle is complete, NOT sampled by the proof (the separate
    Rough map above is sampled instead; ceramic metallic = 0).
    Upstream: https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/ceramic_vase_01/ceramic_vase_01_arm_1k.jpg
    MD5 `14e56f6d0f810525ddcf9305fa09f495` (matches API),
    SHA-256 `121469880a7900513717685e9035dfc1b04613f85c778ab4e9dba98c1675d660`.

## 2. External texture: Brick Floor (Diffuse 1K)

- Asset page slug: `brick_floor`, author Rob Tuytel (All).
- `wave18_a15ext_brick_floor_diff_1k.jpg` — 469580 bytes, 1024x1024,
  bytes unchanged, sampled as the floor albedo in the proof.
  Upstream: https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/brick_floor/brick_floor_diff_1k.jpg
  MD5 `78fc2f035f3bd16aef594e2c8e632040` (matches Poly Haven API),
  SHA-256 `9c783b294d5a3127d7c5f5e52df67bbd418aebc90ec05696da5aac2bba834058`.

Used by: `contrib/ashen_easy/proof_wave18_a15ext.py` (720p hero
pathtrace, texture-off and model-removed ablations) and
`contrib/ashen_easy/tests/test_wave18_a15ext.py` (hashes, licence
record, glTF load counts/UVs, texture load). No network is needed to
re-run either: the assets are on disk next to this record.
