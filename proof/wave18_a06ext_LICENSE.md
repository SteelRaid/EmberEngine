# Wave18 A06 external asset — licence record

Truly external asset (not procedural, not generated locally, not copied
from another Ashen proof): a downloaded 3D model with its PBR maps.

- Asset: Barrel 03, 1K glTF set (`barrel_03`)
- Source: Poly Haven — https://polyhaven.com/a/barrel_03
- Author: Serhii Khromov (all)
- Licence: CC0 1.0 (public domain dedication). Poly Haven states every
  asset in its library is CC0: use for anything, commercial included,
  no attribution required, redistribution allowed.
  Licence page: https://polyhaven.com/license
  CC0 text: https://creativecommons.org/publicdomain/zero/1.0/
- Downloaded: 2026-12-28 ~04:11 IST, direct from dl.polyhaven.org.
  File list/URLs/MD5 from the official API:
  https://api.polyhaven.com/files/barrel_03
  Metadata: https://api.polyhaven.com/info/barrel_03
  (polycount 1473, dimensions 633.94 x 638.60 x 930.47 mm,
  files_hash c57f576af2df8ce2cfefe1190365213b5cb4f1ea)
- Bytes unmodified; original filenames kept under
  `proof/wave18_a06ext_assets/` (glTF references them relatively).

| File | Bytes | MD5 (API manifest, matched) | SHA-256 (local) |
|---|---:|---|---|
| barrel_03_1k.gltf | 2638 | 204eec2159a38a1dc4b826ef255f9468 | 80e2faf48b7423bb522b573e459d99c5656a16763285ec8268e957fc7d41f9b8 |
| barrel_03.bin | 44872 | 6993587e3ef8e0603334e615ab292288 | 10f3202e9ac9acf8dd896f1562c64db58311ffef89efb402d8433e03ad486427 |
| textures/barrel_03_diff_1k.jpg | 149997 | 6e77dc1af60c48787fd80dbbcf125040 | 62feb27dfa9a0daf3f323fdc1ddc2d8e4a5996cf2c72fe50197b55c2b9cba7f3 |
| textures/barrel_03_nor_gl_1k.jpg | 126707 | fd181365eb7397d55773987d145f0420 | ade97c52985047858a4f38226a9b8a888e3a766ba0434700b4618fb25424c4b6 |
| textures/barrel_03_arm_1k.jpg | 249922 | 3520338e30b4d257745db34848098688 | 2cec2338b36d7322bef55e6a1d0884b223c5ed383cf986a58bfa461478c64c7e |

Download URLs (verbatim from the API manifest):
- https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/barrel_03/barrel_03_1k.gltf
- https://dl.polyhaven.org/file/ph-assets/Models/gltf/4k/barrel_03/barrel_03.bin
- https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/barrel_03/barrel_03_diff_1k.jpg
- https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/barrel_03/barrel_03_nor_gl_1k.jpg
- https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/barrel_03/barrel_03_arm_1k.jpg

Attribution above is courtesy only; CC0 does not require it. The CC0
grant covers the asset itself, not Poly Haven logos/site content
(none used here). Ground/plinths/sky in the proof render are local
Ashen; every barrel instance is this external mesh + maps.

Used by: `contrib/ashen_easy/wave18_a06ext.py` (verify/place/build),
`contrib/ashen_easy/proof_wave18_a06ext.py` (720p hero + flat and
untextured ablations) and
`contrib/ashen_easy/tests/test_wave18_a06ext.py`. No network is needed
to re-run: the asset is on disk next to this record, and
`verify_asset()` asserts every hash above before any render.
