# Wave17 external asset — licence record

Truly external asset (not procedural, not generated locally, not copied
from another Ashen proof):

- File: `wave17_external_studio_small_09_1k.hdr`
  (original filename `studio_small_09_1k.hdr`, renamed with the
  `wave17_external_` proof prefix; bytes unchanged)
- Asset: Studio Small 09 HDRI, 1K Radiance `.hdr`, 1024x512
- Source: Poly Haven
- Author: Sergej Majboroda
- Download URL (direct, fetched 2026-12-28 ~03:30 IST):
  https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr
- Licence: CC0 1.0 (public domain dedication). Poly Haven states every
  asset in its library is CC0: use for anything, commercial included,
  no attribution required, redistribution allowed.
  Licence page: https://polyhaven.com/license
- Size: 1615248 bytes
- SHA-256: e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45
- Header: `#?RADIANCE`, `FORMAT=32-bit_rle_rgbe`, `-Y 512 +X 1024`

Attribution above is courtesy only; CC0 does not require it. The CC0
grant covers the asset itself, not Poly Haven logos/site content
(none used here).

Used by: `contrib/ashen_easy/proof_wave17_external.py` (720p hero,
IBL on/off, HDRI-only, 180-degree rotation variant) and
`contrib/ashen_easy/tests/test_wave17_external.py` (hash, header,
licence record, real HDR range, bake). No network is needed to re-run
either: the asset is on disk next to this record.
