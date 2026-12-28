# Wave18 A16 external EXR — licence record

Truly external asset (not procedural, not generated locally, not copied
from another Ashen proof):

- File: `wave18_a16ext_venice_sunset_2k.exr`
  (original filename `venice_sunset_2k.exr`, renamed with the
  `wave18_a16ext_` proof prefix; bytes unchanged)
- Asset: Venice Sunset HDRI, 2K OpenEXR, 2048x1024, float32
  B/G/R channels, PIZ compression (OpenEXR compression type 4)
- Source: Poly Haven
- Author: Greg Zaal (per Poly Haven API asset record for
  `venice_sunset`, authors {"Greg Zaal": "All"})
- Download URL (direct, fetched 2026-12-28 ~04:10 IST):
  https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/venice_sunset_2k.exr
- Licence: CC0 1.0 (public domain dedication). Poly Haven states every
  asset in its library is CC0: use for anything, commercial included,
  no attribution required, redistribution allowed.
  Licence page: https://polyhaven.com/license
- Size: 4764846 bytes
- SHA-256: 14c6480f538134595dc390530bfb8e5467df17ceaaea190b1bce135b1f5c32b9
- SHA-1: 06d352963f9e446cb517b38f5f82f36be2aace9a
  (matches the `x-bz-content-sha1` header served with the download)

Attribution above is courtesy only; CC0 does not require it. The CC0
grant covers the asset itself, not Poly Haven logos/site content
(none used here).

Used by: `contrib/ashen_easy/proof_wave18_a16ext.py` (PIZ load via
`ashen_easy.passes.read_exr`, AgX + compositor grade, hero/contact
PNGs, JSON) and `contrib/ashen_easy/tests/test_wave18_a16ext.py`
(hash, licence record, PIZ header, real HDR range). No network is
needed to re-run either: the asset is on disk next to this record.
