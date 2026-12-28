# Wave20 A10 external rigged glTF — licence record

Truly external rigged/animated hero (not procedural, not generated
locally, not copied from another Ashen proof): a downloaded CC0
character with its skeleton, skinning, animations and texture.

- Asset: Knight, from KayKit — Character Pack: Adventurers (1.0)
  (`Characters/gltf/Knight.glb`)
- Author: Kay Lousberg (KayKit, www.kaylousberg.com)
- Licence: CC0 1.0 (Creative Commons Zero, public domain dedication).
  The upstream `LICENSE.txt` in the same repo states verbatim:
  "License: (Creative Commons Zero, CC0)
  http://creativecommons.org/publicdomain/zero/1.0/ — This content is
  free to use in personal, educational and commercial projects."
  Credit is explicitly not mandatory; the credit above is courtesy.
  CC0 text: https://creativecommons.org/publicdomain/zero/1.0/
- Source repo:
  https://github.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0
- Pinned commit: `672074b73ba276876a19e8816ecdc5241817ab47`
  (2023-09-16, repo HEAD at download time; GitHub API checked
  2026-12-28). The repo README also states "Licensed under CC0 1.0
  Universal" and "fully rigged and animated … 75 animations"
  (the GLB itself carries 76 clips, counted in the proof).
- Downloaded: 2026-12-28 ~05:45 IST, direct from
  raw.githubusercontent.com at the pinned commit. Bytes unmodified;
  original filenames kept under `proof/wave20_a10_assets/`.

| File | Bytes | SHA-256 (local, asserted by `verify_asset()`) |
|---|---:|---|
| Knight.glb | 3,659,532 | `60428e3abc09ba83e595d256e3af8c5c976b46cdae599f0802fc82b4a3445168` |
| LICENSE.txt | 891 | `ae322141814056dda0deea7540d74c41d87aee1da319977cd1bd84ee5a923629` |

Download URLs (pinned commit):

- https://raw.githubusercontent.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0/672074b73ba276876a19e8816ecdc5241817ab47/addons/kaykit_character_pack_adventures/Characters/gltf/Knight.glb
- https://raw.githubusercontent.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0/672074b73ba276876a19e8816ecdc5241817ab47/LICENSE.txt

What is in the file (measured by `verify_asset()`, not the README):
57 nodes, 15 meshes, 1 skin / 41 joints, 6 skinned body meshes
(arms/body/head/legs), 9 rigid accessory meshes of which 4 are used
(1H_Sword, Badge_Shield, Knight_Helmet, Knight_Cape) and 5 spare
variants hidden (1H_Sword_Offhand, Rectangle/Round/Spike shields,
2H_Sword), 1 embedded 1024×1024 gradient-atlas texture, 76 animation
clips, generator "Khronos glTF Blender I/O v1.7.33". Hero as rendered:
4,920 vertices / 5,274 triangles.

Candidates checked and rejected before choosing this asset:

- Khronos glTF Sample Assets "Fox": mesh CC0, but rigging/animation
  and glTF conversion are CC BY 4.0 (per-model README legal section)
  — not a CC0 rigged asset, so not used.
- three.js examples "RobotExpressive" (Tomás Laulhé / Quaternius,
  README states CC0 1.0; Don McCurdy morph-target modifications):
  licence clean, but only the two hands are skinned — the body is
  rigid meshes parented to bones. Rejected for a skinning proof;
  the Knight's body is genuinely skinned.

The CC0 grant covers the asset itself, not KayKit logos/site content
(none used). Ground/plinth/sky in the proof render are local Ashen;
every hero vertex, joint, clip and texel is this external file.
Travel during walk/run/jump is added by the take (clips are
in-place); that is stated in the module, not attributed to the file.

Used by: `contrib/ashen_easy/wave20_a10_hero_motion.py`
(verify/pose/skin/build), `contrib/ashen_easy/proof_wave20_a10_hero.py`
(720p hero + contact + motion MP4 + ablations) and
`contrib/ashen_easy/tests/test_wave20_a10_hero_motion.py`. No network
is needed to re-run: the asset is on disk next to this record, and
`verify_asset()` asserts every hash above before any render.
