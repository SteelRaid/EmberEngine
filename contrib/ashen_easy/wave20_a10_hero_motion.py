"""Wave20 A10 -- external rigged glTF (CC0) hero motion.

Truly external hero, downloaded 2026-12-28: KayKit "Knight" from
KayKit-Character-Pack-Adventures-1.0 (Kay Lousberg), CC0 1.0, pinned
commit 672074b73ba276876a19e8816ecdc5241817ab47.  Licence record +
hashes: proof/wave20_a10_LICENSE.md; bytes unmodified under
proof/wave20_a10_assets/ (Knight.glb + upstream LICENSE.txt).

Why this file, measured not assumed:
  * 41-joint rig, 6 skinned body meshes (JOINTS_0/WEIGHTS_0), 4 rigid
    attachments used here (1H_Sword, Badge_Shield, Knight_Helmet,
    Knight_Cape; the other 5 accessory variants in the file are
    hidden, listed in HIDDEN), 1 embedded 1024px gradient-atlas
    texture, 76 animation clips (Idle/Walking/Running/Jump/attacks/
    Cheer/...), all LINEAR.
  * Rejected candidates, licence/structure checked at primary source:
    Khronos Fox (mesh CC0 but rig/animation CC BY 4.0 -- not CC0) and
    three.js RobotExpressive (CC0, but only the hands are skinned;
    body parts are rigid bone-parented meshes).

Ashen gap this closes: formats.load_model() decodes this file's skins
+ animations into Model.skins/animations, but nothing posed it, and
its merged Model drops JOINTS/WEIGHTS entirely here (has_skinning
False: only 6 of 15 meshes are skinned, so the per-vertex arrays do
not cover the merged vertex list -- measured in verify_asset()).
So this module evaluates the glTF scene properly: clip sampling
(LINEAR slerp/lerp, STEP, CUBICSPLINE), crossfade blending between
clips, node world matrices, linear-blend skinning with inverse bind
matrices, rigid attachments through their joint parents, and the
embedded texture -- then hands posed triangles to pbr_raster.

    from ashen_easy.wave20_a10_hero_motion import Hero, verify_asset
    verify_asset()                 # hashes + counts + clip inventory
    hero = Hero()
    posed = hero.evaluate(3.2)     # one frame of the composed take
    scene, camera = hero.build_scene(3.2)

Take (6.90 s, crossfades 0.22 s): Idle -> Walking_A -> Running_A ->
Jump_Full_Short -> 1H_Melee_Attack_Chop -> Cheer.  Clips are
in-place; travel along +X during walk/run/jump is added here and
stated (speeds in TAKE), it is not root motion from the file.
Local only; heavy work before the 07:15 IST freeze.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ASSET_DIR = HERE / "proof" / "wave20_a10_assets"
COMMIT = "672074b73ba276876a19e8816ecdc5241817ab47"
ASSET = {
    "asset": "Knight (KayKit Adventurers Character Pack 1.0)",
    "author": "Kay Lousberg (KayKit)",
    "licence": "CC0 1.0 (public domain, no attribution required)",
    "licence_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "repo": "https://github.com/KayKit-Game-Assets/"
            "KayKit-Character-Pack-Adventures-1.0",
    "commit": COMMIT,
    "downloaded": "2026-12-28 ~05:45 IST",
    "external": True, "procedural": False,
    "licence_record": "proof/wave20_a10_LICENSE.md",
    "files": [
        {"path": "Knight.glb", "bytes": 3659532,
         "url": "https://raw.githubusercontent.com/KayKit-Game-Assets/"
                "KayKit-Character-Pack-Adventures-1.0/" + COMMIT +
                "/addons/kaykit_character_pack_adventures/Characters/"
                "gltf/Knight.glb",
         "sha256": "60428e3abc09ba83e595d256e3af8c5c976b46cdae599f0802"
                   "fc82b4a3445168"},
        {"path": "LICENSE.txt", "bytes": 891,
         "url": "https://raw.githubusercontent.com/KayKit-Game-Assets/"
                "KayKit-Character-Pack-Adventures-1.0/" + COMMIT +
                "/LICENSE.txt",
         "sha256": "ae322141814056dda0deea7540d74c41d87aee1da319977c"
                   "d1bd84ee5a923629"},
    ],
}
# Node names kept for the hero; every other mesh node in the file is a
# spare accessory variant and is hidden (never rendered).
ATTACHMENTS = ("1H_Sword", "Badge_Shield", "Knight_Helmet", "Knight_Cape")
HIDDEN = ("1H_Sword_Offhand", "Rectangle_Shield", "Round_Shield",
          "Spike_Shield", "2H_Sword")
# (clip, seconds played, travel m/s added here, loop?)
TAKE = (
    ("Idle", 0.80, 0.0, True),
    ("Walking_A", 1.067, 1.15, True),
    ("Running_A", 1.60, 2.60, True),
    ("Jump_Full_Short", 1.167, 1.05, False),
    ("1H_Melee_Attack_Chop", 1.067, 0.0, False),
    ("Cheer", 1.20, 0.0, False),
)
CROSSFADE = 0.22
DURATION = sum(s for _, s, _, _ in TAKE)
YAW_DEG = 48.0          # file faces +Z; turn toward +X travel + camera

_COMP = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2),
         5125: ("I", 4), 5126: ("f", 4)}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_asset(asset_dir=ASSET_DIR):
    """Hashes + independent GLB inventory + formats.load_model cross-check.

    Raises AssertionError on any mismatch: no stand-in hero."""
    asset_dir = Path(asset_dir)
    files = {}
    for rec in ASSET["files"]:
        p = asset_dir / rec["path"]
        files[rec["path"]] = {"bytes": p.stat().st_size,
                              "size_ok": p.stat().st_size == rec["bytes"],
                              "sha256_ok": _sha256(p) == rec["sha256"]}
        assert files[rec["path"]]["size_ok"] and \
            files[rec["path"]]["sha256_ok"], (rec["path"], files)
    licence = (asset_dir / "LICENSE.txt").read_text()
    assert "Creative Commons Zero, CC0" in licence
    assert "Kay Lousberg" in licence
    hero = Hero(asset_dir / "Knight.glb")
    clips = {name: round(c["duration"], 4)
             for name, c in sorted(hero.clips.items())}
    # Cross-check through Ashen's own loader (counts must agree; the
    # skinning drop is measured and reported, not hidden).
    try:
        from .formats import load_model
    except ImportError:  # pragma: no cover
        from formats import load_model
    m = load_model(str(asset_dir / "Knight.glb"))
    assert m.metadata["animations"] == len(clips) == 76
    assert len(m.skins) == 1 and len(m.skins[0]["joints"]) == 41
    assert m.metadata["meshes"] == 15 and m.metadata["images"] == 1
    # Every animation channel formats decoded must match this module's
    # independent GLB decode exactly (times + values + target node).
    joint_node = {name: hero.joints[i]
                  for i, name in enumerate(hero.joint_names)}
    channels_checked, worst = 0, 0.0
    for anim in m.animations:
        clip = hero.clips[anim["name"]]
        assert len(anim["channels"]) == len(clip["channels"])
        for fc, hc in zip(anim["channels"], clip["channels"]):
            assert fc["path"] == hc["path"]
            assert joint_node[fc["target_name"]] == hc["node"]
            worst = max(worst, float(np.abs(
                np.array(fc["times"]) - hc["times"]).max()))
            worst = max(worst, float(np.abs(
                np.array(fc["values"]) - hc["values"]).max()))
            channels_checked += 1
    assert worst == 0.0 and channels_checked == 8712
    report = {
        "files": files, "licence_cc0_in_upstream_file": True,
        "generator": hero.doc["asset"].get("generator", ""),
        "nodes": len(hero.doc["nodes"]),
        "meshes_in_file": len(hero.doc["meshes"]),
        "skinned_parts": [p["name"] for p in hero.parts if p["skinned"]],
        "attachments": [p["name"] for p in hero.parts
                        if not p["skinned"]],
        "hidden_accessory_variants": list(HIDDEN),
        "joints": len(hero.joints), "joint_names": hero.joint_names,
        "clips": clips, "clip_count": len(clips),
        "texture_px": list(hero.texture.shape[:2][::-1]),
        "hero_vertices": int(sum(len(p["positions"])
                                 for p in hero.parts)),
        "hero_triangles": int(sum(len(p["indices"])
                                  for p in hero.parts)),
        "formats_crosscheck": {
            "vertices_all_meshes": m.vertex_count,
            "faces_all_meshes": m.face_count,
            "animations": m.metadata["animations"],
            "skins": m.metadata["skins"],
            "has_skinning": m.metadata["has_skinning"],
            "anim_channels_checked": channels_checked,
            "anim_channel_worst_abs_diff": worst,
            "note": "merged Model drops JOINTS/WEIGHTS (only 6/15 "
                    "meshes skinned); this module poses from the GLB",
        },
    }
    assert len(report["skinned_parts"]) == 6
    assert set(report["attachments"]) == set(ATTACHMENTS)
    report["all_ok"] = True
    return report


# ------------------------------------------------------------ GLB decode
class Hero:
    """Posed external knight: evaluate(t) -> posed triangle soup data."""

    def __init__(self, path=None):
        path = Path(path or ASSET_DIR / "Knight.glb")
        raw = path.read_bytes()
        assert raw[:4] == b"glTF", "not a GLB"
        version, length = struct.unpack_from("<II", raw, 4)
        assert version == 2 and length == len(raw)
        jlen, jtype = struct.unpack_from("<I4s", raw, 12)
        assert jtype == b"JSON"
        self.doc = json.loads(raw[20:20 + jlen])
        off = 20 + jlen
        blen, btype = struct.unpack_from("<I4s", raw, off)
        assert btype == b"BIN\x00"
        self.bin = raw[off + 8:off + 8 + blen]
        doc = self.doc
        self.parent = {}
        for i, n in enumerate(doc["nodes"]):
            for c in n.get("children", []):
                self.parent[c] = i
        self.rest = [self._rest_trs(n) for n in doc["nodes"]]
        skin = doc["skins"][0]
        self.joints = list(skin["joints"])
        self.joint_names = [doc["nodes"][j].get("name", str(j))
                            for j in self.joints]
        ibm = self._accessor(skin["inverseBindMatrices"])
        self.ibm = [np.asarray(m, float).reshape(4, 4, order="F")
                    for m in ibm]
        assert len(self.ibm) == len(self.joints) == 41
        self.parts = []
        for i, n in enumerate(doc["nodes"]):
            if "mesh" not in n:
                continue
            name = n.get("name", str(i))
            if name in HIDDEN:
                continue
            prim = doc["meshes"][n["mesh"]]["primitives"]
            assert len(prim) == 1, (name, len(prim))
            p = prim[0]
            part = {"name": name, "node": i, "skinned": "skin" in n,
                    "positions": self._accessor(p["attributes"]["POSITION"]),
                    "normals": self._accessor(p["attributes"]["NORMAL"]),
                    "uvs": self._accessor(p["attributes"]["TEXCOORD_0"]),
                    "indices": self._accessor(p["indices"])
                    .reshape(-1, 3)}
            if part["skinned"]:
                part["joints"] = self._accessor(
                    p["attributes"]["JOINTS_0"]).astype(int)
                part["weights"] = self._accessor(
                    p["attributes"]["WEIGHTS_0"])
                assert np.allclose(part["weights"].sum(1), 1.0, atol=1e-4)
            self.parts.append(part)
        self.clips = {}
        for anim in doc.get("animations", []):
            channels = []
            duration = 0.0
            for ch in anim["channels"]:
                s = anim["samplers"][ch["sampler"]]
                times = self._accessor(s["input"]).reshape(-1)
                values = self._accessor(s["output"])
                duration = max(duration, float(times[-1]) if len(times)
                               else 0.0)
                channels.append({
                    "node": ch["target"]["node"],
                    "path": ch["target"]["path"],
                    "times": times, "values": values,
                    "interpolation": s.get("interpolation", "LINEAR")})
            self.clips[anim["name"]] = {"duration": duration,
                                        "channels": channels}
        self.texture = self._texture()
        self.bind = self._pose_parts(self.rest)

    @staticmethod
    def _rest_trs(node):
        return (np.array(node.get("translation", [0, 0, 0]), float),
                np.array(node.get("rotation", [0, 0, 0, 1]), float),
                np.array(node.get("scale", [1, 1, 1]), float))

    def _accessor(self, index):
        doc = self.doc
        acc = doc["accessors"][index]
        assert "sparse" not in acc
        view = doc["bufferViews"][acc["bufferView"]]
        fmt, size = _COMP[acc["componentType"]]
        n = _NCOMP[acc["type"]]
        stride = view.get("byteStride", size * n)
        base = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        rows = [struct.unpack_from("<" + fmt * n, self.bin,
                                   base + r * stride)
                for r in range(acc["count"])]
        arr = np.array(rows, dtype=np.float64)
        if acc.get("normalized"):
            bits = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}
            arr = np.maximum(arr / bits[acc["componentType"]], -1.0)
        return arr.reshape(acc["count"], n) if n > 1 else arr

    def _texture(self):
        from PIL import Image
        img = self.doc["images"][0]
        view = self.doc["bufferViews"][img["bufferView"]]
        start = view.get("byteOffset", 0)
        raw = self.bin[start:start + view["byteLength"]]
        with Image.open(io.BytesIO(raw)) as im:
            return np.asarray(im.convert("RGB"))

    # -------------------------------------------------------- sampling
    @staticmethod
    def _slerp(a, b, u):
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        dot = float(np.dot(a, b))
        if dot < 0:
            b, dot = -b, -dot
        if dot > 0.9995:
            q = a + u * (b - a)
            return q / np.linalg.norm(q)
        theta = math.acos(min(1.0, dot))
        s = math.sin(theta)
        return (math.sin((1 - u) * theta) * a +
                math.sin(u * theta) * b) / s

    def _sample_channel(self, ch, t):
        times, values = ch["times"], ch["values"]
        if len(times) == 1 or t <= times[0]:
            return values[0] if ch["interpolation"] != "CUBICSPLINE" \
                else values[1]
        if t >= times[-1]:
            return values[-1] if ch["interpolation"] != "CUBICSPLINE" \
                else values[-2]
        k = int(np.searchsorted(times, t) - 1)
        u = (t - times[k]) / (times[k + 1] - times[k])
        interp = ch["interpolation"]
        if interp == "STEP":
            return values[k]
        if interp == "CUBICSPLINE":
            dt = times[k + 1] - times[k]
            p0, m0 = values[3 * k + 1], values[3 * k + 2] * dt
            p1, m1 = values[3 * k + 4], values[3 * k + 3] * dt
            u2, u3 = u * u, u * u * u
            return ((2 * u3 - 3 * u2 + 1) * p0 +
                    (u3 - 2 * u2 + u) * m0 +
                    (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * m1)
        if ch["path"] == "rotation":
            return self._slerp(values[k], values[k + 1], u)
        return values[k] + u * (values[k + 1] - values[k])

    def pose(self, clip_name, t, loop=False):
        """Local TRS per node for one clip at time t (seconds)."""
        clip = self.clips[clip_name]
        dur = clip["duration"]
        if dur > 0:
            t = t % dur if loop else min(max(t, 0.0), dur)
        trs = [(a.copy(), b.copy(), c.copy()) for a, b, c in self.rest]
        slot = {"translation": 0, "rotation": 1, "scale": 2}
        for ch in clip["channels"]:
            if ch["path"] not in slot:
                continue
            node = list(trs[ch["node"]])
            node[slot[ch["path"]]] = np.asarray(
                self._sample_channel(ch, t), float)
            trs[ch["node"]] = tuple(node)
        return trs

    def blend(self, pose_a, pose_b, w):
        """Crossfade two poses: lerp T/S, slerp R."""
        out = []
        for (ta, ra, sa), (tb, rb, sb) in zip(pose_a, pose_b):
            out.append((ta + w * (tb - ta), self._slerp(ra, rb, w),
                        sa + w * (sb - sa)))
        return out

    # ------------------------------------------------------------ posing
    @staticmethod
    def _matrix(trs):
        t, q, s = trs
        x, y, z, w = q / np.linalg.norm(q)
        r = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
             2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
             2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w),
             1 - 2 * (x * x + y * y)]])
        m = np.eye(4)
        m[:3, :3] = r * s
        m[:3, 3] = t
        return m

    def world_matrices(self, trs):
        world = [None] * len(trs)

        def resolve(i):
            if world[i] is None:
                local = self._matrix(trs[i])
                p = self.parent.get(i)
                world[i] = local if p is None else resolve(p) @ local
            return world[i]

        for i in range(len(trs)):
            resolve(i)
        return world

    def _pose_parts(self, trs):
        """Posed merged arrays + per-part ranges + joint world points."""
        world = self.world_matrices(trs)
        skin_mats = [world[j] @ self.ibm[k]
                     for k, j in enumerate(self.joints)]
        pos_all, nor_all, uv_all, idx_all, ranges = [], [], [], [], {}
        base = 0
        for part in self.parts:
            pos, nor = part["positions"], part["normals"]
            if part["skinned"]:
                mats = np.stack([skin_mats[j] for j in
                                 range(len(skin_mats))])
                jidx, wts = part["joints"], part["weights"]
                posed = np.zeros_like(pos)
                posed_n = np.zeros_like(nor)
                for k in range(4):
                    m = mats[jidx[:, k]]
                    posed += wts[:, k:k + 1] * (
                        np.einsum("nij,nj->ni", m[:, :3, :3], pos)
                        + m[:, :3, 3])
                    posed_n += wts[:, k:k + 1] * np.einsum(
                        "nij,nj->ni", m[:, :3, :3], nor)
            else:
                m = world[part["node"]]
                posed = pos @ m[:3, :3].T + m[:3, 3]
                posed_n = nor @ m[:3, :3].T
            ln = np.linalg.norm(posed_n, axis=1, keepdims=True)
            posed_n = posed_n / np.maximum(ln, 1e-9)
            ranges[part["name"]] = (base, base + len(pos))
            pos_all.append(posed)
            nor_all.append(posed_n)
            uv_all.append(part["uvs"])
            idx_all.append(part["indices"] + base)
            base += len(pos)
        return {
            "positions": np.vstack(pos_all),
            "normals": np.vstack(nor_all),
            "uvs": np.vstack(uv_all),
            "indices": np.vstack(idx_all).astype(int),
            "ranges": ranges,
            "joint_world": {name: world[j][:3, 3].copy()
                            for name, j in zip(self.joint_names,
                                               self.joints)},
        }

    def evaluate_clip(self, clip_name, t, loop=False):
        return self._pose_parts(self.pose(clip_name, t, loop=loop))

    def take_pose(self, t):
        """Composed take at global t: (trs, clip_label, travel_x)."""
        t = min(max(t, 0.0), DURATION)
        start, travel = 0.0, 0.0
        for si, (clip, secs, speed, loop) in enumerate(TAKE):
            if t <= start + secs or si == len(TAKE) - 1:
                local = t - start
                trs = self.pose(clip, local, loop=loop)
                label = clip
                if si > 0 and local < CROSSFADE:
                    pclip, psecs, _, ploop = TAKE[si - 1]
                    prev = self.pose(pclip, psecs + local, loop=ploop)
                    w = local / CROSSFADE
                    w = w * w * (3 - 2 * w)
                    trs = self.blend(prev, trs, w)
                    label = f"{pclip}->{clip}"
                return trs, label, travel + speed * local
            travel += speed * secs
            start += secs
        raise AssertionError("unreachable")

    def evaluate(self, t):
        """One take frame: posed arrays in stage space (yaw + travel)."""
        trs, label, travel_x = self.take_pose(t)
        posed = self._pose_parts(trs)
        yaw = math.radians(YAW_DEG)
        rot = np.array([[math.cos(yaw), 0, math.sin(yaw)],
                        [0, 1, 0],
                        [-math.sin(yaw), 0, math.cos(yaw)]])
        posed["positions"] = posed["positions"] @ rot.T + \
            np.array([travel_x, 0.0, 0.0])
        posed["normals"] = posed["normals"] @ rot.T
        posed["joint_world"] = {
            k: v @ rot.T + np.array([travel_x, 0.0, 0.0])
            for k, v in posed["joint_world"].items()}
        posed["clip"] = label
        posed["travel_x"] = travel_x
        return posed

    # ------------------------------------------------------------ render
    def build_scene(self, t, textured=True, posed=None):
        """pbr_raster Scene + camera for take time t (Y-up = glTF)."""
        try:
            from .pbr_raster import (Camera, DirectionalLight,
                                     Environment, Mesh, PBRMaterial,
                                     Scene, box, plane)
        except ImportError:  # pragma: no cover
            from pbr_raster import (Camera, DirectionalLight, Environment,
                                    Mesh, PBRMaterial, Scene, box, plane)
        posed = posed if posed is not None else self.evaluate(t)
        sun = (0.45, 0.8, 0.55)
        scene = Scene(env=Environment.procedural_sky(
            sun_dir=sun, ground=(0.09, 0.085, 0.08)))
        scene.light = DirectionalLight(direction=sun, intensity=4.2)
        scene.ibl_intensity = 1.25
        scene.add(plane(60.0), PBRMaterial("#4a4640", roughness=0.96),
                  position=(2.0, -0.001, 0))
        # stage: low plinth strip the take travels along (local Ashen)
        scene.add(box((9.0, 0.08, 2.6)),
                  PBRMaterial("#2c3138", roughness=0.85),
                  position=(2.0, -0.04, 0))
        for x in (-2.2, 6.2):
            scene.add(box((0.14, 2.6, 0.14)),
                      PBRMaterial("#101216", emissive="#19c8ff",
                                  emissive_strength=1.1),
                      position=(x, 1.3, -1.5))
        # glTF CCW front faces -> flip winding for pbr_raster (as the
        # wave18 barrel proof measured); material is double-sided in
        # the file, kept so the cape renders from both sides.
        mesh = Mesh(posed["positions"], posed["normals"],
                    posed["indices"][:, [0, 2, 1]], uvs=posed["uvs"])
        mat = PBRMaterial(
            "#ffffff" if textured else "#8a7a5a", roughness=0.5,
            metallic=0.0, double_sided=True,
            base_color_texture=self.texture if textured else None)
        scene.add(mesh, mat)
        cx = posed["travel_x"]
        camera = Camera(position=(cx - 0.55, 1.62, 4.55),
                        look_at=(cx + 0.08, 1.02, 0), fov_deg=42)
        return scene, camera
