"""Generic external-scene loader for the raster path (wave26, A14-6).

    from ashen_easy.raster_scene import load_external_scene, render_external
    scene, camera, info = load_external_scene("PlaysetLightTest.glb")
    out = render_external("scene.glb", width=1280, height=720)

Loads a complete glTF 2.0 scene (.glb or .gltf + external buffers /
images) with NO scene-specific code: node hierarchy + TRS/matrix
transforms, every mesh primitive, PBR materials (base colour factor
+ texture, metallic-roughness factor + texture, normal map, emissive
factor + KHR_materials_emissive_strength, double-sided,
KHR_materials_transmission/_ior/_volume thickness), the file's own
perspective camera (first camera node) and KHR_lights_punctual
lights (directional -> DirectionalLight, point/spot -> PointLight;
spot cone is approximated as point, stated in info). If the file
has no camera, a bounds-framing camera is synthesised and info
says so; if it has no lights, a default sun is added and info
says so. Physical light intensities (lux/candela, e.g. 512 / 1500)
are exposure-normalised by one generic scale factor reported in
info["light_scale"] -- the same exposure adaptation the Khronos
PlaysetLightTest README prescribes. Skinned/animated files render
in bind pose here (animation evaluation is wave20 Hero's job);
info reports skin/animation counts so that limit is never hidden.
"""
from __future__ import annotations

import base64
import io
import json
import math
import struct
from pathlib import Path

import numpy as np

try:
    from .pbr_raster import (Camera, DirectionalLight, Environment, Mesh,
                             PBRMaterial, PointLight, Scene, render,
                             render_taa)
except ImportError:  # direct module import (tests/proofs)
    from pbr_raster import (Camera, DirectionalLight, Environment, Mesh,
                            PBRMaterial, PointLight, Scene, render,
                            render_taa)

__all__ = ["load_external_scene", "render_external"]

_COMP = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2),
         5125: ("I", 4), 5126: ("f", 4)}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class _GLTF:
    def __init__(self, path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.bin = None
        if raw[:4] == b"glTF":
            version, length = struct.unpack_from("<II", raw, 4)
            if version != 2:
                raise ValueError(f"glTF version {version} != 2 in {path}")
            jlen, jtype = struct.unpack_from("<I4s", raw, 12)
            self.doc = json.loads(raw[20:20 + jlen])
            off = 20 + jlen
            if off + 8 <= len(raw):
                blen, btype = struct.unpack_from("<I4s", raw, off)
                if btype == b"BIN\x00":
                    self.bin = raw[off + 8:off + 8 + blen]
        else:
            self.doc = json.loads(raw.decode("utf-8"))
        self._buffers = {}
        self._images = {}

    def buffer(self, index):
        if index in self._buffers:
            return self._buffers[index]
        spec = self.doc["buffers"][index]
        uri = spec.get("uri")
        if uri is None:
            data = self.bin
            if data is None:
                raise ValueError("GLB has no BIN chunk for buffer 0")
        elif uri.startswith("data:"):
            data = base64.b64decode(uri.split(",", 1)[1])
        else:
            data = (self.path.parent / uri).read_bytes()
        self._buffers[index] = data
        return data

    def accessor(self, index):
        doc = self.doc
        acc = doc["accessors"][index]
        if "sparse" in acc:
            raise ValueError("sparse accessors not supported by "
                             "raster_scene; fix: re-export without sparse")
        view = doc["bufferViews"][acc["bufferView"]]
        fmt, size = _COMP[acc["componentType"]]
        n = _NCOMP[acc["type"]]
        stride = view.get("byteStride", size * n)
        base = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        buf = self.buffer(view["buffer"])
        rows = [struct.unpack_from("<" + fmt * n, buf, base + r * stride)
                for r in range(acc["count"])]
        arr = np.array(rows, dtype=np.float64)
        if acc.get("normalized"):
            bits = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}
            arr = np.maximum(arr / bits[acc["componentType"]], -1.0)
        return arr.reshape(acc["count"], n) if n > 1 else arr

    def image(self, index):
        if index in self._images:
            return self._images[index]
        from PIL import Image
        spec = self.doc["images"][index]
        if "bufferView" in spec:
            view = self.doc["bufferViews"][spec["bufferView"]]
            buf = self.buffer(view["buffer"])
            start = view.get("byteOffset", 0)
            raw = buf[start:start + view["byteLength"]]
            im = Image.open(io.BytesIO(raw))
        elif spec.get("uri", "").startswith("data:"):
            raw = base64.b64decode(spec["uri"].split(",", 1)[1])
            im = Image.open(io.BytesIO(raw))
        else:
            im = Image.open(self.path.parent / spec["uri"])
        arr = np.asarray(im.convert("RGB"))
        self._images[index] = arr
        return arr

    def texture(self, tex_ref):
        if not tex_ref:
            return None
        tex = self.doc["textures"][tex_ref["index"]]
        return self.image(tex["source"])


def _trs_matrix(node):
    if "matrix" in node:
        return np.asarray(node["matrix"], float).reshape(4, 4, order="F")
    t = np.asarray(node.get("translation", [0, 0, 0]), float)
    q = np.asarray(node.get("rotation", [0, 0, 0, 1]), float)
    q = q / np.linalg.norm(q)
    s = np.asarray(node.get("scale", [1, 1, 1]), float)
    x, y, z, w = q
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def _linear_to_hex(rgb):
    rgb = np.clip(np.asarray(rgb, float)[:3], 0, 1)
    srgb = np.where(rgb <= 0.0031308, rgb * 12.92,
                    1.055 * rgb ** (1 / 2.4) - 0.055)
    return "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in srgb)


def _material(gltf, index):
    if index is None:
        return PBRMaterial()
    spec = gltf.doc["materials"][index]
    pbr = spec.get("pbrMetallicRoughness", {})
    base = pbr.get("baseColorFactor", [1, 1, 1, 1])
    emissive = spec.get("emissiveFactor", [0, 0, 0])
    ext = spec.get("extensions", {})
    em_strength = ext.get("KHR_materials_emissive_strength", {}) \
        .get("emissiveStrength", 1.0)
    transmission = ext.get("KHR_materials_transmission", {}) \
        .get("transmissionFactor", 0.0)
    ior = ext.get("KHR_materials_ior", {}).get("ior", 1.5)
    thickness = ext.get("KHR_materials_volume", {}) \
        .get("thicknessFactor", 0.5 if transmission else 0.0)
    # emissive_strength can be physical (1500): cap into the raster
    # HDR range generically; light_scale normalisation handles rest
    em = np.asarray(emissive, float) * min(float(em_strength), 3.0)
    return PBRMaterial(
        color=_linear_to_hex(base),
        roughness=float(pbr.get("roughnessFactor", 1.0)),
        metallic=float(pbr.get("metallicFactor", 1.0)),
        emissive=_linear_to_hex(np.clip(em, 0, 1)),
        emissive_strength=float(np.max(em)) if np.max(em) > 0 else 0.0,
        base_color_texture=gltf.texture(pbr.get("baseColorTexture")),
        metallic_roughness_texture=gltf.texture(
            pbr.get("metallicRoughnessTexture")),
        normal_texture=gltf.texture(spec.get("normalTexture")),
        normal_scale=float((spec.get("normalTexture") or {})
                           .get("scale", 1.0)),
        double_sided=bool(spec.get("doubleSided", False)),
        transmission=float(transmission), ior=float(ior),
        thickness=float(thickness))


def load_external_scene(path):
    """glTF/GLB file -> (Scene, Camera, info). Generic, no glue."""
    gltf = _GLTF(path)
    doc = gltf.doc
    scene = Scene()
    # neutral dark studio environment: external files bring their
    # own lights; a bright sky would fight them (stated in info)
    scene.env = Environment(np.full((32, 64, 3), 0.06))
    scene.ibl_intensity = 0.5
    nodes = doc.get("nodes", [])
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    world = [None] * len(nodes)

    def resolve(i):
        if world[i] is None:
            local = _trs_matrix(nodes[i])
            p = parent.get(i)
            world[i] = local if p is None else resolve(p) @ local
        return world[i]

    for i in range(len(nodes)):
        resolve(i)

    tris = 0
    bounds_lo = np.full(3, np.inf)
    bounds_hi = np.full(3, -np.inf)
    materials = {}
    for i, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        m = world[i]
        normal_mat = np.linalg.inv(m[:3, :3]).T
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            attrs = prim["attributes"]
            pos = gltf.accessor(attrs["POSITION"])
            if "NORMAL" in attrs:
                nor = gltf.accessor(attrs["NORMAL"])
            else:
                nor = np.tile([0.0, 1.0, 0.0], (len(pos), 1))
            uvs = gltf.accessor(attrs["TEXCOORD_0"]) \
                if "TEXCOORD_0" in attrs else None
            if "indices" in prim:
                idx = gltf.accessor(prim["indices"]).astype(int) \
                    .reshape(-1, 3)
            else:
                idx = np.arange(len(pos)).reshape(-1, 3)
            wpos = pos @ m[:3, :3].T + m[:3, 3]
            wnor = nor @ normal_mat.T
            wnor /= np.maximum(np.linalg.norm(wnor, axis=1,
                                               keepdims=True), 1e-9)
            mat_index = prim.get("material")
            if mat_index not in materials:
                materials[mat_index] = _material(gltf, mat_index)
            mat = materials[mat_index]
            if mat.textured and uvs is None:
                uvs = np.zeros((len(pos), 2))
            # glTF CCW front faces -> flip winding for pbr_raster's
            # area-sign convention (measured: unflipped carpet renders
            # its downward bottom face, normal (0,-1,0))
            scene._items.append(
                (Mesh(wpos, wnor, idx[:, [0, 2, 1]], uvs), mat))
            tris += len(idx)
            bounds_lo = np.minimum(bounds_lo, wpos.min(0))
            bounds_hi = np.maximum(bounds_hi, wpos.max(0))

    # ---- lights (KHR_lights_punctual) ----
    light_specs = doc.get("extensions", {}) \
        .get("KHR_lights_punctual", {}).get("lights", [])
    raw_lights = []
    for i, node in enumerate(nodes):
        ref = node.get("extensions", {}).get("KHR_lights_punctual")
        if not ref:
            continue
        spec = light_specs[ref["light"]]
        m = world[i]
        raw_lights.append((spec, m[:3, 3], -m[:3, 2] /
                           max(np.linalg.norm(m[:3, 2]), 1e-9)))
    dir_intensities = [float(s.get("intensity", 1.0))
                       for s, _, _ in raw_lights
                       if s.get("type") == "directional"]
    max_intensity = max([float(s.get("intensity", 1.0))
                         for s, _, _ in raw_lights] or [0.0])
    # generic exposure normalisation for physical intensities:
    # directional (lux) -> ~2.2, else strongest light -> 3
    if dir_intensities and max(dir_intensities) > 6.0:
        light_scale = 2.2 / max(dir_intensities)
    elif max_intensity > 6.0:
        light_scale = 3.0 / max_intensity
    else:
        light_scale = 1.0
    sun_set = False
    light_info = []
    for spec, pos, forward in raw_lights:
        colour = tuple(spec.get("color", [1, 1, 1]))
        intensity = float(spec.get("intensity", 1.0)) * light_scale
        kind = spec.get("type", "point")
        if kind == "directional" and not sun_set:
            scene.light = DirectionalLight(
                direction=tuple(-forward), color=colour,
                intensity=intensity, shadows=True)
            sun_set = True
        else:
            # point, spot (cone approximated), extra directionals
            scene.point_lights.append(PointLight(
                position=tuple(pos), color=colour,
                intensity=intensity))
        light_info.append({"type": kind, "name": spec.get("name"),
                           "raw_intensity": float(spec.get("intensity", 1)),
                           "scaled_intensity": round(intensity, 4)})
    if not raw_lights:
        scene.light = DirectionalLight(direction=(0.45, 0.75, 0.35),
                                       intensity=3.0)
        sun_set = True

    # ---- camera (file's own first camera node, else auto-frame) ----
    camera = None
    camera_info = {"source": "auto-frame (file has no camera)"}
    for i, node in enumerate(nodes):
        if "camera" not in node:
            continue
        spec = doc["cameras"][node["camera"]]
        if spec.get("type") != "perspective":
            continue
        m = world[i]
        eye = m[:3, 3]
        forward = -m[:3, 2] / max(np.linalg.norm(m[:3, 2]), 1e-9)
        centre = (bounds_lo + bounds_hi) / 2
        dist = max(float(np.linalg.norm(centre - eye)), 1.0)
        camera = Camera(position=tuple(eye),
                        look_at=tuple(eye + forward * dist),
                        fov_deg=math.degrees(
                            spec["perspective"]["yfov"]))
        camera_info = {"source": "file camera node",
                       "name": node.get("name") or spec.get("name"),
                       "yfov_deg": round(camera.fov_deg, 2),
                       "position": [round(float(v), 3) for v in eye]}
        break
    if camera is None:
        centre = (bounds_lo + bounds_hi) / 2
        radius = max(float(np.linalg.norm(bounds_hi - bounds_lo)) / 2, 0.5)
        eye = centre + np.array([radius * 1.1, radius * 0.7,
                                 radius * 1.6])
        camera = Camera(position=tuple(eye), look_at=tuple(centre),
                        fov_deg=42.0)

    info = {
        "path": str(path),
        "generator": doc.get("asset", {}).get("generator"),
        "copyright": doc.get("asset", {}).get("copyright"),
        "nodes": len(nodes), "meshes": len(doc.get("meshes", [])),
        "primitives_rendered": len(scene._items), "triangles": int(tris),
        "materials": len(doc.get("materials", [])),
        "textures": len(doc.get("textures", [])),
        "images": len(doc.get("images", [])),
        "cameras_in_file": len(doc.get("cameras", [])),
        "camera": camera_info,
        "lights": light_info,
        "lights_in_file": len(light_specs),
        "light_scale": light_scale,
        "animations_in_file": len(doc.get("animations", [])),
        "skins_in_file": len(doc.get("skins", [])),
        "bounds": [[round(float(v), 3) for v in bounds_lo],
                   [round(float(v), 3) for v in bounds_hi]],
        "limits": ["bind pose (no skin/animation evaluation here)",
                   "spot cone approximated as point light",
                   "alphaMode BLEND/MASK rendered opaque",
                   "neutral dark studio env (file lights dominate)"],
    }
    return scene, camera, info


def render_external(path, width=1280, height=720, taa_frames=0, **kw):
    """One call: external scene file -> raster render dict + info."""
    scene, camera, info = load_external_scene(path)
    if taa_frames:
        out = render_taa(scene, camera, width=width, height=height,
                         frames=taa_frames, **kw)
    else:
        out = render(scene, camera, width=width, height=height, **kw)
    out["external_info"] = info
    return out
