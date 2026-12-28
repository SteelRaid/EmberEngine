"""Wave25 MATERIALS proof: 480x360 contact sheet (LIGHT, <=480p).

Tiles: node-group reuse sphere, layer-weight sheen sphere, image-PBR
(metallic+emission maps, albedo loaded from a PNG file) sphere,
shader-to-rgb sphere, musgrave, magic, UV mip LOD ramp, file loads
(PNG/PPM/HDR/EXR quadrants), white balance split, look contrast,
fog+god-rays field, grain reflection field.  Writes
proof/wave25_materials.png + .json with numeric ground truths.
Run: python proof_wave25_materials.py
"""
import json
import math
import struct
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

import materials as m
import pathtrace as pt
import textures as t

HERE = Path(__file__).parent
PROOF = HERE / "proof"
S = 120
CAM = pt.Camera(eye=(0, -6, 1.5), target=(0, 0, 1.2))


def sphere_tile(mat):
    scene = pt.Scene(spheres=[pt.Sphere((0, 0, 1.2), 1.0, mat)],
                     planes=[pt.Plane()], sun_power=2.0)
    img = pt.render(scene, CAM, width=S, height=S, spp=4, max_depth=4,
                    seed=3)
    pil = Image.new("RGB", (S, S))
    pil.putdata([tuple(int(255 * min(1.0, max(0.0, c)) ** (1 / 2.2))
                        for c in img.pixels[y * S + x])
                 for y in range(S) for x in range(S)])
    return pil


def tex_tile(tex):
    small = tex.resize((S, S)).convert_channels(3)
    return Image.frombytes("RGB", (S, S), small.data)


def field_tile(fn):
    pil = Image.new("RGB", (S, S))
    pil.putdata([tuple(int(255 * min(1.0, max(0.0, c))) for c in fn(
        x / S, 1 - y / S)) for y in range(S) for x in range(S)])
    return pil


def shader_to_rgb_graph():
    g = m.MaterialNodeGraph("s2rgb")
    src = g.add_node("principled", node_id="src", base_color="#2e9e6b",
                     roughness=0.35, coat=0.6)
    s2 = g.add_node("shader_to_rgb", node_id="s2")
    ramp = g.add_node("color_ramp", node_id="ramp", params={"stops": [
        (0.0, "#14532d"), (0.08, "#2e9e6b"), (0.2, "#f2e6a2")]})
    out = g.add_node("principled", node_id="out", roughness=0.8)
    g.connect(src, s2, "shader")
    # luminance of shader-to-rgb drives the ramp via colour->value socket
    g.connect(s2, ramp, "fac", output="color")
    g.connect(ramp, out, "base_color", output="color")
    g.set_output(out)
    g.validate()
    return g


def exr_bytes(w=4, h=4):
    """Uncompressed HALF scanline EXR, red gradient (test fixture)."""
    def half(v):
        return struct.pack("<e", v)
    chans = b""
    for name in (b"B", b"G", b"R"):
        chans += name + b"\0" + struct.pack("<iB3xii", 1, 0, 1, 1)
    chans += b"\0"
    header = b"\x76\x2f\x31\x01" + struct.pack("<I", 2)
    for name, typ, val in (
            (b"channels", b"chlist", chans),
            (b"compression", b"compression", b"\0"),
            (b"dataWindow", b"box2i", struct.pack("<iiii", 0, 0, w - 1, h - 1)),
            (b"displayWindow", b"box2i",
             struct.pack("<iiii", 0, 0, w - 1, h - 1)),
            (b"lineOrder", b"lineOrder", b"\0"),
            (b"pixelAspectRatio", b"float", struct.pack("<f", 1.0)),
            (b"screenWindowCenter", b"v2f", struct.pack("<ff", 0, 0)),
            (b"screenWindowWidth", b"float", struct.pack("<f", 1.0))):
        header += name + b"\0" + typ + b"\0" + struct.pack("<I", len(val)) + val
    header += b"\0"
    chunks, offsets, pos = [], [], len(header) + 8 * h
    for y in range(h):
        blob = b""
        for c in range(3):  # B,G,R header order
            blob += b"".join(half((x / max(1, w - 1)) if c == 2 else 0.25)
                             for x in range(w))
        chunk = struct.pack("<iI", y, len(blob)) + blob
        offsets.append(pos)
        pos += len(chunk)
        chunks.append(chunk)
    return header + b"".join(struct.pack("<Q", o) for o in offsets) \
        + b"".join(chunks)


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # texture file load: albedo really round-trips through a PNG file
        t.checker(size=128, squares=6, color1="#20304a",
                  color2="#d8b25a").save(str(td / "albedo.png"))
        albedo = t.load_texture(str(td / "albedo.png"), role="albedo")
        t.brick(size=(128, 64)).save(str(td / "brick.ppm"))
        ppm = t.load_texture(str(td / "brick.ppm"))
        env = t.procedural_environment("sunset", size=(64, 32))
        env.save_hdr(str(td / "sky.hdr"))
        hdr = t.load_texture(str(td / "sky.hdr"))
        (td / "grad.exr").write_bytes(exr_bytes(16, 16))
        exr = t.load_texture(str(td / "grad.exr"))

    metallic = t.gradient(size=128, color1="#000000", color2="#ffffff")
    emission = t.stripes(size=128, count=6, color1="#000000",
                         color2="#ff7722")
    pbr_graph = m.image_pbr_graph(albedo=albedo, metallic=metallic,
                                  emission=emission, emission_strength=1.5)
    checker = t.checker(size=128, squares=16)
    wb_src = t.gradient(size=128, color1="#7a6a55", color2="#c9b896")
    wb_a = t.white_balance(wb_src, 3200).resize((S // 2, S))
    wb_b = t.white_balance(wb_src, 9000).resize((S // 2, S))
    wb_tile = Image.new("RGB", (S, S))
    wb_tile.paste(Image.frombytes("RGB", wb_a.size,
                                  wb_a.convert_channels(3).data), (0, 0))
    wb_tile.paste(Image.frombytes("RGB", wb_b.size,
                                  wb_b.convert_channels(3).data), (S // 2, 0))
    quad = Image.new("RGB", (S, S))
    for i, tex in enumerate((albedo, ppm, hdr, exr)):
        q = tex.resize((S // 2, S // 2)).convert_channels(3)
        quad.paste(Image.frombytes("RGB", q.size, q.data),
                   ((i % 2) * S // 2, (i // 2) * S // 2))

    tiles = [
        ("1 group reuse x2", sphere_tile(pt.Material(
            shader_graph=m.node_group_reuse_graph()))),
        ("2 layer weight", sphere_tile(pt.Material(
            shader_graph=m.material_graph_preset("layer_weight_sheen")))),
        ("3 img metal+emit", sphere_tile(pt.Material(
            shader_graph=pbr_graph))),
        ("4 shader->rgb", sphere_tile(pt.Material(
            shader_graph=shader_to_rgb_graph()))),
        ("5 musgrave", tex_tile(t.musgrave(size=128, detail=3.0))),
        ("6 magic", tex_tile(t.magic(size=128, depth=3))),
        ("7 mip lod ramp", field_tile(
            lambda u, v: checker.sample_mip(u, v, lod=u * 6))),
        ("8 png/ppm/hdr/exr", quad),
        ("9 wb 3200|9000", wb_tile),
        ("10 look v.high", tex_tile(t.look_contrast(
            t.gradient(size=128), "very_high"))),
        ("11 fog+godrays", field_tile(lambda u, v: m.apply_fog(
            (0.25 + 0.5 * m.god_rays_factor(
                (u - 0.5, 0.3, v), (0, 0.3, 0.9), density=0.08,
                distance=4 + 20 * v),) * 3,
            (0.75, 0.8, 0.85), density=0.05, distance=20 * v))),
        ("12 grain refl", field_tile(lambda u, v: (
            min(1.0, m.grain_reflection(
                (0, 0, 1), (u - 0.5, v - 0.5, 0.8), (0.2, 0.2, 0.9),
                grain=0.9, roughness=0.35) * 0.25),) * 3)),
    ]
    sheet = Image.new("RGB", (S * 4, S * 3), (10, 10, 12))
    draw = ImageDraw.Draw(sheet)
    for i, (label, pil) in enumerate(tiles):
        x, y = (i % 4) * S, (i // 4) * S
        sheet.paste(pil, (x, y))
        draw.rectangle([x, y, x + 8 + 6 * len(label), y + 14], fill=(0, 0, 0))
        draw.text((x + 4, y + 3), label, fill=(255, 255, 255))
    png = PROOF / "wave25_materials.png"
    sheet.save(png)

    face = m.node_group_reuse_graph().evaluate_surface(
        {"normal": (0, 0, 1), "view": (0, 0, 1), "uv": (0.5, 0.5)})
    graze = m.node_group_reuse_graph().evaluate_surface(
        {"normal": (0, 0, 1), "view": (0.99, 0, 0.14), "uv": (0.5, 0.5)})
    pbr_lo = pbr_graph.evaluate_surface(
        {"normal": (0, 0, 1), "view": (0, 0, 1), "uv": (0.05, 0.5)})
    pbr_hi = pbr_graph.evaluate_surface(
        {"normal": (0, 0, 1), "view": (0, 0, 1), "uv": (0.95, 0.5)})
    report = {
        "sheet": [sheet.width, sheet.height],
        "tiles": [label for label, _ in tiles],
        "layer_weight_face_graze": [m.layer_weight((0, 0, 1), (0, 0, 1)),
                                    m.layer_weight((0, 0, 1), (1, 0, 0))],
        "group_reuse_face_color": face.base_color,
        "group_reuse_graze_color": graze.base_color,
        "shader_to_rgb_car_paint": m.shader_to_rgb(
            m.advanced_material("car_paint")),
        "image_pbr_metallic_lo_hi": [pbr_lo.metallic, pbr_hi.metallic],
        "image_pbr_emission_strength": pbr_hi.emission_strength,
        "file_loads": {k: [v.width, v.height, v.format] for k, v in
                       (("png", albedo), ("ppm", ppm), ("hdr", hdr),
                        ("exr", exr))},
        "musgrave_avg": t.musgrave(size=64).average_color(),
        "magic_avg": t.magic(size=64).average_color(),
        "mip_levels_128": [lvl.size for lvl in checker.mip_levels()],
        "lod_footprint": t.lod_from_uv_derivatives(checker, 0.25, 0, 0, 0),
        "wb_3200_avg": t.white_balance(wb_src, 3200).average_color(),
        "wb_9000_avg": t.white_balance(wb_src, 9000).average_color(),
        "looks": {k: m.look(k).apply_to_color("#808080")
                  for k in ("neutral", "warm", "cool", "noir")},
        "recipe_names": m.list_recipes(),
        "hex_roundtrip": m.rgb_to_hex(m.hex_to_rgb("#3a6ea5")),
        "fog_identity": m.apply_fog("#ff0000", "#0000ff", 0, 10),
        "god_rays_toward_away": [
            m.god_rays_factor((0, 0, 1), (0, 0, 1)),
            m.god_rays_factor((0, 0, -1), (0, 0, 1))],
        "seconds": round(time.perf_counter() - t0, 2),
        "png": str(png),
    }
    (PROOF / "wave25_materials.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
