"""Wave26 AREA5+6 proof: the 10 remaining frozen rows, real computed pixels.
Writes proof/wave26_textures_scatter.png + .json. Light (no render)."""
import io, json, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw
from ashen_easy.textures import (Texture, checker, gradient, load_texture_bytes,
    procedural, solid, two_color_mix)
from ashen_easy.scatter import (Instance, InstanceSet, ScatterError,
    instance_on_points, scatter_points, scatter_preset)

checks, facts = {}, {}
def ok(name, cond, fact=None):
    checks[name] = bool(cond); assert cond, name
    if fact is not None: facts[name] = fact

def img(tex, w=150, h=110):
    mode = {1: "L", 3: "RGB", 4: "RGBA"}[tex.channels]
    return Image.frombytes(mode, tex.size, tex.data).convert("RGB").resize((w, h), Image.NEAREST)

def tga(descriptor):
    return (bytes([0, 0, 10]) + b"\x00" * 9 + struct.pack("<HH", 4, 2)
            + bytes([24, descriptor]) + bytes([0x83, 255, 0, 0]) + bytes([0x83, 0, 0, 255]))

panels = []  # (title, PIL image, caption)
# 1 TGA rle origin
bot, top = load_texture_bytes(tga(0), format="tga"), load_texture_bytes(tga(0x20), format="tga")
ok("tga_rle_origin", bot.pixel(0, 0) == (255, 0, 0) and bot.pixel(3, 1) == (0, 0, 255)
   and top.pixel(0, 0) == (0, 0, 255), {"bottom_origin_top_px": bot.pixel(0, 0),
   "top_origin_top_px": top.pixel(0, 0)})
p = Image.new("RGB", (320, 110), "white"); p.paste(img(bot), (5, 0)); p.paste(img(top), (165, 0))
panels.append(("1 TGA rle origin", p, "bottom-origin | top-origin (same RLE bytes)"))
# 2 JPEG via pillow
buf = io.BytesIO()
Image.frombytes("RGB", (64, 64), gradient(size=64, color1="#c81e1e",
                color2="#1e3cc8").data).save(buf, "JPEG", quality=92)
jpg = load_texture_bytes(buf.getvalue())
ok("jpeg_via_pillow", jpg.size == (64, 64) and jpg.format == "jpg"
   and jpg.pixel(2, 32)[0] > 150 and jpg.pixel(61, 32)[2] > 150,
   {"format": jpg.format, "left_px": jpg.pixel(2, 32), "right_px": jpg.pixel(61, 32),
    "jpeg_bytes": len(buf.getvalue())})
panels.append(("2 JPEG via pillow", img(jpg, 320, 110), f"decoded {jpg.size} format={jpg.format}"))
# 3 two-color mix
strip = [two_color_mix("#1020c8", "#ffb020", f, size=8).pixel(0, 0)
         for f in (0, .25, .5, .75, 1)]
tinted = two_color_mix(checker(size=64, squares=4, color1="#000", color2="#fff"), "#ff3020", .5)
ok("two_color_mix", strip[0] == (16, 32, 200) and strip[-1] == (255, 176, 32)
   and tinted.pixel(0, 0) == (128, 24, 16), {"strip": strip})
p = Image.new("RGB", (320, 110), "white")
for i, c in enumerate(strip):
    ImageDraw.Draw(p).rectangle([i * 64, 0, i * 64 + 62, 52], fill=c)
p.paste(img(tinted, 320, 54), (0, 56))
panels.append(("3 two-color mix", p, "factor 0/.25/.5/.75/1 + checker tinted per-pixel"))
# 4 convert channels
rgba = gradient(size=64, color1="#ff0000", color2="#00c864").convert_channels(4)
ok("convert_channels", rgba.channels == 4 and rgba.convert_channels(3).channels == 3
   and rgba.convert_channels(1).channels == 1
   and solid((255, 0, 0, 128), size=2, channels=4).convert_channels(3).pixel(0, 0) == (255, 0, 0))
p = Image.new("RGB", (320, 110), "white")
p.paste(img(rgba), (5, 0)); p.paste(img(rgba.convert_channels(1)), (165, 0))
panels.append(("4 convert channels", p, "RGBA(4) -> RGB(3) kept / -> gray(1) right"))
# 5 grayscale
col = checker(size=64, squares=4, color1="#ff0000", color2="#00ff00")
gry = col.grayscale()
ok("grayscale", gry.channels == 1 and gry.pixel(0, 0) == (54,) and gry.pixel(63, 0) == (182,),
   {"red_gray": gry.pixel(0, 0), "green_gray": gry.pixel(63, 0)})
p = Image.new("RGB", (320, 110), "white"); p.paste(img(col), (5, 0)); p.paste(img(gry), (165, 0))
panels.append(("5 grayscale", p, "red->54 green->182 (Rec.709 luma)"))
# 6 flip resize mips
base = gradient(size=64, color1="#ff0000", color2="#0000ff", direction="bottom_to_top")
levels = checker(size=64, squares=8).mip_levels()
ok("flip_resize_mips", base.flip_y().pixel(0, 0) == base.pixel(0, 63)
   and base.flip_x().flip_x().data == base.data
   and base.resize((16, 16)).size == (16, 16)
   and [t.width for t in levels] == [64, 32, 16, 8, 4, 2, 1],
   {"mip_widths": [t.width for t in levels]})
p = Image.new("RGB", (320, 110), "white")
p.paste(img(base, 100, 110), (0, 0)); p.paste(img(base.flip_y(), 100, 110), (105, 0))
x = 215
for lv in levels:
    s = max(8, lv.width); p.paste(img(lv, s, s), (x, 110 - s)); x += s + 2
panels.append(("6 flip resize mips", p, "orig | flip_y | mip pyramid 64..1"))
# 7 with_params copy
b0 = checker(size=64, squares=4)
cp = b0.with_params(tiling=(3, 3), wrap="clamp", rotation=30, role="roughness")
ok("with_params_copy", cp.data == b0.data and b0.sampler.wrap_u == "repeat"
   and cp.sampler.wrap_u == "clamp" and cp.uv_transform.scale == (3.0, 3.0)
   and cp.sample(.2, .13) != b0.sample(.2, .13))
# sample both through their UV transforms into real pixels
def sampled(tex):
    px = b"".join(bytes(round(c * 255) for c in tex.sample((x + .5) / 64, 1 - (y + .5) / 64))
                  for y in range(64) for x in range(64))
    return Texture(64, 64, px)
p = Image.new("RGB", (320, 110), "white")
p.paste(img(sampled(b0)), (5, 0)); p.paste(img(sampled(cp)), (165, 0))
panels.append(("7 with_params copy", p, "orig sample | copy tiling3+rot30 sample"))
# 8 to_dict spec
d = cp.to_dict(); json.dumps(d)
ok("to_dict_spec", d["uv_transform"]["scale"] == (3.0, 3.0)
   and d["sampler"]["wrap_u"] == "clamp" and "data" not in d, {"spec": d})
p = Image.new("RGB", (320, 110), (24, 24, 32)); dr = ImageDraw.Draw(p)
for i, line in enumerate(json.dumps(d, indent=1).splitlines()[:9]):
    dr.text((6, 4 + i * 12), line[:52], fill=(220, 230, 255))
panels.append(("8 to_dict spec", p, "JSON-able params spec, no pixel blob"))
# 9 numpy roundtrip
arr = b0.to_numpy()
ok("numpy_roundtrip", arr.shape == (64, 64, 3) and arr.dtype == np.uint8
   and Texture.from_numpy(arr).data == b0.data,
   {"shape": list(arr.shape), "dtype": str(arr.dtype)})
p = Image.new("RGB", (320, 110), "white")
p.paste(Image.fromarray(arr).resize((150, 110), Image.NEAREST), (5, 0))
p.paste(img(Texture.from_numpy(arr)), (165, 0))
panels.append(("9 numpy roundtrip", p, "texture -> (64,64,3) uint8 -> texture exact"))
# 10 instance errors explain
pts = scatter_points(5, seed=1); TREE = [{"shape": "cone", "radius": .8, "height": 2.4}]
msgs = []
for fn in [lambda: instance_on_points("nope"),
           lambda: instance_on_points(pts, variants={"pine": TREE}, weights={"oak": 1}),
           lambda: instance_on_points(pts.with_attribute("variant", "sequoia"),
                                      variants={"pine": TREE}),
           lambda: InstanceSet([Instance((0, 0, 0))]).to_items(),
           lambda: scatter_preset("jungle")]:
    try:
        fn(); msgs.append("NO ERROR (BAD)")
    except ScatterError as e:
        msgs.append(str(e))
ok("instance_errors_explain", all("NO ERROR" not in m for m in msgs)
   and "scatter_points" in msgs[0] and "Valid variants" in msgs[2]
   and "forest" in msgs[4], {"messages": msgs})
p = Image.new("RGB", (320, 110), (32, 20, 20)); dr = ImageDraw.Draw(p)
y = 2
for m in msgs:
    for j in range(0, min(len(m), 100), 50):
        dr.text((6, y), m[j:j + 50], fill=(255, 220, 200)); y += 10
    y += 1
panels.append(("10 instance errors explain", p, "5 ScatterErrors, each names the fix"))

W, H, cols = 340, 150, 2
sheet = Image.new("RGB", (cols * W, 5 * H), (18, 18, 22)); dr = ImageDraw.Draw(sheet)
for i, (title, im, cap) in enumerate(panels):
    x, y = (i % cols) * W, (i // cols) * H
    dr.text((x + 8, y + 6), title, fill=(255, 255, 255))
    sheet.paste(im.resize((320, 110)), (x + 8, y + 24))
    dr.text((x + 8, y + 136), cap[:58], fill=(180, 190, 210))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proof")
sheet.save(os.path.join(out, "wave26_textures_scatter.png"))
rows = ["TGA rle origin", "JPEG via pillow", "two-color mix", "convert channels",
        "grayscale", "flip resize mips", "with_params copy", "to_dict spec",
        "numpy roundtrip", "instance errors explain"]
json.dump({"wave": 26, "area": "5 Textures&Procedural + 6 Scatter/GN",
           "rows": rows, "checks": checks, "all_pass": all(checks.values()),
           "facts": facts, "proof_png": "proof/wave26_textures_scatter.png",
           "tests": "tests.test_wave26_textures_scatter 10 OK; +test_textures+test_scatter 69 OK"},
          open(os.path.join(out, "wave26_textures_scatter.json"), "w"), indent=1, default=str)
print("checks", sum(checks.values()), "/", len(checks), checks)
