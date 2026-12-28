"""Wave23 light proof: 12 API+TEST rows (6 textures/procedural + 6 scatter/GN).
Run: python3 proof/wave23_textures_scatter_proof.py  (from contrib/ashen_easy)
Outputs wave23_textures_scatter.png + .json beside this file. No renderer/GPU.
"""
import json, math, struct, sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw
from textures import load_texture_bytes, procedural, solid, srgb_to_linear
from scatter import (clearing_mask, color_ramp_attribute, noise_mask,
                     scatter_points)

HERE = Path(__file__).resolve().parent
checks, facts = {}, {}

def png_bytes(w, h, rows, ctype=2, depth=8, palette=None, trns=None, filt=0):
    def chunk(k, p):
        return struct.pack(">I", len(p)) + k + p + struct.pack(
            ">I", zlib.crc32(k + p) & 0xFFFFFFFF)
    raw, prev = b"", bytes(len(rows[0]))
    for row in rows:
        bpp = {0:1, 2:3, 3:1, 4:2, 6:4}[ctype] * (depth // 8)
        enc = bytearray(len(row))
        for i, v in enumerate(row):
            a = row[i-bpp] if i >= bpp else 0
            b, c = prev[i], prev[i-bpp] if i >= bpp else 0
            pred = {0:0, 1:a, 2:b, 3:(a+b)//2}.get(filt)
            if filt == 4:
                pa, pb, pc = abs(b-c), abs(a-c), abs(a+b-2*c)
                pred = a if pa <= pb and pa <= pc else b if pb <= pc else c
            enc[i] = (v - pred) & 255
        raw += bytes([filt]) + bytes(enc); prev = row
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0))
    if palette: out += chunk(b"PLTE", b"".join(bytes(p) for p in palette))
    if trns: out += chunk(b"tRNS", trns)
    return out + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

def tex_img(tex, w, h):
    mode = {1:"L", 3:"RGB", 4:"RGBA"}[tex.channels]
    im = Image.frombytes(mode, (tex.width, tex.height), tex.data)
    return im.convert("RGB").resize((w, h), Image.NEAREST)

PW, PH, LAB = 300, 220, 34
sheet = Image.new("RGB", (PW*4, (PH+LAB)*3), (24, 24, 28))
d = ImageDraw.Draw(sheet)
def panel(idx, title, draw_fn):
    x, y = (idx % 4)*PW, (idx//4)*(PH+LAB)
    d.rectangle([x+2, y+2, x+PW-3, y+PH+LAB-3], outline=(90,90,100))
    d.text((x+8, y+8), title, fill=(255,255,120))
    draw_fn(x, y+LAB)

# 1 PNG load all filters
rows = [bytes([255,0,0, 0,255,0]), bytes([0,0,255, 255,255,255])]
filts = [load_texture_bytes(png_bytes(2,2,rows,filt=f)) for f in range(5)]
checks["png_all_filters_identical"] = all(t.data == filts[0].data and t.format=="png" for t in filts)
facts["png_filters"] = [t.pixel(0,0) for t in filts]
def p1(x,y):
    for i,t in enumerate(filts):
        sheet.paste(tex_img(t,52,52), (x+8+i*58, y+30)); d.text((x+22+i*58,y+88), f"f{i}", fill=(255,255,255))
    d.text((x+8,y+120), "filters 0-4 decode identical", fill=(200,200,200))
panel(0, "1 PNG load all filters", p1)

# 2 PNG rgba/gray/palette/16bit
rgba = load_texture_bytes(png_bytes(1,1,[bytes([10,200,30,40])],ctype=6))
gray = load_texture_bytes(png_bytes(4,1,[bytes([0,85,170,255])],ctype=0))
pal = load_texture_bytes(png_bytes(2,1,[bytes([0,1])],ctype=3,palette=[(255,0,0),(0,0,255)],trns=bytes([128])))
deep = load_texture_bytes(png_bytes(1,1,[struct.pack(">HHH",0xFF00,0x8000,0)],depth=16))
checks["png_variants"] = (rgba.pixel(0,0)==(10,200,30,40) and gray.pixel(3,0)==(255,)
    and pal.pixel(0,0)==(255,0,0,128) and pal.pixel(1,0)==(0,0,255,255) and deep.pixel(0,0)==(255,128,0))
facts["png_variants"] = {"rgba":rgba.pixel(0,0),"palette":pal.pixel(0,0),"16bit":deep.pixel(0,0)}
def p2(x,y):
    for i,(t,lab) in enumerate([(rgba,"RGBA a=40"),(gray,"gray"),(pal,"palette+tRNS"),(deep,"16bit")]):
        sheet.paste(tex_img(t,64,64),(x+8+i*72,y+25)); d.text((x+8+i*72,y+95),lab,fill=(255,255,255))
panel(1, "2 PNG rgba gray palette 16bit", p2)

# 3 BMP 24bit bottom-up
pix = bytes([255,0,0, 255,255,255, 0,0]) + bytes([0,0,255, 0,255,0, 0,0])
bmp = load_texture_bytes(b"BM"+struct.pack("<IHHI",54+len(pix),0,0,54)
    + struct.pack("<IiiHHIIiiII",40,2,2,1,24,0,len(pix),2835,2835,0,0)+pix)
checks["bmp_bottom_up"] = bmp.pixel(0,0)==(255,0,0) and bmp.pixel(0,1)==(0,0,255)
def p3(x,y):
    sheet.paste(tex_img(bmp,120,120),(x+80,y+20))
    d.text((x+8,y+155),"stored bottom-first, red ends top-left",fill=(200,200,200))
panel(2, "3 BMP 24bit", p3)

# 4 sample_linear srgb decode
g = solid("#808080", size=4); raw_v, lin_v = g.sample(.5,.5)[0], g.sample_linear(.5,.5)[0]
data_tex = solid("#808080", size=4, role="roughness")
checks["sample_linear"] = abs(lin_v-srgb_to_linear(128/255))<1e-6 and abs(data_tex.sample_linear(.5,.5)[0]-128/255)<1e-6
facts["sample_linear"] = {"sample":round(raw_v,4),"linear":round(lin_v,4)}
def p4(x,y):
    for i,(v,lab) in enumerate([(raw_v,f"sample {raw_v:.3f}"),(lin_v,f"linear {lin_v:.3f}")]):
        d.rectangle([x+20,y+30+i*60,x+20+int(240*v),y+70+i*60],fill=(180,180,180))
        d.text((x+20,y+75+i*60),lab,fill=(255,255,255))
panel(3, "4 sample_linear srgb decode", p4)

# 5 solid color
s = solid("red")
checks["solid"] = s.size==(1,1) and s.sample(9.9,-3.3)==(1.0,0.0,0.0)
def p5(x,y):
    d.rectangle([x+20,y+20,x+PW-20,y+140],fill=(255,0,0))
    d.text((x+8,y+155),"solid('red') 1x1, sample any uv = red",fill=(200,200,200))
panel(4, "5 solid color", p5)

# 6 procedural dispatch
kinds = ["checker","brick","noise","gradient"]
procs = [procedural(k, size=64) for k in kinds]
checks["procedural_dispatch"] = all(t.source==f"procedural:{k}" for t,k in zip(procs,kinds))
try: procedural("marble"); checks["procedural_dispatch"]=False
except Exception: pass
def p6(x,y):
    for i,(t,k) in enumerate(zip(procs,kinds)):
        sheet.paste(tex_img(t,64,64),(x+8+i*72,y+25)); d.text((x+8+i*72,y+95),k,fill=(255,255,255))
panel(5, "6 procedural dispatch", p6)

def scatter_panel(idx, title, pts, color_fn, note, extra=None):
    def fn(x,y):
        if extra: extra(x,y)
        for i,(px,py,_) in enumerate(pts.positions):
            cx, cy = x+PW/2+px*6, y+PH/2-py*6
            r = 4
            d.ellipse([cx-r,cy-r,cx+r,cy+r],fill=color_fn(i,px,py))
        d.text((x+8,y+PH-22),note,fill=(200,200,200))
    panel(idx, title, fn)

# 7 mask thins density (clearing) + 8 noise mask: separate panels/clouds
masked = scatter_points(60, size=(20,20), seed=6, mask=clearing_mask(radius=5, softness=0))
checks["mask_thins"] = all(math.hypot(px,py)>=5-1e-9 for px,py,_ in masked.positions) and len(masked)==60
facts["mask_thins_count"] = len(masked)
scatter_panel(6,"7 mask thins density",masked,lambda i,px,py:(80,220,120),
    "clearing r=5 empty, 60 kept",
    extra=lambda x,y: d.ellipse([x+PW/2-30,y+PH/2-30,x+PW/2+30,y+PH/2+30],outline=(255,80,80)))
nm = noise_mask(seed=1, threshold=0.45)
clumpy = scatter_points(80, size=(20,20), seed=6, mask=nm)
checks["noise_mask"] = len(clumpy)==80 and len({round(nm(a,b),3) for a,b in [(0,0),(5,5),(-8,3)]})>1
facts["noise_mask_values"] = [round(nm(a,b),3) for a,b in [(0,0),(5,5),(-8,3)]]
scatter_panel(7,"8 noise mask",clumpy,lambda i,px,py:(120,180,255),
    "noise_mask(seed=1,thr=.45) clumps")

# 9 distance mask (min_distance)
dist = scatter_points(40, size=(24,18), seed=4, min_distance=2.5)
mind = min(math.hypot(a[0]-b[0],a[1]-b[1]) for i,a in enumerate(dist.positions) for b in dist.positions[i+1:])
checks["distance_mask"] = mind >= 2.5-1e-9
facts["min_pairwise"] = round(mind,3)
scatter_panel(8,"9 distance mask",dist,lambda i,px,py:(255,200,80),
    f"min_distance=2.5, closest={mind:.2f}")

# 10 with_attribute scalar/list/fn + immutability
base = scatter_points(50, size=(20,14), seed=7)
wa = base.with_attribute("double_x", lambda p,i: 2*p[0]).with_attribute("kind","tree")
checks["with_attribute"] = (not base.has_attribute("kind")
    and set(wa.attribute("kind"))=={"tree"}
    and abs(wa.attribute("double_x")[0]-2*wa.positions[0][0])<1e-9)
def p10(x,y):
    for i,(px,py,_) in enumerate(wa.positions):
        v = (wa.attribute("double_x")[i]+20)/40
        cx,cy=x+PW/2+px*6,y+PH/2-py*6
        d.ellipse([cx-5,cy-5,cx+5,cy+5],fill=(int(255*v),80,int(255*(1-v))))
    d.text((x+8,y+PH-22),"color=double_x fn attr, orig untouched",fill=(200,200,200))
panel(9,"10 with_attribute scalar list fn",p10)

# 11 filter attribute
kept = base.filter(lambda p,i,a: p[0]>0)
top = base.filter_attribute("random", lo=0.8)
checks["filter_attribute"] = all(p[0]>0 for p in kept.positions) and all(r>=0.8 for r in top.attribute("random"))
facts["filter"] = {"kept_x_pos":len(kept),"of":len(base),"random>=0.8":len(top)}
kept_ids = set(kept.attribute("id"))
scatter_panel(10,"11 filter attribute",base,
    lambda i,px,py:(80,255,120) if base.attribute("id")[i] in kept_ids else (90,90,90),
    f"green kept x>0: {len(kept)}/{len(base)}",
    extra=lambda x,y: d.line([x+PW/2,y+10,x+PW/2,y+PH-30],fill=(255,255,255)))

# 12 color ramp attribute
ramped = color_ramp_attribute(base, "random", [(0.0,"#2040ff"),(0.5,"#20ff80"),(1.0,"#ff4020")])
cols = ramped.attribute("color")
checks["color_ramp"] = len(cols)==len(base) and cols[0]!=cols[-1]
facts["ramp_first_last"] = [str(cols[0]), str(cols[-1])]
def ramp_color(i,px,py):
    c = cols[i]
    if isinstance(c,str):
        c=c.lstrip("#"); return tuple(int(c[j:j+2],16) for j in (0,2,4))
    return tuple(int(255*v) if v<=1 else int(v) for v in c[:3])
scatter_panel(11,"12 color ramp attribute",ramped,ramp_color,
    "ramp blue->green->red by random")

sheet.save(HERE/"wave23_textures_scatter.png")
out = {"wave":23,"area":"Textures/Procedural+Scatter/GN","rows":12,
  "row_names":["PNG load all filters","PNG rgba gray palette 16bit","BMP 24bit",
   "sample_linear srgb decode","solid color","procedural dispatch",
   "mask thins density","noise mask","distance mask",
   "with_attribute scalar list fn","filter attribute","color ramp attribute"],
  "checks":checks,"all_pass":all(checks.values()),"facts":facts,
  "proof_png":"proof/wave23_textures_scatter.png"}
(HERE/"wave23_textures_scatter.json").write_text(json.dumps(out,indent=2,default=str))
print(json.dumps(out,indent=2,default=str))
assert all(checks.values()), checks
