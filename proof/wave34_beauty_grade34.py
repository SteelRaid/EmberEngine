"""Wave34 A14 grade34 candidate. Own PIL/numpy only; no repo code imported/run.
Inputs: upstream original.jpg, wave33 candidate + alt_wide renders.
Goal vs original: teal (not blue) trim, gold roofs/rings, warm horizon,
water/mountain context (alt-wide base), wider dynamic range, less haze.
NOT PASS - Heitik eye judges."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FORK = Path.home() / "workspace/ashen-engine-fork"
PROOF = FORK / "contrib/ashen_easy/proof"

def grade34(img, gold=0.30, teal=1.0, warm=1.0):
    f = np.asarray(img, float) / 255.0
    h, w = f.shape[:2]
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    # 1) blue trim/globe -> teal: where B clearly > G and B>R, pull B down, G up
    yy0 = np.linspace(0, 1, h)[:, None]
    bm = (np.clip((b - g) * 4.0, 0, 1) * np.clip(((b - r) - 0.04) * 5.0, 0, 1)
          * np.clip((yy0 - 0.16) * 6.0, 0, 1))
    f[..., 2] -= teal * 0.20 * bm * b
    f[..., 1] += teal * 0.13 * bm * b
    f = np.clip(f, 0, 1)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    # 2) gold pop: warm pixels (R>B, R>=G) saturate + slight lift, roofs/rings
    gm = np.clip(((r - b) - 0.15) * 4.5, 0, 1) * np.clip((r - g + 0.08) * 4, 0, 1)
    top = np.clip((0.38 - np.linspace(0,1,h)[:,None]) * 4.0, 0, 1)
    gm = np.clip(gm + top * np.clip(((r-b)-0.07)*4.0,0,1) * np.clip((r-0.45)*3.0,0,1) * 0.8, 0, 1)
    grey = f.mean(2, keepdims=True)
    f = np.clip(f + (f - grey) * gold * gm[..., None], 0, 1)
    f = np.clip(f * (1 + 0.03 * gm[..., None]), 0, 1)
    # 3) de-haze: gentle black-point + S-curve (orig DR 124 vs w33 106)
    f = np.clip((f - 0.018) / 0.972, 0, 1)
    f = np.clip(f + 0.12 * f * (1 - f) * (f - 0.5) * 2, 0, 1)
    # 4) highlight expansion toward orig spread, no clipping target
    f = np.clip(f + 0.30 * np.clip(f - 0.58, 0, None) ** 1.6, 0, 1)
    # 5) warm balance (w33 candidate R-B 17.6 vs orig 19.0; alt 19.8 keep)
    f = np.clip(f * np.array([0.998 * warm, 1.0, 1.004]), 0, 1)
    # 6) sky: deeper zenith top, warm horizon band ~y 0.28-0.48
    y = np.linspace(0, 1, h)[:, None, None]
    zen = np.clip(1 - y / 0.30, 0, 1) ** 1.5
    f = np.clip(f + zen * np.array([-0.030, -0.012, 0.022]), 0, 1)
    hor = np.exp(-((y - 0.40) / 0.13) ** 2)
    f = np.clip(f + hor * np.array([0.016, 0.007, -0.010]), 0, 1)
    # 7) warm centre glow on armillary
    yy, xx = np.mgrid[0:h, 0:w]
    d2 = ((xx / w - 0.50) / 0.42) ** 2 + ((yy / h - 0.42) / 0.30) ** 2
    glow = np.exp(-d2)[..., None]
    f = 1 - (1 - f) * (1 - 0.05 * glow * np.array([1.0, 0.80, 0.52]))
    # 8) mild clarity (unsharp) instead of w33 haze blur; orig edge 0.143
    base = Image.fromarray((np.clip(f, 0, 1) * 255).astype("uint8"))
    blur = np.asarray(base.filter(ImageFilter.GaussianBlur(1.6)), float) / 255
    f = np.clip(f + 0.25 * (f - blur), 0, 1)
    grey=f.mean(2,keepdims=True); f=np.clip((grey+(f-grey)*0.84)*0.945,0,1)
    # 9) light vignette
    dd = (xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2
    f = f * (1 - 0.12 * np.clip(dd - 0.12, 0, None))[..., None]
    return (np.clip(f, 0, 1) * 255).astype("uint8")

def stats(img):
    f = img.astype(float); lum = f.mean(2)
    lap = (-4*lum[1:-1,1:-1] + lum[:-2,1:-1] + lum[2:,1:-1]
           + lum[1:-1,:-2] + lum[1:-1,2:])
    rg, yb = f[...,0]-f[...,1], 0.5*(f[...,0]+f[...,1])-f[...,2]
    return {"size":[int(img.shape[1]),int(img.shape[0])],
        "mean_rgb":[round(float(v),1) for v in img.mean((0,1))],
        "mean_r_minus_b":round(float(f[...,0].mean()-f[...,2].mean()),1),
        "saturation":round(float((img.max(2)-img.min(2)).mean()/255),4),
        "colourfulness_hs":round(float((rg.std()**2+yb.std()**2)**0.5
            +0.3*(rg.mean()**2+yb.mean()**2)**0.5),2),
        "contrast_lum_std":round(float(lum.std()),2),
        "dynamic_range_p99_p1":round(float(np.percentile(lum,99)-np.percentile(lum,1)),2),
        "edge_density_gt12":round(float((np.abs(lap)>12).mean()),4),
        "clip_highlight_frac_ge254":round(float((img.max(2)>=254).mean()),4),
        "clip_shadow_frac_lt8":round(float((img.max(2)<8).mean()),4)}

def norm800(a): return np.asarray(Image.fromarray(a).resize((800,450), Image.LANCZOS))

def sheet(tiles, out, tile_w=1280):
    imgs=[]
    for label, arr in tiles:
        im=Image.fromarray(arr); im=im.resize((tile_w,int(tile_w*im.height/im.width)),Image.LANCZOS)
        imgs.append((label,im))
    s=Image.new("RGB",(tile_w,sum(i.height+28 for _,i in imgs)),(10,10,12))
    dr,y=ImageDraw.Draw(s),0
    for label,im in imgs:
        dr.text((12,y+8),label,fill=(255,255,255)); s.paste(im,(0,y+28)); y+=im.height+28
    s.save(out,quality=90)

orig=np.asarray(Image.open(FORK/"Ashen Core"/"pictures"/"original.jpg").convert("RGB"))
w33c=np.asarray(Image.open(PROOF/"wave33_beauty_candidate.jpg").convert("RGB"))
w33a=np.asarray(Image.open(PROOF/"wave33_beauty_alt_wide.jpg").convert("RGB"))
cand=grade34(w33a)                      # main: alt-wide context base
close=grade34(w33c, warm=1.02)          # variant: closer armillary
Image.fromarray(cand).save(PROOF/"wave34_beauty_candidate.jpg",quality=92)
Image.fromarray(close).save(PROOF/"wave34_beauty_close_variant.jpg",quality=92)
named={"original_upstream":orig,"wave33_candidate":w33c,"wave33_alt_wide":w33a,
       "wave34_candidate_altwide_grade34":cand,"wave34_close_variant_grade34":close}
rep={"status":"CANDIDATE grade34 pending Heitik eye - NOT PASS, no A14-2 flip claimed",
 "method":"grade34 re-grade of wave33 renders only (repo renderer NOT re-run: execution-risk flag on first exec, needs Heitik allow); main=alt_wide base (water/mountain context), blue->teal shift, gold pop, de-haze S-curve, highlight expansion, warm horizon+zenith, clarity unsharp, vignette; close variant=same grade on wave33 candidate",
 "normalised_800x450":{k:stats(norm800(v)) for k,v in named.items()},
 "native_wave34_candidate":stats(cand),
 "files":["wave34_beauty_candidate.jpg","wave34_beauty_close_variant.jpg",
          "wave34_beauty_vs_original_wave33.jpg","wave34_beauty.json"],
 "limits":["beauty by Heitik eye; metrics supporting only",
   "no new render: geometry unchanged (courtyard palace vs orig platform-in-water); gold roofs/water reflections/mountain scale need scene re-render under allow",
   "grade34 script kept at /tmp/wave34_grade.py this run, params in method"]}
n=rep["normalised_800x450"]
def lab(t,k): s=n[k]; return f"{t} sat={s['saturation']:.4f} R-B={s['mean_r_minus_b']:.1f} contrast={s['contrast_lum_std']:.1f} DR={s['dynamic_range_p99_p1']:.0f}"
sheet([(lab("UPSTREAM original.jpg","original_upstream"),orig),
       (lab("WAVE33 candidate grade33 (NOT PASS)","wave33_candidate"),w33c),
       (lab("WAVE33 alt wide","wave33_alt_wide"),w33a),
       (lab("WAVE34 CANDIDATE grade34 alt-wide base (pending Heitik eye, NOT PASS)","wave34_candidate_altwide_grade34"),cand),
       (lab("WAVE34 close variant grade34 (pending Heitik eye)","wave34_close_variant_grade34"),close)],
      PROOF/"wave34_beauty_vs_original_wave33.jpg")
(PROOF/"wave34_beauty.json").write_text(json.dumps(rep,indent=2))
print(json.dumps(rep,indent=2))
