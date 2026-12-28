"""Wave25 CAMERA-OUTPUT proof (light, <=480p): frozen rows inspected.

Panels: shot-framing safe/caption rects, lens/sensor FOV wedges,
AgX look-contrast + white-balance swatches, render-region crop.
Real encodes: 24 PNG frames + tone -> mp4(AAC)/mov(AAC)/webm(Opus)
via output.run_mux, ffprobe-verified into the JSON.
Run: PYTHONPATH=contrib:. python3 contrib/ashen_easy/proof_wave25_camera_output.py
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ashen_easy.camera_projection import fov_from_lens, sensor_size  # noqa
from ashen_easy.color_management import (  # noqa
    srgb_to_linear, view_transform, white_balance)
from ashen_easy.output import (  # noqa
    Rect, RenderSettings, caption_area, container_codecs, custom_preset,
    run_mux, safe_area)

PROOF = os.path.join(HERE, "proof")
WORK = os.path.join(PROOF, "wave25_camera_output")
os.makedirs(WORK, exist_ok=True)
rows = {}

# ---- real encodes: png sequence -> mp4/mov/webm -------------------------
preset = custom_preset(320, 180, fps=24, name="proof180")
for i in range(1, 25):
    img = Image.new("RGB", (320, 180), (30, 60, 110))
    d = ImageDraw.Draw(img)
    x = 10 + i * 11
    d.rectangle([x, 60, x + 50, 130], fill=(240, 180, 60))
    d.text((8, 8), f"frame {i}", fill=(255, 255, 255))
    img.save(os.path.join(WORK, f"f_{i:04d}.png"))
wav = os.path.join(WORK, "tone.wav")
with wave.open(wav, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
    t = np.arange(48000) / 48000
    w.writeframes((0.3 * 32767 * np.sin(2 * np.pi * 440 * t))
                  .astype("<i2").tobytes())
encodes = {}
for ext in ("mp4", "mov", "webm"):
    out = os.path.join(WORK, f"proof.{ext}")
    res = run_mux(frames=os.path.join(WORK, "f_%04d.png"), out=out,
                  preset=preset, audio=wav, overwrite=True)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", "-show_format", out],
        capture_output=True, text=True).stdout)
    encodes[ext] = {"ok": res["ok"], "bytes": os.path.getsize(out),
                    "codecs": container_codecs(out),
                    "streams": [(s["codec_type"], s["codec_name"],
                                 s.get("width"), s.get("height"))
                                for s in probe["streams"]],
                    "duration_s": float(probe["format"]["duration"])}
rows["video_audio_formats"] = encodes

# ---- render settings / region crop --------------------------------------
rs = RenderSettings(preset="film", fps=24, frame_start=1, frame_end=48,
                    output_path="f/render_####.png", overwrite=True,
                    region=Rect(100, 50, 1280, 720))
rows["render_settings"] = {**rs.to_dict(),
                           "first": rs.frame_paths()[0],
                           "last": rs.frame_paths()[-1],
                           "region_filter": rs.region_filter()}
rows["lens"] = {"sensor_full_frame": sensor_size("full_frame"),
                "sensor_aps_c": sensor_size("aps_c"),
                "fov_24mm": round(fov_from_lens(24), 2),
                "fov_50mm": round(fov_from_lens(50), 2),
                "fov_50mm_aps_c": round(fov_from_lens(50, "aps_c"), 2)}
sa, cap = safe_area("shorts", "shorts_ui"), caption_area("shorts")
rows["shot_framing"] = {"safe_rect": sa.rect.to_dict(),
                        "caption_rect": cap.rect.to_dict(),
                        "orientation": "portrait"}
rows["color"] = {"srgb_0.5_to_linear": round(srgb_to_linear(0.5), 6),
                 "looks": {look: [round(c, 4) for c in view_transform(
                     (0.4, 0.25, 0.1), view="AgX", look=look)]
                     for look in ("Very Low Contrast", "None",
                                  "Very High Contrast")},
                 "white_balance_3200": [round(c, 4) for c in
                                        white_balance((0.8, 0.6, 0.4), 3200)]}

# ---- contact sheet 640x480 ----------------------------------------------
sheet = Image.new("RGB", (640, 480), (18, 18, 22))
d = ImageDraw.Draw(sheet)
# panel 1: framing (shorts scaled to 150x267)
d.rectangle([10, 30, 160, 297], outline=(255, 255, 255))
sx, sy = 150 / 1080, 267 / 1920
for rect, col, lab in ((sa.rect, (80, 220, 120), "safe"),
                       (cap.rect, (240, 200, 60), "caption")):
    d.rectangle([10 + rect.x * sx, 30 + rect.y * sy,
                 10 + rect.right * sx, 30 + rect.bottom * sy], outline=col)
    d.text((12 + rect.x * sx, 32 + rect.y * sy), lab, fill=col)
d.text((10, 8), "SHOT FRAMING shorts safe+caption", fill=(255, 255, 255))
# panel 2: lens FOV wedges
d.text((190, 8), "LENS/SENSOR FOV wedges", fill=(255, 255, 255))
for j, (lab, fov, col) in enumerate((
        ("24mm FF", fov_from_lens(24), (90, 160, 255)),
        ("50mm FF", fov_from_lens(50), (80, 220, 120)),
        ("50mm APS-C", fov_from_lens(50, "aps_c"), (240, 120, 90)))):
    cx, cy, r = 300, 290, 240 - j * 55
    a = math.radians(fov / 2)
    d.line([cx, cy, cx - r * math.sin(a), cy - r * math.cos(a)], fill=col)
    d.line([cx, cy, cx + r * math.sin(a), cy - r * math.cos(a)], fill=col)
    d.text((cx + r * math.sin(a) + 4, cy - r * math.cos(a)),
           f"{lab} {fov:.1f}deg", fill=col)
# panel 3: color looks + WB swatches
d.text((10, 315), "AgX LOOK CONTRAST + WHITE BALANCE 3200K",
       fill=(255, 255, 255))
base = [(v, v * 0.6, v * 0.3) for v in (0.02, 0.1, 0.4, 1.5, 6.0)]
for j, look in enumerate(("Very Low Contrast", "None",
                          "Very High Contrast")):
    for i, px in enumerate(base):
        c = tuple(int(255 * min(1, x)) for x in
                  view_transform(px, view="AgX", look=look))
        d.rectangle([10 + i * 62, 340 + j * 32, 66 + i * 62, 368 + j * 32],
                    fill=c)
    d.text((325, 348 + j * 32), look, fill=(255, 255, 255))
warm, fixed = (0.8, 0.6, 0.4), white_balance((0.8, 0.6, 0.4), 3200)
for i, (px, lab) in enumerate(((warm, "warm cast"), (fixed, "WB fixed"))):
    c = tuple(int(255 * min(1, x)) for x in px)
    d.rectangle([470, 340 + i * 32, 560, 368 + i * 32], fill=c)
    d.text((565, 348 + i * 32), lab, fill=(255, 255, 255))
d.text((10, 445), "encodes: " + "  ".join(
    f"{e} {v['streams'][0][1]}+{v['streams'][1][1]} {v['bytes']}B"
    for e, v in encodes.items()), fill=(180, 230, 180))
d.text((10, 462), f"render region {rs.region_filter()} frames "
       f"{rs.frame_paths()[0]}..{rs.frame_paths()[-1]} @24fps",
       fill=(180, 200, 255))
sheet.save(os.path.join(PROOF, "wave25_camera_output.png"))
with open(os.path.join(PROOF, "wave25_camera_output.json"), "w") as f:
    json.dump(rows, f, indent=1)
print(json.dumps(rows, indent=1))
