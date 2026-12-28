"""Wave30 A20-5 proof: film_one_call composing the real engine systems.

Wave29 rejected the old film_one_call (hardcoded scene, spec ignored,
hand-rolled scatter/cloth/motes/fog/grade/audio).  This proof runs the
rewritten one and evidences, with pixels:
  1. spec A -> 320x180 MP4 (h264+aac), all systems on;
  2. per-system ablation at 256x144: turning each system off moves
     pixels vs the all-on baseline (audio: stream/wav evidence);
  3. spec B (different items/colours/lighting/move/system config) ->
     different film + different report numbers (spec-driven, not a
     hardcoded scene);
  4. contact sheet inspected by the author (proof/wave30_a20_5_contact.png).

Run:  cd contrib && python3 -m ashen_easy.proof_wave30_a20_5
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from .wave27_easyapi import film_one_call

HERE = os.path.dirname(os.path.abspath(__file__))
PROOF = os.path.join(HERE, "proof")

SPEC_A = {
    "name": "Ember sunset hero",
    "lighting": "sunset",
    "ground": "sage",
    "camera": "hero",
    "distance": 9.5,
    "film": {"move": "orbit", "seconds": 1.0, "fps": 12},
    "items": [
        {"shape": "sphere", "radius": 0.72, "at": [0, 0, 0.55],
         "material": "gold", "name": "hero"},
        {"shape": "box", "size": [2.2, 2.2, 0.55], "at": [0, 0, 0],
         "color": "terracotta"},
        {"shape": "column", "radius": 0.3, "height": 2.9,
         "at": [-2.6, 1.1, 0], "material": "stone"},
        {"shape": "column", "radius": 0.3, "height": 2.9,
         "at": [2.6, 1.1, 0], "material": "stone"},
        {"shape": "vase", "radius": 0.42, "height": 1.15,
         "at": [1.7, -0.7, 0], "color": "lapis", "material": "glossy"},
    ],
    "systems": {
        "scatter": {"count": 70},
        "cloth": {"color": "red", "at": [-3.2, 0.2, 2.0],
                  "wind": [4.5, 2.0, 0.3]},
        "particles": {"preset": "sparks", "rate": 100, "color": "gold"},
        "physics": {"at": [2.2, 0.7, 3.2], "velocity": [-0.75, -0.1, 0],
                    "color": "teal", "radius": 0.32},
        "animation": {"bob": 0.2, "spin_deg": 150},
        "fog": {"density": 0.06},
        "grade": {"preset": "warm_film"},
        "audio": {"notes": [220.0, 330.0, 440.0]},
        "title": {"text": "Ember sunset hero"},
    },
}

SPEC_B = {
    "name": "Morning cone study",
    "lighting": "morning",
    "ground": "sand",
    "camera": "low",
    "distance": 8.0,
    "film": {"move": "push", "seconds": 0.75, "fps": 8},
    "items": [
        {"shape": "cone", "radius": 0.85, "height": 2.3, "sides": 24,
         "at": [-0.9, 0, 0], "color": "teal", "material": "glossy"},
        {"shape": "torus", "radius": 0.75, "tube": 0.22,
         "at": [1.5, 0.3, 0.25], "material": "copper"},
        {"shape": "box", "size": [1.3, 1.3, 0.9], "at": [0.4, 1.4, 0],
         "color": "cream", "texture": "checker"},
    ],
    "systems": {
        "scatter": {"count": 25},
        "cloth": {"color": "blue", "at": [3.0, 0.6, 1.9],
                  "wind": [-3.5, 1.0, 0.0]},
        "particles": {"preset": "snow", "rate": 70, "color": "white"},
        "physics": {"at": [-2.2, 0.5, 2.8], "velocity": [0.9, 0, 0],
                    "color": "red", "radius": 0.26},
        "animation": {"bob": 0.1, "spin_deg": 60},
        "fog": {"density": 0.03},
        "grade": {"preset": "cool_night"},
        "audio": {"notes": [174.61, 261.63, 349.23]},
        "title": {"text": "Morning cone study"},
    },
}

ABLATE = ("scatter", "cloth", "particles", "physics", "animation",
          "fog", "grade", "title")


def _diff(a_frames, b_frames):
    """Mean abs pixel diff averaged over matched frames."""
    vals = [float(np.abs(a.astype(float) - b.astype(float)).mean())
            for a, b in zip(a_frames, b_frames)]
    return round(sum(vals) / len(vals), 4)


def _probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height,r_frame_rate",
         "-of", "json", path], capture_output=True, text=True)
    return json.loads(out.stdout)["streams"]


def main():
    os.makedirs(PROOF, exist_ok=True)
    started = time.time()
    film_a = film_one_call(SPEC_A, os.path.join(PROOF, "wave30_a20_5.mp4"),
                           width=320, height=180, return_frames=True)
    base = film_one_call(SPEC_A, "/tmp/wave30_base.mp4", seconds=0.5,
                         fps=12, width=256, height=144, return_frames=True)
    ablations = {}
    panels = [("A f0", film_a["frame_arrays"][0]),
              ("A f5", film_a["frame_arrays"][5]),
              ("A f11", film_a["frame_arrays"][11])]
    for name in ABLATE:
        off = film_one_call(SPEC_A, f"/tmp/wave30_no_{name}.mp4",
                            seconds=0.5, fps=12, width=256, height=144,
                            systems={name: False}, return_frames=True)
        ablations[name] = _diff(base["frame_arrays"], off["frame_arrays"])
        panels.append((f"no {name}", off["frame_arrays"][3]))
    no_audio = film_one_call(SPEC_A, "/tmp/wave30_no_audio.mp4",
                             seconds=0.5, fps=12, width=256, height=144,
                             systems={"audio": False})
    film_b = film_one_call(SPEC_B, os.path.join(
        PROOF, "wave30_a20_5_spec_b.mp4"), width=256, height=144,
        return_frames=True)
    panels.append(("spec B f3", film_b["frame_arrays"][3]))
    # spec contrast at matched size/frames: B items/lighting/config in
    # A's film settings would still differ; compare B vs A baseline
    # first 6 frames (different move/fps is part of the spec).
    spec_diff = _diff(base["frame_arrays"], film_b["frame_arrays"][:6])

    cols, rows = 4, (len(panels) + 3) // 4
    pw, ph, label_h = 320, 180, 18
    sheet = Image.new("RGB", (cols * pw, rows * (ph + label_h)),
                      (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (label, frame) in enumerate(panels):
        x, y = (i % cols) * pw, (i // cols) * (ph + label_h)
        img = Image.fromarray(frame).resize((pw, ph), Image.BILINEAR)
        sheet.paste(img, (x, y + label_h))
        draw.text((x + 6, y + 4), label, fill=(255, 220, 120))
    contact = os.path.join(PROOF, "wave30_a20_5_contact.png")
    sheet.save(contact)

    def slim(report):
        out = {k: report[k] for k in
               ("out", "seconds", "fps", "frames", "width", "height",
                "bytes")}
        systems = dict(report["systems"])
        systems["audio"] = {"on": systems["audio"]["on"],
                            "module": systems["audio"]["module"],
                            "mean_db": (systems["audio"]["mix"] or {})
                            .get("mean_db")}
        systems["encoder"] = {"module": systems["encoder"]["module"],
                              "frames": systems["encoder"]["result"]
                              ["frames"]}
        out["systems"] = systems
        return out

    result = {
        "proof": "wave30 A20-5 film_one_call composes real engine systems",
        "elapsed_s": round(time.time() - started, 1),
        "film_a": slim(film_a),
        "film_a_streams": _probe(film_a["out"]),
        "ablation_mean_abs_pixel_diff_vs_all_on": ablations,
        "audio_ablation": {
            "all_on_wav": base["systems"]["audio_wav"],
            "all_on_streams": [s["codec_name"]
                               for s in _probe("/tmp/wave30_base.mp4")],
            "audio_off_wav": no_audio["systems"]["audio_wav"],
            "audio_off_streams": [s["codec_name"]
                                  for s in _probe("/tmp/wave30_no_audio.mp4")],
        },
        "film_b": slim(film_b),
        "film_b_streams": _probe(film_b["out"]),
        "spec_a_vs_b_mean_abs_pixel_diff": spec_diff,
        "contact_sheet": contact,
        "limits": [
            "Renderer is pbr_raster (CPU PBR raster), not pathtrace/GL; "
            "fog is a half-res volumetrics ray-march composited via "
            "transmittance/scattering AOVs.",
            "Title is a PIL caption card, not an engine text system; "
            "audio source is a synth pad mixed by audio_render.",
            "No rigging/hair/fluid/geometry-nodes/VSE/tracking in this "
            "call; composition covers scene/materials/textures/lights/"
            "scatter/cloth/rigid/particles/animation/camera/volume/"
            "compositor/audio/encoder.",
        ],
    }
    out_json = os.path.join(PROOF, "wave30_a20_5.json")
    with open(out_json, "w") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps({k: result[k] for k in
                      ("elapsed_s", "ablation_mean_abs_pixel_diff_vs_all_on",
                       "spec_a_vs_b_mean_abs_pixel_diff",
                       "audio_ablation")}, indent=2))
    print("film A", film_a["bytes"], "bytes; film B", film_b["bytes"],
          "bytes; contact", contact, "; json", out_json)


if __name__ == "__main__":
    main()
