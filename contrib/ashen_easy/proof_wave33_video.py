"""Wave33 VIDEO proof: object-animation frame loop at 1920x1080.

Gap: golden.make_video is camera-only and capped 1280x720/900 frames.
Here the camera never moves; two objects animate (Hero box translates
+ spins, Orb sphere translates + bounces) through
wave33_video.render_animated_video at 1920x1080, 48 frames @24fps.
Outputs proof/wave33_video_1920x1080_48.mp4, captured PNG frames
0/12/24/36/47, a contact sheet, and proof/wave33_video.json with
measured per-frame time, peak RSS, ffprobe facts, the golden-cap
rejection, and a red-pixel centroid track proving the Hero actually
crosses the frame while the camera is fixed.

Run (renderer Python; headless Linux needs xvfb):
    PYTHONPATH=contrib xvfb-run -a python3 \
        contrib/ashen_easy/proof_wave33_video.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"


def build():
    try:
        from ashen_easy.object_animation import ObjectAnimation
        from ashen_easy.scene_easy import EasyScene
    except ImportError:
        from object_animation import ObjectAnimation  # type: ignore
        from scene_easy import EasyScene  # type: ignore
    shot = (EasyScene(lighting="sunset", ground="sand")
            .box(size=(7.6, 2.6, 0.35), at=(0, 0.4, 0),
                 material="stone", name="Stage")
            .box(size=(1.0, 1.0, 1.0), at=(-2.6, 0, 0.55), color="red",
                 material="glossy", name="Hero")
            .sphere(radius=0.55, at=(2.6, 0.9, 0.35), material="gold",
                    name="Orb")
            .column(radius=0.28, height=3.2, at=(-3.7, 2.0, 0),
                    material="stone", name="ColL")
            .column(radius=0.28, height=3.2, at=(3.7, 2.0, 0),
                    material="stone", name="ColR")
            .camera("hero", distance=10.5))
    hero = ObjectAnimation("Hero")
    hero.key_location(0.0, (0, 0, 0), easing="ease_in_out")
    hero.key_location(47 / 24, (5.2, 0, 1.1), easing="ease_in_out")
    hero.key_rotation_euler(0.0, (0, 0, 0), easing="ease_in_out")
    hero.key_rotation_euler(47 / 24, (0, 0, 180), easing="ease_in_out")
    orb = ObjectAnimation("Orb")
    orb.key_location(0.0, (0, 0, 0))
    orb.key_location(0.5, (-1.3, 0, 1.5))
    orb.key_location(1.0, (-2.6, 0, 0.1))
    orb.key_location(1.5, (-3.9, 0, 1.5))
    orb.key_location(47 / 24, (-5.2, 0, 0.4))
    return shot, {"Hero": hero, "Orb": orb}


def red_centroid(png: Path):
    """Centroid (x, y, count) of strongly-red pixels: the Hero track."""
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(png).convert("RGB")).astype(np.int16)
    # g<110 excludes the sunset sky (high R *and* high G); the glossy
    # red Hero is the only saturated low-G red in the scene.
    mask = (a[:, :, 0] > 120) & (a[:, :, 0] - a[:, :, 1] > 70) \
        & (a[:, :, 0] - a[:, :, 2] > 50) & (a[:, :, 1] < 110)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return {"x": round(float(xs.mean()), 1),
            "y": round(float(ys.mean()), 1), "red_pixels": int(len(xs))}


def main() -> int:
    try:
        from ashen_easy.golden import make_video
        from ashen_easy.wave33_video import (plan_animated_video,
                                             render_animated_video)
    except ImportError:
        from golden import make_video  # type: ignore
        from wave33_video import (plan_animated_video,  # type: ignore
                                  render_animated_video)
    PROOF.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    golden_rejection = None
    try:
        make_video({"items": [{"shape": "sphere", "radius": 0.7,
                               "material": "gold"}]},
                   str(PROOF / "wave33_video_golden_should_not_exist.mp4"),
                   seconds=2, fps=24, width=1920, height=1080,
                   dry_run=True)
    except Exception as exc:  # the cap, demonstrated not asserted
        golden_rejection = {"code": getattr(exc, "code", type(exc).__name__),
                            "message": str(exc)}

    shot, animations = build()
    report = render_animated_video(
        shot, animations, PROOF / "wave33_video_1920x1080_48.mp4",
        frames=48, fps=24, width=1920, height=1080,
        capture_frames=(0, 12, 24, 36, 47), capture_dir=PROOF)
    for cap in report["captured_frames"]:
        cap["hero_red_centroid"] = red_centroid(Path(cap["path"]))

    from PIL import Image
    thumbs = []
    for cap in report["captured_frames"]:
        with Image.open(cap["path"]) as img:
            thumbs.append(img.convert("RGB").resize((480, 270)))
    contact = Image.new("RGB", (480 * len(thumbs), 270))
    for i, thumb in enumerate(thumbs):
        contact.paste(thumb, (480 * i, 0))
    contact_path = PROOF / "wave33_video_contact.png"
    contact.save(contact_path)

    cents = [c["hero_red_centroid"] for c in report["captured_frames"]]
    checks = {
        "golden_make_video_rejects_1080p": golden_rejection is not None,
        "plan_accepts_1080p_and_1800_frames":
            plan_animated_video(width=1920, height=1080,
                                frames=1800)["exceeds_golden_cap"],
        "probe_1920x1080_48_frames":
            (report["probe"]["width"], report["probe"]["height"],
             report["probe"]["nb_frames"]) == (1920, 1080, 48),
        "camera_fixed": report["camera"] == "fixed",
        "hero_world_x_moved_5_2m":
            abs(report["object_positions_first_last"]["Hero"][1][0]
                - report["object_positions_first_last"]["Hero"][0][0]
                - 5.2) < 1e-3,
        "hero_red_centroid_crosses_frame":
            all(cents) and cents[-1]["x"] - cents[0]["x"] > 300,
        "captured_frames_differ":
            bool(report["captured_diff"])
            and report["captured_diff"]["changed_pixel_fraction"] > 0.01,
        "scene_state_restored": report["scene_state_restored"],
    }
    out = {
        "wave": "wave33_video",
        "gap": "golden.make_video camera-only, capped 1280x720/900 "
               "frames; object animation needed a hand-rolled loop",
        "golden_1080p_rejection": golden_rejection,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "contact_sheet": str(contact_path),
        "report": report,
        "honest_limits": [
            "offline render: steady_frame_s_mean is measured; "
            "realtime_at_container_fps is reported, not claimed",
            "48 frames proved; >900 frames accepted by plan/validation "
            "but not rendered here (time), no cap in code",
            "no audio, motion blur, shape-key or material keying",
            "location keys are offsets from rest unless "
            "absolute_location=True",
            "software-GL (llvmpipe) numbers on this VM; a real GPU / "
            "N3060 will differ",
        ],
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (PROOF / "wave33_video.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"all_checks_pass": out["all_checks_pass"],
                      "checks": checks,
                      "probe": report["probe"],
                      "steady_frame_s_mean":
                          report["steady_frame_s_mean"],
                      "render_fps_measured":
                          report["render_fps_measured"],
                      "rss_peak_mb": report["rss_peak_mb"],
                      "total_wall_s": report["total_wall_s"],
                      "centroids": cents,
                      "captured_diff": report["captured_diff"]},
                     indent=2))
    return 0 if out["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
