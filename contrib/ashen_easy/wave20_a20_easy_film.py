"""Wave20 A20 — easy film 720p hero, written DOCS-ONLY.

Sources used (no implementation reading): CHEAT_SHEET.md §1 (golden path),
§3 (item vocabulary), §5 (check/fix loop), §7 (render_png/make_video + CLI),
EXAMPLES.md §2 (film_shot composition idea: platform + gold hero orb +
colonnade + mountains + sun disc). The scene itself is original data in
proof/wave20_a20_scene.json (22 items, sunset/hero).

Docs gap found via the §5 loop: CHEAT_SHEET §3 says ``scale`` may be
``[x, y, z]``, but check() rejects a list ("scale must be a positive
number"). Workaround used here: the sun disc is a rotated cylinder.

Run (repo root, renderer Python with moderngl + Pillow, ffmpeg on PATH):
    PYTHONPATH=contrib xvfb-run -a python contrib/ashen_easy/wave20_a20_easy_film.py
CLI proof (same spec, no Python):
    PYTHONPATH=contrib python contrib/ashen_easy/cli_easy.py check   contrib/ashen_easy/proof/wave20_a20_scene.json
    PYTHONPATH=contrib python contrib/ashen_easy/cli_easy.py preview contrib/ashen_easy/proof/wave20_a20_scene.json --json
    PYTHONPATH=contrib xvfb-run -a python contrib/ashen_easy/cli_easy.py render contrib/ashen_easy/proof/wave20_a20_scene.json -o contrib/ashen_easy/proof/wave20_a20_hero_720p.png --width 1280 --height 720 --json
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

from ashen_easy import check, describe, make_scene, make_video, preview, render_png

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
SPEC = PROOF / "wave20_a20_scene.json"
HERO = PROOF / "wave20_a20_hero_720p.png"
FILM = PROOF / "wave20_a20_film_720p.mp4"
CONTACT = PROOF / "wave20_a20_contact.png"
OUT_JSON = PROOF / "wave20_a20_proof.json"
W, H, SECONDS, FPS = 1280, 720, 3, 12


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def png_stats(p):
    from PIL import Image
    im = Image.open(p).convert("RGB")
    px = list(im.resize((160, 90)).getdata())
    mean = [round(sum(c[i] for c in px) / len(px), 1) for i in range(3)]
    return {"size": list(im.size), "mean_rgb_160x90": mean,
            "unique_colors_160x90": len(set(px))}


def main():
    spec = json.loads(SPEC.read_text())
    report = check(spec)
    assert report["ok"], report
    plan = preview(spec)
    scene, camera = make_scene(spec)
    info = describe((scene, camera))
    assert info["kind"] == "built"

    dry = make_video(spec, str(FILM), seconds=SECONDS, fps=FPS,
                     width=W, height=H, move="orbit", dry_run=True)

    t0 = time.time()
    if not HERO.exists():
        render_png((scene, camera), str(HERO), width=W, height=H)
    hero_s = round(time.time() - t0, 2)

    t0 = time.time()
    make_video(spec, str(FILM), seconds=SECONDS, fps=FPS,
               width=W, height=H, move="orbit")
    film_s = round(time.time() - t0, 2)

    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", "-show_format", str(FILM)],
        capture_output=True, text=True, check=True).stdout)
    stream = probe["streams"][0]
    frames = int(stream.get("nb_frames") or SECONDS * FPS)
    assert (stream["width"], stream["height"]) == (W, H), stream
    assert frames == SECONDS * FPS, frames

    # Contact sheet: first / middle / last frame, motion must be visible.
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(FILM),
         "-vf", f"select='eq(n\\,0)+eq(n\\,{frames // 2})+eq(n\\,{frames - 1})',"
                "scale=426:240,tile=3x1", "-frames:v", "1", str(CONTACT)],
        check=True)
    from PIL import Image
    contact = Image.open(CONTACT).convert("RGB")
    thirds = [contact.crop((i * 426, 0, (i + 1) * 426, 240)) for i in range(3)]
    def mad(a, b):
        pa, pb = list(a.getdata()), list(b.getdata())
        return round(sum(abs(x[i] - y[i]) for x, y in zip(pa, pb)
                         for i in range(3)) / (len(pa) * 3), 2)
    motion = {"mad_first_mid": mad(thirds[0], thirds[1]),
              "mad_mid_last": mad(thirds[1], thirds[2])}
    assert motion["mad_first_mid"] > 1 and motion["mad_mid_last"] > 1, motion

    out = {
        "wave": "20", "agent": "A20", "docs_only": True,
        "docs_used": ["CHEAT_SHEET.md §1,§3,§5,§7", "EXAMPLES.md §2"],
        "docs_gap": "CHEAT_SHEET §3 scale [x,y,z] rejected by check(); "
                    "sun disc made from rotated cylinder instead",
        "spec": SPEC.name, "items": len(spec["items"]),
        "check_ok": report["ok"], "preview": plan, "describe_kind": info["kind"],
        "video_dry_run": dry if isinstance(dry, (dict, list, str)) else str(dry),
        "hero_png": {"file": HERO.name, "bytes": HERO.stat().st_size,
                     "sha256": sha256(HERO), **png_stats(HERO),
                     "render_seconds_if_rendered_here": hero_s,
                     "via": "cli_easy.py render (CLI proof)"},
        "film_mp4": {"file": FILM.name, "bytes": FILM.stat().st_size,
                     "sha256": sha256(FILM), "width": stream["width"],
                     "height": stream["height"], "codec": stream["codec_name"],
                     "frames": frames, "fps": FPS, "seconds": SECONDS,
                     "move": "orbit", "render_seconds": film_s},
        "contact_sheet": CONTACT.name, "motion": motion,
    }
    OUT_JSON.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in
                      ("items", "check_ok", "hero_png", "film_mp4", "motion")},
                     indent=1, default=str))
    print("WAVE20_A20_OK", OUT_JSON)


if __name__ == "__main__":
    main()
