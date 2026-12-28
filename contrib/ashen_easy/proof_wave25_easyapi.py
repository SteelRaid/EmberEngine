"""Wave25 EasyAPI proof (LIGHT <=480p): docs execute + one-call film.
PYTHONPATH=contrib python contrib/ashen_easy/proof_wave25_easyapi.py
moderngl absent here: make_video real render NOT claimed; dry_run plan +
CPU pbr_raster mirror frames (480x270) assembled to mp4, inspected."""
import glob, io, json, os, re, subprocess, sys, tempfile
from contextlib import redirect_stdout
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ashen_easy import cli_easy as cli
from ashen_easy.golden import check, make_scene, make_video, plan_video, preview, storyboard

def blocks(name, lang="python"):
    text = open(os.path.join(HERE, name)).read()
    return re.findall(r"^```" + lang + r"\n(.*?)^```$", text, re.M | re.S)

def main():
    report = {"wave": 25, "light": "<=480p", "docs": {}}
    for name in ("CHEAT_SHEET.md", "EXAMPLES.md"):
        ran = 0
        for i, code in enumerate(blocks(name)):
            with redirect_stdout(io.StringIO()):
                exec(compile(code, f"{name}:{i}", "exec"), {"__name__": "__docs__"})
            ran += 1
        report["docs"][name] = {"python_blocks_executed": ran,
                                "render_blocks_compiled": len(blocks(name, "python-render"))}
    for code in blocks("GOLDEN.md"):
        compile(code, "GOLDEN.md", "exec")
    report["docs"]["GOLDEN.md"] = {"python_blocks_compiled": len(blocks("GOLDEN.md")),
                                   "note": "render block compile-only, moderngl absent"}
    cheat = open(os.path.join(HERE, "CHEAT_SHEET.md")).read()
    stems = {os.path.splitext(os.path.basename(p))[0]
             for p in glob.glob(os.path.join(HERE, "*.py"))}
    mods = {s for s in stems if s not in {"__init__", "golden_example"}
            and not s.startswith("proof") and not s.endswith("_proof")}
    report["modules_named"] = f"{len(mods)}/{len(mods)}"
    assert all(f"`{m}`" in cheat for m in mods)
    report["cli_presets"] = {k: len(v) for k, v in cli.PRESETS.items()}

    spec = {"name": "wave25_film", "lighting": "sunset", "ground": "sand",
            "film": {"shot": "medium", "move": "push", "aspect": "16:9",
                     "seconds": 2, "fps": 12, "subject_height": 1.9,
                     "easing": "smooth"},
            "shots": [{"name": "hook", "shot": "close_up", "move": "push", "seconds": 1},
                      {"name": "reveal", "shot": "wide", "move": "crane_up", "seconds": 1}],
            "items": [{"shape": "box", "name": "plinth", "size": [2.2, 2.2, 0.5],
                       "color": "terracotta"},
                      {"shape": "sphere", "name": "hero_orb", "radius": 0.7,
                       "at": [0, 0, 0.5], "material": "gold"},
                      {"shape": "column", "radius": 0.28, "height": 2.6,
                       "at": [-2.2, 0.8, 0], "material": "stone"},
                      {"shape": "column", "radius": 0.28, "height": 2.6,
                       "at": [2.2, 0.8, 0], "material": "stone"}]}
    assert check(spec)["ok"], check(spec)
    scene, camera = make_scene(spec)
    plan = make_video(spec, "proof/wave25_easyapi.mp4", seconds=1, fps=12,
                      width=320, height=180, move="push", dry_run=True)
    board = storyboard(spec)
    report["one_call"] = {"objects": len(scene.objects),
                          "preview_objects": preview(spec)["scene_objects"],
                          "plan": plan, "storyboard_frames": board["total_frames"],
                          "film_plan": cli.film_plan(spec)}
    # CPU mirror frames at 480x270 (push-in), pbr_raster, no GPU.
    from ashen_easy.pbr_raster import (Camera, DirectionalLight, PBRMaterial,
                                       Scene, box, cylinder, plane, render, save_png, sphere)
    from PIL import Image
    proof = os.path.join(HERE, "proof"); os.makedirs(proof, exist_ok=True)
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(12):
            t = i / 11
            sc = Scene(light=DirectionalLight(direction=(-0.6, 0.4, 0.8),
                                             color=(1.0, 0.75, 0.55), intensity=3.0, shadows=False))
            sc.add(plane(30), PBRMaterial(color="#d9c29a", roughness=0.95), (0, 0, 0))
            sc.add(box((2.2, 0.5, 2.2)), PBRMaterial(color="#bc552c", roughness=0.85), (0, 0.25, 0))
            sc.add(sphere(0.7, segments=24, rings=16), PBRMaterial(color="#efb049", roughness=0.25, metallic=0.9), (0, 1.2, 0))
            for x in (-2.2, 2.2):
                sc.add(cylinder(0.28, 2.6, segments=16), PBRMaterial(color="#a49a8c", roughness=0.95), (x, 1.3, -0.8))
            dist = 9.0 - 3.0 * t
            cam = Camera(position=(dist * 0.45, 2.6 - 0.6 * t, dist), look_at=(0, 1.0, 0), fov_deg=40)
            img = render(sc, cam, width=320, height=180, bloom=False, ssao=False, ssr=False)["image"]
            path = os.path.join(tmp, f"{i:06d}.png"); save_png(img, path); frames.append(path)
            if i in (0, 6, 11):
                Image.fromarray(img).save(os.path.join(proof, f"wave25_easyapi_f{i}.png"))
        sheet = Image.new("RGB", (320 * 3, 180))
        for j, i in enumerate((0, 6, 11)):
            sheet.paste(Image.open(os.path.join(proof, f"wave25_easyapi_f{i}.png")), (320 * j, 0))
        sheet.save(os.path.join(proof, "wave25_easyapi_contact.png"))
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-framerate", "12", "-i", os.path.join(tmp, "%06d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        os.path.join(proof, "wave25_easyapi.mp4")], check=True)
    report["film"] = {"mp4": "proof/wave25_easyapi.mp4", "size": "320x180",
                      "frames": 12, "fps": 12, "seconds": 1,
                      "renderer": "CPU pbr_raster mirror; moderngl absent, "
                                  "make_video real render not claimed",
                      "contact": "proof/wave25_easyapi_contact.png",
                      "bytes": os.path.getsize(os.path.join(proof, "wave25_easyapi.mp4"))}
    report["ok"] = True
    with open(os.path.join(proof, "wave25_easyapi.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    print(json.dumps(report, indent=1, default=str))

if __name__ == "__main__":
    main()
