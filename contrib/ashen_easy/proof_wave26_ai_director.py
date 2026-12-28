"""Wave26 AI director proof: tests + rendered frames + one-call film.

Run: cd contrib && python3 -m ashen_easy.proof_wave26_ai_director
Writes proof/wave26_ai_director.{png,json,mp4} (+ film sidecar json).
Frames are software-PBR renders (headless-safe), inspected visually.
"""
import json, math, os, time

import numpy as np
from PIL import Image, ImageDraw

from . import ai_director as ad

HERE = os.path.dirname(os.path.abspath(__file__))
PROOF = os.path.join(HERE, "proof")


def tests():
    out = {}
    # environment parsing: time wins, weather composes
    cases = {"rainy neon city at night": ("night", "rain"),
             "snowy mountain at dawn": ("dawn", "snow"),
             "foggy pine forest": ("forest_shade", "none"),
             "desert dunes at noon": ("noon", "none"),
             "storm over the coast at dusk": ("dusk", "rain")}
    for prompt, (name, precip) in cases.items():
        env = ad.environment_from_prompt(prompt)
        assert (env.name, env.precipitation) == (name, precip), (prompt, env)
    assert ad.environment_from_prompt("foggy forest").fog_density >= .03
    # substring trap: "terrain" must not trigger rain
    assert ad.environment_from_prompt("snowy terrain at dawn").precipitation == "snow"
    out["env_cases"] = cases
    # HDRI: real HDR range + valid Radiance file
    hdri = ad.make_hdri("sunset", width=256, seed=1)
    assert hdri.shape == (128, 256, 3) and hdri.max() > 4
    hdr = ad.save_hdri("night", os.path.join(PROOF, "wave26_ai_director_sky.hdr"),
                       width=256, seed=1)
    with open(hdr["path"], "rb") as f:
        assert f.readline().strip() == b"#?RADIANCE"
    out["hdri"] = {"shape": list(hdri.shape), "max": round(float(hdri.max()), 2),
                   "file": hdr}
    # procedural worlds: seeded determinism + all kinds populated/sane
    worlds = {}
    for kind in ad.describe()["world_kinds"]:
        w = ad.generate_world(kind, seed=7)
        assert w["hash"] == ad.generate_world(kind, seed=7)["hash"]
        assert w["hash"] != ad.generate_world(kind, seed=8)["hash"]
        assert w["stats"]["items"] > 40 and w["stats"]["max_height"] < 45
        assert all(abs(i["at"][0]) < 60 and -1 < i["at"][1] < 45
                   for i in w["items"]), kind
        worlds[kind] = w["stats"] | {"hash": w["hash"]}
    out["worlds"] = worlds
    # director: coverage, durations sum, axis, emotion mapping, moves
    shots = ad.plan_shots(
        "A hero wakes in a foggy forest. She runs toward the city. "
        "She discovers a secret key. She smiles, happy at dawn.",
        seconds=12, style="cinematic", seed=3)
    assert shots[0].shot_type == "establishing"
    assert abs(sum(s.duration for s in shots) - 12) < .01
    assert all(abs(s.azimuth_deg - shots[0].azimuth_deg) < 30 for s in shots)
    assert shots[2].shot_type == "closeup" and shots[2].move == "dolly_zoom"
    edit = ad.assemble_edit(shots, fps=12)
    assert edit["total_seconds"] == 12 and edit["shot_count"] == 4
    for move in ad.CAMERA_MOVES:
        s = ad.Shot(0, "x", "medium", move, 3, 40)
        poses = [ad.camera_at(s, t) for t in (0, .5, 1)]
        assert all(math.isfinite(v) for p in poses for v in p[0])
    push = ad.Shot(0, "x", "medium", "push_in", 3, 40)
    assert math.dist(ad.camera_at(push, 1)[0], push.subject) < \
        math.dist(ad.camera_at(push, 0)[0], push.subject)
    out["shots"] = [s.to_dict() for s in shots]
    # script parsing + dry-run film plan
    scenes = ad.parse_script("EXT. NEON CITY - NIGHT\nRain falls.\n"
                             "HERO: We go now.\n\nEXT. FOREST - DAWN\nBirds sing.")
    assert len(scenes) == 2 and scenes[0]["dialogue"] == ["HERO: We go now."]
    dry = ad.make_film("EXT. CITY - SUNSET\nA hero crosses.", dry_run=True,
                       seconds=6)
    assert dry["scenes"][0]["world"] == "city" and dry["dry_run"]
    spec = ad.to_easy_spec(ad.world_from_prompt("city sunset", seed=1))
    assert spec["items"] and spec["lighting"] == "sunset"
    out["script_scenes"] = len(scenes)
    return out


def frames():
    """Four directed frames: city rain night / forest fog / coast sunset /
    snowy terrain dawn -- different world+env+shot+move each."""
    jobs = [("rainy neon city at night", "wide", "orbit", 35, (0, 3, 0)),
            ("foggy pine forest", "medium", "push_in", 40, (0, 1.6, 0)),
            ("beach coast at sunset", "establishing", "crane_down", 24, (4, 1, 0)),
            ("snowy mountain terrain", "aerial", "orbit", 24, (0, 2, 0))]
    tiles, meta = [], []
    for prompt, shot_type, move, lens, subject in jobs:
        t0 = time.time()
        world = ad.world_from_prompt(prompt, seed=7)
        shot = ad.Shot(0, prompt, shot_type, move, 3.0, lens, subject=subject)
        img = ad.render_world_frame(world, shot, t=.55, width=640, height=360,
                                    frame=3, seed=7)
        assert img.shape == (360, 640, 3) and img.std() > 8, prompt
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle([0, 332, 640, 360], fill=(0, 0, 0, 165))
        dr.text((10, 340), f"{prompt} | {world['kind']}/{world['env'].name} "
                           f"| {shot_type} {move} | {world['stats']['items']} items",
                fill=(255, 255, 255))
        tiles.append(im)
        meta.append({"prompt": prompt, "world": world["kind"],
                     "env": world["env"].name, "shot": shot_type, "move": move,
                     "items": world["stats"]["items"], "hash": world["hash"],
                     "mean_rgb": [round(float(v), 1) for v in img.mean(axis=(0, 1))],
                     "std": round(float(img.std()), 1),
                     "render_s": round(time.time() - t0, 2)})
        print(meta[-1], flush=True)
    sheet = Image.new("RGB", (1280, 720))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 2) * 640, (i // 2) * 360))
    path = os.path.join(PROOF, "wave26_ai_director.png")
    sheet.save(path)
    return path, meta


def main():
    os.makedirs(PROOF, exist_ok=True)
    t0 = time.time()
    result = {"tests": tests()}
    print("tests ok", flush=True)
    path, meta = frames()
    result["contact_sheet"] = path
    result["frames"] = meta
    # one-call film: script -> shots -> worlds -> mp4 (light: 480x270, 10fps)
    film = ad.make_film(
        "EXT. NEON CITY - NIGHT\nRain falls on the neon street. "
        "A hero runs through the city.\n\n"
        "EXT. PINE FOREST - DAWN\nShe discovers a secret clearing. "
        "She smiles at the dawn.",
        os.path.join(PROOF, "wave26_ai_director.mp4"),
        seconds=5, fps=8, width=480, height=270, seed=7)
    assert film["bytes"] > 10_000 and film["frames"] >= 36
    result["film"] = {k: film[k] for k in
                      ("out", "seconds", "fps", "frames", "bytes", "sidecar")}
    result["film_scenes"] = [{k: s[k] for k in
                              ("heading", "world", "env", "items")}
                             for s in film["scenes"]]
    result["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(PROOF, "wave26_ai_director.json"), "w") as f:
        json.dump(result, f, indent=1, default=str)
    print(json.dumps(result["film"], indent=1))
    print("elapsed", result["elapsed_s"])


if __name__ == "__main__":
    main()
