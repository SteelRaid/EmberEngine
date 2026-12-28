# ashen_easy EXAMPLES — gallery

Copy one, tweak the dicts. Every example is plain JSON-serialisable data
in the easy API format — no example-only magic. Every `python` block on
this page is executed by `tests/test_docs_easy.py`; render blocks are
marked `python-render` and need the renderer Python (moderngl + Pillow,
`xvfb-run -a` on headless Linux).

Setup: repo root, `PYTHONPATH=contrib`. Conventions: metres, Z-up,
ground top `z=0`, `at` is the object's base. Cheat sheet:
[CHEAT_SHEET.md](CHEAT_SHEET.md) · one-call API: [GOLDEN.md](GOLDEN.md).

## The gallery at a glance

| Example | Shot | Render hint | Lighting / camera | Objects | Mesh parts* |
|---|---|---|---|---|---|
| `map_short` | Portrait relief map: raised land, river, dotted route, 2 pins, compass | 1080×1920 (9:16) | noon / top | 23 | 24 |
| `film_shot` | Temple platform, gold hero orb, obelisks, colonnade, mountains, sun disc | 1920×1080 | dramatic / low | 18 | 27 |
| `product` | Copper ring hero on pedestal, vase + boxes as props, backdrop | 1600×1200 | studio / close | 10 | 11 |
| `city` | Crossroads, 12 buildings, park + fountain + trees, landmark tower | 1920×1080 | morning / wide | 51 | 52 |
| golden | Sunset plinth + gold sphere + 2 columns + vase (`golden_example.py`) | 640×360 png, 320×180 mp4 | sunset / hero | 5 | 10 |
| presets | `studio` · `sunset` · `colonnade` · `product` via `preset_scene()` | — | varies | — | — |

\* Mesh parts = ground + parts per item (a `column` is 3 parts: base,
shaft, capital — that is why `film_shot` jumps). Counts are asserted by
the docs test, not just printed here.

## Use any example in four lines

```python
from ashen_easy.examples_easy import (
    build_example, check_example, describe_example, list_examples)

assert list_examples() == ["map_short", "film_shot", "product", "city"]
for name in list_examples():
    info = describe_example(name)          # summary, renders nothing
    assert check_example(name)["ok"]       # builds the real Scene/Camera
    print(name, info["objects"], "objects,", info["mesh_parts"], "parts,",
          info["lighting"], "/", info["camera"])
scene, camera = build_example("city")      # real (Scene, Camera)
assert type(scene).__name__ == "Scene" and type(camera).__name__ == "Camera"
```

Aliases work (`"map"`, `"film"`, `"product shot"`, `"cityscape"`, any
case); an unknown name raises `EasyError` with a did-you-mean fix.
One function per scene also exists: `map_short_scene()`,
`film_shot_scene()`, `product_scene()`, `city_scene()` — each returns an
`EasyScene` you can keep adding to.

## 1. `map_short` — vertical map Short (1080×1920)

Raised highlighted land on a portrait board, teal river, dotted gold
route from the lapis start pin to the red destination pin, compass ring
in the corner, top camera. Tweak: move the pins/route dots to your two
places, recolor `highlight_land`, then animate the camera in slowly.

```python
from ashen_easy.examples_easy import describe_example, example_spec

info = describe_example("map_short")
assert (info["objects"], info["mesh_parts"]) == (23, 24)
assert info["camera"] == "top" and info["render"]["height"] == 1920
names = info["labels"]
assert "highlight_land" in names and "destination_pin_head" in names
assert len([n for n in names if n.startswith("route_dot_")]) == 6
spec = example_spec("map_short")
board = next(i for i in spec["items"] if i["name"] == "map_board")
assert board["size"][1] > board["size"][0]     # taller than wide: portrait
```

## 2. `film_shot` — cinematic establishing shot (1920×1080)

Foreground colonnade frames a stepped stone platform with a gold hero
orb; terracotta obelisks flank it, purple mountains and a sun disc
behind, low dramatic camera. Tweak: swap `hero_orb` for your subject,
change `lighting` to `sunset`, widen `distance` for more foreground.

```python
from ashen_easy.examples_easy import describe_example

info = describe_example("film_shot")
assert (info["objects"], info["mesh_parts"]) == (18, 27)  # 4 columns = 12 parts
assert info["lighting"] == "dramatic" and info["camera"] == "low"
assert len([n for n in info["labels"]
            if n.startswith("foreground_column_")]) == 4
assert "hero_orb" in info["labels"] and "sun_disc" in info["labels"]
```

## 3. `product` — studio hero shot (1600×1200)

Copper ring standing upright on a charcoal pedestal with gold trim,
teal gem at its base, lapis vase and stacked boxes as quiet props,
plain backdrop, close camera. Tweak: replace the `hero_ring` dict with
your product dict — everything else is set dressing.

```python
from ashen_easy.examples_easy import describe_example, example_spec

info = describe_example("product")
assert (info["objects"], info["mesh_parts"]) == (10, 11)
assert info["lighting"] == "studio" and info["camera"] == "close"
ring = next(i for i in example_spec("product")["items"]
            if i["name"] == "hero_ring")
assert ring["rotate"] == [90, 0, 0] and ring["material"] == "copper"
```

## 4. `city` — aerial city block (1920×1080)

Deterministic building grid around a crossroads (same city every run,
no randomness), park quadrant with fountain and 6 trees instead of
buildings, lapis landmark tower with copper spire and red beacon as
the focal point. Tweak: recolor the building palette, raise
`landmark_tower`, or delete the park quadrant items for a denser grid.

```python
from ashen_easy.examples_easy import describe_example, example_spec

info = describe_example("city")
assert (info["objects"], info["mesh_parts"]) == (51, 52)
buildings = [n for n in info["labels"] if n.startswith("building_")
             and "_roof" not in n and "_antenna" not in n]
assert len(buildings) == 12
assert info["approx_top_z"] > 10               # the landmark beacon
assert example_spec("city") == example_spec("city")   # deterministic
```

## 5. Tweak an example (the normal workflow)

Specs are fresh copies — mutate freely, save as JSON, feed the items
straight to `make_scene`, or extend the `EasyScene` live:

```python
import json
from ashen_easy import check, make_scene
from ashen_easy.examples_easy import example_scene, example_spec

spec = example_spec("product")
spec["scene"]["lighting"] = "sunset"                       # relight it
for item in spec["items"]:
    if item["name"] == "hero_ring":
        item["material"] = "gold"                          # swap the hero
spec["items"].append({"shape": "sphere", "radius": 0.3,
                      "at": [0, -2.2, 0], "color": "red", "name": "extra"})
scene, camera = make_scene(spec["items"], **spec["scene"]) # no magic needed
saved = json.dumps(spec)                                   # plain data: save/share
assert json.loads(saved)["name"] == "product"

shot = example_scene("city")               # or extend the builder live
before = len(shot)
shot.add_item({"shape": "sphere", "radius": 0.5, "at": [0, 0, 0.1],
               "color": "red", "name": "you_are_here"})
assert len(shot) == before + 1
assert check({"items": [{"shape": "sphere"}]})["ok"]
```

## 6. Golden + presets

`golden_example.py` (next to this file, 29 lines) is the smallest whole
scene + video. The four `preset_scene` starters build in one call:

```python
from ashen_easy import describe, preset_scene

for name in ("studio", "sunset", "colonnade", "product"):
    info = describe(preset_scene(name))    # built (Scene, Camera) summary
    assert info["kind"] == "built" and info["objects"] > 1, name
    print(name, info["objects"], "mesh parts")
```

## 7. Render an example (renderer Python required)

```python-render
from ashen_easy import make_video, render_png
from ashen_easy.examples_easy import build_example, example_spec

scene, camera = build_example("film_shot")
render_png((scene, camera), "film_shot.png", width=1920, height=1080)

spec = example_spec("map_short")           # spec dict -> video in one call
# (example specs carry a "render" hint, not a "video" block: pass settings)
make_video({"lighting": spec["scene"]["lighting"],
            "ground": spec["scene"]["ground"],
            "camera": spec["scene"]["camera"], "items": spec["items"]},
           "map_short.mp4", seconds=4, fps=24, width=404, height=718,
           move="push")
# Caps: width <= 1280 and height <= 720, 900 frames — so portrait video
# maxes at 720 tall (404x718 above); 720x1280 is rejected with E_VIDEO.
```

Or from the shell, no rendering: `python3 -m ashen_easy.examples_easy`
prints each example's counts and check result
(`PYTHONPATH=contrib` from the repo root).

## Honest limits

- Example `render` blocks are **hints** (size/fps/duration the scene was
  composed for); nothing renders until you call `render_png`/`make_video`.
- `make_video` moves the camera plus any item with an `animate` dict
  (§9) and caps at 720p/900 frames — a full 1080×1920 Short render goes
  through `output.py`/`encoder_pipe.py` frame pipelines, not the
  one-call video.
- Scenes are composed from easy shapes only; for real models use
  `formats.load_model(...)`, for named-object editing `scene_graph`.

## 8. Film examples (shot + move + shot list)

Five golden-ready specs, separate from the four gallery scenes:
`vertical_short` (9:16 push-in + hook/reveal shots), `product_orbit`
(1:1 orbit), `establishing` (2.39:1 crane-up), `dialogue`
(over-shoulder handheld + coverage shots), `aerial_reveal` (flyover).

```python
from ashen_easy.examples_easy import (
    check_film_examples, describe_film_example, film_example_spec,
    list_film_examples)
from ashen_easy.golden import make_scene, plan_video

assert list_film_examples() == ["vertical_short", "product_orbit",
                                "establishing", "dialogue", "aerial_reveal"]
assert check_film_examples()["ok"]
for name in list_film_examples():
    info = describe_film_example(name)
    print(name, info["film"]["shot"], info["film"]["move"],
          info["film"]["aspect"], info["objects"], "objects")
spec = film_example_spec("vertical_short")
assert spec["film"]["aspect"] == "9:16" and len(spec["shots"]) == 2
scene, camera = make_scene(spec)       # framed by the film words
assert plan_video(spec)["frames"] == 96
```

## 9. Animated film (objects move, not just the camera)

One `animate` dict per item: `to`/`move` glide, `spin` degrees, `bob`
metres, `grow` scale factor, optional `when: [start, end]` seconds and
`easing`. `make_video` moves objects + camera together; a still shows
the t=0 pose. Full tour: `help("animation")`, CHEAT_SHEET §7.

```python
from ashen_easy import check
from ashen_easy.golden import plan_video
from ashen_easy.scene_easy import animated_item

film = {"lighting": "sunset", "ground": "sand", "camera": "hero",
        "items": [
    {"shape": "box", "size": [1, 1, 1], "at": [-3, 0, 0], "color": "red",
     "name": "crate",
     "animate": {"to": [3, 0, 2], "spin": 180, "when": [0.5, 4.5]}},
    {"shape": "torus", "radius": 0.7, "tube": 0.22, "at": [0, 1.5, 2.2],
     "rotate": [90, 0, 0], "material": "copper", "name": "ring",
     "animate": {"spin": [0, 360, 0], "bob": 0.25}}]}
assert check(film)["animated"] == ["crate", "ring"]
plan = plan_video(film, "film.mp4", seconds=5, fps=24, move="orbit")
assert plan["frames"] == 120 and plan["animated_items"] == 2
assert animated_item(film["items"][0], 5, 5)["at"] == [3.0, 0.0, 2.0]
```

```python-render
from ashen_easy import make_video
# film = the dict above; objects + camera move together, 5s at 24fps
make_video(film, "film.mp4", seconds=5, fps=24, width=640, height=360,
           move="orbit")
# Or from JSON, no Python: cli_easy.py video film.json -o film.mp4
#   --seconds 5 --fps 24   (--dry-run prints the plan, renders nothing)
```
