# ashen_easy GOLDEN — the one-call API

Everything an AI agent needs is on this page. Units: **metres, seconds,
degrees**. Z-up, ground top at `z=0`, `at` is the object's **base**.

**Status (2026-12-28, wave39):** breadth 1,036/1,038 and advanced
118/120 confirmed (A14-2 beauty PASS by Heitik's eye 2026-12-28) (candidate 1,037 = opt-in `pixel_compat=True`,
default off, ~upstream speed — not ≥3×, needs Heitik's ruling to
confirm); **not Blender parity**.
Still NO: real N3060 proof, A18-4 4K60 (gap 1.203×), A20-4 N3060. Courtyard
sequence render 2.586× median wave38 (not ≥3× every scene);
hero RAM default 0.9701× upstream. Full limits: STATUS.md.

Run from the repo root with `PYTHONPATH=contrib` (rendering also needs the
Python that has Ashen Core's deps: moderngl + Pillow, and a display — on a
headless Linux box prefix with `xvfb-run -a`; `check` / `preview` /
`describe` / `help` / `make_scene` need neither GPU nor renderer):

```python
from ashen_easy import check, describe, make_scene, make_video, preview, render_png

spec = {
    "name": "golden", "lighting": "sunset", "ground": "sand", "camera": "hero",
    "items": [
        {"shape": "box", "size": [2.4, 2.4, 0.5], "color": "terracotta"},
        {"shape": "sphere", "radius": 0.7, "at": [0, 0, 0.5], "material": "gold"},
        {"shape": "column", "radius": 0.28, "height": 2.6, "at": [-2.2, 0.8, 0],
         "material": "stone"},
        {"shape": "column", "radius": 0.28, "height": 2.6, "at": [2.2, 0.8, 0],
         "material": "stone"},
        {"shape": "vase", "radius": 0.45, "height": 1.2, "at": [1.6, -0.9, 0],
         "color": "lapis"},
    ],
    "video": {"seconds": 1, "fps": 8, "width": 320, "height": 180, "move": "orbit"},
}
assert check(spec)["ok"], check(spec)
print(preview(spec)["scene_objects"], "objects;", describe(spec)["labels"])
print(render_png(make_scene(spec), "golden.png", 640, 360))
print(make_video(spec, "golden.mp4"))
```

Same thing as a file: `golden_example.py` (29 lines) next to this doc.
Second unseen-scene proof: `golden_unseen_example.py` (30 lines, a
lighthouse film shot written from this doc + CHEAT_SHEET.md only).
Third, wave17: `wave17_easy_film.py` (28 lines, observatory at dusk,
same docs-only rule; renders `proof/wave17_easy_film.png` 960×540 +
`.mp4` 480×270, 8 frames).

## The six calls

| Call | Does | Renders? |
|---|---|---|
| `check(spec)` | Validate. **Never raises** for a bad spec. Returns `{"ok", "errors": [{code, what, where, fix, try_this, message}], "warnings", "items", "video", "film", "shots"}` — every error at once. | No |
| `preview(spec)` | Dry-run summary: item/shape counts, approx bounds, render + video plan. Raises structured `EasyError` if invalid. | No |
| `describe(x)` | Plain dict for a spec, an `EasyScene`, or a built `(scene, camera)`. | No |
| `help()` / `help(topic)` | Cheat sheet text. Topics: `video json errors shapes colors materials lighting cameras textures render scene presets ground film shots moves aspects easings` (singular/plural both work). | No |
| `make_scene(spec)` | One call → real `(Scene, Camera)`. Then `render_png((scene, camera), "shot.png", w, h)`. | Builds only |
| `make_video(spec, out, ...)` | One call → mp4. Returns `{"ok", "out", "frames", "fps", "seconds", "width", "height", "move", "bytes"}`. `dry_run=True` returns the plan only. | Yes |

## Spec forms (all equivalent)

- dict: `{"lighting": "sunset", "ground": "sand", "camera": "hero", "items": [...]}`
- bare item list: `make_scene([{"shape": "sphere"}], lighting="sunset")`
- JSON string: `make_scene('{"items": [{"shape": "sphere"}]}')`
- `.json` path: `make_scene("scene.json")`, `make_video("scene.json", "out.mp4")`
- preset: `{"preset": "studio"}` (`studio|sunset|colonnade|product`)
- overrides: `make_scene(spec, lighting="sunset", camera="low")` merges
  into any spec form (same for `check`/`preview`/`describe`); an
  `EasyScene` also works everywhere a spec does.
- object count is under both `objects` and `scene_objects` in
  `preview`/`describe`, whichever form you pass.

Top-level keys: `name, preset, lighting, ground, ground_size, camera`
(name, or `{"view", "distance", "target", "fov"}`, or `{"eye", "target"}`),
`target, distance, fov, width, height, output, items` (alias `objects`),
`video`, `film`, `shots`.

Item keys: `shape, at, color, material, size, radius, height, width, depth,
tube, rotate, scale, shadow, sides, profile, name, texture, text`.
`scale` is a positive number (uniform) or `[x, y, z]` positive numbers
(per-axis, e.g. `"scale": [1, 0.15, 1]` flattens a sphere into a disc);
`check()` / `preview()` bounds / `make_scene()` / `EasyScene` all accept
both forms.
Shapes: `box cube cylinder cone sphere ball torus ring vase column prism roof`
(+ `text` with `"text": "ASHEN"` for extruded 3D letters).
`texture`: `"brick"|"checker"|"gradient"|"noise"|"solid"`, an image path,
or a `textures.py` object; `color` tints it. Small sphere/cone props
(radius < 0.22) need `"sides": 16` — `check()` says so if you forget.
Materials: `matte plastic glossy metal gold copper silver wood stone clay mirror`
(or a color, or `{"roughness": 0..1, "metallic": .., "grain": .., "reflection": ..}`).
Colors: names (`red terracotta gold sage teal lapis sand stone ...`, full list
via `help("colors")`) or `"#rrggbb"`.
Lighting: `noon morning sunset overcast dramatic studio`.
Cameras: `hero front side back low top close wide` (+ `distance=`, `target=`).

## Video

```python
make_video(spec, "shot.mp4", seconds=2, fps=12, width=640, height=360, move="orbit")
```

- Settings may live in the spec's `"video"` object; arguments override it.
- `move`: any of `still push pull dolly_in dolly_out orbit orbit_left
  orbit_right arc crane_up crane_down rise pan_left pan_right tilt_up
  tilt_down track_left track_right zoom_in zoom_out reveal flyover
  spiral handheld` (`help("moves")`).
- Film words in the spec: `"film": {"shot": "close_up", "move": "push",
  "aspect": "9:16", "seconds": 3, "fps": 24, "subject_height": 1.9}`
  frames `make_scene` and moves `make_video`; `"shots": [{...}, ...]`
  is a timed shot list (`storyboard(spec)`, `plan_video(spec)` dry-run).
  Shots: `extreme_wide wide full medium_wide medium medium_close
  close_up extreme_close over_shoulder top_down low_angle aerial`
  (aliases `ews/ws/long/fs/cowboy/mws/ms/mcu/cu/closeup/ecu/ots/
  over_the_shoulder/birds_eye/hero_shot`). Aspects: `16:9 9:16 1:1 4:5
  4:3 3:2 2.39:1 2.35:1 1.85:1 21:9` + `vertical/shorts/reels/square/
  portrait/cinema/scope/widescreen/academy`. Easings: `linear ease_in
  ease_out ease_in_out smooth`. CLI: `cli_easy.py presets
  shots|moves|aspects|easings`, `cli_easy.py film scene.json`.
- Light caps, enforced with a structured error: **max 1280×720, max 900
  frames**, even width/height, `seconds` in (0, 60], `fps` in [1, 60].
- Needs ffmpeg on PATH + the renderer Python. Missing either → structured
  error saying so; `dry_run=True` still returns the full plan.

## Errors fix themselves

`check()` collects **all** problems in one pass. Raised errors are
`EasyError` (a `ValueError`) with `.code .what .where .fix .try_this` and
`.to_dict()`:

```text
>>> check({"items": [{"shape": "sphre"}]})["errors"][0]["message"]
'items[0]: unknown shape ... Did you mean ...'
>>> make_scene([{"shape": "sphre"}])
EasyError: Unknown shape 'sphre'. Did you mean 'sphere'? Valid shapes: ...
# err.code == "E_UNKNOWN_SHAPE", err.try_this == "sphere"
```

Fix what `fix` says (or paste `try_this`), then re-run `check()`.
`where` names the exact field (`items[0].scale`, `lighting`) and every
error carries all of `code/what/where/fix/try_this/message`.
`fix_spec(spec)` applies close did-you-mean typos for you (unknown key
renamed, unknown shape/color value replaced) and returns
`{"ok", "spec", "applied", "errors", "warnings"}`; it never guesses —
`"lighting": "midnight"` stays an error, it is not made `"morning"`.

## Honest limits

- `make_scene` builds real Ashen Core objects; rendering is Ashen's
  renderer (moderngl). No renderer deps → build/check/preview still work,
  `render_png`/`make_video` raise `E_RENDERER` with the fix.
- Video moves the camera only; object animation lives in `animation.py`.
- This layer wraps Ashen Core; it copies none of it.
- Agent runtime (`agent_runtime.py`) is a rule-grammar parser +
  classical CV — no LLM/vision model. `save_state`/`load_state` are
  Python-API only; a nested render that succeeds before a later
  clause fails still leaves its PNG file (scene rolls back,
  filesystem does not).
- Formats are 39 native import / 38 native export; `.blend`/USDC
  need external Blender/pxr (probe only), FBX ASCII carries texture
  filenames only, and Blender/Autodesk SDK interop is unverified
  (wave37 verified assimp interop only).

## Wave16 — beyond the golden path (opt-in modules)

The six calls above are unchanged. Wave16 adds additive modules
(full map + runnable snippet in CHEAT_SHEET.md §8; each docstring is
its tour, proofs `proof_wave16_*.py`, tests `tests/test_*wave16*.py`):

- `wave16_4k` — 3840×2160 still + 4K60-container sequence. This is the
  one way past `make_video`'s 1280×720 cap: Core renderer +
  `encoder_pipe`, every frame really rendered at 4K, offline (not
  realtime on software GL; `wave16_4k_plan`/`wave16_4k_budget` say so
  in numbers before you commit).
- `wave16_a03_hdri_kelvin` — HDRI world IBL + Kelvin/watt-power lights
  (`hdri_world`, `kelvin_light`, `install(...)` on a renderer).
- `wave16_a06_geometry_nodes` — arbitrary Geometry Nodes graphs,
  field expressions, attributes, budgets (registers into
  `geometry_nodes` on import).
- `wave16_rig_character` + `wave16_a12cloth_character` — 17-bone
  rigged character (IK, shape keys, Action/NLA, pure `evaluate(t)`)
  and a ≥10k-vert XPBD cape simulated on it (Rust core).
- `wave16_a12liquid` — Snell/Fresnel/Beer-Lambert liquid refraction
  for the raster path.
- `wave16_a15_pathtrace_passes` — pathtrace light passes that sum to
  beauty (`reconstruction_error()`), compositor `compose(gains=,
  grade=True)`, multilayer EXR.
- `wave16_a16_linear_graph` — linear RGBA16F GL core, custom
  AOV/cryptomatte grade + bloom in linear, exactly one AgX at the end.
- `wave16_a18_vse` — VSE proxies, effect-strip transitions
  (glow/transform/speed/color/blur/text), timeline+compositor+audio
  `render_compose`.
- `wave16_rust_formats` — Rust binary-STL load/save behind the
  unchanged `formats` API (Python fallback when unbuilt;
  `status()` proves which path served).
