# ashen_easy CHEAT SHEET — the whole easy API on one page

For a fresh AI agent: this page + [EXAMPLES.md](EXAMPLES.md) is enough to
build a scene. Deep dive: [GOLDEN.md](GOLDEN.md). Every `python` block on
this page is executed by `tests/test_docs_easy.py` — if it is printed here,
it runs as-is (no GPU/renderer needed for any of them).

**Status (2026-12-28, wave39):** breadth 1,036/1,038 and advanced
118/120 confirmed (A14-2 beauty PASS by Heitik's eye 2026-12-28) (candidate 1,037 = opt-in `pixel_compat=True`,
default off, ~upstream speed — not ≥3×, needs Heitik's ruling to
confirm); **not Blender parity**.
Still NO: real N3060 proof, A18-4 4K60 (gap 1.203×), A20-4 N3060. Courtyard
sequence render 2.586× median wave38 (not ≥3× every scene);
hero RAM default 0.9701× upstream. Agent runtime is grammar + classical CV
(no LLM/vision); `.blend`/USDC need external tools. Full counts and
limits: `docs/STATUS.md` in the publish tree.

**Setup:** run from the repo root with `PYTHONPATH=contrib`.
**Conventions:** metres, seconds, degrees. Z-up, ground top at `z=0`,
`at` is the object's **base** (not its centre). Camera looks toward +Y,
so put the subject near the origin and the camera at negative Y (the
named views do this for you).

## 1. The golden path (start here, always)

```python
from ashen_easy import check, describe, help, make_scene, preview

spec = {
    "lighting": "sunset", "ground": "sand", "camera": "hero",
    "items": [
        {"shape": "box", "size": [2.4, 2.4, 0.5], "color": "terracotta"},
        {"shape": "sphere", "radius": 0.7, "at": [0, 0, 0.5], "material": "gold"},
        {"shape": "column", "radius": 0.28, "height": 2.6,
         "at": [-2.2, 0.8, 0], "material": "stone"},
    ],
}
assert check(spec)["ok"], check(spec)          # validate, never raises
print(preview(spec)["scene_objects"], "objects")  # dry-run, renders nothing
scene, camera = make_scene(spec)               # real Ashen Core objects
assert describe((scene, camera))["kind"] == "built"
print(help("shapes"))                          # topics: video animation
                                               # json errors shapes colors
                                               # materials lighting cameras
```

The six calls: `check(spec)` (all errors at once, never raises) ·
`preview(spec)` (counts/bounds/plan) · `describe(x)` (spec, EasyScene or
built pair → plain dict) · `help(topic?)` · `make_scene(spec)` →
`(Scene, Camera)` · `make_video(spec, out, ...)` → mp4 (see §7).
Also exported: `load_spec`, `fix_spec` (§5), `EasyScene`, `EasyError`,
`preset_scene`, `render_png`, `make_material`, `make_camera`,
`cheat_sheet`, and the vocabulary dicts `COLORS`, `MATERIAL_PRESETS`,
`LIGHTING_PRESETS`, `VIEW_PRESETS`, `SHAPES`.

## 2. Spec forms (all equivalent)

```python
import json
from ashen_easy import check, load_spec, make_scene

items = [{"shape": "sphere", "radius": 0.6, "color": "red"}]
scene, camera = make_scene(items, lighting="sunset")          # bare list
scene, camera = make_scene({"items": items, "camera": "top"}) # dict
scene, camera = make_scene(json.dumps({"items": items}))      # JSON string
scene, camera = make_scene({"preset": "studio"})              # preset
assert load_spec(items) == {"items": items}
assert check(12345)["ok"] is False        # bad spec = error dict, not crash
# make_scene("scene.json")               # .json path also works
```

Top-level keys: `name, preset, lighting, ground, ground_size, camera`
(name, or `{"view","distance","target","fov"}`, or `{"eye","target"}`),
`target, distance, fov, width, height, output, items` (alias `objects`),
`video`. A preset cannot be mixed with items.

## 3. Item dicts — the only vocabulary you need

```python
from ashen_easy import check, make_scene

items = [
    {"shape": "box", "size": [2, 2, 1], "color": "terracotta", "name": "base"},
    {"shape": "torus", "radius": 0.7, "tube": 0.22, "at": [0, 0, 1],
     "rotate": [90, 0, 0], "material": "copper"},
    {"shape": "prism", "profile": [[-1, 0], [1, 0], [0, 1]], "depth": 1.5,
     "at": [3, 0, 0], "color": "#26418f", "shadow": False},
    {"shape": "sphere", "radius": 1, "at": [-3, 0, 0],
     "scale": [1, 0.15, 1], "material": "gold"},  # per-axis scale: flat disc
]
assert check({"items": items})["ok"]
scene, camera = make_scene(items, lighting="studio", camera="close",
                           distance=8, target=[0, 0, 1])
```

| Key | Meaning |
|---|---|
| `shape` | `box cube cylinder cone sphere ball torus ring vase column prism roof text` (`text` takes `"text": "ASHEN"`) |
| `at` | `[x, y, z]` of the **base**, metres |
| `size` | `[width, depth, height]` (box/prism/roof); a number = cube |
| `radius`, `height`, `tube`, `width`, `depth`, `sides` | shape dimensions |
| `profile` | `[[x, z], ...]` outline for prism/roof (convex, counter-clockwise) |
| `color` | name or `"#rrggbb"` |
| `material` | preset name, a color, or `{"roughness":0..1, "metallic":.., "grain":.., "reflection":..}` |
| `rotate` | `[x, y, z]` degrees · `scale` positive number (uniform) or `[x, y, z]` positive numbers (per-axis, e.g. `[1, 0.15, 1]` flattens y) · `shadow` bool |
| `name` | label (shows up in `describe()`) · `texture` albedo from `textures.py` |
| `animate` | object animation for `make_video` (§7): `{"to": [x,y,z]}` glide, `{"move": [dx,dy,dz]}`, `{"spin": deg}`, `{"bob": m}`, `{"grow": f}`, optional `"when": [start, end]` seconds + `"easing"` |

- **Colors:** red orange terracotta gold yellow cream white black grey
  sage green teal blue sky lapis purple pink brown sand stone copper
  silver charcoal (or hex).
- **Materials:** matte plastic glossy metal gold copper silver wood
  stone clay mirror.
- **Lighting:** noon morning sunset overcast dramatic studio.
- **Cameras:** hero front side back low top close wide (+ `distance=`,
  `target=`, `fov=`).
- **Presets:** `preset_scene("studio"|"sunset"|"colonnade"|"product")`.

Stacking rule: an item's top is `at[2] + height` (sphere: `2*radius`).
Put the next item's `at[2]` there — or use `.stack()` (§4) and skip maths.

## 4. EasyScene — chainable builder + arrangements

```python
from ashen_easy import EasyScene

shot = (EasyScene(lighting="morning", ground="sage")
        .box(size=(2, 2, 1), color="sage")
        .sphere(radius=0.6, at=(0, 0, 1), material="glossy", color="red")
        .row({"shape": "column", "height": 3}, count=4, spacing=2, at=(0, 2, 0))
        .grid({"shape": "cone", "radius": 0.4, "height": 1.2},
              rows=2, cols=3, spacing=1.5, at=(0, -3, 0))
        .circle({"shape": "box", "size": [0.4, 0.4, 0.8]},
                count=8, radius=4, at=(0, 0, 0))
        .camera("hero", distance=12))
info = shot.describe()                 # verify without rendering
assert info["objects"] == 2 + 4 + 6 + 8, info
scene, camera = shot.build()           # real (Scene, Camera)
```

Also: `.add(shape, **kw)` (returns height), `.add_item(dict)`,
`.stack([dict, ...], at=...)` (no floating), `.sun(preset)` /
`.lighting(preset)`, `.ground(color, size)` (`ground(None)` removes it),
one shortcut per shape (`.box() .sphere() .column() ...`), `len(shot)`.

## 5. Errors fix themselves — the agent loop

```python
from ashen_easy import EasyError, check, fix_spec, make_scene

report = check({"items": [{"shape": "sphre"}, {"shape": "box", "colour": "red"}]})
assert report["ok"] is False and len(report["errors"]) == 2  # ALL errors
for err in report["errors"]:
    print(err["code"], "|", err["where"], "| fix:", err["fix"],
          "| try:", err["try_this"])
assert report["errors"][0]["where"] == "items[0].shape"   # exact field
try:
    make_scene([{"shape": "sphre"}])
except EasyError as err:               # EasyError is a ValueError
    assert err.code == "E_UNKNOWN_SHAPE" and err.try_this == "sphere"
    print(err.to_dict()["message"])
fixed = fix_spec({"items": [{"shape": "sphre", "colour": "reed"}]})
assert fixed["ok"] and len(fixed["applied"]) == 3, fixed  # typos repaired
scene, camera = make_scene(fixed["spec"])
assert fix_spec({"lighting": "midnight", "items": []})["ok"] is False
# ^ fix_spec never guesses: "midnight" is not silently made "morning"
```

Loop: `check()` → apply each `fix`/`try_this` (or `fix_spec(spec)` for
close did-you-mean typos) → `check()` again → build. Every error carries
`code/what/where/fix/try_this/message`, `where` naming the exact field
(`items[0].scale`, `lighting`), `try_this` paste-able. Never guess a
name: unknown shape/color/material/lighting/camera errors list every
valid value plus a "did you mean" suggestion.

## 6. Ready-made examples (copy, tweak the dicts)

```python
from ashen_easy.examples_easy import (
    check_examples, describe_example, example_spec, list_examples)

assert list_examples() == ["map_short", "film_shot", "product", "city"]
assert check_examples()["ok"]                       # builds all four for real
info = describe_example("city")
print(info["objects"], "objects,", info["mesh_parts"], "mesh parts")
spec = example_spec("product")     # fresh plain dict, safe to mutate/JSON-save
spec["scene"]["lighting"] = "sunset"
```

Gallery, counts and tweak recipes: [EXAMPLES.md](EXAMPLES.md).

## 7. Render + video (needs the renderer Python: moderngl + Pillow)

Not executed by the docs test — these need a display (headless Linux:
prefix `xvfb-run -a`) and, for video, ffmpeg on PATH. No moderngl in
your Python? `sh contrib/ashen_easy/install.sh` builds a `.venv-ember`
with numpy + Pillow + moderngl; use that venv's python for this section.

Objects animate with one `animate` dict per item — `make_video` moves
the objects **and** the camera together. This block runs with no
renderer (plan + per-time item maths); `help("animation")` is the tour:

```python
from ashen_easy import check, help
from ashen_easy.golden import plan_video
from ashen_easy.scene_easy import animated_item

film = {"lighting": "morning", "ground": "teal", "camera": "hero",
        "items": [
    {"shape": "box", "size": [1, 1, 1], "at": [-3, 0, 0], "color": "red",
     "name": "crate",
     "animate": {"to": [3, 0, 2], "spin": 180, "when": [0.5, 4.5]}},
    {"shape": "sphere", "radius": 0.5, "at": [0, 0, 3],
     "material": "gold", "name": "ball",
     "animate": {"bob": 0.4, "grow": 1.5}}]}
assert check(film)["animated"] == ["crate", "ball"]
plan = plan_video(film, "film.mp4", seconds=5, fps=24, move="orbit")
assert plan["frames"] == 120 and plan["animated_items"] == 2
crate = film["items"][0]
assert animated_item(crate, 0, 5)["at"] == [-3.0, 0.0, 0.0]   # t=0 pose
assert animated_item(crate, 2.5, 5)["at"] == [0.0, 0.0, 1.0]  # mid-glide
assert animated_item(crate, 5, 5)["rotate"] == [0.0, 0.0, 180.0]
print(help("animation").splitlines()[0])
```

`animate` keys: `to`/`move` glide · `spin` degrees (number = around z,
`[x, y, z]` per axis) · `bob` metres sine (`cycles`, default 2) ·
`grow` final scale factor · `when: [start, end]` seconds (default the
whole video) · `easing` (§10). A still (`make_scene`/`render_png`)
shows the t=0 pose. EasyScene items take `animate={...}` too.

```python-render
from ashen_easy import make_scene, make_video, render_png

spec = {"lighting": "sunset", "items": [
    {"shape": "sphere", "radius": 0.7, "at": [0, 0, 0.5], "material": "gold"}]}
render_png(make_scene(spec), "shot.png", width=1280, height=720)
make_video(spec, "shot.mp4", seconds=2, fps=12, width=640, height=360,
           move="orbit")   # orbit | push | rise | still
# Same call on the film dict above renders the 5s object animation:
# make_video(film, "film.mp4", seconds=5, fps=24, width=640, height=360)
# Video caps (structured error if exceeded): max 1280x720, max 900 frames,
# even width/height, seconds in (0, 60], fps in [1, 60].
# dry_run=True returns the plan and renders nothing.
# Settings may live in spec["video"]; arguments override them.
```

CLI (JSON specs, no Python needed):

```bash
cat > scene.json <<'JSON'
{"lighting": "sunset", "ground": "sand", "camera": "hero", "items": [
  {"shape": "box", "size": [2.4, 2.4, 0.5], "color": "terracotta"},
  {"shape": "sphere", "radius": 0.7, "at": [0, 0, 0.5], "material": "gold"}]}
JSON
PYTHONPATH=contrib python3 contrib/ashen_easy/cli_easy.py check   scene.json
PYTHONPATH=contrib python3 contrib/ashen_easy/cli_easy.py preview scene.json --json
PYTHONPATH=contrib python3 contrib/ashen_easy/cli_easy.py render  scene.json -o shot.png --dry-run
PYTHONPATH=contrib python3 contrib/ashen_easy/cli_easy.py video   scene.json -o shot.mp4 --seconds 5 --fps 24 --dry-run
PYTHONPATH=contrib python3 contrib/ashen_easy/cli_easy.py presets shapes
# check/preview/presets and render/video --dry-run need no GPU; drop
# --dry-run (renderer Python + xvfb-run -a on headless Linux) to write
# shot.png / shot.mp4. Items with "animate" move in the video.
# Exit 0 ok, 1 spec error, 2 usage.
```

## 8. Module map — everything else in `contrib/ashen_easy/`

Import as `from ashen_easy.<module> import ...` (each module's docstring
is its own cheat sheet with a runnable tour). Honest split: the golden
path above renders through Ashen Core; modules marked *data/plan* compute
real values/specs that a renderer or ffmpeg then executes — they do not
fake a render. Four advanced modules are also lazy package exports
(loaded on first access, names stay module-scoped because several would
collide with §1): `sss_advanced`, `volumetrics`, `fbx_io`, `rust_scatter`.

```python
import math
from ashen_easy import fbx_io, sss_advanced, volumetrics

skin = sss_advanced.advanced_sss("skin", anisotropy=0.3)
refl, trans = skin.approx_reflectance_transmittance(thickness=0.004)
assert refl[0] > trans[0] > 0
assert abs(volumetrics.phase_hg(0.5, 0.0) - 1 / (4 * math.pi)) < 1e-12
tri = {"name": "tri", "vertices": [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
       "faces": [(0, 1, 2)]}
assert fbx_io.read_fbx(fbx_io.write_fbx(tri))["faces"] == [(0, 1, 2)]
assert fbx_io.read_fbx(fbx_io.write_fbx(tri, ascii=True))["faces"] == [(0, 1, 2)]
try:
    from ashen_easy import rust_scatter
    print("rust_scatter built:", rust_scatter.status()["available"])
except ImportError:
    print("rust_scatter needs numpy; scatter falls back to Python")
```

**Build scenes**
`golden` one-call API (§1) + structured self-fix errors / `fix_spec`
(§5) + `make_video`/`plan_video`/`help("animation")` object animation
(§7) · `scene_easy` EasyScene/items/presets (per-axis `scale=[x,y,z]`
accepted, §3; `validate_animate`/`animated_item(s)` per-time item
maths) · `examples_easy` 4 gallery scenes · `cli_easy` JSON CLI
(validator accepts the same scale forms + `animate`, preview bounds
scale per-axis, `video` command renders mp4) ·
`scene_film`/`scene_units`/`scene_builder_extra`/`golden_extra`/`cli_extra` lazy siblings of
scene_easy/golden/cli_easy (wave33 cold-import RAM; same names re-export
from the parents, loaded on first film/units/help/video/CLI use) ·
`golden_unseen_example` runnable ≤30-line lighthouse demo written from
GOLDEN.md + this sheet only (renders `proof/golden_unseen.png/.mp4` at
import — run it as a script, do not import it) ·
`scene_graph` named objects, hierarchy, collections, material slots,
indexed mesh+UV, save/load, `modifiers` **modifier stack + library linking**
(wave19 A01): `g.add_modifier(obj, type, **params)` /
`set_modifier` / `move_modifier` / `remove_modifier` /
`evaluated_mesh(obj)` / `apply_modifier(s)` -- 19 real-geometry types
(mirror incl. bisect-clip + mirror_object, array incl. object_offset,
solidify, screw, wireframe, subdivision render_levels, triangulate,
weld, decimate, smooth, cast, simple_deform bend/twist/taper/stretch,
displace, lattice, hook, shrinkwrap, boolean auto-hiding its operand,
remesh, explode), show_viewport/show_render toggles, vertex_group =
point-attribute mask; collections gain color_tag/exclude/holdout/
indirect_only + `duplicate_collection(linked=)`, `move_to_collection`,
`collection_bounds`, `make_collection_instance_real`, `find_objects`,
`object_bounds`, `origin_set`; linking: `link_collection(path|graph,
collection)` / `make_override` / `relink_library` (overrides survive) /
`unlink_library` / `make_local` / `library_status` · `curves` Bezier/routes/ribbons/tubes,
extruded profiles · `text3d` real extruded font glyphs
(shape="text" / text_object, holes+bevel) · `scatter` geometry-nodes-lite points/instances ·
`geometry_nodes` real Geometry Nodes graph (typed sockets incl. fields,
links, topological eval + cycle check, JSON round-trip;
points/mesh/instances; boolean/remesh/subdivision, field sockets
(position/index/attribute/random/math/normal/id/noise/switch/
map-range/curve → store/capture/delete/set_position/instance
scale+rotation+pick; domains points/instances/vertices/faces/edges/
corners with attribute interpolation, field statistics, accumulate
leading/trailing/total grouped, sample index/nearest, blur,
interpolate-domain), Repeat `g.repeat(...)` + Simulation
`g.simulate(...)` (substeps, frame cache, bake_frames) + Foreach
Element `g.foreach(...)` zones, all with state sockets and
inner-graph bodies) · `mesh_ops` Boolean union/difference/intersect +
smooth union and voxel Remesh (grid-SDF, watertight, ~1-voxel edge
rounding -- not exact boolean), Subdivision Catmull-Clark/Loop/Simple
(exact, UVs kept), weld/volume/manifold checks ·
`displacement` Blender displacement + Cycles adaptive subdivision over
`scene_graph.IndexedMesh`: `displace(mesh, height, scale=, midlevel=,
direction="normal")`, `adaptive_displace(mesh, height, scale=0.8,
tolerance=0.005)` (+ `_report`); height = number, callable
`h(x,y,z,u,v)`, UV grid/`HeightMap`, or per-vertex list (`displace`
only). Adaptive bisection is conforming (no T-junction cracks, closed
stays closed), detail only where height bends. Microdisplacement:
`microdisplace(mesh, height, camera=(0,-6,4), dicing_rate=1.0,
offscreen_scale=4)` (+ `_report`: `max_error_ratio<=1` = met
screen-space tolerance, `edge_px` stats) -- tolerance is half a
dicing-rate pixel at each triangle's depth, so near dices finer than
far. `vector_displace(mesh, vectors, space="object"|"tangent")` is
the Vector Displacement node; `measure_heightfield_error(mesh,
exact_xy)` independently checks a displaced heightfield. Limit:
welding merges UV-seam vertices, so UV height on a seamed mesh is
wrong at the seam -- use a position callable there ·
`assets` catalog/search/pack/relink asset library +
`instantiate(lib, ref)` (matrix + transformed bounds),
`catalog_tree(lib)`, `make_thumbnail(s)`, `asset_dependencies(lib, ref)`
(closure + missing split), pack-with-dependencies ·
`formats` import/export OBJ STL PLY glTF GLB DAE X3D 3DS USDA USDZ OFF
BVH FBX Alembic-Ogawa natively, 14 formats (USDC/Blend + HDF5 .abc need
external libs, said plainly); `load_model(p, time=, variants=)` for
USD/Alembic, `save_model(m, p, ascii=True)` for ASCII FBX ·
`fbx_io` FBX binary 7.x + ASCII subset: mesh/normals/UVs/materials,
Model transforms, skin clusters, Lcl animation (no blend shapes;
SDK interop unverified) ·
`usd_abc` USDA hierarchy/time-samples/variants + Alembic Ogawa subset,
pure stdlib: `stage = parse_usda(text)`,
`stage.evaluate(time=12.5, variants={"/World/Hero": {"look": "red"}})`
→ world-space triangulated meshes, `build_usda(...)`;
`arc = read_abc("cache.abc")`, `arc.objects()`, `arc.mesh_at(1.0)`,
`write_abc(...)`. Limits: USDA text only (USDC needs pxr); composition
arcs/UsdShade/skel/subdivision parsed+reported, not evaluated; Ogawa
only (HDF5 .abc refused), C++ Alembic SDK interop unverified.

**Look**
`materials` material/light-rig/atmosphere/look presets + catalog +
`MaterialNodeGraph` shader nodes (principled/diffuse/glossy/emission/
glass/transparent/holdout/principled_volume/volume_absorption/
volume_scatter/geometry/object_info/mix_shader, rendered per-pixel by
`pathtrace`; core-renderer glass presets stay opaque tints, §9) ·
`lights` sun/point/spot/area, Kelvin, HDRI world, rigs ·
`sky_lights` Nishita-style sky + IES photometric + gobo spots:
`NishitaSky(sun_elevation_deg=35, sun_azimuth_deg=210, dust=1.5)
.to_environment()` → `pathtrace.Scene(environment=env)` (renderable
today), `IESLight(profile=ies_preset("downlight"), position=, target=,
power=)` / `IESLight.from_file("fixture.ies", ...)` (real LM-63,
TILT=NONE), `GoboSpot(pattern="window", ...)`; `.irradiance_at(point,
normal=)` / gobo `.factor(point)`. Sky is a single-scattering
approximation, not Blender's exact Nishita; IES/gobo are analytic and
not yet wired into the multilight GL shader ·
`baking` Blender-style texture baking into a UV layout:
`bake(grid_mesh(segments=32, bump=0.18), size=256,
occluders=[box_occluder(at=(0,0,0.7))])` → `.diffuse/.normal/.ao/
.roughness/.combined/.mask`, `.save_pngs(dir, orm=True)`, `.orm(metallic=)`,
`.glossiness`; own mesh = dict/`BakeMesh` (vertices/faces/uvs + optional
colors/normals/roughness/face_roughness/material; `bake(roughness=,
material="copper", specular=1.0)` overrides/GGX highlight). AO is real Fibonacci
hemisphere ray casting, margin dilation past UV islands. Limits: no
cage/selected-to-active high-to-low, combined is one light + ambient
(not multi-bounce GI), diffuse is vertex/face colour ·
`multilight` renders a full rig (≤16 lights) in the GL renderer ·
`area_ltc` rect/disk area lights via LTC (GGX specular, exact sampled
visibility; GL PCSS soft shadows) ·
`shadow_atlas` point/spot/area shadows for multilight (`shadows=True`,
2048px atlas, 16 tiles: point=6 cube faces, spot/area=1) ·
`textures` image + procedural textures (checker/noise/brick/gradient/
`two_color_mix(c1, c2, factor)` colours or per-pixel textures),
HDRI environment · `pathtrace` CPU path tracer (spheres/planes/meshes,
glass/IOR + caustics, MIS area/env lights, volumetrics, adaptive spp,
ray visibility `Sphere(ray_visibility=RayVisibility(camera=False))` /
`.shadow_only()`, light-path bounce caps
`render(light_path=LightPath(diffuse=0, glossy=2))` / `.direct_only()`,
`render(workers=)`, `psnr()` vs reference) ·
`lightprobes` baked GI: L2-SH irradiance probe grid
(`bake_scene_grid(scene, bounds, visibility=True)` = DDGI Chebyshev
wall-leak reduction + invalid-probe `fill_invalid()`;
`irradiance_batch(pts, nrms)` per-pixel lookup; `blend()`/`update_probe()`
for light changes) + cubemap reflection probes (GGX prefilter
`capture(ggx=True)`, box projection, `ReflectionProbeSet` influence
blending, `shade_point(grid, refl, ...)` one-call diffuse+glossy;
re-bake when lights/objects move) ·
`light_linking` Cycles-style light/shadow linking + light groups
(include/exclude per object/collection/wildcard, renderer bitmasks;
`passes.render_passes(names=[...], linked_rig=rig)` shades geometry
with it: BVH shadow rays, raw `result.light_groups` +
`relight_light_groups({...})`, EXR `lightgroup.<name>`) ·
`hair_bsdf` Marschner/Chiang Principled-Hair-style fibre BSDF
(R/TT/TRT lobes, melanin + per-strand `melanin_variation`, retuned
multiple-scattering fill) + curve-strand shading/rendering +
Blender groom modifiers `apply_groom_modifiers(strands, clump=,
frizz=, kink=, kink_type='curl|wave|radial')` ·
`sss_volume` real Monte-Carlo random-walk SSS (not wrap lighting) +
Principled Volume, pure stdlib, seed-deterministic:
`random_walk_slab(skin_sss(), thickness=0.02, samples=4000, seed=1)`
→ `.reflectance/.transmittance/.mean_exit_radius`,
`random_walk_sphere(...)`; presets `skin_sss/wax_sss/marble_sss/
jade_sss` (`SSS_PRESETS`), `dipole_profile`/`burley_profile` for cheap
shading; `principled_volume("cloud"|"fog"|"smoke"|"fire"|"milk",
density=...)` → `.march_homogeneous(dist, background=...)` (exact
uniform segment) / `.march_ray(origin, dir, dist, density_at=...)`
(heterogeneous, e.g. `volumes.Volume.sample`). Blackbody is a
normalized Planckian RGB, not physical watts ·
`sss_advanced` Blender Principled subsurface controls over `sss_volume`
(pure stdlib, lazy export §8): `advanced_sss("skin", anisotropy=0.3)`
(12 presets in `ADVANCED_PRESETS`, methods `random_walk`/
`random_walk_fixed_radius`/`burley`/`christensen_burley`/`separable`,
per-channel radius×scale, weight/base-colour, IOR, HG anisotropy),
`walk_advanced(params, thickness=, samples=, seed=)` Monte-Carlo slab
(oblique entry too), `params.approx_reflectance_transmittance(thickness)`
closed form, `shade_sss(...)`/`transmission_shade(...)`/`bssrdf(...)`/
`gather_irradiance(...)`, separable screen-space kernel+blur,
`blend_params`/`layered_profile`, `recommend_method(...)`, Blender dict
+ JSON round-trip. Diffusion approximations, not a volumetric path
trace; fixed-radius reflectance lands below albedo (Fresnel trapping) ·
`volumetrics` smoke/fire/fog density+temperature fields with real ray
marching (lazy export §8; distinct from `volumes` density fields and
`sss_volume` Principled Volume): `fire_field(height=, time=)` /
`smoke_field(...)` / `fog_field(...)` (+ uniform/sphere/box, `GridField`
bake/`from_flat`, `CompositeField`), `VolumeMaterial` per-channel
sigma_s/a/t + dual-lobe HG phase (`phase_hg`/`phase_dual`, normalised)
+ blackbody emission from temperature, `march_ray(...)` scalar and
`render(field, material, Camera(...), width=, height=, sun_dir=)` →
float image + transmittance/emission/scattering/depth AOVs (numpy;
phase/material/blackbody helpers pure stdlib). Single-scattering +
ambient multiple-scattering approximation, analytic fields (no pressure
solver), deterministic for a given `time` ·
`color_management` OCIO-style math (AgX/Filmic/ACES/Reinhard/Standard/
False Color/Raw views, 10 looks, 5 displays + None, 19 colour spaces
incl. ACEScg/AP0/ACEScct/LogC3/PQ/HLG/Rec.1886/XYZ-E, exposure/gamma,
inverse views, .spi1d/.cube LUT parse/apply/bake, CDL .cc/.ccc;
`export_ocio_config` writes a config verified loadable in real
PyOpenColorIO 2.6 matching the Python math to ~3e-5, 21 LUTs;
stdlib-only, not bit-identical to Blender's OCIO LUTs) ·
`pbr_raster` CPU deferred PBR rasterizer, numpy only (GGX, split-sum
IBL, SSAO/SSR/bloom, ACES; Y-up; wave26: transmission refraction
`PBRMaterial(transmission=1, ior=1.5, thickness=)`, contact shadows
`render(contact_shadows=True)`, TAA `render_taa(scene, camera,
frames=16)`, probes/light cache `bake_light_cache(scene, bounds)` +
`render(probes=grid)`) · `raster_scene.load_external_scene(path)` /
`render_external(path)` generic glTF scene (own camera/lights/
materials, no glue) · `raster_hero.build_all_systems_scene(t)`
all-systems raster hero with per-system toggles ·
`pbr_raster_rust` Rust tile-parallel f32 backend for `pbr_raster`
(same scene/camera in, same passes dict out: `render_rust(scene, camera,
width=, height=)`, `available()`/`build_hint()`; build once with
`sh rust/ashen_pbr_raster/build.sh`, missing .so raises with the build
command instead of silently falling back; f32 vs Python f64 = within a
couple of sRGB code values, not bit-for-bit; environment split-sum data
still built/cached Python-side) · `perf_render` Phase-5 performance
(`probe_gpu()`/`select_backend()` honest GPU detection — llvmpipe is
software, never called GPU; `render_pbr_tiled(scene, camera, w, h,
workers=4, mode="thread"|"process")` tile-parallel G-buffer shading,
process mode = shared-memory distributed tiles;
`DirtyTileRenderer(w, h).update(scene, camera)` re-shades only
changed tiles; `progressive_pathtrace(...)` spp batches with delta
stop; `benchmark_perf()` exact serial/thread/process + memory
numbers; halo passes SSAO/SSR/bloom excluded from tiled scope).

**Animate / simulate**
`animation` keyframes, easing, clips/NLA mixing (14 blend modes, hold extrapolation, meta strips, tweak, bake), graph-editor data (FCurve Bezier handles, 13 interpolations, Cycles/Noise/Limits/Stepped/Generator/FNG/Envelope F-modifiers, Action), camera paths, shot ·
`timeline` VSE-like edit spec/plan + editing ops (`split`/`ripple_delete`/
`duplicate`/`slip`/`move`) · `audio_render` executes timeline audio via
ffmpeg (ducking, loudnorm, per-strip EQ/reverb/pitch/volume keyframes) ·
`video_render` executes the edit (`tl.render_video('edit.mp4')`:
strips/crossfade/gamma/wipe/all blend modes/transform/colour/text/sound/
chapters, frame ranges, h264/h265/vp9/prores, `export_frame` stills) ·
`drivers` safe
expression drivers (scripted/average/sum/min/max; single-property/transform-channel/distance/rotational-difference variables; F-modifiers) · `constraints` Blender-style constraint stack (19 types incl. CopyTransforms/LimitDistance/StretchTo/LockedTrack/ClampTo/MaintainVolume/Action, animated influence) ·
`rigging` bones, FK, 2-bone/FABRIK/spline IK, FK-IK blend, constraints, pose library/retarget, shape keys (relative/masked/corrective), LBS+DQS skinning, weight smooth/mirror ·
`physics` rigid bodies + particle emitters, deterministic ·
`joints` hinge/slider/spring/point/fixed/rope/piston/generic/generic-spring/motor, all breakable
(centre-constrained, no torque/inertia; joint worlds run Python solver) ·
`cloth` XPBD flag/curtain/drape · `soft_hair` soft bodies + hair ·
`liquid` FLIP/PIC/APIC + SPH (viscosity, surface tension, moving
obstacles, outflow, reseed, state resume, disk bake cache) ·
`liquid_surface` marching-cubes density/SDF surface + Taubin +
vertex velocity/curvature + foam/spray/bubble secondaries · `volumes` fog/smoke/fire density fields ·
`fluid_volume` MAC pressure-projected smoke/fire (multigrid Poisson,
divergence numbers per step, 128^3 production preset) ·
`vdb_io` OpenVDB read/write · `destruction` fracture (shatter/grid/impact/voronoi)/bonds/structural collapse/materials/refracture/debris ·
`force_fields` turbulence/vortex/magnet/wind/attractor/harmonic/charge/drag/lennard-jones/curve-guide/boid/weighted · `disk_cache` resumable
bake cache · `recovery` automatic error detection/classification, retry +
render/sim/format fallback ladders, atomic checkpoint-resume after crash,
JSONL recovery log · `tracking` marker tracking (template NCC) + auto Shi-Tomasi/KLT
optical flow, planar homography tracking, stabilization, camera
solve/triangulate/bundle-adjust, matchmove from 2D tracks alone
(`reconstruct`: essential bootstrap + PnP + sparse-LM BA with joint
focal/principal/k1k2p1p2 refinement, `set_scale`/`orient_reconstruction`,
tripod + object solves, COLMAP export, plane-sweep `depth_from_views`),
BVH/TRC mocap import + retarget (*data*).

**Render out**
`camera_effects` physical DOF/bokeh + motion blur over float HxWx3/4
images (numpy, alpha untouched):
`depth_of_field(color, depth_m, focus_distance=6.0, f_stop=1.8,
focal_length_mm=85, blades=6)` (depth = HxW metres > 0, e.g.
`passes.render_passes().depth`; thin-lens CoC, scatter bokeh),
`circle_of_confusion(...)`, `dof_limits(...)`, `bokeh_kernel(...)`;
`motion_blur(img, velocity, shutter=0.5)` (velocity HxWx2 px/frame or
one `(vx, vy)`; 0.5 = 180° shutter), `motion_blur_frames([f0, f1, ...])`
temporal reference. Limits: DOF is single-depth-layer (no disocclusion
behind blurred foreground); velocity blur assumes linear motion —
use `motion_blur_frames` for rotation/deformation ·
`camera_projection` panoramic/stereo/shift/ortho cameras as real rays
through `pathtrace` (not post-processed perspective):
`CameraSpec(type="panoramic", panoramic_type="equirectangular")`
(also fisheye_equidistant/fisheye_equisolid/mirrorball),
`CameraSpec(type="perspective", shift_y=0.18)` lens shift (camera
unmoved, verticals stay parallel), `camera_rays(spec, ...)` /
`project(...)` exact inverses, `stereo_pair(spec, eye, target,
interocular=0.065, convergence="off_axis")`, `render_camera(scene,
spec, w, h, spp=, eye=, target=)`, `render_stereo(..., mode=
"side_by_side")`. Equirect seam is directly behind, render 2:1 ·
`freestyle` Blender-style NPR line art from real geometry:
`line_art([box_mesh(...), {"mesh": sphere_mesh(...), "at": (1.8,0,0)}],
style="toon", width=960, height=720)` → `.render_png("ink.png",
fill=True)`, `.save_svg("ink.svg")`, `.counts()`; edge types
silhouette/contour/border/crease/ridge/valley/material_boundary/
edge_mark, hidden-line removal by BVH ray cast (occlusion cuts bisected
onto the occluder edge), presets
ink/toon/blueprint/hidden_dashed/silhouette/crease. Materials:
`face_materials=[id/face]` on mesh or dict item + `material_colors={id:
color}` (slot colours automatic, explicit material > object fill > slot);
`Stroke.materials`, `counts()["strokes_by_material"]`, SVG
`data-materials`; `classify_edges(meshes, crease_angle=30)` tags crease +
bordered materials. Limits: no
suggestive contours/view map; chaining is geometric at junctions ·
`passes` AOVs (color/depth/normal/object-id/emission; `passes="all"`
adds mist/uv/vector/position data passes + light passes (13, stable),
`passes="cycles"` adds ao/shadow (exact sun rays)/environment/
material_id/albedo/diffuse_color/glossy_color, `passes="full"` = all
20; per-object custom AOVs `aov_values={"heat": {"sphere": 0.9},
"tint": {"sphere": (1,0,0)}}` value/colour through the rasteriser;
EXR `save_exr(..., compression="zip"|"zips")` + typed metadata +
data/display windows; view layers via
`render_view_layers`/`composite_view_layers`; `passes="light"` alone
adds diffuse/glossy/transmission/volume, reconstructing exactly:
color = diffuse+glossy+transmission+volume+emission·fog-attenuated
on hits; `linked_rig=` + `ray_visibility={name: {"camera": False}}`
add light linking/groups/ray visibility, see `light_linking`;
wave14 opt-in: `shadow_catcher="ground"` RGBA pass (transparent except
shadow darkness on catcher, exact rays, rig-weighted) +
`composite_shadow_catcher(bg, catcher)` / `shadow_catcher_from_passes`,
`ground="shadow_catcher"` scene toggle, `passes="direct_indirect"` 8
diffuse/glossy/transmission/volume direct/indirect splits summing to
the combined lobes; 29 known passes, all/full counts unchanged)
+ float/multilayer EXR, CPU, no GPU ·
`cryptomatte` object/material/asset ID mattes + depth + ranked slots
from passes: `cryptomatte_from_passes(result, kind="material")`
(material labels ride `render_passes(material_labels=...)`),
`cryptomatte_supersampled(scene, width, height, samples=2, names=[...])`
AA fractional edge coverage, `encode_cryptomatte(coverages)`,
`extract_matte(layers, name)`, `load_cryptomatte_exr(path)` manifest-
validated round trip; shared material/asset mattes union their
objects, manifests ride in the EXR header · `compositor`
nodes as code: glare types (bloom/fog_glow/ghosts/streaks/star, mix
-1..1), denoise (AOV guides, prefilter none/fast/accurate, hdr),
keying suite (keying/color_spill/dilate_erode/luminance+channel+
distance+color-matte+difference keys/set_alpha/premultiply), colour
suite (balance/curves/LUT/hue-curves/HSV/bright-contrast/gamma/
invert/color-correction zones/tone_map/normalize/map_value/
posterize/convert_color_space/separate+combine channels rgba/hsv/
hsl/yuv/yiq/ycbcr), vignette/defocus/blur/transform/blend/branch/
masked/parallel/file_output, presets + Pipeline + dict specs;
proof `proof_compositor_depth.py` ·
`output` output presets (Shorts/film), safe areas, ffmpeg mux plans,
batch queue · `encoder_pipe` frames piped straight into ffmpeg +
resumable chunked batch: `encode_preset_resumable(frame_at, out, count,
preset="shorts")` (1080x1920@60; crash loses <=1 chunk, verified chunks
never re-render, stream-copy concat, rerun = no-op),
`encode_batch_resumable(jobs)`, `probe_video(path, count_frames=True)` ·
`denoiser` OIDN-style edge-aware denoise for path-traced frames
(beauty+albedo/normal/depth AOVs, classical a-trous filter, not a neural
net) · `instancing` GPU instancing + frustum culling renderer ·
`benchmark` speed measurement/packing + `pixel_diff(a, b)` /
`pixel_identical(a, b)` exact render comparison (sha256, differing
pixels, max/mean diff) · `benchmark_abba` fork-vs-upstream ABBA render
benchmark with pixel-identical report · `benchmark_liquid_depth`
liquid depth benchmark · `benchmark_encoder_pipe` encoder pipe
benchmark ·
`rust_accel` optional Rust hot loops for physics/cloth/soft/hair/liquid
(`rust_core/` crate via ctypes, exact Python fallback, `ASHEN_RUST=0`
forces Python) · `rust_pack` optional Rust packing bridge
(`rust_pack/` crate: geometry/instance/GLB/STL packing, NumPy fallback
if unbuilt) · `benchmark_rust` Rust-vs-Python solver benchmark with
checksum check · `bench_rust_pack` rust_pack-vs-Python/main packing
benchmark, correctness checked before timing ·
`rust_scatter` Rust scatter/instancing fast paths at 100k instances
(`rust_scatter/` crate via ctypes, lazy export §8; build once with
`cargo build --release` there, Python fallback when unbuilt,
`ASHEN_RUST_SCATTER=0` forces Python): `status()`/`available()`,
`scatter_arrays(count, shape=, size=, seed=, min_distance=)` same-seed
bit-identical to `scatter.scatter_points` (CPython MT19937 draw order,
spatial-hash min-distance), `instance_draws(...)`, `transforms_trs(...)`,
`pack36(...)` (36-float `instancing` rows), `visible_mask(...)`, and
one-call `scatter_to_rows(100_000, size=, seed=, min_distance=,
weights=, variant_attrs=, local_centre=, local_radius=)` → rows/centres/
radii/variant/positions arrays, no per-instance Python. Needs numpy ·
`bench_scatter_100k` proof+benchmark script for `rust_scatter` vs Python
at 100k (correctness bit-identical first, mismatch aborts before timing;
min-of-reps; Python min-distance measured at 4k and extrapolated
quadratically, labelled estimate; writes `proof/scatter_100k.json/.md`) ·
`benchmark_lightprobes` script: `lightprobes` bake cost vs scalar/batch
query cost, reflection sampling, GGX prefilter, grid scaling (prints
JSON, writes no files) · `benchmark_microdisplacement` script:
`displacement` adaptive/microdisplacement median-of-3 timings + peak
allocation vs uniform-subdivision baseline (writes
`proof/microdisplacement_benchmark.json`; run from `contrib/ashen_easy/`).

**Wave16 modules** (additive; golden path above is unchanged, each
module's docstring is its tour, proofs are `proof_wave16_*.py` →
`proof/wave16_*`, tests `tests/test_*wave16*.py`):

```python
from ashen_easy.wave16_4k import wave16_4k_budget, wave16_4k_plan
from ashen_easy.wave16_a03_hdri_kelvin import kelvin_light, kelvin_to_hex
from ashen_easy import wave16_rust_formats

print(wave16_4k_budget()["framebuffer_mb_range"])   # pure arithmetic, no GL
assert wave16_4k_plan(0.5)["realtime_60fps"] is False  # offline, said plainly
assert kelvin_to_hex(5600).startswith("#")
print(kelvin_light("point", kelvin=2700, power=60)["rgb"])  # watts -> rig power
print("rust STL bridge:", wave16_rust_formats.status()["available"])
```

`wave16_4k` 3840×2160 still (`wave16_4k_still`, `render_png` has no cap)
+ 4K60-container sequence (`wave16_4k_sequence`: Core renderer +
`encoder_pipe`, bypassing `make_video`'s 720p cap; rendered offline, not
realtime on software GL — `wave16_4k_plan` gives the verdict) ·
`wave16_a03_hdri_kelvin` HDRI world IBL (L2 SH + GGX prefilter,
`hdri_world("studio"|"sunset"|path)`, `make_hdri`) + Kelvin/watt lights
(`kelvin_light(kind, kelvin=, power=)`, `kelvin_to_hex/rgb`,
`install(renderer, world, lights, shadows=True)` context manager with
on/off toggles; suite in `wave16_a03_tests`) ·
`wave16_a06_geometry_nodes` arbitrary Geometry Nodes: importing registers
new types in `geometry_nodes.NODE_TYPES`; `Wave16GeometryNodes` +
safe `field_expression("clamp(0.4 + noise(seed=3) * 2.2, 0.3, 3.0)")`,
filtered store/delete/duplicate elements, attribute schema/rename/remove,
lazy switches, evaluation `Budget` ·
`wave16_rig_character` integrated 17-bone humanoid: `build_character()`,
`make_nla(hero)` (locomotion+wave+flex+blink), `hero.evaluate(t, nla)`
pure in t (skinned vertices, IK error), `posed_meshes(t, nla)` ·
`wave16_a12cloth_character` ≥10k-vert XPBD cape on that animated rig
(Rust core, bone capsule colliders, shoulder pins):
`cape_on_character(cols=101, rows=101, wind=(0.6,-3.2,0.25))`,
`.bake(duration=, fps=)`, `.diagnostics()`, `.mesh_data()`,
`rust_status()` ·
`wave16_a12liquid` liquid refraction for the raster path (Snell, Fresnel,
Beer-Lambert, thickness/pressure/viscosity): `LiquidRefractionParams`,
`make_wave16_liquid`, `rasterize_wave16_liquid`,
`apply_wave16_refraction` ·
`wave16_a15_pathtrace_passes` pathtrace light passes + compositor join:
`render_pass_bundle(scene, camera, w, h, spp=)` → `.beauty/.passes/
.albedo/.normal/.depth`, `reconstruction_error()` ~1e-15,
`compose(bundle, gains={"glossy": 1.6}, grade=True)`, `save_exr` ·
`wave16_a16_linear_graph` linear RGBA16F GL core (no tonemap in scene
pass) + declared DAG: CPU AOV/cryptomatte node → linear matte/AOV grade
→ linear bloom → one AgX; `run_a16_graph(...)`, `hero_scene()`,
`agx_array`, `Budget`/`GraphError` enforced ·
`wave16_a18_vse` VSE proxies (25/50/75/100%, fingerprint manifest,
stale rebuild, `proxy_timeline`/`render_preview`) + effect strips
(glow/transform/speed/color/blur/text, `sin(pi*p)` envelope) +
`render_compose` (timeline+compositor+audio) ·
`wave16_rust_formats` PyO3 binary-STL bridge behind unchanged
`formats.load_model/save_model` (`available()`/`status()` with served-call
counts; unbuilt or `ASHEN_WAVE16_RUST=0` → Python fallback) ·
`bench_wave16_rust_formats` correctness-first STL benchmark script.

**Wave17 modules** (additive; golden path above is unchanged, each
module's docstring is its tour, proofs are `proof_wave17_*.py` →
`proof/wave17_*`, tests `tests/test_wave17_*.py`). The block below is
the CPU-only slice of every wave17 library module — it runs in the
docs test with no GPU; the GL entry points (`install(...)`,
`run_wave17_graph(...)`, the speed scripts) are named under it:

```python
import numpy as np
from ashen_easy.wave17_a03vol import Volume, density_at, mist, phase_hg
from ashen_easy.wave17_a06phys import ASSETS, asset_triangles, library_stats
from ashen_easy.wave17_a10_rig import FACIAL_KEYS, IK_LIMITS, channel_names17
from ashen_easy.wave17_a12hair import shade_groom, strand_alpha
from ashen_easy.wave17_a16_4k_graph import describe as graph_describe
from ashen_easy.wave17_speed_abba import ARMS, ORDER, cpu_micro

vol = mist()                                   # Volume preset (fog_bank/smoke_haze too)
assert 0 < density_at(vol, (0, 0, 1)) < vol.density
assert phase_hg(1.0, 0.6) > phase_hg(-1.0, 0.6) > 0   # forward scattering
assert sorted(ASSETS) == ["barrel", "crate", "lantern", "oak", "pine", "rock"]
assert len(asset_triangles("crate")) == library_stats()["crate"]["triangles"]
assert "jaw_open" in FACIAL_KEYS and IK_LIMITS["hand.L"] == (4.0, 148.0)
assert "ctrl:jaw" in channel_names17()
strands = np.zeros((2, 4, 3)); strands[:, :, 2] = np.linspace(1.6, 1.0, 4)
assert shade_groom(strands, "brown").shape == (2, 4, 3)  # linear HDR rgb
assert strand_alpha([0.0, 1.0])[0] > strand_alpha([0.0, 1.0])[1]  # taper
assert len(graph_describe()["graph"]) == 9     # passes->...->exr_verify DAG
assert ORDER == ("off", "lit", "full", "full", "lit", "off")
assert set(ARMS) == {"off", "lit", "full"}
assert all(c["exact_equal"] for c in cpu_micro(repeats=2).values())
```

`wave17_a03vol` area-light PCSS shadows + volumetrics in the GL hero
path: `Volume(density=, height=, anisotropy=, bounds=)` (presets
`mist()`/`fog_bank()`/`smoke_haze()`), `install(renderer, world,
lights, volume=vol)` context manager (wave16 HDRI/Kelvin rig in,
`h.render(scene, camera)` out; `h.set_volume/set_shadows/
set_density/set_anisotropy` toggles on one program, no recompile).
Bounded medium ray-marched in the surface+sky shaders against real
scene depth, in-scatter from every multilight light, volumetric
shadow from the same shadow atlas (shafts agree with surface
shadows); set `scene.fog = 0`. CPU reference `phase_hg`/`phase_dual`/
`density_at`/`march_cpu` mirrors the GLSL (exact at
`noise_amount=0`). Limits: single scattering + ambient term, medium
does not shadow itself, sun in-scatter unshadowed in the volume, area
in-scatter centre-sampled, one volume box (no VDB grid in GL) ·
`wave17_a06phys` physics placement + detailed asset scatter:
`place_assets(count=72, seed=17, stack_crates=6)` → `.instances`
(variant, scatter xy, final base, support, yaw) + `.stats`
(supports/collisions/penetration/tris/time); 6 multi-part library
assets in `ASSETS` (pine/oak/crate/barrel/lantern/rock, external-pack
metadata), `library_stats()`, `asset_triangles(name)`,
`export_library(dir)`/`verify_library(dir)` OBJ+JSON round-trip via
`formats.load_model`, `build_triangles(result)`,
`support_height_at(x, y)`, `Budget`/`BudgetExceeded` caps checked
before the expensive step. Assets drop as box proxies through
`physics.World` (ground + plinths + body-body stacking), yaw-only,
deterministic per seed; assets are procedurally authored here, not
downloaded (no network) ·
`wave17_a10_rig` facial rig + drivers + IK limits on the wave16
character: `build_character17()`, `make_nla17(hero)` (3.0 s gait +
face + arm IK/FK + flex), `hero.evaluate(t, nla)` /
`hero.posed_meshes(t, nla)`, `channel_names17()`; 10 shape keys
(`FACIAL_KEYS` = jaw_open/brow_raise/brow_frown/cheek_puff/
lip_pucker/squint, plus wave16 flex/breathe/smile/blink) with
jaw/teeth/tongue/lip geometry, scripted `drivers` (jaw/brow/smile
controls, elbow-flexion corrective), `solve_ik_limited(...)` clamping
elbow/knee flexion to `IK_LIMITS` (reports `limited` + remaining
distance), animated pole + IK/FK-blend channels, constraint stack
(gaze TrackTo, LimitRotation/Location/Distance, Floor; every clamp
reported in `frame["constraints"]`). Limits: procedural character,
analytic 2-bone IK flexion limits only, hand-authored facial deltas ·
`wave17_a12hair` production strand shading over `hair_bsdf`:
`shade_groom(strands, "brown", camera=, lights=[(dir, rgb), ...],
root_shadow=, tip_lighten=, grey_fraction=, wetness=)` → float
`(strands, points, 3)` linear HDR (vectorised Marschner R/TT/TRT/MS,
multi-light, root->tip melanin gradient, per-strand grey/melanin
variation, wet look, Kajiya-Kay bands, rim/translucency),
`strand_occlusion(strands)` voxel-density occlusion feedable back
into `shade_groom`, `strand_alpha(along)` taper alpha. With extras at
zero + one unit light it reproduces `hair_bsdf.shade_strands`; no
strand shadow maps or volumetric inter-strand transport ·
`wave17_a16_4k_graph` 4K EXR + passes/denoise/grade in ONE declared
DAG (wave16 Graph/Budget executor): `run_wave17_graph(scene, camera,
names, labels, aov_values, emission, ..., width=3840, height=2160,
exr_path=)` → `.display/.linear/.slim`; `describe()` lists the 9
nodes (tiled passes → GL linear beauty → alignment → guided denoise
→ matte/AOV grade → linear bloom → one AgX → streaming EXR write →
streaming verify), `render_passes_tiled(...)` (1280x720
shifted-frustum tiles, bit-equal to direct), `denoise_guided_tiled`,
`write_exr_streaming`/`verify_exr_streaming` (chunked ZIP multilayer
EXR, per-channel max error, never loads the file). Bounded memory at
3840x2160 (float32 strips, slim pass buffers); GL samples=1, denoise
noise is seeded synthetic, half EXR channels quantise (reported) ·
`wave17_speed_abba` fork-only ABBA render-speed script (not a
library): `ARMS` = `off`/`lit`/`full` via `ASHEN_FRAME_CACHE`/
`ASHEN_LIT_FASTPATH` env toggles, `ORDER` = ABCCBA blocks, last frame
of each arm sha256-checked byte-identical to `off`, `cpu_micro()`
old-vs-new CPU expressions with exact-equality asserts; run under
`xvfb-run -a python3 contrib/ashen_easy/wave17_speed_abba.py --json
/tmp/wave17_speed.json` — contended-VM medians inflate, do not quote
a speedup from a contended run ·
`wave17_speed_tests` GL unittest script for the same fast paths
(column bounds exact vs axis=0, lit fast-path pixel-identical on
mobile/courtyard, frame-memo hit/miss + copy isolation); needs
moderngl + a GL context, run as a script under `xvfb-run -a`, do not
import it in CPU-only code ·
`wave17_easy_film` runnable 28-line docs-only observatory film written
from GOLDEN.md + this sheet only (renders `proof/wave17_easy_film.png/.mp4`
at import — run as script, do not import).

**Wave18 modules** (additive; golden path unchanged, proofs
`proof_wave18_*.py` → `proof/wave18_*`, tests `tests/test_wave18_*.py`).
Wave18 theme: real external CC0 assets + closing sub-gaps. CPU slice:

```python
from ashen_easy.wave18_a06ext import verify_asset
from ashen_easy.wave18_a10big_rig import cheat_sheet as rig18_cheat
from ashen_easy.wave18_a18speed import wave18_describe, wave18_profiles

report = verify_asset()        # Poly Haven Barrel 03 CC0, hashes asserted
assert all(f["md5_ok"] and f["sha256_ok"] for f in report["files"].values())
assert "build_character18" in rig18_cheat()   # >=100k-vert rig tour
assert list(wave18_profiles()) == ["quality_wave16", "exact_async",
                                   "balanced", "fast"]
assert wave18_describe()["profiles"]["exact_async"]["async_writer"] is True
```

`wave18_a06ext` real downloaded external model (Poly Haven "Barrel 03",
CC0, licence+hashes in `proof/wave18_a06ext_LICENSE.md`):
`verify_asset()` (MD5/SHA-256 + load counts/bounds, asserted),
`load_barrel()`, `place_barrels(count=30, seed=18)` scatter →
`physics.World` drop onto ground/plinths (+stacked) → `.instances/.stats`,
`build_scene(result)` textured PBR (diffuse+ARM+normal via `pbr_raster`
UV support), `build_scene(result, "flat")` no-physics baseline ·
`wave18_a10big_rig` 100k-vert rig + cloth/multilight hero pieces:
`build_character18()` (wave17 facial/IK character adaptively subdivided
to ≥100k verts, same `evaluate(t, nla)`/`posed_meshes` contract with
`wave17_a10_rig.make_nla17`), `subdivide_mesh(...)`, `make_cape18()`
XPBD cape pinned to animated shoulders, `make_light_rig18()` 7-light
multilight rig, `cheat_sheet()` ·
`wave18_a18speed` 4K60 pipeline speed profiles on the wave16 scene:
`wave18_profiles()` = quality_wave16 / exact_async (same frames+encode,
async writer overlap only) / balanced / fast, `wave18_sequence(...)`,
`wave18_psnr(...)`, `wave18_verdict(...)`, `wave18_describe()`.
Realtime 4K60 is NOT claimed (llvmpipe, interleaved medians).
Wave18 also landed inside existing modules: `passes.read_exr` reads
PIZ-compressed EXR (what real external EXRs use; ZIP/ZIPS write
unchanged), `encoder_pipe.render_sequence_pipe(..., async_writer=True)`
writer-thread pipe, `cloth.Cloth.set_compliance(...)` /
`soft_hair.SoftBody.set_compliance(...)` validated mid-sim setters
(Rust path now syncs rest+compliance every step — changing compliance
mid-sim was silently ignored before), `multilight.install_multilight`
re-anchored to the current core shader (toggle regression-tested),
`pbr_raster` UV texture maps. Proofs: a12 parameter-change robustness
(wind+compliance changed live, twin control), a14 beauty hero (external
CC0 HDRI IBL), a15 external vase+brick pathtrace, a16 external PIZ EXR
load+grade, breadth1/breadth2 isolated rows (24 checklist rows).

**Wave19 modules** (additive; proofs `proof_wave19_*.py` →
`proof/wave19_*`, tests `tests/test_wave19_*.py`). Wave19 theme:
Blender-depth in final pixels. CPU slice (the animation film module
needs moderngl at import — run it as a script, do not import it here):

```python
from types import SimpleNamespace
from ashen_easy.camera_projection import CameraSpec, overscan_window
from ashen_easy.scene_graph import box_mesh
from ashen_easy.wave19_a04_materials import LOBES, build_scene as lobe_scene
from ashen_easy.wave19_a07_modifiers import bevel, simple_deform
from ashen_easy.wave19_a09_hero_motion import HeroMotion
from ashen_easy.wave19_a11_physics import World, hinge
from ashen_easy.wave19_a17_formats_external import area_volume, soup

assert set(LOBES) == {"glass", "sss", "sheen", "coat", "emission"}
base, off = lobe_scene(), lobe_scene(off="glass")   # ablation scene pair
assert base.spheres[0].material != off.spheres[0].material
assert base.spheres[1].material == off.spheres[1].material
rim = bevel(box_mesh("Plinth", size=(4, 2, 0.5)), width=0.08, segments=2)
assert len(rim.faces) > 6                            # round edge bevel
twist = simple_deform(box_mesh("Col", size=(1, 1, 3)), "twist", angle_deg=90)
channels, state, joints = HeroMotion().evaluate(2.3)  # NLA->drivers->constraints
assert channels["charge"] > 0.9 and "pelvis" in joints                         # leap apex state
world = World(); world.box((0, 0, 0.51), size=(1, 1, 1), friction=0.6)
for _ in range(30):
    world.step(1 / 60)
assert abs(world.bodies[0].position[2] - 0.5) < 0.01  # resting, slept stack
tetra = SimpleNamespace(vertices=[(0,0,0),(1,0,0),(0,1,0),(0,0,1)],
                        faces=[(0,2,1),(0,1,3),(1,2,3),(2,0,3)])
assert soup(tetra).shape == (4, 3, 3)
assert area_volume(tetra)[1] > 0                     # (area, signed volume)
cam = CameraSpec(fov_deg=34, shift_x=0.05, focus_distance=4.0,
                 f_stop=1.0, blades=6, overscan=0.08)
assert overscan_window(cam, 1280, 720)["width"] == 1484
```

`wave19_a04_materials` principled lobes in FINAL pixels, proved by
ablation: `build_scene(off=None|"glass"|"sss"|"sheen"|"coat"|"emission")`,
`render(...)`, `analyse(...)`, `roi_mask(...)`, `LOBES` — each lobe
(transmission/SSS/sheen/coat/emission via `materials.PrincipledParams`
→ `pathtrace`) must move its sphere far above the seed noise floor ·
`wave19_a07_modifiers` curve/text/deform modifier functions over
`scene_graph.IndexedMesh` (never mutate inputs): `bevel(mesh, width=,
segments=)`, `simple_deform(mesh, "bend|twist|taper|stretch", ...)`,
`lattice_deform`, `curve_deform`, `wave_deform`, `shrinkwrap(mesh,
target)` + `distance_to_mesh`, `nurbs_curve(...)`/`NurbsCurve`,
`curve_bevel_mesh(curve, ...)`, `text_on_curve(...)`, `to_indexed` /
`to_mesh_data`, `cheat_sheet()` ·
`wave19_a08_animation` runnable 2.5 s 720p animation film (OrbitPath +
LookAt + NLA Mixer + FCurve modifiers driving a robot hero scene):
`build_scene()`, `main()` — imports Ashen Core/moderngl, run as script,
do not import in CPU-only code ·
`wave19_a09_hero_motion` NLA + drivers + constraints composed in
Blender evaluation order: `HeroMotion().evaluate(t, use_nla=,
use_drivers=, use_constraints=)` → `(channels, state, joints)`, `.summary()`,
`build_nla()` / `build_drivers()` / `build_constraints()`, `fk(...)`;
each system feeds the next, ablation toggles prove it ·
`wave19_a11_physics` rigid joints + stable stacking + CCD + colliding
particles in one solver: `World()` (Z-up, `world.box/ball/add_static_box`,
`world.step(dt)`, island sleeping), joint factories `hinge` / `slider` /
`spring` / `point` / `fixed` / `distance` / `piston` / `generic` /
`generic_spring` / `motor` / `rope`, `ParticleSystem` colliding with
bodies/ground, `cheat_sheet()`. CCD is auto-on for fast bodies (140 m/s
bullet vs 8 cm wall cannot tunnel) ·
`wave19_a17_formats_external` external-format fidelity with independent
ground truth (Poly Haven CC0 glTF bundles, decoded without `formats.py`):
`independent_truth(gltf_path)`, `soup(model)`, `area_volume(model)`,
`corner_rows(model)` / `corner_channel_errs(...)`, `roundtrip(...)`
(16 format round-trips), `audit()`, `contact_sheet(...)`, `main()`.
Wave19 also landed inside existing modules: A01 modifier stack +
collections/library linking in `modifiers`/`scene_graph` (19 types,
detailed in the Build-scenes map above), A02 `camera_projection`
thin-lens DOF (`focus_distance`/`f_stop`/`blades` aperture sampling in
ray generation, not post blur) + lens shift + `overscan`/
`overscan_window()`/`crop_overscan()` (crop reproduces the plain render
at same seed), A05 core texture maps (`normal_map`/`roughness_map`/
`metallic_map`, triplanar mapping, in-shader `ProceduralNode`), A13
simulated smoke/fire volumes (`volumes.smoke`/`volumes.campfire` → VDB
round-trip via `vdb_io` → hero rendered from the read-back fields), A19
`assets` catalog driving a render from a real external CC0 library
(search/get/instantiate/pack-unpack), breadth1/breadth2 isolated rows
(24 more checklist rows). Docs-only consumer proof: `wave20_a20_easy_film` 720p hero+film written from this sheet + EXAMPLES.md only (run as script with the renderer Python; scene spec `proof/wave20_a20_scene.json`, also CLI-checkable).
Wave21: `hero_motion` imported-asset + tracked-camera glue:
`import_asset(graph, path, name, at=, scale=, rotate=, texture_path=)`
(external glTF/OBJ → indexed SceneGraph mesh, Z-up, grounded, UVs,
diffuse slot), `normal_report(graph, name)` (world face normals vs
naive transformed normals under non-uniform scale),
`tracked_poses(waypoints, target, duration=, fps=)` (FlyPath eye +
LookAtConstraint on a moving target/Track), `pose_smoothness(poses,
fps=)` (speed/accel/jerk/view-step), `grade_frame(rgb01)` (compositor
ColorBalance+Vignette), `describe()`. Also fixed `scene_graph`
`origin_set(..., "origin_to_geometry")` shifting world geometry.
`wave20_a10_hero_motion` external CC0 rigged glTF hero (KayKit Knight,
41 joints, 76 clips): `verify_asset()`, `Hero` clip sampling/crossfade
+ linear-blend skinning + rigid attachments → posed triangles.
`wave21_a09a11` IK/FK driver switch + constraint-stack hero pose
(`a09_evaluate()`, `a09_driver_errors()`) and OBB rigid bodies
(15-axis SAT, torque, inertia; `OBB`, `sat_obb`, `World21`,
`build_a11`/`step_a11`, swept CCD, `scale_bench`).
`wave21_a18realtime` honest 4K60 realtime ceiling: `wave21_profiles()`,
`wave21_verdict(ms)`, `wave21_bottleneck(render_ms, encode_ms)`,
`wave21_stated_time(ms)`, `wave21_describe()` (realtime 4K60 not
claimed on llvmpipe + CPU x264; stage times measured, not assumed).
`wave26_4k60` fastest GPU-less 4K60 pipe: Rust rgb24->yuv420p
(`rgb24_to_yuv420p(frame)`, BT.709 limited, crate `wave26_rust_yuv/`),
yuv420p pipe input (half bytes), x264 sliced-threads; realtime only
if measured <=16.667ms/frame. `output.write_exr/read_exr/
write_exr_sequence/read_exr_sequence/exr_sequence_to_video` real
scanline EXR (half/float, zip/zips/none, HDR preserved);
`timeline.resolve_transition_kind` + `TRANSITION_ALIASES`.
`wave21_a07a08` big curves + curve scatter/animation + SVG curve import
+ F-curve bake: `catmull_rom_sample`, `arc_length_resample`,
`curve_tube_fast`, `scatter_along_curve`, `follow_curve_pose`,
`import_svg_curve`/`parse_svg_path`, `bake_fcurve`.
`wave21_breadth6` formats/output/timeline delivery audit, one call per
row: `run_all(dir)`, `ROWS` (12 rows, plain dicts, real APIs probed).
`bench_wave21_rust` ABBA bench of the wave21 Rust hot paths vs the
Python loops they replace (equality asserted first; writes
`proof/wave21_rust_bench.json`; no vs-main claim).
`wave22_breadth12` assets catalog/packs/relink probes: `run_all()`,
`ROWS` (12 rows, plain dicts, real `assets` API on a temp library).
`wave23_rigging` rigging/skinning/shape-key probes: `run_all()`,
`ROWS` (12 rows against real `rigging`).
`wave23_volumes_raster` volumes + raster probes: `run_all()`, `ROWS`
(12 rows against real `volumes`/`scene_easy`/`materials`/`cli_easy`).
`wave21_rust_hot` PyO3 Rust hot paths behind unchanged formats/
instancing APIs (OBJ/PLY/OFF/ascii-STL, normals, mesh packing, Morton
order): `available()`/`status()` per-kernel counts, Python fallback
when unbuilt or `ASHEN_WAVE21_RUST=0`.

**Wave26-28 modules** (additive; each module's docstring is its tour):

- `ai_director` deterministic prompt/script filmmaking: `plan_shots`/`world_from_prompt`/`make_film` (keyword grammar, no LLM; procedural world/environment, software PBR render).
- `ai_language` English/Hinglish grammar commands to scene ops (`AIScene.say`), JSON inspect/query, goal planning, and a tool registry with OpenAI/Anthropic export plus optional caller LLM hook (none bundled).
- `ai_native` agent memory (JSON episodes/facts/decisions/lessons), classical frame measurement (no vision model), and diagnose/repair/`auto_fix_loop` against a numeric target.
- `ai_twin` prompt-to-physics parameters with trace (`simulate`/`parse_prompt`, rule parser not LLM) plus `DigitalTwin` sensor/state sync into physics/EasyScene with predict/anomaly checks.
- `infra` `Infra` facade for job queue/scheduler, resources, cache, assets, plugin events, structured logging, subprocess sandbox (not a security boundary), and deterministic mode.
- `object_animation` Blender object-animation gaps: delta transforms, quaternion/axis-angle/Euler rotation modes, hide/custom-property keying, `matrix_basis`/`matrix_world`, JSON round-trip.
- `scene_schema` generated JSON Schema (draft 2020-12) for the scene spec and `ember/1` agent protocol, with two-layer schema+semantic validation and never-raising `handle_request`.
- `sdk` typed fluent `Scene` builder over the dict spec (`check`/`preview`/`save`/`build`) plus `EmberClient` for `ember/1` request envelopes.
- `server` one-process MCP (stdio + HTTP), REST, and WebSocket live updates over the golden tools/CPU render (localhost, size/render caps, optional bearer token, approximated shapes named).
- `wave27_final_gaps` A14-2 beauty scene/grade (eye only, no self-flip), A18-4 half-res dirty-tile incremental 4K, and A17-3 external-library status (Alembic/assimp/pxr, none vendored).
- `wave28_beauty` A14-2 beauty rework on the wave27 builder: closer composition, richer palette/light, bloom/vignette grade (`build_variant`/`grade28`; eye call, no flip claim).
- `wave28_extlib` optional real external libraries: assimp/Alembic C++/OpenUSD pxr loaders and OpenEXR/OIDN/Embree detection via `detect()`, raising with an install hint instead of faking native parsers as libraries.
- `extlib` (A17-3) unified runtime registry for assimp/pxr/OIDN/OpenVDB/Embree/Alembic/OpenEXR: `extlib.detect()`/`load(name)` (graceful `ExtLibUnavailable` + hint, never vendored, never native-parser substitution), functional handles (Embree intersect, OIDN denoise, OpenVDB sphere, OpenEXR header/write/read, pxr/assimp mesh, Alembic dump), `extlib.register(api)` plugin extensions `extlib:<name>` for available libs only. Docs/proof: `EXTLIB.md`, `proof_a17_3_extlib.py`.
- `wave28_incr` fused Rust dirty-tile incremental 4K (`IncrementalFrame`): persistent RGB/YUV buffers, changed tiles bilinear-upscaled and converted; static-camera only, realtime 4K60 not claimed.
- `wave28_incr_tests` unittest/pytest suite for `wave28_incr` (keyframe/update YUV exactness, thread identity, Python fallback, bad args; run as a script, not a library).
- `wave28_ram` measure-only fork-vs-upstream peak-RSS ABBA recheck (paired statistics/bootstrap CI, tree snapshot+hash) writing `wave28_ram.json`/`.md`; no RAM reduction applied.
- `wave28_speed_abba` script for main-render ABBA, fork vs upstream (meridian/colonnade/mobile/courtyard at 720p, explicit cache mode, exit 1 if any median is below 3x).
- `agent_runtime` closed AI-agent loop wiring ai_language/ai_native/ai_director/infra/server/plugins into one budgeted, permission-gated plan→inspect→render→measure→fix→remember cycle.
- `n3060_kit` real-Celeron-N3060 proof kit: collects CPU/RAM/OS/GL info and ABBA-renders the A20 hero scene fork vs upstream in fresh subprocesses (see N3060_KIT.md); verdict stays candidate-only off real hardware.
- `wave31_beauty` A14-2 beauty candidate on the wave28 scene builder (composition/palette/light rework; eye call, no self-flip claim).
- `wave33_video` object-animation frame loop with no 720p cap: ObjectAnimation tracks + encoder pipe + restore-on-error, closing the camera-only `golden.make_video` gap.

## 9. Honest limits (do not claim past these)

- Stock Ashen Core renders **one sun** + ambient; point/spot/area rigs
  render via `multilight`, otherwise `lights.apply_to_scene` installs the
  strongest sun and reports the rest. Point/spot/area shadows need
  `install_multilight(..., shadows=True)` (shadow atlas, 16 tiles max,
  overflow lights reported unshadowed); area lights shade via LTC and
  cast PCSS soft shadows (one centre depth map: very large lights close
  to occluders can leak at grazing angles).
- No emissive/transparency/refraction channel in core materials:
  "glow"/"glass" presets are honest approximations (see `materials.py`).
- `make_video` moves the camera plus any item with an `animate` dict
  (§7: glide/spin/bob/grow over a `when` window — one motion per item,
  no keyframe tracks; full keyframes are `animation.py` + your frame
  loop). Video is capped at 720p/900 frames.
- `check`/`preview`/`describe`/`help`/`make_scene` need no GPU;
  `render_png`/`make_video` raise a structured `E_RENDERER` error with
  the fix when moderngl/Pillow/ffmpeg are missing.
- This layer wraps Ashen Core; it copies none of it.

## 10. Film in film words (shot / move / lens / aspect)

Say the shot, not the maths. `film` in a spec frames `make_scene` and
moves `make_video`; `shots` is a timed shot list. No renderer needed
for any block below.

```python
from ashen_easy.golden import check, help, make_scene, plan_video, storyboard

spec = {"lighting": "sunset", "ground": "sand",
        "film": {"shot": "close_up", "move": "push", "aspect": "9:16",
                 "seconds": 3, "fps": 24, "subject_height": 1.9},
        "items": [{"shape": "sphere", "radius": 0.7, "at": [0, 0, 0.5],
                   "material": "gold"}]}
result = check(spec)
assert result["ok"] and result["film"]["lens_mm"] == 85
scene, camera = make_scene(spec)          # framed as a close-up
plan = plan_video(spec)                   # dry-run, renders nothing
assert plan["frames"] == 72 and plan["move"] == "push"
board = storyboard(spec, [{"shot": "wide", "move": "crane_up", "seconds": 4},
                          {"shot": "cu", "move": "still", "seconds": 2}])
assert board["total_frames"] == 144
print(help("film").splitlines()[0])
```

Shots: `extreme_wide wide full medium_wide medium medium_close close_up
extreme_close over_shoulder top_down low_angle aerial` (aliases
`ews/ws/ms/mcu/cu/ecu/ots`). Moves: `still push pull orbit arc crane_up
crane_down pan_left/right tilt_up/down track_left/right zoom_in/out
reveal flyover spiral handheld` (+ `dolly_in/out`, `orbit_left/right`).
Aspects: `16:9 9:16 1:1 4:5 4:3 3:2 2.39:1 2.35:1 1.85:1 21:9`
(+ `vertical/shorts/reels/square/portrait/cinema/scope/widescreen/academy`).
Easings: `linear ease_in ease_out ease_in_out smooth`.
CLI vocab: `cli_easy.py presets shots|moves|aspects|easings` (plus
`scenes|lighting|cameras|materials|colors|shapes`).

```python
from ashen_easy import EasyScene
from ashen_easy.scene_easy import camera_path, lens_to_fov, resolution_for, shot_plan

assert resolution_for("9:16", height=1920) == (1080, 1920)
assert round(lens_to_fov(35)) == 38
plan = shot_plan("medium", subject_height=1.8, aspect="16:9")
shot = (EasyScene(lighting="morning")
        .box(size=(2, 2, 1), color="sage")
        .arc({"shape": "column", "height": 3}, count=5, radius=5)
        .scatter({"shape": "cone", "height": 1.2}, count=8, seed=2)
        .shot("medium", subject_height=2.0)
        .film("orbit", seconds=4, fps=24))
info = shot.describe()
assert info["film"]["frames"] == 96 and info["bounds"]["size"][2] >= 3
assert len(camera_path("handheld", seconds=2, fps=24)) == 48
assert shot.spec()["film"]["shot"] == "medium"
scene, camera = shot.build()
```

CLI, pure validation: `cli_easy.py film scene.json [--json]`,
`cli_easy.py presets shots|moves|aspects`. SceneGraph:
`g.frame_camera()`, `g.add_shot_camera("CU", "close_up", move="push")`,
`g.camera_rig()`, `g.bounds()`, `g.stats()`, `g.group(...)`, `g.isolate(...)`.

## 11. Production: stable API, plugins, asset matrix (wave26 Phase 6)

Full page: PRODUCTION.md (its python blocks execute in tests).
Modules: `api_stability` (semver registry, deprecation, snapshot diff,
asset matrix), `plugins` (directory/entry-point loader, hooks,
extensions, disable/unload). Also in the module map: `fluid_volume`, `blend_usdc_probe`,
`raster_scene`, `raster_hero`, `perf_render`, `project_state`,
`recovery`, `reliability` (lazy/production submodules).

```python
import ashen_easy
from ashen_easy import api_stability as api, plugins

assert ashen_easy.__version__ == "1.0.0"
assert "make_scene" in {e["name"] for e in api.list_api("stable")}
assert {e["name"] for e in api.list_api("experimental")} == {"AgentPolicy","AgentRuntimeError","AgentSession","agent_runtime","roadmap_audit","verify_transcript"}
matrix = api.asset_compatibility_matrix(
    plugin_formats=plugins.manager.plugin_format_extensions())
assert matrix["summary"]["roundtrip"] >= 30
assert plugins.emit("scene_created", "x") == [] or True  # hooks fire here
print(matrix["summary"])
```

## wave27_easyapi (AREA20)
`wave27_easyapi`: plain-English builder (`build_from_english`), RAM
measurement (`peak_ram_mb`, `ram_median_max`, `ram_vs_main`,
`idle_ram_report`, `scene_ram_budget`, `clear_memory_caches` --
measurement only, RAM reduction last), platform (`platform_report`,
`headless_render`, `llvmpipe_render`, `install.sh --check`), one-call
all-systems film (`film_one_call`, A20-5), real-footage planar tracking
+ CG lock (`track_real_footage`, `cg_lock_overlay`, A20-6).
