"""Ready-made example scenes for ashen_easy -- copy one, tweak the dicts.

Four complete scenes, each defined purely as plain dicts in the easy API
format (the same item dicts ``make_scene``/``EasyScene.add_item`` accept),
so an example doubles as a template you can edit or serialise to JSON:

    from ashen_easy.examples_easy import (
        list_examples, example_spec, example_scene, build_example,
        describe_example, check_example, check_examples,
    )

    list_examples()                 # ['map_short', 'film_shot', 'product', 'city']
    spec = example_spec("city")     # fresh plain-dict spec (safe to mutate)
    shot = example_scene("city")    # EasyScene, not built yet
    shot.describe()                 # verify without rendering
    scene, camera = build_example("city")   # real ashen_core Scene/Camera
    check_example("city")           # {'ok': True, 'checks': {...}, ...}
    check_examples()                # same, for all four at once

Or one function per scene: map_short_scene(), film_shot_scene(),
product_scene(), city_scene() -- each returns an EasyScene.

Spec format (all plain JSON-serialisable data)::

    {
      "name": "city", "title": "...", "purpose": "...",
      "render": {"width": 1920, "height": 1080, "fps": 30},   # hint only
      "scene": {"lighting": "morning", "ground": "stone", "ground_size": 26,
                "camera": "wide", "target": [0, 0, 1.6], "distance": 22},
      "items": [{"shape": "box", "size": [2, 2, 5], "at": [-4, 3, 0],
                 "color": "sand", "name": "building_01"}, ...],
    }

Units metres, Z-up, ground top at z=0, ``at`` is the object's base --
exactly the scene_easy conventions. This module only wraps scene_easy;
it copies none of Ashen Core.
"""
from __future__ import annotations

import copy
import difflib
import json
import math
from collections import Counter

from .scene_easy import EasyError, EasyScene

__all__ = [
    "EXAMPLE_NAMES",
    "list_examples", "example_spec", "example_scene", "build_example",
    "describe_example", "describe_examples",
    "check_example", "check_examples",
    "example_spec_json", "write_example_spec", "load_example_spec_json",
    "map_short_scene", "film_shot_scene", "product_scene", "city_scene",
    "FILM_EXAMPLE_NAMES", "list_film_examples", "film_example_spec",
    "describe_film_example", "check_film_examples",
]

EXAMPLE_NAMES = ("map_short", "film_shot", "product", "city")

_ALIASES = {
    "map": "map_short",
    "mapshort": "map_short",
    "short": "map_short",
    "film": "film_shot",
    "shot": "film_shot",
    "product_shot": "product",
    "cityscape": "city",
    "town": "city",
}


# --------------------------------------------------------------------------
# The four specs. Each builder returns fresh dicts, so callers may mutate
# a spec without poisoning the next call.
# --------------------------------------------------------------------------
def _map_short_spec():
    """Portrait 9:16 map board for a vertical map Short: raised land,
    a river, a dotted route between two pins, compass ring, top camera."""
    route = [(-1.7, -2.6), (-1.05, -1.55), (-0.25, -0.55),
             (0.55, 0.45), (1.05, 1.45), (1.35, 2.35)]
    items = [
        {"shape": "box", "name": "map_board", "size": [6.2, 8.6, 0.25],
         "at": [0, 0, 0], "color": "cream", "material": "matte"},
        {"shape": "box", "name": "board_edge", "size": [6.5, 8.9, 0.12],
         "at": [0, 0, -0.02], "color": "brown", "material": "wood"},
        # Raised land masses (flat slabs, slightly rotated, like a relief map)
        {"shape": "box", "name": "north_land", "size": [4.4, 2.3, 0.22],
         "at": [-0.5, 2.7, 0.25], "rotate": [0, 0, -7],
         "color": "sage", "material": "matte"},
        {"shape": "box", "name": "highlight_land", "size": [3.1, 3.2, 0.42],
         "at": [0.35, 0.35, 0.25], "rotate": [0, 0, 5],
         "color": "terracotta", "material": "clay"},
        {"shape": "box", "name": "south_land", "size": [4.0, 2.0, 0.22],
         "at": [-0.6, -2.9, 0.25], "rotate": [0, 0, 6],
         "color": "sand", "material": "matte"},
        {"shape": "box", "name": "east_island", "size": [1.3, 1.7, 0.3],
         "at": [2.15, -1.9, 0.25], "rotate": [0, 0, -14],
         "color": "green", "material": "matte"},
        # River crossing the highlighted land
        {"shape": "box", "name": "river_north", "size": [0.34, 2.6, 0.1],
         "at": [-0.85, 1.55, 0.68], "rotate": [0, 0, 18],
         "color": "teal", "material": "glossy", "shadow": False},
        {"shape": "box", "name": "river_south", "size": [0.34, 2.4, 0.1],
         "at": [-1.35, -0.75, 0.68], "rotate": [0, 0, -10],
         "color": "teal", "material": "glossy", "shadow": False},
        # Mountain markers on the highlighted land
        {"shape": "cone", "name": "peak_west", "radius": 0.42, "height": 0.8,
         "at": [-0.75, 0.95, 0.67], "color": "stone", "material": "stone"},
        {"shape": "cone", "name": "peak_east", "radius": 0.34, "height": 0.62,
         "at": [1.25, -0.35, 0.67], "color": "grey", "material": "stone"},
    ]
    # Dotted gold route, south pin -> north pin
    for i, (x, y) in enumerate(route, 1):
        items.append({"shape": "cylinder", "name": f"route_dot_{i:02d}",
                      "radius": 0.14, "height": 0.09, "at": [x, y, 0.7],
                      "material": "gold", "shadow": False})
    items += [
        # Start pin (lapis) and destination pin (red): stem + ball head
        {"shape": "cylinder", "name": "start_pin_stem", "radius": 0.07,
         "height": 0.85, "at": [-1.7, -2.6, 0.72], "color": "charcoal",
         "material": "metal"},
        {"shape": "sphere", "name": "start_pin_head", "radius": 0.3,
         "at": [-1.7, -2.6, 1.42], "color": "lapis", "material": "glossy"},
        {"shape": "cylinder", "name": "destination_pin_stem", "radius": 0.07,
         "height": 0.95, "at": [1.35, 2.35, 0.72], "color": "charcoal",
         "material": "metal"},
        {"shape": "sphere", "name": "destination_pin_head", "radius": 0.36,
         "at": [1.35, 2.35, 1.52], "color": "red", "material": "glossy"},
        # Compass ring + needle in the empty south-east corner
        {"shape": "torus", "name": "compass_ring", "radius": 0.55, "tube": 0.06,
         "at": [2.25, -3.35, 0.3], "material": "copper"},
        # Flat needle (a tiny cone would degenerate in the core lathe):
        # red half points north (+Y), cream half south.
        {"shape": "box", "name": "compass_needle_north",
         "size": [0.15, 0.52, 0.08], "at": [2.25, -3.09, 0.34],
         "color": "red", "material": "glossy"},
        {"shape": "box", "name": "compass_needle_south",
         "size": [0.15, 0.52, 0.08], "at": [2.25, -3.61, 0.34],
         "color": "cream", "material": "glossy"},
    ]
    return {
        "name": "map_short",
        "title": "Map Short (portrait relief map)",
        "purpose": "Vertical 9:16 map explainer: raised highlighted land, "
                   "river, dotted route between two pins, compass. "
                   "Animate the top camera in slowly for the Short.",
        "render": {"width": 1080, "height": 1920, "fps": 30, "duration_s": 12},
        "scene": {"lighting": "noon", "ground": "sky", "ground_size": 30,
                  "camera": "top", "target": [0, 0, 0.4], "distance": 15},
        "items": items,
    }


def _film_shot_spec():
    """Cinematic wide shot: colonnade foreground, stepped platform with a
    gold hero orb, obelisks, mountain backdrop, low dramatic sun."""
    items = [
        # Stepped platform, centre frame
        {"shape": "box", "name": "platform_step_1", "size": [7.2, 5.2, 0.45],
         "at": [0, 1.2, 0], "material": "stone"},
        {"shape": "box", "name": "platform_step_2", "size": [5.6, 4.0, 0.45],
         "at": [0, 1.2, 0.45], "material": "stone"},
        {"shape": "box", "name": "platform_step_3", "size": [4.0, 2.9, 0.45],
         "at": [0, 1.2, 0.9], "color": "cream", "material": "stone"},
        # Hero: gold orb on a dark plinth -- the thing the shot is about
        {"shape": "cylinder", "name": "hero_plinth", "radius": 0.75,
         "height": 1.1, "at": [0, 1.2, 1.35], "color": "charcoal",
         "material": "stone"},
        {"shape": "sphere", "name": "hero_orb", "radius": 0.85,
         "at": [0, 1.2, 2.45], "material": "gold"},
        # Flanking obelisks (prism profile, tapering)
        {"shape": "prism", "name": "obelisk_west",
         "profile": [[-0.42, 0], [0.42, 0], [0.2, 3.4], [-0.2, 3.4]],
         "depth": 0.84, "at": [-3.1, 1.2, 0.45],
         "color": "terracotta", "material": "clay"},
        {"shape": "prism", "name": "obelisk_east",
         "profile": [[-0.42, 0], [0.42, 0], [0.2, 3.4], [-0.2, 3.4]],
         "depth": 0.84, "at": [3.1, 1.2, 0.45],
         "color": "terracotta", "material": "clay"},
        {"shape": "cone", "name": "obelisk_west_cap", "radius": 0.34,
         "height": 0.55, "at": [-3.1, 1.2, 3.85], "material": "copper"},
        {"shape": "cone", "name": "obelisk_east_cap", "radius": 0.34,
         "height": 0.55, "at": [3.1, 1.2, 3.85], "material": "copper"},
        # Backdrop mountains + low sun disc
        {"shape": "cone", "name": "mountain_west", "radius": 4.6, "height": 5.6,
         "at": [-7.5, 10.5, 0], "color": "purple", "material": "matte"},
        {"shape": "cone", "name": "mountain_centre", "radius": 5.6,
         "height": 7.2, "at": [0.5, 13.0, 0], "color": "lapis",
         "material": "matte"},
        {"shape": "cone", "name": "mountain_east", "radius": 4.2, "height": 5.0,
         "at": [8.0, 10.5, 0], "color": "purple", "material": "matte"},
        {"shape": "sphere", "name": "sun_disc", "radius": 1.15,
         "at": [5.6, 12.0, 4.6], "color": "orange", "material": "glossy",
         "shadow": False},
    ]
    # Foreground colonnade framing the shot (near camera, edges of frame)
    for i, x in enumerate((-5.4, -3.6, 3.6, 5.4), 1):
        items.append({"shape": "column", "name": f"foreground_column_{i}",
                      "radius": 0.34, "height": 4.6, "at": [x, -3.4, 0],
                      "color": "cream", "material": "stone"})
    items.append({"shape": "box", "name": "foreground_lintel",
                  "size": [11.8, 0.9, 0.5], "at": [0, -3.4, 4.6],
                  "color": "cream", "material": "stone"})
    return {
        "name": "film_shot",
        "title": "Film shot (temple platform at sunset)",
        "purpose": "Cinematic 16:9 establishing shot: foreground colonnade "
                   "frames a stepped platform and gold hero orb, obelisks "
                   "flank it, mountains and sun disc behind. Low camera.",
        "render": {"width": 1920, "height": 1080, "fps": 24, "duration_s": 8},
        "scene": {"lighting": "dramatic", "ground": "sand", "ground_size": 40,
                  "camera": "low", "target": [0, 1.2, 1.9], "distance": 15},
        "items": items,
    }


def _product_spec():
    """Studio product shot: hero copper ring standing on a pedestal,
    supporting props either side, backdrop panel, close camera."""
    items = [
        {"shape": "box", "name": "backdrop", "size": [9.0, 0.3, 6.0],
         "at": [0, 3.2, 0], "color": "cream", "material": "matte"},
        {"shape": "cylinder", "name": "pedestal", "radius": 1.35,
         "height": 0.38, "at": [0, 0, 0], "color": "charcoal",
         "material": "matte"},
        {"shape": "cylinder", "name": "pedestal_trim", "radius": 1.42,
         "height": 0.1, "at": [0, 0, 0.38], "material": "gold"},
        # Hero product: copper ring standing upright on the pedestal.
        # Rotated 90 deg about X, so its base sits at pedestal top (0.48):
        # centre z = at_z + tube = 1.18+0.22 = 1.40, minus radius+tube
        # (0.92) = 0.48. 
        {"shape": "torus", "name": "hero_ring", "radius": 0.7, "tube": 0.22,
         "at": [0, 0, 1.18], "rotate": [90, 0, 0], "material": "copper"},
        {"shape": "sphere", "name": "hero_gem", "radius": 0.3,
         "at": [0, 0, 0.48], "color": "teal", "material": "glossy"},
        # Supporting props: vase left, packaging boxes + sphere right
        {"shape": "vase", "name": "prop_vase", "radius": 0.5, "height": 1.5,
         "at": [-2.5, 0.5, 0], "color": "lapis", "material": "glossy"},
        {"shape": "box", "name": "prop_box_large", "size": [1.1, 1.1, 1.1],
         "at": [2.5, 0.4, 0], "rotate": [0, 0, 18],
         "color": "terracotta", "material": "clay"},
        {"shape": "box", "name": "prop_box_small", "size": [0.72, 0.72, 0.72],
         "at": [2.5, 0.4, 1.1], "rotate": [0, 0, -12],
         "color": "cream", "material": "matte"},
        {"shape": "sphere", "name": "prop_sphere", "radius": 0.42,
         "at": [1.85, -1.15, 0], "material": "silver"},
        {"shape": "cylinder", "name": "prop_disc", "radius": 0.55,
         "height": 0.12, "at": [-1.85, -1.1, 0], "material": "gold"},
    ]
    return {
        "name": "product",
        "title": "Product shot (copper ring on pedestal)",
        "purpose": "Clean studio hero shot: one product centre frame on a "
                   "pedestal, two quiet props for scale, plain backdrop. "
                   "Swap hero_ring for your product dict.",
        "render": {"width": 1600, "height": 1200, "fps": 30},
        "scene": {"lighting": "studio", "ground": "white", "ground_size": 24,
                  "camera": "close", "target": [0, 0, 0.95], "distance": 7.5},
        "items": items,
    }


def _city_spec():
    """Small city block: deterministic building grid around a crossroads,
    park with trees in one quadrant, landmark tower with beacon."""
    items = [
        # Crossroads (flat dark slabs just above the ground)
        {"shape": "box", "name": "road_east_west", "size": [24, 2.6, 0.06],
         "at": [0, 0, 0], "color": "charcoal", "material": "matte",
         "shadow": False},
        {"shape": "box", "name": "road_north_south", "size": [2.6, 24, 0.06],
         "at": [0, 0, 0.01], "color": "charcoal", "material": "matte",
         "shadow": False},
        {"shape": "box", "name": "road_centre_line", "size": [24, 0.16, 0.08],
         "at": [0, 0, 0.02], "color": "cream", "material": "matte",
         "shadow": False},
        # Park quadrant (south-west) instead of buildings
        {"shape": "box", "name": "park_lawn", "size": [7.6, 7.6, 0.12],
         "at": [-6.4, -6.4, 0], "color": "green", "material": "matte"},
        {"shape": "cylinder", "name": "park_fountain_basin", "radius": 1.1,
         "height": 0.4, "at": [-6.4, -6.4, 0.12], "color": "stone",
         "material": "stone"},
        {"shape": "cylinder", "name": "park_fountain_water", "radius": 0.92,
         "height": 0.12, "at": [-6.4, -6.4, 0.44], "color": "sky",
         "material": "glossy", "shadow": False},
        {"shape": "sphere", "name": "park_fountain_orb", "radius": 0.34,
         "at": [-6.4, -6.4, 0.56], "material": "silver"},
    ]
    # Trees around the park
    for i, (x, y) in enumerate(((-9.2, -9.2), (-3.6, -9.2), (-9.2, -3.6),
                                (-3.6, -3.6), (-6.4, -9.4), (-9.4, -6.4)), 1):
        items.append({"shape": "cylinder", "name": f"tree_trunk_{i:02d}",
                      "radius": 0.14, "height": 0.8, "at": [x, y, 0.12],
                      "material": "wood"})
        items.append({"shape": "cone", "name": f"tree_canopy_{i:02d}",
                      "radius": 0.72, "height": 1.7, "at": [x, y, 0.85],
                      "color": "green", "material": "matte"})
    # Buildings: 4x4 blocks offset from the roads, heights/colours vary
    # deterministically (no randomness -- same city every run). The
    # south-west block is the park, so it is skipped.
    palette = ("sand", "terracotta", "cream", "sage", "stone", "sky")
    n = 0
    for row, y in enumerate((-8.6, -4.6, 4.6, 8.6)):
        for col, x in enumerate((-8.6, -4.6, 4.6, 8.6)):
            if x < 0 and y < 0:
                continue  # park quadrant
            n += 1
            height = 2.6 + ((row * 4 + col) * 7 % 5) * 1.15
            width = 2.5 + ((row + col) % 3) * 0.35
            items.append({
                "shape": "box", "name": f"building_{n:02d}",
                "size": [width, width, height], "at": [x, y, 0],
                "color": palette[(row * 4 + col) % len(palette)],
                "material": "matte"})
            items.append({
                "shape": "box", "name": f"building_{n:02d}_roof",
                "size": [width + 0.24, width + 0.24, 0.22],
                "at": [x, y, height], "color": "charcoal",
                "material": "matte"})
            if height > 5.5:
                items.append({
                    "shape": "cylinder", "name": f"building_{n:02d}_antenna",
                    "radius": 0.05, "height": 1.1, "at": [x, y, height + 0.22],
                    "color": "grey", "material": "metal"})
    # Landmark tower on the north-east corner plot, beacon on top
    items += [
        {"shape": "cylinder", "name": "landmark_tower", "radius": 1.15,
         "height": 9.5, "at": [8.6, 8.6, 0], "color": "lapis",
         "material": "glossy"},
        {"shape": "cone", "name": "landmark_spire", "radius": 1.3,
         "height": 2.0, "at": [8.6, 8.6, 9.5], "material": "copper"},
        {"shape": "sphere", "name": "landmark_beacon", "radius": 0.3,
         "at": [8.6, 8.6, 11.5], "color": "red", "material": "glossy",
         "shadow": False},
    ]
    return {
        "name": "city",
        "title": "City block (crossroads, park, landmark tower)",
        "purpose": "Aerial/wide city establishing scene: deterministic "
                   "building grid around a crossroads, park quadrant with "
                   "trees and fountain, landmark tower as the focal point.",
        "render": {"width": 1920, "height": 1080, "fps": 30},
        "scene": {"lighting": "morning", "ground": "stone", "ground_size": 26,
                  "camera": "wide", "target": [0, 0, 1.6], "distance": 24},
        "items": items,
    }


_BUILDERS = {
    "map_short": _map_short_spec,
    "film_shot": _film_shot_spec,
    "product": _product_spec,
    "city": _city_spec,
}


# --------------------------------------------------------------------------
# Lookup / build
# --------------------------------------------------------------------------
def _canonical(name):
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    key = _ALIASES.get(key, key)
    if key not in _BUILDERS:
        close = difflib.get_close_matches(key, list(EXAMPLE_NAMES), n=1,
                                          cutoff=0.5)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise EasyError(
            f"Unknown example '{name}'.{hint} Valid examples: "
            f"{', '.join(EXAMPLE_NAMES)} (aliases: {', '.join(sorted(_ALIASES))}).")
    return key


def list_examples():
    """Canonical example names, in display order."""
    return list(EXAMPLE_NAMES)


def example_spec(name):
    """Fresh plain-dict spec for one example -- safe to mutate/serialise."""
    return copy.deepcopy(_BUILDERS[_canonical(name)]())


def example_spec_json(name, indent=2):
    """Example spec as a JSON string (example spec JSON): save it,
    edit it, load it back with load_example_spec_json()."""
    return json.dumps(example_spec(name), indent=indent)


def write_example_spec(name, path):
    """Write example_spec_json(name) to ``path``; returns the path."""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(example_spec_json(name) + "\n", encoding="utf-8")
    return str(path)


def load_example_spec_json(text_or_path):
    """Parse example spec JSON (string or .json path) back into an
    EasyScene, validating name/items/scene keys. The loaded scene
    builds the same objects as example_scene(name)."""
    from pathlib import Path
    text = str(text_or_path)
    if not text.lstrip().startswith("{"):
        text = Path(text).read_text(encoding="utf-8")
    try:
        spec = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EasyError(f"Example spec is not valid JSON ({exc}). "
                        "Write one with write_example_spec('city', path).") from exc
    if not isinstance(spec, dict) or not isinstance(spec.get("items"), list):
        raise EasyError("Example spec JSON needs an 'items' list, e.g. "
                        "example_spec_json('city').")
    scene_kw = spec.get("scene") or {}
    allowed = {"lighting", "ground", "ground_size", "camera", "target",
               "distance", "fov"}
    bad = set(scene_kw) - allowed
    if bad:
        raise EasyError(f"Example spec scene has unknown keys {sorted(bad)}; "
                        f"valid: {sorted(allowed)}.")
    shot = EasyScene(**scene_kw)
    for item in spec["items"]:
        shot.add_item(item)
    return shot


def example_scene(name):
    """EasyScene for one example (not built): .describe() it, add to it,
    or .build() it into a real (Scene, Camera)."""
    spec = example_spec(name)
    shot = EasyScene(**spec["scene"])
    for item in spec["items"]:
        shot.add_item(item)
    return shot


def build_example(name):
    """-> (real ashen_core Scene, real Camera), ready to render."""
    return example_scene(name).build()


def map_short_scene():
    """Portrait map-Short scene as an EasyScene. See example_spec('map_short')."""
    return example_scene("map_short")


def film_shot_scene():
    """Cinematic film-shot scene as an EasyScene. See example_spec('film_shot')."""
    return example_scene("film_shot")


def product_scene():
    """Studio product scene as an EasyScene. See example_spec('product')."""
    return example_scene("product")


def city_scene():
    """City-block scene as an EasyScene. See example_spec('city')."""
    return example_scene("city")


# --------------------------------------------------------------------------
# describe / check -- verify an example without rendering it
# --------------------------------------------------------------------------
def _item_height(item):
    """Approximate height of one easy dict (mirrors scene_easy defaults)."""
    shape = item.get("shape", "box")
    if shape in ("sphere", "ball"):
        return 2 * float(item.get("radius", 0.5))
    if shape in ("torus", "ring"):
        return 2 * float(item.get("tube", 0.18))
    if "height" in item:
        return float(item["height"])
    size = item.get("size", 1.0)
    if isinstance(size, (int, float)):
        return float(size)
    return float(size[2])


def describe_example(name):
    """Plain-dict summary: spec metadata + EasyScene.describe() + shape
    counts, item-centre bounds and approximate top height."""
    spec = example_spec(name)
    info = example_scene(spec["name"]).describe()
    items = spec["items"]
    xs = [float(i.get("at", (0, 0, 0))[0]) for i in items]
    ys = [float(i.get("at", (0, 0, 0))[1]) for i in items]
    return {
        "name": spec["name"],
        "title": spec["title"],
        "purpose": spec["purpose"],
        "render": dict(spec["render"]),
        "scene": dict(spec["scene"]),
        "objects": info["objects"],
        "labels": info["labels"],
        "ground": info["ground"],
        "lighting": info["lighting"],
        "camera": info["camera"],
        "mesh_parts": info["mesh_parts"],
        "shapes": dict(sorted(Counter(i.get("shape", "box")
                                       for i in items).items())),
        "bounds": {"x": [min(xs), max(xs)], "y": [min(ys), max(ys)]},
        "approx_top_z": round(max(float(i.get("at", (0, 0, 0))[2])
                                  + _item_height(i) for i in items), 3),
    }


def describe_examples():
    """describe_example() for every example, keyed by name."""
    return {name: describe_example(name) for name in EXAMPLE_NAMES}


def check_example(name):
    """Build one example for real and verify it end to end.

    Returns {'name', 'ok', 'checks': {check: bool}, 'issues': [...],
    'objects', 'mesh_parts'}. Never raises for a broken scene -- the
    failure lands in 'issues' -- but an unknown name raises EasyError.
    """
    spec = example_spec(name)  # raises EasyError on unknown name
    items = spec["items"]
    labels = [i.get("name") for i in items]
    half = float(spec["scene"].get("ground_size", 24)) / 2
    checks = {
        "has_items": len(items) > 0,
        "names_present_and_unique": (
            all(labels) and len(set(labels)) == len(labels)),
        "items_are_dicts_with_shape": all(
            isinstance(i, dict) and "shape" in i for i in items),
        "centres_within_ground": all(
            abs(float(i.get("at", (0, 0, 0))[0])) <= half
            and abs(float(i.get("at", (0, 0, 0))[1])) <= half
            for i in items),
        "render_hint_sane": (
            spec["render"]["width"] > 0 and spec["render"]["height"] > 0),
    }
    issues = [f"failed check: {k}" for k, ok in checks.items() if not ok]
    objects = mesh_parts = 0
    try:
        shot = example_scene(spec["name"])
        info = shot.describe()
        scene, camera = shot.build()
        objects, mesh_parts = info["objects"], len(scene.objects)
        checks["describe_matches_spec"] = (
            info["objects"] == len(items) and info["labels"] == labels)
        checks["builds_real_scene"] = (
            type(scene).__name__ == "Scene"
            and type(camera).__name__ == "Camera")
        checks["mesh_parts_match_build"] = info["mesh_parts"] == mesh_parts
        checks["camera_off_target"] = (
            camera.eye is not None
            and math.dist(camera.eye, camera.target) > 0.5)
        checks["positions_finite"] = all(
            all(math.isfinite(float(v)) for v in obj.position)
            for obj in scene.objects)
        checks["nothing_below_ground"] = all(
            float(obj.position[2]) >= -0.21 for obj in scene.objects)
        issues += [f"failed check: {k}" for k, ok in checks.items()
                   if not ok and f"failed check: {k}" not in issues]
    except Exception as exc:  # report, don't raise: check means check
        checks["builds_real_scene"] = False
        issues.append(f"build failed: {exc}")
    return {
        "name": spec["name"],
        "ok": all(checks.values()) and not issues,
        "checks": checks,
        "issues": issues,
        "objects": objects,
        "mesh_parts": mesh_parts,
    }


def check_examples():
    """check_example() for all four: {'ok': bool, 'examples': {name: report}}."""
    reports = {name: check_example(name) for name in EXAMPLE_NAMES}
    return {"ok": all(r["ok"] for r in reports.values()), "examples": reports}


if __name__ == "__main__":  # python -m ashen_easy.examples_easy
    for _name in EXAMPLE_NAMES:
        _d = describe_example(_name)
        _c = check_example(_name)
        print(f"{_name}: {_d['title']} -- {_d['objects']} objects, "
              f"{_d['mesh_parts']} mesh parts, lighting={_d['lighting']}, "
              f"camera={_d['camera']}, "
              f"render={_d['render']['width']}x{_d['render']['height']}, "
              f"check={'OK' if _c['ok'] else _c['issues']}")


# --------------------------------------------------------------------------
# Film examples: spec + film words + shot list (golden-ready, JSON-able).
# Separate from the four gallery scenes so list_examples() stays stable.
# --------------------------------------------------------------------------
FILM_EXAMPLE_NAMES = ("vertical_short", "product_orbit", "establishing",
                      "dialogue", "aerial_reveal")

def _film_specs():
    hero = [{"shape": "box", "name": "plinth", "size": [2.2, 2.2, 0.5],
             "at": [0, 0, 0], "color": "terracotta"},
            {"shape": "sphere", "name": "hero_orb", "radius": 0.7,
             "at": [0, 0, 0.5], "material": "gold"}]
    return {
        "vertical_short": {"name": "vertical_short", "lighting": "sunset",
            "ground": "sand", "items": hero,
            "film": {"shot": "medium", "move": "push", "aspect": "9:16",
                     "seconds": 4, "fps": 24, "subject_height": 1.9},
            "shots": [{"name": "hook", "shot": "close_up", "move": "push", "seconds": 2},
                      {"name": "reveal", "shot": "wide", "move": "crane_up", "seconds": 3}]},
        "product_orbit": {"name": "product_orbit", "lighting": "studio",
            "ground": "white", "items": [
                {"shape": "cylinder", "name": "pedestal", "radius": 1.1,
                 "height": 0.25, "at": [0, 0, 0], "color": "charcoal"},
                {"shape": "torus", "name": "ring", "radius": 0.7, "tube": 0.22,
                 "at": [0, 0, 0.25], "material": "copper"}],
            "film": {"shot": "close_up", "move": "orbit", "aspect": "1:1",
                     "seconds": 6, "fps": 24, "subject_height": 1.2}},
        "establishing": {"name": "establishing", "lighting": "morning",
            "ground": "sage", "items": hero + [
                {"shape": "column", "name": f"col_{i}", "radius": 0.28,
                 "height": 3.0, "at": [x, 2.0, 0], "material": "stone"}
                for i, x in enumerate((-3.6, -1.8, 1.8, 3.6))],
            "film": {"shot": "extreme_wide", "move": "crane_up",
                     "aspect": "2.39:1", "seconds": 8, "fps": 24,
                     "subject_height": 3.2}},
        "dialogue": {"name": "dialogue", "lighting": "dramatic",
            "ground": "stone", "items": [
                {"shape": "cylinder", "name": "speaker_a", "radius": 0.35,
                 "height": 1.7, "at": [-0.9, 0, 0], "color": "lapis"},
                {"shape": "cylinder", "name": "speaker_b", "radius": 0.35,
                 "height": 1.7, "at": [0.9, 0.4, 0], "color": "terracotta"}],
            "film": {"shot": "over_shoulder", "move": "handheld",
                     "aspect": "16:9", "seconds": 5, "fps": 24,
                     "subject_height": 1.7},
            "shots": [{"name": "a", "shot": "medium_close", "move": "still", "seconds": 3},
                      {"name": "b", "shot": "close_up", "move": "push", "seconds": 3}]},
        "aerial_reveal": {"name": "aerial_reveal", "lighting": "noon",
            "ground": "sage", "items": hero,
            "film": {"shot": "aerial", "move": "flyover", "aspect": "16:9",
                     "seconds": 6, "fps": 24, "subject_height": 2.0}},
    }


def list_film_examples():
    return list(FILM_EXAMPLE_NAMES)


def film_example_spec(name):
    """Fresh golden-ready spec (items + film + shots) -- safe to mutate."""
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    specs = _film_specs()
    if key not in specs:
        close = difflib.get_close_matches(key, list(specs), n=1, cutoff=0.5)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise EasyError(f"Unknown film example '{name}'.{hint} Valid: "
                        f"{', '.join(FILM_EXAMPLE_NAMES)}.")
    return copy.deepcopy(specs[key])


def describe_film_example(name):
    from .golden import preview
    spec = film_example_spec(name)
    info = preview(spec)
    return {"name": spec["name"], "objects": info["scene_objects"],
            "film": info["film"], "shots": info["shots"],
            "items": len(spec["items"])}


def check_film_examples():
    """{'ok', 'examples': {name: check dict}} via golden.check (no render)."""
    from .golden import check
    reports = {n: check(film_example_spec(n)) for n in FILM_EXAMPLE_NAMES}
    return {"ok": all(r["ok"] for r in reports.values()), "examples": reports}
