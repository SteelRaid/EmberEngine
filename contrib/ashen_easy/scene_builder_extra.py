"""scene_builder_extra -- EasyScene convenience methods split out
of scene_easy.py (wave33 cold-import RAM).  Loaded lazily on first
use of any method below (EasyScene.__getattr__ / metaclass), then
bound onto EasyScene itself, so isinstance, signatures and
behaviour are exactly as before.  The make_scene hero path
(__init__/add_item/build) never loads this module.
"""
from __future__ import annotations

import math
import os
import sys

try:
    from .scene_easy import (EasyError, EasyScene, _item_extent,
                             _positive,
                             _sibling, _unique_name, _unknown,
                             _vec3, _warn_duplicate, make_camera)
except ImportError:  # scene_easy imported as a top-level module
    from scene_easy import (EasyError, EasyScene, _item_extent, _positive,
                            _sibling, _unique_name, _unknown,
                            _vec3, _warn_duplicate, make_camera)


class _EasySceneExtra:
    """Mixin holding the moved methods verbatim; never instantiated
    directly -- scene_easy binds these onto EasyScene on first use."""

    def ground_plane(self, enabled=True, color="sage", size=24.0):
        """Toggle the ground plane: ground_plane(False) removes it,
        ground_plane(True, color='sand', size=30) adds it back (top z=0)."""
        if not isinstance(enabled, bool):
            raise EasyError(f"ground_plane enabled must be True or False, "
                            f"got {enabled!r}. Example: ground_plane(False).",
                            code="E_BAD_TOGGLE", what="bad ground toggle",
                            where="ground_plane", fix="pass True or False",
                            try_this="ground_plane(False)")
        if not enabled:
            return self.ground(None)
        return self.ground(color, size)

    def infinite_ground(self, color="sage", material="matte", texture=None):
        """Ground that runs to the horizon (2km plane, top z=0).

        The edge sits ~1km from centre, beyond the lighting fog, so a
        low camera sees ground meeting sky with no visible rim --
        unlike the default 24m ground whose edge shows in wide shots.
        """
        return self.ground(color, material=material, texture=texture,
                           infinite=True)

    @property
    def ground_infinite(self):
        return bool(getattr(self, "_ground_infinite", False)) and \
            self._ground is not None

    def camera_pose(self):
        """Resolved camera as plain data: {view, eye, target, fov}.

        Default (no .camera() call) is the hero view; eye= in
        .camera()/make_camera overrides the preset eye exactly, and
        target= is the look-at point the built Camera aims at.
        """
        cam = make_camera(view=self._camera.get("view", "hero"),
                          target=self._camera.get("target", (0, 0, 0.7)),
                          distance=self._camera.get("distance", 9.0),
                          fov=self._camera.get("fov"),
                          eye=self._camera.get("eye"))
        return {"view": self._camera.get("view", "hero"),
                "eye": [float(v) for v in cam.eye],
                "target": [float(v) for v in cam.target],
                "fov": float(cam.fov)}

    def bounds_report(self):
        """Bounds report: overall {min,max,center,size} plus per-object
        bounds and counts -- verify framing/extents without rendering.
        Empty scene: bounds None, objects []."""
        per = []
        for label, spec in zip(self._labels, self._specs):
            hx, hy, h = _item_extent(spec)
            at = spec.get("at", [0, 0, 0])
            per.append({"name": label, "shape": spec.get("shape"),
                        "min": [at[0] - hx, at[1] - hy, at[2]],
                        "max": [at[0] + hx, at[1] + hy, at[2] + h],
                        "size": [2 * hx, 2 * hy, h]})
        overall = self.bounds()
        return {"objects": len(per), "bounds": overall,
                "center": overall["center"] if overall else None,
                "size": overall["size"] if overall else None,
                "per_object": per}

    @property
    def names(self):
        """Object labels in add order (explicit name= or the shape name)."""
        return list(self._labels)

    def _index_of(self, name, verb):
        if name not in self._labels:
            raise EasyError(
                f"cannot {verb} {name!r}: no object with that name. "
                f"Objects: {self._labels or 'none yet'}.",
                code="E_NO_OBJECT", what=f"no object named {name!r}",
                where="name", fix="use a name from scene.names",
                try_this=f"scene.{verb}({(self._labels or ['Hero'])[0]!r})")
        return self._labels.index(name)

    def _part_span(self, index):
        counts = getattr(self, "_part_counts", None)
        if not counts or len(counts) != len(self._labels):
            return index, index + 1  # legacy/hand-built: one part each
        start = sum(counts[:index])
        return start, start + counts[index]

    def delete(self, name):
        """Remove the named object (all its mesh parts). Returns self.

        The auto-added ground is not an object here: use ground(None).
        """
        index = self._index_of(name, "delete")
        start, end = self._part_span(index)
        del self._items[start:end]
        del self._labels[index]
        del self._specs[index]
        if getattr(self, "_part_counts", None) and \
                len(self._part_counts) == len(self._labels) + 1:
            del self._part_counts[index]
        return self

    def duplicate(self, name, new_name=None, at_offset=(2, 0, 0)):
        """Copy the named object (all parts), shifted by at_offset.

        Without new_name the copy is auto-named ``Name.001`` (no warning:
        that is what you asked for). An explicit new_name that is taken
        warns DuplicateNameWarning and auto-renames instead of
        overwriting. Returns the copy's actual name.
        """
        index = self._index_of(name, "duplicate")
        offset = _vec3(at_offset, "at_offset", "at_offset=(2, 0, 0)")
        if new_name is None:
            actual = _unique_name(name, self._labels)
        else:
            if not isinstance(new_name, str) or not new_name.strip():
                raise EasyError(f"new_name must be a non-empty string, "
                                f"got {new_name!r}. Example: new_name='Hero2'.",
                                code="E_BAD_NAME", what="bad object name",
                                where="new_name", fix="pass e.g. new_name='Hero2'",
                                try_this="new_name='Hero2'")
            new_name = new_name.strip()
            actual = _unique_name(new_name, self._labels)
            if actual != new_name:
                _warn_duplicate("object", new_name, actual)
        start, end = self._part_span(index)
        for mesh, mat, pos, rotate, scale, shadow in self._items[start:end]:
            self._items.append((mesh, mat,
                                tuple(pos[i] + offset[i] for i in range(3)),
                                rotate, scale, shadow))
        self._labels.append(actual)
        if getattr(self, "_part_counts", None) and \
                len(self._part_counts) == len(self._labels) - 1:
            self._part_counts.append(end - start)
        rec = dict(self._specs[index])
        rec["name"] = actual
        if "at" in rec:
            rec["at"] = [rec["at"][i] + offset[i] for i in range(3)]
        self._specs.append(rec)
        return actual

    # Named shortcuts: .box(...), .sphere(...), ...
    def stack(self, specs, at=(0, 0, 0)):
        """Place dict specs on top of each other -- no floating, no maths."""
        x, y, z = _vec3(at, "stack position", "at=(0, 0, 0)")
        for spec in specs:
            spec = dict(spec)
            spec["at"] = (x, y, z)
            z += self.add_item(spec)
        return self

    def row(self, spec, count=3, spacing=2.0, at=(0, 0, 0), axis="x"):
        """Repeat one spec in a line, centred on `at`."""
        count = self._count(count, "row")
        if axis not in ("x", "y"):
            raise EasyError(f"row axis must be 'x' or 'y', got {axis!r}.")
        x, y, z = _vec3(at, "row position", "at=(0, 0, 0)")
        for i in range(count):
            off = (i - (count - 1) / 2) * spacing
            item = dict(spec, at=(x + off, y, z) if axis == "x" else (x, y + off, z))
            self.add_item(item)
        return self

    def grid(self, spec, rows=3, cols=3, spacing=2.0, at=(0, 0, 0)):
        x, y, z = _vec3(at, "grid position", "at=(0, 0, 0)")
        for r in range(self._count(rows, "grid rows")):
            for c in range(self._count(cols, "grid cols")):
                self.add_item(dict(spec, at=(x + (c - (cols - 1) / 2) * spacing,
                                             y + (r - (rows - 1) / 2) * spacing, z)))
        return self

    def circle(self, spec, count=8, radius=3.0, at=(0, 0, 0), face_center=True):
        radius = _positive(radius, "circle radius", "radius=3")
        x, y, z = _vec3(at, "circle centre", "at=(0, 0, 0)")
        for i in range(self._count(count, "circle")):
            a = math.tau * i / count
            item = dict(spec, at=(x + radius * math.cos(a), y + radius * math.sin(a), z))
            if face_center and "rotate" not in item:
                item["rotate"] = (0, 0, math.degrees(a) + 90)
            self.add_item(item)
        return self

    @staticmethod
    def _count(value, what):
        if not isinstance(value, int) or value < 1:
            raise EasyError(f"{what} count must be a whole number >= 1, got {value!r}. "
                            "Example: count=4.")
        return value

    # -- output ------------------------------------------------------------
    def describe(self):
        """Plain dict summary -- verify a scene without rendering it."""
        return {
            "objects": len(self._labels),
            "labels": list(self._labels),
            "ground": self._ground is not None,
            "ground_auto_added": self.ground_auto_added,
            "shadow_catcher_ground": self._shadow_catcher_ground,
            "lighting": self._lighting,
            "camera": self._camera.get("view", "custom"),
            "mesh_parts": len(self._items) + (1 if self._ground else 0),
            "film": dict(self._film), "bounds": self.bounds(),
            "ground_color": getattr(self, "_ground_color", None)
                if self._ground else None,
            "ground_material": getattr(self, "_ground_material", None)
                if self._ground else None,
            "ground_size": getattr(self, "_ground_size", None)
                if self._ground else None,
            "ground_infinite": self.ground_infinite,
            "horizon_distance": (getattr(self, "_ground_size", 0) / 2.0
                if self._ground else None),
            "camera_pose": self.camera_pose(),
        }


    # -- film: say the shot, not the maths --------------------------------
    def shot(self, size="medium", subject_height=1.8, subject_width=None,
             aspect="16:9", lens_mm=None, at=(0, 0, 0), view=None):
        """Frame by film words: .shot('close_up', subject_height=1.8).

        Sets camera distance/target/fov so the subject fills the right
        part of frame. Returns self (chainable); plan in describe()['film'].
        """
        plan = _sibling("scene_film").shot_plan(
            size, subject_height=subject_height,
                         subject_width=subject_width, aspect=aspect,
                         lens_mm=lens_mm, at=at, view=view)
        self._film.update(plan)
        self.camera(plan["view"], target=tuple(plan["target"]),
                    distance=plan["distance"], fov=plan["fov"])
        return self

    def film(self, move="push", seconds=4.0, fps=24, aspect="16:9",
             easing="ease_in_out", **kw):
        """Attach a camera-move plan: .film('orbit', seconds=6, fps=24).

        Pure plan (no render): frames/eye/target per frame are in
        describe()['film']['path']; golden.make_video(spec, move=...)
        accepts the same move names.
        """
        _film = _sibling("scene_film")
        if move not in _film.CAMERA_MOVES:
            raise _unknown("camera move", move, _film.CAMERA_MOVES)
        cam = make_camera(view=self._camera.get("view", "hero"),
                          target=self._camera.get("target", (0, 0, 0.7)),
                          distance=self._camera.get("distance", 9.0),
                          fov=self._camera.get("fov"),
                          eye=self._camera.get("eye"))
        path = _film.camera_path(move, eye=tuple(cam.eye),
                           target=tuple(cam.target), seconds=seconds,
                           fps=fps, easing=easing,
                           fov=getattr(cam, "fov", 40) or 40, **kw)
        w, h = _film.resolution_for(aspect, height=720)
        self._film.update(move=move, seconds=float(seconds), fps=fps,
                          aspect=str(aspect), width=w, height=h,
                          frames=len(path), path=path)
        return self

    def lens(self, mm=35):
        """Set lens by millimetres: .lens(24) wide, .lens(85) portrait."""
        self._camera["fov"] = _sibling("scene_film").lens_to_fov(mm)
        self._film["lens_mm"] = float(mm)
        return self

    def look_at(self, target=(0, 0, 0.7)):
        self._camera["target"] = _vec3(target, "look_at target",
                                       "look_at((0, 0, 1))")
        return self

    def frame(self, bounds=None, aspect="16:9", lens_mm=35, margin=0.12,
              view="hero"):
        """Fit camera to bounds (default: everything added so far)."""
        plan = _sibling("scene_film").frame_bounds(
            bounds or self.bounds(), aspect=aspect,
                            lens_mm=lens_mm, margin=margin, view=view)
        self._film.update(plan)
        self.camera(view, target=tuple(plan["target"]),
                    distance=plan["distance"], fov=plan["fov"])
        return self

    def bounds(self):
        """Approx {min,max,center,size} of added items (ignores rotate)."""
        if not self._specs:
            return None
        lo = [1e18] * 3; hi = [-1e18] * 3
        for spec in self._specs:
            hx, hy, h = _item_extent(spec)
            at = spec.get("at", [0, 0, 0])
            for i, half in enumerate((hx, hy, 0.0)):
                lo[i] = min(lo[i], at[i] - half); hi[i] = max(hi[i], at[i] + half)
            hi[2] = max(hi[2], at[2] + h)
        return {"min": lo, "max": hi,
                "center": [(lo[i] + hi[i]) / 2 for i in range(3)],
                "size": [hi[i] - lo[i] for i in range(3)]}

    def spec(self):
        """JSON-able spec dict for golden check/preview/make_scene."""
        out = {"lighting": self._lighting, "items": [dict(s) for s in self._specs],
               "camera": {"view": self._camera.get("view", "hero"),
                          "target": list(self._camera.get("target", (0, 0, 0.7))),
                          "distance": self._camera.get("distance", 9.0)}}
        if self._camera.get("fov"): out["camera"]["fov"] = self._camera["fov"]
        if self._camera.get("eye"): out["camera"]["eye"] = list(self._camera["eye"])
        if self._ground is None: out["ground"] = None
        elif getattr(self,"_ground_spec",None):
            out["ground"]=self._ground_spec; out["ground_size"]=getattr(self,"_ground_size",24.0)
            if self.ground_infinite: out["ground_infinite"]=True
        if self._film:
            out["film"] = {k: v for k, v in self._film.items() if k != "path"}
        return out

    # -- arrangements film sets actually need ------------------------------
    def arc(self, spec, count=5, radius=4.0, at=(0, 0, 0), start=-60,
            end=60, face_center=True):
        """Items along an arc (colonnade / crowd / trees), degrees."""
        x, y, z = _vec3(at, "arc centre", "at=(0, 0, 0)")
        n = self._count(count, "arc")
        for i in range(n):
            a = math.radians(start + (end - start) * (i / max(1, n - 1)))
            item = dict(spec, at=(x + radius * math.sin(a),
                                  y + radius * math.cos(a), z))
            if face_center and "rotate" not in item:
                item["rotate"] = (0, 0, -math.degrees(a))
            self.add_item(item)
        return self

    def line_between(self, spec, start=(0, 0, 0), end=(6, 0, 0), count=5):
        """Evenly spaced items from start to end (fence, lamps, route)."""
        a = _vec3(start, "line start", "start=(-3, 0, 0)")
        b = _vec3(end, "line end", "end=(3, 0, 0)")
        n = self._count(count, "line_between")
        for i in range(n):
            t = i / max(1, n - 1)
            self.add_item(dict(spec, at=tuple(a[j] + (b[j] - a[j]) * t
                                              for j in range(3))))
        return self

    def scatter(self, spec, count=20, area=(10, 6), at=(0, 0, 0), seed=1,
                avoid_radius=1.5, scale_jitter=0.0):
        """Deterministic scatter (same seed = same set, every render)."""
        import random as _random
        rng = _random.Random(seed)
        x, y, z = _vec3(at, "scatter centre", "at=(0, 0, 0)")
        placed, tries = 0, 0
        while placed < self._count(count, "scatter") and tries < count * 50:
            tries += 1
            px = x + rng.uniform(-area[0] / 2, area[0] / 2)
            py = y + rng.uniform(-area[1] / 2, area[1] / 2)
            if math.hypot(px - x, py - y) < avoid_radius:
                continue
            item = dict(spec, at=(px, py, z))
            if scale_jitter:
                item["scale"] = max(0.1, 1 + rng.uniform(-scale_jitter, scale_jitter))
            if "rotate" not in item:
                item["rotate"] = (0, 0, rng.uniform(0, 360))
            self.add_item(item); placed += 1
        return self

    def stairs(self, count=6, width=2.0, rise=0.25, run=0.4, at=(0, 0, 0),
               color="stone", material=None):
        """Solid staircase climbing toward +Y."""
        x, y, z = _vec3(at, "stairs base", "at=(0, 0, 0)")
        for i in range(self._count(count, "stairs")):
            self.add_item({"shape": "box", "size": [width, run, rise * (i + 1)],
                           "at": (x, y + run * i, z), "color": color,
                           **({"material": material} if material else {})})
        return self

    def wall(self, length=8.0, height=3.0, thickness=0.3, at=(0, 0, 0),
             color="cream", material=None, rotate_z=0):
        """Backdrop wall centred at `at` (base z), facing the camera."""
        x, y, z = _vec3(at, "wall base", "at=(0, 3, 0)")
        self.add_item({"shape": "box", "size": [length, thickness, height],
                       "at": (x, y, z), "color": color,
                       "rotate": (0, 0, rotate_z),
                       **({"material": material} if material else {})})
        return self


# preset_scene/render_png: same lazy split (wave33); re-exported
# from scene_easy via __getattr__.
def preset_scene(name="studio"):
    """Ready-made scenes: 'studio', 'sunset', 'colonnade', 'product'."""
    key = str(name).strip().lower()
    if key == "studio":
        return (EasyScene(lighting="studio", ground="cream")
                .box(size=(2.4, 2.4, 0.5), color="stone")
                .sphere(radius=0.85, at=(0, 0, 0.5), material="glossy", color="teal")
                .camera("hero", distance=8)).build()
    if key == "sunset":
        return (EasyScene(lighting="sunset", ground="sand")
                .stack([{"shape": "cylinder", "radius": 1, "height": 1.25,
                         "material": "clay", "color": "terracotta"},
                        {"shape": "cylinder", "radius": 1.04, "height": 0.09,
                         "material": "gold"}])
                .vase(radius=0.5, height=1.4, at=(2.4, 0.6, 0), color="lapis")
                .camera("low", distance=9)).build()
    if key == "colonnade":
        return (EasyScene(lighting="morning", ground="stone")
                .row({"shape": "column", "radius": 0.32, "height": 3.4,
                      "material": "stone"}, count=5, spacing=1.9, at=(0, 1.6, 0))
                .box(size=(9.6, 1.1, 0.45), at=(0, 1.6, 3.4), material="stone")
                .camera("hero", target=(0, 0.8, 1.4), distance=13)).build()
    if key == "product":
        return (EasyScene(lighting="studio", ground="white")
                .cylinder(radius=1.1, height=0.25, color="charcoal")
                .torus(radius=0.7, tube=0.22, at=(0, 0, 0.25), material="copper")
                .camera("close", target=(0, 0, 0.6), distance=6)).build()
    raise _unknown("scene preset", name, ("studio", "sunset", "colonnade", "product"))


def render_png(scene_and_camera, path, width=1280, height=720):
    """Render (Scene, Camera) -- or an EasyScene -- to a PNG. Needs moderngl."""
    if isinstance(scene_and_camera, EasyScene):
        scene_and_camera = scene_and_camera.build()
    try:
        scene, camera = scene_and_camera
    except (TypeError, ValueError):
        raise EasyError("render_png needs (scene, camera) from make_scene()/build(), "
                        "or an EasyScene. Example: render_png(make_scene([...]), 'shot.png').") from None
    if not str(path).lower().endswith(".png"):
        raise EasyError(f"Output path must end in .png, got {path!r}. Example: 'shot.png'.")
    import sys
    if "ashen_core" not in sys.modules:
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in (os.environ.get("ASHEN_CORE_SRC"),
                     os.path.join(here, "..", "..", "Ashen Core", "src"),
                     os.path.join(here, "..", "..", "src")):
            if cand and os.path.isfile(os.path.join(
                    cand, "ashen_core", "renderer.py")):
                sys.path.insert(0, os.path.normpath(cand))
                break
    try:
        from ashen_core.renderer import Renderer
        from ashen_core.output import save_png
    except Exception as exc:
        raise EasyError(
            f"Rendering needs the Ashen Core renderer stack ({exc}). Scene building "
            "works without it. Fix: install Ashen Core with its dependencies "
            "(moderngl, Pillow) in this Python, then retry render_png.") from exc
    with Renderer(width=width, height=height) as renderer:
        rgb = renderer.render(scene, camera)
    save_png(path, rgb)
    return path


# cheat_sheet + film layer live in scene_film.py (wave33
# cold-import RAM), re-exported lazily via __getattr__ below.
# _item_extent stays here (EasyScene.bounds uses it).
