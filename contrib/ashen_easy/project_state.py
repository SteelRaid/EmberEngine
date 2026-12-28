"""Persistent project state + reproducible agent operations (wave26 EXTRA).

This is an EXTRA module: its features are counted separately and are not
breadth/advanced parity rows.

A ``Project`` owns the full authored state of a film in plain data:

* scene      -- an ``EasyScene`` (items with resolved materials, labels,
                lighting + sun override, ground, camera, film plan/path)
* animation  -- named ``animation.Clip``\\ s (tracks, keys, easings,
                angle/extrapolation, explicit duration)
* materials  -- named ``materials.MaterialSpec``\\ s
* settings   -- arbitrary JSON-able agent/project settings
* seed       -- deterministic seed for scatter / derived random streams
* history    -- initial state, an operation log with before/after state
                hashes, a snapshot per operation, and an undo cursor

Guarantees (all exercised by tests/test_wave26_state.py):

* save/load round-trips the full state; the file is versioned
  (``ember-project`` v3), checksummed (SHA-256 over canonical JSON),
  written atomically, and byte-for-byte reproducible for the same state
  (no wall-clock timestamps unless the caller passes ``saved_at=``).
* v0 (bare golden spec), v1 and v2 files migrate forward to v3;
  future versions and checksum mismatches are rejected, never guessed.
* every mutation through ``apply()`` is recorded; ``replay()`` rebuilds
  the project from the initial state + operation log and verifies each
  recorded after-hash, so an agent run is exactly reproducible.
* undo/redo walk the snapshot cursor; a new operation truncates the
  redo branch.  Direct mutation of ``project.scene`` etc. is detected
  on the next ``apply()``/``save()`` and recorded as a ``checkpoint``
  operation, so the log never silently diverges from the state.
* a failed operation leaves the project exactly as it was.

Honest limits: procedural texture *objects* on items/ground cannot be
serialised (they are code, not data) -- capture raises ``ProjectError``
naming the object instead of silently dropping the texture.  Item
materials are stored resolved (colour/roughness/metallic/grain/
reflection), so a preset name such as ``"gold"`` round-trips as its
resolved values, visually identical.
"""
import copy
import hashlib
import json
import math
import os
import random
import tempfile

from .animation import EASINGS, Clip, Track
from .materials import MaterialSpec
from .scene_easy import LIGHTING_PRESETS, EasyScene, Sun, make_material

FORMAT = "ember-project"
CURRENT_VERSION = 3
SUPPORTED_VERSIONS = (0, 1, 2, 3)

# Operation names accepted by Project.apply().  Counted separately as
# EXTRA features; see proof_wave26_state.py.
OPERATIONS = (
    "add_object", "delete_object", "duplicate_object", "move_object",
    "rotate_object", "scale_object", "clear_objects", "scatter_objects",
    "set_lighting", "set_camera", "set_ground", "set_film",
    "set_material", "delete_material", "assign_material",
    "set_clip", "delete_clip", "add_keyframe", "delete_keyframe",
    "set_setting", "delete_setting", "set_seed", "rename_project",
    "checkpoint",
)


class ProjectError(ValueError):
    """Bad project data / operation, with the fix in the message."""


# ---------------------------------------------------------------------------
# Canonical JSON-able data
# ---------------------------------------------------------------------------

def canonicalize(value, path="$"):
    """Deep-copy ``value`` into deterministic JSON-able data.

    Tuples become lists, -0.0 becomes 0.0, dict keys must be strings.
    Anything else (sets, bytes, callables, NaN/inf, objects) raises
    ProjectError naming the path -- state is never silently coerced.
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProjectError(f"{path}: non-finite number {value!r} cannot "
                               "be stored in a project")
        return 0.0 if value == 0 else value
    if isinstance(value, (list, tuple)):
        return [canonicalize(v, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ProjectError(f"{path}: dict key {key!r} is not a string; "
                                   "project data needs string keys")
            out[key] = canonicalize(item, f"{path}.{key}")
        return out
    raise ProjectError(f"{path}: {type(value).__name__} {value!r} is not "
                       "JSON-able project data (use str/number/bool/None/"
                       "list/dict)")


def canonical_json(data):
    return json.dumps(canonicalize(data), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False)


def state_hash(state):
    """SHA-256 of the canonical JSON of a state dict."""
    return hashlib.sha256(canonical_json(state).encode("utf-8")).hexdigest()


def _check_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        raise ProjectError(f"seed must be an int or string, got {seed!r}; "
                           "example: Project(seed=42)")
    if isinstance(seed, str) and not seed.strip():
        raise ProjectError("seed string must be non-empty")
    return seed


# ---------------------------------------------------------------------------
# Scene capture / restore
# ---------------------------------------------------------------------------

def _resolved_material(mat, where):
    texture = getattr(mat, "texture", None)
    if texture is not None:
        raise ProjectError(
            f"{where} uses a procedural texture object "
            f"({type(texture).__name__}), which is code, not data, and "
            "cannot be saved in a project file. Bake/export it to an "
            "image asset and reference the asset in settings instead.")
    return {"color": mat.color, "roughness": float(mat.roughness),
            "metallic": float(mat.metallic), "grain": float(mat.grain),
            "reflection": float(mat.reflection)}


def _spec_reproduces(spec, resolved):
    """True when the authored spec alone rebuilds ``resolved`` exactly."""
    try:
        mat = make_material(spec.get("material"), color=spec.get("color"))
    except Exception:
        return False
    return _resolved_material(mat, "item") == resolved


def capture_scene(scene):
    """EasyScene -> plain dict capturing everything build() depends on."""
    items = []
    for index, (label, spec) in enumerate(zip(scene._labels, scene._specs)):
        start, _end = scene._part_span(index)
        resolved = _resolved_material(scene._items[start][1],
                                      f"object {label!r}")
        spec = canonicalize(copy.deepcopy(spec), f"$.scene.items[{index}]")
        if isinstance(spec.get("material"), dict) and \
                spec["material"] == resolved and "color" not in spec:
            # Material was injected from resolved data on a previous
            # restore; store it once, as resolved, to stay idempotent.
            del spec["material"]
        items.append({"label": label, "spec": spec, "material": resolved})
    ground = None
    if scene._ground is not None:
        mat, size = scene._ground
        resolved = _resolved_material(mat, "ground")
        authored = getattr(scene, "_ground_material", None)
        if isinstance(authored, dict) and authored == resolved:
            authored = None
        elif authored is not None and not isinstance(authored, (str, dict)):
            authored = resolved
        ground = {
            "color": canonicalize(getattr(scene, "_ground_color", None)),
            "material": canonicalize(authored),
            "resolved_material": resolved,
            "size": float(size),
            "infinite": bool(getattr(scene, "_ground_infinite", False)),
            "shadow_catcher": bool(scene._shadow_catcher_ground),
            "auto_added": bool(scene.ground_auto_added),
        }
    sun = None
    if scene._sun_override is not None:
        s = scene._sun_override
        sun = {"direction": [float(v) for v in s.direction],
               "power": float(s.power),
               "color": [float(v) for v in s.color]}
    return {
        "lighting": scene._lighting,
        "sun_override": sun,
        "ground": ground,
        "camera": canonicalize(scene._camera, "$.scene.camera"),
        "film": canonicalize(scene._film, "$.scene.film"),
        "labels": list(scene._labels),
        "items": items,
    }


def restore_scene(data):
    """Plain dict (from capture_scene) -> EasyScene, labels verified."""
    if not isinstance(data, dict):
        raise ProjectError(f"scene state must be a dict, got {data!r}")
    lighting = data.get("lighting", "noon")
    scene = EasyScene(lighting=lighting if lighting in LIGHTING_PRESETS
                      else "noon", ground=None)
    ground = data.get("ground")
    if ground is not None:
        material = ground.get("material")
        if material is None and ground.get("color") is None:
            material = ground.get("resolved_material")
        scene.ground(ground.get("color") or "white",
                     size=ground.get("size", 24.0),
                     material=material if material is not None else "matte",
                     shadow_catcher=bool(ground.get("shadow_catcher")),
                     infinite=bool(ground.get("infinite")))
        if material is None and ground.get("resolved_material") and \
                _resolved_material(scene._ground[0], "ground") != \
                ground["resolved_material"]:
            # Authored colour+preset did not reproduce the resolved
            # ground (e.g. a Material object was passed originally).
            scene.ground(ground.get("color") or "white",
                         size=ground.get("size", 24.0),
                         material=ground["resolved_material"],
                         shadow_catcher=bool(ground.get("shadow_catcher")),
                         infinite=bool(ground.get("infinite")))
        scene._ground_auto_added = bool(ground.get("auto_added"))
    for entry in data.get("items", []):
        spec = copy.deepcopy(entry["spec"])
        resolved = entry.get("material")
        if resolved and not _spec_reproduces(spec, resolved):
            spec.pop("color", None)
            spec.pop("texture", None)
            spec["material"] = dict(resolved)
        scene.add_item(spec)
    labels = data.get("labels")
    if labels is not None and list(labels) != scene.names:
        raise ProjectError(f"scene labels {labels!r} do not match restored "
                           f"objects {scene.names!r}; file is inconsistent")
    camera = copy.deepcopy(data.get("camera") or {})
    for key in ("target", "eye"):
        if isinstance(camera.get(key), list):
            camera[key] = tuple(camera[key])
    if camera:
        scene._camera = camera
    scene._film = copy.deepcopy(data.get("film") or {})
    sun = data.get("sun_override")
    if sun is not None:
        scene._sun_override = Sun(tuple(sun["direction"]), float(sun["power"]),
                                  tuple(sun["color"]))
    scene._lighting = lighting
    return scene


# ---------------------------------------------------------------------------
# Animation / materials capture / restore
# ---------------------------------------------------------------------------

def _easing_name(easing, where):
    if easing is None:
        return "linear"
    if isinstance(easing, str):
        return easing
    for name, fn in EASINGS.items():
        if fn is easing:
            return name
    raise ProjectError(f"{where}: easing callable {easing!r} has no "
                       "registered name and cannot be saved; use a named "
                       f"easing from {sorted(EASINGS)}")


def capture_clip(clip):
    tracks = {}
    for name, track in clip.tracks.items():
        tracks[name] = {
            "angle": bool(track.angle),
            "extrapolation": track.extrapolation,
            "keys": [{"time": float(k.time),
                      "value": canonicalize(k.value),
                      "easing": _easing_name(k.easing,
                                             f"clip {clip.name!r} track {name!r}")}
                     for k in track.keys],
        }
    return {"name": clip.name, "duration": clip._duration, "tracks": tracks}


def restore_clip(data):
    if not isinstance(data, dict) or "name" not in data:
        raise ProjectError(f"clip state must be a dict with a name, got {data!r}")
    clip = Clip(str(data["name"]), duration=data.get("duration"))
    for track_name, track_data in (data.get("tracks") or {}).items():
        if isinstance(track_data, list):  # v1 shorthand: [[time, value], ...]
            track_data = {"keys": [{"time": k[0], "value": k[1],
                                    "easing": k[2] if len(k) > 2 else "linear"}
                                   for k in track_data]}
        track = Track(track_name, angle=bool(track_data.get("angle")),
                      extrapolation=track_data.get("extrapolation", "clamp"))
        for key in track_data.get("keys", []):
            value = key["value"]
            track.add(float(key["time"]),
                      tuple(value) if isinstance(value, list) else value,
                      key.get("easing", "linear"))
        clip.add_track(track)
    return clip


def capture_material(spec):
    return spec.as_dict()


def restore_material(name, data):
    if isinstance(data, MaterialSpec):
        return data
    if not isinstance(data, dict) or "color" not in data:
        raise ProjectError(f"material {name!r} must be a dict with a color, "
                           f"got {data!r}")
    fields = {k: data[k] for k in
              ("color", "roughness", "metallic", "grain", "reflection",
               "category", "note") if k in data}
    return MaterialSpec(name=str(data.get("name", name)), **fields)


# ---------------------------------------------------------------------------
# Format migration: v0/v1/v2 -> v3
# ---------------------------------------------------------------------------

def _state_from_parts(name, seed, scene, clips, materials, settings):
    return {"name": name, "seed": seed, "scene": scene,
            "animation": {"clips": clips}, "materials": materials,
            "settings": settings}


def _scene_dict_from_spec(spec):
    """Golden spec dict -> captured-scene dict (via a real EasyScene)."""
    scene = EasyScene(lighting=spec.get("lighting", "noon")
                      if spec.get("lighting", "noon") in LIGHTING_PRESETS
                      else "noon",
                      ground=spec.get("ground", "sage"),
                      ground_size=spec.get("ground_size", 24.0))
    if spec.get("ground_infinite"):
        scene.infinite_ground(spec.get("ground") or "sage")
    camera = spec.get("camera") or {}
    if camera:
        scene.camera(camera.get("view", "hero"),
                     target=tuple(camera["target"]) if camera.get("target")
                     else None,
                     distance=camera.get("distance"),
                     fov=camera.get("fov"),
                     eye=tuple(camera["eye"]) if camera.get("eye") else None)
    for item in spec.get("items", []):
        scene.add_item(copy.deepcopy(item))
    if spec.get("film"):
        scene._film = canonicalize(spec["film"])
    return capture_scene(scene)


def migrate(data):
    """Any supported project dict -> current (v3) dict.  Pure function."""
    if not isinstance(data, dict):
        raise ProjectError(f"project data must be a dict, got {data!r}")
    data = copy.deepcopy(data)
    version = data.get("version")
    if version is None:
        if "items" not in data:
            raise ProjectError("unrecognised project data: no version and "
                               "no items; expected an ember-project file "
                               "or a golden scene spec")
        version = 0
    if isinstance(version, bool) or not isinstance(version, int):
        raise ProjectError(f"project version must be an int, got {version!r}")
    if version > CURRENT_VERSION:
        raise ProjectError(f"project version {version} is newer than this "
                           f"build supports (max {CURRENT_VERSION}); upgrade "
                           "EmberEngine instead of guessing the format")
    if version < 0:
        raise ProjectError(f"project version {version} is invalid")

    if version == 0:  # bare golden spec
        state = _state_from_parts(
            data.get("name", "untitled"), _check_seed(data.get("seed", 1)),
            _scene_dict_from_spec(data), {}, {}, data.get("settings", {}))
        version = 2
    elif version == 1:
        clips = {}
        for clip_name, tracks in (data.get("clips") or {}).items():
            clips[clip_name] = capture_clip(restore_clip(
                {"name": clip_name, "tracks": tracks}))
        materials = {name: capture_material(restore_material(name, mat))
                     for name, mat in (data.get("materials") or {}).items()}
        state = _state_from_parts(
            data.get("name", "untitled"), _check_seed(data.get("seed", 1)),
            _scene_dict_from_spec(data), clips, materials,
            data.get("settings", {}))
        version = 2
    elif version == 2:
        if data.get("format") not in (None, FORMAT):
            raise ProjectError(f"unknown project format {data.get('format')!r}; "
                               f"expected {FORMAT!r}")
        state = data.get("state")
        if not isinstance(state, dict):
            # v2 flat layout: parts at top level.
            state = _state_from_parts(
                data.get("name", "untitled"),
                _check_seed(data.get("seed", 1)), data.get("scene"),
                (data.get("animation") or {}).get("clips", {}),
                data.get("materials", {}), data.get("settings", {}))
        version = 2
    else:  # version == 3, current
        if data.get("format") != FORMAT:
            raise ProjectError(f"unknown project format {data.get('format')!r}; "
                               f"expected {FORMAT!r}")
        checksum = data.get("checksum")
        body = {k: data[k] for k in ("format", "version", "state", "history")
                if k in data}
        if checksum is not None and checksum != state_hash(body):
            raise ProjectError("project checksum mismatch: the file is "
                               "corrupt or was edited by hand; refusing to "
                               "load it (restore from a known-good copy)")
        return data

    # v2 -> v3: seed the history with the migrated state as initial.
    state = canonicalize(state)
    _validate_state(state)
    history = {"initial": copy.deepcopy(state), "ops": [],
               "snapshots": [copy.deepcopy(state)], "cursor": 0}
    out = {"format": FORMAT, "version": CURRENT_VERSION,
           "state": state, "history": history}
    out["checksum"] = state_hash(out)
    return out


def _validate_state(state):
    if not isinstance(state, dict):
        raise ProjectError(f"project state must be a dict, got {state!r}")
    for key in ("name", "seed", "scene", "animation", "materials", "settings"):
        if key not in state:
            raise ProjectError(f"project state is missing {key!r}")
    _check_seed(state["seed"])
    if not isinstance(state["settings"], dict):
        raise ProjectError("project settings must be a dict")
    # Constructing the real objects is the validation: bad items, keys or
    # materials raise here with their own precise errors.
    restore_scene(state["scene"])
    for clip in (state["animation"].get("clips") or {}).values():
        restore_clip(clip)
    for name, mat in (state["materials"] or {}).items():
        restore_material(name, mat)


# ---------------------------------------------------------------------------
# Project
# ---------------------------------------------------------------------------

class Project:
    """Full persistent state of one film + reproducible operation log."""

    def __init__(self, name="untitled", seed=1, scene=None, clips=None,
                 materials=None, settings=None, history_limit=None):
        self.name = str(name)
        self.seed = _check_seed(seed)
        self.scene = scene if scene is not None else EasyScene()
        self.clips = {}
        for clip_name, clip in (clips or {}).items():
            self.clips[str(clip_name)] = clip if isinstance(clip, Clip) \
                else restore_clip(dict(clip, name=clip.get("name", clip_name)))
        self.materials = {str(n): restore_material(str(n), m)
                          for n, m in (materials or {}).items()}
        self.settings = canonicalize(settings or {}, "$.settings")
        if history_limit is not None and (isinstance(history_limit, bool)
                                          or not isinstance(history_limit, int)
                                          or history_limit < 1):
            raise ProjectError(f"history_limit must be a positive int or "
                               f"None, got {history_limit!r}")
        self.history_limit = history_limit
        initial = self.capture_state()
        self._initial = copy.deepcopy(initial)
        self._ops = []
        self._snapshots = [initial]
        self._cursor = 0
        self._next_seq = 1

    # -- state capture / restore ------------------------------------------
    def capture_state(self):
        return canonicalize({
            "name": self.name,
            "seed": self.seed,
            "scene": capture_scene(self.scene),
            "animation": {"clips": {n: capture_clip(c)
                                    for n, c in self.clips.items()}},
            "materials": {n: capture_material(m)
                          for n, m in self.materials.items()},
            "settings": self.settings,
        })

    def _restore_state(self, state):
        state = canonicalize(copy.deepcopy(state))
        self.name = str(state["name"])
        self.seed = _check_seed(state["seed"])
        self.scene = restore_scene(state["scene"])
        self.clips = {n: restore_clip(c) for n, c in
                      (state["animation"].get("clips") or {}).items()}
        self.materials = {n: restore_material(n, m) for n, m in
                          (state["materials"] or {}).items()}
        self.settings = state["settings"]

    @property
    def state(self):
        return self.capture_state()

    def hash(self):
        return state_hash(self.capture_state())

    # -- deterministic randomness ------------------------------------------
    def derived_seed(self, stream="scatter", seq=None):
        """Stable int seed from (project seed, stream, operation seq)."""
        seq = self._next_seq if seq is None else seq
        digest = hashlib.sha256(
            f"{self.seed}:{stream}:{seq}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big")

    def rng(self, stream="default"):
        """random.Random seeded deterministically from the project seed."""
        return random.Random(self.derived_seed(stream, seq=0))

    # -- history ------------------------------------------------------------
    @property
    def can_undo(self):
        return self._cursor > 0

    @property
    def can_redo(self):
        return self._cursor < len(self._ops)

    def history_info(self):
        return {"operations": len(self._ops), "cursor": self._cursor,
                "can_undo": self.can_undo, "can_redo": self.can_redo,
                "snapshots": len(self._snapshots),
                "initial_hash": state_hash(self._initial),
                "current_hash": self.hash()}

    def operation_log(self):
        return copy.deepcopy(self._ops)

    def _sync_direct_mutation(self):
        """Record direct .scene/.clips/... edits as a checkpoint op."""
        current = self.capture_state()
        if current != self._snapshots[self._cursor]:
            self._record("checkpoint", {"label": "direct mutation",
                                        "state": current}, current)

    def checkpoint(self, label="checkpoint"):
        """Record the current (possibly directly mutated) state as an op."""
        current = self.capture_state()
        if current == self._snapshots[self._cursor]:
            return None
        return self._record("checkpoint",
                            {"label": str(label), "state": current}, current)

    def _record(self, op, args, after_state):
        del self._ops[self._cursor:]
        del self._snapshots[self._cursor + 1:]
        before = self._snapshots[self._cursor]
        entry = {"seq": self._next_seq, "op": op,
                 "args": canonicalize(args, f"$.ops.{op}"),
                 "before": state_hash(before),
                 "after": state_hash(after_state)}
        self._next_seq += 1
        self._ops.append(entry)
        self._snapshots.append(copy.deepcopy(after_state))
        self._cursor += 1
        if self.history_limit and len(self._ops) > self.history_limit:
            drop = len(self._ops) - self.history_limit
            del self._ops[:drop]
            del self._snapshots[:drop]
            self._cursor -= drop
            self._initial = copy.deepcopy(self._snapshots[0])
        return copy.deepcopy(entry)

    def undo(self):
        """Step one operation back.  Returns False at the start."""
        self._sync_direct_mutation()
        if not self.can_undo:
            return False
        self._cursor -= 1
        self._restore_state(self._snapshots[self._cursor])
        return True

    def redo(self):
        """Re-apply the next undone operation.  False at the end."""
        self._sync_direct_mutation()
        if not self.can_redo:
            return False
        self._cursor += 1
        self._restore_state(self._snapshots[self._cursor])
        return True

    # -- operations ---------------------------------------------------------
    def apply(self, op, **args):
        """Apply one recorded operation; returns its log entry.

        ``apply("add_object", item={...})`` or ``apply({"op": ...,
        "args": {...}})``.  A failing operation restores the exact
        prior state and re-raises.
        """
        if isinstance(op, dict):
            args = dict(op.get("args") or {}, **args)
            op = op.get("op")
        if op not in OPERATIONS:
            raise ProjectError(f"unknown operation {op!r}; valid: "
                               f"{', '.join(OPERATIONS)}")
        self._sync_direct_mutation()
        before_state = self._snapshots[self._cursor]
        seq = self._next_seq
        try:
            self._dispatch(op, canonicalize(args, f"$.ops.{op}"), seq)
            after_state = self.capture_state()
        except Exception:
            self._restore_state(before_state)
            raise
        return self._record(op, args, after_state)

    def _item_index(self, name, verb):
        labels = self.scene.names
        if name not in labels:
            raise ProjectError(f"cannot {verb} {name!r}: no object with "
                               f"that name. Objects: {labels or 'none yet'}")
        return labels.index(name)

    def _edit_item_spec(self, name, verb, edit):
        state = self.capture_state()
        index = self._item_index(name, verb)
        edit(state["scene"]["items"][index]["spec"])
        self._restore_state(state)

    def _dispatch(self, op, args, seq):
        scene = self.scene
        if op == "add_object":
            scene.add_item(copy.deepcopy(args["item"]))
        elif op == "delete_object":
            scene.delete(args["name"])
        elif op == "duplicate_object":
            scene.duplicate(args["name"], args.get("new_name"),
                            tuple(args.get("at_offset", (2, 0, 0))))
        elif op == "move_object":
            self._edit_item_spec(args["name"], "move",
                                 lambda s: s.update(at=list(args["at"])))
        elif op == "rotate_object":
            self._edit_item_spec(args["name"], "rotate",
                                 lambda s: s.update(rotate=list(args["rotate"])))
        elif op == "scale_object":
            self._edit_item_spec(args["name"], "scale",
                                 lambda s: s.update(scale=args["scale"]))
        elif op == "clear_objects":
            state = self.capture_state()
            state["scene"]["items"] = []
            state["scene"]["labels"] = []
            self._restore_state(state)
        elif op == "scatter_objects":
            seed = args.get("seed")
            if seed is None:
                seed = self.derived_seed("scatter", seq)
            scene.scatter(copy.deepcopy(args["item"]),
                          count=args.get("count", 20),
                          area=tuple(args.get("area", (10, 6))),
                          at=tuple(args.get("at", (0, 0, 0))), seed=seed,
                          avoid_radius=args.get("avoid_radius", 1.5),
                          scale_jitter=args.get("scale_jitter", 0.0))
        elif op == "set_lighting":
            if args.get("direction") is not None:
                scene.sun(direction=tuple(args["direction"]),
                          power=args.get("power"))
            else:
                scene.sun(args.get("preset", "noon"), power=args.get("power"))
        elif op == "set_camera":
            scene.camera(args.get("view", "hero"),
                         target=tuple(args["target"]) if args.get("target")
                         else None,
                         distance=args.get("distance"), fov=args.get("fov"),
                         eye=tuple(args["eye"]) if args.get("eye") else None)
        elif op == "set_ground":
            if args.get("color") is None and not args.get("enabled", True):
                scene.ground(None)
            else:
                scene.ground(args.get("color", "sage"),
                             size=args.get("size", 24.0),
                             material=args.get("material", "matte"),
                             shadow_catcher=bool(args.get("shadow_catcher")),
                             infinite=bool(args.get("infinite")))
        elif op == "set_film":
            scene.film(args.get("move", "push"),
                       seconds=args.get("seconds", 4.0),
                       fps=args.get("fps", 24),
                       aspect=args.get("aspect", "16:9"),
                       easing=args.get("easing", "ease_in_out"))
        elif op == "set_material":
            name = str(args["name"])
            self.materials[name] = restore_material(name, args["material"])
        elif op == "delete_material":
            if args["name"] not in self.materials:
                raise ProjectError(f"cannot delete material {args['name']!r}: "
                                   f"materials: {sorted(self.materials)}")
            del self.materials[args["name"]]
        elif op == "assign_material":
            if args["material"] not in self.materials:
                raise ProjectError(f"unknown material {args['material']!r}; "
                                   f"materials: {sorted(self.materials)}")
            kwargs = self.materials[args["material"]].kwargs()

            def assign(spec, kwargs=kwargs):
                spec.pop("color", None)
                spec["material"] = dict(kwargs)
            self._edit_item_spec(args["object"], "assign material to", assign)
        elif op == "set_clip":
            clip = restore_clip(dict(args["clip"],
                                     name=args["clip"].get("name",
                                                           args.get("name"))))
            self.clips[clip.name] = clip
        elif op == "delete_clip":
            if args["name"] not in self.clips:
                raise ProjectError(f"cannot delete clip {args['name']!r}: "
                                   f"clips: {sorted(self.clips)}")
            del self.clips[args["name"]]
        elif op == "add_keyframe":
            clip = self.clips.get(args["clip"])
            if clip is None:
                clip = self.clips[args["clip"]] = Clip(str(args["clip"]))
            value = args["value"]
            clip.key(args["track"], float(args["time"]),
                     tuple(value) if isinstance(value, list) else value,
                     args.get("easing", "linear"),
                     angle=bool(args.get("angle")))
            track = clip.tracks[args["track"]]
            if args.get("extrapolation"):
                if args["extrapolation"] not in ("clamp", "loop", "pingpong",
                                                  "extend"):
                    raise ProjectError("extrapolation must be clamp/loop/"
                                       f"pingpong/extend, got "
                                       f"{args['extrapolation']!r}")
                track.extrapolation = args["extrapolation"]
        elif op == "delete_keyframe":
            clip = self.clips.get(args["clip"])
            track = clip.tracks.get(args["track"]) if clip else None
            if track is None:
                raise ProjectError(f"no track {args['track']!r} in clip "
                                   f"{args['clip']!r}")
            keys = [k for k in track.keys if k.time != float(args["time"])]
            if len(keys) == len(track.keys):
                raise ProjectError(f"track {args['track']!r} has no key at "
                                   f"t={args['time']}")
            new_track = Track(track.name, angle=track.angle,
                              extrapolation=track.extrapolation)
            for key in keys:
                new_track.add(key.time, key.value, key.easing)
            clip.add_track(new_track)
        elif op == "set_setting":
            self.settings[str(args["key"])] = canonicalize(args.get("value"))
        elif op == "delete_setting":
            if args["key"] not in self.settings:
                raise ProjectError(f"cannot delete setting {args['key']!r}: "
                                   f"settings: {sorted(self.settings)}")
            del self.settings[args["key"]]
        elif op == "set_seed":
            self.seed = _check_seed(args["seed"])
        elif op == "rename_project":
            self.name = str(args["name"])
        elif op == "checkpoint":
            self._restore_state(args["state"])
        else:  # pragma: no cover - OPERATIONS guard in apply()
            raise ProjectError(f"unknown operation {op!r}")

    # Convenience wrappers (each is one recorded operation).
    def add_object(self, item):
        return self.apply("add_object", item=item)

    def delete_object(self, name):
        return self.apply("delete_object", name=name)

    def set_setting(self, key, value):
        return self.apply("set_setting", key=key, value=value)

    def add_keyframe(self, clip, track, time, value, easing="linear", **kw):
        return self.apply("add_keyframe", clip=clip, track=track, time=time,
                          value=value, easing=easing, **kw)

    # -- replay / verification ---------------------------------------------
    @classmethod
    def replay(cls, initial_state, ops, verify=True):
        """Rebuild a project from an initial state + operation log.

        With ``verify`` (default) each replayed after-hash must equal
        the recorded one, proving the run reproduces exactly.
        """
        project = cls.__new__(cls)
        project.history_limit = None
        project._restore_state(initial_state)
        initial = project.capture_state()
        project._initial = copy.deepcopy(initial)
        project._ops = []
        project._snapshots = [initial]
        project._cursor = 0
        project._next_seq = 1
        for entry in ops:
            if isinstance(entry, dict) and "op" in entry:
                seq = entry.get("seq", project._next_seq)
                project._next_seq = seq
                before = project.capture_state()
                if verify and entry.get("before") not in (None,
                                                          state_hash(before)):
                    raise ProjectError(
                        f"replay diverged before seq {seq} ({entry['op']}): "
                        "recorded before-hash does not match replayed state")
                project._dispatch(entry["op"],
                                  canonicalize(entry.get("args") or {}), seq)
                after = project.capture_state()
                if verify and entry.get("after") not in (None,
                                                         state_hash(after)):
                    raise ProjectError(
                        f"replay diverged at seq {seq} ({entry['op']}): "
                        f"recorded after-hash {entry.get('after')} != "
                        f"replayed {state_hash(after)}")
                project._record(entry["op"], entry.get("args") or {}, after)
            else:
                raise ProjectError(f"operation log entry must be a dict "
                                   f"with an 'op', got {entry!r}")
        return project

    def verify(self):
        """Replay the whole log (incl. redo branch) and compare hashes."""
        replayed = Project.replay(self._initial, self._ops, verify=True)
        ok = replayed.hash() == state_hash(self._snapshots[-1])
        return {"ok": ok, "operations_checked": len(self._ops),
                "initial_hash": state_hash(self._initial),
                "final_hash": replayed.hash(),
                "current_hash": self.hash(), "cursor": self._cursor}

    # -- serialisation -------------------------------------------------------
    def to_dict(self, saved_at=None):
        self._sync_direct_mutation()
        history = {"initial": copy.deepcopy(self._initial),
                   "ops": copy.deepcopy(self._ops),
                   "snapshots": copy.deepcopy(self._snapshots),
                   "cursor": self._cursor}
        out = {"format": FORMAT, "version": CURRENT_VERSION,
               "state": self.capture_state(), "history": history}
        if saved_at is not None:
            out["saved_at"] = str(saved_at)
        out["checksum"] = state_hash(
            {k: out[k] for k in ("format", "version", "state", "history")})
        return out

    @classmethod
    def from_dict(cls, data):
        data = migrate(data)
        state, history = data["state"], data["history"]
        _validate_state(state)
        ops, snapshots = history.get("ops", []), history.get("snapshots", [])
        cursor = history.get("cursor", len(ops))
        if len(snapshots) != len(ops) + 1:
            raise ProjectError(f"history has {len(ops)} operations but "
                               f"{len(snapshots)} snapshots (expected "
                               f"{len(ops) + 1}); file is inconsistent")
        if not 0 <= cursor <= len(ops):
            raise ProjectError(f"history cursor {cursor} outside "
                               f"0..{len(ops)}")
        if snapshots[cursor] != canonicalize(state):
            raise ProjectError("saved state does not match the history "
                               "snapshot at the cursor; file is inconsistent")
        for entry, before, after in zip(ops, snapshots, snapshots[1:]):
            if entry.get("before") != state_hash(before) or \
                    entry.get("after") != state_hash(after):
                raise ProjectError(f"history hash chain broken at seq "
                                   f"{entry.get('seq')} ({entry.get('op')})")
        project = cls.__new__(cls)
        project.history_limit = None
        project._restore_state(state)
        project._initial = copy.deepcopy(history["initial"])
        project._ops = copy.deepcopy(ops)
        project._snapshots = copy.deepcopy(snapshots)
        project._cursor = cursor
        project._next_seq = (ops[-1]["seq"] + 1) if ops else 1
        return project

    def dumps(self, saved_at=None):
        """Deterministic JSON text (same state -> same bytes)."""
        return json.dumps(self.to_dict(saved_at=saved_at), sort_keys=True,
                          indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def loads(cls, text):
        try:
            data = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise ProjectError(f"project text is not valid JSON: {exc}") \
                from exc
        return cls.from_dict(data)

    def save(self, path, saved_at=None):
        """Atomically write the project file; returns the path."""
        text = self.dumps(saved_at=saved_at)
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".ember-project-",
                                   suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return path

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as handle:
            return cls.loads(handle.read())

    def save_operation_log(self, path):
        """Write the op log as deterministic JSON Lines (one op/line)."""
        self._sync_direct_mutation()
        lines = "".join(canonical_json(entry) + "\n" for entry in self._ops)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(lines)
        return path


def load_project(path):
    return Project.load(path)


def save_project(project, path, saved_at=None):
    return project.save(path, saved_at=saved_at)


__all__ = ["FORMAT", "CURRENT_VERSION", "SUPPORTED_VERSIONS", "OPERATIONS",
           "Project", "ProjectError", "canonicalize", "canonical_json",
           "state_hash", "capture_scene", "restore_scene", "capture_clip",
           "restore_clip", "capture_material", "restore_material",
           "migrate", "load_project", "save_project"]
