# EmberEngine production: stable API, plugins, asset matrix

Run from repo root with `PYTHONPATH=contrib`. Every `python` block on this
page is executed by `tests/test_wave26_phase6api.py`; if it is printed
here, it runs. Conventions from CHEAT_SHEET.md apply (Z-up, `at` is the
base of an item). See also EXAMPLES.md and GOLDEN.md.

**Status (2026-12-28, wave39):** breadth 1,036/1,038, advanced
118/120 confirmed (A14-2 beauty PASS by Heitik's eye 2026-12-28);
candidate 1,037 = opt-in `pixel_compat=True`
(needs Heitik's ruling); **not Blender parity**. Still NO: real
N3060, A18-4 4K60
(gap 1.203×). Courtyard sequence 2.586× median; hero RAM default
0.9701× upstream. Full limits: STATUS.md.

## 1. Versioning and the stability registry

`ashen_easy.__version__` / `API_VERSION` are semver. Names marked
**stable** (the golden path) keep working across the whole 1.x line: they
are only removed or re-signed in a new major, after a deprecation cycle.
**beta** names may change in a minor, **experimental** in any release.
Every name in `ashen_easy.__all__` is classified — an unclassified new
export shows up as experimental instead of silently shipping.

```python
import ashen_easy
from ashen_easy import api_stability as api

assert ashen_easy.__version__ == "1.0.0"
assert api.is_compatible("1.0.0") and not api.is_compatible("2.0.0")
assert api.require_api(">=1.0.0,<2.0.0")
stable = {e["name"] for e in api.list_api("stable")}
assert {"make_scene", "make_video", "check", "preview"} <= stable
assert {e["name"] for e in api.list_api("experimental")} == {"AgentPolicy","AgentRuntimeError","AgentSession","agent_runtime","roadmap_audit","verify_transcript"}
print(len(api.list_api()), "public names,", len(stable), "stable")
```

CI guard: snapshot the surface, diff a later snapshot. Removing or
re-signing a stable name is breaking (major bump); additions and
deprecations are minor.

```python
from ashen_easy import api_stability as api

before = api.snapshot()
after = api.snapshot()
after["entries"].pop("make_scene")                    # simulate removal
diff = api.diff_snapshots(before, after)
assert diff["breaking"] and diff["required_bump"] == "major"
assert api.diff_snapshots(before, before)["ok_for_minor"]
```

## 2. Deprecation

```python
import warnings
from ashen_easy.api_stability import deprecated

@deprecated(since="1.1.0", removed_in="2.0.0", replacement="make_scene")
def old_make(spec):
    return spec

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    assert old_make({"items": []}) == {"items": []}   # still works
assert issubclass(caught[0].category, DeprecationWarning)
```

## 3. Plugins

A plugin is a directory with `plugin.json`
(`name`, `version`, `api`, `entry: "module:register"`) or one `.py` file
with a `PLUGIN` dict and `register(api)`; installed packages may use the
`ashen_easy.plugins` entry-point group. Incompatible `api` ranges are
refused before any plugin code registers. `register(api)` can add hooks
(`scene_created`, `before_render`, `after_render`, `asset_loaded`,
`asset_saved`, `plugin_loaded`, or any custom name) and extensions
(`shape`, `material`, `format`, `node`, `exporter`, `importer`).
Disable/unload removes exactly what that plugin registered.

```python
import json, os, tempfile
from ashen_easy.plugins import PluginManager

with tempfile.TemporaryDirectory() as tmp:
    plug = os.path.join(tmp, "demo")
    os.makedirs(plug)
    with open(os.path.join(plug, "plugin.json"), "w") as fh:
        json.dump({"name": "demo", "version": "1.0.0",
                   "api": ">=1.0.0,<2.0.0", "entry": "demo:register"}, fh)
    with open(os.path.join(plug, "demo.py"), "w") as fh:
        fh.write("def register(api):\n"
                 "    api.register_hook('scene_created', lambda s: 'saw:' + s)\n"
                 "    api.register_extension('format', 'demoext', object())\n")
    mgr = PluginManager()
    assert mgr.load_directory(tmp) == {"loaded": ["demo"], "errors": {}}
    assert mgr.emit("scene_created", "hero")[0]["result"] == "saw:hero"
    assert mgr.list_extensions() == ["format:demoext"]
    mgr.disable("demo")
    assert mgr.emit("scene_created", "hero") == []
    assert mgr.list_extensions() == []
```

## 4. Asset compatibility matrix

Generated from the real format registry — never hand-maintained — plus
formats registered by loaded plugins. `status` is honest: `native`,
`native-basic` (subset, notes say what is missing), or `external`
(needs the named library/tool; `install_hint` says how).

```python
from ashen_easy.api_stability import asset_compatibility_matrix

matrix = asset_compatibility_matrix()
s = matrix["summary"]
assert s["total"] == s["native"] + s["external"] + s["plugin"]
assert s["roundtrip"] >= 30
by_ext = {e: r for r in matrix["formats"] for e in r["extensions"]}
for ext in ("glb", "gltf", "obj", "fbx", "stl", "ply", "usda", "dae"):
    assert by_ext[ext]["import"] and by_ext[ext]["export"], ext
assert by_ext["blend"]["status"] == "external"   # said plainly, not faked
print(s)
```
