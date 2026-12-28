# EmberEngine SDK — Python builder, JSON schema, agent protocol, Rust CLI

Wave26 SDK surface. The dict spec is the wire format everywhere
(Python, JSON files, Rust CLI, agent protocol). Every `python` block on
this page is executed by `proof_wave26_sdk.py` / `tests/test_wave26_sdk.py`.
Setup: repo root, `PYTHONPATH=contrib`.

**Status (2026-12-28, wave39):** breadth 1,036/1,038, advanced
118/120 confirmed (A14-2 beauty PASS by Heitik's eye 2026-12-28);
candidate 1,037 = opt-in `pixel_compat=True`
(needs Heitik's ruling); **not Blender parity**. Still NO: real
N3060, A18-4 4K60
(gap 1.203×). Courtyard sequence 2.586× median; hero RAM default
0.9701× upstream. Full limits: STATUS.md.

## 1. Typed fluent builder (`ashen_easy.sdk.Scene`)

```python
from ashen_easy.sdk import Scene

scene = (Scene(name="hero", lighting="sunset", camera="hero")
         .box(size=(2, 2, 1), color="terracotta")
         .sphere(radius=0.6, at=(0, 0, 1), material="gold")
         .text("EMBER", size=1.2, at=(0, 0, 2.4), color="cream"))
assert len(scene) == 3
result = scene.check()
assert result.ok and result.errors == ()
plan = scene.preview()
assert plan["items"] == 3 and plan["scene_objects"] == 4  # + ground
assert plan["bounds"]["max"][2] > 2.4
spec = scene.spec()                 # fresh deep copy, plain JSON data
spec["items"].clear()
assert len(scene) == 3              # builder not corrupted
print(scene, plan["bounds"])
```

Typos fail at the call site, bad specs fail at `check()` with paths:

```python
from ashen_easy.sdk import Scene, SpecError

try:
    Scene().sphere(radius=0.6, colour="gold")   # British typo
    raise AssertionError("should have raised")
except TypeError as exc:
    assert "colour" in str(exc)

bad = Scene().add("pyramid").sphere(radius=-1)
result = bad.check()
assert not result.ok and len(result.errors) >= 2
try:
    result.raise_if_bad()
    raise AssertionError("should have raised")
except SpecError as exc:
    assert exc.errors and "pyramid" in str(exc)
print("errors:", [e["path"] for e in result.errors])
```

Round-trip: builder → JSON file → builder (the file is what the Rust
CLI and `cli_easy.py` read):

```python
import json, os, tempfile
from ashen_easy.sdk import Scene

scene = Scene(lighting="studio").torus(radius=0.8, tube=0.25, color="copper")
with tempfile.TemporaryDirectory() as tmp:
    path = scene.save(os.path.join(tmp, "ring.json"))
    loaded = Scene.from_spec(path)
    assert loaded.check().ok and loaded.spec()["items"] == scene.spec()["items"]
    assert json.load(open(path))["lighting"] == "studio"
print("round-trip ok")
```

## 2. JSON Schema (`ashen_easy.scene_schema`)

`SCENE_SCHEMA` / `PROTOCOL_SCHEMA` are JSON Schema draft 2020-12,
generated from the validator vocabularies (no drift). Validation is
two layers: structural (schema, with `$.items[0].shape` paths) and
semantic (cross-field rules from `validate_spec`).

```python
from ashen_easy.scene_schema import (
    SCENE_SCHEMA, PROTOCOL_SCHEMA, validate_scene_schema, schema_json)

assert SCENE_SCHEMA["$schema"].endswith("2020-12/schema")
assert set(SCENE_SCHEMA["$defs"]) == {"item", "film", "scene"}
good = {"items": [{"shape": "Sphere", "radius": 0.6, "color": "gold"}]}
assert validate_scene_schema(good)["ok"]          # case-insensitive choices
bad = validate_scene_schema({"preset": "studio", "items": [{"shape": "box"}]})
assert not bad["ok"] and bad["semantic_errors"]   # preset+items mixing
assert "ember/1" in schema_json("protocol")
print("schema ok:", SCENE_SCHEMA["$id"])
```

## 3. Agent protocol `ember/1` (`EmberClient` / `handle_request`)

One envelope for agents and tools; `render` is dry-run unless
`allow_render` is set. Malformed messages get an error envelope, never
an exception.

```python
from ashen_easy.sdk import EmberClient, Scene

client = EmberClient()
scene = Scene().sphere(radius=0.6, at=(0, 0, 1), color="gold")
resp = client.check(scene)
assert resp["ok"] and resp["id"] == 1 and resp["protocol"] == "ember/1"
resp = client.preview(scene)
assert resp["ok"] and resp["result"]["bounds"]["max"] == [0.6, 0.6, 2.2]
resp = client.request("check", spec={"preset": "studio",
                                     "items": [{"shape": "box"}]})
assert not resp["ok"] and resp["error"]["code"] == "E_SPEC"  # semantic layer
resp = client.request("check", spec={"items": [{"shape": "pyramid"}]})
assert not resp["ok"] and resp["error"]["code"] == "E_PROTOCOL"  # schema layer
resp = client.request("bogus-method")
assert not resp["ok"] and resp["error"]["code"] == "E_PROTOCOL"
print("protocol ok, next id would be", resp["id"] + 1)
```

Same protocol over stdin/stdout JSON-lines:
`python3 contrib/ashen_easy/cli_easy.py protocol`
(also `cli_easy.py schema scene|protocol` prints the schemas).

## 4. Rust CLI (`rust_cli/`, binary `ember`)

Zero-dependency Rust; validates/plans exactly like the Python checker
(parity-tested over a shared corpus), embeds the generated schemas.

```bash
cargo build --release --offline --manifest-path contrib/ashen_easy/rust_cli/Cargo.toml
ember check   scene.json [--json]     # exit 0 ok / 1 spec error / 2 usage
ember preview scene.json [--json]     # counts, approx bounds, render plan
ember film    scene.json [--json]
ember render  scene.json --dry-run    # real render: Python SDK
ember presets [shapes|colors|...] [--json]
ember schema  [scene|protocol]
echo '{"items":[{"shape":"box"}]}' | ember check - --json
```
