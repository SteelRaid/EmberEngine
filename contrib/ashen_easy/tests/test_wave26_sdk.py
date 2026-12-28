"""Wave26 SDK: typed builder, JSON schema/protocol, Rust CLI parity, docs.
    PYTHONPATH=contrib python3 -m unittest ashen_easy.tests.test_wave26_sdk
Rust parity uses rust_cli/target/{release,debug}/ember if built
(proof_wave26_sdk.py builds it); skipped with reason otherwise.
"""
import io, json, os, re, subprocess, sys, tempfile, unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__)); EASY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EASY, ".."))
import ashen_easy
from ashen_easy import cli_easy
from ashen_easy.scene_schema import (
    PROTOCOL_SCHEMA, SCENE_SCHEMA, handle_request, schema_json,
    validate_against_schema, validate_protocol, validate_scene_schema)
from ashen_easy.sdk import CheckResult, EmberClient, Scene, SpecError

EMBER = next((p for p in (
    os.path.join(EASY, "rust_cli", "target", "release", "ember"),
    os.path.join(EASY, "rust_cli", "target", "debug", "ember"))
    if os.path.isfile(p)), None)

CORPUS = [
    {"lighting": "sunset", "items": [{"shape": "sphere", "radius": 0.6,
                                      "at": [0, 0, 1], "color": "gold"}]},
    {"preset": "colonnade"},
    [{"shape": "box", "size": [2, 2, 1], "color": "terracotta"}],
    {"camera": {"eye": [4, -7, 3], "target": [0, 0, 0.7], "fov": 40},
     "items": [{"shape": "text", "text": "EMBER", "size": 1.2}]},
    {"film": {"shot": "close_up", "move": "push", "seconds": 2, "fps": 24},
     "items": [{"shape": "torus", "radius": 0.8, "tube": 0.25}]},
    {"items": [{"shape": "pyramid"}]},
    {"bogus": 1, "items": [{"shape": "box", "radius": -1, "colour": "red"}]},
    {"preset": "studio", "items": [{"shape": "box"}]},
    {"items": [{"shape": "text"}]},
    {"items": [{"shape": "torus", "radius": 0.5, "tube": 0.9}]},
    {"camera": {"eye": [0, 0, 0.7], "target": [0, 0, 0.7]},
     "items": [{"shape": "box"}]},
    {"width": 8, "output": "shot.jpg", "items": [{"shape": "box"}]},
    {"lighting": "midnight", "items": [{"shape": "box", "scale": [1, 0, 1],
                                        "sides": 2, "shadow": "yes"}]},
    {"items": [{"shape": "box", "material": {"roughness": 2, "bogus": 1}}]},
    {"items": "not-a-list"},
    {"film": {"shot": "huge", "fps": 999}, "items": [{"shape": "box"}]},
]


class TestSdkBuilder(unittest.TestCase):
    def test_fluent_check_preview_spec_copy(self):
        scene = (Scene(name="hero", lighting="sunset")
                 .box(size=(2, 2, 1), color="terracotta")
                 .sphere(radius=0.6, at=(0, 0, 1), material="gold"))
        self.assertEqual(len(scene), 2)
        result = scene.check()
        self.assertIsInstance(result, CheckResult)
        self.assertTrue(result.ok)
        self.assertEqual(scene.preview()["scene_objects"], 3)
        spec = scene.spec(); spec["items"].clear()
        self.assertEqual(len(scene), 2)

    def test_typo_and_bad_spec(self):
        with self.assertRaises(TypeError):
            Scene().sphere(colour="gold")
        bad = Scene().add("pyramid").sphere(radius=-1)
        self.assertFalse(bad.check().ok)
        with self.assertRaises(SpecError):
            bad.check().raise_if_bad()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SpecError):
                bad.save(os.path.join(tmp, "bad.json"))

    def test_roundtrip_and_from_spec_forms(self):
        scene = Scene(lighting="studio").torus(radius=0.8, tube=0.25)
        with tempfile.TemporaryDirectory() as tmp:
            path = scene.save(os.path.join(tmp, "ring.json"))
            self.assertEqual(Scene.from_spec(path).spec()["items"],
                             scene.spec()["items"])
        self.assertTrue(Scene.from_spec(scene.to_json()).check().ok)
        self.assertTrue(Scene.from_spec([{"shape": "box"}]).check().ok)
        with self.assertRaises(SpecError):
            Scene.from_spec(42)

    def test_lazy_export_and_registry_beta(self):
        self.assertIn("sdk", ashen_easy.__all__)
        self.assertIn("scene_schema", ashen_easy.__all__)
        from ashen_easy import api_stability as api
        beta = {e["name"] for e in api.list_api("beta")}
        self.assertTrue({"sdk", "scene_schema"} <= beta)


class TestSchema(unittest.TestCase):
    def test_schema_shape_and_generated_files_no_drift(self):
        self.assertEqual(SCENE_SCHEMA["$defs"]["item"]["properties"]
                         ["shape"]["enum"], list(cli_easy.SHAPES))
        for name in ("scene", "protocol"):
            path = os.path.join(EASY, "rust_cli", f"{name}.schema.json")
            with open(path, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), schema_json(name),
                                 f"{name}.schema.json drifted; regenerate "
                                 f"via scene_schema.write_schema_files")

    def test_two_layer_validation_paths(self):
        good = {"items": [{"shape": "Sphere", "radius": 0.6}]}
        self.assertTrue(validate_scene_schema(good)["ok"])
        bad = validate_scene_schema(
            {"items": [{"shape": "pyramid", "radius": -1, "bogus": 1}]})
        self.assertFalse(bad["ok"])
        self.assertTrue(bad["schema_errors"] and bad["semantic_errors"])
        self.assertIn("pyramid", json.dumps(bad["errors"]))
        mixing = validate_scene_schema(
            {"preset": "studio", "items": [{"shape": "box"}]})
        self.assertFalse(mixing["ok"])
        self.assertTrue(mixing["semantic_errors"])

    def test_validator_subset(self):
        schema = {"type": "object", "required": ["a"],
                  "additionalProperties": False,
                  "properties": {"a": {"type": "integer", "minimum": 2}}}
        self.assertEqual(validate_against_schema({"a": 3}, schema), [])
        codes = {e["code"] for e in
                 validate_against_schema({"b": 1}, schema)}
        self.assertEqual(codes, {"E_SCHEMA_REQUIRED", "E_SCHEMA_UNKNOWN_KEY"})

    def test_corpus_schema_agrees_with_semantic_on_valid(self):
        for spec in CORPUS:
            errors, _ = cli_easy.validate_spec(spec)
            result = validate_scene_schema(spec)
            self.assertEqual(result["ok"], not errors, spec)


class TestProtocol(unittest.TestCase):
    def test_envelopes_and_dispatch(self):
        client = EmberClient()
        scene = Scene().sphere(radius=0.6, at=(0, 0, 1), color="gold")
        resp = client.check(scene)
        self.assertTrue(resp["ok"] and resp["id"] == 1)
        resp = client.preview(scene)
        self.assertEqual(resp["result"]["bounds"]["max"], [0.6, 0.6, 2.2])
        self.assertTrue(client.presets("shapes")["ok"])
        self.assertTrue(client.schema("protocol")["ok"])
        resp = client.request("render", spec=scene.spec())
        self.assertTrue(resp["ok"] and resp["result"]["dry_run"])

    def test_bad_messages_never_raise(self):
        for msg in ("junk", None, 42, {"protocol": "x", "method": "check"},
                    {"protocol": "ember/1", "method": "nope"},
                    {"protocol": "ember/1", "method": "check", "params": {}},
                    {"protocol": "ember/1", "method": "check",
                     "params": {"spec": {"items": [{"shape": "pyramid"}]}}}):
            resp = handle_request(msg)
            self.assertFalse(resp["ok"], msg)
            self.assertIn("code", resp["error"])
        self.assertFalse(validate_protocol({"method": "check"})["ok"])
        self.assertEqual(PROTOCOL_SCHEMA["properties"]["protocol"]["const"],
                         "ember/1")

    def test_cli_schema_and_protocol_subcommands(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli_easy.main(["schema", "scene"]), 0)
        self.assertEqual(json.loads(out.getvalue())["$id"],
                         SCENE_SCHEMA["$id"])


@unittest.skipUnless(EMBER, "ember binary not built (run proof_wave26_sdk.py)")
class TestRustCliParity(unittest.TestCase):
    def run_ember(self, *args, stdin=None):
        return subprocess.run([EMBER, *args], input=stdin,
                              capture_output=True, text=True, timeout=30)

    def test_corpus_parity_with_python(self):
        for spec in CORPUS:
            py_errors, _ = cli_easy.validate_spec(spec)
            proc = self.run_ember("check", "-", "--json",
                                  stdin=json.dumps(spec))
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["ok"], not py_errors, spec)
            self.assertEqual(proc.returncode, 0 if not py_errors else 1)
            if py_errors:
                self.assertTrue(payload["errors"], spec)

    def test_preview_bounds_match_python(self):
        spec = CORPUS[0]
        proc = self.run_ember("preview", "-", "--json",
                              stdin=json.dumps(spec))
        rust = json.loads(proc.stdout)
        py = cli_easy.preview_spec(spec)
        self.assertEqual(rust["bounds"], py["bounds"])
        self.assertEqual(rust["scene_objects"], py["scene_objects"])
        self.assertEqual(rust["by_shape"], py["by_shape"])

    def test_presets_schema_version_usage(self):
        proc = self.run_ember("presets", "--json")
        self.assertEqual(json.loads(proc.stdout)["presets"]["shapes"],
                         list(cli_easy.SHAPES))
        proc = self.run_ember("schema", "scene")
        self.assertEqual(proc.stdout, schema_json("scene"))
        self.assertIn("ember 1.0.0", self.run_ember("version").stdout)
        self.assertEqual(self.run_ember("bogus").returncode, 2)
        self.assertEqual(self.run_ember("check", "/nonexistent.json")
                         .returncode, 1)
        proc = self.run_ember("render", "-", "--json",
                              stdin=json.dumps(CORPUS[0]))
        self.assertEqual(proc.returncode, 1)  # real render: Python SDK
        proc = self.run_ember("render", "-", "--dry-run", "--json",
                              stdin=json.dumps(CORPUS[0]))
        self.assertTrue(json.loads(proc.stdout)["dry_run"])


class TestDocsExecute(unittest.TestCase):
    def test_sdk_md_python_blocks(self):
        with open(os.path.join(EASY, "SDK.md"), encoding="utf-8") as fh:
            blocks = re.findall(r"```python\n(.*?)```", fh.read(), re.S)
        self.assertGreaterEqual(len(blocks), 4)
        for i, block in enumerate(blocks):
            with redirect_stdout(io.StringIO()):
                exec(compile(block, f"SDK.md:block{i}", "exec"), {})


if __name__ == "__main__":
    unittest.main()
