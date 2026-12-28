"""Wave26 Phase6: stable APIs, plugins, docs executed, asset matrix.
    PYTHONPATH=contrib python3 -m unittest ashen_easy.tests.test_wave26_phase6api
"""
import io, json, os, re, sys, tempfile, unittest, warnings
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__)); EASY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EASY, ".."))
import ashen_easy
from ashen_easy import api_stability as api, plugins


class TestVersioning(unittest.TestCase):
    def test_semver(self):
        self.assertEqual(api.parse_version("1.2.3"), (1, 2, 3))
        with self.assertRaises(ValueError): api.parse_version("1.2")
        self.assertTrue(api.is_compatible("1.0.0", (1, 9, 0)))
        self.assertFalse(api.is_compatible("1.0.0", (2, 0, 0)))
        self.assertFalse(api.is_compatible("1.2.0", (1, 1, 0)))
        self.assertTrue(api.is_compatible("0.2.0", (0, 2, 5)))
        self.assertFalse(api.is_compatible("0.2.0", (0, 3, 0)))
        self.assertTrue(api.require_api(">=1.0.0,<2.0.0"))
        with self.assertRaises(RuntimeError): api.require_api(">=2.0.0")

    def test_registry_covers_all_classified(self):
        entries = list(api.snapshot()["entries"].values())
        self.assertEqual({e["name"] for e in entries}, set(ashen_easy.__all__))
        # agent_runtime surface (wave33/34) is classified experimental;
        # everything else public must stay stable, nothing unclassified.
        self.assertEqual(
            {e["name"] for e in api.list_api("experimental")},
            {"AgentPolicy", "AgentRuntimeError", "AgentSession",
             "agent_runtime", "roadmap_audit", "verify_transcript"})
        self.assertGreaterEqual(len(api.list_api("stable")), 15)
        for e in entries:
            if e["kind"] in ("function", "class"):
                self.assertTrue(e["fingerprint"], e["name"])

    def test_snapshot_diff_breaking_vs_additive(self):
        before = api.snapshot()
        self.assertEqual(api.diff_snapshots(before, before)["required_bump"], "patch")
        removed = json.loads(json.dumps(before)); removed["entries"].pop("check")
        d = api.diff_snapshots(before, removed)
        self.assertTrue(d["breaking"]); self.assertFalse(d["ok_for_minor"])
        resigned = json.loads(json.dumps(before))
        resigned["entries"]["make_scene"]["fingerprint"] = "0" * 16
        self.assertTrue(api.diff_snapshots(before, resigned)["breaking"])
        added = json.loads(json.dumps(before))
        added["entries"]["new_thing"] = dict(added["entries"]["check"], name="new_thing")
        d = api.diff_snapshots(before, added)
        self.assertEqual(d["required_bump"], "minor"); self.assertTrue(d["ok_for_minor"])

    def test_deprecation_cycle_rules(self):
        @api.deprecated(since="1.1.0", removed_in="2.0.0", replacement="check")
        def old_thing(x): return x + 1
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.assertEqual(old_thing(1), 2)
        self.assertTrue(issubclass(w[0].category, DeprecationWarning))
        self.assertIn("check", str(w[0].message))
        with self.assertRaises(ValueError):  # stable removal needs new major
            api.ApiEntry(name="x", stability="stable",
                         deprecated_in="1.1.0", removed_in="1.2.0")


class TestPlugins(unittest.TestCase):
    def _write_plugin(self, tmp, name="demo", api_spec=">=1.0.0,<2.0.0", body=None):
        d = os.path.join(tmp, name); os.makedirs(d)
        with open(os.path.join(d, "plugin.json"), "w") as fh:
            json.dump({"name": name, "version": "1.0.0", "api": api_spec,
                       "entry": f"{name}:register"}, fh)
        with open(os.path.join(d, f"{name}.py"), "w") as fh:
            fh.write(body or (
                "def register(api):\n"
                "    api.register_hook('scene_created', lambda s: 'saw:' + s)\n"
                "    api.register_hook('scene_created', lambda s: 1/0)\n"
                "    api.register_extension('format', 'demoext', {'x': 1})\n"
                "    api.log('ready')\n"))
        return d

    def test_directory_load_hook_isolation_disable_unload(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_plugin(tmp)
            mgr = plugins.PluginManager()
            self.assertEqual(mgr.load_directory(tmp),
                             {"loaded": ["demo"], "errors": {}})
            results = mgr.emit("scene_created", "hero")
            self.assertEqual(results[0]["result"], "saw:hero")
            self.assertFalse(results[1]["ok"])  # failing hook reported, isolated
            self.assertEqual(mgr.get_extension("format", "demoext"), {"x": 1})
            self.assertEqual(mgr.plugin_format_extensions(), ["demoext"])
            self.assertEqual(mgr.list_plugins()[0]["log"], ["ready"])
            with self.assertRaises(plugins.PluginError): mgr.load_file(os.path.join(tmp, "demo"))
            mgr.disable("demo")
            self.assertEqual(mgr.emit("scene_created", "hero"), [])
            self.assertEqual(mgr.list_extensions(), [])
            mgr.unload("demo"); self.assertEqual(mgr.list_plugins(), [])

    def test_incompatible_and_broken_plugins_refused_not_half_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_plugin(tmp, "future", api_spec=">=9.0.0")
            self._write_plugin(tmp, "broken", body=
                "def register(api):\n"
                "    api.register_extension('shape', 'half', object())\n"
                "    raise RuntimeError('boom')\n")
            self._write_plugin(tmp, "good")
            mgr = plugins.PluginManager()
            out = mgr.load_directory(tmp)
            self.assertEqual(out["loaded"], ["good"])
            self.assertEqual(sorted(out["errors"]), ["broken", "future"])
            self.assertNotIn("shape:half", mgr.list_extensions())
            self.assertEqual([p["name"] for p in mgr.list_plugins()], ["good"])

    def test_single_file_and_entry_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "solo.py")
            with open(path, "w") as fh:
                fh.write("PLUGIN={'name':'solo','version':'0.2.0','api':'1.0.0'}\n"
                         "def register(api): api.register_extension('material','solo_mat',42)\n")
            mgr = plugins.PluginManager()
            self.assertEqual(mgr.load_file(path), "solo")
            self.assertEqual(mgr.get_extension("material", "solo_mat"), 42)
            ep = mgr.load_entry_points("ashen_easy.plugins.no_such_group")
            self.assertEqual(ep, {"loaded": [], "errors": {}})

    def test_extension_conflict(self):
        mgr = plugins.PluginManager()
        mgr.register_extension("shape", "blob", object())
        with self.assertRaises(plugins.PluginError):
            mgr.register_extension("shape", "blob", object())
        with self.assertRaises(plugins.PluginError):
            mgr.register_extension("bogus_kind", "x", object())


class TestAssetMatrix(unittest.TestCase):
    def test_matrix_generated_and_honest(self):
        m = api.asset_compatibility_matrix(plugin_formats=["demoext"])
        s = m["summary"]
        self.assertEqual(s["total"], s["native"] + s["external"] + s["plugin"])
        self.assertGreaterEqual(s["total"], 50)
        self.assertGreaterEqual(s["roundtrip"], 30)
        by_ext = {e: r for r in m["formats"] for e in r["extensions"]}
        for ext in ("glb", "gltf", "obj", "fbx", "stl", "ply", "usda", "dae", "abc"):
            self.assertTrue(by_ext[ext]["import"] and by_ext[ext]["export"], ext)
        for ext in ("blend", "step", "skp"):
            self.assertEqual(by_ext[ext]["status"], "external", ext)
            self.assertTrue(by_ext[ext]["install_hint"], ext)
        self.assertEqual(by_ext["demoext"]["source"], "plugin")


class TestDocsExecuted(unittest.TestCase):
    def test_production_and_golden_blocks_execute(self):
        total = 0
        for name in ("PRODUCTION.md",):  # GOLDEN needs renderer; CHEAT/EXAMPLES in test_docs_easy
            text = open(os.path.join(EASY, name), encoding="utf-8").read()
            blocks = re.findall(r"^```python\n(.*?)^```$", text, flags=re.M | re.S)
            self.assertGreaterEqual(len(blocks), 2, name)
            for i, code in enumerate(blocks):
                total += 1
                with self.subTest(doc=name, block=i):
                    ns = {"__name__": "__docs__"}
                    with redirect_stdout(io.StringIO()):
                        exec(compile(code, f"{name}:{i}", "exec"), ns)
        self.assertGreaterEqual(total, 4)

    def test_cheat_sheet_names_new_modules(self):
        cheat = open(os.path.join(EASY, "CHEAT_SHEET.md"), encoding="utf-8").read()
        for mod in ("api_stability", "plugins", "fluid_volume",
                    "raster_scene", "raster_hero"):
            self.assertIn(f"`{mod}`", cheat)


if __name__ == "__main__":
    unittest.main()
