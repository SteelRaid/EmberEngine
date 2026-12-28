"""Wave21 A04/A05: node graph, 51 presets, compose, Blender material,
textured asset, 4K/mips, maps+HDRI. Light tests: API + proof artifacts
(no GL render; heroes are in proof_wave21_a04a05.py)."""
import importlib.util
import json
import pathlib
import struct
import sys
import unittest

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parent.parent
PROOF = ROOT / "proof"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m = _load("ashen_easy_materials_wave21", "materials.py")


class TestWave21A04A05(unittest.TestCase):
    def test_51_presets_distinct_specs(self):
        names = m.list_materials()
        self.assertEqual(len(names), 51)
        tuples = {(m.material(n).color, m.material(n).roughness,
                   m.material(n).metallic, m.material(n).grain,
                   m.material(n).reflection) for n in names}
        self.assertEqual(len(tuples), 51)

    def test_node_graph_evaluates_varied_surface(self):
        for name in ("noise_ramp_bump", "wave_rings_bump"):
            graph = m.procedural_graph_preset(name)
            colours = set()
            for iy in range(8):
                for ix in range(8):
                    p = graph.evaluate_surface({
                        "uv": (ix / 7, iy / 7),
                        "object": (ix / 3.5 - 1, iy / 3.5 - 1, 0.0),
                        "position": (ix / 3.5 - 1, iy / 3.5 - 1, 0.0),
                        "normal": (0, 0, 1), "view": (0, 0, 1)})
                    colours.add(p.base_color)
            self.assertGreater(len(colours), 8, name)
            self.assertIsNotNone(graph.compile().base_color)

    def test_knight_blender_material_in_glb(self):
        data = (PROOF / "wave20_a10_assets" / "Knight.glb").read_bytes()
        ln = struct.unpack("<I", data[12:16])[0]
        gltf = json.loads(data[20:20 + ln])
        self.assertIn("Blender", gltf["asset"]["generator"])
        mat = gltf["materials"][0]
        self.assertEqual(mat["name"], "knight_texture")
        pbr = mat["pbrMetallicRoughness"]
        self.assertIn("baseColorTexture", pbr)
        self.assertEqual(pbr["metallicFactor"], 0)
        self.assertEqual(pbr["roughnessFactor"], 0.5)
        self.assertEqual(len(gltf["images"]), 1)

    def test_external_hdri_present(self):
        hdr = PROOF / "wave17_external_studio_small_09_1k.hdr"
        self.assertGreater(hdr.stat().st_size, 1_000_000)
        self.assertTrue(hdr.read_bytes()[:11].startswith(b"#?RADIANCE"))

    def test_proof_json_all_checks_and_budgets(self):
        proof = json.loads(
            (PROOF / "wave21_a04a05_proof.json").read_text())
        self.assertTrue(proof["all_checks_pass"], proof["checks"])
        self.assertEqual(proof["presets"]["count"], 51)
        self.assertGreaterEqual(
            proof["presets"]["pairs_dist_gt6"]
            / proof["presets"]["pairwise_pairs"], 0.95)
        self.assertEqual(proof["maps4k"]["size"], [4096, 4096])
        self.assertTrue(proof["maps4k"]["mipmaps"])
        self.assertLessEqual(proof["wall_s"],
                             proof["budget_predeclared"]["wall_s_max"])
        for key in ("presets_hero_s", "core_hero_s",
                    "knight_hdri_hero_s"):
            self.assertLessEqual(
                proof["timings_s"][key],
                proof["budget_predeclared"]["hero_s_max_each"], key)
        for key, d in proof["ablation_diffs_640x360"].items():
            self.assertGreater(d["mean_abs_diff"], 0.01, key)

    def test_hero_pngs_are_720p(self):
        from PIL import Image
        for name in ("wave21_a04a05_presets_720p.png",
                     "wave21_a04a05_hero_720p.png",
                     "wave21_a04a05_knight_hdri_720p.png"):
            with Image.open(PROOF / name) as img:
                self.assertEqual(img.size, (1280, 720), name)


if __name__ == "__main__":
    unittest.main()
