"""Wave21 A13/A17/A19 advanced next subs.

Light tests: proof JSON on disk (heroes >=720p, on/off diffs, budget)
plus small live checks of the catalog/scatter/format paths the proof
uses. The heavy renders (volume hero, 1M-tri import, 10k scan) are
not re-run here; their measured numbers are asserted from the JSON.
"""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ashen_easy import assets as assets_mod  # noqa: E402
from ashen_easy import scatter as scatter_mod  # noqa: E402
from ashen_easy.formats import load_model  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent.parent
PROOF = HERE / "proof" / "wave21_a13a17a19_proof.json"


class Wave21ProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(PROOF.read_text())

    def test_all_checks_pass_and_budget(self):
        r = self.report
        self.assertTrue(r["all_checks_pass"], r["checks"])
        self.assertTrue(all(r["checks"].values()))
        self.assertLessEqual(r["measured"]["wall_s"],
                             r["budget_predeclared"]["wall_s_max"])
        self.assertLessEqual(r["measured"]["peak_rss_mib"],
                             r["budget_predeclared"]["peak_rss_mib_max"])

    def test_a13_sub5_volume_lights_compositor(self):
        a13 = self.report["a13"]
        self.assertEqual(a13["hero"]["size"], [1280, 720])
        for leg in ("volume_on_off", "lights_on_off",
                    "compositor_on_off"):
            self.assertGreater(
                a13["diffs"][leg]["changed_frac_gt8"], 0.02, leg)
        aovs = a13["aovs"]
        self.assertLess(aovs["mean_scattering"]["lights_off"],
                        0.35 * aovs["mean_scattering"]["on"])
        self.assertGreater(aovs["mean_emission"]["lights_off"],
                           0.6 * aovs["mean_emission"]["on"])
        self.assertEqual(aovs["mean_emission"]["vol_off"], 0.0)

    def test_a17_sub2_hero_and_sub4_million_tri(self):
        a17 = self.report["a17"]
        self.assertEqual(a17["hero"]["size"], [1280, 720])
        self.assertEqual(len(a17["models"]), 4)
        self.assertGreater(
            a17["diffs"]["imported_on_off"]["changed_frac_gt8"], 0.03)
        self.assertGreater(
            a17["diffs"]["textures_on_off"]["changed_frac_gt8"], 0.03)
        m = a17["million_tri"]
        self.assertGreaterEqual(m["imported_faces"], 1_000_000)
        self.assertEqual(m["imported_faces"], m["expected_faces"])
        self.assertEqual(m["imported_vertices"], m["expected_vertices"])
        self.assertLessEqual(
            m["import_s"],
            self.report["budget_predeclared"]["a17_1m_import_s_max"])

    def test_a19_sub4_10k_and_sub5_scatter(self):
        a19 = self.report["a19"]
        cat = a19["catalog_scale"]
        self.assertEqual(cat["assets_catalogued"], 10000)
        self.assertEqual(cat["by_type"]["model"], 4000)
        self.assertEqual(cat["search_exact"], ["model_item_01234"])
        self.assertEqual(cat["search_typo_top"][:1],
                         ["quixotic_lantern"])
        self.assertEqual(cat["pack"]["asset_count"], 500)
        self.assertTrue(cat["verify_pack_ok"])
        self.assertLessEqual(
            cat["scan_s"],
            self.report["budget_predeclared"]["a19_10k_scan_s_max"])
        self.assertEqual(a19["hero"]["size"], [1280, 720])
        self.assertEqual(len(a19["scatter_instances"]), 56)
        self.assertEqual(len(a19["scatter_variant_counts"]), 4)
        self.assertGreater(
            a19["diffs"]["scatter_on_off"]["changed_frac_gt8"], 0.03)
        self.assertGreater(
            a19["diffs"]["materials_on_off"]["changed_frac_gt8"], 0.03)


class Wave21LivePathTests(unittest.TestCase):
    def test_catalog_search_and_pack_small(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for i in range(30):
                (root / f"model_item_{i:05d}.obj").write_text("o x\n")
            lib = assets_mod.catalog(root)
            self.assertEqual(len(lib), 30)
            self.assertEqual(
                [a.name for a in lib.search("model_item_00007",
                                            type="model", limit=1)],
                ["model_item_00007"])
            pack = lib.make_pack(root / "sub.ashenpack",
                                 assets=[a.id for a in lib.assets[:10]])
            self.assertEqual(pack["asset_count"], 10)
            self.assertTrue(
                assets_mod.verify_pack(root / "sub.ashenpack")["ok"])

    def test_scatter_seeded_min_distance(self):
        cloud = scatter_mod.scatter_points(
            56, size=(17.0, 11.0), center=(0, 2.5, 0), seed=21,
            min_distance=1.55)
        self.assertEqual(len(cloud.positions), 56)
        variants = {name: {"shape": "box", "color": "white"}
                    for name in ("a", "b", "c", "d")}
        iset = scatter_mod.instance_on_points(
            cloud, variants=variants, seed=21, scale=(0.75, 1.25),
            rotation_z=(0.0, 360.0))
        self.assertEqual(len(iset.instances), 56)
        self.assertEqual({i.variant for i in iset.instances},
                         {"a", "b", "c", "d"})

    def test_external_vase_loads(self):
        vase = load_model(str(
            HERE / "proof" / "wave18_a15ext_ceramic_vase_01_1k.gltf"))
        self.assertEqual((vase.vertex_count, vase.face_count),
                         (6590, 10296))
        self.assertEqual(len(vase.uvs), 6590)


if __name__ == "__main__":
    unittest.main()
