"""Wave22 breadth12 tests: assets catalog / packs / relink, 12 rows.

All 12 were API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL area 19
(Assets & Library) at breadth 457; none flipped wave20 breadth1/2
or wave21 breadth1-8, and no other wave22 breadth slot claimed them.
Asset catalog scan closes 2/6 -> 6/6, Asset packs closes 0/6 -> 6/6,
Relink / fix missing advances 1/6 -> 3/6. Left unflipped in area:
fix_missing saves, bare paths relink, search folders (relink) and
all 6 Asset API ease rows.
Run: python3 -m unittest tests.test_wave22_breadth12  (from ashen_easy/)
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import wave22_breadth12 as b12          # noqa: E402


class TestWave22Breadth12(unittest.TestCase):
    def probe(self, fn):
        with tempfile.TemporaryDirectory() as d:
            return fn(Path(d))

    def test_wave22_search_ranking_typos(self):
        # Asset catalog scan: search ranking typos
        m = self.probe(b12.search_ranking_typos)
        self.assertEqual(m["assets"], 6)
        self.assertEqual(m["exact"], ["brass_lamp", "steel_lamp"])
        self.assertEqual(m["typo"][0], "brass_lamp")
        self.assertEqual(m["ranked_brass"][0], "brass_lamp")
        self.assertEqual(m["by_tag"], ["brass_lamp"])
        self.assertEqual(m["models"],
                         ["brass_lamp", "oak_desk", "steel_lamp"])
        self.assertEqual(len(m["limit2"]), 2)

    def test_wave22_get_add_remove_merge(self):
        # Asset catalog scan: get add remove merge
        m = self.probe(b12.get_add_remove_merge)
        self.assertEqual(m["get_by"], ["path", "id", "filename"])
        self.assertIn("Did you mean", m["suggest_error"])
        self.assertEqual((m["added"], m["count_after_add"]), ("loose", 7))
        self.assertIn("already cataloged", m["duplicate_refused"])
        self.assertEqual(m["removed"], "loose")
        self.assertEqual(m["merge_added"], [])
        self.assertEqual(m["merge_skipped"], 6)

    def test_wave22_save_load_refresh(self):
        # Asset catalog scan: save load refresh
        m = self.probe(b12.save_load_refresh)
        self.assertEqual(m["catalog_file"], "ashen-catalog.json")
        self.assertEqual(m["saved_assets"], 6)
        self.assertTrue(m["healthy_after_move"])
        self.assertEqual(m["tag_preserved"], "keep22")
        self.assertEqual((m["refresh_added"], m["refresh_removed"],
                          m["refresh_changed"]), (1, 1, 1))

    def test_wave22_check_missing_duplicates(self):
        # Asset catalog scan: check missing duplicates
        m = self.probe(b12.check_missing_duplicates)
        self.assertTrue(m["healthy_before"])
        self.assertEqual(m["hashes_filled"], 7)
        self.assertEqual(m["duplicate_group"],
                         ["marble_copy", "marble_diffuse"])
        self.assertEqual(m["missing"], ["bell"])
        self.assertEqual(m["changed"], ["oak_desk"])
        self.assertFalse(m["healthy_after"])

    def test_wave22_pack_manifest_verify(self):
        # Asset packs: pack manifest verify
        m = self.probe(b12.pack_manifest_verify)
        self.assertEqual(m["asset_count"], 3)
        self.assertTrue(m["verify_ok"])
        self.assertEqual((m["errors"], m["extra"]), ([], []))
        self.assertEqual(m["entry_path"], "assets/props/brass_lamp.obj")
        self.assertEqual(len(m["sha256_prefix"]), 16)

    def test_wave22_unpack_import(self):
        # Asset packs: unpack import
        m = self.probe(b12.unpack_import)
        self.assertEqual(m["unpacked_assets"], 3)
        self.assertEqual(m["tags_survived"], "hero")
        self.assertTrue(m["healthy"])
        self.assertEqual(m["second_unpack_written"], [])
        self.assertGreaterEqual(m["second_unpack_skipped"], 3)
        self.assertEqual(m["import_search_lamp"][0], "brass_lamp")

    def test_wave22_tamper_zip_slip_refused(self):
        # Asset packs: tamper zip slip refused
        m = self.probe(b12.tamper_zip_slip_refused)
        self.assertFalse(m["tamper_ok"])
        self.assertTrue(any("mismatch" in e for e in m["tamper_errors"]))
        self.assertEqual(m["extra"], ["assets/sneaky.obj"])
        self.assertIn("verification", m["unpack_refused"])
        self.assertIn("unsafe", m["zip_slip_refused"])
        self.assertFalse(m["escape_written"])

    def test_wave22_pack_author_name(self):
        # Asset packs: pack author name
        m = self.probe(b12.pack_author_name)
        self.assertEqual((m["pack_name"], m["author"], m["pack_version"],
                          m["license"]),
                         ("Wave22 Kit", "Wave22", "3.2", "CC0"))
        self.assertEqual((m["manifest_name"], m["manifest_author"]),
                         ("Solo", "Ada"))
        self.assertEqual(m["asset_author"], "Wave22")

    def test_wave22_inspect_pack(self):
        # Asset packs: inspect pack
        m = self.probe(b12.inspect_pack_probe)
        self.assertEqual(m["asset_count"], 3)
        self.assertEqual(m["assets"],
                         ["brass_lamp", "oak_desk", "steel_lamp"])
        self.assertTrue(m["extracted_nothing"])
        self.assertIn("not an Ashen pack", m["plain_zip_error"])

    def test_wave22_verify_manifest(self):
        # Asset packs: verify manifest
        m = self.probe(b12.verify_manifest_probe)
        self.assertTrue(m["ok_before"])
        self.assertEqual(len(m["present"]), 3)
        self.assertTrue(m["dict_form_ok"])
        self.assertTrue(any("sha256" in e for e in m["changed_errors"]))
        self.assertTrue(any("missing" in e for e in m["missing_errors"]))

    def test_wave22_relink_manual_auto(self):
        # Relink / fix missing: relink manual auto
        m = self.probe(b12.relink_manual_auto)
        self.assertEqual(m["missing_before"], ["bell", "brass_lamp"])
        self.assertEqual(m["dry_run_relinked"], 2)
        self.assertTrue(m["dry_run_changed_nothing"])
        self.assertEqual(m["auto_relinked"], 2)
        self.assertEqual(m["still_missing"], [])
        self.assertTrue(m["id_and_tags_kept"])
        self.assertIn("extension", m["manual_extension_refused"])
        self.assertTrue(m["manual_forced_ok"])

    def test_wave22_ambiguous_never_guessed(self):
        # Relink / fix missing: ambiguous never guessed
        m = self.probe(b12.ambiguous_never_guessed)
        self.assertEqual(m["ambiguous_relinked"], [])
        self.assertEqual(m["ambiguous_candidates"], 2)
        self.assertEqual(m["still_missing"], ["dawn"])
        self.assertEqual(m["hash_relinked"], 1)
        self.assertEqual(m["hash_how"], "sha256")
        self.assertTrue(m["saved_and_reloaded_ok"])


if __name__ == "__main__":
    unittest.main()
