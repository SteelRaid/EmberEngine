"""Wave20 docs test: CHEAT_SHEET.md wave18+wave19 sections complete+runnable.

    PYTHONPATH=contrib python3 -m unittest \
        contrib.ashen_easy.tests.test_wave20_docs

Contract (wave20 docs, freeze 07:15 IST):
* every ``wave18_*.py`` / ``wave19_*.py`` module on disk is named as a
  backticked entry inside its own cheat-sheet section;
* each section carries exactly one ```python block that executes fresh
  (CPU-only slice) and imports every library module of that wave except
  ``wave19_a08_animation`` (imports Ashen Core/moderngl at import --
  run as script, do not import in CPU-only code);
* each module's entry names its headline API;
* no ```python block anywhere in the cheat sheet imports the
  do-not-import script.
No GPU/renderer needed.
"""
import glob
import io
import os
import re
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
EASY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EASY, ".."))

DO_NOT_IMPORT = ("wave19_a08_animation",)

HEADLINE_API = {
    "wave18_a06ext": ("verify_asset", "place_barrels", "build_scene"),
    "wave18_a10big_rig": ("build_character18", "make_cape18",
                          "make_light_rig18"),
    "wave18_a18speed": ("wave18_profiles", "wave18_sequence",
                        "wave18_verdict"),
    "wave19_a04_materials": ("build_scene", "analyse", "LOBES"),
    "wave19_a07_modifiers": ("bevel", "simple_deform", "shrinkwrap",
                             "nurbs_curve", "text_on_curve"),
    "wave19_a08_animation": ("build_scene", "do not import"),
    "wave19_a09_hero_motion": ("HeroMotion", "evaluate(", "build_drivers"),
    "wave19_a11_physics": ("World", "hinge", "ParticleSystem"),
    "wave19_a17_formats_external": ("independent_truth", "roundtrip",
                                    "audit()"),
}

SECTIONS = {  # wave -> (start marker, end marker)
    "wave18": ("**Wave18 modules**", "**Wave19 modules**"),
    "wave19": ("**Wave19 modules**", "## 9. Honest limits"),
}


def cheat():
    with open(os.path.join(EASY, "CHEAT_SHEET.md"), encoding="utf-8") as fh:
        return fh.read()


def section(text, wave):
    start_marker, end_marker = SECTIONS[wave]
    start = text.index(start_marker)
    return text[start:text.index(end_marker, start)]


def blocks(text, lang="python"):
    return re.findall(r"^```" + re.escape(lang) + r"\n(.*?)^```$",
                      text, flags=re.M | re.S)


def modules_on_disk(wave):
    return sorted(os.path.splitext(os.path.basename(p))[0]
                  for p in glob.glob(os.path.join(EASY, wave + "_*.py")))


class TestSectionsComplete(unittest.TestCase):
    def test_every_module_named_in_its_section(self):
        text = cheat()
        for wave in SECTIONS:
            with self.subTest(wave=wave):
                modules = modules_on_disk(wave)
                self.assertGreaterEqual(len(modules), 3, modules)
                missing = [m for m in modules
                           if f"`{m}`" not in section(text, wave)]
                self.assertEqual(missing, [],
                                 f"{wave} modules missing: {missing}")

    def test_headline_api_named_per_module(self):
        text = cheat()
        for module, names in HEADLINE_API.items():
            wave = module.split("_")[0]
            sec = section(text, wave)
            with self.subTest(module=module):
                self.assertIn(f"`{module}`", sec)
                entry = sec[sec.index(f"`{module}`"):]
                nxt = re.search(r"`" + wave + r"_\w+`",
                                entry[len(module) + 2:])
                if nxt:
                    entry = entry[:len(module) + 2 + nxt.start()]
                for name in names:
                    self.assertIn(name, entry,
                                  f"{module} entry must name {name}")


class TestBlocksRun(unittest.TestCase):
    def test_section_python_blocks_execute_fresh(self):
        text = cheat()
        for wave in SECTIONS:
            with self.subTest(wave=wave):
                found = blocks(section(text, wave))
                self.assertEqual(len(found), 1,
                                 f"exactly one {wave} python block")
                namespace = {"__name__": f"__docs_{wave}__"}
                with redirect_stdout(io.StringIO()):
                    exec(compile(found[0], f"CHEAT_SHEET.md:{wave}", "exec"),
                         namespace)

    def test_blocks_import_every_importable_module(self):
        text = cheat()
        for wave in SECTIONS:
            code = blocks(section(text, wave))[0]
            for module in modules_on_disk(wave):
                with self.subTest(module=module):
                    if module in DO_NOT_IMPORT:
                        self.assertNotIn(module, code,
                                         f"{module} must not be imported")
                    else:
                        self.assertIn(f"ashen_easy.{module}", code,
                                      f"{wave} block must exercise {module}")

    def test_no_python_block_imports_do_not_import_scripts(self):
        for i, code in enumerate(blocks(cheat())):
            for module in DO_NOT_IMPORT:
                self.assertNotIn(f"import {module}", code,
                                 f"block {i} imports {module}")
                self.assertNotIn(f"ashen_easy.{module}", code,
                                 f"block {i} imports {module}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
