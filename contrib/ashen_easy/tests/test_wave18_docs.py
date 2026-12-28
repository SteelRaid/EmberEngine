"""Wave18 docs test: CHEAT_SHEET.md wave17 section is complete + runnable.

    PYTHONPATH=contrib python3 -m unittest \
        contrib.ashen_easy.tests.test_wave18_docs

Contract (wave18, agent 08 freeze -- docs only):
* every ``wave17_*.py`` module on disk is named as a backticked entry
  inside the cheat sheet's Wave17 section (not just somewhere in prose);
* the Wave17 section carries a ```python block that executes fresh
  (CPU-only slice: volume/assets/rig/hair/4K-graph describe/speed ABBA)
  and imports every wave17 library module except the two scripts that
  must not be imported (``wave17_easy_film`` renders at import,
  ``wave17_speed_tests`` needs a GL context);
* each wave17 module's entry names its headline API, so the map cannot
  decay into bare names;
* no ```python block anywhere in the cheat sheet imports the two
  do-not-import scripts.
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

DO_NOT_IMPORT = ("wave17_easy_film", "wave17_speed_tests")

# Headline API each wave17 entry must name (checked inside its entry).
HEADLINE_API = {
    "wave17_a03vol": ("Volume", "install(", "density_at"),
    "wave17_a06phys": ("place_assets", "ASSETS", "verify_library"),
    "wave17_a10_rig": ("build_character17", "make_nla17",
                       "solve_ik_limited"),
    "wave17_a12hair": ("shade_groom", "strand_occlusion", "strand_alpha"),
    "wave17_a16_4k_graph": ("run_wave17_graph", "write_exr_streaming",
                            "describe()"),
    "wave17_speed_abba": ("ARMS", "ORDER", "cpu_micro"),
    "wave17_speed_tests": ("xvfb-run", "do not"),
    "wave17_easy_film": ("do not import",),
}


def cheat():
    with open(os.path.join(EASY, "CHEAT_SHEET.md"), encoding="utf-8") as fh:
        return fh.read()


def wave17_section(text):
    start = text.index("**Wave17 modules**")
    # Wave18/19 sections (wave20 docs) follow Wave17 before section 9.
    end = text.index("**Wave18 modules**", start)
    return text[start:end]


def blocks(text, lang="python"):
    return re.findall(r"^```" + re.escape(lang) + r"\n(.*?)^```$",
                      text, flags=re.M | re.S)


def wave17_modules_on_disk():
    return sorted(os.path.splitext(os.path.basename(p))[0]
                  for p in glob.glob(os.path.join(EASY, "wave17_*.py")))


class TestWave17SectionComplete(unittest.TestCase):
    def test_every_wave17_module_named_in_section(self):
        section = wave17_section(cheat())
        modules = wave17_modules_on_disk()
        self.assertGreaterEqual(len(modules), 8, modules)
        missing = [m for m in modules if f"`{m}`" not in section]
        self.assertEqual(missing, [],
                         f"wave17 modules missing from Wave17 section: "
                         f"{missing}")

    def test_headline_api_named_per_module(self):
        section = wave17_section(cheat())
        for module, names in HEADLINE_API.items():
            with self.subTest(module=module):
                self.assertIn(f"`{module}`", section)
                entry = section[section.index(f"`{module}`"):]
                # Entry runs until the next backticked wave17 module.
                nxt = re.search(r"`wave17_\w+`", entry[len(module) + 2:])
                if nxt:
                    entry = entry[:len(module) + 2 + nxt.start()]
                for name in names:
                    self.assertIn(name, entry,
                                  f"{module} entry must name {name}")


class TestWave17BlockRuns(unittest.TestCase):
    def test_wave17_python_block_executes_fresh(self):
        found = blocks(wave17_section(cheat()))
        self.assertEqual(len(found), 1, "exactly one wave17 python block")
        namespace = {"__name__": "__docs_wave17__"}
        with redirect_stdout(io.StringIO()):
            exec(compile(found[0], "CHEAT_SHEET.md:wave17", "exec"),
                 namespace)

    def test_block_imports_every_importable_wave17_module(self):
        code = blocks(wave17_section(cheat()))[0]
        for module in wave17_modules_on_disk():
            if module in DO_NOT_IMPORT:
                self.assertNotIn(module, code,
                                 f"{module} must not be imported")
            else:
                self.assertIn(f"ashen_easy.{module}", code,
                              f"wave17 block must exercise {module}")

    def test_no_python_block_imports_do_not_import_scripts(self):
        for i, code in enumerate(blocks(cheat())):
            for module in DO_NOT_IMPORT:
                self.assertNotIn(f"import {module}", code,
                                 f"block {i} imports {module}")
                self.assertNotIn(f"ashen_easy.{module}", code,
                                 f"block {i} imports {module}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
