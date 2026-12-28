"""Fresh-agent docs test for CHEAT_SHEET.md + EXAMPLES.md. Repo root:

    PYTHONPATH=contrib python -m unittest contrib.ashen_easy.tests.test_docs_easy
    # or: python contrib/ashen_easy/tests/test_docs_easy.py

The contract: an agent given ONLY these two pages can build scenes.
So every ```python block in both docs is extracted and executed in a
fresh namespace (render blocks are fenced ```python-render and are
compile-checked only -- they need moderngl/Pillow/ffmpeg). The cheat
sheet must also name every real module in contrib/ashen_easy/ as a
backticked `module` entry (an incidental mention in prose does not
count), so the module map cannot silently go stale when a module is
added. The four lazy package exports (sss_advanced, volumetrics,
fbx_io, rust_scatter) must load on first access and not before.
No GPU/renderer needed.
"""
import glob
import io
import os
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
EASY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EASY, ".."))

DOCS = ("CHEAT_SHEET.md", "EXAMPLES.md")
# Not library modules: package init, the runnable golden demo, proofs.
NOT_MODULES = {"__init__", "golden_example"}


def read_doc(name):
    with open(os.path.join(EASY, name), encoding="utf-8") as fh:
        return fh.read()


def blocks(text, lang):
    """Fenced code blocks for exactly `lang` (```python != ```python-render)."""
    return re.findall(r"^```" + re.escape(lang) + r"\n(.*?)^```$",
                      text, flags=re.M | re.S)


class TestDocsExecute(unittest.TestCase):
    def test_every_python_block_runs_fresh(self):
        total = 0
        for name in DOCS:
            found = blocks(read_doc(name), "python")
            self.assertGreaterEqual(len(found), 4, f"{name}: too few examples")
            for i, code in enumerate(found):
                total += 1
                with self.subTest(doc=name, block=i):
                    namespace = {"__name__": "__docs_fresh_agent__"}
                    with redirect_stdout(io.StringIO()):
                        exec(compile(code, f"{name}:block{i}", "exec"), namespace)
        self.assertGreaterEqual(total, 10)

    def test_render_blocks_at_least_compile(self):
        total = 0
        for name in DOCS:
            for i, code in enumerate(blocks(read_doc(name), "python-render")):
                total += 1
                compile(code, f"{name}:render{i}", "exec")  # syntax only
        self.assertGreaterEqual(total, 2)

    def test_docs_cross_link_and_state_conventions(self):
        cheat, examples = read_doc("CHEAT_SHEET.md"), read_doc("EXAMPLES.md")
        self.assertIn("EXAMPLES.md", cheat)
        self.assertIn("CHEAT_SHEET.md", examples)
        for text in (cheat, examples):
            self.assertIn("Z-up", text)
            self.assertIn("base", text)          # `at` is the base, said plainly
            self.assertIn("PYTHONPATH=contrib", text)


class TestModuleMapIsComplete(unittest.TestCase):
    def test_cheat_sheet_names_every_module(self):
        cheat = read_doc("CHEAT_SHEET.md")
        stems = {os.path.splitext(os.path.basename(p))[0]
                 for p in glob.glob(os.path.join(EASY, "*.py"))}
        modules = {s for s in stems
                   if s not in NOT_MODULES
                   and not s.startswith("proof") and not s.endswith("_proof")}
        self.assertGreaterEqual(len(modules), 30)
        # Backticked entry required: a bare word in prose (e.g. the
        # "volumetrics" in the pathtrace line) is not a module-map entry.
        missing = sorted(m for m in modules if f"`{m}`" not in cheat)
        self.assertEqual(missing, [],
                         f"modules missing from CHEAT_SHEET.md map: {missing}")


class TestLazyAdvancedExports(unittest.TestCase):
    """sss_advanced/volumetrics/fbx_io/rust_scatter: exported, lazy."""

    LAZY = ("sss_advanced", "volumetrics", "fbx_io", "rust_scatter")

    def test_lazy_exports_load_on_access_not_before(self):
        # Subprocess: in-process sys.modules may already hold them.
        code = (
            "import sys\n"
            "import ashen_easy\n"
            f"lazy = {self.LAZY!r}\n"
            "assert all(n in ashen_easy.__all__ for n in lazy), ashen_easy.__all__\n"
            "assert all(n in dir(ashen_easy) for n in lazy)\n"
            "eager = [n for n in lazy if f'ashen_easy.{n}' in sys.modules]\n"
            "assert not eager, f'loaded eagerly: {eager}'\n"
            "for n in lazy:\n"
            "    try:\n"
            "        mod = getattr(ashen_easy, n)\n"
            "    except ImportError:\n"
            "        assert n == 'rust_scatter', n  # only numpy-gated one\n"
            "        continue\n"
            "    assert mod.__name__ == f'ashen_easy.{n}', mod\n"
            "    assert getattr(ashen_easy, n) is mod  # cached\n"
            "try:\n"
            "    ashen_easy.no_such_module_xyz\n"
            "except AttributeError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('unknown attr must raise AttributeError')\n"
            "print('lazy exports ok')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(EASY, "..")
        proc = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, env=env,
                              timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("lazy exports ok", proc.stdout)


class TestGalleryCounts(unittest.TestCase):
    """The counts printed in EXAMPLES.md are the counts the code builds."""

    def test_gallery_table_counts(self):
        from ashen_easy.examples_easy import describe_example
        expected = {  # name: (objects, mesh_parts) as printed in the table
            "map_short": (23, 24), "film_shot": (18, 27),
            "product": (10, 11), "city": (51, 52),
        }
        text = read_doc("EXAMPLES.md")
        for name, (objects, parts) in expected.items():
            with self.subTest(example=name):
                info = describe_example(name)
                self.assertEqual((info["objects"], info["mesh_parts"]),
                                 (objects, parts))
                self.assertIn(f"| {objects} | {parts} |", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
