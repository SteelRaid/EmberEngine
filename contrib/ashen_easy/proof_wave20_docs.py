"""Wave20 docs proof: wave18/19 cheat-sheet sections + docs tests, one command.

    PYTHONPATH=contrib python3 contrib/ashen_easy/proof_wave20_docs.py

Runs tests/test_wave20_docs.py (wave18+wave19 sections complete, their
python blocks execute, do-not-import script stays unimported) and
tests/test_docs_easy.py (every python block in CHEAT_SHEET.md +
EXAMPLES.md executes fresh, cheat sheet names every module) in-process,
then writes proof/wave20_docs.json. Exit 0 only if both suites pass.
No GPU/renderer needed.
"""
import glob
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def main():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for name in ("ashen_easy.tests.test_wave20_docs",
                 "ashen_easy.tests.test_docs_easy"):
        suite.addTests(loader.loadTestsFromName(name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    with open(os.path.join(HERE, "CHEAT_SHEET.md"), encoding="utf-8") as fh:
        cheat = fh.read()
    report = {"ok": result.wasSuccessful(),
              "tests_run": result.testsRun,
              "failures": len(result.failures),
              "errors": len(result.errors),
              "cheat_sheet_bytes": len(cheat.encode("utf-8")),
              "cheat_sheet_lines": cheat.count("\n") + 1}
    for wave in ("wave18", "wave19"):
        modules = sorted(os.path.splitext(os.path.basename(p))[0]
                         for p in glob.glob(os.path.join(HERE, wave + "_*.py")))
        report[wave + "_modules"] = modules
        report[wave + "_named_in_cheat_sheet"] = [
            m for m in modules if f"`{m}`" in cheat]
    out = os.path.join(HERE, "proof", "wave20_docs.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("wrote", out, json.dumps(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
