"""Wave18 docs proof: wave17 cheat-sheet section + docs tests, one command.

    PYTHONPATH=contrib python3 contrib/ashen_easy/proof_wave18_docs.py

Runs tests/test_wave18_docs.py (wave17 section complete, its python
block executes, do-not-import scripts stay unimported) and
tests/test_docs_easy.py (every python block in CHEAT_SHEET.md +
EXAMPLES.md executes fresh, cheat sheet names every module) in-process,
then writes proof/wave18_docs.json. Exit 0 only if both suites pass.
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
    for name in ("ashen_easy.tests.test_wave18_docs",
                 "ashen_easy.tests.test_docs_easy"):
        suite.addTests(loader.loadTestsFromName(name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    with open(os.path.join(HERE, "CHEAT_SHEET.md"), encoding="utf-8") as fh:
        cheat = fh.read()
    wave17 = sorted(os.path.splitext(os.path.basename(p))[0]
                    for p in glob.glob(os.path.join(HERE, "wave17_*.py")))
    report = {
        "ok": result.wasSuccessful(),
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "wave17_modules": wave17,
        "wave17_named_in_cheat_sheet": [m for m in wave17
                                        if f"`{m}`" in cheat],
        "cheat_sheet_bytes": len(cheat.encode("utf-8")),
    }
    out = os.path.join(HERE, "proof", "wave18_docs.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("wrote", out, json.dumps(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
