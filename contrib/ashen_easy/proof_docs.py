"""Wave-5 docs proof: fresh-agent test + examples proof, one command.

    PYTHONPATH=contrib python contrib/ashen_easy/proof_docs.py

Executes every ```python block in CHEAT_SHEET.md + EXAMPLES.md in a
fresh namespace (exactly what a new agent copy-pasting the docs does),
compile-checks the ```python-render blocks, verifies the cheat sheet
names every module, builds all four gallery examples for real, and
writes proof/docs_proof.json. Exit 0 only if everything passes.
No GPU/renderer needed.
"""
import glob
import io
import json
import os
import re
import sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def blocks(text, lang):
    return re.findall(r"^```" + re.escape(lang) + r"\n(.*?)^```$",
                      text, flags=re.M | re.S)


def main():
    report = {"docs": {}, "ok": False}
    for name in ("CHEAT_SHEET.md", "EXAMPLES.md"):
        with open(os.path.join(HERE, name), encoding="utf-8") as fh:
            text = fh.read()
        ran = 0
        for i, code in enumerate(blocks(text, "python")):
            with redirect_stdout(io.StringIO()):
                exec(compile(code, f"{name}:block{i}", "exec"),
                     {"__name__": "__docs_fresh_agent__"})
            ran += 1
        render = blocks(text, "python-render")
        for i, code in enumerate(render):
            compile(code, f"{name}:render{i}", "exec")
        report["docs"][name] = {"python_blocks_run": ran,
                                "render_blocks_compile_checked": len(render),
                                "bytes": len(text.encode("utf-8"))}
        print(f"{name}: {ran} python blocks run OK, "
              f"{len(render)} render blocks compile OK")

    with open(os.path.join(HERE, "CHEAT_SHEET.md"), encoding="utf-8") as fh:
        cheat = fh.read()
    stems = {os.path.splitext(os.path.basename(p))[0]
             for p in glob.glob(os.path.join(HERE, "*.py"))}
    modules = sorted(s for s in stems if s not in ("__init__", "golden_example")
                     and not s.startswith("proof")
                     and not s.endswith("_proof"))
    missing = [m for m in modules if m not in cheat]
    assert not missing, f"modules missing from cheat sheet: {missing}"
    report["modules_named"] = len(modules)
    print(f"module map: {len(modules)}/{len(modules)} modules named")

    from ashen_easy.examples_easy import check_examples, describe_examples
    checks = check_examples()
    assert checks["ok"], checks
    report["examples"] = {
        name: {"objects": d["objects"], "mesh_parts": d["mesh_parts"],
               "lighting": d["lighting"], "camera": d["camera"],
               "check_ok": checks["examples"][name]["ok"]}
        for name, d in describe_examples().items()}
    for name, d in report["examples"].items():
        print(f"example {name}: {d['objects']} objects, "
              f"{d['mesh_parts']} mesh parts, check OK")

    report["ok"] = True
    out = os.path.join(HERE, "proof", "docs_proof.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
