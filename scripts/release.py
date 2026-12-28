#!/usr/bin/env python3
"""EmberEngine release automation. Dry-run by default; never pushes.

Usage:
  python scripts/release.py                 # dry-run: checks + plan only
  python scripts/release.py --build         # build wheel+sdist into dist/
  python scripts/release.py --build --tag   # + create local git tag vX.Y.Z
  python scripts/release.py --check-size    # only the <100MB repo guard

Publishing (git push / GitHub Release / PyPI) is deliberately NOT done
here: pushing the tag triggers .github/workflows/release.yml, and PyPI
upload is opt-in there. No secrets are read or needed by this script.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIZE_LIMIT = 100_000_000  # bytes, tracked/working tree cap


def version():
    text = (ROOT / "pyproject.toml").read_text()
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        raise SystemExit("version not found in pyproject.toml")
    return m.group(1)


def tree_size():
    total, files = 0, 0
    skip = {".git", "dist", "build", "__pycache__", "target", ".venv"}
    for p in ROOT.rglob("*"):
        if any(part in skip or part.endswith(".egg-info") for part in p.parts):
            continue
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
            files += 1
    return total, files


def run(cmd, dry):
    print(("+ " if not dry else "[dry-run] ") + " ".join(cmd))
    if not dry:
        subprocess.run(cmd, cwd=ROOT, check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="build dist/ (wheel+sdist)")
    ap.add_argument("--tag", action="store_true", help="create local tag v<version>")
    ap.add_argument("--check-size", action="store_true", help="only run size guard")
    ap.add_argument("--json", action="store_true", help="machine-readable summary")
    args = ap.parse_args(argv)
    dry = not (args.build or args.tag)

    ver = version()
    size, files = tree_size()
    ok_size = size < SIZE_LIMIT
    summary = {"version": ver, "tag": f"v{ver}", "tree_bytes": size,
               "tree_mb": round(size / 1e6, 2), "files": files,
               "size_limit_mb": 100, "size_ok": ok_size, "dry_run": dry}

    if not ok_size:
        print(f"FAIL: tree {size/1e6:.2f}MB >= 100MB", file=sys.stderr)
        return 1
    if args.check_size:
        print(json.dumps(summary, indent=2) if args.json else
              f"size ok: {size/1e6:.2f}MB / 100MB, {files} files, v{ver}")
        return 0

    print(f"EmberEngine release v{ver} ({'dry-run' if dry else 'execute'})")
    print(f"tree: {size/1e6:.2f}MB / 100MB, {files} files")
    for wf in sorted((ROOT / ".github/workflows").glob("*.yml")):
        print(f"workflow: {wf.relative_to(ROOT)}")

    run([sys.executable, "-m", "build", "--outdir", "dist"], dry=not args.build)
    if args.build:
        dist = sorted((ROOT / "dist").glob("*"))
        sums = {}
        for p in dist:
            if p.is_file():
                sums[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
                print(f"dist/{p.name}  {p.stat().st_size} bytes  sha256={sums[p.name]}")
        (ROOT / "dist/SHA256SUMS.txt").write_text(
            "".join(f"{h}  {n}\n" for n, h in sorted(sums.items())))
        summary["dist"] = sums
    if args.tag:
        run(["git", "tag", "-a", f"v{ver}", "-m", f"EmberEngine v{ver}"], dry=False)
        print("local tag created; push it yourself to trigger release.yml")
    if dry:
        print("dry-run only: nothing built/tagged/pushed. "
              "Re-run with --build [--tag] to execute locally.")
    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
