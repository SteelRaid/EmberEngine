"""Wave17 proof: wave16 in CHEAT_SHEET/GOLDEN + docs-only film really renders.

Run: xvfb-run -a /tmp/ashen-venv/bin/python contrib/ashen_easy/proof_wave17_easy_golden.py
Writes proof/wave17_easy_golden.json. Local only; nothing uploaded.
"""
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from tests.test_wave17_easy_golden import WAVE16  # noqa: E402  (tests pkg may vary)


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def main():
    cheat = open(os.path.join(HERE, "CHEAT_SHEET.md"), encoding="utf-8").read()
    golden = open(os.path.join(HERE, "GOLDEN.md"), encoding="utf-8").read()
    film = open(os.path.join(HERE, "wave17_easy_film.py"), encoding="utf-8").read()
    missing = [m for m in WAVE16 if f"`{m}`" not in cheat]
    assert not missing, missing
    assert len(film.splitlines()) <= 30 and "wave16" not in film
    run = subprocess.run([sys.executable, os.path.join(HERE, "wave17_easy_film.py")],
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    from PIL import Image
    import numpy as np
    png = os.path.join(HERE, "proof", "wave17_easy_film.png")
    mp4 = os.path.join(HERE, "proof", "wave17_easy_film.mp4")
    arr = np.asarray(Image.open(png).convert("RGB"), dtype=float)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=width,height,nb_frames", "-show_entries", "format=duration",
         "-of", "json", mp4], capture_output=True, text=True, timeout=60)
    report = {
        "wave": 17, "scope": "easy golden docs + docs-only film, local only",
        "wave16_modules_in_cheat_sheet": len(WAVE16) - len(missing),
        "wave16_modules_total": len(WAVE16),
        "golden_mentions_wave16_4k": "wave16_4k" in golden,
        "film_lines": len(film.splitlines()), "film_stdout": run.stdout.strip(),
        "png": {"bytes": os.path.getsize(png), "sha256_16": sha(png),
                "size": list(Image.open(png).size),
                "mean_rgb": [round(float(v), 1) for v in arr.mean(axis=(0, 1))],
                "std_rgb": [round(float(v), 1) for v in arr.std(axis=(0, 1))]},
        "mp4": {"bytes": os.path.getsize(mp4), "sha256_16": sha(mp4),
                "ffprobe": json.loads(probe.stdout)},
    }
    assert report["png"]["std_rgb"][0] > 5, "frame looks blank"
    out = os.path.join(HERE, "proof", "wave17_easy_golden.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
