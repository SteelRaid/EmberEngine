"""Wave18 A16 sub6 proof: external CC0 EXR load + grade.

Asset (NOT procedural, NOT local-generated): Poly Haven "Venice
Sunset" 2K OpenEXR by Greg Zaal, CC0, downloaded 2026-12-28 from
dl.polyhaven.org; full record + SHA-256 in
proof/wave18_a16ext_LICENSE.md. The file is PIZ-compressed float32
(compression type 4) -- the compression real external EXRs actually
use, which ashen_easy.passes could not read before wave18 (it said so
plainly). This proof loads it through passes.read_exr (new PIZ
decoder: bitmap LUT + Huffman + Haar wavelet, stdlib+numpy), checks
the pixels against ffmpeg's independent EXR decoder when ffmpeg is
present, then grades the scene-linear frame: auto-exposure (75th
percentile luminance -> 0.18) -> AgX view transform (vectorised twin
of color_management.agx, sample-checked against it) -> compositor
chain (glare bloom -> color_balance -> rgb_curves -> vignette).
Naive clamp and AgX-only frames are saved beside the graded hero so
the grade is visible, not claimed.

PREDECLARED BUDGET (declared here before running, asserted below):
  wall time (load + grade + saves)  <= 900 s (shared-CPU VM; the
                                     pure-Python Huffman decode is
                                     the cost, ~1-2 min uncontended)
  peak RSS                          <= 1200 MiB
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).

Run: PYTHONPATH="contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 \
  python contrib/ashen_easy/proof_wave18_a16ext.py
"""
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                       # contrib/
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ashen_easy import color_management as cm
from ashen_easy import compositor as comp_mod
from ashen_easy import passes

OUT = HERE / "proof"
EXR = OUT / "wave18_a16ext_venice_sunset_2k.exr"
SHA256 = "14c6480f538134595dc390530bfb8e5467df17ceaaea190b1bce135b1f5c32b9"
ASSET = {
    "file": "proof/wave18_a16ext_venice_sunset_2k.exr",
    "original_filename": "venice_sunset_2k.exr",
    "asset": "Venice Sunset HDRI 2K (2048x1024 OpenEXR, float32 "
             "B/G/R, PIZ compression)",
    "source": "Poly Haven", "author": "Greg Zaal",
    "licence": "CC0 1.0 (public domain, no attribution required)",
    "licence_url": "https://polyhaven.com/license",
    "download_url": "https://dl.polyhaven.org/file/ph-assets/HDRIs/"
                    "exr/2k/venice_sunset_2k.exr",
    "licence_record": "proof/wave18_a16ext_LICENSE.md",
    "bytes": 4764846, "sha256": SHA256,
    "downloaded": "2026-12-28 ~04:10 IST",
    "external": True, "procedural": False,
}
IST = timezone(timedelta(hours=5, minutes=30))
BUDGET_WALL_S = 900.0
BUDGET_RSS_MIB = 1200.0
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)


def agx_vectorised(linear):
    """Vectorised twin of color_management.agx (look='None').

    Uses the module's own inset/outset matrices and log range so the
    two cannot drift; the proof sample-checks it against cm.agx."""
    inset = np.asarray(cm._AGX_INSET, dtype=np.float64)
    outset = np.asarray(cm._AGX_OUTSET, dtype=np.float64)
    x = np.maximum(linear.astype(np.float64), 0.0) @ inset.T
    coded = np.where(
        x > 0,
        (np.log2(np.maximum(x, 1e-10)) - cm.LOG_MIN_EV) / cm.LOG_RANGE,
        0.0)
    coded = np.clip(coded, 0.0, 1.0)
    coded = np.clip(cm._agx_sigmoid(coded), 0.0, 1.0)
    return np.clip(coded @ outset.T, 0.0, 1.0)


def grade_chain():
    return [
        comp_mod.glare(glare_type="bloom", strength=0.45, radius=18,
                       threshold=0.78, soft_knee=0.25, mode="screen"),
        comp_mod.color_balance(temperature=0.18, saturation=1.10,
                               contrast=1.05),
        comp_mod.rgb_curves(master=[(0.0, 0.0), (0.25, 0.22),
                                    (0.75, 0.79), (1.0, 1.0)]),
        comp_mod.vignette(strength=0.38, radius=0.55, softness=0.5),
    ]


def frame_stats(arr):
    return {"size": [int(arr.shape[1]), int(arr.shape[0])],
            "unique_colours": int(len(np.unique(
                arr.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1)
                         for v in arr.reshape(-1, 3).mean(0)],
            "clipped_frac": round(float((arr.max(axis=2) >= 254).mean()), 4),
            "black_frac": round(float((arr.max(axis=2) <= 4).mean()), 4)}


def peak_rss_mib():
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                mib = max(mib, int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(mib, 1)


def ffmpeg_crosscheck(channels):
    """Pixel-compare against ffmpeg's EXR decoder, if present."""
    exe = shutil.which("ffmpeg")
    if not exe:
        return {"available": False}
    raw_path = OUT / "wave18_a16ext_ffmpeg_check.raw"
    subprocess.run([exe, "-v", "error", "-y", "-i", str(EXR),
                    "-f", "rawvideo", "-pix_fmt", "gbrpf32le",
                    str(raw_path)], check=True, timeout=300)
    try:
        ff = np.fromfile(raw_path, dtype="<f4").reshape(3, 1024, 2048)
        ours = np.stack([channels["G"], channels["B"], channels["R"]])
        diff = np.abs(ours.astype(np.float64) - ff)
        return {"available": True,
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "exact_frac": round(float((diff == 0).mean()), 6)}
    finally:
        raw_path.unlink(missing_ok=True)


def main():
    started_ist = datetime.now(IST)
    t_wall = time.perf_counter()
    raw = EXR.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == SHA256 and len(raw) == ASSET["bytes"], \
        "external EXR on disk does not match the licence record"
    header = passes.read_exr_header(str(EXR))

    t0 = time.perf_counter()
    channels = passes.read_exr(str(EXR))
    load_s = time.perf_counter() - t0
    print(f"PIZ load done {load_s:.1f}s", flush=True)
    linear = np.stack([channels["R"], channels["G"], channels["B"]],
                      axis=-1).astype(np.float64)
    cross = ffmpeg_crosscheck(channels)
    print(f"ffmpeg crosscheck {cross}", flush=True)

    lum = linear @ np.array([0.2126, 0.7152, 0.0722])
    p75 = float(np.percentile(lum, 75))
    gain = 0.18 / p75
    exposed = linear * gain

    naive = (np.clip(exposed, 0, 1) * 255).round().astype(np.uint8)
    t0 = time.perf_counter()
    agx_f = agx_vectorised(exposed)
    agx_img = (agx_f * 255).round().astype(np.uint8)
    # Sample-check the vectorised AgX against the public per-pixel API.
    rng = np.random.default_rng(18)
    ys = rng.integers(0, 1024, 512)
    xs = rng.integers(0, 2048, 512)
    sample_err = max(
        abs(float(agx_f[y, x, c]) - cm.agx(tuple(exposed[y, x]))[c])
        for y, x in zip(ys, xs) for c in range(3))
    graded_f = comp_mod.comp(agx_f, grade_chain(), clamp=True)
    graded = (np.clip(np.asarray(graded_f, dtype=np.float64), 0, 1)
              * 255).round().astype(np.uint8)
    grade_s = time.perf_counter() - t0
    finished_ist = datetime.now(IST)

    Image.fromarray(naive).save(OUT / "wave18_a16ext_naive.png")
    Image.fromarray(agx_img).save(OUT / "wave18_a16ext_agx.png")
    Image.fromarray(graded).save(OUT / "wave18_a16ext_hero.png")
    panels = [("NAIVE CLAMP (linear x gain, no view transform)", naive),
              ("AgX ONLY", agx_img),
              ("AgX + COMPOSITOR glare/balance/curves/vignette", graded)]
    sheet = Image.new("RGB", (1280, 3 * (320 + 30)), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (label, arr) in enumerate(panels):
        y0 = i * 350
        sheet.paste(Image.fromarray(arr).resize((1280, 320)), (0, y0))
        draw.text((8, y0 + 324), label, font=FONT, fill=(235, 240, 250))
    sheet.save(OUT / "wave18_a16ext_contact.png")

    wall_s = time.perf_counter() - t_wall
    rss_mib = peak_rss_mib()
    bright = naive.max(axis=2) > 200
    sat = lambda img: float(  # noqa: E731
        (img.max(axis=2).astype(float)
         - img.min(axis=2).astype(float))[bright].mean())
    corner = lambda img: float(np.concatenate([  # noqa: E731
        img[:80, :160].reshape(-1, 3), img[:80, -160:].reshape(-1, 3),
        img[-80:, :160].reshape(-1, 3),
        img[-80:, -160:].reshape(-1, 3)]).astype(float).mean())
    checks = {
        "asset_hash_matches_licence_record": digest == SHA256,
        "header_piz_float_2048x1024":
            header["compression_name"] == "piz"
            and (header["width"], header["height"]) == (2048, 1024)
            and header["channels"] == {"B": "float", "G": "float",
                                       "R": "float"},
        "loaded_channels_rgb_1024x2048":
            set(channels) == {"R", "G", "B"} and all(
                channels[c].shape == (1024, 2048) for c in channels),
        "real_hdr_peak_gt_100": float(linear.max()) > 100.0,
        "hdr_pixels_over_1_present": float((lum > 1).mean()) > 0.001,
        "finite_nonnegative": bool(np.isfinite(linear).all()
                                   and (linear >= 0).all()),
        "ffmpeg_pixel_exact": (not cross["available"])
            or cross["max_abs_diff"] == 0.0,
        "agx_vectorised_matches_public_api": sample_err < 1e-9,
        "agx_changes_frame":
            float(np.abs(agx_img.astype(float)
                         - naive.astype(float)).mean()) > 3,
        "agx_highlight_desaturates": sat(agx_img) < sat(naive),
        "compositor_changes_frame":
            float(np.abs(graded.astype(float)
                         - agx_img.astype(float)).mean()) > 1,
        "vignette_darkens_corners": corner(graded) < corner(agx_img) - 2,
        "graded_2048x1024_ge_720p": graded.shape == (1024, 2048, 3),
        "graded_rich_not_black":
            frame_stats(graded)["unique_colours"] > 15000
            and frame_stats(graded)["black_frac"] < 0.05,
        "graded_clipped_low": frame_stats(graded)["clipped_frac"] < 0.02,
        "wall_within_budget": wall_s <= BUDGET_WALL_S,
        "rss_within_budget": rss_mib <= BUDGET_RSS_MIB,
        "freeze_heavy_before_0800_ist": finished_ist.hour < 8,
    }
    report = {
        "wave": "wave18 A16 sub6 external EXR (CC0) load + grade",
        "external_asset": ASSET,
        "header": header,
        "linear_measured": {
            "size": [2048, 1024],
            "channel_max": {c: float(channels[c].max())
                            for c in "RGB"},
            "channel_mean": {c: round(float(channels[c].mean()), 5)
                             for c in "RGB"},
            "luminance_p75": round(p75, 5),
            "frac_luminance_over_1": round(float((lum > 1).mean()), 5),
            "auto_exposure_gain": round(gain, 5),
            "auto_exposure_rule": "gain = 0.18 / p75 luminance"},
        "ffmpeg_crosscheck": cross,
        "agx_sample_max_err_vs_public_api": sample_err,
        "compositor_chain": [n.to_dict()["type"] for n in grade_chain()],
        "budget_predeclared": {"wall_s_max": BUDGET_WALL_S,
                               "peak_rss_mib_max": BUDGET_RSS_MIB,
                               "freeze_heavy_before": "08:00 IST"},
        "measured": {"load_s": round(load_s, 1),
                     "grade_s": round(grade_s, 1),
                     "wall_s": round(wall_s, 1),
                     "peak_rss_mib": rss_mib,
                     "started_ist": started_ist.isoformat(
                         timespec="seconds"),
                     "finished_ist": finished_ist.isoformat(
                         timespec="seconds")},
        "frames": {"naive": frame_stats(naive),
                   "agx": frame_stats(agx_img),
                   "graded": frame_stats(graded)},
        "bright_saturation": {"naive": round(sat(naive), 1),
                              "agx": round(sat(agx_img), 1),
                              "graded": round(sat(graded), 1)},
        "corner_mean": {"agx": round(corner(agx_img), 1),
                        "graded": round(corner(graded), 1)},
        "honest_limits": [
            "PIZ reader: sampling 1x1 only (plain PassError otherwise); "
            "RLE/DWAA EXRs still unreadable; writer still emits "
            "none/zips/zip, not PIZ",
            "pure-Python Huffman decode: seconds, not native speed, "
            "for 2K float (measured load_s in this report)",
            "grade is on the external HDRI frame itself (equirect "
            "2048x1024), not a re-rendered scene; auto-exposure is "
            "the stated p75 rule, not a creative choice by a human"],
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "wave18_a16ext_proof.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
