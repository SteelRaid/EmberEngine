"""Wave34 A18-4: proof JSON must be internally honest.

Segment-parallel/tile/x264-param variants at native 3840x2160 crf28.
PASS-ready only when best headline (crf28, concat included) median
>=60fps; strip/tile diagnostics must never be the headline; control
is the wave33-best config measured same-session.
"""
import json
from pathlib import Path

PROOF = Path(__file__).resolve().parent.parent / "proof" / "wave34_4k60.json"


def _load():
    return json.loads(PROOF.read_text())


def test_wave34_a18_native_no_upscale():
    d = _load()
    assert d["scene"]["upscaling"] is False
    assert d["scene"]["half_res"] is False
    assert d["scene"]["frame_repeat"] is False
    assert d["scene"]["same_scene_as_wave33"] is True
    p = d["best_config_probe"]
    assert p["width"] == 3840 and p["height"] == 2160
    assert p["nb_frames"] == d["e2e_frames_per_run"]
    assert d["frame_motion_hash_differs"] is True


def test_wave34_a18_verdict_matches_measurement():
    d = _load()
    assert d["a18_4_pass_ready"] == (d["best_crf28_median_fps"] >= 60)
    assert abs(d["gap_vs_60_median_x"]
               - 60 / d["best_crf28_median_fps"]) < 0.01
    # best headline really is the max-median headline config
    medians = {n: s["median_fps"] for n, s in d["e2e_summary"].items()}
    assert d["best_crf28_config"] == max(medians, key=medians.get)
    assert d["best_crf28_median_fps"] == medians[d["best_crf28_config"]]
    for s in d["e2e_summary"].values():
        assert s["crf28_quality_matched"] is True
        assert len(s["runs_fps"]) == d["e2e_rounds"]


def test_wave34_a18_diagnostics_not_counted():
    d = _load()
    for name in d["diagnostics_not_counted"]:
        assert name not in d["e2e_summary"]
    assert d["best_crf28_config"] not in d["diagnostics_not_counted"]
    for name, row in d["diagnostics_not_counted"].items():
        if name.startswith("strip"):
            assert row["detail"]["mergeable_single_stream"] is False


def test_wave34_a18_segment_concat_included_and_control_present():
    d = _load()
    assert d["control_config"] in d["e2e_summary"]
    assert d["control_median_fps_same_session"] == \
        d["e2e_summary"][d["control_config"]]["median_fps"]
    seg_rows = [r for rows in d["e2e_runs"].values() for r in rows
                if "detail" in r and "concat_wall_s" in r["detail"]]
    assert seg_rows, "expected segment-parallel runs"
    for r in seg_rows:
        # e2e wall includes segment encode + concat
        assert r["wall_s"] >= r["detail"]["seg_wall_s"]
        assert r["detail"]["concat_wall_s"] > 0
        assert r["detail"]["n_chunks"] >= 2
    # PSNR quality evidence for control and best
    assert d["control_config"] in d["psnr_vs_raw_60f"]
    assert d["best_crf28_config"] in d["psnr_vs_raw_60f"]


if __name__ == "__main__":
    test_wave34_a18_native_no_upscale()
    test_wave34_a18_verdict_matches_measurement()
    test_wave34_a18_diagnostics_not_counted()
    test_wave34_a18_segment_concat_included_and_control_present()
    print("wave34 a18 tests ok")
