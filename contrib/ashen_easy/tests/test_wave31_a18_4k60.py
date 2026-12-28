"""Wave31 A18-4: proof JSON must be internally honest.

PASS-ready may only be true when the measured e2e median is >=60fps;
render-only realtime must not flip it. Native 4K, no upscaling flags.
"""
import json
from pathlib import Path

PROOF = Path(__file__).resolve().parent.parent / "proof" / "wave31_a18_4k60.json"


def _load():
    return json.loads(PROOF.read_text())


def test_wave31_a18_native_no_upscale():
    d = _load()
    assert d["scene"]["upscaling"] is False
    assert d["scene"]["half_res"] is False
    assert d["scene"]["frame_reuse"] is False
    for run in d["e2e_runs_abba"]:
        assert run["probe"]["width"] == 3840
        assert run["probe"]["height"] == 2160
        assert run["probe"]["nb_frames"] == run["frames"]


def test_wave31_a18_verdict_matches_measurement():
    d = _load()
    assert d["a18_4_pass_ready"] == (d["e2e_best_median_fps"] >= 60)
    assert d["render_only_realtime_60"] == (
        d["render_only_best_wall_fps"] >= 60)
    assert d["frame_motion_hash_differs"] is True


if __name__ == "__main__":
    test_wave31_a18_native_no_upscale()
    test_wave31_a18_verdict_matches_measurement()
    print("wave31 a18 tests ok")
