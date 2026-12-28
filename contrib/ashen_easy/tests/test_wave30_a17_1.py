"""Wave30 A17-1 tests: ONE Blender-exported asset, all four legs.

Asset + Blender source truth + proof record live in proof/
(wave30_a17_1_asset.glb, wave30_a17_1_source.blend/.json,
wave30_a17_1.json/.png; authoring script proof_wave30_a17_1_blender.py,
proof script proof_wave30_a17_1.py). No Blender needed to run these:
they re-measure the shipped .glb against the shipped source truth
through the generic loader.

Run: python3 tests/test_wave30_a17_1.py  (plain runner, also pytest)
"""
import hashlib
import io
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import formats as F  # noqa: E402


def _proof_dir(marker):
    """Locate proof/ in either tree layout, cwd-independently.

    Local tree: contrib/ashen_easy/proof/.  Published tree: proof/
    at the repo root (audit HIGH-2 -- the old single hardcoded
    location aborted pytest collection with FileNotFoundError
    there).  Missing assets skip collection cleanly instead of
    aborting the whole suite."""
    here = Path(__file__).resolve().parent
    candidates = [here.parent / "proof",
                  *(p / "proof" for p in here.parents[1:3]),
                  here / "proof"]
    for cand in dict.fromkeys(candidates):
        if (cand / marker).is_file():
            return cand
    raise unittest.SkipTest(
        f"proof asset {marker!r} not found under any of "
        f"{[str(c) for c in dict.fromkeys(candidates)]}")

PROOF = _proof_dir("wave30_a17_1_source.json")
ASSET = PROOF / "wave30_a17_1_asset.glb"
TRUTH = json.loads((PROOF / "wave30_a17_1_source.json").read_text())
RECORD = json.loads((PROOF / "wave30_a17_1.json").read_text())


def _model():
    return F.load_model(ASSET)


def test_wave30_a17_1_provenance_single_blender_file():
    digest = hashlib.sha256(ASSET.read_bytes()).hexdigest()
    prov = RECORD["checks"]["provenance"]
    assert digest == prov["sha256"]
    assert "Blender" in prov["generator"]          # Khronos glTF Blender I/O
    assert TRUTH["blender_version"].startswith("5.3")
    assert "CC0" in prov["licence"]
    blend = PROOF / prov["source_blend"]
    assert hashlib.sha256(blend.read_bytes()).hexdigest() == \
        prov["source_blend_sha256"]
    counts = prov["glb_chunk_counts"]
    # all four legs in the SAME file, not a composite
    assert counts["cameras"] == 1 and counts["skins"] == 1
    assert counts["animations"] == 1 and counts["materials"] >= 4
    assert counts["images"] == 1


def test_wave30_a17_1_camera_fidelity_vs_blender_source():
    m = _model()
    cam = m.cameras[0]
    src = TRUTH["camera"]
    # Blender (x,y,z) Z-up -> glTF (x,z,-y)
    expect_pos = (src["location"][0], src["location"][2],
                  -src["location"][1])
    assert math.dist(cam["position"], expect_pos) < 1e-4
    wm = cam["world_matrix"]
    fwd = (-wm[2], -wm[6], -wm[10])
    n = math.sqrt(sum(c * c for c in fwd))
    fwd = tuple(c / n for c in fwd)
    sf = src["forward"]
    expect_fwd = (sf[0], sf[2], -sf[1])
    dot = sum(a * b for a, b in zip(fwd, expect_fwd))
    assert math.degrees(math.acos(max(-1.0, min(1.0, dot)))) < 0.01
    assert abs(cam["yfov"] - src["angle_y_rad"]) < 1e-5
    assert abs(cam["znear"] - src["clip_start"]) < 1e-5
    assert abs(cam["zfar"] - src["clip_end"]) < 1e-4
    assert len(m.lights) == 2
    assert {li["type"] for li in m.lights} == {"directional", "point"}


def test_wave30_a17_1_materials_texture_fidelity():
    m = _model()
    by_name = {mat["name"]: mat for mat in m.materials}
    assert set(by_name) == set(TRUTH["materials"])
    for name, mat in by_name.items():
        src = TRUTH["materials"][name]
        assert abs(mat["metallic"] - src["metallic"]) < 1e-5, name
        assert abs(mat["roughness"] - src["roughness"]) < 1e-5, name
        assert mat["double_sided"] == src["double_sided"], name
        if not src["has_texture"]:
            assert max(abs(a - b) for a, b in
                       zip(mat["base_color"], src["base_color"])) < 1e-5
        emissive = [c * mat.get("emissive_strength", 1.0)
                    for c in mat["emissive"]]
        expect = [c * src["emission_strength"]
                  for c in src["emission_color"][:3]]
        assert max(abs(a - b) for a, b in zip(emissive, expect)) < 1e-4
    assert by_name["ArmourSteel"]["has_base_color_texture"]
    from PIL import Image
    tex = Image.open(io.BytesIO(m.images[0]["data"])).convert("RGB")
    src_tex = Image.open(
        PROOF / TRUTH["texture"]["source_png"]).convert("RGB")
    assert tex.size == tuple(TRUTH["texture"]["size"]) == src_tex.size
    diff = [abs(a - b) for pa, pb in zip(tex.getdata(), src_tex.getdata())
            for a, b in zip(pa, pb)]
    assert sum(diff) / len(diff) < 1.0     # PNG embedded losslessly: 0.0


def test_wave30_a17_1_skin_animation_pose_fidelity():
    m = _model()
    assert sorted(m.skins[0]["joints"]) == sorted(TRUTH["bones"])
    assert len(m.skins[0]["joints"]) == 17
    assert len(m.skins[0]["inverse_bind_matrices"]) == 17
    assert len(m.joint_weights) == m.vertex_count
    assert max(abs(sum(w) - 1.0) for w in m.joint_weights) < 1e-5
    multi = sum(1 for w in m.joint_weights
                if sum(1 for x in w if x > 0.001) > 1)
    assert multi / m.vertex_count > 0.2    # genuinely blended skin
    anim = m.animations[0]
    assert anim["name"] == TRUTH["action"] == "Wave30Salute"
    assert max(max(c["times"]) for c in anim["channels"]) == 2.0
    # posed vertices at t=1s vs Blender evaluated mesh (set comparison:
    # exporter splits/reorders vertices, so nearest-neighbour both ways)
    import numpy as np
    truth = np.array([(v[0], v[2], -v[1]) for v in
                      TRUTH["evaluated"]["25"]["vertices"]])
    posed = np.array(F.evaluate_pose(m, 1.0))
    for src, dst in ((truth, posed), (posed, truth)):
        d = np.empty(len(src))
        for i in range(0, len(src), 512):
            chunk = src[i:i + 512]
            d[i:i + 512] = np.linalg.norm(
                chunk[:, None, :] - dst[None, :, :], axis=2).min(axis=1)
        assert float(np.sqrt((d ** 2).mean())) < 0.005
        assert float(d.max()) < 0.02
    rest = np.array(F.evaluate_pose(m, 0.0))
    disp = np.linalg.norm(posed - rest, axis=1)
    assert float(disp.max()) > 1.0 and float(disp.mean()) > 0.2


def test_wave30_a17_1_proof_record_thresholds():
    checks = RECORD["checks"]
    assert checks["thresholds"]["worst_pose_nn_rms_m"] < 0.005
    assert checks["thresholds"]["worst_pose_nn_max_m"] < 0.02
    assert checks["camera"]["position_err_m"] < 1e-4
    assert checks["render"]["size"] == [1280, 720]
    assert all(p["nonbg_px"] > 3000 for p in checks["render"]["panels"])
    assert checks["render"]["texture_off_ablation_px_diff_gt8"] > 1000
    proof_img = next((PROOF / n for n in
                      ("wave30_a17_1.png", "wave30_a17_1.jpg")
                      if (PROOF / n).is_file()), None)
    assert proof_img is not None and proof_img.stat().st_size > 10000


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_wave30_a17_1")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)}/{len(tests)} wave30 A17-1 tests passed")
