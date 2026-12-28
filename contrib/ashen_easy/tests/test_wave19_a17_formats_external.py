"""Wave19 A17: external-model format fidelity (real CC0 glTF bundles).

Ground truth is decoded independently of formats.py (numpy/struct over
the .gltf/.bin accessors). Losses (texture images except glTF/GLB all 3
and DAE base-colour 1, STL/3DS normals+UVs, OFF UVs) are asserted
as measured so they cannot silently change. Wave38: DAE now preserves
materials/face_mats/metallic/base-colour texture (was total loss).

Run: python3 -m pytest contrib/ashen_easy/tests/\
test_wave19_a17_formats_external.py -q
"""
import hashlib
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location(
    "wave19_a17", HERE / "wave19_a17_formats_external.py")
W = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = W
_spec.loader.exec_module(W)
F = W.F


def test_external_hashes_and_independent_decode():
    for name, spec in W.MODELS.items():
        for fname, (nbytes, sha) in spec["hashes"].items():
            raw = (spec["gltf"].parent / fname).read_bytes()
            assert len(raw) == nbytes
            assert hashlib.sha256(raw).hexdigest() == sha, fname
        truth = W.independent_truth(spec["gltf"])
        assert truth["generator"] == "Khronos glTF Blender I/O v1.6.16"
        assert len(truth["images"]) == 3          # diffuse/normal/ARM
        m = F.load_model(spec["gltf"])
        assert (m.vertex_count, m.face_count) == (spec["verts"],
                                                  spec["faces"])
        # positions/UVs/indices float32-exact vs independent decode
        assert [tuple(v) for v in m.vertices] == \
            [tuple(v) for v in truth["positions"]]
        assert [tuple(v) for v in m.uvs] == [tuple(v) for v in truth["uvs"]]
        assert [tuple(f) for f in m.faces] == truth["faces"]
        assert list(m.bounds()[0]) == truth["pos_min"]
        assert list(m.bounds()[1]) == truth["pos_max"]
        # normals renormalised on import (measured, bounded)
        raw = np.asarray(truth["normals"], dtype=np.float64)
        got = np.asarray(m.normals, dtype=np.float64)
        assert np.abs(raw - got).max() <= 1e-4
        assert np.abs(np.linalg.norm(got, axis=1) - 1).max() <= 1e-6
        assert m.materials[0]["has_base_color_texture"] is True
        assert m.metadata["images"] == 3


def test_all16_roundtrips_both_external_models():
    with tempfile.TemporaryDirectory() as td:
        for name, spec in W.MODELS.items():
            m = F.load_model(spec["gltf"])
            sub = Path(td) / name
            sub.mkdir()
            area, vol = W.area_volume(m)
            rows = W.roundtrip(m, W.soup(m), W.corner_rows(m),
                               area, vol, sub)
            assert len(rows) == 16
            for tag, r in rows.items():
                assert r["faces"] == spec["faces"], (name, tag)
                if r["soup_exact_expected"]:
                    assert r["soup_max_diff_m"] == 0.0, (name, tag)
                else:
                    assert r["soup_max_diff_m"] <= 1e-8, (name, tag)
                assert r["area_rel_err"] <= 1e-6, (name, tag)
                assert r["volume_rel_err"] <= 1e-6, (name, tag)
                assert tuple(r["preserved"]) == W.PRESERVED[tag], (name, tag)
                for err in (r["normal_max_err"], r["uv_max_err"]):
                    assert err is None or err <= 1e-6, (name, tag)
                # glTF/GLB re-export preserves the 3 texture images;
                # DAE (wave38) preserves the base-colour image only (1);
                # every other format still drops them (known loss)
                if tag in ("gltf", "glb"):
                    assert r["images_after"] == 3, (name, tag)
                elif tag == "dae":
                    assert r["images_after"] == 1, (name, tag)
                else:
                    assert r["images_after"] in (None, 0), (name, tag)
            # material factor fidelity where materials survive
            for tag in ("gltf", "glb", "obj", "usda", "usdz", "dae"):
                assert rows[tag]["material0"]["metallic"] == 1.0, tag
                # base-colour texture reference survives except via OBJ
                if tag == "obj":
                    assert rows[tag]["material0"][
                        "has_base_color_texture"] in (False, None), tag
                else:
                    assert rows[tag]["material0"][
                        "has_base_color_texture"] is True, tag
            for tag in ("fbx-binary", "fbx-ascii"):
                # FBX metallic now round-trips (was Phong loss, 0.0)
                assert rows[tag]["material0"]["metallic"] == 1.0, tag
            assert rows["dae"]["materials"] == 1      # wave38 DAE fix
            assert rows["stl-binary"]["vertices"] == 3 * spec["faces"]


def test_cross_format_chain_drift():
    vase = F.load_model(W.MODELS["ceramic_vase_01"]["gltf"])
    base = W.soup(vase)
    cur = vase
    with tempfile.TemporaryDirectory() as td:
        for ext, kwargs in [("obj", {}), ("glb", {}), ("usda", {}),
                            ("fbx", {}), ("ply", {"binary": True}),
                            ("dae", {})]:
            p = Path(td) / f"chain.{ext}"
            F.save_model(cur, p, **kwargs)
            cur = F.load_model(p)
            assert cur.face_count == 10296, ext
            assert float(np.abs(W.soup(cur) - base).max()) <= 1e-8, ext


def test_refusals_never_faked():
    with tempfile.TemporaryDirectory() as td:
        # Corrupt USDC: ValueError naming pxr when pxr is present
        # (wave34), FormatUnavailable when absent -- never a raw
        # pxr ErrorException, never faked/loaded.
        p = Path(td) / "x.usdc"
        p.write_bytes(b"PXR-USDC" + b"\0" * 64)
        try:
            F.load_model(p)
        except ValueError as e:
            assert "pxr" in str(e) or "usd-core" in str(e), e
        except F.FormatUnavailable:
            pass
        else:
            raise AssertionError("x.usdc loaded, must refuse")
        p = Path(td) / "x.abc"
        p.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 64)
        try:
            F.load_model(p)
        except F.FormatUnavailable:
            pass
        else:
            raise AssertionError("x.abc loaded, must refuse")
        # Corrupt .blend: real Blender (or assimp fallback) rejects
        # it with ValueError when installed, FormatUnavailable when
        # neither is -- never raw RuntimeError, never faked/loaded.
        p = Path(td) / "x.blend"
        p.write_bytes(b"BLENDER-v405" + b"\0" * 256)
        try:
            F.load_model(p)
        except F.FormatUnavailable:
            pass
        except ValueError as e:
            assert "assimp" in str(e) or "blender" in str(e).lower(), e
        else:
            raise AssertionError("x.blend loaded, must refuse")
