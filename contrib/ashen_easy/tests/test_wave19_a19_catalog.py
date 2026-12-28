"""Wave19 A19: external CC0 catalog (no render; hashes/catalog/pack)."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # contrib/
sys.path.insert(0, str(HERE.parent))                 # ashen_easy/

from ashen_easy import assets as A
from ashen_easy.formats import load_model

PROOF = HERE.parent / "proof"
LIB = PROOF / "wave19_a19_library"


def test_hashes_and_licence_record():
    record = (PROOF / "wave19_a19_LICENSE.md").read_text()
    for slug in ("brass_pot_01", "wooden_stool_02", "marble_01",
                 "autumn_field"):
        assert slug in record
    assert "CC0 1.0" in record and "polyhaven.com/license" in record
    manifest = json.loads(
        (LIB / "ashen-catalog.json").read_text()) if \
        (LIB / "ashen-catalog.json").exists() else None
    assert manifest is not None, "run proof_wave19_a19_catalog_hero first"


def test_catalog_external_library():
    lib = A.catalog(LIB, hash_files=True)
    assert len(lib) == 12
    stats = lib.stats()
    assert stats["by_type"]["model"]["count"] == 2
    assert stats["by_type"]["texture"]["count"] == 9
    assert stats["by_type"]["environment"]["count"] == 1
    val = lib.validate()
    assert val["ok"] and val["warnings"] == 0     # sidecars: author/licence
    assert [a.name for a in lib.search("bras pot", type="model")] == \
        ["brass_pot_01_1k"]
    assert lib.get("brass_pot_01_1k").license == "CC0 1.0"
    assert lib.get("autumn_field_1k").author == "Sergej Majboroda"
    for name, faces in (("brass_pot_01_1k", 3760),
                        ("wooden_stool_02_1k", 11146)):
        deps = lib.dependencies(name, recursive=True)
        assert deps["all_missing"] == []
        assert len(deps["external"]) == 1
        assert deps["external"][0].endswith(".bin")
        model = load_model(str(lib.get(name).abspath(lib.root)))
        assert len(model.faces) == faces and len(model.uvs) == \
            len(model.vertices)


def test_pack_includes_bin_and_unpacked_loads():
    lib = A.catalog(LIB)
    with tempfile.TemporaryDirectory() as d:
        pack = lib.make_pack(Path(d) / "kit.ashenpack",
                             assets=["brass_pot_01_1k"],
                             include_dependencies=True, name="Pot Kit")
        # glTF + diff/nor/arm + the uncataloged .bin dependency file
        assert pack["asset_count"] == 5, pack["manifest"]["assets"]
        dep_files = [e for e in pack["manifest"]["assets"]
                     if e["metadata"].get("dependency_file")]
        assert [e["source_path"] for e in dep_files] == \
            ["models/brass_pot_01/brass_pot_01.bin"]
        assert A.verify_pack(Path(d) / "kit.ashenpack")["ok"]
        unpacked = A.import_pack(Path(d) / "kit.ashenpack",
                                 Path(d) / "unpacked")
        model = load_model(str(
            unpacked.get("brass_pot_01_1k").abspath(unpacked.root)))
        assert len(model.faces) == 3760


def test_proof_json_if_present():
    p = PROOF / "wave19_a19_proof.json"
    if not p.exists():
        return
    report = json.loads(p.read_text())
    assert report["all_checks_pass"], report["checks"]
    assert report["catalog"]["assets"] == 12
    assert report["hero"]["size"] == [1280, 720]


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1; print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
