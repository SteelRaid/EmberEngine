"""Wave10 proof: assets instantiate / catalog tree / thumbnails / dependencies.

Builds a real fixture library under proof/wave10_assets/library (OBJ cube +
MTL -> texture, glTF -> bin+texture+data URI, preview PNG, audio), then
asserts ground truths: tree aggregates, dependency closure/missing split,
instance matrix + transformed bounds from a real formats.load_model,
thumbnail pixels/methods/cache, contact sheet, pack-with-dependencies.
Writes proof/wave10_assets.json + proof/wave10_contact_sheet.png.
Run: python proof_wave10_assets.py
"""
import json
import shutil
import time
from pathlib import Path

from PIL import Image

import assets as A

HERE = Path(__file__).parent
PROOF = HERE / "proof"
LIB = PROOF / "wave10_assets" / "library"

CUBE = """mtllib chair_mat.mtl
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
f 1 2 3 4
f 5 8 7 6
f 1 5 6 2
f 2 6 7 3
f 3 7 8 4
f 5 1 4 8
"""


def build():
    if LIB.parent.exists():
        shutil.rmtree(LIB.parent)
    (LIB / "furniture" / "chairs").mkdir(parents=True)
    (LIB / "textures").mkdir()
    (LIB / "audio").mkdir()
    Image.new("RGB", (64, 32), (200, 30, 30)).save(
        LIB / "furniture" / "chairs" / "chair.png")
    Image.new("RGB", (48, 48), (120, 80, 40)).save(LIB / "textures" / "wood.png")
    (LIB / "furniture" / "chairs" / "chair.obj").write_text(CUBE)
    (LIB / "furniture" / "chairs" / "chair_mat.mtl").write_text(
        "newmtl wood\nmap_Kd ../../textures/wood.png\n"
        "map_Ks -s 1 1 1 missing_spec.png\n")
    (LIB / "furniture" / "table.gltf").write_text(json.dumps({
        "asset": {"version": "2.0"},
        "buffers": [{"uri": "table.bin", "byteLength": 4},
                    {"uri": "data:application/octet-stream;base64,AAAA"}],
        "images": [{"uri": "../textures/wood.png"}]}))
    (LIB / "furniture" / "table.bin").write_bytes(b"\x00" * 4)
    (LIB / "audio" / "rain.wav").write_bytes(b"RIFF rain")


def main():
    PROOF.mkdir(exist_ok=True)
    build()
    t0 = time.perf_counter()
    lib = A.catalog(LIB)
    assert len(lib) == 5, [a.path for a in lib]

    tree = lib.tree()
    assert tree["count"] == 5
    assert tree["children"]["furniture"]["children"]["chairs"]["count"] == 2
    assert lib.tree("type")["children"]["model"]["count"] == 2
    tree_text = lib.tree_text()

    chair_deps = lib.dependencies("chair", recursive=True)
    assert lib.get("wood").id in chair_deps["closure"]
    assert chair_deps["all_missing"] == ["missing_spec.png"]
    table_deps = lib.dependencies("table", recursive=True)
    assert table_deps["external"] and len(table_deps["embedded"]) == 1
    report = lib.dependency_report()
    assert report["edges"] == 3, report  # chair->mtl, mtl->wood, table->wood

    try:
        lib.instantiate("chair")
        raise AssertionError("missing dep must refuse instantiate")
    except A.AssetError as e:
        assert "missing_spec" in str(e)
    inst = lib.instantiate("chair", at=(10, 0, 0), rotation=(0, 0, 90),
                           scale=2, load=True, allow_missing=True,
                           collection="Dining")
    assert inst.summary["vertices"] == 8 and inst.summary["faces"] == 12
    lo, hi = inst.world_bounds()
    assert all(abs(a - b) < 1e-5 for a, b in zip(lo, [8, 0, 0]))
    assert all(abs(a - b) < 1e-5 for a, b in zip(hi, [10, 2, 2]))
    second = lib.instantiate("chair", allow_missing=True)
    assert second.name == "chair.001"
    lib.save()
    reloaded = A.AssetLibrary.load(LIB)
    assert [i.name for i in reloaded.instances] == ["chair", "chair.001"]

    thumbs = lib.thumbnails(size=128, overwrite=True)
    assert thumbs["count"] == 5
    chair_thumb = lib.thumbnail("chair", size=128)
    assert chair_thumb["method"] == "preview" and chair_thumb["cached"]
    with Image.open(chair_thumb["path"]) as img:
        assert img.size == (128, 128)
        assert img.getpixel((64, 64))[:3] == (200, 30, 30)
    sheet = lib.contact_sheet(PROOF / "wave10_contact_sheet.png",
                              columns=5, thumb=128)
    assert (sheet["width"], sheet["height"]) == (640, 128)
    assert len(A.catalog(LIB)) == 5  # .ashen-thumbs never rescanned

    pack = lib.make_pack(PROOF / "wave10_assets" / "table_kit.ashenpack",
                         assets=["table"], include_dependencies=True,
                         name="Table Kit")
    assert pack["asset_count"] == 3  # table + wood + table.bin dep file
    assert A.verify_pack(pack["path"])["ok"]

    out = {"assets": len(lib), "tree_root_count": tree["count"],
           "tree_text": tree_text, "dependency_report": report,
           "chair_closure": chair_deps["closure"],
           "chair_missing": chair_deps["all_missing"],
           "instance": inst.to_dict(), "world_bounds": [lo, hi],
           "thumbnails_by_method": thumbs["by_method"],
           "contact_sheet": sheet, "pack_assets": pack["asset_count"],
           "seconds": round(time.perf_counter() - t0, 3)}
    (PROOF / "wave10_assets.json").write_text(json.dumps(out, indent=2))
    print(tree_text)
    print(json.dumps({k: out[k] for k in
                      ("assets", "dependency_report", "chair_missing",
                       "world_bounds", "thumbnails_by_method",
                       "pack_assets", "seconds")}, indent=2))
    print("PASS proof_wave10_assets")


if __name__ == "__main__":
    main()
