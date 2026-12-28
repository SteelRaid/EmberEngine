"""Wave10 tests: instantiate / catalog tree / thumbnails / dependencies.

Run: python3 -m pytest contrib/ashen_easy/tests/test_assets_wave10.py -q
 or: python3 contrib/ashen_easy/tests/test_assets_wave10.py
"""
import importlib.util
import json
import sys
import tempfile
import zipfile
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "ashen_assets", Path(__file__).resolve().parent.parent / "assets.py")
A = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = A
_spec.loader.exec_module(A)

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


def make_library(root):
    root = Path(root)
    (root / "furniture" / "chairs").mkdir(parents=True)
    (root / "textures").mkdir()
    (root / "audio").mkdir()
    from PIL import Image
    Image.new("RGB", (64, 32), (200, 30, 30)).save(
        root / "furniture" / "chairs" / "chair.png")          # preview
    Image.new("RGB", (48, 48), (120, 80, 40)).save(
        root / "textures" / "wood.png")
    (root / "furniture" / "chairs" / "chair.obj").write_text(CUBE)
    (root / "furniture" / "chairs" / "chair_mat.mtl").write_text(
        "newmtl wood\nmap_Kd ../../textures/wood.png\n"
        "map_Ks -s 1 1 1 missing_spec.png\n")
    (root / "furniture" / "table.gltf").write_text(json.dumps({
        "asset": {"version": "2.0"},
        "buffers": [{"uri": "table.bin", "byteLength": 4},
                    {"uri": "data:application/octet-stream;base64,AAAA"}],
        "images": [{"uri": "../textures/wood.png"}]}))
    (root / "furniture" / "table.bin").write_bytes(b"\x00" * 4)
    (root / "audio" / "rain.wav").write_bytes(b"RIFF rain")
    # dependency cycle via sidecar metadata
    (root / "a.obj").write_text("v 0 0 0\n")
    (root / "a.obj.json").write_text(json.dumps(
        {"metadata": {"dependencies": ["b.obj"]}}))
    (root / "b.obj").write_text("v 0 0 0\n")
    (root / "b.obj.json").write_text(json.dumps(
        {"metadata": {"dependencies": ["a.obj"]}}))
    return root


def expect_error(fn, needle=""):
    try:
        fn()
    except A.AssetError as e:
        assert needle.lower() in str(e).lower(), (needle, str(e))
        return
    raise AssertionError("expected AssetError")


def approx(a, b, eps=1e-6):
    return all(abs(x - y) < eps for x, y in zip(a, b))


def test_catalog_tree_category_type_tag():
    with tempfile.TemporaryDirectory() as d:
        lib = A.catalog(make_library(Path(d) / "assets"))
        tree = lib.tree()
        assert tree["count"] == len(lib) == 7, (tree["count"], len(lib))
        furn = tree["children"]["furniture"]
        assert furn["count"] == 3 and furn["types"] == {"model": 2,
                                                        "material": 1}
        chairs = furn["children"]["chairs"]
        assert chairs["path"] == "furniture/chairs" and chairs["count"] == 2
        assert lib.get("chair").id in chairs["assets"]
        assert tree["size"] == sum(a.size for a in lib)
        by_type = lib.tree("type")
        assert by_type["children"]["model"]["count"] == 4  # chair,table,a,b
        assert by_type["children"]["texture"]["count"] == 1
        by_tag = lib.tree("tag")
        assert by_tag["children"]["chair"]["count"] >= 1
        text = lib.tree_text()
        assert "furniture/" in text and "- chair (model" in text
        assert A.catalog_tree(lib)["count"] == 7
        expect_error(lambda: lib.tree("colour"), "category")


def test_dependencies_obj_mtl_gltf_missing_external_embedded_cycle():
    with tempfile.TemporaryDirectory() as d:
        lib = A.catalog(make_library(Path(d) / "assets"))
        chair = lib.dependencies("chair", recursive=True)
        assert chair["ids"] == [lib.get("chair_mat").id]
        assert lib.get("wood").id in chair["closure"]          # via MTL
        assert chair["all_missing"] == ["missing_spec.png"]
        table = lib.dependencies("table", recursive=True)
        statuses = {x["ref"]: x["status"] for x in table["direct"]}
        assert statuses["table.bin"] == "external"             # .bin uncataloged
        assert statuses["../textures/wood.png"] == "cataloged"
        assert len(table["embedded"]) == 1                     # data: URI
        assert table["all_missing"] == []
        # dependents: wood is used by chair_mat.mtl + table; recursively chair too
        direct = lib.dependents("wood")
        assert lib.get("table").id in direct
        assert lib.get("chair").id in lib.dependents("wood", recursive=True)
        report = lib.dependency_report()
        assert report["edges"] >= 4 and report["external_refs"] == 1
        assert list(report["missing"].values()) == [["missing_spec.png"]]
        cyc = lib.dependencies("a", recursive=True)
        assert cyc["closure"] == [lib.get("b").id] and cyc["cycles"]
        assert A.asset_dependencies(lib, "chair")["ids"] == chair["ids"]


def test_instantiate_transform_load_uniquify_persist():
    with tempfile.TemporaryDirectory() as d:
        lib = A.catalog(make_library(Path(d) / "assets"))
        # chair has a missing dep (missing_spec.png): must refuse, then allow
        expect_error(lambda: lib.instantiate("chair"), "missing_spec")
        inst = lib.instantiate("chair", at=(10, 0, 0), rotation=(0, 0, 90),
                               scale=2, load=True, allow_missing=True,
                               collection="Dining")
        assert inst.name == "chair" and inst.id == "inst-0001"
        assert inst.summary["vertices"] == 8 and inst.summary["faces"] == 12
        assert inst.missing_dependencies == ["missing_spec.png"]
        assert lib.get("wood").id in inst.dependencies
        # unit cube, scale2, rotZ90, at x=10: x in [8,10], y in [0,2], z [0,2]
        lo, hi = inst.world_bounds()
        assert approx(lo, [8, 0, 0], 1e-5) and approx(hi, [10, 2, 2], 1e-5), (lo, hi)
        assert approx(inst.transform_point((0, 0, 0)), (10, 0, 0))
        second = lib.instantiate("chair", allow_missing=True)
        assert second.name == "chair.001"
        dup = lib.duplicate_instance(inst, offset=(0, 5, 0))
        assert dup.name == "chair.002" and dup.location == (10.0, 5.0, 0.0)
        assert dup.summary["vertices"] == 8
        expect_error(lambda: lib.instantiate("chair", scale=0,
                                             allow_missing=True), "scale")
        expect_error(lambda: lib.instantiate("chair", at=(1, 2),
                                             allow_missing=True), "at/location")
        # persistence: instances + sequence survive save/load
        lib.save()
        lib2 = A.AssetLibrary.load(Path(d) / "assets")
        assert [i.name for i in lib2.instances] == \
            ["chair", "chair.001", "chair.002"]
        assert lib2.get_instance("chair").world_bounds()[1][0] == 10.0
        assert lib2.instantiate("rain").id == "inst-0004"
        lib2.remove_instance("chair.001")
        assert lib2.clear_instances() == 3 and lib2.instances == []
        one = A.instantiate(lib, "rain", at=(1, 2, 3))
        assert one.type == "audio" and one.location == (1.0, 2.0, 3.0)


def test_thumbnails_preview_placeholder_cache_contact_sheet():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "assets")
        lib = A.catalog(root)
        from PIL import Image
        chair = lib.thumbnail("chair", size=64)
        assert chair["method"] == "preview" and not chair["cached"]
        with Image.open(chair["path"]) as img:
            assert img.size == (64, 64) and img.format == "PNG"
            assert img.getpixel((32, 32))[:3] == (200, 30, 30)  # real preview
        assert lib.thumbnail("chair", size=64)["cached"] is True
        wood = lib.thumbnail("wood", size=32)
        assert wood["method"] == "image"
        rain = lib.thumbnail("rain", size=32)      # no image: honest placeholder
        assert rain["method"] == "placeholder" and "reason" in rain
        with Image.open(rain["path"]) as img:
            assert img.size == (32, 32)
        batch = lib.thumbnails(size=48, overwrite=True)
        assert batch["count"] == 7 and sum(batch["by_method"].values()) == 7
        sheet = lib.contact_sheet(Path(d) / "sheet.png", columns=4, thumb=32)
        assert (sheet["width"], sheet["height"], sheet["rows"]) == (128, 64, 2)
        # thumbnails never pollute the catalog on rescan
        assert len(A.catalog(root)) == 7
        expect_error(lambda: lib.thumbnail("chair", size=8), "16..1024")
        assert A.make_thumbnail(lib, "wood", size=16)["method"] in \
            ("image", "preview")


def test_pack_include_dependencies():
    with tempfile.TemporaryDirectory() as d:
        lib = A.catalog(make_library(Path(d) / "assets"))
        plain = lib.manifest(assets=["table"])
        assert plain["asset_count"] == 1
        assert plain["assets"][0]["dependencies"] == [lib.get("wood").id]
        pack = lib.make_pack(Path(d) / "kit.ashenpack", assets=["table"],
                             include_dependencies=True, name="Kit")
        assert pack["asset_count"] == 3            # table + wood + table.bin dep file
        with zipfile.ZipFile(Path(d) / "kit.ashenpack") as zf:
            names = zf.namelist()
        assert any(n.endswith("wood.png") for n in names), names
        assert any(n.endswith("table.bin") for n in names), names
        assert A.verify_pack(Path(d) / "kit.ashenpack")["ok"]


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
