"""Catalog depth tests: editable catalogs, smart collections, favorites/
rating/usage, validation, multi-library registry, pack round-trip.

Run: python3 -m pytest contrib/ashen_easy/tests/test_assets_catalogs.py -q
 or: python3 contrib/ashen_easy/tests/test_assets_catalogs.py
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "ashen_assets", Path(__file__).resolve().parent.parent / "assets.py")
A = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = A
_spec.loader.exec_module(A)


def make_library(root, name="props"):
    root = Path(root)
    (root / "furniture").mkdir(parents=True)
    (root / "textures").mkdir()
    (root / "furniture" / "red_chair.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 3\n")
    (root / "furniture" / "red_chair.obj.json").write_text(json.dumps(
        {"tags": ["hero"], "description": "A comfy seat", "author": "Tester",
         "license": "CC0", "copyright": "Tester 2026",
         "catalog": "Props/Seating", "favorite": True, "rating": 4.5}))
    (root / "furniture" / "blue_table.obj").write_text("v 0 0 0\n")
    (root / "textures" / "wood.png").write_bytes(b"\x89PNG wood")
    (root / "loose_lamp.obj").write_text("v 0 0 1\n")
    return root


def expect_error(fn, needle=""):
    try:
        fn()
    except A.AssetError as e:
        assert needle.lower() in str(e).lower(), (needle, str(e))
        return str(e)
    raise AssertionError("expected AssetError")


def test_catalog_defaults_sidecar_and_search():
    with tempfile.TemporaryDirectory() as d:
        lib = A.catalog(make_library(Path(d) / "props"))
        chair = lib.get("red_chair")
        # sidecar catalog wins over folder; others start in folder catalog
        assert chair.catalog == "Props/Seating"
        assert chair.copyright == "Tester 2026"
        assert chair.favorite is True and chair.rating == 4.5
        assert lib.get("blue_table").catalog == "furniture"
        assert lib.get("loose_lamp").catalog == ""      # top level
        paths = {c["path"] for c in lib.catalogs()}
        assert {"Props", "Props/Seating", "furniture", "textures"} <= paths
        props = lib.get_catalog("props")                # case-insensitive
        assert props["count"] == 1 and props["direct_count"] == 0
        assert props["children"] == ["Props/Seating"]
        # subtree search + unassigned search
        assert [a.name for a in lib.search(catalog="Props")] == ["red_chair"]
        assert [a.name for a in lib.search(catalog="")] == ["loose_lamp"]
        assert [a.name for a in lib.catalog_assets("Props")] == ["red_chair"]
        assert lib.catalog_assets("Props", recursive=False) == []
        stats = lib.stats()
        assert stats["catalogs"]["Props/Seating"] == 1
        assert stats["favorites"] == 1 and stats["unassigned"] == 1


def test_create_assign_rename_merge_delete():
    with tempfile.TemporaryDirectory() as d:
        lib = A.catalog(make_library(Path(d) / "props"))
        created = lib.create_catalog("Sets/Dining Room",
                                     description="Dining set")
        assert created["parent"] == "Sets" and created["name"] == "Dining Room"
        assert lib.get_catalog("Sets")["count"] == 0    # empty kept
        expect_error(lambda: lib.create_catalog("Sets"), "already exists")
        expect_error(lambda: lib.create_catalog("Bad:Path"), "bad catalog")
        expect_error(lambda: lib.assign_catalog("blue_table", "Nope"),
                     "no catalog")
        out = lib.assign_catalog(["blue_table", "loose_lamp"],
                                 "Sets/Dining Room")
        assert out["count"] == 2
        assert lib.get_catalog("Sets")["count"] == 2
        # tree includes empty + unassigned handling
        tree = lib.tree("catalog")
        assert tree["count"] == len(lib)
        assert tree["children"]["Sets"]["children"]["Dining Room"]["count"] == 2
        lib.create_catalog("Empty/Nested")
        tree = lib.tree("catalog")
        assert tree["children"]["Empty"]["children"]["Nested"]["count"] == 0
        assert "Empty/" in lib.tree_text("catalog")
        # rename subtree: assignments follow, uuid stable
        before_id = lib.get_catalog("Sets")["id"]
        renamed = lib.rename_catalog("Sets", "Scenes")
        assert renamed["id"] == before_id and renamed["moved_assets"] == 2
        assert lib.get("blue_table").catalog == "Scenes/Dining Room"
        expect_error(lambda: lib.rename_catalog("Scenes", "Props"),
                     "already exists")
        expect_error(lambda: lib.rename_catalog("Scenes", "Scenes/Inner"),
                     "inside itself")
        # merge into existing
        lib.rename_catalog("Scenes", "Props", merge=True)
        assert lib.get("blue_table").catalog == "Props/Dining Room"
        assert lib.get_catalog("Props")["count"] == 3
        # delete: assets move to parent, never deleted
        expect_error(lambda: lib.delete_catalog("Props"), "recursive")
        result = lib.delete_catalog("Props/Dining Room")
        assert result["moved_assets"] == 2 and result["moved_to"] == "Props"
        assert lib.get("blue_table").catalog == "Props"
        result = lib.delete_catalog("Props", move_assets_to="",
                                    recursive=True)
        assert set(result["deleted"]) == {"Props", "Props/Seating"}
        assert lib.get("red_chair").catalog == ""
        assert len(lib) == 4                            # assets untouched
        expect_error(lambda: lib.delete_catalog("Props"), "no catalog")


def test_catalogs_txt_roundtrip_and_persistence():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "props")
        lib = A.catalog(root)
        lib.create_catalog("Props/Tables")
        text = lib.export_catalogs_txt()
        assert "VERSION 1" in text
        assert ":Props/Seating:Seating" in text
        saved = lib.save_catalogs_txt()
        assert saved.name == "blender_assets.cats.txt" and saved.is_file()
        # import into a fresh library preserves uuids
        other_root = Path(d) / "other"
        other_root.mkdir()
        (other_root / "thing.obj").write_text("v 0 0 0\n")
        other = A.catalog(other_root)
        result = other.import_catalogs_txt(saved)
        assert "Props/Seating" in result["created"]
        assert other.get_catalog("Props/Seating")["id"] == \
            lib.get_catalog("Props/Seating")["id"]
        assert other.import_catalogs_txt(text)["created"] == []
        # catalogs/collections/favorites survive save + rescan refresh
        lib.save_collection("Heroes", tags=["hero"])
        lib.save()
        lib2 = A.open_library(root)                     # loads + refreshes
        assert lib2.get("red_chair").catalog == "Props/Seating"
        assert lib2.get("red_chair").favorite is True
        assert [a.name for a in lib2.collection_assets("Heroes")] == \
            ["red_chair"]
        assert lib2.get_catalog("Props/Tables")["count"] == 0


def test_old_catalog_json_migrates():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "old"
        root.mkdir()
        (root / "chair.obj").write_text("mesh")
        # pre-catalog format: no catalog/favorite/rating keys at all
        (root / A.CATALOG_FILENAME).write_text(json.dumps({
            "format": "ashen-catalog", "version": 1, "name": "old",
            "assets": [{"id": "chair-1", "name": "chair", "path": "chair.obj",
                        "type": "model", "size": 4, "category": "furniture",
                        "tags": ["seat"]}]}))
        lib = A.AssetLibrary.load(root, root=root)
        chair = lib.get("chair")
        assert chair.catalog == "furniture"             # folder fallback
        assert chair.favorite is False and chair.rating == 0.0
        assert lib.get_catalog("furniture")["count"] == 1


def test_favorite_rating_usage_and_bulk_edit():
    with tempfile.TemporaryDirectory() as d:
        lib = A.catalog(make_library(Path(d) / "props"))
        lib.rate("blue_table", 5)
        lib.favorite("blue_table")
        expect_error(lambda: lib.rate("blue_table", 6), "0..5")
        assert [a.name for a in lib.search(favorites_only=True,
                                           sort="rating")] == \
            ["blue_table", "red_chair"]
        assert [a.name for a in lib.search(min_rating=4.6)] == ["blue_table"]
        inst = lib.instantiate("blue_table", at=(1, 0, 0))
        assert inst.name == "blue_table"
        assert lib.get("blue_table").use_count == 1
        assert lib.get("blue_table").last_used > 0
        lib.record_use("red_chair")
        lib.record_use("red_chair")
        assert [a.name for a in lib.search(sort="most_used")][:2] == \
            ["red_chair", "blue_table"]
        assert lib.search(sort="recently_used")[0].name == "red_chair"
        out = lib.bulk_edit(query="table", add_tags=["dining"],
                            author="Crew", catalog="Props/Tables",
                            create_catalog=True, rating=3)
        assert out["count"] == 1
        table = lib.get("blue_table")
        assert "dining" in table.tags and table.author == "Crew"
        assert table.catalog == "Props/Tables" and table.rating == 3
        lib.bulk_edit(refs=["blue_table"], remove_tags=["dining"],
                      favorite=False)
        assert "dining" not in table.tags and table.favorite is False
        expect_error(lambda: lib.bulk_edit(catalog="Nope"), "no catalog")


def test_smart_collections_live_and_rename():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "props")
        lib = A.catalog(root)
        spec = lib.save_collection("Models", type="model", sort="name")
        assert spec["count"] == 3
        expect_error(lambda: lib.save_collection("Models", type="model"),
                     "already exists")
        (root / "new_chair.obj").write_text("v 0 0 0\n")
        lib.refresh()
        names = [a.name for a in lib.collection_assets("Models")]
        assert names == ["blue_table", "loose_lamp", "new_chair",
                         "red_chair"]                   # live, not frozen
        assert lib.collections()[0]["count"] == 4
        lib.rename_collection("Models", "All Models")
        assert [c["name"] for c in lib.collections()] == ["All Models"]
        lib.delete_collection("All Models")
        expect_error(lambda: lib.collection_assets("All Models"),
                     "no collection")
        # collection catalog filter follows a catalog rename
        lib.save_collection("Seating", catalog="Props")
        assert len(lib.collection_assets("Seating")) == 1
        lib.rename_catalog("Props", "Furniture Sets")
        assert len(lib.collection_assets("Seating")) == 1


def test_validate_lint():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "props")
        (root / "furniture" / "broken.obj").write_text(
            "mtllib missing.mtl\nv 0 0 0\n")
        lib = A.catalog(root)
        lib.create_catalog("Empty")
        report = lib.validate(max_size=10)
        assert not report["ok"] and report["errors"] == 1
        assert report["counts"]["missing_dependency"] == 1
        assert report["counts"]["empty_catalog"] == 1
        assert report["counts"]["unassigned_catalog"] == 1
        assert report["counts"]["no_license"] >= 1
        assert report["counts"]["oversized"] >= 1
        (root / "furniture" / "broken.obj").unlink()
        lib.refresh()
        assert lib.validate()["ok"]                     # warnings allowed


def test_pack_preserves_catalogs_collections_metadata():
    with tempfile.TemporaryDirectory() as d:
        lib = A.catalog(make_library(Path(d) / "props"))
        lib.create_catalog("Props/Tables")
        lib.save_collection("Heroes", tags=["hero"])
        pack = Path(d) / "kit.ashenpack"
        lib.make_pack(pack, name="Kit")
        info = A.inspect_pack(pack)
        assert any(c["path"] == "Props/Seating"
                   for c in info["manifest"]["catalogs"])
        entry = next(a for a in info["assets"] if a["name"] == "red_chair")
        assert entry["catalog"] == "Props/Seating"
        assert entry["favorite"] is True and entry["rating"] == 4.5
        lib2 = A.import_pack(pack, Path(d) / "unpacked")
        assert lib2.get("red_chair").catalog == "Props/Seating"
        assert lib2.get("red_chair").copyright == "Tester 2026"
        assert lib2.get_catalog("Props/Tables")["count"] == 0
        assert [a.name for a in lib2.collection_assets("Heroes")] == \
            ["red_chair"]


def test_registry_multi_library():
    with tempfile.TemporaryDirectory() as d:
        props = make_library(Path(d) / "props")
        hdri = Path(d) / "hdri"
        hdri.mkdir()
        (hdri / "sky.hdr").write_bytes(b"#?RADIANCE")
        (hdri / "wood.png").write_bytes(b"\x89PNG wood")   # dupe of props wood
        (hdri / "red_chair.obj").write_text("different chair\n")
        reg = A.open_libraries([props, hdri])
        assert reg.names == ["hdri", "props"] and len(reg) == 2
        hits = reg.search("chair", type="model")
        assert {h["library"] for h in hits} == {"props", "hdri"}
        assert all(":" in h["id"] for h in hits)
        stats = reg.stats()
        assert stats["assets"] == 7 and stats["library_count"] == 2
        assert stats["by_type"]["model"] == 4
        assert reg.check()["healthy"]
        dupes = reg.duplicates()
        assert len(dupes) == 1
        assert {g["library"] for g in dupes[0]} == {"props", "hdri"}
        # qualified vs ambiguous bare refs
        name, _lib, asset = reg.find("props:red_chair")
        assert name == "props" and asset.name == "red_chair"
        expect_error(lambda: reg.find("red_chair"), "qualified")
        expect_error(lambda: reg.find("props:ghost"), "no asset")
        inst = reg.instantiate("props:blue_table", at=(0, 1, 0))
        assert inst.location == (0.0, 1.0, 0.0)
        assert reg.get_library("props").get("blue_table").use_count == 1
        assert "props" in reg.catalogs()
        assert reg.validate()["ok"]
        expect_error(lambda: reg.add(props), "already registered")
        reg.remove("hdri")
        assert reg.names == ["props"]
        # describe / cheat sheet mention the new surface
        assert "open_libraries" in A.describe()["functions"]
        assert "create_catalog" in A.cheat_sheet()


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
