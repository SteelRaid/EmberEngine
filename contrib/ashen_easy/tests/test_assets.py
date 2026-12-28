"""Synthetic-fixture tests for contrib/ashen_easy/assets.py.

Run: python3 -m pytest contrib/ashen_easy/tests/test_assets.py -q
 or: python3 contrib/ashen_easy/tests/test_assets.py   (plain runner)
"""
import importlib.util
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "ashen_assets", Path(__file__).resolve().parent.parent / "assets.py")
A = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = A
_spec.loader.exec_module(A)


def make_library(root):
    """A small asset tree: models, textures, preview, sidecar, junk."""
    root = Path(root)
    (root / "furniture").mkdir(parents=True)
    (root / "textures").mkdir()
    (root / "audio").mkdir()
    (root / "furniture" / "red_chair.obj").write_text("chair mesh v1")
    (root / "furniture" / "red_chair.png").write_bytes(b"\x89PNG preview")
    (root / "furniture" / "red_chair.obj.json").write_text(json.dumps(
        {"tags": ["hero", "interior"], "description": "A comfy seat",
         "author": "Tester", "license": "CC0"}))
    (root / "furniture" / "blue_table.glb").write_bytes(b"glTF table bytes")
    (root / "textures" / "wood_diffuse.png").write_bytes(b"\x89PNG wood")
    (root / "textures" / "sky.hdr").write_bytes(b"#?RADIANCE sky")
    (root / "audio" / "rain_loop.wav").write_bytes(b"RIFF rain")
    (root / "notes.txt").write_text("not an asset")
    (root / ".hidden.obj").write_text("hidden")
    return root


def expect_error(fn, needle=""):
    try:
        fn()
    except A.AssetError as e:
        assert needle.lower() in str(e).lower(), (needle, str(e))
        return str(e)
    raise AssertionError("expected AssetError")


def test_catalog_scan_types_previews_sidecars():
    with tempfile.TemporaryDirectory() as d:
        lib = A.catalog(make_library(Path(d) / "assets"))
        names = {a.name for a in lib}
        # preview png + sidecar json + notes.txt + hidden are not assets
        assert names == {"red_chair", "blue_table", "wood_diffuse",
                         "sky", "rain_loop"}, names
        chair = lib.get("red_chair")
        assert chair.type == "model" and chair.category == "furniture"
        assert chair.preview == "furniture/red_chair.png", chair.preview
        assert chair.author == "Tester" and chair.license == "CC0"
        assert "hero" in chair.tags and "red" in chair.tags
        assert "furniture" in chair.tags          # folder auto-tag
        assert lib.get("sky").type == "environment"
        assert lib.get("wood_diffuse").type == "texture"
        assert lib.get("wood_diffuse").preview == "textures/wood_diffuse.png"
        assert lib.get("rain_loop").type == "audio"
        stats = lib.stats()
        assert stats["assets"] == 5 and stats["missing"] == 0
        assert stats["by_type"]["model"]["count"] == 2
        assert lib.tags()["hero"] == 1
        assert lib.categories()["furniture"] == 2
        # include_all picks up the .txt as type other
        lib2 = A.catalog(Path(d) / "assets", include_all=True)
        assert lib2.get("notes").type == "other"
        # type filter at scan time
        lib3 = A.catalog(Path(d) / "assets", types=["mesh"])
        assert {a.name for a in lib3} == {"red_chair", "blue_table"}


def test_search_ranking_filters_and_typos():
    with tempfile.TemporaryDirectory() as d:
        lib = A.catalog(make_library(Path(d) / "assets"))
        assert [a.name for a in lib.search("red chair")] == ["red_chair"]
        assert [a.name for a in lib.search("chiar")] == ["red_chair"]  # typo
        assert [a.name for a in lib.search("hero")] == ["red_chair"]   # tag
        assert [a.name for a in lib.search("comfy")] == ["red_chair"]  # desc
        assert {a.name for a in lib.search("", type="model")} == \
            {"red_chair", "blue_table"}
        assert {a.name for a in lib.search("", type="image")} == \
            {"wood_diffuse"}                                            # alias
        assert [a.name for a in lib.search("", tags=["hero", "interior"])] == \
            ["red_chair"]
        assert lib.search("", tags=["hero", "nope"]) == []
        assert {a.name for a in lib.search("", any_tags=["hero", "rain"])} == \
            {"red_chair", "rain_loop"}
        assert {a.name for a in lib.search("", category="textures")} == \
            {"wood_diffuse", "sky"}
        assert [a.name for a in lib.search("", extension=".obj")] == ["red_chair"]
        assert len(lib.search("", limit=2)) == 2
        assert lib.search("purple elephant") == []   # every word must match
        sizes = [a.size for a in lib.search("", sort="size")]
        assert sizes == sorted(sizes, reverse=True)
        expect_error(lambda: lib.search("", type="banana"), "unknown asset type")
        expect_error(lambda: lib.search("", sort="random"), "sort")
        # one-call search straight from a folder
        found = A.find_assets(Path(d) / "assets", "table", type="model")
        assert [a.name for a in found] == ["blue_table"]


def test_get_add_remove_annotate_merge():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "assets")
        lib = A.catalog(root)
        chair = lib.get("furniture/red_chair.obj")       # by path
        assert lib.get(chair.id) is chair                # by id
        assert lib.get("red_chair.obj") is chair         # by filename
        assert chair in lib and "nope" not in lib
        expect_error(lambda: lib.get("red_chiar"), "did you mean")
        lib.add_tags(chair, "Featured, comfy")
        assert "featured" in chair.tags and "comfy" in chair.tags
        lib.remove_tags(chair, ["comfy"])
        assert "comfy" not in chair.tags
        lib.annotate(chair, description="Best seat")
        assert chair.description == "Best seat"
        outside = Path(d) / "loose.stl"
        outside.write_text("loose mesh")
        added = lib.add_file(outside, tags=["loose"])
        assert Path(added.path).is_absolute() and added.type == "model"
        expect_error(lambda: lib.add_file(outside), "already cataloged")
        expect_error(lambda: lib.add_file(Path(d) / "ghost.obj"), "no such file")
        assert lib.remove(added.id).name == "loose"
        other = A.catalog(root)
        result = lib.merge(other)
        assert result["added"] == [] and len(result["skipped"]) == 5


def test_save_load_move_and_refresh_preserves_edits():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "assets")
        lib = A.catalog(root)
        lib.add_tags("red_chair", ["keepme"])
        saved = lib.save()
        assert saved.name == A.CATALOG_FILENAME and saved.is_file()
        data = json.loads(saved.read_text())
        assert data["format"] == "ashen-catalog" and len(data["assets"]) == 5
        # move the whole folder: relative paths must still resolve
        moved = Path(d) / "moved_assets"
        shutil.move(str(root), str(moved))
        lib2 = A.open_library(moved)
        assert lib2.check()["healthy"], lib2.check()
        assert "keepme" in lib2.get("red_chair").tags   # edits survived
        # refresh reports add/remove/change
        (moved / "furniture" / "green_lamp.obj").write_text("lamp")
        (moved / "audio" / "rain_loop.wav").unlink()
        (moved / "furniture" / "blue_table.glb").write_bytes(b"changed longer!")
        report = lib2.refresh()
        assert len(report["added"]) == 1 and len(report["removed"]) == 1
        assert len(report["changed"]) == 1, report
        assert "keepme" in lib2.get("red_chair").tags   # still preserved
        expect_error(lambda: A.AssetLibrary.load(Path(d) / "nope.json"),
                     "no catalog")
        bad = Path(d) / "bad.json"
        bad.write_text("{not json")
        expect_error(lambda: A.AssetLibrary.load(bad), "not valid json")


def test_check_missing_changed_duplicates():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "assets")
        (root / "textures" / "wood_copy.png").write_bytes(b"\x89PNG wood")
        lib = A.catalog(root)
        assert lib.check(deep=True)["healthy"]
        assert all(a.sha256 for a in lib)               # deep filled hashes
        dupes = lib.duplicates()
        assert len(dupes) == 1
        assert {a.name for a in dupes[0]} == {"wood_diffuse", "wood_copy"}
        (root / "furniture" / "blue_table.glb").write_bytes(b"tampered table!!")
        (root / "audio" / "rain_loop.wav").unlink()
        report = lib.check(deep=True)
        assert report["missing"] == [lib.get("rain_loop").id]
        assert report["changed"] == [lib.get("blue_table").id]
        assert not report["healthy"]
        assert [a.name for a in lib.missing()] == ["rain_loop"]
        assert [a.name for a in lib.search("", missing_only=True)] == ["rain_loop"]


def test_pack_manifest_verify_unpack_import():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "assets")
        lib = A.catalog(root)
        pack = Path(d) / "kit.ashenpack"
        result = A.make_pack(lib, pack, name="Interior Kit", version="2.1",
                             author="Tester", license="CC0",
                             query="", type="model")
        assert result["asset_count"] == 2 and pack.is_file()
        info = A.inspect_pack(pack)
        assert info["name"] == "Interior Kit" and info["pack_version"] == "2.1"
        entry = next(a for a in info["assets"] if a["name"] == "red_chair")
        assert entry["path"] == "assets/furniture/red_chair.obj"
        assert entry["sha256"] == A.hash_file(root / "furniture/red_chair.obj")
        assert "hero" in entry["tags"]
        assert A.verify_pack(pack)["ok"]
        # manifest-only json + verify against the source tree
        manifest_path = Path(d) / "kit.json"
        A.make_pack(lib, manifest_path, name="Interior Kit", type="model")
        assert A.verify_manifest(manifest_path, root)["ok"]
        (root / "furniture" / "red_chair.obj").write_text("edited chair!")
        bad = A.verify_manifest(manifest_path, root)
        assert not bad["ok"] and bad["errors"], bad
        # unpack elsewhere: catalog + tags survive, files identical
        dest = Path(d) / "unpacked"
        out = A.unpack_pack(pack, dest)
        assert (dest / "assets/furniture/red_chair.obj").read_text() == \
            "chair mesh v1"
        lib2 = A.open_library(dest, refresh=False)
        assert len(lib2) == 2 and "hero" in lib2.get("red_chair").tags
        assert lib2.check()["healthy"]
        # unpack again over identical files: skipped, not an error
        again = A.unpack_pack(pack, dest)
        assert again["written"] == [] and again["skipped"]
        # import_pack returns a ready library
        lib3 = A.import_pack(pack, Path(d) / "imported")
        assert [a.name for a in lib3.search("chair")] == ["red_chair"]
        # packing a missing file refuses with a fix hint; skip_missing works
        (root / "furniture" / "blue_table.glb").unlink()
        lib.refresh()
        (root / "furniture" / "blue_table.glb").write_bytes(b"glTF table bytes")
        lib4 = A.catalog(root)
        (root / "furniture" / "blue_table.glb").unlink()
        expect_error(lambda: lib4.make_pack(Path(d) / "x.zip", type="model"),
                     "missing")
        skipped = lib4.make_pack(Path(d) / "x.zip", type="model",
                                 skip_missing=True)
        assert skipped["asset_count"] == 1 and len(skipped["skipped_missing"]) == 1


def test_pack_tamper_extra_and_zip_slip_refused():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "assets")
        lib = A.catalog(root)
        pack = Path(d) / "kit.zip"
        lib.make_pack(pack, name="Kit", type="model")
        # rebuild the zip with one file tampered + one extra file
        tampered = Path(d) / "tampered.zip"
        with zipfile.ZipFile(pack) as zin, \
                zipfile.ZipFile(tampered, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.endswith("red_chair.obj"):
                    data = b"evil chair mesh!"
                zout.writestr(item.filename, data)
            zout.writestr("assets/sneaky.obj", b"sneaky")
        report = A.verify_pack(tampered)
        assert not report["ok"]
        assert any("sha256" in e or "size" in e for e in report["errors"])
        assert report["extra"] == ["assets/sneaky.obj"]
        expect_error(lambda: A.unpack_pack(tampered, Path(d) / "out"),
                     "verification")
        # zip-slip entry is refused even with verify=False
        slip = Path(d) / "slip.zip"
        manifest = lib.manifest(type="model")
        with zipfile.ZipFile(slip, "w") as zf:
            zf.writestr(A.PACK_MANIFEST_NAME, json.dumps(manifest))
            zf.writestr("../escape.obj", b"escape")
        expect_error(lambda: A.unpack_pack(slip, Path(d) / "out2",
                                           verify=False), "unsafe")
        assert not (Path(d) / "escape.obj").exists()
        # not a pack at all
        plain = Path(d) / "plain.zip"
        with zipfile.ZipFile(plain, "w") as zf:
            zf.writestr("hello.txt", "hi")
        expect_error(lambda: A.inspect_pack(plain), "not an Ashen pack")
        expect_error(lambda: A.verify_pack(Path(d) / "ghost.zip"), "no pack")


def test_relink_manual_and_auto_unambiguous():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "assets")
        lib = A.catalog(root, hash_files=True)
        chair_id = lib.get("red_chair").id
        backup = Path(d) / "backup" / "deep"
        backup.mkdir(parents=True)
        shutil.move(str(root / "furniture" / "red_chair.obj"),
                    str(backup / "red_chair.obj"))
        shutil.move(str(root / "audio" / "rain_loop.wav"),
                    str(backup / "rain_loop.wav"))
        assert {a.name for a in lib.missing()} == {"red_chair", "rain_loop"}
        # dry run reports but changes nothing
        dry = lib.auto_relink([Path(d) / "backup"], dry_run=True)
        assert len(dry["relinked"]) == 2 and len(lib.missing()) == 2
        report = lib.auto_relink(Path(d) / "backup")
        assert len(report["relinked"]) == 2, report
        assert report["still_missing"] == [] and report["ambiguous"] == []
        assert lib.check()["healthy"]
        chair = lib.get(chair_id)                        # id + tags kept
        assert "hero" in chair.tags and Path(chair.path).is_absolute()
        # manual relink: wrong extension refused unless forced
        table = lib.get("blue_table")
        moved_table = Path(d) / "table_v2.obj"
        shutil.move(str(root / "furniture" / "blue_table.glb"), str(moved_table))
        expect_error(lambda: lib.relink(table, moved_table), "extension")
        lib.relink(table, moved_table, force=True)
        assert lib.get("blue_table").exists(lib.root)
        expect_error(lambda: lib.relink(table, Path(d) / "ghost.obj"),
                     "no file")


def test_relink_ambiguous_never_guessed_and_fix_missing_saves():
    with tempfile.TemporaryDirectory() as d:
        root = make_library(Path(d) / "assets")
        lib = A.catalog(root)                            # no hashes taken
        lib.save()
        # two identical name+size candidates in different folders
        for sub in ("one", "two"):
            folder = Path(d) / "search" / sub
            folder.mkdir(parents=True)
            (folder / "rain_loop.wav").write_bytes(b"RIFF rain")
        (root / "audio" / "rain_loop.wav").unlink()
        (root / "textures" / "sky.hdr").unlink()         # nowhere to be found
        report = A.fix_missing(root, search_in=[Path(d) / "search"])
        assert report["relinked"] == [], report
        assert len(report["ambiguous"]) == 1
        assert len(report["ambiguous"][0]["candidates"]) == 2
        assert report["still_missing"] == [lib.get("sky").id]
        # hash disambiguates: catalog with hashes, one true copy, one decoy
        root2 = make_library(Path(d) / "assets2")
        lib2 = A.catalog(root2, hash_files=True)
        lib2.save()
        true_dir, decoy_dir = Path(d) / "true", Path(d) / "decoy"
        true_dir.mkdir(); decoy_dir.mkdir()
        shutil.copy(root2 / "audio" / "rain_loop.wav", true_dir / "rain_loop.wav")
        (decoy_dir / "rain_loop.wav").write_bytes(b"RIFF fake")  # same size!
        (root2 / "audio" / "rain_loop.wav").unlink()
        report2 = A.fix_missing(root2 / A.CATALOG_FILENAME,
                                search_in=[true_dir, decoy_dir])
        assert len(report2["relinked"]) == 1, report2
        assert report2["relinked"][0]["how"] == "sha256"
        assert report2["saved"]                          # catalog written back
        reloaded = A.AssetLibrary.load(root2 / A.CATALOG_FILENAME)
        assert reloaded.get("rain_loop").exists(reloaded.root)
        expect_error(lambda: lib2.auto_relink([Path(d) / "nowhere"]),
                     "does not exist") if lib2.missing() else None


def test_relink_references_bare_paths():
    with tempfile.TemporaryDirectory() as d:
        textures = Path(d) / "textures"
        textures.mkdir()
        (textures / "wood.png").write_bytes(b"wood")
        (textures / "stone.png").write_bytes(b"stone")
        dupe = Path(d) / "dupe"
        dupe.mkdir()
        (dupe / "stone.png").write_bytes(b"other stone")
        present = textures / "wood.png"
        refs = [str(present), "old/project/wood.png", "old/stone.png",
                "old/ghost.png"]
        result = A.relink_references(refs, [textures, dupe])
        assert result["mapping"][str(present)] == str(present)
        # wood.png exists once as a *missing-ref candidate*? present file is
        # in the search tree, unique name -> fixed to it
        assert result["mapping"]["old/project/wood.png"] == str(present)
        assert result["mapping"]["old/stone.png"] is None   # ambiguous
        assert len(result["ambiguous"]["old/stone.png"]) == 2
        assert result["still_missing"] == ["old/ghost.png",
                                           "old/stone.png"] or \
            set(result["still_missing"]) == {"old/ghost.png", "old/stone.png"}


def test_easy_api_surface_and_errors():
    assert A.detect_type("hero.GLB") == "model"
    assert A.detect_type("sky.hdr") == "environment"
    assert A.detect_type("readme.md") == "other"
    assert "model" in A.asset_types() and "obj" in A.asset_types()["model"]
    assert "fix_missing" in A.cheat_sheet()
    assert A.describe()["catalog_file"] == A.CATALOG_FILENAME
    with tempfile.TemporaryDirectory() as d:
        expect_error(lambda: A.catalog(Path(d) / "ghost"), "does not exist")
        expect_error(lambda: A.open_library(Path(d) / "ghost"), "no library")
        empty = Path(d) / "empty"
        empty.mkdir()
        lib = A.open_library(empty)
        assert len(lib) == 0 and lib.search("anything") == []
        expect_error(lambda: lib.make_pack(Path(d) / "x.zip"), "nothing")
        # bad sidecar is a warning, not a crash
        (empty / "thing.obj").write_text("mesh")
        (empty / "thing.obj.json").write_text("{broken")
        lib2 = A.catalog(empty)
        assert len(lib2) == 1 and lib2.warnings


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
