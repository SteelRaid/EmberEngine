"""Wave26 AREA19: exact 5 remaining breadth rows + A19-3 proof record.

Rows (REMAINING-164.md, Area 19 Asset API ease 1/6 -> 6/6 candidate):
  easy api surface errors / asset_types list / describe cheat_sheet /
  open_library / tags annotate
Plus A19-3 candidate record checks (real CC0 catalog at library scale,
proof/wave26_a19_proof.json; no network in tests).

Run: python3 -m pytest contrib/ashen_easy/tests/test_wave26_assets.py -q
 or: python3 contrib/ashen_easy/tests/test_wave26_assets.py
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("ashen_assets26",
                                               HERE / "assets.py")
A = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = A
_spec.loader.exec_module(A)
PROOF = HERE / "proof"


def expect_error(fn, needle=""):
    try:
        fn()
    except A.AssetError as e:
        assert needle.lower() in str(e).lower(), (needle, str(e))
        return str(e)
    raise AssertionError("expected AssetError")


def make_lib(root):
    root = Path(root)
    (root / "props").mkdir(parents=True)
    (root / "props" / "red_chair.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 3\n")
    (root / "props" / "red_chair.obj.json").write_text(json.dumps(
        {"tags": ["seating"], "description": "A red chair",
         "author": "Tester", "license": "CC0 1.0",
         "catalog": "Props/Seating"}))
    (root / "sky.hdr").write_bytes(b"#?RADIANCE\n")
    return A.catalog(root)


# --- row: easy api surface errors --------------------------------------
def test_easy_api_surface_errors():
    with tempfile.TemporaryDirectory() as d:
        lib = make_lib(Path(d) / "lib")
        msgs = [
            expect_error(lambda: A.catalog(Path(d) / "ghost"),
                         "does not exist"),
            expect_error(lambda: A.open_library(Path(d) / "ghost"),
                         "no library"),
            expect_error(lambda: lib.get("no_such_thing"), "no asset"),
            expect_error(lambda: lib.search("chair", type="modle"),
                         "unknown asset type"),
            expect_error(lambda: lib.search("chair", sort="magic"),
                         "unknown sort"),
            expect_error(lambda: lib.rate("red_chair", 9), "0..5"),
            expect_error(lambda: lib.create_catalog(""), "must not be empty"),
            expect_error(lambda: lib.create_catalog("Props/../x"),
                         "not allowed"),
            expect_error(lambda: A.inspect_asset(Path(d) / "ghost.glb"),
                         "no such asset"),
            expect_error(lambda: lib.relink("red_chair", Path(d) / "no.obj"),
                         "cannot relink"),
            expect_error(lambda: A.find_assets(Path(d) / "ghost", "chair"),
                         "no library"),
        ]
        # every error carries a fix/hint, not a bare code
        assert all(len(m) > 25 for m in msgs), msgs
        assert "did you mean" in msgs[3].lower()  # typo suggestion
        # happy paths of the same surface do not raise
        assert A.find_assets(lib, "chair")[0].name == "red_chair"
        assert A.catalog_tree(lib)["count"] == 2


# --- row: asset_types list ----------------------------------------------
def test_asset_types_list():
    types = A.asset_types()
    assert set(types) == set(A.ASSET_TYPES)
    for name in ("model", "texture", "environment", "audio", "video",
                 "material", "scene", "animation", "volume", "font",
                 "script", "lut", "cad", "pointcloud", "other"):
        assert name in types, name
    assert "glb" in types["model"] and "obj" in types["model"]
    assert "png" in types["texture"] and "hdr" in types["environment"]
    # each extension in exactly one type (first-match rule is unambiguous)
    seen = [e for exts in types.values() for e in exts]
    assert len(seen) == len(set(seen)) >= 100
    # aliases resolve to real types; detect_type agrees with the list
    for alias, real in A.TYPE_ALIASES.items():
        assert real in types, (alias, real)
    for t, exts in types.items():
        for e in exts:
            assert A.detect_type(f"x.{e}") == t, (e, t)
    assert A.detect_type("x.unknownext") == "other"
    # returned lists are copies, mutating them cannot corrupt the table
    types["model"].append("zzz")
    assert "zzz" not in A.asset_types()["model"]


# --- row: describe cheat_sheet ------------------------------------------
def test_describe_cheat_sheet():
    d = A.describe()
    assert d["types"] == A.asset_types()
    assert d["catalog_file"] == A.CATALOG_FILENAME
    assert d["pack_manifest"] == A.PACK_MANIFEST_NAME
    # every named function/method really exists (no stale surface)
    for fn in d["functions"]:
        assert callable(getattr(A, fn)), fn
    for m in d["library_methods"]:
        assert callable(getattr(A.AssetLibrary, m)), m
    assert len(d["functions"]) == len(set(d["functions"]))
    assert len(d["library_methods"]) == len(set(d["library_methods"]))
    for fn in ("catalog", "open_library", "find_assets", "make_pack",
               "asset_types", "cheat_sheet", "describe", "inspect_asset"):
        assert fn in d["functions"], fn
    sheet = A.cheat_sheet()
    assert isinstance(sheet, str) and len(sheet) > 1000
    for needle in ("catalog(", "open_library(", "lib.search(",
                   "lib.add_tags(", "annotate()", "make_pack(",
                   "fix_missing(", "lib.validate()", "asset_types()",
                   "describe()", "cheat_sheet()", "open_libraries("):
        assert needle in sheet, needle
    for t in A.ASSET_TYPES:
        assert t in sheet, t


# --- row: open_library ----------------------------------------------------
def test_open_library():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "lib"
        lib = make_lib(root)
        assert len(lib) == 2
        lib.add_tags("red_chair", ["hero"])
        lib.save()
        assert (root / A.CATALOG_FILENAME).is_file()
        # folder with saved catalog: loads it, tags survive, refresh sees
        # a file added after the save
        (root / "props" / "blue_table.obj").write_text("v 0 0 0\n")
        lib2 = A.open_library(root)
        assert len(lib2) == 3
        assert "hero" in lib2.get("red_chair").tags
        # catalog file directly, and refresh=False keeps saved state
        lib3 = A.open_library(root / A.CATALOG_FILENAME, refresh=False)
        assert len(lib3) == 2
        # folder without a catalog: scans fresh
        fresh = Path(d) / "fresh"
        fresh.mkdir()
        (fresh / "lamp.obj").write_text("v 0 0 0\n")
        assert [a.name for a in A.open_library(fresh).assets] == ["lamp"]
        # empty folder is a valid empty library; ghost is a clear error
        empty = Path(d) / "empty"
        empty.mkdir()
        assert len(A.open_library(empty)) == 0
        expect_error(lambda: A.open_library(Path(d) / "ghost"),
                     "no library")
        # relink: a texture's self-preview follows the moved file
        (fresh / "wood_diff.jpg").write_bytes(b"\xff\xd8wood")
        lib4 = A.open_library(fresh)
        tex = lib4.get("wood_diff")
        assert tex.preview == tex.path
        moved = Path(d) / "moved"
        moved.mkdir()
        (fresh / "wood_diff.jpg").rename(moved / "wood_diff.jpg")
        rep = lib4.auto_relink([moved])
        assert len(rep["relinked"]) == 1
        assert tex.preview == tex.path and tex.exists(lib4.root)


# --- row: tags annotate ---------------------------------------------------
def test_tags_annotate():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "lib"
        lib = make_lib(root)
        chair = lib.get("red_chair")
        assert "seating" in chair.tags and chair.author == "Tester"
        lib.add_tags(chair, "Hero, comfy hero")     # string form, dedupe
        assert chair.tags.count("hero") == 1 and "comfy" in chair.tags
        lib.add_tags("red_chair", ["Interior Prop"])  # normalised
        assert "interior-prop" in chair.tags
        lib.remove_tags(chair, ["comfy", "not-there"])
        assert "comfy" not in chair.tags and "hero" in chair.tags
        assert lib.search(tags=["hero", "seating"])[0].id == chair.id
        assert lib.tags()["hero"] == 1
        lib.annotate(chair, name="Hero Chair",
                     description="Catalog hero seat",
                     author="Wave26", license="CC0 1.0",
                     copyright="Wave26 2026")
        assert chair.name == "Hero Chair" and chair.author == "Wave26"
        assert chair.license == "CC0 1.0"
        # annotate/tags persist through save + open_library
        lib.save()
        again = A.open_library(root, refresh=False).get(chair.id)
        assert again.name == "Hero Chair" and "hero" in again.tags
        assert again.description == "Catalog hero seat"
        # bulk annotate/tag path agrees
        lib.bulk_edit(query="chair", add_tags=["bulk"],
                      author="Bulk Author")
        assert "bulk" in chair.tags and chair.author == "Bulk Author"


# --- A19-3 proof record (real CC0, library scale, validate 0) ------------
def test_wave26_a19_proof_record():
    p = PROOF / "wave26_a19_proof.json"
    assert p.is_file(), "run proof_wave26_a19_catalog.py first"
    d = json.loads(p.read_text())
    assert d["checks"] and all(d["checks"].values()), d["checks"]
    cat = d["catalog"]
    assert cat["upstream_assets"] >= 180
    assert cat["assets"] >= 500
    assert cat["total_bytes"] >= 120_000_000
    assert cat["validate"] == {"ok": True, "errors": 0, "warnings": 0}
    assert cat["by_type"]["model"]["count"] >= 60
    assert cat["by_type"]["texture"]["count"] >= 200
    assert cat["by_type"]["environment"]["count"] >= 40
    # named licences: every upstream asset named with author + CC0
    ups = d["upstream"]
    assert len(ups) == cat["upstream_assets"]
    for u in ups:
        assert u["slug"] and u["name"] and u["authors"], u
        assert u["licence"] == "CC0 1.0", u
        assert u["source_url"].startswith("https://polyhaven.com/a/"), u
        assert u["files"] and all(
            len(f["md5"]) == 32 and len(f["sha256"]) == 64
            and f["bytes"] > 0 and f["url"].startswith(
                "https://dl.polyhaven.org/") for f in u["files"]), u
    assert d["pack"]["verify_ok"] and d["pack"]["unpacked_assets"] == \
        cat["assets"]
    assert d["pack"]["unpacked_validate_warnings"] == 0
    assert d["relink"]["relinked"] >= 5
    assert d["hero"]["size"] == [1280, 720]
    assert d["ablation_assets_off_640"]["changed_frac_gt8"] > 0.05
    assert d["candidate_rows"] == [
        ["Asset API ease", "easy api surface errors"],
        ["Asset API ease", "asset_types list"],
        ["Asset API ease", "describe cheat_sheet"],
        ["Asset API ease", "open_library"],
        ["Asset API ease", "tags annotate"]]
    assert d["candidate_advanced"] == ["A19-3"]
    lic = (PROOF / "wave26_a19_LICENSE.md").read_text()
    assert "CC0 1.0" in lic and "polyhaven.com/license" in lic
    for slug in ("brass_pot_01", "marble_01", "autumn_field"):
        assert slug in lic
    from PIL import Image
    with Image.open(PROOF / "wave26_a19_hero_720p.png") as im:
        assert im.size == (1280, 720)


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn) and \
                name != "test_wave26_a19_proof_record":
            fn()
            print("ok", name)
    print("unit rows ok (proof-record test needs the proof JSON)")
