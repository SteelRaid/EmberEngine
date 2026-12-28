"""Wave22 breadth12 easy API probes: assets catalog / packs / relink.

12 frozen rows, all API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL
area 19 (Assets & Library) at breadth 457; none flipped in wave20
breadth1/2 (+24 = 481) or wave21 breadth1-8 (+96 = 577 candidate),
and no wave22 breadth file on disk claimed them when this slot was
frozen. Asset catalog scan closes 2/6 -> 6/6, Asset packs closes
0/6 -> 6/6, Relink / fix missing advances 1/6 -> 3/6.

One call per row, plain dicts out (JSON-serialisable)::

    from ashen_easy.wave22_breadth12 import run_all, ROWS
    report = run_all()          # 12 rows, metrics measured live
    assert report["checks_all_true"]

Every probe builds a fresh synthetic library in a temp folder and
runs the real assets.py API, raising on a mismatch instead of
returning a flattering dict. Existing API only; no shared file
edited. CHECKLIST-FINAL NOT edited. Local only.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

try:  # package import (contrib/ on sys.path)
    from . import assets as _A
except ImportError:  # standalone module beside assets.py
    import assets as _A  # type: ignore

__all__ = ["ROWS", "run_all", "search_ranking_typos",
           "get_add_remove_merge", "save_load_refresh",
           "check_missing_duplicates", "pack_manifest_verify",
           "unpack_import", "tamper_zip_slip_refused",
           "pack_author_name", "inspect_pack_probe",
           "verify_manifest_probe", "relink_manual_auto",
           "ambiguous_never_guessed"]

# (parent, sub-feature, parent tally if flipped, api, named test)
ROWS = [
    ("Asset catalog scan", "search ranking typos", "2/6 -> 3/6",
     "AssetLibrary.search", "test_wave22_search_ranking_typos"),
    ("Asset catalog scan", "get add remove merge", "3/6 -> 4/6",
     "AssetLibrary.get/add_file/remove/merge",
     "test_wave22_get_add_remove_merge"),
    ("Asset catalog scan", "save load refresh", "4/6 -> 5/6",
     "AssetLibrary.save/open_library/refresh",
     "test_wave22_save_load_refresh"),
    ("Asset catalog scan", "check missing duplicates", "5/6 -> 6/6 DONE",
     "AssetLibrary.check/duplicates",
     "test_wave22_check_missing_duplicates"),
    ("Asset packs", "pack manifest verify", "0/6 -> 1/6",
     "make_pack/verify_pack", "test_wave22_pack_manifest_verify"),
    ("Asset packs", "unpack import", "1/6 -> 2/6",
     "unpack_pack/import_pack", "test_wave22_unpack_import"),
    ("Asset packs", "tamper zip slip refused", "2/6 -> 3/6",
     "verify_pack/unpack_pack", "test_wave22_tamper_zip_slip_refused"),
    ("Asset packs", "pack author name", "3/6 -> 4/6",
     "AssetLibrary.manifest", "test_wave22_pack_author_name"),
    ("Asset packs", "inspect pack", "4/6 -> 5/6",
     "inspect_pack", "test_wave22_inspect_pack"),
    ("Asset packs", "verify manifest", "5/6 -> 6/6 DONE",
     "verify_manifest", "test_wave22_verify_manifest"),
    ("Relink / fix missing", "relink manual auto", "1/6 -> 2/6",
     "AssetLibrary.relink/auto_relink",
     "test_wave22_relink_manual_auto"),
    ("Relink / fix missing", "ambiguous never guessed", "2/6 -> 3/6",
     "AssetLibrary.auto_relink/fix_missing",
     "test_wave22_ambiguous_never_guessed"),
]


def _library(root: Path) -> Path:
    """Fresh synthetic tree: 6 assets, preview + sidecar, junk ignored."""
    (root / "props").mkdir(parents=True)
    (root / "textures").mkdir()
    (root / "audio").mkdir()
    (root / "props" / "brass_lamp.obj").write_text("lamp mesh v9")
    (root / "props" / "brass_lamp.png").write_bytes(b"\x89PNG lamp preview")
    (root / "props" / "brass_lamp.obj.json").write_text(json.dumps(
        {"tags": ["hero", "warm"], "description": "warm desk light",
         "author": "Wave22", "license": "CC0"}))
    (root / "props" / "steel_lamp.glb").write_bytes(b"glTF steel lamp")
    (root / "props" / "steel_lamp.glb.json").write_text(json.dumps(
        {"tags": ["brass"], "description": "steel, brass-tagged"}))
    (root / "props" / "oak_desk.glb").write_bytes(b"glTF oak desk bytes")
    (root / "textures" / "marble_diffuse.png").write_bytes(b"\x89PNG marble")
    (root / "textures" / "dawn.hdr").write_bytes(b"#?RADIANCE dawn")
    (root / "audio" / "bell.wav").write_bytes(b"RIFF bell")
    (root / "notes.txt").write_text("not an asset")
    return root


def _names(assets) -> list:
    return [a.name for a in assets]


def _expect_error(fn, needle: str) -> str:
    try:
        fn()
    except _A.AssetError as e:
        assert needle.lower() in str(e).lower(), (needle, str(e))
        msg = str(e)
        # strip temp-dir prefixes so metrics/panels stay portable
        msg = re.sub(r"/[^\s)'\"]+/([^/\s)'\"]+)", r"\1", msg)
        return msg[:140]
    raise AssertionError(f"expected AssetError containing {needle!r}")


def search_ranking_typos(base: Path) -> dict:
    lib = _A.catalog(_library(base / "assets"))
    assert len(lib) == 6, _names(lib)
    exact = _names(lib.search("brass lamp"))
    typo = _names(lib.search("bras lammp"))
    ranked = _names(lib.search("brass"))
    by_tag = _names(lib.search("", tags=["hero", "warm"]))
    models = sorted(_names(lib.search("", type="model")))
    limited = _names(lib.search("", limit=2))
    # name match outranks steel_lamp (brass only as a tag there)
    assert exact[0] == "brass_lamp" and exact[1] == "steel_lamp", exact
    assert typo[0] == "brass_lamp", typo         # typo-tolerant, still first
    assert ranked[0] == "brass_lamp" and "steel_lamp" in ranked, ranked
    assert _names(lib.search("warm desk")) == ["brass_lamp"]  # description
    assert by_tag == ["brass_lamp"], by_tag
    assert models == ["brass_lamp", "oak_desk", "steel_lamp"], models
    assert len(limited) == 2
    assert lib.search("purple elephant") == []   # every word must match
    err = _expect_error(lambda: lib.search("", type="banana"),
                        "unknown asset type")
    return {"assets": 6, "exact": exact, "typo_query": "bras lammp",
            "typo": typo, "ranked_brass": ranked, "by_tag": by_tag,
            "models": models, "limit2": limited,
            "bad_type_error": err}


def get_add_remove_merge(base: Path) -> dict:
    root = _library(base / "assets")
    lib = _A.catalog(root)
    lamp = lib.get("props/brass_lamp.obj")       # by path
    assert lib.get(lamp.id) is lamp              # by id
    assert lib.get("brass_lamp.obj") is lamp     # by filename
    assert lamp in lib and "nope" not in lib
    suggest = _expect_error(lambda: lib.get("brass_lammp"), "did you mean")
    loose = base / "loose.stl"
    loose.write_text("loose mesh 22")
    added = lib.add_file(loose, tags=["loose"])
    assert added.type == "model" and len(lib) == 7
    dup = _expect_error(lambda: lib.add_file(loose), "already cataloged")
    removed = lib.remove(added.id)
    assert removed.name == "loose" and len(lib) == 6
    other = _A.catalog(root)
    result = lib.merge(other)
    assert result["added"] == [] and len(result["skipped"]) == 6, result
    return {"get_by": ["path", "id", "filename"], "suggest_error": suggest,
            "added": added.name, "count_after_add": 7,
            "duplicate_refused": dup, "removed": removed.name,
            "merge_added": result["added"],
            "merge_skipped": len(result["skipped"])}


def save_load_refresh(base: Path) -> dict:
    root = _library(base / "assets")
    lib = _A.catalog(root)
    lib.add_tags("brass_lamp", ["keep22"])
    saved = lib.save()
    data = json.loads(saved.read_text())
    assert saved.name == _A.CATALOG_FILENAME and saved.is_file()
    assert data["format"] == "ashen-catalog" and len(data["assets"]) == 6
    moved = base / "moved_assets"                # whole folder moves
    shutil.move(str(root), str(moved))
    lib2 = _A.open_library(moved)
    assert lib2.check()["healthy"], lib2.check()
    assert "keep22" in lib2.get("brass_lamp").tags
    (moved / "props" / "copper_vase.obj").write_text("vase")
    (moved / "audio" / "bell.wav").unlink()
    (moved / "props" / "oak_desk.glb").write_bytes(b"changed desk, longer!")
    report = lib2.refresh()
    assert len(report["added"]) == 1 and len(report["removed"]) == 1
    assert len(report["changed"]) == 1, report
    assert "keep22" in lib2.get("brass_lamp").tags
    return {"catalog_file": saved.name, "saved_assets": 6,
            "healthy_after_move": True, "tag_preserved": "keep22",
            "refresh_added": len(report["added"]),
            "refresh_removed": len(report["removed"]),
            "refresh_changed": len(report["changed"])}


def check_missing_duplicates(base: Path) -> dict:
    root = _library(base / "assets")
    (root / "textures" / "marble_copy.png").write_bytes(b"\x89PNG marble")
    lib = _A.catalog(root)
    assert lib.check(deep=True)["healthy"]
    assert all(a.sha256 for a in lib)            # deep filled hashes
    dupes = lib.duplicates()
    assert len(dupes) == 1, dupes
    dupe_names = sorted(_names(dupes[0]))
    assert dupe_names == ["marble_copy", "marble_diffuse"], dupe_names
    (root / "props" / "oak_desk.glb").write_bytes(b"tampered desk!!")
    (root / "audio" / "bell.wav").unlink()
    report = lib.check(deep=True)
    assert report["missing"] == [lib.get("bell").id], report
    assert report["changed"] == [lib.get("oak_desk").id], report
    assert not report["healthy"]
    assert _names(lib.missing()) == ["bell"]
    return {"healthy_before": True, "hashes_filled": len(lib),
            "duplicate_group": dupe_names, "missing": ["bell"],
            "changed": ["oak_desk"], "healthy_after": False}


def _pack(base: Path):
    root = _library(base / "assets")
    lib = _A.catalog(root)
    pack = base / "kit.ashenpack"
    result = _A.make_pack(lib, pack, name="Wave22 Kit", version="3.2",
                          author="Wave22", license="CC0", type="model")
    return root, lib, pack, result


def pack_manifest_verify(base: Path) -> dict:
    root, lib, pack, result = _pack(base)
    assert result["asset_count"] == 3 and pack.is_file()
    report = _A.verify_pack(pack)
    assert report["ok"] and report["errors"] == [] and report["extra"] == []
    entry = next(a for a in result["manifest"]["assets"]
                 if a["name"] == "brass_lamp")
    assert entry["path"] == "assets/props/brass_lamp.obj", entry
    assert entry["sha256"] == _A.hash_file(root / "props/brass_lamp.obj")
    assert "hero" in entry["tags"]
    return {"pack": pack.name, "asset_count": 3, "verify_ok": True,
            "errors": [], "extra": [], "entry_path": entry["path"],
            "sha256_prefix": entry["sha256"][:16],
            "total_size": result["total_size"]}


def unpack_import(base: Path) -> dict:
    root, lib, pack, result = _pack(base)
    dest = base / "unpacked"
    out = _A.unpack_pack(pack, dest)
    assert (dest / "assets/props/brass_lamp.obj").read_text() == "lamp mesh v9"
    lib2 = _A.open_library(dest, refresh=False)
    assert len(lib2) == 3 and "hero" in lib2.get("brass_lamp").tags
    assert lib2.check()["healthy"]
    again = _A.unpack_pack(pack, dest)           # identical: skipped
    assert again["written"] == [] and len(again["skipped"]) >= 3
    lib3 = _A.import_pack(pack, base / "imported")
    assert _names(lib3.search("lamp"))[0] == "brass_lamp"
    return {"written": len(out["written"]), "unpacked_assets": 3,
            "tags_survived": "hero", "healthy": True,
            "second_unpack_written": again["written"],
            "second_unpack_skipped": len(again["skipped"]),
            "import_search_lamp": _names(lib3.search("lamp"))}


def tamper_zip_slip_refused(base: Path) -> dict:
    root, lib, pack, result = _pack(base)
    tampered = base / "tampered.zip"
    with zipfile.ZipFile(pack) as zin, \
            zipfile.ZipFile(tampered, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith("brass_lamp.obj"):
                data = b"evil lamp mesh!!"
            zout.writestr(item.filename, data)
        zout.writestr("assets/sneaky.obj", b"sneaky")
    report = _A.verify_pack(tampered)
    assert not report["ok"]
    assert any("sha256" in e or "size" in e for e in report["errors"])
    assert report["extra"] == ["assets/sneaky.obj"], report
    refused = _expect_error(
        lambda: _A.unpack_pack(tampered, base / "out"), "verification")
    slip = base / "slip.zip"
    manifest = lib.manifest(type="model")
    with zipfile.ZipFile(slip, "w") as zf:
        zf.writestr(_A.PACK_MANIFEST_NAME, json.dumps(manifest))
        zf.writestr("../escape.obj", b"escape")
    slip_err = _expect_error(
        lambda: _A.unpack_pack(slip, base / "out2", verify=False), "unsafe")
    assert not (base / "escape.obj").exists()
    return {"tamper_ok": False, "tamper_errors": report["errors"],
            "extra": report["extra"], "unpack_refused": refused,
            "zip_slip_refused": slip_err, "escape_written": False}


def pack_author_name(base: Path) -> dict:
    root, lib, pack, result = _pack(base)
    info = _A.inspect_pack(pack)
    assert info["name"] == "Wave22 Kit" and info["author"] == "Wave22"
    assert info["pack_version"] == "3.2" and info["license"] == "CC0"
    manifest = lib.manifest(name="Solo", author="Ada", version="0.1",
                            license="MIT", type="model")
    assert manifest["name"] == "Solo" and manifest["author"] == "Ada"
    entry = next(a for a in manifest["assets"] if a["name"] == "brass_lamp")
    assert entry["author"] == "Wave22" and entry["license"] == "CC0"
    return {"pack_name": info["name"], "author": info["author"],
            "pack_version": info["pack_version"], "license": info["license"],
            "manifest_name": manifest["name"],
            "manifest_author": manifest["author"],
            "asset_author": entry["author"]}


def inspect_pack_probe(base: Path) -> dict:
    root, lib, pack, result = _pack(base)
    before = sorted(p.name for p in base.iterdir())
    info = _A.inspect_pack(pack)
    after = sorted(p.name for p in base.iterdir())
    assert before == after                       # nothing extracted
    assert info["asset_count"] == 3
    assert info["total_size"] == result["total_size"]
    names = sorted(a["name"] for a in info["assets"])
    assert names == ["brass_lamp", "oak_desk", "steel_lamp"], names
    plain = base / "plain.zip"
    with zipfile.ZipFile(plain, "w") as zf:
        zf.writestr("hello.txt", "hi")
    err = _expect_error(lambda: _A.inspect_pack(plain), "not an Ashen pack")
    return {"name": info["name"], "asset_count": 3, "assets": names,
            "total_size": info["total_size"], "extracted_nothing": True,
            "plain_zip_error": err}


def verify_manifest_probe(base: Path) -> dict:
    root = _library(base / "assets")
    lib = _A.catalog(root)
    manifest_path = base / "kit.json"
    _A.make_pack(lib, manifest_path, name="Wave22 Kit", type="model")
    ok = _A.verify_manifest(manifest_path, root)
    assert ok["ok"] and len(ok["present"]) == 3, ok
    as_dict = _A.verify_manifest(
        json.loads(manifest_path.read_text()), root)
    assert as_dict["ok"]
    (root / "props" / "brass_lamp.obj").write_text("edited lamp!")
    bad = _A.verify_manifest(manifest_path, root)
    assert not bad["ok"] and bad["errors"], bad
    (root / "props" / "oak_desk.glb").unlink()
    missing = _A.verify_manifest(manifest_path, root)
    assert any("missing" in e for e in missing["errors"]), missing
    return {"ok_before": True, "present": sorted(ok["present"]),
            "dict_form_ok": True, "changed_errors": bad["errors"],
            "missing_errors": [e for e in missing["errors"]
                               if "missing" in e]}


def relink_manual_auto(base: Path) -> dict:
    root = _library(base / "assets")
    lib = _A.catalog(root, hash_files=True)
    lamp_id = lib.get("brass_lamp").id
    backup = base / "backup" / "deep"
    backup.mkdir(parents=True)
    shutil.move(str(root / "props" / "brass_lamp.obj"),
                str(backup / "brass_lamp.obj"))
    shutil.move(str(root / "audio" / "bell.wav"), str(backup / "bell.wav"))
    assert sorted(_names(lib.missing())) == ["bell", "brass_lamp"]
    dry = lib.auto_relink([base / "backup"], dry_run=True)
    assert len(dry["relinked"]) == 2 and len(lib.missing()) == 2
    report = lib.auto_relink(base / "backup")
    assert len(report["relinked"]) == 2, report
    assert report["still_missing"] == [] and report["ambiguous"] == []
    assert lib.check()["healthy"]
    lamp = lib.get(lamp_id)                      # id + tags kept
    assert "hero" in lamp.tags
    desk = lib.get("oak_desk")
    moved = base / "desk_v2.obj"
    shutil.move(str(root / "props" / "oak_desk.glb"), str(moved))
    err = _expect_error(lambda: lib.relink(desk, moved), "extension")
    lib.relink(desk, moved, force=True)
    assert lib.get("oak_desk").exists(lib.root)
    return {"missing_before": ["bell", "brass_lamp"],
            "dry_run_relinked": 2, "dry_run_changed_nothing": True,
            "auto_relinked": 2, "still_missing": [],
            "id_and_tags_kept": True, "manual_extension_refused": err,
            "manual_forced_ok": True}


def ambiguous_never_guessed(base: Path) -> dict:
    root = _library(base / "assets")
    lib = _A.catalog(root)                       # no hashes taken
    lib.save()
    for sub in ("one", "two"):
        folder = base / "search" / sub
        folder.mkdir(parents=True)
        (folder / "bell.wav").write_bytes(b"RIFF bell")
    (root / "audio" / "bell.wav").unlink()
    (root / "textures" / "dawn.hdr").unlink()    # nowhere to be found
    report = _A.fix_missing(root, search_in=[base / "search"])
    assert report["relinked"] == [], report
    assert len(report["ambiguous"]) == 1
    candidates = report["ambiguous"][0]["candidates"]
    assert len(candidates) == 2, report
    assert report["still_missing"] == [lib.get("dawn").id], report
    # hash disambiguates: one true copy, one same-size decoy
    root2 = _library(base / "assets2")
    lib2 = _A.catalog(root2, hash_files=True)
    lib2.save()
    true_dir, decoy_dir = base / "true", base / "decoy"
    true_dir.mkdir(); decoy_dir.mkdir()
    shutil.copy(root2 / "audio" / "bell.wav", true_dir / "bell.wav")
    (decoy_dir / "bell.wav").write_bytes(b"RIFF fake")   # same size
    (root2 / "audio" / "bell.wav").unlink()
    report2 = _A.fix_missing(root2 / _A.CATALOG_FILENAME,
                             search_in=[true_dir, decoy_dir])
    assert len(report2["relinked"]) == 1, report2
    assert report2["relinked"][0]["how"] == "sha256"
    reloaded = _A.AssetLibrary.load(root2 / _A.CATALOG_FILENAME)
    assert reloaded.get("bell").exists(reloaded.root)
    return {"ambiguous_relinked": [], "ambiguous_candidates": 2,
            "still_missing": ["dawn"], "hash_relinked": 1,
            "hash_how": "sha256", "saved_and_reloaded_ok": True}


_PROBES = [search_ranking_typos, get_add_remove_merge, save_load_refresh,
           check_missing_duplicates, pack_manifest_verify, unpack_import,
           tamper_zip_slip_refused, pack_author_name, inspect_pack_probe,
           verify_manifest_probe, relink_manual_auto,
           ambiguous_never_guessed]


def run_all(workdir: Any = None) -> dict:
    """Run all 12 probes; raises on the first mismatch."""
    rows = []
    if workdir is None:
        ctx = tempfile.TemporaryDirectory(prefix="wave22_breadth12_")
        base = Path(ctx.name)
    else:
        ctx = None
        base = Path(workdir)
        base.mkdir(parents=True, exist_ok=True)
    try:
        for i, ((parent, sub, tally, api, test), probe) in enumerate(
                zip(ROWS, _PROBES)):
            slot = base / f"row{i + 1:02d}"
            slot.mkdir(parents=True, exist_ok=True)
            rows.append({"parent": parent, "sub_feature": sub,
                         "parent_tally_if_flipped": tally, "api": api,
                         "named_test": test, "metrics": probe(slot)})
    finally:
        if ctx is not None:
            ctx.cleanup()
    return {"rows": rows, "row_count": len(rows), "checks_all_true": True}
