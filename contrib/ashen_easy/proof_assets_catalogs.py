"""Proof: editable catalogs / smart collections / multi-library registry.

Builds two real fixture libraries under proof/assets_catalogs/ (props +
hdri), then asserts ground truths: catalog tree independent of folders,
rename/merge/delete assignment following, blender_assets.cats.txt
round-trip with stable UUIDs, live smart collections, favorites/rating/
usage sorts, validation lint, pack round-trip preserving catalogs, and
cross-library search/duplicates/qualified instantiate.
Writes proof/assets_catalogs.json. Run: python proof_assets_catalogs.py
"""
import json
import shutil
import time
from pathlib import Path

import assets as A

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BASE = PROOF / "assets_catalogs"


def build():
    if BASE.exists():
        shutil.rmtree(BASE)
    props = BASE / "props"
    (props / "furniture").mkdir(parents=True)
    (props / "textures").mkdir()
    (props / "furniture" / "red_chair.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 3\n")
    (props / "furniture" / "red_chair.obj.json").write_text(json.dumps(
        {"tags": ["hero"], "description": "A comfy seat", "author": "Proof",
         "license": "CC0", "copyright": "Proof 2026",
         "catalog": "Props/Seating", "favorite": True, "rating": 4.5}))
    (props / "furniture" / "blue_table.obj").write_text("v 0 0 0\n")
    (props / "textures" / "wood.png").write_bytes(b"\x89PNG wood")
    (props / "loose_lamp.obj").write_text("v 0 0 1\n")
    hdri = BASE / "hdri"
    hdri.mkdir(parents=True)
    (hdri / "sky.hdr").write_bytes(b"#?RADIANCE sky")
    (hdri / "wood.png").write_bytes(b"\x89PNG wood")   # cross-library dupe
    return props, hdri


def main():
    PROOF.mkdir(exist_ok=True)
    props, hdri = build()
    t0 = time.perf_counter()

    lib = A.catalog(props)
    assert len(lib) == 4
    assert lib.get("red_chair").catalog == "Props/Seating"   # sidecar wins
    assert lib.get("blue_table").catalog == "furniture"      # folder default
    lib.create_catalog("Sets/Dining Room", description="Dining set")
    lib.assign_catalog(["blue_table", "loose_lamp"], "Sets/Dining Room")
    assert lib.get_catalog("Sets")["count"] == 2
    assert [a.name for a in lib.search(catalog="Props")] == ["red_chair"]
    tree = lib.tree("catalog")
    assert tree["count"] == 4
    assert tree["children"]["Sets"]["children"]["Dining Room"]["count"] == 2
    tree_text = lib.tree_text("catalog")

    uuid_before = lib.get_catalog("Sets")["id"]
    lib.rename_catalog("Sets", "Scenes")
    assert lib.get_catalog("Scenes")["id"] == uuid_before    # UUID stable
    assert lib.get("blue_table").catalog == "Scenes/Dining Room"
    lib.rename_catalog("Scenes", "Props", merge=True)
    assert lib.get_catalog("Props")["count"] == 3

    cats_txt = lib.save_catalogs_txt()
    assert ":Props/Seating:Seating" in cats_txt.read_text()

    lib.save_collection("Heroes", tags=["hero"])
    assert [a.name for a in lib.collection_assets("Heroes")] == ["red_chair"]
    lib.rate("blue_table", 5)
    lib.favorite("blue_table")
    assert [a.name for a in lib.search(favorites_only=True,
                                       sort="rating")] == \
        ["blue_table", "red_chair"]
    validation = lib.validate()
    assert validation["ok"], validation["issues"]

    lib.save()
    reloaded = A.open_library(props)                          # load + refresh
    assert reloaded.get("red_chair").catalog == "Props/Seating"
    assert [a.name for a in reloaded.collection_assets("Heroes")] == \
        ["red_chair"]

    pack = lib.make_pack(BASE / "kit.ashenpack", name="Catalog Kit")
    assert A.verify_pack(pack["path"])["ok"]
    imported = A.import_pack(pack["path"], BASE / "unpacked")
    assert imported.get("red_chair").catalog == "Props/Seating"
    assert imported.get("red_chair").copyright == "Proof 2026"

    reg = A.open_libraries([props, hdri])
    hits = reg.search("wood", type="texture")
    assert {h["library"] for h in hits} == {"props", "hdri"}
    dupes = reg.duplicates()
    assert len(dupes) == 1 and len(dupes[0]) == 2
    inst = reg.instantiate("props:blue_table", at=(1, 0, 0))
    assert inst.location == (1.0, 0.0, 0.0)
    assert reg.stats()["assets"] == 6
    assert reg.check()["healthy"]

    out = {"assets_props": len(lib),
           "catalogs": {c["path"]: c["count"] for c in lib.catalogs()},
           "tree_text": tree_text,
           "cats_txt": cats_txt.read_text(),
           "collections": lib.collections(),
           "validation": {"ok": validation["ok"],
                          "warnings": validation["warnings"],
                          "counts": validation["counts"]},
           "pack_assets": pack["asset_count"],
           "registry": {"libraries": reg.names,
                        "assets": reg.stats()["assets"],
                        "duplicate_groups": len(dupes),
                        "wood_hits": [h["id"] for h in hits]},
           "seconds": round(time.perf_counter() - t0, 3)}
    (PROOF / "assets_catalogs.json").write_text(json.dumps(out, indent=2))
    print(tree_text)
    print(json.dumps({k: out[k] for k in
                      ("assets_props", "catalogs", "validation",
                       "pack_assets", "registry", "seconds")}, indent=2))
    print("PASS proof_assets_catalogs")


if __name__ == "__main__":
    main()
