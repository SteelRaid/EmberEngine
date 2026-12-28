"""Ember proof: contact sheet of new procedurals + PBR set + node graphs.

Writes proof/ember_materials_textures.png and .json next to this file.
Run: python contrib/ashen_easy/proof_ember_materials_textures.py
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import materials as m
import textures as t

HERE = pathlib.Path(__file__).resolve().parent
CTX = {"uv": (0.3, 0.7), "point": (0.3, 0.7, 0.0)}


def main():
    tiles = [t.procedural(name, size=64) for name in
             ("wood", "marble", "granite", "clouds", "hex_tiles", "scales",
              "weave", "rust", "concrete", "camouflage", "carbon_fiber",
              "contour_lines")]
    pbr = t.derive_pbr_set(t.wood(size=64))
    tiles += [pbr["normal"], pbr["roughness"].convert_channels(3),
              pbr["ao"].convert_channels(3),
              t.edge_detect(t.wood(size=64)).convert_channels(3)]
    atlas, rects = t.pack_atlas(tiles, columns=4)
    out_dir = HERE / "proof"
    out_dir.mkdir(exist_ok=True)
    png = atlas.save(str(out_dir / "ember_materials_textures.png"))
    report = {
        "node_types": len(m.NODE_TYPES),
        "node_categories": {c: len(m.list_node_types(c)) for c in
                            ("shader", "texture", "color", "converter",
                             "input", "vector", "output", "core")},
        "advanced_materials": m.list_advanced_materials(),
        "procedurals": t.list_procedurals(),
        "easy_graphs": {name: m.easy_graph(name).compile(CTX).base_color
                        for name in ("brick_wall", "checker_floor",
                                     "wood_grain", "marble", "rust_metal",
                                     "fabric_weave", "toon", "sky_world",
                                     "fresnel_glass", "carbon")},
        "pbr_set_roles": sorted(pbr),
        "pbr_warnings": t.validate_texture_set(pbr),
        "atlas_size": atlas.size,
        "atlas_tiles": sorted(rects),
        "png": png,
    }
    (out_dir / "ember_materials_textures.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
