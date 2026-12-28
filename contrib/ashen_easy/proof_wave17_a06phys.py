"""Wave17 A06 proof: physics placement + external-ish detailed scatter.

Unseen scene: 72 detailed library assets (pine/oak/crate/barrel/
lantern/rock, exported as OBJ+sidecar like an external CC0 pack and
loaded back for verification) scattered over a 24x16 m yard with three
raised stone plinths, dropped through rigid-body physics so each copy
rests on ground/plinth, plus 6 crates dropped onto settled crates.
Hero ON = physics bases.  OFF = same scatter, every base at z=0
(plinth copies buried).  Same camera/light, 1280x720 CPU PBR both.

PREDECLARED BUDGET (written before the first 720p render):
  instances                    <= 140
  rendered triangles           <= 60000
  scatter wall                 <= 5 s
  physics wall                 <= 20 s
  each 1280x720 render         <= 180 s
  whole script                 <= 480 s
  peak RSS                     <= 1024 MiB

    python3 proof_wave17_a06phys.py
    -> proof/wave17_a06phys.json
       proof/wave17_a06phys_hero_720p.png   (physics placement)
       proof/wave17_a06phys_flat_720p.png   (z=0 baseline)
       proof/wave17_a06phys_contact.png     (hero | flat)
       proof/wave17_a06phys_assets/         (OBJ + sidecars + manifest)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy.pbr_raster import (  # noqa: E402
    Camera, DirectionalLight, Environment, Mesh, PBRMaterial, Scene,
    render,
)
from ashen_easy.wave17_a06phys import (  # noqa: E402
    Budget, build_triangles, export_library, library_stats,
    peak_rss_mib, place_assets, verify_library,
)

PROOF = HERE / "proof"
W, H = 1280, 720
BUDGET = {
    "declared_before_hero_render": True,
    "max_instances": 140, "max_triangles": 60_000,
    "scatter_s_max": 5.0, "physics_s_max": 20.0,
    "render_s_max_each": 180.0, "script_s_max": 480.0,
    "peak_rss_mib_max": 1024.0, "width": W, "height": H,
}


def to_pbr_scene(by_mat):
    """Z-up triangle soup -> pbr_raster Y-up scene, one mesh/material."""
    scene = Scene(env=Environment.procedural_sky(sun_dir=(0.45, 0.75, 0.35)))
    scene.light = DirectionalLight(direction=(0.45, 0.75, 0.35),
                                   intensity=4.5)
    scene.ibl_intensity = 1.5
    tris_total = 0
    for (color, rough, metal, emissive, estr), tris in sorted(by_mat.items()):
        positions, normals, indices = [], [], []
        for tri in tris:
            a, b, c = (np.asarray(v, float) for v in tri)
            n = np.cross(b - a, c - a)
            ln = np.linalg.norm(n)
            n = n / ln if ln > 1e-12 else np.array([0.0, 0.0, 1.0])
            base = len(positions)
            for v in tri:  # Z-up -> Y-up
                positions.append((v[0], v[2], -v[1]))
                normals.append((n[0], n[2], -n[1]))
            indices.append((base, base + 1, base + 2))
        tris_total += len(indices)
        scene.add(Mesh(np.asarray(positions, float),
                       np.asarray(normals, float),
                       np.asarray(indices, int)),
                  PBRMaterial(color, roughness=rough, metallic=metal,
                              emissive=emissive, emissive_strength=estr))
    return scene, tris_total, len(by_mat)


def render_mode(result, mode):
    scene, tris, mats = to_pbr_scene(build_triangles(result, mode))
    camera = Camera(position=(14.5, 11.0, 17.5), look_at=(0, 0.7, 0),
                    fov_deg=42)
    t0 = time.perf_counter()
    out = render(scene, camera, width=W, height=H, ssr=False, exposure=1.55)
    return out["image"], time.perf_counter() - t0, tris, mats


def main():
    started = time.perf_counter()
    PROOF.mkdir(exist_ok=True)
    assets_dir = PROOF / "wave17_a06phys_assets"
    manifest = export_library(assets_dir)
    verification = verify_library(assets_dir)
    assert verification["_all_ok"], verification

    result = place_assets(
        count=72, seed=17, stack_crates=6,
        budget=Budget(max_instances=BUDGET["max_instances"],
                      max_triangles=BUDGET["max_triangles"],
                      max_scatter_s=BUDGET["scatter_s_max"],
                      max_physics_s=BUDGET["physics_s_max"]))
    stats = result.stats
    assert stats["instances"] <= BUDGET["max_instances"]
    assert stats["triangles"] <= BUDGET["max_triangles"]
    assert stats["scatter_s"] <= BUDGET["scatter_s_max"]
    assert stats["physics_s"] <= BUDGET["physics_s_max"]
    assert "airborne" not in stats["supports"], stats["supports"]
    assert stats["supports"].get("stacked") == 6
    assert all(stats["supports"].get(p["name"], 0) > 0
               for p in result.plinths)
    assert stats["worst_static_penetration"] <= 0.01
    assert stats["worst_pair_penetration"] <= 0.01
    assert stats["sleeping"] >= 74 and stats["max_speed"] <= 0.11
    assert stats["flat_z0_buried_in_plinths"] >= 15

    images, renders = {}, {}
    for mode, label in (("physics", "hero"), ("flat", "flat")):
        image, render_s, tris, mats = render_mode(result, mode)
        assert render_s <= BUDGET["render_s_max_each"], (label, render_s)
        assert image.shape == (H, W, 3)
        images[label] = image
        renders[label] = {"render_s": round(render_s, 3),
                          "triangles": tris, "materials": mats,
                          "mean_rgb": [round(float(image[..., i].mean()), 2)
                                       for i in range(3)]}
        Image.fromarray(image).save(
            PROOF / f"wave17_a06phys_{label}_720p.png")

    diff = np.abs(images["hero"].astype(int) - images["flat"].astype(int))
    changed = float((diff.max(axis=2) > 12).mean())
    assert changed > 0.01, f"hero/flat barely differ: {changed}"

    contact = Image.new("RGB", (W * 2, H + 28), (18, 18, 22))
    contact.paste(Image.fromarray(images["hero"]), (0, 28))
    contact.paste(Image.fromarray(images["flat"]), (W, 28))
    draw = ImageDraw.Draw(contact)
    draw.text((12, 8), "PHYSICS PLACEMENT (ground/plinth/stack)",
              fill=(255, 255, 255))
    draw.text((W + 12, 8), "FLAT z=0 BASELINE (plinth copies buried)",
              fill=(255, 255, 255))
    contact.save(PROOF / "wave17_a06phys_contact.png")

    script_s = time.perf_counter() - started
    rss = peak_rss_mib()
    assert script_s <= BUDGET["script_s_max"]
    assert rss is None or rss <= BUDGET["peak_rss_mib_max"]
    report = {
        "scene": "72 detailed external-ish assets scattered + dropped "
                 "through physics onto ground/3 plinths, 6 crates "
                 "stacked on settled crates; flat z=0 baseline",
        "budget": BUDGET,
        "library": library_stats(),
        "library_verification": verification,
        "manifest_sha256": {k: v["sha256"] for k, v in manifest.items()},
        "placement": stats,
        "plinths": result.plinths,
        "renders": renders,
        "hero_vs_flat_changed_pixel_fraction": round(changed, 4),
        "script_s": round(script_s, 3), "peak_rss_mib": rss,
        "limits": [
            "assets procedurally authored, exported/loaded as OBJ "
            "external-pack shape; not downloaded",
            "physics proxy is an AABB footprint x height; yaw-only, "
            "no tipping (physics.World documented limit)",
            "2 host+stack pairs keep <=0.10 m/s solver limit-cycle "
            "instead of sleeping; penetration ~0",
        ],
        "files": ["proof/wave17_a06phys_hero_720p.png",
                  "proof/wave17_a06phys_flat_720p.png",
                  "proof/wave17_a06phys_contact.png",
                  "proof/wave17_a06phys_assets/"],
    }
    (PROOF / "wave17_a06phys.json").write_text(
        json.dumps(report, indent=1) + "\n")
    print(json.dumps({"placement": stats, "renders": renders,
                      "changed_fraction": round(changed, 4),
                      "script_s": round(script_s, 2),
                      "peak_rss_mib": rss}, indent=1))
    print("PROOF OK -> proof/wave17_a06phys.json")


if __name__ == "__main__":
    main()
