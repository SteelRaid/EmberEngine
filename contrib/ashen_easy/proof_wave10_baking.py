"""Wave10 proof: texture baking diffuse/normal/AO/roughness/combined.

Bakes a wavy checker grid (UV island inset 6% so margin dilation is
visible) with a box occluder hovering over its upper-left, at 256x256,
32 AO samples/texel. Ground truths asserted, not eyeballed: coverage =
0.88^2, flat-quad normal is exactly (0.5,0.5,1), decoded normals are
unit, AO under the box is far darker than the open corner, combined
recomputes exactly from diffuse*AO*lighting, margin ring is filled
while the far corner stays black, roughness is the grid's matte/polished
checker (0.88/0.24, correlated with diffuse), ORM packs AO/roughness/
metallic channel-exact, and a GGX specular combined is brighter for a
smooth surface than a matte one. Writes proof/wave10_baking.png/.json
plus the individual bake PNGs. Run: python proof_wave10_baking.py
"""
import json
import time
from pathlib import Path

import numpy as np

from baking import bake, box_occluder, grid_mesh

HERE = Path(__file__).parent
PROOF = HERE / "proof"


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    r = bake(grid_mesh(segments=14, bump=0.35, uv_margin=0.06), size=256,
             ao_samples=32, margin=6,
             occluders=[box_occluder(at=(-0.35, 0.30, 0.80),
                                     size=(1.15, 1.15, 0.5))],
             light_dir=(0.45, 0.35, 0.82))
    bake_s = time.perf_counter() - t0

    flat = bake({"vertices": [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]],
                 "faces": [[0, 1, 2], [0, 2, 3]],
                 "uvs": [[0, 0], [1, 0], [1, 1], [0, 1]],
                 "normals": [[0, 0, 1]] * 4},
                size=64, types=["normal", "ao"], margin=0)
    flat_err = float(np.abs(flat.normal[flat.mask] - [0.5, 0.5, 1]).max())
    dec = r.normal[r.mask] * 2 - 1
    unit_err = float(np.abs(np.linalg.norm(dec, axis=1) - 1).max())
    ao_under = float(r.ao[52:104, 52:104][r.mask[52:104, 52:104]].mean())
    ao_corner = float(r.ao[196:228, 196:228][r.mask[196:228, 196:228]].mean())
    light = np.array([0.45, 0.35, 0.82]); light /= np.linalg.norm(light)
    expect = r.diffuse * r.ao[..., None] * (
        0.22 + np.array([1.0, 0.95, 0.88])
        * np.maximum(r.world_normal @ light, 0)[..., None])
    combined_err = float(np.abs(r.combined[r.mask] - expect[r.mask]).max())
    coverage = float(r.mask.mean())

    assert abs(coverage - 0.88 ** 2) < 0.01, coverage
    assert flat_err < 1e-6 and unit_err < 1e-5, (flat_err, unit_err)
    assert float(r.normal[r.mask][:, :2].std()) > 0.01
    assert ao_under < ao_corner - 0.2, (ao_under, ao_corner)
    assert (flat.ao[flat.mask] == 1).all()          # no occluder = open
    assert combined_err < 1e-6, combined_err
    assert r.diffuse[12, 128].sum() > 0  # margin ring (island edge ~row15)
    assert r.diffuse[0, 0].sum() == 0                # far corner untouched
    assert float(r.diffuse[r.mask].std()) > 0.15     # checker, not solid
    # roughness: vertex checker 0.88 matte orange / 0.24 polished blue
    rough = r.roughness[r.mask]
    orange = r.mask & (r.diffuse[..., 0] > 0.7)
    blue = r.mask & (r.diffuse[..., 2] > 0.7)
    rough_orange = float(r.roughness[orange].mean())
    rough_blue = float(r.roughness[blue].mean())
    assert r.metadata["roughness_source"] == "vertex"
    assert 0.24 - 1e-6 <= float(rough.min()) and float(rough.max()) <= 0.88 + 1e-6
    assert float(rough.std()) > 0.15 and rough_orange > rough_blue + 0.4
    assert r.roughness[12, 128] > 0 and r.roughness[0, 0] == 0  # margin
    orm = r.orm(metallic=0.0)
    assert np.array_equal(orm[..., 0], r.ao)
    assert np.array_equal(orm[..., 1], r.roughness)
    assert float(np.abs(r.glossiness + r.roughness - 1).max()) < 1e-6
    # GGX specular in combined: smooth surface highlights far brighter
    quad = {"vertices": [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]],
            "faces": [[0, 1, 2], [0, 2, 3]],
            "uvs": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "normals": [[0, 0, 1]] * 4}
    kw = dict(size=32, types=["combined"], margin=0, specular=1.0,
              light_dir=(0, 0, 1), view_dir=(0, 0, 1), ambient=0.0)
    spec_smooth = float(bake(quad, roughness=0.08, **kw).combined[16, 16].mean())
    spec_matte = float(bake(quad, roughness=0.95, **kw).combined[16, 16].mean())
    assert spec_smooth > spec_matte + 0.05, (spec_smooth, spec_matte)

    paths = r.save_pngs(PROOF, prefix="wave10_bake_", orm=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    panels = [(np.clip(r.diffuse, 0, 1), "diffuse (checker vertex colour)"),
              (r.normal, "normal (tangent space, bumpy grid)"),
              (np.repeat(r.ao[..., None], 3, -1),
               "AO (box occluder upper-left)"),
              (np.repeat(r.roughness[..., None], 3, -1),
               "roughness (matte orange / polished blue)"),
              (orm, "ORM pack R=AO G=roughness B=metallic(0)"),
              (np.clip(r.combined, 0, 1),
               "combined = diffuse x AO x light")]
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img); ax.set_title(title, fontsize=12); ax.axis("off")
    fig.suptitle("Wave10 baking 256x256, 32 AO samples, margin 6",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(PROOF / "wave10_baking.png", dpi=110)
    plt.close(fig)

    report = {
        "scene": {"target": "wavy grid 14x14 segments, bump 0.35, "
                            "UV island inset 6%",
                  "occluder": "box 1.15x1.15x0.5 at (-0.35,0.30,0.80)",
                  "size": [256, 256], "ao_samples": 32, "margin": 6},
        "ground_truth": {
            "coverage": coverage, "coverage_expected": 0.88 ** 2,
            "flat_normal_max_err": flat_err,
            "decoded_normal_unit_max_err": unit_err,
            "normal_rg_std": float(r.normal[r.mask][:, :2].std()),
            "ao_under_box_mean": ao_under,
            "ao_open_corner_mean": ao_corner,
            "ao_no_occluder": 1.0,
            "combined_formula_max_err": combined_err,
            "diffuse_std": float(r.diffuse[r.mask].std()),
            "roughness_min": float(rough.min()),
            "roughness_max": float(rough.max()),
            "roughness_std": float(rough.std()),
            "roughness_matte_orange_mean": rough_orange,
            "roughness_polished_blue_mean": rough_blue,
            "roughness_source": r.metadata["roughness_source"],
            "orm_channels_exact": True,
            "specular_combined_smooth_r0.08": spec_smooth,
            "specular_combined_matte_r0.95": spec_matte,
            "margin_ring_filled": True, "far_corner_black": True,
        },
        "stats": r.stats(), "metadata": r.metadata,
        "timing_s": {"bake_256_all_four_32ao": bake_s},
        "files": {k: Path(v).name for k, v in paths.items()},
        "limits": [
            "self-bake only: no cage / selected-to-active high-to-low "
            "projection; normals are the target's interpolated normals "
            "in the geometric tangent frame",
            "combined = one directional light + ambient, no GI bounces",
            "diffuse = vertex/face/base colour, not a shader graph",
            "roughness = vertex/face/material/scalar data, not a shader "
            "graph; no metallic bake (orm() takes metallic as input)",
            "specular combined is opt-in (specular>0); default combined "
            "has no glossy term",
            "overlapping UV islands: last face wins (counted in metadata)",
        ],
    }
    (PROOF / "wave10_baking.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["ground_truth"], indent=2))
    print("bake_s", round(bake_s, 3), "stats", json.dumps(r.stats()))
    print("wrote proof/wave10_baking.png/.json + wave10_bake_*.png")


if __name__ == "__main__":
    main()
