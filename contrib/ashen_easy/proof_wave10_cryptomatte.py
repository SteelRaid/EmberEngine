"""Wave10 proof: cryptomatte object/material/asset + depth + rank.

One real Ashen scene (ground, box, sphere, lamp) rendered once with
color/depth/object_id/position. Box and sphere share material "gold"
and asset "set_a", so those mattes must union two objects -- the case
material/asset cryptomatte exists for. Ground truths asserted, not
eyeballed: material/asset mattes == object_id unions, mattes partition
the covered pixels, sky depth == far and is in no matte, lamp depth
median < ground, |position-eye| == depth on the gold matte, ranked
slots descend by coverage, and a 7-name/3-level encode drops only the
lowest rank. Writes proof/wave10_cryptomatte.png/.json/.exr (object +
material + asset + depth.Z in one EXR, three manifests in the header).
Run: python proof_wave10_cryptomatte.py
"""
import json
import time
from pathlib import Path

import numpy as np

from cryptomatte import (encode_cryptomatte, extract_matte)
from passes import read_exr, read_exr_header, render_passes, write_exr
from scene_easy import make_scene

HERE = Path(__file__).parent
PROOF = HERE / "proof"
W, H = 320, 180
NAMES = ["ground", "box", "sphere", "lamp"]
MATERIALS = {"ground": "stone", "box": "gold", "sphere": "gold",
             "lamp": "glass"}
ASSETS = {"ground": "set_b", "box": "set_a", "sphere": "set_a",
          "lamp": "set_a"}


def demo_scene():
    return make_scene([
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta",
         "at": [-1.7, 0, 0]},
        {"shape": "sphere", "radius": 0.7, "at": [0.3, 0, 0],
         "color": "teal", "sides": 24},
        {"shape": "cylinder", "radius": 0.32, "height": 1.7,
         "at": [2.0, 0, 0], "color": "gold", "sides": 24},
    ], lighting="studio", camera="hero", distance=9)


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    r = render_passes(demo_scene(), width=W, height=H, names=NAMES,
                      passes=["color", "depth", "object_id", "position"])
    render_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    kinds = {
        "object": r.cryptomatte(),
        "material": r.cryptomatte(kind="material", labels=MATERIALS),
        "asset": r.cryptomatte(kind="asset", labels=ASSETS),
    }
    encode_s = time.perf_counter() - t0

    # --- ground truths: unions, partition, depth agreement
    hit, sky = r.object_id > 0, r.object_id == 0
    far = float(r.metadata["far"])
    gold_err = float(np.abs(
        kinds["material"].matte("gold")
        - np.isin(r.object_id, [2, 3])).max())
    asset_err = float(np.abs(
        kinds["asset"].matte("set_a") - (r.object_id >= 2)).max())
    partition_err = {}
    for kind, crypto in kinds.items():
        total = sum(crypto.matte(n) for n in crypto.names)
        partition_err[kind] = float(np.abs(total - hit).max())
    assert gold_err == 0.0 and asset_err == 0.0, (gold_err, asset_err)
    assert max(partition_err.values()) < 1e-6, partition_err
    assert sky.any() and (r.depth[sky] == far).all()
    gold = kinds["material"].matte("gold") > 0
    assert np.isfinite(r.depth[gold]).all() and (r.depth[gold] < far).all()
    eye = np.asarray(r.metadata["eye"])
    pos_err = float(np.abs(
        np.linalg.norm(r.position[gold] - eye, axis=-1)
        - r.depth[gold]).max())
    assert pos_err < 1e-4, pos_err
    depth_median = {name: float(np.median(r.depth[r.object_id == i]))
                    for i, name in enumerate(NAMES, start=1)}
    assert depth_median["lamp"] < depth_median["ground"], depth_median

    # --- ground truths: rank is coverage, truncation drops lowest only
    values = [0.30, 0.25, 0.20, 0.10, 0.07, 0.05, 0.03]
    ranked = encode_cryptomatte(
        {f"n{i}": np.full((4, 4), v) for i, v in enumerate(values)},
        levels=3)
    slot_cov = [float(ranked.layers[f"CryptoObject0{i}"][0, 0, j])
                for i in range(3) for j in (1, 3)]
    assert np.allclose(slot_cov, values[:-1], atol=1e-6), slot_cov
    assert float(ranked.matte("n6").max()) == 0.0

    # --- one EXR: three kinds + depth, three manifests, exact readback
    channels, metadata = {"depth.Z": r.depth}, {}
    for crypto in kinds.values():
        channels.update(crypto.channels())
        metadata.update(crypto.metadata())
    exr_path = write_exr(PROOF / "wave10_cryptomatte.exr", channels,
                         metadata=metadata)
    header, back = read_exr_header(exr_path), read_exr(exr_path)
    manifests = {kind: json.loads(header["metadata"][
        f"cryptomatte/{crypto.layer_name}/manifest"])
        for kind, crypto in kinds.items()}
    assert all(manifests[k] == kinds[k].manifest for k in kinds)
    assert np.array_equal(back["depth.Z"], r.depth)
    exr_gold_err = float(np.abs(
        extract_matte(back, "gold", manifest=manifests["material"],
                      layer_name="CryptoMaterial")
        - kinds["material"].matte("gold")).max())
    assert exr_gold_err == 0.0, exr_gold_err

    per_kind = {}
    for kind, crypto in kinds.items():
        stats = crypto.stats()["objects"]
        per_kind[kind] = {
            "layer": crypto.layer_name,
            "layers": sorted(crypto.layers),
            "manifest": crypto.manifest,
            "coverage_pixels": {
                n: stats[n]["coverage_pixels"] for n in crypto.names},
            "depth_median_m": {
                n: float(np.median(r.depth[crypto.matte(n) > 0]))
                for n in crypto.names},
        }
        print(kind, crypto.layer_name, per_kind[kind]["coverage_pixels"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gold_matte = kinds["material"].matte("gold")
    panels = [
        (r.preview("color"), "colour (one render)"),
        (r.preview("depth"), "depth (near bright, sky black)"),
        (kinds["object"].preview(), "CryptoObject (4 objects)"),
        (kinds["material"].preview(), "CryptoMaterial (box+sphere=gold)"),
        (kinds["asset"].preview(), "CryptoAsset (set_a = 3 objects)"),
        (np.repeat((gold_matte * 255).astype(np.uint8)[..., None], 3, -1),
         "matte('gold') extracted, no re-render"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 5.6))
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(PROOF / "wave10_cryptomatte.png", dpi=110)
    plt.close(fig)

    report = {
        "scene": {"size": [W, H], "objects": NAMES,
                  "materials": MATERIALS, "assets": ASSETS,
                  "passes": r.names(), "far_m": far},
        "per_kind": per_kind,
        "depth_median_m_per_object": depth_median,
        "ground_truth": {
            "gold_matte_vs_object_union_max_err": gold_err,
            "set_a_matte_vs_object_union_max_err": asset_err,
            "partition_max_err_per_kind": partition_err,
            "sky_depth_equals_far": True,
            "gold_position_vs_depth_max_err_m": pos_err,
            "rank_slot_coverages_7_names_levels3": slot_cov,
            "rank_dropped_lowest_coverage": values[-1],
            "exr_channels": len(header["channels"]),
            "exr_manifests": sorted(manifests),
            "exr_gold_matte_max_err": exr_gold_err,
            "exr_depth_exact": True,
        },
        "timing_s": {"render_320x180": render_s,
                     "encode_3_kinds": encode_s},
        "limits": [
            "material/asset labels are supplied per object (labels=) or "
            "read from result.objects entries; PassResult itself carries "
            "no material/asset names yet",
            "coverage comes from color alpha, so a holdout object "
            "contributes 0 coverage to its matte (alpha 0 by design)",
            "rank truncation: coverage beyond 2*levels ids per pixel "
            "is dropped, lowest first, as in other renderers",
            "labels for objects entirely off-screen are absent from "
            "the manifest (nothing to matte)",
        ],
    }
    (PROOF / "wave10_cryptomatte.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["ground_truth"], indent=2))
    print("timing", {k: round(v, 3) for k, v in report["timing_s"].items()})
    print("wrote proof/wave10_cryptomatte.png/.json/.exr")


if __name__ == "__main__":
    main()
