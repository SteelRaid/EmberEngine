"""Wave25 SPEED-FIX proof: scene.py hot paths, fork vs upstream
Ashen main (git HEAD 5a0eb6f), small ABBA (method of
proof_wave25_speed_main.py: warmup, ABBA blocks, gc off in blocks,
median per-call us).

Only the ops that were below 1x in wave25 SPEED-A and live in
Ashen Core/src/ashen_core/scene.py: Material construct,
Material.linear_rgb, Mesh construct, scene load courtyard/mobile.
"Before" ratios are read from proof/wave25_speed_main.json (the
SPEED-A run) when present; "after" is measured here.

Correction to SPEED-A scene load: upstream examples/studies.py does
`from ashen_core import ...`, so importing ashen_upstream.examples
after the fork is loaded binds the FORK classes -- SPEED-A's ~0.99x
courtyard/mobile compared the fork against itself. Here the
upstream studies source is executed with that import rewritten to
ashen_upstream, so scene load is genuinely upstream vs fork (the
before ratio for those two ops is therefore not comparable).

Fixes under test (scene.py only): cached hex->linear RGB (copy on
return), Material lazy-default init + core-only validation when all
extra fields are canonical defaults (full validation otherwise),
Mesh squared-norm check instead of np.linalg.norm, analytic
Scene.add transform, plain-math Sun/Camera.orbit.

Usage: OMP_NUM_THREADS=1 python3 contrib/ashen_easy/proof_wave25_speed_scene.py
Writes proof/wave25_speed_scene.json next to this file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proof_wave25_speed_main as base  # noqa: E402  (loads upstream+fork)

upstream, fork = base.upstream, base.fork
abba = base.abba


def main():
    ops = {}

    mat_up = upstream.Material("#cb7545", roughness=0.6)
    mat_fork = fork.Material("#cb7545", roughness=0.6)
    ops["Material construct"] = {
        **abba(lambda: upstream.Material("#cb7545", roughness=0.6),
               lambda: fork.Material("#cb7545", roughness=0.6), 3000),
        "note": "fork validates 29 PBR/map fields when non-default; "
                "canonical-default extras take the core-only path"}
    ops["Material.linear_rgb (prebuilt)"] = {
        **abba(mat_up.linear_rgb, mat_fork.linear_rgb, 5000),
        "checksum": {"max_abs_diff": float(np.abs(
            mat_up.linear_rgb() - mat_fork.linear_rgb()).max()),
            "mutation_isolated": bool(
                (lambda a: (a.__setitem__(slice(None), 0.0),
                            mat_fork.linear_rgb())[1])(mat_fork.linear_rgb())
                .max() > 0)}}

    rng = np.random.default_rng(1)
    pos = rng.random((3000, 3), dtype=np.float32)
    nrm = np.tile([0, 0, 1], (3000, 1)).astype('f4')
    ops["Mesh construct 3000verts"] = {
        **abba(lambda: upstream.Mesh(pos.copy(), nrm.copy()),
               lambda: fork.Mesh(pos.copy(), nrm.copy()), 400),
        "checksum": base.mesh_checksum(upstream.Mesh(pos, nrm),
                                       fork.Mesh(pos, nrm))}

    # Genuine upstream scenes (see docstring correction): execute
    # the extracted upstream studies.py against ashen_upstream.
    import types
    studies_src = (Path(upstream.__file__).parent / "examples"
                   / "studies.py").read_text()
    studies_up = types.ModuleType("ashen_upstream_studies")
    exec(compile(studies_src.replace("from ashen_core import",
                                     "from ashen_upstream import"),
                 "ashen_upstream/examples/studies.py", "exec"),
         studies_up.__dict__)
    assert studies_up.Material.__module__ == "ashen_upstream.scene"
    scenes_up = {"courtyard": studies_up.courtyard,
                 "mobile": studies_up.mobile}
    from ashen_core.examples import SCENES as scenes_fork
    for name, inner in (("courtyard", 8), ("mobile", 3)):
        ops[f"scene load {name}"] = {
            **abba(lambda name=name: scenes_up[name](2.5),
                   lambda name=name: scenes_fork[name](2.5), inner, rounds=8),
            "checksum": base.scene_checksum(*scenes_up[name](2.5),
                                            *scenes_fork[name](2.5))}

    # Error parity spot-checks (full battery was run against the
    # pre-fix scene.py during development; these guard regressions).
    def raises(fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - type is the result
            return type(exc).__name__
        return "ok"

    parity = {
        "Material bad color": (
            raises(lambda: upstream.Material("red")),
            raises(lambda: fork.Material("red"))),
        "Material roughness>1": (
            raises(lambda: upstream.Material("#cb7545", roughness=2)),
            raises(lambda: fork.Material("#cb7545", roughness=2))),
        "Mesh zero normals": (
            raises(lambda: upstream.Mesh(pos, np.zeros_like(nrm))),
            raises(lambda: fork.Mesh(pos, np.zeros_like(nrm)))),
        # Fork-only fields: no upstream equivalent, must still raise.
        "fork Material double_sided=0": raises(
            lambda: fork.Material("#cb7545", double_sided=0)),
        "fork Material bad texture": raises(
            lambda: fork.Material("#cb7545", texture="x")),
        "fork Material alpha>1": raises(
            lambda: fork.Material("#cb7545", alpha=2)),
    }

    before = {}
    before_path = HERE / "proof" / "wave25_speed_main.json"
    if before_path.exists():
        before_ops = json.loads(before_path.read_text())["ops"]
        before = {name: before_ops[name]["ratio_median"]
                  for name in ops if name in before_ops}

    report = {
        "wave": "wave25 SPEED-FIX scene.py vs-main",
        "upstream_commit": "5a0eb6f (git HEAD, extracted verbatim)",
        "method": "ABBA blocks (scene load x8 rounds), warmup, gc off "
                  "in blocks; upstream scenes executed against "
                  "ashen_upstream (SPEED-A bound fork classes, see "
                  "docstring); "
                  "in blocks, median per-call us; same inputs as "
                  "proof_wave25_speed_main.py",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "ratio_median_before_speed_a": before,
        "ops": ops,
        "error_parity": {k: list(v) if isinstance(v, tuple) else v
                         for k, v in parity.items()},
        "ops_below_1x_median": [n for n, o in ops.items()
                                if o["ratio_median"] < 1.0],
    }
    out_path = HERE / "proof" / "wave25_speed_scene.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    for name, op in ops.items():
        print(f"{name:36s} up {op['upstream']['median_us']:9.2f}us "
              f"fork {op['fork']['median_us']:9.2f}us "
              f"ratio {op['ratio_median']:.3f}x median "
              f"{op['ratio_min']:.3f}x min "
              f"(before {before.get(name, float('nan')):.3f}x)")
    print("error parity:", parity)
    print("below 1x:", report["ops_below_1x_median"] or "none")
    print("JSON:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
