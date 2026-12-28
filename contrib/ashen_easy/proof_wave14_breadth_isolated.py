"""Wave14 isolated breadth proofs: one PNG per area, on/off panels.

Areas: freestyle, light probes, baking ORM/diffuse/AO, microdisplacement,
SSS specular tint. Each panel isolates exactly one capability (same scene,
only that switch/channel changes) and every claim is asserted numerically
before the image is written. Writes proof/wave14_<area>.png x5 +
proof/wave14_breadth_isolated.json.
Run: python proof_wave14_breadth_isolated.py
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy.baking import bake, box_occluder, grid_mesh  # noqa: E402
from ashen_easy.displacement import microdisplace_report  # noqa: E402
from ashen_easy.freestyle import LineSet, LineStyle, classify_edges, line_art  # noqa: E402
from ashen_easy.lightprobes import ProbeGrid, ReflectionProbe  # noqa: E402
from ashen_easy.materials import PrincipledParams, shade_principled, specular_tint  # noqa: E402
from ashen_easy.scene_graph import box_mesh, plane_mesh  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (18, 20, 26)


def sheet(panels, title, path, panel_w=320, panel_h=320):
    """panels: list of (float HxWx3 0..1 array, label)."""
    cols = len(panels)
    img = Image.new("RGB", (cols * panel_w + (cols + 1) * 8,
                            panel_h + 64), BG)
    d = ImageDraw.Draw(img)
    d.text((10, 8), title, fill=(255, 255, 255))
    for i, (arr, label) in enumerate(panels):
        a = np.clip(np.asarray(arr, float), 0, 1)
        im = Image.fromarray((a * 255).astype(np.uint8)).resize(
            (panel_w, panel_h), Image.NEAREST)
        x = 8 + i * (panel_w + 8)
        img.paste(im, (x, 32))
        d.text((x + 4, 36 + panel_h), label, fill=(255, 230, 120))
    img.save(path)
    return str(path)


def freestyle(m):
    cube = {"mesh": box_mesh("Cube", size=(1.4, 1.4, 1.4)),
            "face_materials": [0, 1, 0, 0, 0, 0],
            "material_colors": {0: "#3366cc", 1: "#cc3333"}}
    mb = [e for e in classify_edges([cube])
          if "material_boundary" in e["types"]]
    assert len(mb) == 4
    sil = line_art([cube], line_sets=[LineSet(
        "S", ("silhouette", "border"), LineStyle(thickness=4))],
        width=320, height=320)
    both = line_art([cube], line_sets=[
        LineSet("S", ("silhouette", "border"), LineStyle(thickness=4)),
        LineSet("B", ("material_boundary",),
                LineStyle(color="#ffd23f", thickness=6))],
        width=320, height=320)
    a, b = sil.render(fill=True), both.render(fill=True)
    yellow = lambda im: int(((im[..., 0] > 0.9) & (im[..., 1] > 0.75)
                             & (im[..., 2] < 0.4)).sum())  # noqa: E731
    assert yellow(a) == 0 and yellow(b) > 200, (yellow(a), yellow(b))
    assert len([s for s in both.strokes if s.line_set == "B"]) == 1
    m["freestyle"] = {"material_boundary_edges": len(mb),
                      "yellow_boundary_px_off": yellow(a),
                      "yellow_boundary_px_on": yellow(b),
                      "silhouette_strokes": len(sil.strokes)}
    return sheet([(a, "silhouette only (no yellow)"),
                  (b, "+ material_boundary line set"),
                  (np.clip(b - a + 0.15, 0, 1), "diff: boundary only")],
                 "FREESTYLE isolated: material boundary on/off",
                 PROOF / "wave14_freestyle.png")


def lightprobes(m):
    def fn(p, d):
        return (2.0, 0.2, 0.2) if p[0] < 0 else (0.05, 0.05, 0.05)

    def dist(p, d):
        if p[0] < 0 and d[0] > 0.05:
            return min((0 - p[0]) / d[0], 6.0)
        if p[0] >= 0 and d[0] < -0.05:
            return min((0 - p[0]) / d[0], 6.0)
        return 6.0
    grid = ProbeGrid.from_function(fn, ((-2, -1, 0), (2, 1, 2)), (4, 3, 3),
                                   samples=256, distance_fn=dist)
    n = 160
    xs, zs = np.meshgrid(np.linspace(-2, 2, n), np.linspace(2, 0, n))
    pts = np.stack([xs.ravel(), np.zeros(n * n), zs.ravel()], axis=1)
    nrm = np.tile([0.0, 0, 1], (n * n, 1))
    on = grid.irradiance_batch(pts, nrm, visibility=True).reshape(n, n, 3)
    off = grid.irradiance_batch(pts, nrm, visibility=False).reshape(n, n, 3)
    leak_on = float(grid.irradiance((0.3, 0, 1), (0, 0, 1))[0])
    leak_off = float(grid.irradiance((0.3, 0, 1), (0, 0, 1),
                                     visibility=False)[0])
    assert leak_on < leak_off * 0.5, (leak_on, leak_off)
    # reflection probe: sharp vs rough on a constant env is exact; on a
    # split env roughness must spread (contrast drops).
    faces = np.zeros((6, 32, 32, 3))
    faces[4, 14:18, 14:18] = 10.0            # bright spot on +Z face
    refl = ReflectionProbe((0, 0, 0), faces).prefilter_ggx(samples=128)
    sharp = np.array(refl.sample((0, 0, 1), roughness=0.0))
    rough = np.array(refl.sample((0, 0, 1), roughness=0.75))
    assert sharp[0] > rough[0] > 0           # peak spreads, not lost
    disp = lambda x: np.clip((np.clip(x, 0, None) / np.pi), 0, 1) ** 0.45  # noqa: E731
    m["lightprobes"] = {"leak_R_visibility_on": round(leak_on, 4),
                        "leak_R_visibility_off": round(leak_off, 4),
                        "leak_ratio": round(leak_on / leak_off, 3),
                        "refl_sharp_rgb": [round(float(v), 3) for v in sharp],
                        "refl_rough_rgb": [round(float(v), 3) for v in rough]}
    return sheet([(disp(off), "GI visibility OFF: red leaks right"),
                  (disp(on), "GI visibility ON: leak cut"),
                  (disp(off - on), "diff = leaked light removed")],
                 "LIGHT PROBES isolated: wall x=0, red room left",
                 PROOF / "wave14_lightprobes.png")


def baking(m):
    r = bake(grid_mesh(segments=14, bump=0.35, uv_margin=0.06), size=256,
             ao_samples=32, margin=6,
             occluders=[box_occluder(at=(-0.35, 0.30, 0.80),
                                     size=(1.15, 1.15, 0.5))],
             light_dir=(0.45, 0.35, 0.82))
    orm = r.orm(metallic=0.85)
    assert np.array_equal(orm[..., 0], r.ao)          # R = AO exact
    assert np.array_equal(orm[..., 1], r.roughness)   # G = roughness exact
    assert np.allclose(orm[..., 2][r.mask], 0.85)      # B = metallic
    ao_under = float(r.ao[52:104, 52:104][r.mask[52:104, 52:104]].mean())
    ao_open = float(r.ao[196:228, 196:228][r.mask[196:228, 196:228]].mean())
    assert ao_under < ao_open - 0.2, (ao_under, ao_open)
    assert float(r.diffuse[r.mask].std()) > 0.15       # checker, not solid
    grey = lambda x: np.repeat(np.clip(x, 0, 1)[..., None], 3, axis=2)  # noqa: E731
    m["baking"] = {"ao_under_occluder": round(ao_under, 3),
                   "ao_open_corner": round(ao_open, 3),
                   "diffuse_std": round(float(r.diffuse[r.mask].std()), 3),
                   "orm_R_eq_ao": True, "orm_G_eq_roughness": True,
                   "orm_B_metallic": 0.85,
                   "coverage": round(float(r.mask.mean()), 4)}
    return sheet([(r.diffuse, "diffuse bake (checker)"),
                  (grey(r.ao), "AO bake (dark under box)"),
                  (orm, "ORM pack R=AO G=rough B=metal")],
                 "BAKING isolated: diffuse / AO / ORM channels",
                 PROOF / "wave14_baking.png")


def _mesh_panel(mesh, size=320):
    img = Image.new("RGB", (size, size), BG)
    d = ImageDraw.Draw(img)
    lo, hi = mesh.bounds()
    c = [(lo[i] + hi[i]) / 2 for i in range(3)]
    span = max(hi[i] - lo[i] for i in range(3)) or 1.0
    s = size * 0.86 / span
    tilt = 0.9
    ct, st = math.cos(tilt), math.sin(tilt)

    def proj(p):
        x, y, z = (p[i] - c[i] for i in range(3))
        return (size / 2 + x * s, size / 2 - (z * ct - y * st) * s,
                y * ct + z * st)
    tris = []
    for _fi, tri in mesh.triangulate():
        pts = [mesh.vertices[i] for i in tri]
        pr = [proj(p) for p in pts]
        tris.append((sum(p[2] for p in pr) / 3,
                     [(p[0], p[1]) for p in pr],
                     max(p[2] for p in pts)))
    zmax = max(t[2] for t in tris) or 1.0
    for _dep, poly, z in sorted(tris):
        h = max(0.0, min(1.0, z / zmax))
        d.polygon(poly, fill=tuple(int(255 * v) for v in
                                   (0.25 + 0.75 * h, 0.55, 0.95 - 0.65 * h)),
                  outline=(10, 12, 16) if len(tris) <= 6000 else None)
    return np.asarray(img, float) / 255.0


def microdisp(m):
    bump = lambda x, y, z, u, v: math.exp(-8 * (x * x + y * y))  # noqa: E731
    plane = plane_mesh("Ground", size=(4, 4))
    near, nr = microdisplace_report(plane, bump, camera=(0, -3, 2.5),
                                    scale=0.8, dicing_rate=1.0)
    far, fr = microdisplace_report(plane, bump, camera=(0, -20, 12),
                                   scale=0.8, dicing_rate=1.0)
    nf, ff = len(list(near.triangulate())), len(list(far.triangulate()))
    assert nf > 2 * ff, (nf, ff)
    assert nr["max_error_ratio"] <= 1.0 and fr["max_error_ratio"] <= 1.0
    m["microdisplacement"] = {"near_faces": nf, "far_faces": ff,
                              "near_over_far": round(nf / ff, 2),
                              "near_max_error_ratio": nr["max_error_ratio"],
                              "far_max_error_ratio": fr["max_error_ratio"]}
    return sheet([(_mesh_panel(far), f"far camera: {ff} faces"),
                  (_mesh_panel(near), f"near camera: {nf} faces"),
                  (_mesh_panel(plane), "base plane (undisplaced)")],
                 "MICRODISPLACEMENT isolated: same bump, camera distance",
                 PROOF / "wave14_microdisplacement.png")


def specular(m):
    # F0 isolation: tint 0 = neutral 0.04 grey, tint 1 = red-tinted.
    grey = specular_tint("#c0392b", metallic=0.0, tint_amount=0.0)
    tinted = specular_tint("#c0392b", metallic=0.0, tint_amount=1.0)
    assert all(abs(c - 0.04) < 1e-9 for c in grey)
    assert tinted[0] > tinted[1] > tinted[2]
    # Rendered isolation: same sphere shading, only specular_tint_amount
    # changes; diffuse identical, highlight must redden.
    n = 220
    yy, xx = np.mgrid[0:n, 0:n]
    x, y = (xx / n * 2 - 1), (1 - yy / n * 2)
    r2 = x * x + y * y
    inside = r2 < 0.85 ** 2
    z = np.sqrt(np.clip(0.85 ** 2 - r2, 0, None))

    def render(tint):
        p = PrincipledParams(base_color="#c0392b", roughness=0.18,
                             metallic=0.0, specular_tint_amount=tint)
        img = np.full((n, n, 3), 0.08)
        step = 2  # shade on a grid, upscale nearest in sheet()
        for j in range(0, n, step):
            for i in range(0, n, step):
                if inside[j, i]:
                    nv = (x[j, i], y[j, i], z[j, i])
                    ln = math.sqrt(sum(c * c for c in nv))
                    nv = tuple(c / ln for c in nv)
                    img[j:j + step, i:i + step] = shade_principled(
                        p, nv, (0, 0, 1), (0.45, 0.55, 0.7),
                        light_color=(3.0, 3.0, 3.0))
        return np.clip(img, 0, 1) ** (1 / 2.2)
    off, on = render(0.0), render(1.0)
    # highlight region: brightest 2% of tint-off image
    lum = off.sum(axis=2)
    hi = lum >= np.percentile(lum[inside], 98)
    rb_off = float((off[..., 0] - off[..., 2])[hi].mean())
    rb_on = float((on[..., 0] - on[..., 2])[hi].mean())
    assert rb_on > rb_off + 0.02, (rb_off, rb_on)
    m["specular_tint"] = {"f0_tint0": [round(c, 4) for c in grey],
                          "f0_tint1": [round(c, 4) for c in tinted],
                          "highlight_RminusB_tint0": round(rb_off, 4),
                          "highlight_RminusB_tint1": round(rb_on, 4)}
    return sheet([(off, "specular tint 0: neutral highlight"),
                  (on, "specular tint 1: red-tinted highlight"),
                  (np.clip((on - off) * 4 + 0.5, 0, 1),
                   "diff x4 (grey = no change)")],
                 "SSS/PRINCIPLED isolated: specular tint only",
                 PROOF / "wave14_specular_tint.png")


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    m, files = {}, {}
    for name, fn in [("freestyle", freestyle), ("lightprobes", lightprobes),
                     ("baking", baking), ("microdisplacement", microdisp),
                     ("specular_tint", specular)]:
        files[name] = fn(m)
        print(name, "ok", files[name])
    m["files"] = files
    m["seconds"] = round(time.perf_counter() - t0, 2)
    m["checks_all_true"] = True
    (PROOF / "wave14_breadth_isolated.json").write_text(
        json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
