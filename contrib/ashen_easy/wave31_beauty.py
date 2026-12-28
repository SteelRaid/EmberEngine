"""ashen_easy.wave31_beauty -- A14-2 beauty, PASS-ready candidate.

Wave28 verdict input: sat 0.171 vs upstream original 0.115, mean
R-B 36 vs original 19 (too orange), armillary only ~17% of frame
width vs original ~28%, sprawling palace, fat foreground towers,
cypress clutter, sharp purple/white ridges, flat peach sky.

Wave31, on top of the wave28 scene builder:
- Composition: closer, lower, near-central cameras -- armillary
  dominant centre, stairs as foreground lead-in, colonnades
  receding both sides, towers behind, water/ridges at edges
  (the upstream original's hierarchy).
- Colour: warmth cut toward original (paler stone/gold, muted
  teal, pale water, warm-taupe hazy ridges, cypress removed --
  original has no trees), target sat ~0.13, just above original.
- Light: softer less-orange sun, higher ambient (open shadows),
  more fog (haze), blue-grey zenith -> pale warm horizon.
- Grade: gentle desat, soft S-curve, mild split tone, weak
  bloom, light vignette, mild unsharp.

Beauty is Heitik's eye call. Metrics are supporting only; this
module never claims an eye-pass / A14-2 flip.
"""
from __future__ import annotations

from dataclasses import replace

__all__ = ["build_variant31", "grade31", "VARIANTS31", "HERO31"]

# wave28 rich colour -> wave31 closer-to-original (colour, rough, metal)
_SOFT = {
    "#b98a3e": ("#b28e4e", 0.42, 0.70),   # gold, paler
    "#856434": ("#8f7648", 0.55, 0.50),   # aged gold
    "#2a6b74": ("#38626b", 0.45, 0.25),   # teal accent, muted
    "#24565f": ("#2c4f57", 0.42, 0.25),   # deep teal
    "#336e78": ("#5d858c", 0.05, 0.05),   # water, pale
    "#e3cfa5": ("#ddd0b2", 0.95, 0.0),    # warm stone, less yellow
    "#efe0c0": ("#e9e0ca", 0.95, 0.0),    # pale stone/columns
    "#dcc49a": ("#d8c9a8", 0.95, 0.0),    # stairs stone
    "#a98a5f": ("#ab9878", 0.92, 0.0),    # platform stone
    "#6b4a2a": ("#6e5638", 0.45, 0.70),   # bronze
}
_RIDGE_SOFT = ("#8f8072", "#827264", "#746457", "#69584e", "#62534a")
_GREEN = ("#3d6647", "#4a5f4c", "#55684f", "#40543f", "#5f7057")

VARIANTS31 = {
    # name: (eye, target, fov)
    "A_orig_close": ((-3.6, -15.5, 3.6), (0.2, 3.2, 5.6), 40),
    "B_low_centre": ((-2.2, -17.0, 2.8), (0.2, 3.4, 5.8), 38),
    "C_mid": ((-5.0, -18.5, 4.6), (0.1, 3.4, 5.4), 39),
    "D_wide_soft": ((-6.4, -21.0, 5.4), (0.1, 3.8, 5.2), 40),
    "E_final": ((-2.6, -18.5, 3.4), (0.2, 3.2, 5.6), 39),
    "F_water": ((-3.4, -20.5, 4.4), (0.2, 3.4, 5.4), 40),
}
HERO31 = "F_water"


def build_variant31(name: str = HERO31):
    """Returns (scene, camera, info) for one wave31 variant."""
    import numpy as np
    from ashen_core.scene import Camera
    from ashen_easy.wave28_beauty import build_variant

    scene, _cam, info = build_variant("E_balanced")
    kept, ridge_i, dropped_trees = [], 0, 0
    for o in scene.objects:
        c = getattr(o.material, "color", None)
        if c in _GREEN:                      # original has no trees
            dropped_trees += 1
            continue
        if c in _SOFT:
            nc, rough, metal = _SOFT[c]
            o.material = replace(o.material, color=nc, roughness=rough,
                                 metallic=metal)
            if c == "#336e78":               # calm mirror water
                o.material = replace(o.material, normal_strength=0.22)
        elif c in ("#77809a", "#6a7089", "#5d5a6e", "#524a56",
                   "#574e52"):
            o.material = replace(
                o.material,
                color=_RIDGE_SOFT[min(ridge_i, len(_RIDGE_SOFT) - 1)],
                roughness=0.97)
            ridge_i += 1
        kept.append(o)
    scene.objects = kept
    # Softer, less-orange sun; open shadows; haze; original-like sky.
    d = np.array([-0.58, -0.34, 0.52])
    d = d / np.linalg.norm(d)
    scene.sun = replace(scene.sun, direction=tuple(d), power=2.55,
                        color=(1.0, 0.90, 0.78))
    scene.ambient = 0.36
    scene.fog = 0.0022
    scene.zenith = (0.20, 0.34, 0.48)
    scene.horizon = (0.86, 0.76, 0.62)
    eye, target, fov = VARIANTS31[name]
    camera = Camera.look_at(eye, target, fov=fov)
    info = dict(info)
    info.update({"variant": name, "palette": "wave31_soft",
                 "camera": {"eye": eye, "target": target, "fov": fov},
                 "sun_power": 2.55, "ambient": 0.36, "fog": 0.0022,
                 "objects": len(scene.objects),
                 "dropped_trees": dropped_trees})
    return scene, camera, info


def grade31(img):
    """Gentle desat + soft S-curve + split tone + weak bloom."""
    import numpy as np
    from PIL import Image, ImageFilter

    f = np.asarray(img, float) / 255.0
    grey = f.mean(axis=2, keepdims=True)
    f = np.clip(grey + (f - grey) * 0.82, 0, 1)
    f = np.clip(f + 0.10 * f * (1 - f) * (f - 0.5) * 2, 0, 1)
    lum = f.mean(axis=2, keepdims=True)
    f = np.clip(f + (1 - lum) ** 2 * np.array([-0.008, 0.0, 0.014])
                + lum ** 2 * np.array([0.012, 0.004, -0.008]), 0, 1)
    bright = np.clip((f - 0.74) / 0.26, 0, 1) * f
    blur = np.asarray(
        Image.fromarray((bright * 255).astype("uint8")).filter(
            ImageFilter.GaussianBlur(12)), float) / 255.0
    f = 1 - (1 - f) * (1 - 0.30 * blur)
    h, w = f.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    dd = (x / w - 0.5) ** 2 + (y / h - 0.5) ** 2
    f = f * (1 - 0.18 * np.clip(dd - 0.10, 0, None))[..., None]
    out = Image.fromarray((np.clip(f, 0, 1) * 255).astype("uint8"))
    out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=40,
                                             threshold=2))
    return np.asarray(out)
