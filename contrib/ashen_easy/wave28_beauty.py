"""ashen_easy.wave28_beauty -- A14-2 beauty rework (eye only, NO flip).

Wave27 verdict input: muted sat 0.139 vs upstream original 0.115, but
composition sprawled wide (armillary small, flat tan roofs, grey sky,
no focal hierarchy) vs original's huge central armillary, tall towers,
stairs foreground, hazy water/mountains.

Wave28 changes, all on top of wave27 scene builder:
- Composition: closer, lower cameras (armillary dominant, stairs lead
  in, towers frame it, water + ridges still in frame).
- Colour: richer gold/teal/stone/cypress palette (between wave27
  muted 0.139 and wave26 garish 0.268), blue-violet hazy ridges.
- Light: lower warmer sun, lower ambient (contrast/shadow depth),
  deeper blue zenith -> peach horizon, slightly less fog.
- Grade: saturation lift, S-curve, split tone, highlight bloom
  (screen-blended blurred highlights), vignette, unsharp.

Beauty is Heitik's eye call. Metrics are supporting file stats only;
this module never claims an eye-pass / A14-2 flip.
"""
from __future__ import annotations

from dataclasses import replace

__all__ = ["build_variant", "grade28", "VARIANTS", "HERO_VARIANT"]

# wave27 muted colour -> wave28 richer (colour, roughness, metallic)
_RICH = {
    "#a8843f": ("#b98a3e", 0.34, 0.85),   # gold teeth/roofs/rings
    "#7d6234": ("#856434", 0.50, 0.60),   # aged gold
    "#4a666c": ("#2a6b74", 0.38, 0.35),   # teal accent
    "#33565e": ("#24565f", 0.34, 0.35),   # deep teal windows/trim
    "#466a76": ("#336e78", 0.04, 0.05),   # water
    "#d8c8a8": ("#e3cfa5", 0.95, 0.0),    # warm stone
    "#e2d8c2": ("#efe0c0", 0.95, 0.0),    # pale stone/columns
    "#cdbb98": ("#dcc49a", 0.95, 0.0),    # stairs stone
    "#9c8663": ("#a98a5f", 0.92, 0.0),    # platform stone
    "#5f4630": ("#6b4a2a", 0.40, 0.80),   # bronze
    "#4a5f4c": ("#3d6647", 0.92, 0.0),    # cypress green
}
_RIDGE_RICH = ("#77809a", "#6a7089", "#5d5a6e", "#524a56", "#574e52")

VARIANTS = {
    # name: (eye, target, fov)
    "A_close_rich": ((-6.2, -19.5, 4.6), (0.2, 3.0, 5.2), 40),
    "B_hero_low": ((-4.8, -16.5, 3.4), (0.2, 2.5, 5.6), 42),
    "C_wide_rich": ((-7.0, -24.0, 5.8), (0.4, 4.4, 4.8), 41),
    "D_mid": ((-7.5, -21.0, 6.5), (0.0, 3.5, 5.0), 38),
    "E_balanced": ((-7.2, -22.0, 6.0), (0.1, 3.8, 5.0), 39),
}
HERO_VARIANT = "E_balanced"


def build_variant(name: str = HERO_VARIANT):
    """Returns (scene, camera, info) for one wave28 variant."""
    import numpy as np
    from ashen_core.scene import Camera
    from ashen_easy.wave27_final_gaps import build_beauty_scene

    scene, _cam, info = build_beauty_scene(external=True)
    ridge_i = 0
    for o in scene.objects:
        c = getattr(o.material, "color", None)
        if c in _RICH:
            nc, rough, metal = _RICH[c]
            o.material = replace(o.material, color=nc, roughness=rough,
                                 metallic=metal)
            if c == "#466a76":  # water ripple, calmer than wave27
                o.material = replace(o.material, normal_strength=0.30)
        elif c in ("#8b7a68", "#7c6a58", "#6d5c4e", "#63544a",
                   "#6a5a4e"):
            o.material = replace(
                o.material,
                color=_RIDGE_RICH[min(ridge_i, len(_RIDGE_RICH) - 1)],
                roughness=0.97)
            ridge_i += 1
    # Golden-hour light + richer sky, deeper shadows.
    d = np.array([-0.62, -0.30, 0.45])
    d = d / np.linalg.norm(d)
    scene.sun = replace(scene.sun, direction=tuple(d), power=2.9,
                        color=(1.0, 0.84, 0.64))
    scene.ambient = 0.28
    scene.fog = 0.0018
    scene.zenith = (0.14, 0.32, 0.54)
    scene.horizon = (0.90, 0.74, 0.60)
    eye, target, fov = VARIANTS[name]
    camera = Camera.look_at(eye, target, fov=fov)
    info = dict(info)
    info.update({"variant": name, "palette": "wave28_rich",
                 "camera": {"eye": eye, "target": target, "fov": fov},
                 "sun_power": 2.9, "ambient": 0.28, "fog": 0.0018})
    return scene, camera, info


def grade28(img):
    """Saturation lift + S-curve + split tone + bloom + vignette."""
    import numpy as np
    from PIL import Image, ImageFilter

    f = np.asarray(img, float) / 255.0
    grey = f.mean(axis=2, keepdims=True)
    f = np.clip(grey + (f - grey) * 0.92, 0, 1)          # richer colour
    f = np.clip(f + 0.14 * f * (1 - f) * (f - 0.5) * 2, 0, 1)  # S-curve
    lum = f.mean(axis=2, keepdims=True)
    f = np.clip(f + (1 - lum) ** 2 * np.array([-0.010, 0.0, 0.018])
                + lum ** 2 * np.array([0.020, 0.006, -0.014]), 0, 1)
    # Highlight bloom: blurred bright pass, screen blend.
    bright = np.clip((f - 0.72) / 0.28, 0, 1) * f
    blur = np.asarray(
        Image.fromarray((bright * 255).astype("uint8")).filter(
            ImageFilter.GaussianBlur(14)), float) / 255.0
    f = 1 - (1 - f) * (1 - 0.45 * blur)
    h, w = f.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    dd = (x / w - 0.5) ** 2 + (y / h - 0.5) ** 2
    f = f * (1 - 0.30 * np.clip(dd - 0.10, 0, None))[..., None]
    out = Image.fromarray((np.clip(f, 0, 1) * 255).astype("uint8"))
    out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=60,
                                             threshold=2))
    return np.asarray(out)
