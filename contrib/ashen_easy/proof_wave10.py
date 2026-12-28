"""Wave10 proof: Nishita sky + IES + gobo lights (sky_lights.py).

Panels: Nishita equirect noon/sunset, a real pathtrace render lit ONLY by
the Nishita environment (sun_power=0), IES floor pools (downlight / narrow
spot / wallwasher), gobo floor pools (window / blinds / leaves).
Ground truths asserted: blue zenith, red sunset disc, isotropic IES flux
= 4pi, LM-63 parse + symmetry, IES centre >> edge, gobo cross dark/pane
bright, env importance samples cluster toward the sun.
Writes proof/wave10_sky_ies_gobo.png + .json. Run: python proof_wave10.py
"""
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from sky_lights import (GoboSpot, IESLight, IESProfile, NishitaSky,
                        ies_preset)
from tests.test_wave10_sky_ies_gobo import IES_TEXT

HERE = Path(__file__).parent
PROOF = HERE / "proof"
N = 96          # floor-pool grid
EXTENT = 3.2    # metres half-width of floor pools


def tonemap(img):
    img = np.asarray(img, dtype=float)
    return np.clip(img / (1.0 + img), 0, 1) ** (1 / 2.2)


def env_image(sky):
    env = sky.to_environment(size=(256, 128))
    return tonemap(np.array(env.pixels).reshape(env.height, env.width, 3) * 0.55), env


def floor_pool(light):
    xs = np.linspace(-EXTENT, EXTENT, N)
    img = np.zeros((N, N, 3))
    for j, y in enumerate(xs):
        for i, x in enumerate(xs):
            img[N - 1 - j, i] = light.irradiance_at((x, y, 0), normal=(0, 0, 1))
    return img


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()

    noon = NishitaSky(sun_elevation_deg=55, sun_azimuth_deg=225)
    sunset = NishitaSky(sun_elevation_deg=3, sun_azimuth_deg=225)
    noon_img, noon_env = env_image(noon)
    sunset_img, _ = env_image(sunset)

    # Real pathtrace render, Nishita env is the ONLY light source.
    import pathtrace as pt
    scene = pt.Scene(
        spheres=[pt.Sphere((0, 0, 1), radius=1.0,
                           material=pt.Material(albedo=(0.55, 0.22, 0.12),
                                                roughness=0.55))],
        planes=[pt.Plane(checker=("#888888", 1.0))],
        environment=noon_env, sun_power=0.0)
    render = pt.render(scene, pt.Camera(), width=160, height=90, spp=16,
                       seed=3, clamp=8.0)
    render_img = tonemap(np.array(render.pixels).reshape(90, 160, 3))

    ies_lights = {
        "IES downlight": IESLight(profile="downlight", position=(0, 0, 3),
                                  target=(0, 0, 0), power=900, kelvin=4000),
        "IES narrow spot": IESLight(profile="narrow_spot", position=(0, 0, 3),
                                    target=(0, 0, 0), power=900, kelvin=4000),
        "IES wallwasher": IESLight(profile="wallwasher", position=(0, -1.5, 3),
                                   target=(0, 0.5, 0), power=900, kelvin=4000),
    }
    gobo_lights = {
        f"gobo {pat}": GoboSpot(pattern=pat, position=(0, -3, 4),
                                target=(0, 0, 0), cone_deg=55, power=220,
                                kelvin=3200)
        for pat in ("window", "blinds", "leaves")
    }
    pools = {name: floor_pool(light)
             for name, light in {**ies_lights, **gobo_lights}.items()}

    # --- ground truths
    zen, hor = noon.zenith_rgb(), noon.horizon_rgb(45)
    assert zen[2] > zen[0] and zen[2] / zen[0] > hor[2] / hor[0]
    disc = sunset.radiance(sunset.sun_direction)
    assert disc[0] > disc[2] * 2, disc
    assert noon_env.max_radiance > 5
    iso_flux = ies_preset("isotropic").total_flux_lumens()
    assert abs(iso_flux - 4 * math.pi) < 0.05
    fixture = IESProfile.from_text(IES_TEXT)
    assert fixture.intensity(0, 135) == fixture.intensity(0, 45)
    centre = pools["IES downlight"][N // 2, N // 2].mean()
    edge = pools["IES downlight"][4, 4].mean()
    assert centre > edge * 8, (centre, edge)
    window = gobo_lights["gobo window"]
    assert window.factor((0, 0, 0)) < 0.05
    assert window.factor((0.8, 0.8, 0)) > 0.9
    assert render_img.mean() > 0.05
    # Env importance sampling must find the sun (uniform would be ~3%).
    rng = random.Random(7)
    sun = noon.sun_direction
    hits = sum(1 for _ in range(2000)
               if sum(a * b for a, b in
                      zip(noon_env.sample_importance(rng)[0], sun)) > 0.94)
    assert hits / 2000 > 0.06  # uniform sphere would be 0.03, hits

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    panels = [(noon_img, "Nishita noon equirect (elev 55)"),
              (sunset_img, "Nishita sunset equirect (elev 3)"),
              (render_img, "pathtrace: Nishita env only, sun_power=0")]
    panels += [(tonemap(pools[name] / max(pools[name].max(), 1e-9) * 1.4),
                f"{name} floor pool")
               for name in pools]
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img); ax.set_title(title, fontsize=10); ax.axis("off")
    fig.tight_layout()
    fig.savefig(PROOF / "wave10_sky_ies_gobo.png", dpi=100)
    plt.close(fig)

    report = {
        "noon_zenith_rgb": [round(c, 4) for c in zen],
        "noon_horizon_opp_rgb": [round(c, 4) for c in hor],
        "sunset_disc_rgb": [round(c, 3) for c in disc],
        "sunset_transmittance": [round(c, 4)
                                 for c in sunset.sun_transmittance()],
        "env_max_radiance": round(noon_env.max_radiance, 2),
        "env_importance_sun_hits_of_2000": hits,
        "isotropic_flux_lumens": round(iso_flux, 4),
        "ies_presets": {name: {"flux_at_peak_1cd":
                               round(ies_preset(name).total_flux_lumens(), 3),
                               "beam_deg": ies_preset(name).beam_angle_deg()}
                        for name in ("downlight", "narrow_spot", "wide_flood",
                                     "wallwasher", "batwing")},
        "ies_downlight_centre_over_edge": round(float(centre / max(edge, 1e-9)), 1),
        "gobo_window_centre_factor": round(window.factor((0, 0, 0)), 4),
        "gobo_window_pane_factor": round(window.factor((0.8, 0.8, 0)), 4),
        "pathtrace_mean": round(float(render_img.mean()), 4),
        "seconds": round(time.perf_counter() - t0, 2),
        "limits": "sky=single-scattering approx; IES TILT=NONE only; "
                  "IES/gobo analytic, not in multilight GL shader yet",
    }
    (PROOF / "wave10_sky_ies_gobo.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
