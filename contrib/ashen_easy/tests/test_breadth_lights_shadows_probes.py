"""Breadth: Blender light/shadow/probe sub-features (lights, multilight,
shadow_atlas, lightprobes, area_ltc). CPU proof, no GL."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import area_ltc as A
import lightprobes as P
import lights as L
import multilight as M
import shadow_atlas as S


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol


# ---------------------------------------------------------------- lights
def test_contribution_factors_and_exposure():
    lamp = L.point(at=(0, 0, 2), power=40, diffuse_factor=0.5)
    base = L.point(at=(0, 0, 2), power=40)
    assert approx(lamp.irradiance_at((0, 0, 0))[0] * 2,
                  base.irradiance_at((0, 0, 0))[0], 1e-9)
    assert lamp.contribution_factor("specular") == 1.0
    assert L.point(power=10, exposure=1).effective_power == 20
    try:
        L.point(diffuse_factor=-1)
        assert False
    except ValueError:
        pass


def test_area_shapes_portal_two_sided():
    assert approx(L.area(shape="ellipse", width=2, height=1).area, math.pi / 2)
    assert L.area(shape="square", width=2, height=9).height == 2
    behind = L.area(at=(0, -4, 4), target=(0, 0, 0), two_sided=True)
    assert behind.irradiance_at((0, -8, 8))[0] > 0
    assert L.area(is_portal=True).to_dict()["is_portal"] is True
    rt = L.light_from_dict(L.area(shape="ellipse", width=2, height=1).to_dict())
    assert rt.shape == "ellipse"


def test_ies_parse_and_factor():
    text = """IESNA:LM-63-1995
[TEST] demo
TILT=NONE
1 1000 1.0 5 1 1 2 0.1 0.1 0.0
1.0 1.0 10.0
0 30 60 90 180
0
1000 800 400 50 0
"""
    prof = L.IESProfile.from_text(text)
    assert prof.peak == 1000
    assert approx(prof.factor_at(0), 1.0)
    assert approx(prof.factor_at(90), 0.05)
    assert prof.total_lumens() > 0
    spot = L.spot(at=(0, 0, 5), target=(0, 0, 0), ies=prof)
    assert spot.irradiance_at((0, 0, 0))[0] > 0
    assert L.IESProfile.preset("isotropic").factor_at(123) == 1.0


def test_gobo_spot():
    g = L.GoboPattern("stripes", scale=3)
    assert g.factor(0, 0) == 1.0
    assert g.factor(0.5, 0) < 0.1
    spot = L.spot(at=(0, 0, 5), target=(0, 0, 0), gobo="grid", show_cone=True)
    assert spot.gobo_factor((0, 0, 0)) == 1.0
    assert spot.solid_angle > 0
    rt = L.light_from_dict(spot.to_dict())
    assert rt.gobo.pattern == "grid" and rt.show_cone


def test_nishita_sky():
    sky = L.NishitaSky(sun_elevation_deg=40, sun_rotation_deg=90)
    d = sky.sun_direction
    assert approx(math.sqrt(sum(c * c for c in d)), 1.0, 1e-9)
    assert sky.radiance(d)[0] > sky.radiance((0, 0, 1))[0]  # sun disc
    sunset = L.NishitaSky(sun_elevation_deg=2)
    noon = L.NishitaSky(sun_elevation_deg=60)
    assert sunset.radiance((1, 0, 0.05))[0] > sunset.radiance((1, 0, 0.05))[2]
    assert noon.sun_light().power > sunset.sun_light().power
    assert sky.to_world_spec().name == "nishita"


def test_light_groups_and_animation():
    rig = L.LightRig(lights=[L.point(name="a", light_group="key"),
                             L.point(name="b")])
    assert set(rig.groups()) == {"key", None}
    groups = rig.group_irradiance((0, 0, 0))
    total = rig.irradiance_at((0, 0, 0))
    assert approx(groups["key"][0] + groups[None][0], total[0], 1e-9)
    assert rig.set_group_enabled("key", False) == 1
    assert rig.by_name("a").enabled is False
    anim = L.LightAnimation(L.point(power=10), power_keys=((1, 10), (11, 30)))
    assert anim.sample(1).power == 10 and anim.sample(11).power == 30
    assert 10 < anim.sample(6).power < 30


def test_shadow_params_breadth():
    sp = L.ShadowParams(strength=0.5, filter_type="pcss", cascades=4,
                        cascade_fade=0.2)
    d = sp.to_dict()
    assert L.ShadowParams.from_dict(d) == sp
    try:
        L.ShadowParams(filter_type="bogus")
        assert False
    except ValueError:
        pass


def test_ev_and_luminance():
    assert approx(L.ev100(8, 1 / 125), math.log2(64 * 125), 1e-9)
    assert L.exposure_multiplier(2) == 4
    assert approx(L.luminance((1, 1, 1)), 1.0, 1e-9)


# ------------------------------------------------------------- multilight
def _rig():
    return [L.sun(power=1), L.point(at=(0, 0, 3), power=30, light_group="key"),
            L.spot(gobo="stripes", ies="downlight"),
            L.area(shape="ellipse", width=2, height=1)]


def test_multilight_normalize_breadth():
    norm = M.normalize_lights(_rig())
    assert norm[3]["shape"] == "ellipse"
    assert norm[3]["area_m2"] == math.pi / 2
    assert norm[2]["gobo"] is not None and norm[1]["light_group"] == "key"
    assert M.pack_lights(_rig()).count == 4


def test_shade_grouped_sums_to_total():
    args = ((0, 0, 0), (0, 0, 1), (0, -1, 1), (0.8,) * 3, _rig())
    total = M.shade_point(*args)
    grouped = M.shade_point_grouped(*args)
    for k in range(3):
        assert approx(sum(g[k] for g in grouped.values()), total[k], 1e-9)


def test_diffuse_glossy_split_cpu():
    spec_only = [L.point(at=(0, 0, 3), power=30, diffuse_factor=0.0)]
    rgb = M.shade_point((0, 0, 0), (0, 0, 1), (0, 0, 1), (0.8,) * 3, spec_only)
    full = M.shade_point((0, 0, 0), (0, 0, 1), (0, 0, 1), (0.8,) * 3,
                         [L.point(at=(0, 0, 3), power=30)])
    assert 0 < rgb[0] < full[0]


def test_cull_cluster_importance():
    kept, dropped = M.cull_lights(_rig(), (0, 0, 0), (0, 0, 1), max_lights=2)
    assert len(kept) == 2 and len(dropped) == 2
    clusters = M.cluster_lights(_rig(), ((-5, -5, 0), (5, 5, 5)), (2, 2, 2))
    assert len(clusters) == 8
    picks = M.select_lights_importance(_rig(), (0, 0, 0), (0, 0, 1),
                                       count=8, seed=3)
    assert picks and all(pdf > 0 and w > 0 for _, pdf, w in picks)
    # Unbiasedness sanity: weighted estimate near true total contribution.
    est = sum(w * M.estimate_contribution(n, (0, 0, 0), (0, 0, 1))
              for n, _, w in picks)
    true = sum(M.estimate_contribution(n, (0, 0, 0), (0, 0, 1))
               for n in M.normalize_lights(_rig()))
    assert abs(est - true) / true < 0.35


# ------------------------------------------------------------ shadow atlas
def test_csm_splits_weights_matrices():
    splits = S.cascade_splits(0.5, 100, 4, 0.5)
    assert splits[0] == 0.5 and splits[-1] == 100
    assert all(splits[i] < splits[i + 1] for i in range(4))
    w = S.cascade_weights(splits[1] - 0.01, splits, fade=0.1)
    assert approx(sum(w), 1.0, 1e-9)
    mats = S.cascade_matrices((-0.5, -0.5, 0.8), (0, -10, 2), (0, 1, -0.1),
                              splits)
    assert len(mats) == 4
    clip = S.transform_point(mats[0][0], mats[0][1])
    assert abs(clip[0]) < 1.01 and abs(clip[1]) < 1.01


def test_vsm_esm_bias():
    assert S.vsm_visibility(5, 25, 4) == 1.0
    assert 0 < S.vsm_visibility(5, 26, 6) < 1
    assert S.esm_visibility(math.exp(8), 0.05, 80) > 0.99
    assert S.esm_visibility(math.exp(2), 0.5, 80) < 0.01
    assert S.slope_scaled_bias(0.1) > S.slope_scaled_bias(1.0)
    assert S.normal_offset_position((0, 0, 0), (0, 0, 1), 0.02) == (0, 0, 0.02)
    assert len(S.pcf_offsets(16, 2.0)) == 16


def test_variable_atlas_and_catcher():
    placed, dropped = S.plan_atlas_variable(
        [("hero", 1024), ("fill", 512), ("rim", 512), ("back", 512)],
        atlas_size=2048)
    assert len(placed) == 4 and not dropped
    for i, (n1, x1, y1, s1) in enumerate(placed):
        for n2, x2, y2, s2 in placed[i + 1:]:
            assert x1 + s1 <= x2 or x2 + s2 <= x1 or y1 + s1 <= y2 or y2 + s2 <= y1
    assert S.shadow_catcher_factor(0.25) == 0.75
    assert S.depth_precision(1.0, 100) < S.depth_precision(0.01, 100)


# -------------------------------------------------------------- lightprobes
def test_sh_rotation():
    sh = P.SH.from_directional((1, 0, 0.5), (2, 1, 0.5))
    rot = sh.rotated_z(90)
    d = rot.dominant_direction()
    assert abs(d[0]) < 1e-9 and d[1] > 0.8
    # Radiance rotates with the environment.
    assert abs(rot.radiance((0, 0.894, 0.447))[0]
               - sh.radiance((0.894, 0, 0.447))[0]) < 1e-6


def test_irradiance_volume_and_plane():
    grid = P.ProbeGrid.from_function(lambda p, d: (0.5, 0.4, 0.3),
                                     ((-2, -2, 0), (2, 2, 3)), (3, 3, 3),
                                     samples=64)
    vol = P.IrradianceVolume(grid, intensity=2, falloff=1.0)
    assert vol.irradiance((0, 0, 1), (0, 0, 1))[0] > 0
    assert vol.influence_weight((10, 0, 1)) == 0.0
    assert grid.nearest_probe_distance((0, 0, 1.5)) >= 0
    plane = P.ReflectionPlane(size=(4, 4))
    assert plane.reflect_point((1, 2, 3)) == (1.0, 2.0, -3.0)
    assert plane.influence_weight((0, 0, -1)) == 0.0  # backface culled
    plane.capture(lambda p, d: (0.2, 0.4, 0.6), resolution=8)
    assert plane.sample((0, 0, 0.1), (0, 0, 1)) == (0.2, 0.4, 0.6)


def test_probe_settings_and_intensity():
    import numpy as np
    settings = P.ProbeBakeSettings(cubemap_size=128)
    assert settings.memory_bytes()["total_bytes"] > 0
    assert settings.bake_rays()["grid_rays"] > 0
    faces = np.ones((6, 8, 8, 3)) * 0.5
    probe = P.CubemapProbe((0, 0, 1), faces, intensity=2.0,
                           clipping_start=0.1, clipping_end=50)
    assert probe.sample((1, 0, 0)) == (1.0, 1.0, 1.0)
    assert abs(probe.prefilter_ggx(64).sample((1, 0, 0), 0.5)[0] - 1.0) < 1e-6


# ---------------------------------------------------------------- area_ltc
def _area(**kw):
    base = {"type": "area", "position": (0, -4, 4), "target": (0, 0, 0),
            "width": 2, "height": 1, "power": 60}
    base.update(kw)
    return base


def test_area_ellipse_square_two_sided():
    ell = A.ltc_shade((0, 0, 0), (0, 0, 1), (0, -1, 1), (0.8,) * 3,
                      _area(shape="ellipse"))
    assert ell[0] > 0
    assert len(A.area_corners(_area(shape="ellipse"))) == 8
    behind = A.ltc_shade((0, -8, 8), (0, 1, -1), (0, 1, 0), (0.8,) * 3,
                         _area(two_sided=True))
    assert behind[0] > 0
    assert A.ltc_shade((0, -8, 8), (0, 1, -1), (0, 1, 0), (0.8,) * 3,
                       _area())[0] == 0.0


def test_textured_area_uniform_matches_ltc():
    args = ((0, 0, 0), (0, 0, 1), (0, -1, 1), (0.8,) * 3)
    plain = A.ltc_shade(*args, _area())
    textured = A.textured_area_shade(*args, _area(), [[1, 1], [1, 1]])
    assert approx(textured[0], plain[0], 1e-9)
    off = ((2, 0, 0), (0, 0, 1), (0, -1, 1), (0.8,) * 3)
    half = A.textured_area_shade(*off, _area(), [[1, 0], [1, 0]])
    plain_off = A.ltc_shade(*off, _area())
    assert half[0] > 0 and abs(half[0] - plain_off[0]) > 1e-4  # redistributed
    assert A.textured_area_shade(*args, _area(), [[0, 0], [0, 0]]) == (0.0, 0.0, 0.0)


def test_barn_door_grid_spread_portal_sample():
    # Receiver far to the left of the emission axis.
    assert A.barn_door_factor(_area(barn_door={"left": 85}), (-6, 0, 0)) < 0.2
    assert A.barn_door_factor(_area(), (-6, 0, 0)) == 1.0
    assert A.grid_factor(_area(grid_angle_deg=20), (6, 0, 0)) < 0.2
    narrow = A.ltc_shade((6, 0, 0), (0, 0, 1), (0, -1, 1), (0.8,) * 3,
                         _area(spread_deg=30))
    wide = A.ltc_shade((6, 0, 0), (0, 0, 1), (0, -1, 1), (0.8,) * 3, _area())
    assert narrow[0] < wide[0]
    assert A.portal_sampling_weight(_area(is_portal=True), (0, 0, 0),
                                    (0, 0, 1)) > 0
    assert A.portal_sampling_weight(_area(), (0, 0, 0), (0, 0, 1)) == 0.0
    point, normal, pdf = A.sample_area_light(_area(shape="ellipse"), 0.25, 0.5)
    assert pdf > 0 and abs(math.sqrt(sum(c * c for c in normal)) - 1) < 1e-9
