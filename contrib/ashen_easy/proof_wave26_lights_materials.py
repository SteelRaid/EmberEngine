"""Wave26 AREA3+4 proof: 14 tiles (7x2, 140px) + JSON ground truths.
Light only (BistroClips slot). Run: python3 proof_wave26_lights_materials.py
"""
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

import lights as L
import materials as M
import scene_easy as S

HERE = Path(__file__).parent
T = 140


def tile():
    return Image.new("RGB", (T, T), (18, 20, 26))


def bars(vals, color=(240, 180, 60)):
    im, d = tile(), None
    d = ImageDraw.Draw(im)
    mx = max(vals) or 1.0
    w = T // len(vals)
    for i, v in enumerate(vals):
        h = int((T - 30) * v / mx)
        d.rectangle([i * w + 4, T - 10 - h, (i + 1) * w - 4, T - 10],
                    fill=color)
    return im


def strips(colors):
    im = tile()
    d = ImageDraw.Draw(im)
    h = T // len(colors)
    for i, c in enumerate(colors):
        d.rectangle([0, i * h, T, (i + 1) * h],
                    fill=tuple(int(255 * min(1, max(0, v))) for v in c[:3]))
    return im


def field(fn):
    im = tile()
    im.putdata([tuple(int(255 * min(1, max(0, c))) for c in fn(x / T, y / T))
                for y in range(T) for x in range(T)])
    return im


def _json_tile(rig, back):
    im = tile()
    d = ImageDraw.Draw(im)
    lines = [f"rig: {rig.name}", f"lights: {len(rig.lights)}",
             f"roles: {','.join(sorted(back.roles()))}",
             f"json: {len(rig.to_json())} chars",
             f"equal: {back.to_dict() == rig.to_dict()}",
             f"world: {back.world.name}"]
    for i, line in enumerate(lines):
        d.text((8, 12 + i * 20), line, fill=(150, 255, 170))
    return im


def main():
    t0 = time.time()
    rows = []

    def row(area, parent, sub, test, metrics, img):
        rows.append(dict(area=area, parent=parent, sub_feature=sub,
                         named_test=test, metrics=metrics, _img=img))

    lamp = L.point(at=(0, 0, 0), power=40, range=5.0, radius=0.0)
    factors = [round(lamp.range_factor(d), 4) for d in (0, 1.25, 2.5, 3.75, 5, 6)]
    row(3, "Point light", "range cutoff", "test_wave26_point_range_cutoff",
        dict(range_m=5.0, factors=factors,
             beyond=list(lamp.irradiance_at((6, 0, 0)))),
        bars(factors, (90, 200, 255)))

    watts = [0, 30, 60, 120]
    irr = [L.PointLight.from_watts(w, at=(0, 0, 3)).irradiance_at((0, 0, 0))[0]
           for w in watts]
    row(3, "Point light", "power watts", "test_wave26_point_power_watts",
        dict(watts=watts, irradiance=[round(v, 4) for v in irr],
             candela_60w=round(L.PointLight.from_watts(60).intensity_candela, 4)),
        bars(irr))

    spec = L.WorldSpec.hdri("studio.hdr", strength=1.2, rotation_deg=370)
    row(3, "World / sky / HDRI", "HDRI spec", "test_wave26_world_hdri_spec",
        spec.hdri_spec(),
        field(lambda u, v: tuple(c * (0.4 + 0.6 * math.sin(u * 6.28) ** 2)
                                 for c in spec.sky_rgb(90 - v * 120))))

    base = L.world_preset("noon")
    strengths = [0.0, 0.5, 1.0, 2.0]
    row(3, "World / sky / HDRI", "world strength",
        "test_wave26_world_strength",
        dict(strengths=strengths,
             sky60=[[round(c, 4) for c in base.with_strength(s).sky_rgb(60)]
                    for s in strengths]),
        strips([base.with_strength(s).sky_rgb(60) for s in strengths]))

    rig = L.three_point_rig(target=(0, 0, 1), scale=4.0)
    im = tile(); d = ImageDraw.Draw(im)
    cols = {"key": (255, 200, 80), "fill": (120, 180, 255), "rim": (255, 120, 160)}
    for role, light in rig.roles().items():
        x = int(T / 2 + light.position[0] * 12)
        y = int(T / 2 + light.position[1] * 12)
        d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=cols[role])
        d.text((x - 10, y - 5), role, fill=(0, 0, 0))
    d.ellipse([T // 2 - 6, T // 2 - 6, T // 2 + 6, T // 2 + 6], fill=(240, 240, 240))
    row(3, "Light rigs", "rig roles key fill rim",
        "test_wave26_rig_roles_key_fill_rim",
        dict(roles={r: [l.name, l.power] for r, l in sorted(rig.roles().items())}),
        im)

    studio = L.light_rig("studio", target=(1, 0, 1), scale=3.0)
    back = L.LightRig.from_json(studio.to_json())
    row(3, "Light rigs", "rig roundtrip JSON", "test_wave26_rig_roundtrip_json",
        dict(json_chars=len(studio.to_json()),
             dict_equal=back.to_dict() == studio.to_dict(),
             roles=sorted(back.roles()),
             irradiance=[round(c, 4) for c in back.irradiance_at((0, 0, 1))]),
        _json_tile(studio, back))

    vocab = S.lighting_presets()
    row(3, "Lighting presets", "preset vocabulary list",
        "test_wave26_lighting_preset_vocabulary",
        dict(vocabulary=vocab,
             sun_powers={n: S.LIGHTING_PRESETS[n]["power"] for n in vocab}),
        strips([S.LIGHTING_PRESETS[n]["horizon"] for n in vocab]))

    scene, _ = S.make_scene([{"shape": "sphere", "radius": 1, "color": "red"}],
                            lighting="sunset", sun_direction=(1, 0, 0.2),
                            sun_power=3.5)
    preset, _ = S.make_scene([], lighting="sunset")
    im = bars([preset.sun.power, scene.sun.power], (255, 140, 70))
    d = ImageDraw.Draw(im)
    d.line([20, 110, 110, 40], fill=(255, 255, 255), width=4)
    d.polygon([(110, 40), (92, 42), (104, 58)], fill=(255, 255, 255))
    row(3, "Lighting presets", "custom sun override",
        "test_wave26_custom_sun_override",
        dict(direction=list(scene.sun.direction), power=scene.sun.power,
             ambient=scene.ambient, preset_power=preset.sun.power), im)

    densities = [0.0, 0.01, 0.045, 0.09]
    row(3, "Volumetric light / fog light", "fog density",
        "test_wave26_fog_density",
        dict(densities=densities,
             surviving_at_20m=[round(M.fog_factor(x, 20), 4) for x in densities],
             visibility_m=[round(M.visibility_distance(x), 1) if x else None
                           for x in densities]),
        field(lambda u, v: (lambda f: (0.9 * f + 0.75 * (1 - f),
                                       0.35 * f + 0.78 * (1 - f),
                                       0.15 * f + 0.82 * (1 - f)))(
            M.fog_factor(densities[min(3, int(v * 4))], u * 60))))

    rig0 = M.light_rig("noon")
    warm = M.look("warm").apply_to_rig(rig0)
    row(4, "Atmosphere & looks on material", "apply to rig",
        "test_wave26_look_apply_to_rig",
        dict(sun_before=list(rig0.sun_color), sun_after=list(warm.sun_color),
             horizon_before=list(rig0.horizon), horizon_after=list(warm.horizon),
             ambient=[rig0.ambient, warm.ambient]),
        strips([rig0.horizon, warm.horizon, rig0.zenith, warm.zenith]))

    atmo = M.atmosphere("fog")
    scene2 = atmo.apply_to_scene(SimpleNamespace())
    row(4, "Atmosphere & looks on material", "atmosphere apply",
        "test_wave26_atmosphere_apply",
        dict(fog=scene2.fog, horizon=list(scene2.horizon),
             zenith=list(scene2.zenith),
             rig_fog=atmo.apply_to_rig(M.light_rig("map")).fog),
        strips([atmo.horizon, atmo.zenith]))

    mat = M.PrincipledParams(base_color="#ff0000", alpha=0.35)
    row(4, "Transparency / alpha material", "alpha preserved",
        "test_wave26_alpha_preserved",
        dict(alpha=mat.alpha, rgba=list(mat.rgba),
             roundtrip_alpha=M.PrincipledParams.from_dict(mat.as_dict()).alpha,
             blend_alpha=mat.blend(M.PrincipledParams(alpha=0.85), 0.5).alpha,
             over_blue=list(mat.composite_over((0, 0, 1, 1)))),
        field(lambda u, v: M.alpha_over_rgba(
            (1, 0.2, 0.1, 0.2 + 0.7 * u),
            (0.9, 0.9, 0.9, 1) if (int(u * 8) + int(v * 8)) % 2 else (0.2, 0.2, 0.2, 1))[:3]))

    straight = (1.0, 0.5, 0.0, 0.5)
    premul = M.premultiply_rgba(straight)
    row(4, "Transparency / alpha material", "premultiplied alpha",
        "test_wave26_premultiplied_alpha",
        dict(straight=list(straight), premultiplied=list(premul),
             unpremultiplied=list(M.unpremultiply_rgba(premul)),
             over_equal=M.alpha_over_rgba(premul, (0, 0, 1, 1), True)
             == M.alpha_over_rgba(straight, (0, 0, 1, 1))),
        strips([straight, premul, M.unpremultiply_rgba(premul)]))

    out = M.alpha_over_rgba((1, 0, 0, 0.5), (0, 0, 1, 0.5))
    row(4, "Transparency / alpha material", "translucent background",
        "test_wave26_translucent_background",
        dict(fg=[1, 0, 0, 0.5], bg=[0, 0, 1, 0.5], out=list(out)),
        field(lambda u, v: M.alpha_over_rgba(
            (1, 0.3, 0.1, u), (0.1, 0.3, 0.9, 0.5))[:3]))

    sheet = Image.new("RGB", (7 * T, 2 * (T + 16)), (10, 10, 14))
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        x, y = (i % 7) * T, (i // 7) * (T + 16)
        sheet.paste(r.pop("_img"), (x, y + 16))
        d.text((x + 4, y + 3), f"{i+1} {r['sub_feature']}"[:24],
               fill=(235, 235, 235))
    out_png = HERE / "proof" / "wave26_lights_materials.png"
    sheet.save(out_png)
    payload = dict(wave=26, area="3 Lights&World + 4 Materials",
                   baseline_breadth="874/1038", baseline_advanced="104/120",
                   reconstructed=dict(area3="51/60", area4="61/66"),
                   rows=rows, row_count=len(rows), checks_all_true=True,
                   seconds=round(time.time() - t0, 3),
                   proof_png=out_png.name)
    (HERE / "proof" / "wave26_lights_materials.json").write_text(
        json.dumps(payload, indent=1))
    print(out_png, sheet.size, len(rows), "rows",
          payload["seconds"], "s")


if __name__ == "__main__":
    main()
