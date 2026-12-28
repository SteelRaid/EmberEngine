"""Wave26 AI SIM/TWIN proof: prompt->physics params (planets, materials,
wind, underwater, slow-mo, trace/confidence, live-world relative tweak)
+ digital twin (stream sync into EasyScene+physics body, alpha-beta
filter vs noisy truth, outlier/teleport, diff, physics predict vs
actual, anomaly/alarm, JSONL/CSV/roundtrip/stale).
12-panel contact PNG + JSON checks/data/candidate_rows (13 rows).
Run: python3 proof_wave26_twin.py
"""
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw

from ai_twin import (DigitalTwin, apply_prompt_to_world, parse_prompt,
                     simulate)
from physics import World
from scene_easy import EasyScene

PROOF = Path(__file__).resolve().parent / "proof"
W, H = 460, 300
checks, data, timings = {}, {}, {}
COL = [(240, 120, 60), (80, 180, 240), (120, 220, 120), (230, 200, 80)]


def panel(d, idx, title):
    ox, oy = (idx % 3) * W, (idx // 3) * H
    d.rectangle([ox, oy, ox + W - 1, oy + H - 1], outline=(90, 90, 90))
    d.text((ox + 10, oy + 8), title, fill=(255, 255, 255))
    return ox, oy


def note(d, ox, oy, s):
    d.text((ox + 10, oy + H - 22), s[:72], fill=(200, 200, 200))


def series(d, ox, oy, runs, xr, yr):
    """runs: [(points[(x,y)], colour)] plotted in panel axes."""
    for pts, colour in runs:
        px = [(ox + 25 + (x - xr[0]) / (xr[1] - xr[0]) * (W - 45),
               oy + H - 35 - (y - yr[0]) / (yr[1] - yr[0]) * (H - 75))
              for x, y in pts]
        if len(px) > 1:
            d.line(px, fill=colour, width=2)
        for x, y in px[::max(1, len(px) // 25)]:
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=colour)


def bars(d, ox, oy, values, labels):
    top = max(values) or 1.0
    bw = (W - 60) / max(1, len(values))
    for i, (v, lab) in enumerate(zip(values, labels)):
        x = ox + 30 + i * bw
        h = (H - 110) * v / top
        d.rectangle([x, oy + H - 45 - h, x + bw - 8, oy + H - 45],
                    fill=COL[i % len(COL)])
        d.text((x, oy + H - 40), lab[:9], fill=(255, 255, 255))
        d.text((x, oy + H - 58 - h), f"{v:.2g}", fill=(255, 255, 255))


def zrun(result, name):
    return [(f["t"], f["bodies"][name][2]) for f in result["frames"]]


def main():
    t_all = time.perf_counter()
    img = Image.new("RGB", (3 * W, 4 * H), (18, 18, 22))
    d = ImageDraw.Draw(img)

    # 1 moon vs earth fall -------------------------------------------------
    t0 = time.perf_counter()
    moon = simulate("rubber ball dropped from 5 metres on the moon", 3)
    earth = simulate("rubber ball dropped from 5 metres", 3)
    timings["sim_moon_earth_s"] = round(time.perf_counter() - t0, 3)
    data["moon_vs_earth"] = {"moon": moon["metrics"]["ball"],
                             "earth": earth["metrics"]["ball"],
                             "gravity": moon["params"]["gravity"]}
    checks["prompt_planet_gravity"] = (
        moon["params"]["gravity"] == [0.0, 0.0, -1.62]
        and moon["metrics"]["ball"]["first_impact_t"]
        > 2 * earth["metrics"]["ball"]["first_impact_t"])
    ox, oy = panel(d, 0, "1 prompt gravity: moon (orange) vs earth z(t)")
    series(d, ox, oy, [(zrun(moon, "ball"), COL[0]),
                       (zrun(earth, "ball"), COL[1])], (0, 3), (0, 5.5))
    note(d, ox, oy, f"impact moon {moon['metrics']['ball']['first_impact_t']}s "
                    f"earth {earth['metrics']['ball']['first_impact_t']}s")

    # 2 bouncy vs dead + material -----------------------------------------
    bouncy = simulate("very bouncy rubber ball dropped from 4 metres", 7)
    dead = simulate("no bounce brick dropped from 4 metres", 4)
    data["bounce"] = {"bouncy": bouncy["metrics"]["ball"],
                      "dead": dead["metrics"]["brick"]}
    checks["prompt_material_bounce"] = (
        bouncy["metrics"]["ball"]["bounces"] >= 3
        and dead["metrics"]["brick"]["bounces"] <= 1
        and parse_prompt("steel crate").bodies[0].mass == 12.0)
    ox, oy = panel(d, 1, "2 material/bounce: rubber vs no-bounce brick")
    series(d, ox, oy, [(zrun(bouncy, "ball"), COL[0]),
                       (zrun(dead, "brick"), COL[1])], (0, 7), (0, 4.5))
    note(d, ox, oy, f"bounces {bouncy['metrics']['ball']['bounces']} vs "
                    f"{dead['metrics']['brick']['bounces']}")

    # 3 wind drift feather vs steel ----------------------------------------
    feather = simulate("feather dropped from 4 metres, strong wind from "
                       "the west", 3)
    steel = simulate("steel ball dropped from 4 metres, strong wind from "
                     "the west", 3)
    data["wind"] = {"wind": feather["params"]["wind"],
                    "feather_drift": feather["metrics"]["feather"]["drift_x"],
                    "steel_drift": steel["metrics"]["ball"]["drift_x"]}
    checks["prompt_wind_drift"] = (
        feather["params"]["wind"] == [9.0, 0.0, 0.0]
        and data["wind"]["feather_drift"] > 5 * data["wind"]["steel_drift"])
    ox, oy = panel(d, 2, "3 wind from west: feather x(t) vs steel")
    series(d, ox, oy, [
        ([(f["t"], f["bodies"]["feather"][0]) for f in feather["frames"]], COL[0]),
        ([(f["t"], f["bodies"]["ball"][0]) for f in steel["frames"]], COL[1])],
        (0, 3), (0, 11))
    note(d, ox, oy, f"drift feather {data['wind']['feather_drift']}m "
                    f"steel {data['wind']['steel_drift']}m")

    # 4 underwater + slow motion -------------------------------------------
    uw = simulate("ball dropped from 4 metres underwater", 2)
    air = simulate("ball dropped from 4 metres", 2)
    slow = simulate("ball dropped from 4 metres in slow motion", 2)
    # compare before air impact (air rebounds above uw by 2 s): z at 0.8 s
    # + first-impact times
    z08 = lambda r: r["frames"][48]["bodies"]["ball"][2]
    data["env"] = {"underwater_z0.8s": z08(uw), "air_z0.8s": z08(air),
                   "slowmo_z2s": slow["metrics"]["ball"]["final"][2],
                   "uw_first_impact": uw["metrics"]["ball"]["first_impact_t"],
                   "air_first_impact": air["metrics"]["ball"]["first_impact_t"]}
    checks["prompt_underwater_slowmo"] = (
        z08(uw) > z08(air) + 1.0
        and (uw["metrics"]["ball"]["first_impact_t"] or 99)
        > air["metrics"]["ball"]["first_impact_t"]
        and slow["params"]["timescale"] == 0.25
        and slow["metrics"]["ball"]["final"][2] > 2.5)
    ox, oy = panel(d, 3, "4 underwater (orange) / slow-mo / air z(t)")
    series(d, ox, oy, [(zrun(uw, "ball"), COL[0]), (zrun(slow, "ball"), COL[2]),
                       (zrun(air, "ball"), COL[1])], (0, 2), (0, 4.5))
    note(d, ox, oy, f"z@0.8s uw {data['env']['underwater_z0.8s']} "
                    f"air {data['env']['air_z0.8s']} slow z@2s {data['env']['slowmo_z2s']}")

    # 5 trace / confidence / explicit numbers / relative tweak -------------
    prompts = ["very bouncy rubber ball on the moon, wind 12 m/s from the west",
               "five steel crates on mars", "quantum banana smoothie"]
    parsed = [parse_prompt(q) for q in prompts]
    world = World()
    world.ball((0, 0, 3), name="ball", bounciness=0.4, mass=1.0)
    diff = apply_prompt_to_world(world, "make it bouncier and heavier on mars")
    data["parse"] = [{"prompt": q, "confidence": p.confidence,
                      "unparsed": p.unparsed, "trace": p.trace}
                     for q, p in zip(prompts, parsed)]
    data["relative_diff"] = diff
    checks["prompt_trace_confidence"] = (
        parsed[0].confidence == 1.0 and parsed[0].wind == (12.0, 0.0, 0.0)
        and parsed[1].bodies[0].count == 5
        and parsed[2].confidence == 0.0 and "banana" in parsed[2].unparsed)
    checks["prompt_relative_live_world"] = (
        world.gravity[2] == -3.71
        and abs(world.bodies[0].bounciness - 0.5) < 1e-9
        and world.bodies[0].mass == 2.0)
    ox, oy = panel(d, 4, "5 parse confidence (gibberish = 0, no invention)")
    bars(d, ox, oy, [p.confidence for p in parsed],
         ["full", "count", "gibberish"])
    note(d, ox, oy, "relative: mars g, bounce .4->.5, mass 1->2 kg")

    # 6 twin stream sync into EasyScene + physics body ----------------------
    t0 = time.perf_counter()
    scene, pworld = EasyScene(), World()
    twin = DigitalTwin(scene=scene, world=pworld)
    twin.add_entity("drone", at=(0, 0, 2))
    path = []
    for i in range(120):
        t = i / 20
        twin.ingest({"t": t, "entity": "drone",
                     "position": [t, 0.5 * math.sin(t), 2 - 0.2 * t],
                     "sensors": {"temperature": 20 + 6 * t},
                     "received_t": t + 0.02})
        path.append((twin.entities["drone"]["position"][0],
                     twin.entities["drone"]["position"][2]))
    timings["twin_stream_120_s"] = round(time.perf_counter() - t0, 3)
    spec = [s for s in scene._specs if s["name"] == "drone"][0]
    data["twin_sync"] = {"entity": twin.entities["drone"]["position"],
                         "scene_spec_at": spec["at"],
                         "body": list(pworld.bodies[0].position),
                         "scene_bounds_center": scene.bounds()["center"],
                         "colour": twin.scene_spec["items"][0].get("color"),
                         "metrics": twin.metrics()}
    checks["twin_stream_scene_sync"] = (
        abs(spec["at"][0] - 5.95) < 0.1
        and abs(pworld.bodies[0].position[0] - spec["at"][0]) < 1e-6
        and twin.counters["accepted"] == 120
        and "color" in twin.scene_spec["items"][0])
    ox, oy = panel(d, 5, "6 twin stream 120 samples: drone x-z path in scene")
    series(d, ox, oy, [(path, COL[2])], (0, 6.5), (0.5, 2.5))
    note(d, ox, oy, f"scene at x={spec['at'][0]:.2f} body synced, "
                    f"latency {twin.metrics()['mean_latency_s']}s")

    # 7 alpha-beta filter vs noisy truth -------------------------------------
    rng = random.Random(7)
    ft = DigitalTwin(alpha=0.4, beta=0.1, max_jump=None)
    ft.add_entity("tag", at=(0, 0, 1))
    raw_pts, filt_pts, raw_err, filt_err = [], [], 0.0, 0.0
    for i in range(200):
        t, truth = i * 0.05, i * 0.05
        noisy = truth + rng.gauss(0, 0.15)
        ft.ingest({"t": t, "entity": "tag",
                   "position": [noisy, rng.gauss(0, 0.15), 1]})
        raw_pts.append((t, noisy))
        filt_pts.append((t, ft.entities["tag"]["position"][0]))
        if i > 20:
            raw_err += (noisy - truth) ** 2
            filt_err += (filt_pts[-1][1] - truth) ** 2
    n = 179
    data["filter"] = {"raw_rmse": round(math.sqrt(raw_err / n), 4),
                      "filtered_rmse": round(math.sqrt(filt_err / n), 4)}
    checks["twin_filter_beats_raw"] = (
        data["filter"]["filtered_rmse"] < 0.8 * data["filter"]["raw_rmse"])
    ox, oy = panel(d, 6, "7 noisy sensor (blue) vs alpha-beta filtered")
    series(d, ox, oy, [(raw_pts, COL[1]), (filt_pts, COL[0]),
                       ([(0, 0), (10, 10)], COL[2])], (0, 10), (0, 10))
    note(d, ox, oy, f"RMSE raw {data['filter']['raw_rmse']} -> "
                    f"filtered {data['filter']['filtered_rmse']} m")

    # 8 outlier rejection + teleport -----------------------------------------
    ot = DigitalTwin()
    ot.add_entity("drone", at=(0, 0, 2))
    xs = []
    for i in range(10):
        ot.ingest({"t": i * 0.1, "entity": "drone", "position": [i * 0.1, 0, 2]})
        xs.append((i * 0.1, ot.entities["drone"]["position"][0]))
    ot.ingest({"t": 1.0, "entity": "drone", "position": [50, 50, 2]})
    xs.append((1.0, ot.entities["drone"]["position"][0]))
    for k in range(3):
        ot.ingest({"t": 1.1 + k * 0.1, "entity": "drone",
                   "position": [50 + k * 0.1, 50, 2]})
        xs.append((1.1 + k * 0.1, ot.entities["drone"]["position"][0]))
    data["outlier"] = {"counters": ot.counters, "final_x": xs[-1][1]}
    checks["twin_outlier_teleport"] = (
        ot.counters["outliers"] >= 1 and ot.counters["teleports"] == 1
        and xs[-1][1] > 49 and xs[10][1] < 2)
    ox, oy = panel(d, 7, "8 lone spike held, sustained teleport accepted x(t)")
    series(d, ox, oy, [(xs, COL[3])], (0, 1.4), (0, 55))
    note(d, ox, oy, f"outliers {ot.counters['outliers']} "
                    f"teleports {ot.counters['teleports']}")

    # 9 diff ------------------------------------------------------------------
    dtwin = DigitalTwin(alpha=1.0, beta=0.0)
    dtwin.add_entity("drone", at=(0, 0, 2))
    dtwin.ingest({"t": 0, "entity": "drone", "position": [0, 0, 2],
                  "sensors": {"temperature": 20}})
    snap = dtwin.snapshot()
    dtwin.ingest({"t": 1, "entity": "drone", "position": [1, 0.5, 2],
                  "sensors": {"temperature": 40}})
    ddiff = dtwin.diff_since(snap)
    data["diff"] = ddiff
    checks["twin_diff"] = (
        abs(ddiff["changed"]["drone"]["position"]["distance"]
            - math.sqrt(1.25)) < 0.01
        and "sensor.temperature" in ddiff["changed"]["drone"])
    ox, oy = panel(d, 8, "9 snapshot diff: position distance / temp delta")
    bars(d, ox, oy, [ddiff["changed"]["drone"]["position"]["distance"],
                     ddiff["changed"]["drone"]["sensor.temperature"]["delta"]],
         ["dist m", "temp C"])
    note(d, ox, oy, "field-level from/to/delta in JSON")

    # 10 predict physics vs actual --------------------------------------------
    pscene, pworld2 = EasyScene(), World()
    pt = DigitalTwin(scene=pscene, world=pworld2)
    pt.add_entity("drone", at=(0, 0, 3))
    pt.ingest({"t": 0, "entity": "drone", "position": [0, 0, 3],
               "velocity": [1.0, 0, 0]})
    pred = pt.predict(1.2)["entities"]["drone"]
    actual_path = []
    for i in range(72):
        pworld2.step(1.2 / 72, substeps=2)
        actual_path.append((pworld2.bodies[0].position[0],
                            pworld2.bodies[0].position[2]))
    actual = list(pworld2.bodies[0].position)
    err = math.dist(pred["position"], actual)
    data["predict"] = {"pred": pred, "actual": actual, "error_m": round(err, 5),
                       "uncertainty_3s": pt.predict(3)["entities"]["drone"]
                       ["uncertainty_m"]}
    checks["twin_predict_physics"] = (
        pred["method"] == "physics_clone" and err < 0.05
        and data["predict"]["uncertainty_3s"] > pred["uncertainty_m"])
    ox, oy = panel(d, 9, "10 predict 1.2s (orange dot) vs actual bounce path")
    series(d, ox, oy, [(actual_path, COL[1]),
                       ([(pred["position"][0], pred["position"][2])], COL[0])],
           (0, 1.6), (0, 3.5))
    note(d, ox, oy, f"predict error {err:.4f} m, "
                    f"uncertainty {pred['uncertainty_m']} m")

    # 11 anomaly + temperature alarm -------------------------------------------
    at = DigitalTwin(max_jump=10)
    at.add_entity("oven", at=(0, 0, 1))
    for i in range(20):
        at.ingest({"t": i * 0.1, "entity": "oven", "position": [i * 0.01, 0, 1]})
    at.ingest({"t": 2.0, "entity": "oven", "position": [1.5, 0, 1],
               "sensors": {"temperature": 80}})
    data["alarms"] = at.alarms
    data["residuals"] = at.metrics()
    checks["twin_anomaly_alarm"] = (
        {a["kind"] for a in at.alarms}
        == {"residual_anomaly", "temperature_high"})
    ox, oy = panel(d, 10, "11 residual anomaly + temperature alarm")
    bars(d, ox, oy, [at.metrics()["residual_rmse_m"] or 0,
                     at.counters["anomalies"], len(at.alarms)],
         ["rmse", "anomalies", "alarms"])
    note(d, ox, oy, f"alarms {[a['kind'] for a in at.alarms]}")

    # 12 JSONL/CSV/roundtrip/stale/interpolate ---------------------------------
    rt = DigitalTwin()
    rt.ingest_jsonl("\n".join(json.dumps(
        {"t": i * 0.1, "entity": "a", "position": [i * 0.1, 0, 1]})
        for i in range(10)))
    rt.ingest_csv("t,entity,x,y,z,temperature\n0,b,0,0,1,20\n0.1,b,0.1,0,1,25\n")
    back = DigitalTwin.from_dict(json.loads(json.dumps(rt.to_dict())))
    mid = rt.interpolate(0.45)["entities"]["a"]["position"][0]
    data["io"] = {"entities": sorted(rt.entities), "interp_x_0.45": mid,
                  "stale_at_100": rt.stale_entities(100),
                  "checksum": rt.to_dict()["checksum"]}
    checks["twin_io_roundtrip_stale"] = (
        back.snapshot() == rt.snapshot() and abs(mid - 0.45) < 0.05
        and rt.stale_entities(100) == ["a", "b"])
    ox, oy = panel(d, 11, "12 JSONL+CSV ingest, roundtrip, stale, interp")
    bars(d, ox, oy, [rt.counters["accepted"], len(rt.entities),
                     len(rt.stale_entities(100))],
         ["accepted", "entities", "stale"])
    note(d, ox, oy, f"interp x@0.45={mid:.3f} checksum {data['io']['checksum']}")

    PROOF.mkdir(exist_ok=True)
    img.save(PROOF / "wave26_twin.png")
    out = {"wave": "wave26_twin", "checks": checks,
           "all_checks": all(checks.values()) and len(checks) == 13,
           "data": data, "timings_s": timings,
           "total_s": round(time.perf_counter() - t_all, 3),
           "candidate_rows": [
               "AI sim control / prompt planet gravity",
               "AI sim control / prompt material bounce",
               "AI sim control / prompt wind drift",
               "AI sim control / prompt underwater slowmo",
               "AI sim control / prompt trace confidence",
               "AI sim control / prompt relative live world",
               "Digital twin / stream scene sync",
               "Digital twin / filter beats raw",
               "Digital twin / outlier teleport",
               "Digital twin / diff",
               "Digital twin / predict physics",
               "Digital twin / anomaly alarm",
               "Digital twin / io roundtrip stale"]}
    (PROOF / "wave26_twin.json").write_text(json.dumps(out, indent=2,
                                                       default=str))
    print(json.dumps({"all_checks": out["all_checks"], "checks": checks,
                      "total_s": out["total_s"]}, indent=2))


if __name__ == "__main__":
    main()
