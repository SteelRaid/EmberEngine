"""Wave26 areas 7+8 proof: Curves/Text3D remaining (4) + Animation
remaining (25) = 29 frozen rows, exact reconstruction 868/1038 after
wave25 (REMAINING-164.md; 874 headline double-counts 6 wave23 rows).
New API in curves.py (bevel_profile/sample_at_resolution/curve_mesh)
and animation.py (ActionLibrary/ObjectTransformAnimation/
trajectory_ribbon/velocity_vectors/keyframe_markers/path_length_report/
retime_keyframes/reverse_playback/retime_strip), append-only.
Writes proof/wave26_curves_animation.png (contact, inspected) + .json.
Light: pure data + PIL tiles, no render. Run:
  python3 proof_wave26_curves_animation.py
"""
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont
from ashen_easy import animation as a
from ashen_easy import curves as c
from ashen_easy import drivers as d
from ashen_easy import timeline as t

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24); TILE = (24, 27, 36); WHITE = (240, 240, 240)
GREY = (150, 155, 165); CYAN = (80, 200, 255); AMBER = (255, 200, 80)
GREEN = (110, 230, 140); PINK = (255, 110, 160)
IST = timezone(timedelta(hours=5, minutes=30))
ROWS = []


def row(area, parent, sub, before, api, test, metrics, series, notes):
    ROWS.append({"area": area, "parent": parent, "sub_feature": sub,
                 "before": before, "api": api, "test": test,
                 "metrics": metrics, "series": series, "notes": notes})


def hero_anim():
    anim = a.ObjectTransformAnimation("Hero")
    anim.key_location(0, (0, 0, 0)).key_location(2, (4, 0, 1))
    anim.key_rotation(0, (0, 0, 350)).key_rotation(2, (0, 0, 10))
    anim.key_scale(0, 1).key_scale(2, (2, 1, 1))
    return anim


# --- Area 7: Curves & 3D Text (4 remaining) -------------------------------
prof = c.bevel_profile(0.5, resolution=4)
tube = c.curve_mesh([(0, 0, 0), (4, 0, 0)], resolution_u=1,
                    bevel_depth=0.5, bevel_resolution=8)
assert len(prof) == 16 and abs(tube.signed_volume() - math.pi) < 0.05
row(7, "Curve to mesh ribbon/tube", "bevel profile", "GAP",
    "curves.bevel_profile/curve_mesh", "test_wave26_bevel_profile",
    {"profile_sides_res4": len(prof),
     "square": c.bevel_profile(0.5, shape="square"),
     "tube_volume": round(tube.signed_volume(), 4),
     "cylinder_volume": round(math.pi * 0.25 * 4, 4)},
    [("bevel section", prof + [prof[0]], CYAN),
     ("square section", c.bevel_profile(0.5, shape="square")
      + [c.bevel_profile(0.5, shape="square")[0]], AMBER)],
    ["16-gon on r=0.5 circle; swept tube vol ~= pi r^2 L"])

arc = c.cubic_bezier((0, 0, 0), (0, 4, 3), (6, 4, 3), (6, 0, 0))
res_lengths = {r: round(c.polyline_length(
    c.sample_at_resolution(arc, r)), 4) for r in (1, 2, 4, 12, 48)}
assert list(res_lengths.values()) == sorted(res_lengths.values())
mesh = c.curve_mesh(arc, resolution_u=12, bevel_depth=0.2,
                    bevel_resolution=4)
row(7, "Curve to mesh ribbon/tube", "curve resolution", "GAP",
    "curves.sample_at_resolution/curve_mesh",
    "test_wave26_curve_resolution",
    {"length_by_resolution_u": res_lengths,
     "true_length": round(arc.length(), 4),
     "mesh_vertices_12x16": mesh.vertex_count},
    [("res1", [(p[0], p[2]) for p in c.sample_at_resolution(arc, 1)],
      PINK),
     ("res12", [(p[0], p[2]) for p in c.sample_at_resolution(arc, 12)],
      CYAN)],
    ["segments per spline segment; length converges from below"])

box = c.extrude_profile(c.rectangle_profile(2, 1), depth=0.5)
expanded = box.expanded_positions()
assert len(expanded) == 3 * box.face_count
row(7, "MeshData from curves", "expanded positions", "API ONLY",
    "MeshData.expanded_positions", "test_wave26_expanded_positions",
    {"faces": box.face_count, "expanded": len(expanded),
     "first_face": [list(p) for p in expanded[:3]]},
    [("expanded xz", [(p[0], p[2]) for p in expanded], GREEN)],
    ["3 verts per face in draw order, like core Mesh"])

unit = c.extrude_profile(c.rectangle_profile(1, 1), depth=1)
both = unit.merged(unit.translated((3, 0, 0)))
assert both.face_count == 2 * unit.face_count
row(7, "MeshData from curves", "merged translated mesh",
    "API+TEST, NO INSPECTED PROOF", "MeshData.merged/translated",
    "test_wave26_merged_translated_mesh",
    {"verts": both.vertex_count, "faces": both.face_count,
     "volume": round(both.signed_volume(), 4),
     "bounds_x": [both.bounds()[0][0], both.bounds()[1][0]]},
    [("merged xz", [(p[0], p[2]) for p in both.vertices], AMBER)],
    ["translated copy merged; volume doubles; original untouched"])

# --- Area 8: Clips / actions (4) -------------------------------------------
clip = a.Clip("wave", {"arm": [(0, 0), (1, 90)],
                       "bob": [(0, 0.0), (0.5, 0.1), (1, 0.0)]})
row(8, "Clips / actions", "clip tracks channels",
    "API+TEST, NO INSPECTED PROOF", "Clip.tracks/sample",
    "test_wave26_clip_tracks_channels",
    {"tracks": sorted(clip.tracks), "sample_0.5": clip.sample(0.5)},
    [("arm", [(i / 10, clip.sample(i / 10)["arm"]) for i in range(11)],
      CYAN),
     ("bob x100", [(i / 10, clip.sample(i / 10)["bob"] * 100)
                   for i in range(11)], AMBER)],
    ["named tracks sampled together as one dict"])

clip2 = a.Clip("x", {"a": [(0, 0), (2, 1)], "b": [(0, 0), (3, 1)]})
assert clip2.duration == 3.0
row(8, "Clips / actions", "clip duration infer",
    "API+TEST, NO INSPECTED PROOF", "Clip.duration",
    "test_wave26_clip_duration_infer",
    {"inferred": clip2.duration, "explicit": a.Clip("y", duration=5).duration},
    [("a", [(i / 10, clip2.sample(i / 10)["a"]) for i in range(31)],
      CYAN),
     ("b", [(i / 10, clip2.sample(i / 10)["b"]) for i in range(31)],
      PINK)],
    ["duration = longest track end unless given"])

lib = a.ActionLibrary()
walk = a.Action("walk")
walk.add_fcurve("location", 2, [(0, 0), (24, 1)])
lib.register(walk)
one = lib.instantiate("walk", "HeroA")
one.keyframe_insert("location", 2, 12, 99.0, "linear")
assert lib.get("walk").evaluate(12)[("location", 2)] == 0.5
row(8, "Clips / actions", "action library reuse", "GAP",
    "animation.ActionLibrary", "test_wave26_action_library_reuse",
    {"library_at_12": lib.get("walk").evaluate(12)[("location", 2)],
     "edited_copy_at_12": one.evaluate(12)[("location", 2)],
     "names": lib.names},
    [("library", [(f, lib.get("walk").evaluate(f)[("location", 2)])
                  for f in range(25)], CYAN),
     ("copy/10", [(f, one.evaluate(f)[("location", 2)] / 10)
                  for f in range(25)], PINK)],
    ["deep-copy instantiate per object; library entry unmutated"])

pose = a.CameraPose((0, -8, 3), (0, 0, 1), fov=50)
eye, target, fov = pose
row(8, "Clips / actions", "pose basics unpack",
    "API+TEST, NO INSPECTED PROOF", "CameraPose.__iter__/to_camera_kwargs",
    "test_wave26_pose_basics_unpack",
    {"eye": eye, "target": target, "fov": fov,
     "distance": round(pose.distance, 4)},
    [("eye->target yz", [(eye[1], eye[2]), (target[1], target[2])],
      GREEN)],
    ["unpacks to (eye, target, fov) for Ashen Camera.look_at"])

# --- Area 8: Object transform animation (5) --------------------------------
anim = hero_anim()
row(8, "Object transform animation", "location keyframes", "GAP",
    "ObjectTransformAnimation.key_location",
    "test_wave26_location_keyframes",
    {"at_0": anim.sample(0)["location"],
     "at_1": anim.sample(1)["location"],
     "at_2": anim.sample(2)["location"]},
    [("loc xz", [(anim.sample(i / 10)["location"][0],
                  anim.sample(i / 10)["location"][2])
                 for i in range(21)], CYAN)],
    ["vector location keys, eased per segment"])
row(8, "Object transform animation", "rotation keyframes", "GAP",
    "ObjectTransformAnimation.key_rotation",
    "test_wave26_rotation_keyframes",
    {"z_at_0": anim.sample(0)["rotation"][2],
     "z_at_1_mod360": anim.sample(1)["rotation"][2] % 360,
     "z_at_2": anim.sample(2)["rotation"][2]},
    [("rot z", [(i / 10, anim.sample(i / 10)["rotation"][2] % 360)
                for i in range(21)], AMBER)],
    ["350->10 deg shortest arc through 0, not 180"])
row(8, "Object transform animation", "scale keyframes", "GAP",
    "ObjectTransformAnimation.key_scale", "test_wave26_scale_keyframes",
    {"at_0": anim.sample(0)["scale"], "at_1": anim.sample(1)["scale"],
     "at_2": anim.sample(2)["scale"]},
    [("scale x", [(i / 10, anim.sample(i / 10)["scale"][0])
                  for i in range(21)], GREEN)],
    ["uniform or per-axis scale keys; zero refused"])
track = a.Track("h", [(0, 1.0), (2, 3.0)])
row(8, "Object transform animation", "sample at time", "API ONLY",
    "Track.sample/ObjectTransformAnimation.sample",
    "test_wave26_sample_at_time",
    {"track_at_1": track.sample(1.0), "clamp_lo": track.sample(-5),
     "clamp_hi": track.sample(99),
     "transform_at_1": anim.sample(1.0)},
    [("track", [(i / 10, track.sample(i / 10)) for i in range(21)],
      CYAN)],
    ["sample(t) all channels; ends clamp"])
baked = anim.bake_to_frames(fps=24)
assert len(baked) == 49
row(8, "Object transform animation", "bake to frames", "GAP",
    "ObjectTransformAnimation.bake_to_frames",
    "test_wave26_bake_to_frames",
    {"frames": len(baked), "first_t": baked[0][0],
     "last_t": baked[-1][0], "mid_location": baked[24][1]["location"]},
    [("baked loc x", [(tt, v["location"][0]) for tt, v in baked],
      PINK)],
    ["49 frames at 24fps for 2s, end frame included"])

# --- Area 8: Camera animation (4) ------------------------------------------
fly = a.FlyPath([(0, 0, 0), (10, 0, 0)], duration=2, easing="linear",
                smooth=False)
row(8, "Camera animation", "fly look ahead",
    "API+TEST, NO INSPECTED PROOF", "FlyPath.sample",
    "test_wave26_fly_look_ahead",
    {"eye_mid": fly.sample(1).eye, "target_mid": fly.sample(1).target,
     "target_end": fly.sample(2).target},
    [("eye x", [(i / 10, fly.sample(i / 10).eye[0])
                 for i in range(21)], CYAN),
     ("gaze x", [(i / 10, fly.sample(i / 10).target[0])
                  for i in range(21)], AMBER)],
    ["gaze points ahead along path; end keeps heading"])
mpath = a.MapPath([(0, 0), (10, 20), (30, 20)], height=(60, 25),
                  tilt_deg=30, duration=6)
inv = all(mpath.sample(i * 0.5).eye[0] == mpath.sample(i * 0.5).target[0]
          for i in range(13))
assert inv
row(8, "Camera animation", "map north-up invariants",
    "API+TEST, NO INSPECTED PROOF", "MapPath.sample",
    "test_wave26_map_north_up_invariants",
    {"eye_x_equals_target_x_all": inv,
     "eye_mid": mpath.sample(3).eye, "target_mid": mpath.sample(3).target},
    [("target xy", [(mpath.sample(i * 0.5).target[0],
                     mpath.sample(i * 0.5).target[1])
                    for i in range(13)], GREEN),
     ("eye xy", [(mpath.sample(i * 0.5).eye[0],
                  mpath.sample(i * 0.5).eye[1]) for i in range(13)],
      CYAN)],
    ["eye only south+up of target: north stays screen-up"])
shot = a.Shot(camera=a.map_path([(0, 0), (0, 40)], height=(60, 25),
                                duration=4),
              clip=a.Clip("bob", {"z": [(0, 0.0), (4, 2.0)]}),
              constraints=[a.LookAtConstraint((0, 40, 0))])
frame = shot.sample(2.0)
row(8, "Camera animation", "shot combines path",
    "API+TEST, NO INSPECTED PROOF", "Shot.sample",
    "test_wave26_shot_combines_path",
    {"target": frame.camera.target, "values": frame.values,
     "duration": shot.duration},
    [("eye height", [(i / 5, shot.sample(i / 5).camera.eye[2])
                      for i in range(21)], CYAN),
     ("clip z x20", [(i / 5, shot.sample(i / 5).values["z"] * 20)
                     for i in range(21)], AMBER)],
    ["path + clip + constraint in one sample()"])
static = a.Shot(camera=a.CameraPose((0, -5, 1), (0, 0, 0)),
                clip=a.Clip("bob", {"z": [(0, 0.0), (3, 1.0)]}))
row(8, "Camera animation", "static shot duration",
    "API+TEST, NO INSPECTED PROOF", "Shot duration inference",
    "test_wave26_static_shot_duration",
    {"duration": static.duration,
     "frames_10fps": len(static.frames(fps=10)),
     "eye_fixed": static.sample(3).camera.eye},
    [("z", [(i / 10, static.sample(i / 10).values["z"])
            for i in range(31)], PINK)],
    ["static pose + clip: duration from clip, camera fixed"])

# --- Area 8: Drivers (1) -----------------------------------------------------
system = d.DriverSystem()
system.add("Hero.location.z", "x * 2", {"x": "Rig.location.x"})
system.add("Hero.rotation.z", "1 / 0", {})
state = {"Hero": {"location": (0, 0, 0), "rotation": (0, 0, 0),
                  "scale": (1, 1, 1)},
         "Rig": {"location": (3, 0, 0), "rotation": (0, 0, 0),
                 "scale": (1, 1, 1)}}
report = system.report(state, frame=12)
assert report["errors"] == 1 and report["drivers"][0]["value"] == 6.0
row(8, "Drivers", "driver error report", "GAP",
    "drivers.DriverSystem.report", "test_wave26_driver_error_report",
    {"ok": report["ok"], "errors": report["errors"],
     "good_value": report["drivers"][0]["value"],
     "bad_error": report["drivers"][1]["error"]},
    [("good z", [(0, 0), (1, 6.0)], GREEN),
     ("bad", [(0, 6.0), (1, 0)], PINK)],
    ["broken driver reported, good one still applies, input intact"])

# --- Area 8: Motion paths / ghosting (6) -------------------------------------
path = a.motion_path(lambda f: (f, f * f / 4, 0), range(5))
row(8, "Motion paths / ghosting", "motion path points",
    "API+TEST, NO INSPECTED PROOF", "animation.motion_path",
    "test_wave26_motion_path_points",
    {"points": path["points"],
     "total_length": round(path["total_length"], 4)},
    [("path xy", [(p[0], p[1]) for p in path["points"]], CYAN)],
    ["sampled points + segment lengths/speeds"])
ghosts = a.onion_skin(lambda f: (f, 0, 0), frame=10, before=2, after=2)
row(8, "Motion paths / ghosting", "onion skin ghosts", "GAP",
    "animation.onion_skin", "test_wave26_onion_skin_ghosts",
    {"offsets": sorted(ghosts), "current": ghosts[0.0]},
    [("ghosts", [(k, v[0]) for k, v in sorted(ghosts.items())], AMBER)],
    ["ghost poses before/after current frame"])
ribbon = a.trajectory_ribbon(lambda f: (f, f * f / 4, 0), range(5),
                             width=0.4)
row(8, "Motion paths / ghosting", "trajectory ribbon", "GAP",
    "animation.trajectory_ribbon", "test_wave26_trajectory_ribbon",
    {"verts": ribbon.vertex_count, "faces": ribbon.face_count,
     "bounds": ribbon.bounds()},
    [("ribbon xy", [(p[0], p[1]) for p in ribbon.vertices], GREEN)],
    ["trail as renderable MeshData ribbon"])
vel = a.velocity_vectors(lambda f: (f * f, 0, 0), [0, 1, 2])
row(8, "Motion paths / ghosting", "velocity vectors", "GAP",
    "animation.velocity_vectors", "test_wave26_velocity_vectors",
    {"speeds": [r["speed"] for r in vel],
     "velocities": [r["velocity"] for r in vel]},
    [("speed", [(r["frame"], r["speed"]) for r in vel], PINK)],
    ["central-difference velocity per frame"])
markers = a.keyframe_markers(clip)
row(8, "Motion paths / ghosting", "keyframe markers list", "GAP",
    "animation.keyframe_markers", "test_wave26_keyframe_markers_list",
    {"markers": markers},
    [("markers", [(m["time"], len(m["channels"])) for m in markers],
      CYAN)],
    ["every keyed time + channels, sorted"])
rep = a.path_length_report(
    lambda f: (math.cos(f), math.sin(f), 0),
    [i * math.pi / 8 for i in range(9)])
row(8, "Motion paths / ghosting", "path length report", "GAP",
    "animation.path_length_report", "test_wave26_path_length_report",
    {"total_length": round(rep["total_length"], 4),
     "chord": round(rep["chord_length"], 4),
     "tortuosity": round(rep["tortuosity"], 4),
     "mean_speed": round(rep["mean_speed"], 4)},
    [("arc xy", [(p[0], p[1]) for p in rep["points"]], AMBER)],
    ["semicircle: length ~= pi, tortuosity > 1.2"])

# --- Area 8: Time remap / retime (5) -----------------------------------------
strip = t.Strip("intro", duration_frames=48, speed=1.0,
                trim_start_frames=10)
fast = a.retime_strip(strip, 2.0)
row(8, "Time remap / retime", "strip speed change",
    "API+TEST, NO INSPECTED PROOF", "animation.retime_strip",
    "test_wave26_strip_speed_change",
    {"before": [strip.speed, strip.duration_frames],
     "after_2x": [fast.speed, fast.duration_frames],
     "after_half": a.retime_strip(strip, 0.5).duration_frames},
    [("duration", [(0.5, 96), (1, 48), (2, 24)], CYAN)],
    ["duration rescaled, source consumption invariant"])
row(8, "Time remap / retime", "source frames needed",
    "API+TEST, NO INSPECTED PROOF", "timeline.Strip.source_frames_needed",
    "test_wave26_source_frames_needed",
    {"trim": 10, "duration_x_speed": 96,
     "needed": t.Strip("s", duration_frames=48, speed=2.0,
                       trim_start_frames=10).source_frames_needed},
    [("needed", [(0, 10), (48, 106)], GREEN)],
    ["trim + duration*speed source frames"])
row(8, "Time remap / retime", "seconds frames roundtrip",
    "API+TEST, NO INSPECTED PROOF",
    "timeline.seconds_to_frames/frames_to_seconds",
    "test_wave26_seconds_frames_roundtrip",
    {"2.5s_24fps": t.seconds_to_frames(2.5, 24),
     "back": t.frames_to_seconds(60, 24)},
    [("frames", [(s, t.seconds_to_frames(s, 24))
                 for s in (0, 1, 2, 2.5)], AMBER)],
    ["seconds <-> frames exact roundtrip"])
slow = a.retime_keyframes(track, 2.0)
row(8, "Time remap / retime", "retime keyframes", "GAP",
    "animation.retime_keyframes", "test_wave26_retime_keyframes",
    {"orig_duration": track.duration, "slow_duration": slow.duration,
     "slow_at_2": slow.sample(2)},
    [("orig", [(i / 10, track.sample(i / 10)) for i in range(21)], GREY),
     ("2x slow", [(i / 10, slow.sample(i / 10)) for i in range(41)],
      CYAN)],
    ["key times scaled about pivot, values untouched"])
etrack = a.Track("x", [(0, 0, "ease_in"), (2, 10)])
rev = a.reverse_playback(etrack)
assert all(abs(rev.sample(x) - etrack.sample(2 - x)) < 1e-9
           for x in (0, 0.5, 1, 1.5, 2))
row(8, "Time remap / retime", "reverse playback", "GAP",
    "animation.reverse_playback", "test_wave26_reverse_playback",
    {"rev_at_0": rev.sample(0), "rev_at_2": rev.sample(2),
     "rev_at_1": rev.sample(1)},
    [("orig", [(i / 10, etrack.sample(i / 10)) for i in range(21)],
      GREY),
     ("reversed", [(i / 10, rev.sample(i / 10)) for i in range(21)],
      PINK)],
    ["reversed.sample(t) == orig.sample(2-t), easing flipped"])

assert len(ROWS) == 29, len(ROWS)

# --- contact sheet ------------------------------------------------------------
COLS, TW, TH = 5, 480, 300
ROWS_N = math.ceil(len(ROWS) / COLS)
img = Image.new("RGB", (COLS * TW, ROWS_N * TH), BG)
draw = ImageDraw.Draw(img)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
for i, r in enumerate(ROWS):
    x0, y0 = (i % COLS) * TW, (i // COLS) * TH
    draw.rectangle([x0 + 4, y0 + 4, x0 + TW - 4, y0 + TH - 4], fill=TILE)
    draw.text((x0 + 14, y0 + 10),
              f"A{r['area']} {r['parent']}"[:52], font=small, fill=GREY)
    draw.text((x0 + 14, y0 + 30), r["sub_feature"], font=font, fill=WHITE)
    pts_all = [p for _, series, _ in r["series"] for p in series]
    xs = [p[0] for p in pts_all]; ys = [p[1] for p in pts_all]
    lo_x, hi_x = min(xs), max(xs); lo_y, hi_y = min(ys), max(ys)
    if hi_x - lo_x < 1e-9: hi_x = lo_x + 1
    if hi_y - lo_y < 1e-9: hi_y = lo_y + 1
    px, py, pw, ph = x0 + 24, y0 + 66, TW - 48, 150

    def map_pt(p):
        return (px + (p[0] - lo_x) / (hi_x - lo_x) * pw,
                py + ph - (p[1] - lo_y) / (hi_y - lo_y) * ph)
    draw.rectangle([px, py, px + pw, py + ph], outline=(60, 65, 80))
    for label, series, colour in r["series"]:
        if len(series) > 1:
            draw.line([map_pt(p) for p in series], fill=colour, width=3)
        for p in series:
            mx, my = map_pt(p)
            draw.ellipse([mx - 3, my - 3, mx + 3, my + 3], fill=colour)
    note = r["notes"][0]
    for j in range(3):
        chunk = note[j * 52:(j + 1) * 52]
        if chunk:
            draw.text((x0 + 14, y0 + 228 + j * 20), chunk,
                      font=small, fill=GREY)
PROOF.mkdir(exist_ok=True)
img.save(PROOF / "wave26_curves_animation.png")

out = {
    "wave": 26, "areas": [7, 8],
    "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
    "baseline_exact": "868/1038 breadth, 104/120 advanced (wave25 "
                      "reconstruction; 874 headline double-counts 6)",
    "candidate_flips": len(ROWS),
    "candidate_rows": [
        {k: r[k] for k in ("area", "parent", "sub_feature", "before",
                           "api", "test", "metrics", "notes")}
        for r in ROWS],
    "proof_image": "proof/wave26_curves_animation.png",
    "tests": "tests/test_wave26_curves_animation.py (29 tests)",
}
(PROOF / "wave26_curves_animation.json").write_text(
    json.dumps(out, indent=1, default=str))
print(f"wave26 curves+animation: {len(ROWS)} rows, "
      f"contact {img.size}, json written")
for r in ROWS:
    print(f"  A{r['area']} {r['parent']} / {r['sub_feature']} "
          f"[{r['before']}]")
