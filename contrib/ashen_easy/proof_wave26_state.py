"""Wave26 EXTRA proof: persistent project state + reproducible agent ops.

Extra features counted SEPARATELY (not breadth/advanced parity rows).
Run: python3 proof_wave26_state.py  (from contrib/ashen_easy)
Writes proof/wave26_state.json.
"""
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ashen_easy.project_state import (CURRENT_VERSION, OPERATIONS, Project,
                                      ProjectError)
from ashen_easy.scene_easy import EasyScene
from ashen_easy.textures import checker

t0 = time.time()
rows = []


def row(name, api, metrics, check):
    rows.append({"extra_feature": name, "api": api, "metrics": metrics,
                 "check": bool(check)})


def demo():
    p = Project(name="demo", seed=42, settings={"fps": 24})
    p.apply("add_object", item={"shape": "sphere", "radius": 0.6,
                                "at": [0, 0, 1], "color": "gold",
                                "name": "Hero"})
    p.apply("add_object", item={"shape": "column", "at": [2, 0, 0],
                                "name": "Pillar"})
    p.apply("set_lighting", preset="sunset")
    p.apply("set_material", name="hero_mat",
            material={"color": "#ff0000", "roughness": 0.2})
    p.apply("assign_material", object="Hero", material="hero_mat")
    p.add_keyframe("wave", "arm", 0, 0)
    p.add_keyframe("wave", "arm", 1, 90, "ease_out")
    p.add_keyframe("wave", "pos", 0, (0, 0, 0))
    p.add_keyframe("wave", "pos", 1, (1, 2, 3))
    p.apply("scatter_objects", item={"shape": "box", "color": "sage"},
            count=6)
    p.apply("set_camera", eye=[4, -7, 3], target=[0, 0, 1], fov=35)
    p.apply("set_film", move="orbit", seconds=2, fps=12)
    return p


p = demo()
text = p.dumps()
q = Project.loads(text)
row("full state save/load (scene+anim+materials+settings+history)",
    "Project.save/load, dumps/loads",
    {"objects": len(q.scene.names), "clips": sorted(q.clips),
     "materials": sorted(q.materials), "settings": q.settings,
     "file_bytes": len(text.encode()), "version": CURRENT_VERSION,
     "hash_equal": q.hash() == p.hash()},
    q.hash() == p.hash() and q.scene.names == p.scene.names)
row("byte-reproducible file (no timestamps)", "Project.dumps",
    {"identical_rebuild": demo().dumps() == text,
     "identical_reload": q.dumps() == text},
    demo().dumps() == text and q.dumps() == text)

with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "film.ember.json")
    p.save(path)
    loaded = Project.load(path)
    leftovers = os.listdir(tmp)
row("atomic file save", "Project.save (tmp+fsync+os.replace)",
    {"loaded_hash_equal": loaded.hash() == p.hash(), "dir": leftovers},
    loaded.hash() == p.hash() and leftovers == ["film.ember.json"])

verify = p.verify()
replayed = Project.replay(p.to_dict()["history"]["initial"],
                          p.operation_log())
row("deterministic replay of operation log with hash chain",
    "Project.replay / Project.verify",
    {"operations": verify["operations_checked"],
     "final_hash": verify["final_hash"][:16],
     "replay_hash_equal": replayed.hash() == p.hash()},
    verify["ok"] and replayed.hash() == p.hash())

def scatter_hash(seed):
    s = Project(seed=seed)
    s.apply("scatter_objects", item={"shape": "box"}, count=8)
    return s.hash()

row("deterministic seed (scatter + derived rng streams)",
    "Project(seed=...), derived_seed, rng",
    {"seed42_repeat_equal": scatter_hash(42) == scatter_hash(42),
     "seed43_differs": scatter_hash(42) != scatter_hash(43)},
    scatter_hash(42) == scatter_hash(42)
    and scatter_hash(42) != scatter_hash(43))

u = demo()
names_before = list(u.scene.names)
u.undo(); u.undo(); u.undo(); undone = list(u.scene.names)
u.redo(); u.redo(); u.redo()
row("undo/redo with redo-branch truncation", "Project.undo/redo",
    {"before": len(names_before), "after_undo": len(undone),
     "after_redo": len(u.scene.names)},
    len(undone) == len(names_before) - 6 and u.scene.names == names_before)

for label, make in (
        ("v0 golden spec", lambda: Project.from_dict(
            {"lighting": "sunset", "items": [
                {"shape": "sphere", "name": "Hero", "color": "gold"}]})),
        ("v1", lambda: Project.from_dict(
            {"version": 1, "seed": 5, "items": [{"shape": "box",
                                                 "name": "A"}],
             "clips": {"wave": {"arm": [[0, 0], [1, 90]]}},
             "materials": {"m": {"color": "#123456"}}})),
        ("v2", lambda: Project.from_dict(
            {"format": "ember-project", "version": 2, "state": demo().state}))):
    migrated = make()
    row(f"migration {label} -> v{CURRENT_VERSION}", "migrate/Project.from_dict",
        {"objects": migrated.scene.names,
         "version_after": migrated.to_dict()["version"],
         "verify_ok": migrated.verify()["ok"]},
        migrated.to_dict()["version"] == CURRENT_VERSION
        and migrated.verify()["ok"])

rejected = {}
future = copy.deepcopy(p.to_dict()); future["version"] = CURRENT_VERSION + 1
corrupt = copy.deepcopy(p.to_dict()); corrupt["state"]["seed"] = 999
tampered_ops = p.operation_log()
tampered_ops[0]["args"]["item"]["radius"] = 9.9
for label, fn in (("future_version", lambda: Project.from_dict(future)),
                  ("checksum_mismatch", lambda: Project.from_dict(corrupt)),
                  ("tampered_op_log", lambda: Project.replay(
                      p.to_dict()["history"]["initial"], tampered_ops))):
    try:
        fn(); rejected[label] = False
    except ProjectError:
        rejected[label] = True
row("integrity: future/corrupt/tampered rejected", "checksum + hash chain",
    rejected, all(rejected.values()))

scene = EasyScene(ground=None)
scene.add("box", name="T", texture=checker(squares=4))
try:
    Project(scene=scene); texture_rejected = False
except ProjectError:
    texture_rejected = True
row("honest limit: procedural texture object not silently dropped",
    "capture_scene raises ProjectError", {"rejected": texture_rejected},
    texture_rejected)

row("operation vocabulary", "Project.apply / OPERATIONS",
    {"operations": len(OPERATIONS), "names": list(OPERATIONS)},
    len(OPERATIONS) == 24)

passed = sum(r["check"] for r in rows)
out = {"wave": "26 EXTRA", "area": "persistent project state + "
       "reproducible agent operations", "counted": "separate extra, "
       "not breadth/advanced parity",
       "extra_features_passed": passed, "extra_features_total": len(rows),
       "operations": len(OPERATIONS),
       "tests": "tests/test_wave26_state.py (22 tests)",
       "seconds": round(time.time() - t0, 2), "rows": rows}
proof_dir = Path(__file__).resolve().parent / "proof"
proof_dir.mkdir(exist_ok=True)
(proof_dir / "wave26_state.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps({k: out[k] for k in ("extra_features_passed",
                                      "extra_features_total", "operations",
                                      "seconds")}, indent=2))
for r in rows:
    print(("PASS" if r["check"] else "FAIL"), r["extra_feature"])
assert passed == len(rows), "wave26_state proof FAILED"
print("proof/wave26_state.json written")
