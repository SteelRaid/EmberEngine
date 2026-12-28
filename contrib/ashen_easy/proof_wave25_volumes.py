"""Wave25 volumes proof (LIGHT, small grids): VDB density+temperature
+ transform + external hint, volume boolean, marching-cubes truth.
Writes proof/wave25_volumes.png + .json + .vdb + sphere/carved .obj.
Run: python proof_wave25_volumes.py"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image, ImageDraw

import vdb_io
import volumes
from volumes import Volume

OUT = Path(__file__).resolve().parent / "proof"
OUT.mkdir(exist_ok=True)
checks = {}

# --- 1. density+temperature VDB pair, anisotropic transform ----------
v = Volume(size=(3.0, 1.0, 4.0), resolution=(12, 8, 16),
           origin=(-1.0, -0.5, 0.0))
v.puff((0, 0, 2), radius=0.7, density=1.2, temperature=1400.0)
vdb_path = OUT / "wave25_volumes.vdb"
v.save_vdb(vdb_path)
grids = vdb_io.read_vdb(vdb_path)
back = Volume.load_vdb(vdb_path)
grid = grids["density"]
checks["vdb_grids"] = sorted(grids) == ["density", "temperature"]
checks["vdb_temp_max_k"] = max(grids["temperature"].voxels.values())
checks["vdb_temp_background_k"] = grids["temperature"].background
checks["vdb_roundtrip_res_size_origin"] = (
    back.resolution == v.resolution and back.size == v.size
    and back.origin == v.origin)
checks["transform_voxel000_world"] = grid.index_to_world((0, 0, 0))
checks["transform_inverse_err"] = max(
    abs(a - b) for a, b in zip(
        grid.world_to_index(grid.index_to_world((5, 3, 9))), (5, 3, 9)))
try:
    raise vdb_io.UnsupportedVDBError("Blosc-compressed .vdb")
except vdb_io.UnsupportedVDBError as exc:
    checks["external_hint"] = str(exc)
checks["external_hint_names_pyopenvdb"] = "pyopenvdb" in checks["external_hint"]

# --- 2. volume boolean ------------------------------------------------
a = Volume(size=(2, 2, 2), resolution=(16, 16, 16))
a.puff((-0.25, 0, 1), 0.65, 1.2, 1300.0)
b = Volume(size=(2, 2, 2), resolution=(16, 16, 16))
b.puff((0.35, 0, 1), 0.65, 1.2, 400.0)
bools = {op: a.boolean(b, op)
         for op in ("union", "intersection", "difference", "xor")}
checks["boolean_sums"] = {op: round(sum(o.density), 3)
                          for op, o in bools.items()}
checks["boolean_union_plus_inter_eq_a_plus_b"] = abs(
    sum(bools["union"].density) + sum(bools["intersection"].density)
    - sum(a.density) - sum(b.density)) < 1e-6

# --- 3. marching-cubes truth: analytic sphere r=1 ---------------------
s = Volume(size=(4, 4, 4), resolution=(24, 24, 24), origin=(-2, -2, -2))
for k in range(24):
    for j in range(24):
        for i in range(24):
            x, y, z = s.cell_center(i, j, k)
            s.density[s.index(i, j, k)] = max(
                0.0, 1.5 - math.sqrt(x * x + y * y + z * z))
mesh = s.to_mesh(iso=0.5)
smooth = s.to_mesh(iso=0.5, smooth=3)
mesh.save_obj(OUT / "wave25_sphere.obj")
carved = a.boolean(b, "difference").to_mesh(iso=0.5)
carved.save_obj(OUT / "wave25_carved.obj")
checks["mc_sphere"] = {
    "vertices": len(mesh.vertices), "faces": len(mesh.faces),
    "volume": mesh.volume(), "exact_volume": 4 / 3 * math.pi,
    "volume_err_pct": 100 * abs(mesh.volume() - 4 / 3 * math.pi)
    / (4 / 3 * math.pi),
    "area": mesh.area(), "exact_area": 4 * math.pi,
    "watertight": mesh.is_watertight(), "bbox": mesh.bbox(),
    "smooth_volume": smooth.volume(),
    "smooth_watertight": smooth.is_watertight()}
checks["mc_carved"] = {"faces": len(carved.faces),
                       "volume": carved.volume(),
                       "watertight": carved.is_watertight()}

# --- contact sheet ------------------------------------------------------
def slice_img(vol, field="density", scale=14):
    nx, ny, nz = vol.resolution
    data = getattr(vol, field)
    plane = np.array([[data[vol.index(i, ny // 2, k)]
                       for i in range(nx)] for k in range(nz - 1, -1, -1)])
    if field == "temperature":
        t = np.clip((plane - vol.ambient) / 1100.0, 0, 1)
        rgb = np.stack([t, t * t * 0.55, (1 - t) * 0.25], -1)
    else:
        t = np.clip(plane / 1.2, 0, 1)
        rgb = np.stack([t * 0.4, t * 0.75, t], -1)
    img = Image.fromarray((rgb * 255).astype(np.uint8))
    return img.resize((nx * scale, nz * scale), Image.NEAREST)


def mesh_img(m, size=224, color=(120, 200, 255)):
    img = Image.new("RGB", (size, size), (12, 12, 18))
    dr = ImageDraw.Draw(img)
    verts = np.array(m.vertices)
    lo, hi = verts.min(0), verts.max(0)
    span = max((hi - lo).max(), 1e-9)
    def proj(p):  # x right, z up, y depth shade
        return (size / 2 + (p[0] - (lo[0] + hi[0]) / 2) / span * size * 0.85,
                size / 2 - (p[2] - (lo[2] + hi[2]) / 2) / span * size * 0.85)
    for f in m.faces[::3]:
        pts = [proj(verts[i]) for i in f]
        dr.polygon(pts, outline=color)
    return img


panels = [
    ("VDB density (reloaded)", slice_img(back)),
    ("VDB temperature K (reloaded)", slice_img(back, "temperature")),
    ("boolean union", slice_img(bools["union"])),
    ("boolean intersection", slice_img(bools["intersection"])),
    ("boolean difference (carve)", slice_img(bools["difference"])),
    ("boolean xor", slice_img(bools["xor"])),
    (f"marching cubes sphere r=1 vol={mesh.volume():.3f} "
     f"(exact {4/3*math.pi:.3f})", mesh_img(mesh)),
    (f"carved mesh vol={carved.volume():.3f} watertight",
     mesh_img(carved, color=(255, 170, 90))),
]
W = 4 * 240
H = 2 * 270
sheet = Image.new("RGB", (W, H), (18, 18, 24))
dr = ImageDraw.Draw(sheet)
for n, (label, img) in enumerate(panels):
    x, y = (n % 4) * 240 + 8, (n // 4) * 270 + 24
    img = img.resize((224, 224)) if img.size != (224, 224) else img
    sheet.paste(img, (x, y))
    dr.text((x, y - 16), label, fill=(235, 235, 235))
sheet.save(OUT / "wave25_volumes.png")
(OUT / "wave25_volumes.json").write_text(json.dumps(
    checks, indent=1, default=str))
print(json.dumps(checks, indent=1, default=str))
