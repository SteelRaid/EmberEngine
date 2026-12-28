"""ashen_easy.hero_motion -- imported assets in a SceneGraph + tracked
camera motion + compositor grade, composed (wave21 A01/A02).

The pieces existed separately (formats.load_model, SceneGraph origin/
apply, animation FlyPath + LookAtConstraint, compositor nodes) but
nothing put a detailed external model into a SceneGraph hero, moved a
tracked camera through an animated scene, or measured whether that
motion jitters. This module is that glue, with honest limits:

* import_asset: glTF-style Y-up models are converted to Ashen Z-up
  ((x,y,z)->(x,-z,y), winding flipped to keep outward faces), grounded
  so local z=0 is the model's lowest point, UVs kept per-corner, and an
  optional diffuse texture file rides the material slot (save/load
  keeps it by path). Flat face normals in build_core are computed from
  world positions, so non-uniform scale shades correctly -- see
  normal_report(), which quantifies how wrong the naive
  transform-the-normal shortcut would be.
* tracked_poses: FlyPath eye spline + LookAtConstraint aimed at a
  moving target (callable f(t) or a Track), sampled at fps.
* pose_smoothness: eye speed / acceleration / jerk and view-direction
  angular step per frame; jitter shows up as jerk spikes.
* grade_frame: compositor ColorBalance + Vignette on a float RGB frame.
"""
import math

from .animation import FlyPath, LookAtConstraint, apply_constraints
from .formats import load_model
from .scene_graph import IndexedMesh, MaterialSlot, _mat_dir, _mat_point


def import_asset(graph, path, name, at=(0, 0, 0), scale=1.0,
                 rotate=(0, 0, 0), texture_path=None, color=None,
                 roughness=0.85, metallic=0.0, collection=None):
    """Load an external model file into `graph` as one MESH object.

    Returns (object, info dict with vertex/face counts and bounds).
    The mesh stays indexed (shared vertices), so save/load round-trips
    it and modifiers/origin/apply work on it like any primitive.
    """
    model = load_model(str(path))
    if not model.faces:
        raise ValueError(f"{path}: no mesh faces to import")
    # glTF/OBJ Y-up -> Ashen Z-up; flip winding (mirror) to stay outward
    verts = [(x, -z, y) for x, y, z in model.vertices]
    lo_z = min(v[2] for v in verts)
    cx = (min(v[0] for v in verts) + max(v[0] for v in verts)) / 2
    cy = (min(v[1] for v in verts) + max(v[1] for v in verts)) / 2
    verts = [(x - cx, y - cy, z - lo_z) for x, y, z in verts]
    faces = [(a, c, b) for a, b, c in model.faces]
    uv_layers = None
    if model.uvs and len(model.uvs) == len(model.vertices):
        corner_uvs = []
        for a, b, c in faces:  # same corner order as flipped faces
            corner_uvs.extend([model.uvs[a], model.uvs[b], model.uvs[c]])
        uv_layers = {"UVMap": corner_uvs}
    texture = None
    if texture_path:
        from .textures import load_texture
        texture = load_texture(str(texture_path), role="albedo")
    slot = MaterialSlot(
        {"name": name + "Mat", "color": color or "#ffffff",
         "roughness": roughness, "metallic": metallic},
        texture=texture)
    mesh = IndexedMesh(name + "Mesh", verts, faces, uv_layers=uv_layers,
                       material_slots=[slot])
    obj = graph.add_object(name, "MESH", mesh=mesh, at=at, rotate=rotate,
                           scale=scale, collection=collection)
    lo, hi = mesh.bounds()
    info = {"path": str(path), "format": model.format,
            "vertices": len(verts), "faces": len(faces),
            "uv_corners": len(uv_layers["UVMap"]) if uv_layers else 0,
            "textured": texture is not None,
            "local_bounds": [list(lo), list(hi)],
            "height_m": round(hi[2] - lo[2], 4)}
    return obj, info


def normal_report(graph, name):
    """Correct world face normals vs the naive shortcut, for one object.

    Correct = Newell normal of the world-space face (what build_core
    shades with; equivalent to inverse-transpose under non-uniform
    scale). Naive = local normal pushed through the 3x3 matrix and
    renormalised (wrong whenever scale is non-uniform). Returns the
    max/mean angle between them in degrees: 0 only if scale is uniform
    or the naive path was never the problem.
    """
    mesh = graph.evaluated_mesh(name)
    matrix = graph.world_matrix(name)
    angles = []
    for fi, face in enumerate(mesh.faces):
        world = [_mat_point(matrix, mesh.vertices[vi]) for vi in face]
        nx = ny = nz = 0.0
        for k in range(len(world)):
            p, q = world[k], world[(k + 1) % len(world)]
            nx += (p[1] - q[1]) * (p[2] + q[2])
            ny += (p[2] - q[2]) * (p[0] + q[0])
            nz += (p[0] - q[0]) * (p[1] + q[1])
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        if ln < 1e-12:
            continue
        correct = (nx / ln, ny / ln, nz / ln)
        naive_raw = _mat_dir(matrix, mesh.face_normal(fi))
        ln2 = math.sqrt(sum(v * v for v in naive_raw))
        if ln2 < 1e-12:
            continue
        naive = tuple(v / ln2 for v in naive_raw)
        dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(correct, naive))))
        angles.append(math.degrees(math.acos(dot)))
    if not angles:
        raise ValueError(f"{name}: no non-degenerate faces")
    return {"faces": len(angles),
            "max_naive_error_deg": round(max(angles), 3),
            "mean_naive_error_deg": round(sum(angles) / len(angles), 3),
            "scale": list(graph.get(name).transform.scale)}


def tracked_poses(waypoints, target, duration=2.4, fps=30, fov=42.0,
                  easing="ease_in_out", aim_offset=(0.0, 0.0, 0.0)):
    """Camera poses: Catmull-Rom eye spline, gaze tracked to `target`.

    `target` is a point, f(t)->point, or an animation Track of points
    (the moving subject); `aim_offset` shifts the aim point off the
    subject (e.g. toward the set behind it) while still tracking it.
    Returns (poses, times) at `fps`, endpoints included, so
    len(poses) = duration*fps + 1.
    """
    path = FlyPath(waypoints, look_at=None, duration=duration,
                   easing=easing, fov=fov, smooth=True)
    constraint = LookAtConstraint(target, offset=aim_offset)
    count = int(round(duration * fps)) + 1
    times = [duration * i / (count - 1) for i in range(count)]
    poses = [apply_constraints(path.sample(t), [constraint], t)
             for t in times]
    return poses, times


def pose_smoothness(poses, fps=30):
    """Jitter metrics for a pose sequence (per-frame finite diffs)."""
    if len(poses) < 4:
        raise ValueError("need >= 4 poses for jerk")
    eyes = [p.eye for p in poses]
    dirs = [p.direction for p in poses]
    vel = [tuple((b[i] - a[i]) * fps for i in range(3))
           for a, b in zip(eyes, eyes[1:])]
    acc = [tuple((b[i] - a[i]) * fps for i in range(3))
           for a, b in zip(vel, vel[1:])]
    jerk = [tuple((b[i] - a[i]) * fps for i in range(3))
            for a, b in zip(acc, acc[1:])]
    mag = lambda vs: [math.sqrt(sum(v * v for v in vec)) for vec in vs]
    ang = []
    for a, b in zip(dirs, dirs[1:]):
        dot = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))
        ang.append(math.degrees(math.acos(dot)))
    speeds, accs, jerks = mag(vel), mag(acc), mag(jerk)
    return {"frames": len(poses), "fps": fps,
            "duration_s": round((len(poses) - 1) / fps, 3),
            "max_speed_m_s": round(max(speeds), 3),
            "max_accel_m_s2": round(max(accs), 3),
            "max_jerk_m_s3": round(max(jerks), 3),
            "mean_jerk_m_s3": round(sum(jerks) / len(jerks), 3),
            "max_view_step_deg": round(max(ang), 4),
            "mean_view_step_deg": round(sum(ang) / len(ang), 4),
            "eye_travel_m": round(sum(s / fps for s in speeds), 3)}


def grade_frame(rgb01, temperature=0.25, saturation=1.12, contrast=1.06,
                vignette=0.32):
    """Compositor grade (ColorBalance -> Vignette) on float RGB 0..1."""
    from .compositor import ColorBalance, Vignette, comp
    nodes = [ColorBalance(temperature=temperature, saturation=saturation,
                          contrast=contrast),
             Vignette(strength=vignette, radius=0.62, softness=0.5)]
    return comp(rgb01, nodes)


def describe():
    return {"module": "hero_motion",
            "features": [
                "import_asset: external glTF/OBJ -> indexed SceneGraph "
                "mesh (Z-up, grounded, per-corner UVs, diffuse slot)",
                "normal_report: world face normals vs naive "
                "transformed normals under non-uniform scale",
                "tracked_poses: FlyPath eye spline + LookAtConstraint "
                "on a moving target/Track",
                "pose_smoothness: speed/accel/jerk + view-step jitter "
                "metrics",
                "grade_frame: compositor ColorBalance+Vignette"],
            "limits": [
                "import is one merged mesh per file (no node hierarchy/"
                "skin/animation from the file; A10/A17 own those)",
                "flat face shading in build_core (no smooth vertex "
                "normals), so imported detail reads faceted up close",
                "grade is CPU compositor on the rendered frame"]}
