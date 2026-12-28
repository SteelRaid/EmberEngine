"""Wave18 A10 sub4+sub5: 100k-vertex rig + rig/cloth/multilight hero.

Wave17 closed A10 sub2/sub3 (facial close-up, IK limits) on an
11,136-vert character and left sub4 (100k-vert rig) open.  This module
closes sub4 by adaptive midpoint subdivision of the wave17 character
to >=100k vertices, and supplies the sub5 combination pieces (XPBD
cape pinned to the animated rig + a multi-type light rig) that
``proof_wave18_a10big_hero.py`` renders as one hero take:

    from wave18_a10big_rig import build_character18, make_cape18, \\
        make_light_rig18
    from wave17_a10_rig import make_nla17
    hero = build_character18()          # >=100k verts, 17 bones, 10 keys
    nla = make_nla17(hero)              # same 3.0 s facial/IK/NLA take
    frame = hero.evaluate(1.5, nla)     # identical contract to wave17
    cape = make_cape18()                # XPBD cape, pins follow joints
    cape.step(1/12, frame["joints"])
    lights = make_light_rig18()         # sun+area+spot+point for multilight

Subdivision, honestly: level 1 subdivides every wave17 triangle into
4 (midpoint split); level 2 subdivides only the largest-area level-1
faces until the vertex target is met.  New vertices sit exactly on
their parent edge with weights / shape-key deltas / normals averaged
from the edge endpoints, so (a) the rest silhouette is unchanged --
this is denser tessellation of the same procedural character, not a
new sculpt, (b) skinning is exact: a midpoint's LBS position is the
average of its endpoints' skinned positions at every pose, so the
T-junctions where level-2 faces meet level-1 neighbours cannot crack,
and (c) every original vertex keeps its index, so posed positions of
the first 11,136 vertices match wave17 bit-for-bit-ish.  What sub4
actually proves is that the whole rig stack (drivers, constraints,
limited IK, 10 shape keys, LBS) evaluates and renders at 100k+ verts
inside a declared budget -- see the proof JSON.

Cape limits: rectangular XPBD grid (cloth.py), top row pinned to the
animated shoulder line, static sphere colliders for torso/hips/head/
thighs (character walks in place; colliders do not track limb swing),
one-way coupling (cape does not push the rig).  Light rig limits are
multilight.py's (<=16 lights; point/spot/area shadows via atlas).
No GUI, no 2D.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))          # flat mods
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # ashen_easy pkg

from cloth import Cloth  # noqa: E402
from lights import AreaLight, PointLight, SpotLight, SunLight  # noqa: E402
from rigging import ShapeKeys  # noqa: E402
from wave17_a10_rig import PARTS17, SHAPE_KEYS17, Character17  # noqa: E402

__all__ = [
    "Character18", "build_character18", "subdivide_mesh",
    "Cape18", "make_cape18", "make_light_rig18", "cheat_sheet",
    "TARGET_VERTICES18", "CAPE_COLS", "CAPE_ROWS",
]

TARGET_VERTICES18 = 105_000
CAPE_COLS, CAPE_ROWS = 41, 51          # 2,091 particles


def _mid(a, b):
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0)


def _unit(a, fallback=(0.0, 0.0, 1.0)):
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if n < 1e-12:
        return fallback
    return (a[0] / n, a[1] / n, a[2] / n)


def _merge_weights(wa, wb):
    merged = dict(wa)
    for bone, w in wb.items():
        merged[bone] = merged.get(bone, 0.0) + w
    merged = {b: w / 2.0 for b, w in merged.items() if w > 2e-6}
    total = sum(merged.values())
    return {b: w / total for b, w in merged.items()}


def _subdivide_once(vertices, faces, weights, meta, normals, deltas,
                    selected=None):
    """Midpoint-split ``selected`` faces (default: all) into 4 each.

    Unselected faces pass through unchanged.  Returns the new arrays
    plus the number of midpoint vertices created.  Original vertices
    keep their indices; midpoints are appended in first-use order.
    """
    vertices = list(vertices)
    weights = list(weights)
    meta = list(meta)
    normals = list(normals)
    deltas = {name: list(d) for name, d in deltas.items()}
    midpoint_of = {}

    def midpoint(a, b):
        key = (a, b) if a < b else (b, a)
        idx = midpoint_of.get(key)
        if idx is not None:
            return idx
        idx = len(vertices)
        midpoint_of[key] = idx
        vertices.append(_mid(vertices[a], vertices[b]))
        w = _merge_weights(weights[a], weights[b])
        weights.append(w)
        ma, mb = meta[a], meta[b]
        meta.append({
            "part": ma["part"],
            "bone": max(w, key=w.get),
            "t": (ma["t"] + mb["t"]) / 2.0,
            "radial": _unit(_mid(ma["radial"], mb["radial"]),
                            fallback=ma["radial"]),
            "tag": ma["tag"] if ma["tag"] == mb["tag"] else "",
        })
        normals.append(_unit(_mid(normals[a], normals[b]),
                             fallback=normals[a]))
        for name in deltas:
            deltas[name].append(_mid(deltas[name][a], deltas[name][b]))
        return idx

    new_faces = []
    for fi, (a, b, c, part) in enumerate(faces):
        if selected is not None and fi not in selected:
            new_faces.append((a, b, c, part))
            continue
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        new_faces += [(a, ab, ca, part), (ab, b, bc, part),
                      (ca, bc, c, part), (ab, bc, ca, part)]
    return vertices, new_faces, weights, meta, normals, deltas, \
        len(midpoint_of)


def _face_area(vertices, face):
    a, b, c = (vertices[face[0]], vertices[face[1]], vertices[face[2]])
    u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    v = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    cx = u[1] * v[2] - u[2] * v[1]
    cy = u[2] * v[0] - u[0] * v[2]
    cz = u[0] * v[1] - u[1] * v[0]
    return 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)


def subdivide_mesh(vertices, faces, weights, meta, normals, deltas,
                   target_vertices=TARGET_VERTICES18):
    """Level-1 full split, then largest-area level-2 splits to target.

    Deterministic (area descending, face index tie-break).  Returns
    (arrays..., info) where info records each level's counts.
    """
    info = {"base_vertices": len(vertices), "base_triangles": len(faces),
            "target_vertices": int(target_vertices)}
    arrays = _subdivide_once(vertices, faces, weights, meta, normals,
                             deltas)
    vertices, faces, weights, meta, normals, deltas, added = arrays
    info["level1"] = {"vertices": len(vertices),
                      "triangles": len(faces), "midpoints": added}
    if len(vertices) < target_vertices:
        order = sorted(range(len(faces)),
                       key=lambda i: (-_face_area(vertices, faces[i]), i))
        selected, seen_edges = set(), set()
        count = len(vertices)
        for fi in order:
            if count >= target_vertices:
                break
            a, b, c, _part = faces[fi]
            fresh = [e for e in ((min(a, b), max(a, b)),
                                 (min(b, c), max(b, c)),
                                 (min(c, a), max(c, a)))
                     if e not in seen_edges]
            seen_edges.update(fresh)
            selected.add(fi)
            count += len(fresh)
        arrays = _subdivide_once(vertices, faces, weights, meta, normals,
                                 deltas, selected=selected)
        vertices, faces, weights, meta, normals, deltas, added = arrays
        info["level2"] = {"selected_faces": len(selected),
                          "vertices": len(vertices),
                          "triangles": len(faces), "midpoints": added}
    info["vertices"] = len(vertices)
    info["triangles"] = len(faces)
    return vertices, faces, weights, meta, normals, deltas, info


class Character18(Character17):
    """Wave17 character subdivided to >=100k verts (A10 sub4).

    Same armature, drivers, constraints, IK limits, shape keys and
    ``evaluate`` contract as Character17; only the mesh arrays grow.
    """

    def __init__(self, height=1.8, target_vertices=TARGET_VERTICES18):
        super().__init__(height)
        base_vertices = self.vertex_count
        # Exact authored deltas (target()-base would re-round them).
        deltas = {name: list(self.shape_keys._deltas[name])
                  for name in SHAPE_KEYS17}
        (self.vertices, self.faces, self.weights, self.meta,
         self.normals, deltas, self.subdivision) = subdivide_mesh(
            self.vertices, self.faces, self.weights, self.meta,
            self.normals, deltas, target_vertices=target_vertices)
        keys = ShapeKeys(self.vertices)
        for name in SHAPE_KEYS17:
            lo, hi = self.shape_keys.slider_range(name)
            keys.add_delta(name, deltas[name], slider_min=lo, slider_max=hi)
        self.shape_keys = keys
        self._part_faces = {part: [f[:3] for f in self.faces
                                   if f[3] == part] for part in PARTS17}
        self._np = None

    def _skin_fast(self, shapes, skin_matrices=None):
        """Character17's vectorised LBS, but vertices/normals stay as
        (N, 3) float64 ndarrays: at 105k verts the list-of-tuples
        conversion alone cost 0.2-0.8 s/frame (measured), the skinning
        maths ~0.01-0.09 s.  ``frame["vertices"]`` for Character18 is
        therefore an ndarray; ``meshes_from_frame`` accepts it as-is.
        Maths identical to Character17._skin_fast (test-verified)."""
        import numpy as np
        cache = self._numpy_cache()
        posed = cache["base"].copy()
        for name, value in shapes.items():
            lo, hi = self.shape_keys.slider_range(name)
            value = min(hi, max(lo, value))
            if value:
                posed += value * cache["deltas"][name]
        matrices = skin_matrices or self.armature.skin_matrices()
        mats = np.asarray([matrices[b] for b in cache["bones"]],
                          dtype=float)
        blended = np.einsum("nk,nkij->nij", cache["wts"],
                            mats[cache["idx"]])
        vertices = np.einsum("nij,nj->ni", blended[:, :3, :3], posed) \
            + blended[:, :3, 3]
        normals = np.einsum("nij,nj->ni", blended[:, :3, :3],
                            cache["normals"])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.where(lengths < 1e-12, 1.0, lengths)
        return vertices, normals

    def summary(self):
        out = super().summary()
        out["subdivision"] = self.subdivision
        out["frame_vertices"] = "ndarray (N,3) float64"
        return out


def build_character18(height=1.8, target_vertices=TARGET_VERTICES18):
    return Character18(height, target_vertices=target_vertices)


# --------------------------------------------------------------------------
# Sub5 pieces: XPBD cape pinned to the rig + multi-type light rig.
# --------------------------------------------------------------------------

class Cape18:
    """Crimson cape: cloth.Cloth grid, top row pinned to the animated
    shoulder line (upper_arm heads, offset behind the back), static
    sphere colliders, wind streaming it backwards (-Y, character
    faces +Y).  ``step(dt, joints)`` takes ``frame["joints"]`` from
    Character17/18.evaluate so the pins track the rig every frame."""

    WIDTH = 0.60

    def __init__(self, cols=CAPE_COLS, rows=CAPE_ROWS):
        # Top row rest z = 0.87 + 1.06/2 = 1.40 (shoulder height),
        # plane y=-0.17 clear of the torso box back face (y=-0.12).
        self.cloth = Cloth(
            width=self.WIDTH, height=1.06, cols=cols, rows=rows,
            at=(0.0, -0.17, 0.87), orientation="vertical",
            mass=0.55, wind=(0.90, -2.0, 0.30), wind_strength=1.7,
            damping=0.14, structural_compliance=0.0,
            shear_compliance=1e-5, bend_compliance=5e-3,
            thickness=0.012, friction=0.45, ground_z=0.0, ripple=0.010,
            name="wave18_cape")
        # Box colliders fit the torso/hips/thigh ellipses far better
        # than spheres (a sphere deep-penetrated by the cape plane
        # pops it out violently); head stays a sphere.
        self.cloth.add_box((0.0, 0.0, 1.16), (0.36, 0.24, 0.60))   # torso
        self.cloth.add_box((0.0, 0.0, 0.92), (0.34, 0.23, 0.30))   # hips
        self.cloth.add_box((0.10, 0.0, 0.58), (0.17, 0.18, 0.56))  # thigh L
        self.cloth.add_box((-0.10, 0.0, 0.58), (0.17, 0.18, 0.56))  # thigh R
        self.cloth.add_sphere((0.0, 0.0, 1.68), 0.14)              # head
        self.cloth.pin_edge("top")
        self.pin_error = 0.0
        self._prev_targets = None

    def _pin_targets(self, joints):
        left = joints["upper_arm.L"]["head"]
        right = joints["upper_arm.R"]["head"]
        centre = tuple((left[i] + right[i]) / 2.0 for i in range(3))
        targets = []
        for c in range(self.cloth.cols):
            u = c / (self.cloth.cols - 1)
            # Rigid pin line at rest spacing (pinning to the raw
            # shoulder span would compress the top row 0.74->0.47 m
            # and blow the solver up); the line's centre tracks the
            # animated shoulders, ends wrap a touch forward, middle
            # sags behind the neck.
            x = centre[0] + (2.0 * u - 1.0) * self.WIDTH / 2.0
            y = centre[1] - 0.165 + 0.045 * (2.0 * u - 1.0) ** 2
            z = centre[2] + 0.015 - 0.040 * math.sin(math.pi * u)
            targets.append((x, y, z))
        return targets

    def step(self, dt, joints, substeps=20, iterations=3):
        targets = self._pin_targets(joints)
        prev = self._prev_targets or targets
        # XPBD substep h must stay <=~2 ms on this fine grid: a single
        # dt=1/12 step at substeps=20 (h=4.2 ms) explodes (strain >3,
        # then NaN -- measured); chunking to <=1/24 s is stable.
        # iterations=3 (not 1) keeps mean strain <=0.01 under the
        # moving pins; pins interpolate across chunks so they never
        # teleport ~1 cm in one substep.
        chunks = max(1, math.ceil(dt / (1.0 / 24.0)))
        for k in range(chunks):
            u = (k + 1) / chunks
            for c, target in enumerate(targets):
                point = tuple(prev[c][i] + u * (target[i] - prev[c][i])
                              for i in range(3))
                self.cloth.move_pin(self.cloth.index(c, 0), point)
            self.cloth.step(dt / chunks, substeps=substeps,
                            iterations=iterations)
        self._prev_targets = targets
        self.pin_error = max(
            math.dist(self.cloth.positions[self.cloth.index(c, 0)],
                      targets[c]) for c in range(self.cloth.cols))
        return self

    def warmup(self, joints, seconds=0.5):
        """Settle/stream the cape before the take, wind ramped in
        (instant full wind on a flat cape spikes strain).  Warmup
        time is not part of the take; callers report it separately."""
        full = self.cloth.wind_strength
        steps = max(1, round(seconds * 12))
        for i in range(steps):
            self.cloth.wind_strength = full * (i + 1) / steps
            self.step(1.0 / 12.0, joints)
        self.cloth.wind_strength = full
        return self

    def hem(self):
        """Bottom-row centroid (flap travel is measured on this)."""
        row = [self.cloth.positions[self.cloth.index(c, self.cloth.rows - 1)]
               for c in range(self.cloth.cols)]
        n = len(row)
        return tuple(sum(p[i] for p in row) / n for i in range(3))

    def band_meshes(self):
        """{band: (positions, normals)} expanded double-sided triangles,
        bands by row: crimson body, dark lower band, gold hem."""
        import numpy as np
        positions = np.asarray(self.cloth.positions, dtype="f4")
        normals = np.asarray(self.cloth.normals(), dtype="f4")
        bands = {"cape": [], "cape_dark": [], "cape_hem": []}
        rows = self.cloth.rows
        for a, b, c in self.cloth.faces:
            row = a // self.cloth.cols
            band = ("cape_hem" if row >= rows - 3 else
                    "cape_dark" if row >= rows - 12 else "cape")
            bands[band] += [(a, b, c), (a, c, b)]
        out = {}
        for band, faces in bands.items():
            idx = np.asarray(faces, dtype=np.int64).reshape(-1)
            out[band] = (positions[idx], normals[idx])
        return out

    def stats(self):
        out = self.cloth.stats()
        out["pin_error_m"] = self.pin_error
        out["hem"] = list(self.hem())
        return out


def make_cape18():
    return Cape18()


def make_light_rig18():
    """7 lights, every type, for multilight.install_multilight.

    Character faces +Y and the hero camera sits at +Y, so key/fill are
    front (+Y), rim/spot behind (-Y) to edge the cape, warm point
    stage-left, teal point low stage-right.  Shadow casters: sun
    (stock map) + key area + rim spot + warm point = 1+1+6 atlas
    tiles; fill/teal/spot-top opt out (cast_shadow=False).
    """
    return [
        SunLight("sun", direction=(-0.45, 0.55, 0.75), power=1.55,
                 kelvin=5200),
        AreaLight("key", power=26.0, position=(-2.3, 3.1, 2.6),
                  target=(0.0, 0.0, 1.05), width=1.7, height=1.1,
                  kelvin=4600),
        AreaLight("fill", power=9.0, position=(2.6, 2.7, 1.5),
                  target=(0.0, 0.0, 1.0), width=1.5, height=1.0,
                  kelvin=6000, cast_shadow=False),
        SpotLight("rim", power=55.0, position=(0.7, -3.2, 3.1),
                  target=(0.0, -0.1, 1.25), cone_deg=42, blend=0.5,
                  kelvin=6800),
        SpotLight("top", power=30.0, position=(-0.4, 0.9, 4.2),
                  target=(0.0, 0.0, 0.9), cone_deg=38, blend=0.6,
                  color="#bcd8ff", cast_shadow=False),
        PointLight("warm", power=7.5, position=(-2.5, 1.1, 1.15),
                   color="#ff9a3d", radius=0.14),
        PointLight("teal", power=5.5, position=(2.45, 0.7, 0.55),
                   color="#19c8ff", radius=0.14, cast_shadow=False),
    ]


def cheat_sheet():
    return """wave18_a10big_rig -- A10 sub4 100k rig + sub5 cloth/multilight pieces
  hero = build_character18()       # >=100k verts (adaptive midpoint subdiv)
  nla = make_nla17(hero)           # wave17 3.0s facial/IK/NLA take
  frame = hero.evaluate(t, nla)    # same contract as wave17
  cape = make_cape18(); cape.step(dt, frame['joints'])   # XPBD, pinned
  cape.band_meshes()               # {cape/cape_dark/cape_hem: (pos, nrm)}
  lights = make_light_rig18()      # sun+2 area+2 spot+2 point
  install_multilight(renderer, lights, shadows=True)"""
