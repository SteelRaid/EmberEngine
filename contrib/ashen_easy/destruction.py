"""Destruction for Ashen: fracture, damage, debris (Blender Cell Fracture
+ Rigid Body, minus the GUI).  Z-up, deterministic, stdlib only::

    from destruction import Destructible, explode
    from physics import World

    world = World()
    crate = Destructible(center=(0, 0, 1), size=(2, 2, 2), health=50,
                         name="crate").fracture(24, seed=7)
    crate.damage(20, point=(1, 0, 1), radius=1.2, world=world)
    # ^ nearby chunks break off as rigid bodies; the rest stays standing
    explode(world, center=(0, 0, 1), power=8, radius=5,
            destructibles=[crate])          # blows the rest apart

Fracture patterns: "shatter" (seeded recursive splits, chunk sizes vary),
"grid" (even bricks -- walls), "impact" (finer chunks near a hit point,
coarser far away).  Chunks exactly tile the box: total chunk volume ==
box volume, total chunk mass == object mass, always.  Each chunk has its
own health; local damage detaches local chunks, global health reaching
zero detaches everything left.  Detached chunks become physics.World
boxes with velocity/spin from the hit, so they tumble, bounce and settle
with the existing solver.  ``debris_emitter`` adds dust/splinter particles.

Patterns include true Voronoi cells (vertices/faces, exact volume and
centroid -- draw the polyhedron, collide as its bounding box).  Chunks
can be bonded (``bond_strength=``): damage snaps bonds, and
``damage(..., structural=True)`` / ``collapse_unsupported()`` drops
whatever loses its bond path to the ground or an anchored chunk.
Material presets (glass..metal), secondary fracture (``refracture``,
momentum-conserving) and collision-driven damage (``impact_damage``)
are included.

Honest limits: collision shape is still the chunk's axis-aligned box
(the physics solver's shape), even for Voronoi cells; bonds are a
connectivity/strength model, not a full constraint solver between
chunks; no mesh-boolean fracture of imported models yet -- the
destructible volume is a box (``size``), whatever mesh you draw on it.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

__all__ = [
    "Chunk", "Bond", "Destructible", "DamageResult", "fracture_box",
    "explode", "debris_emitter", "crate", "wall", "pillar",
    "MATERIAL_PRESETS", "from_material", "impact_damage",
]


def _vec(value, name="vector"):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be three numbers, got {value!r}") from exc
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return (x, y, z)


def _num(value, name, lo=None):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    return value


def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _len(a): return math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)


# ---------------------------------------------------------------- chunks
@dataclass
class Chunk:
    """One fracture piece. Attached = part of the object; detached = rubble."""
    center: tuple
    size: tuple
    mass: float
    health: float
    index: int = 0
    attached: bool = True
    body: object = field(default=None, repr=False)   # RigidBody once free
    vertices: tuple = ()         # Voronoi cell corners (empty = box chunk)
    faces: tuple = ()            # tuples of vertex indices, outward
    exact_volume: object = None  # polyhedron volume when vertices set

    @property
    def volume(self):
        if self.exact_volume is not None:
            return self.exact_volume
        return self.size[0] * self.size[1] * self.size[2]

    @property
    def minimum(self):
        if self.vertices:
            return tuple(min(v[i] for v in self.vertices) for i in range(3))
        return tuple(self.center[i] - self.size[i] / 2 for i in range(3))

    @property
    def maximum(self):
        if self.vertices:
            return tuple(max(v[i] for v in self.vertices) for i in range(3))
        return tuple(self.center[i] + self.size[i] / 2 for i in range(3))

    def corners(self):
        if self.vertices:
            return list(self.vertices)
        lo, hi = self.minimum, self.maximum
        return [(x, y, z) for x in (lo[0], hi[0])
                for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]

    def as_dict(self):
        return {"index": self.index, "center": self.center, "size": self.size,
                "mass": self.mass, "health": self.health,
                "attached": self.attached,
                "vertices": [list(v) for v in self.vertices],
                "faces": [list(f) for f in self.faces]}


def _split_boxes(boxes, count, rng, bias_point=None):
    """Recursively split the largest (or nearest-to-bias) box until count.

    Split position is seeded-random in the middle 30-70% so chunks vary
    but never become slivers; boxes always exactly tile the original.
    """
    boxes = list(boxes)          # each: [lo, hi] lists
    while len(boxes) < count:
        if bias_point is not None:
            # Split the box whose centre is nearest the impact, weighted
            # by size, so detail concentrates at the hit (Blender-like).
            def score(b):
                c = tuple((b[0][i] + b[1][i]) / 2 for i in range(3))
                vol = math.prod(b[1][i] - b[0][i] for i in range(3))
                return vol / (0.25 + _len(_sub(c, bias_point)) ** 2)
            pick = max(range(len(boxes)), key=lambda i: score(boxes[i]))
        else:
            pick = max(range(len(boxes)),
                       key=lambda i: math.prod(boxes[i][1][j] - boxes[i][0][j]
                                               for j in range(3)))
        lo, hi = boxes.pop(pick)
        extents = [hi[i] - lo[i] for i in range(3)]
        axis = max(range(3), key=lambda i: extents[i])
        if extents[axis] < 1e-9:
            boxes.append([lo, hi])
            break
        cut = lo[axis] + extents[axis] * rng.uniform(0.3, 0.7)
        hi_a, lo_b = list(hi), list(lo)
        hi_a[axis] = lo_b[axis] = cut
        boxes.append([lo, hi_a])
        boxes.append([lo_b, hi])
    return boxes


# ---------------------------------------------------------------- voronoi
def _box_faces(lo, hi):
    """Outward-oriented quad faces of an axis-aligned box."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    return [
        [(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)],  # -z
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],  # +z
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],  # -y
        [(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)],  # +y
        [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],  # -x
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],  # +x
    ]


def _clip_faces(faces, normal, offset):
    """Clip a convex polyhedron (face polygons) to normal.p <= offset.

    Sutherland-Hodgman per face plus a cap face on the cut plane, so
    the result stays a closed, outward-oriented polyhedron."""
    kept, cap_points = [], []
    for face in faces:
        out = []
        for i, cur in enumerate(face):
            prev = face[i - 1]
            d_cur = sum(normal[k] * cur[k] for k in range(3)) - offset
            d_prev = sum(normal[k] * prev[k] for k in range(3)) - offset
            if d_cur <= 1e-12:
                if d_prev > 1e-12:               # entering
                    t = d_prev / (d_prev - d_cur)
                    hit = tuple(prev[k] + t * (cur[k] - prev[k])
                                for k in range(3))
                    out.append(hit)
                    cap_points.append(hit)
                out.append(cur)
            elif d_prev <= 1e-12:                # leaving
                t = d_prev / (d_prev - d_cur)
                hit = tuple(prev[k] + t * (cur[k] - prev[k])
                            for k in range(3))
                out.append(hit)
                cap_points.append(hit)
        if len(out) >= 3:
            kept.append(out)
    # Cap: unique cut points ordered around their centroid, normal out.
    unique = []
    for pt in cap_points:
        if not any(_len(_sub(pt, q)) < 1e-9 for q in unique):
            unique.append(pt)
    if len(unique) >= 3:
        centroid = tuple(sum(pt[k] for pt in unique) / len(unique)
                         for k in range(3))
        n_len = _len(normal)
        n = tuple(v / n_len for v in normal)
        helper = (0, 0, 1) if abs(n[2]) < 0.9 else (1, 0, 0)
        u_raw = (n[1] * helper[2] - n[2] * helper[1],
                 n[2] * helper[0] - n[0] * helper[2],
                 n[0] * helper[1] - n[1] * helper[0])
        u = tuple(v / _len(u_raw) for v in u_raw)
        v = (n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2],
             n[0] * u[1] - n[1] * u[0])          # u x v = n
        unique.sort(key=lambda pt: math.atan2(
            sum((pt[k] - centroid[k]) * v[k] for k in range(3)),
            sum((pt[k] - centroid[k]) * u[k] for k in range(3))))
        kept.append(unique)
    return kept


def _polyhedron_volume_centroid(faces):
    """Signed volume + centroid via tetrahedra from the origin."""
    volume = 0.0
    accum = [0.0, 0.0, 0.0]
    for face in faces:
        a = face[0]
        for i in range(1, len(face) - 1):
            b, c = face[i], face[i + 1]
            cross = (b[1] * c[2] - b[2] * c[1],
                     b[2] * c[0] - b[0] * c[2],
                     b[0] * c[1] - b[1] * c[0])
            tet = sum(a[k] * cross[k] for k in range(3)) / 6.0
            volume += tet
            for k in range(3):
                accum[k] += tet * (a[k] + b[k] + c[k]) / 4.0
    if abs(volume) < 1e-15:
        return 0.0, (0.0, 0.0, 0.0)
    return volume, tuple(accum[k] / volume for k in range(3))


def _voronoi_cells(center, size, count, rng, bias_point=None):
    """Exact Voronoi cells of seeded points clipped to the box.

    Returns [(faces, volume, centroid)]; cells tile the box exactly.
    With ``bias_point``, half the seeds cluster near it (fine shards at
    the impact, big slabs far away -- Blender Cell Fracture style)."""
    lo = [center[i] - size[i] / 2 for i in range(3)]
    hi = [center[i] + size[i] / 2 for i in range(3)]
    seeds = []
    attempts = 0
    while len(seeds) < count and attempts < count * 200:
        attempts += 1
        if bias_point is not None and len(seeds) % 2 == 0:
            seed = tuple(min(hi[i], max(lo[i], rng.gauss(
                bias_point[i], size[i] * 0.16))) for i in range(3))
        else:
            seed = tuple(rng.uniform(lo[i] + size[i] * 0.02,
                                     hi[i] - size[i] * 0.02)
                         for i in range(3))
        if all(_len(_sub(seed, other)) > 1e-6 for other in seeds):
            seeds.append(seed)
    cells = []
    for i, seed in enumerate(seeds):
        faces = _box_faces(lo, hi)
        for j, other in enumerate(seeds):
            if i == j:
                continue
            # Keep the half-space closer to seed i than to seed j.
            normal = _sub(other, seed)
            offset = (sum(v * v for v in other)
                      - sum(v * v for v in seed)) / 2.0
            faces = _clip_faces(faces, normal, offset)
            if not faces:
                break
        volume, centroid = _polyhedron_volume_centroid(faces)
        if volume > 1e-12:
            cells.append((faces, volume, centroid))
    return cells


@dataclass
class Bond:
    """Breakable constraint between two neighbouring chunks (Blender
    Cell Fracture + Rigid Body Constraint): strength ~ shared area."""
    i: int
    j: int
    area: float
    strength: float
    broken: bool = False

    @property
    def midpoint_key(self):
        return (self.i, self.j)


def fracture_box(center, size, count=16, seed=0, pattern="shatter",
                 impact_point=None, mass=10.0, health=100.0):
    """Split a box into ``count`` tiling chunks (see module docstring)."""
    center, size = _vec(center, "center"), _vec(size, "size")
    if any(v <= 0 for v in size):
        raise ValueError("size must be positive")
    count = int(count)
    if count < 1:
        raise ValueError("count must be >= 1")
    mass = _num(mass, "mass", lo=1e-9)
    health = _num(health, "health", lo=1e-9)
    lo = [center[i] - size[i] / 2 for i in range(3)]
    hi = [center[i] + size[i] / 2 for i in range(3)]
    rng = random.Random(seed)
    if pattern == "grid":
        # Near-cubic grid with at least `count` cells, then merge none:
        # exact count via splits is impossible for primes, so grid count
        # is n^3-ish; document by returning the real (grid) count.
        n = max(1, round(count ** (1 / 3)))
        boxes = []
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    boxes.append([
                        [lo[a] + size[a] * idx / n
                         for a, idx in enumerate((i, j, k))],
                        [lo[a] + size[a] * (idx + 1) / n
                         for a, idx in enumerate((i, j, k))]])
    elif pattern == "voronoi":
        bias = (_vec(impact_point, "impact_point")
                if impact_point is not None else None)
        cells = _voronoi_cells(center, size, count, rng, bias_point=bias)
        total_volume = size[0] * size[1] * size[2]
        chunks = []
        for index, (faces, volume, centroid) in enumerate(cells):
            vertices, index_of, face_idx = [], {}, []
            for face in faces:
                ring = []
                for pt in face:
                    key = tuple(round(v, 9) for v in pt)
                    if key not in index_of:
                        index_of[key] = len(vertices)
                        vertices.append(pt)
                    ring.append(index_of[key])
                face_idx.append(tuple(ring))
            csize = tuple(max(v[i] for v in vertices)
                          - min(v[i] for v in vertices) for i in range(3))
            frac = volume / total_volume
            chunks.append(Chunk(
                center=centroid, size=csize, mass=mass * frac,
                health=health * min(1.0, 2.5 * math.sqrt(frac)),
                index=index, vertices=tuple(vertices),
                faces=tuple(face_idx), exact_volume=volume))
        return chunks
    elif pattern in ("shatter", "impact"):
        bias = None
        if pattern == "impact":
            bias = _vec(impact_point, "impact_point") \
                if impact_point is not None else center
        boxes = _split_boxes([[lo, hi]], count, rng, bias_point=bias)
    else:
        raise ValueError("pattern must be shatter|grid|impact|voronoi")
    total_volume = size[0] * size[1] * size[2]
    chunks = []
    for index, (blo, bhi) in enumerate(boxes):
        csize = tuple(bhi[i] - blo[i] for i in range(3))
        ccenter = tuple((blo[i] + bhi[i]) / 2 for i in range(3))
        frac = (csize[0] * csize[1] * csize[2]) / total_volume
        # Chunk health: a concentrated hit worth a good fraction of the
        # object's health breaks the chunks it lands on, a tap breaks
        # none.  Bigger chunks are tougher (sqrt of volume fraction).
        chunks.append(Chunk(center=ccenter, size=csize, mass=mass * frac,
                            health=health * min(1.0, 2.5 * math.sqrt(frac)),
                            index=index))
    return chunks


# ---------------------------------------------------------------- object
@dataclass
class DamageResult:
    damage: float
    detached: list               # Chunk objects that broke off this hit
    remaining_health: float
    destroyed: bool              # nothing attached any more

    @property
    def detached_count(self):
        return len(self.detached)


@dataclass
class Destructible:
    """A breakable box object: fracture it, damage it, watch it fall apart."""
    center: tuple = (0.0, 0.0, 1.0)
    size: tuple = (2.0, 2.0, 2.0)
    health: float = 100.0
    mass: float = 10.0
    name: str = "destructible"
    bounciness: float = 0.25
    friction: float = 0.5
    chunks: list = field(default_factory=list, init=False)
    bonds: list = field(default_factory=list, init=False)
    anchored: set = field(default_factory=set, init=False)
    _max_health: float = field(default=0.0, init=False, repr=False)
    _rng: object = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.center = _vec(self.center, "center")
        self.size = _vec(self.size, "size")
        if any(v <= 0 for v in self.size):
            raise ValueError("size must be positive")
        self.health = _num(self.health, "health", lo=1e-9)
        self.mass = _num(self.mass, "mass", lo=1e-9)
        self._max_health = self.health
        self._rng = random.Random(0)

    def fracture(self, count=16, seed=0, pattern="shatter", impact_point=None,
                 bond_strength=None):
        """Pre-break into chunks (still attached). Call before damage().
        ``bond_strength`` (health per m^2 of shared face) also builds
        breakable bonds between neighbours -- see collapse_unsupported."""
        self.chunks = fracture_box(self.center, self.size, count, seed,
                                   pattern, impact_point, self.mass,
                                   self.health)
        self.bonds = []
        self.anchored = set()
        self._rng = random.Random(seed + 7919)
        if bond_strength is not None:
            self.build_bonds(bond_strength)
        return self

    # -- bonds / structure --------------------------------------------------
    def build_bonds(self, bond_strength):
        """Bond every pair of chunks sharing a face.  Box chunks: exact
        shared-face area.  Voronoi cells: shared vertices (>=3) with an
        area estimate from their spread.  Returns the bond list."""
        bond_strength = _num(bond_strength, "bond_strength", lo=1e-9)
        self.bonds = []
        for a in self.chunks:
            for b in self.chunks[a.index + 1:]:
                area = _shared_face_area(a, b)
                if area > 1e-9:
                    self.bonds.append(Bond(a.index, b.index, area,
                                           bond_strength * area))
        return self.bonds

    @property
    def intact_bonds(self):
        return [b for b in self.bonds if not b.broken]

    def anchor(self, indices):
        """Pin chunks (by index) to the world: they support the rest."""
        self.anchored = {int(i) for i in indices}
        return self

    def supported_chunks(self, ground_z=None):
        """Attached chunks connected through intact bonds to a support:
        anchored chunks, or chunks resting on ``ground_z`` (default:
        the object's own bottom).  No bonds = everything supported
        (the old attached-or-free behaviour)."""
        attached = {c.index for c in self.attached_chunks}
        if not self.bonds:
            return attached
        if ground_z is None:
            ground_z = self.center[2] - self.size[2] / 2
        seeds = {i for i in self.anchored if i in attached}
        seeds |= {c.index for c in self.attached_chunks
                  if c.minimum[2] <= ground_z + 1e-6}
        neighbours = {}
        for bond in self.intact_bonds:
            if bond.i in attached and bond.j in attached:
                neighbours.setdefault(bond.i, []).append(bond.j)
                neighbours.setdefault(bond.j, []).append(bond.i)
        supported, stack = set(), list(seeds)
        while stack:
            node = stack.pop()
            if node in supported or node not in attached:
                continue
            supported.add(node)
            stack.extend(neighbours.get(node, ()))
        return supported

    def collapse_unsupported(self, world=None, ground_z=None, impulse=0.0):
        """Detach every attached chunk with no bond path to a support
        (knock out a wall's base and the top comes down).  Detached
        chunks spawn into ``world`` with near-zero kick -- gravity
        does the work.  Returns the detached chunks."""
        supported = self.supported_chunks(ground_z)
        falling = [c for c in self.attached_chunks
                   if c.index not in supported]
        for chunk in falling:
            self._detach(chunk, chunk.center, impulse, None, world)
        return falling

    # -- state ------------------------------------------------------------
    @property
    def attached_chunks(self):
        return [c for c in self.chunks if c.attached]

    @property
    def destroyed(self):
        return bool(self.chunks) and not self.attached_chunks

    @property
    def integrity(self):
        """1.0 pristine -> 0.0 fully destroyed (by attached volume)."""
        if not self.chunks:
            return 1.0 if self.health > 0 else 0.0
        total = sum(c.volume for c in self.chunks)
        return sum(c.volume for c in self.attached_chunks) / total

    @property
    def crack_level(self):
        """0..1 visual damage hint for material swaps / crack decals."""
        return max(0.0, min(1.0, 1.0 - self.health / self._max_health))

    def _ensure_fractured(self):
        if not self.chunks:
            self.fracture(16, seed=0)

    # -- damage -----------------------------------------------------------
    def damage(self, amount, point=None, radius=None, world=None,
               impulse=3.0, direction=None, structural=False):
        """Hit it. Local chunks near ``point`` (within ``radius``) take the
        damage and detach when their health runs out; the object's global
        health also drops, and at zero everything left detaches.

        Detached chunks spawn into ``world`` (if given) as rigid boxes
        kicked away from ``point`` along ``direction`` (default: from the
        point through each chunk) with seeded spin.
        """
        amount = _num(amount, "amount", lo=0)
        impulse = _num(impulse, "impulse", lo=0)
        self._ensure_fractured()
        point = _vec(point, "point") if point is not None else self.center
        if radius is not None:
            radius = _num(radius, "radius", lo=1e-9)
        self.health = max(0.0, self.health - amount)
        detached = []
        for chunk in self.attached_chunks:
            dist = _len(_sub(chunk.center, point))
            if radius is not None and dist > radius:
                continue
            falloff = 1.0 if radius is None else max(0.0, 1.0 - dist / radius)
            # A point-blank hit concentrates: centre chunks take full
            # amount, edge chunks a fraction (never zero inside radius).
            chunk.health -= amount * (0.35 + 0.65 * falloff)
            if chunk.health <= 0:
                detached.append(chunk)
        if self.health <= 0:                     # structural failure
            for chunk in self.attached_chunks:
                if chunk not in detached:
                    detached.append(chunk)
        # Bonds near the hit take damage too and snap past their strength.
        if self.bonds:
            by_index = {c.index: c for c in self.chunks}
            for bond in self.intact_bonds:
                mid = tuple((by_index[bond.i].center[k]
                             + by_index[bond.j].center[k]) / 2
                            for k in range(3))
                dist = _len(_sub(mid, point))
                if radius is not None and dist > radius:
                    continue
                falloff = (1.0 if radius is None
                           else max(0.0, 1.0 - dist / radius))
                if amount * (0.35 + 0.65 * falloff) > bond.strength:
                    bond.broken = True
        for chunk in detached:
            self._detach(chunk, point, impulse, direction, world)
        if structural and self.bonds and self.health > 0:
            detached = detached + self.collapse_unsupported(world=world)
        return DamageResult(amount, detached, self.health, self.destroyed)

    def break_apart(self, world=None, impulse=3.0, point=None):
        """Destroy outright (scripted collapse, cutscene, cleanup)."""
        self._ensure_fractured()
        return self.damage(self.health, point=point or self.center,
                           radius=None, world=world, impulse=impulse)

    def _detach(self, chunk, point, impulse, direction, world):
        chunk.attached = False
        for bond in self.bonds:
            if chunk.index in (bond.i, bond.j):
                bond.broken = True
        if world is None:
            return None
        away = _sub(chunk.center, point)
        dist = _len(away)
        if direction is not None:
            kick_dir = _vec(direction, "direction")
            n = _len(kick_dir)
            kick_dir = _mul(kick_dir, 1 / n) if n > 1e-12 else (0, 0, 1)
        elif dist > 1e-9:
            kick_dir = _mul(away, 1 / dist)
        else:
            kick_dir = (0.0, 0.0, 1.0)
        # Near chunks fly faster; every chunk gets some upward pop + spin.
        speed = impulse * (0.6 + 0.8 / (1.0 + dist))
        velocity = _add(_mul(kick_dir, speed), (0, 0, impulse * 0.25))
        spin = tuple(self._rng.uniform(-220, 220) for _ in range(3))
        body = world.box(chunk.center, size=chunk.size, velocity=velocity,
                         name=f"{self.name}_chunk{chunk.index}",
                         mass=chunk.mass, bounciness=self.bounciness,
                         friction=self.friction, angular_velocity=spin)
        chunk.body = body
        return body

    def refracture(self, chunk, world, count=4, seed=0):
        """Secondary fracture: a detached chunk smashes into ``count``
        smaller bodies.  Mass and momentum are conserved (spread kicks
        are mass-weighted zero-sum); the parent body leaves the world.
        Returns the new sub-chunks (attached=False, bodies spawned)."""
        if chunk.attached or chunk.body is None:
            raise ValueError("refracture needs a detached chunk with a body")
        parent = chunk.body
        subs = fracture_box(parent.position, chunk.size, count, seed,
                            "shatter", None, chunk.mass, max(1.0, chunk.health))
        rng = random.Random(seed + 104729)
        kicks = [tuple(rng.uniform(-1, 1) for _ in range(3)) for _ in subs]
        mean = tuple(sum(sub.mass * kick[k] for sub, kick in zip(subs, kicks))
                     / chunk.mass for k in range(3))
        world.remove(parent)
        chunk.body = None
        chunk.health = 0.0
        base = max((c.index for c in self.chunks), default=-1) + 1
        for offset, (sub, kick) in enumerate(zip(subs, kicks)):
            sub.index = base + offset
            sub.attached = False
            velocity = tuple(parent.velocity[k] + kick[k] - mean[k]
                             for k in range(3))
            sub.body = world.box(
                sub.center, size=sub.size, velocity=velocity,
                name=f"{self.name}_chunk{sub.index}", mass=sub.mass,
                bounciness=self.bounciness, friction=self.friction,
                angular_velocity=tuple(rng.uniform(-220, 220)
                                       for _ in range(3)))
            self.chunks.append(sub)
        return subs

    def snapshot(self):
        return {"name": self.name, "center": self.center, "size": self.size,
                "health": self.health, "integrity": self.integrity,
                "crack_level": self.crack_level, "destroyed": self.destroyed,
                "bonds_total": len(self.bonds),
                "bonds_intact": len(self.intact_bonds),
                "chunks": [c.as_dict() for c in self.chunks]}


def _shared_face_area(a, b):
    """Shared-face area of two chunks, 0 if they do not touch."""
    if a.vertices and b.vertices:
        shared = {tuple(round(v, 6) for v in pt) for pt in a.vertices} & \
                 {tuple(round(v, 6) for v in pt) for pt in b.vertices}
        if len(shared) < 3:
            return 0.0
        pts = list(shared)
        spread = max(_len(_sub(p, q)) for p in pts for q in pts)
        return 0.5 * spread * spread      # estimate from face diagonal
    area = 0.0
    for axis in range(3):
        touching = (abs(a.maximum[axis] - b.minimum[axis]) < 1e-9
                    or abs(b.maximum[axis] - a.minimum[axis]) < 1e-9)
        if not touching:
            continue
        overlap = 1.0
        for other in range(3):
            if other == axis:
                continue
            span = (min(a.maximum[other], b.maximum[other])
                    - max(a.minimum[other], b.minimum[other]))
            overlap *= max(0.0, span)
        area = max(area, overlap)
    return area


# ---------------------------------------------------------------- materials
MATERIAL_PRESETS = {
    # health/mass per m^3-ish scale, fracture pattern, surface response
    "glass":    dict(health=25.0, mass=12.0, pattern="voronoi",
                     bounciness=0.35, friction=0.25),
    "wood":     dict(health=70.0, mass=8.0, pattern="shatter",
                     bounciness=0.25, friction=0.55),
    "brick":    dict(health=130.0, mass=45.0, pattern="grid",
                     bounciness=0.15, friction=0.7),
    "concrete": dict(health=220.0, mass=60.0, pattern="voronoi",
                     bounciness=0.12, friction=0.8),
    "metal":    dict(health=400.0, mass=90.0, pattern="shatter",
                     bounciness=0.45, friction=0.35),
    "ice":      dict(health=35.0, mass=10.0, pattern="voronoi",
                     bounciness=0.3, friction=0.08),
}


def from_material(material, center=(0, 0, 1), size=(2, 2, 2), chunks=24,
                  seed=0, name=None, bond_strength=None):
    """Destructible with a material preset (glass/wood/brick/concrete/
    metal/ice): health, mass, fracture pattern, bounce/friction set."""
    if material not in MATERIAL_PRESETS:
        raise ValueError(f"material must be one of "
                         f"{sorted(MATERIAL_PRESETS)}, got {material!r}")
    preset = MATERIAL_PRESETS[material]
    volume = size[0] * size[1] * size[2] if not isinstance(
        size, (int, float)) else size ** 3
    scale = max(volume, 1e-9) ** (1 / 3)
    obj = Destructible(center=center, size=size,
                       health=preset["health"] * scale,
                       mass=preset["mass"] * volume,
                       name=name or material,
                       bounciness=preset["bounciness"],
                       friction=preset["friction"])
    return obj.fracture(chunks, seed=seed, pattern=preset["pattern"],
                        bond_strength=bond_strength)


def impact_damage(world, events, destructibles, scale=2.0, threshold=1.5,
                  structural=True):
    """Feed physics.World collision events back into destruction:
    a detached chunk (or any body named after one) hitting something
    harder than ``threshold`` m/s damages its owner at the contact
    point, amount = scale * mass * (impact - threshold).  Returns the
    DamageResults produced.  This is how falling rubble breaks what
    it lands on -- and itself, via refracture() by the caller."""
    owners = {}
    for obj in destructibles:
        for chunk in obj.chunks:
            if chunk.body is not None:
                owners[chunk.body.name] = (obj, chunk)
    results = []
    for event in events:
        hit = owners.get(event.body)
        if hit is None or event.impact_speed <= threshold:
            continue
        obj, chunk = hit
        amount = scale * chunk.mass * (event.impact_speed - threshold)
        results.append(obj.damage(amount, point=event.point, radius=1.0,
                                  world=world, impulse=1.0,
                                  structural=structural))
    return results


# ---------------------------------------------------------------- presets
def crate(center=(0, 0, 0.5), size=1.0, health=40.0, chunks=18, seed=0):
    s = (size, size, size) if isinstance(size, (int, float)) else size
    return Destructible(center=center, size=s, health=health, mass=8.0,
                        name="crate").fracture(chunks, seed=seed)


def wall(center=(0, 0, 1.5), size=(6, 0.4, 3), health=160.0, chunks=48,
         seed=0):
    return Destructible(center=center, size=size, health=health, mass=120.0,
                        name="wall").fracture(chunks, seed=seed,
                                              pattern="grid")


def pillar(center=(0, 0, 2), size=(0.8, 0.8, 4), health=120.0, chunks=24,
           seed=0):
    return Destructible(center=center, size=size, health=health, mass=60.0,
                        name="pillar").fracture(chunks, seed=seed)


# ---------------------------------------------------------------- explosion
def explode(world, center, power=8.0, radius=5.0, destructibles=(),
            damage_scale=12.0):
    """Blast: impulse every body in radius, damage every destructible.

    Impulse falls off linearly to the rim and is mass-aware (heavy bodies
    move less).  Returns {"bodies_pushed": n, "results": [DamageResult]}.
    """
    center = _vec(center, "center")
    power = _num(power, "power", lo=0)
    radius = _num(radius, "radius", lo=1e-9)
    pushed = 0
    for body in list(getattr(world, "bodies", [])):
        away = _sub(body.position, center)
        dist = _len(away)
        if dist > radius:
            continue
        direction = _mul(away, 1 / dist) if dist > 1e-9 else (0, 0, 1)
        falloff = 1.0 - dist / radius
        kick = _add(_mul(direction, power * falloff),
                    (0, 0, power * 0.35 * falloff))
        # Same blast impulse for all: delta-v = impulse/mass, so heavy
        # bodies shrug it off and light ones fly (mass-aware).
        body.apply_impulse(kick)
        pushed += 1
    results = []
    for obj in destructibles:
        dist = _len(_sub(obj.center, center))
        if dist > radius + max(obj.size):
            continue
        falloff = max(0.0, 1.0 - dist / (radius + max(obj.size)))
        results.append(obj.damage(power * damage_scale * falloff,
                                  point=center, radius=radius + max(obj.size),
                                  world=world, impulse=power * 0.9))
    return {"bodies_pushed": pushed, "results": results,
            "chunks_detached": sum(r.detached_count for r in results)}


def debris_emitter(center, count=120, seed=0, color="#c8a878", speed=(2, 7)):
    """Dust/splinter burst for the moment of breaking (physics.Emitter)."""
    try:
        from physics import Emitter
    except ImportError:                       # package import
        from .physics import Emitter
    emitter = Emitter(origin=_vec(center, "center"), rate=0,
                      lifetime=(0.5, 1.6), speed=speed, direction=(0, 0, 1),
                      spread_degrees=80, size=(0.02, 0.08), color=color,
                      ground_action="bounce", bounce=0.35, seed=seed)
    emitter.burst(int(count))
    return emitter


# ================================================================ breadth
# Cell-fracture / rigid-body destruction sub-features on public state.

def chunk_at_point(obj, point):
    """Attached chunk containing ``point`` (AABB test), or None."""
    point = _vec(point, "point")
    for chunk in obj.attached_chunks:
        if all(chunk.minimum[i] <= point[i] <= chunk.maximum[i]
               for i in range(3)):
            return chunk
    return None


def weakest_chunk(obj):
    """Attached chunk with least health (where it breaks first)."""
    attached = obj.attached_chunks
    return min(attached, key=lambda c: c.health) if attached else None


def largest_chunks(obj, count=5):
    """Attached chunks sorted by volume, biggest first."""
    return sorted(obj.attached_chunks, key=lambda c: -c.volume)[:int(count)]


def damage_preview(obj, amount, point=None, radius=None):
    """Dry-run damage(): indices that WOULD detach, without mutating
    health/bonds (shot planning / AI checks)."""
    amount = _num(amount, "amount", lo=0)
    point = _vec(point, "point") if point is not None else obj.center
    would = []
    for chunk in obj.attached_chunks:
        dist = _len(_sub(chunk.center, point))
        if radius is not None and dist > radius:
            continue
        falloff = 1.0 if radius is None else max(0.0, 1.0 - dist / radius)
        if chunk.health - amount * (0.35 + 0.65 * falloff) <= 0:
            would.append(chunk.index)
    if obj.health - amount <= 0:
        would = [c.index for c in obj.attached_chunks]
    return would


def repair(obj, amount=None):
    """Heal global + attached chunk health (reset for next take).
    ``amount`` None = full repair. Detached chunks stay detached.
    Returns health now."""
    if amount is None:
        obj.health = obj._max_health
        for chunk in obj.attached_chunks:
            chunk.health = max(chunk.health, obj._max_health * 0.25)
    else:
        amount = _num(amount, "amount", lo=0)
        obj.health = min(obj._max_health, obj.health + amount)
        for chunk in obj.attached_chunks:
            chunk.health += amount * 0.25
    return obj.health


def health_fraction(obj):
    """0..1 global health bar value."""
    return max(0.0, min(1.0, obj.health / obj._max_health)) \
        if obj._max_health else 0.0


def support_edges(obj):
    """Intact bond graph as [(i, j, strength)] for structure viz."""
    return [(b.i, b.j, b.strength) for b in obj.intact_bonds]


def crack_points(obj, count=24, seed=0):
    """Deterministic crack-decal anchor points on attached chunk
    faces, denser as crack_level rises (count scaled by damage)."""
    rng = random.Random(seed)
    attached = obj.attached_chunks
    if not attached:
        return []
    total = max(0, round(int(count) * obj.crack_level))
    points = []
    for _ in range(total):
        chunk = attached[rng.randrange(len(attached))]
        lo, hi = chunk.minimum, chunk.maximum
        axis = rng.randrange(3)
        point = [rng.uniform(lo[i], hi[i]) for i in range(3)]
        point[axis] = hi[axis] if rng.random() < 0.5 else lo[axis]
        points.append(tuple(point))
    return points


def chunk_mesh_data(obj, attached_only=True):
    """Merged box/Voronoi geometry of chunks: {vertices, faces}
    (faces are index tuples; Voronoi faces may be n-gons)."""
    vertices, faces = [], []
    chunks = obj.attached_chunks if attached_only else obj.chunks
    for chunk in chunks:
        base = len(vertices)
        if chunk.vertices:
            vertices.extend(chunk.vertices)
            faces.extend(tuple(base + i for i in face)
                         for face in chunk.faces)
        else:
            lo, hi = chunk.minimum, chunk.maximum
            corners = [(x, y, z) for x in (lo[0], hi[0])
                       for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
            vertices.extend(corners)
            quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                     (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            faces.extend(tuple(base + i for i in quad) for quad in quads)
    return {"vertices": vertices, "faces": faces}


def debris_estimate(obj, damage_fraction=1.0):
    """Rough debris particle budget for a break: scales with chunk
    count and damage. Returns int particle count."""
    fraction = max(0.0, min(1.0, float(damage_fraction)))
    return int(round(40 + 6 * len(obj.chunks) * fraction))


def shatter_into_world(obj, world, impulse=2.0, point=None):
    """Break apart into a physics world in one call; returns the
    DamageResult (scripted demolition)."""
    return obj.break_apart(world=world, impulse=impulse, point=point)


def rubble_stats(obj):
    """Detached-rubble summary: count, mass, volume, mean chunk size."""
    detached = [c for c in obj.chunks if not c.attached]
    if not detached:
        return {"count": 0, "mass": 0.0, "volume": 0.0, "mean_size": 0.0}
    return {"count": len(detached),
            "mass": sum(c.mass for c in detached),
            "volume": sum(c.volume for c in detached),
            "mean_size": sum(max(c.size) for c in detached) / len(detached)}


def glass_pane(center=(0, 0, 1.5), size=(2.0, 0.05, 2.0), seed=0):
    """Preset: thin voronoi glass pane, ready to shatter."""
    return from_material("glass", center=center, size=size, chunks=36,
                         seed=seed, name="glass_pane")


def brick_wall(center=(0, 0, 1.5), size=(6, 0.4, 3), seed=0):
    """Preset: bonded brick wall (knock the base, top collapses)."""
    return from_material("brick", center=center, size=size, chunks=48,
                         seed=seed, name="brick_wall", bond_strength=30.0)


__all__ += ["chunk_at_point", "weakest_chunk", "largest_chunks",
            "damage_preview", "repair", "health_fraction", "support_edges",
            "crack_points", "chunk_mesh_data", "debris_estimate",
            "shatter_into_world", "rubble_stats", "glass_pane", "brick_wall"]


# ================================================================ wave26
# Area 11 remaining rows: break on impact, constraint break force,
# cluster fracture. Real behaviour on the existing chunk/bond/world
# state above -- no parallel fake model.

def break_on_impact(obj, impact_speed, impact_mass=1.0, point=None,
                    threshold_speed=2.0, world=None, direction=None,
                    radius=1.2, damage_scale=2.0):
    """Break ``obj`` from a physical impact (Blender Rigid Body +
    Cell Fracture "break on impact").

    Below/at ``threshold_speed`` nothing happens at all (no health
    loss, no detached chunks) -- a resting/touching body never
    shatters the object.  Above it, damage is the kinetic energy
    above threshold, ``damage_scale * 0.5 * m * (v^2 - v_thr^2)``,
    applied locally at ``point`` (default object centre) through
    :meth:`Destructible.damage`, so nearby chunks detach as rigid
    bodies into ``world`` and bonds near the hit snap.  Returns a
    dict: broke, detached chunk indices, damage, energy, health and
    integrity after the hit.
    """
    speed = _num(impact_speed, "impact_speed", lo=0)
    mass = _num(impact_mass, "impact_mass", lo=1e-9)
    threshold = _num(threshold_speed, "threshold_speed", lo=0)
    scale = _num(damage_scale, "damage_scale", lo=0)
    obj._ensure_fractured()
    point = _vec(point, "point") if point is not None else obj.center
    energy = 0.5 * mass * max(0.0, speed * speed - threshold * threshold)
    if speed <= threshold or energy <= 0.0:
        return {"broke": False, "detached": [], "damage": 0.0,
                "energy": 0.0, "impact_speed": speed,
                "threshold_speed": threshold, "health": obj.health,
                "integrity": obj.integrity, "destroyed": obj.destroyed}
    damage = scale * energy
    result = obj.damage(damage, point=point, radius=radius, world=world,
                        impulse=min(6.0, 0.6 * speed), direction=direction,
                        structural=True)
    return {"broke": result.detached_count > 0,
            "detached": [c.index for c in result.detached],
            "damage": damage, "energy": energy,
            "impact_speed": speed, "threshold_speed": threshold,
            "health": obj.health, "integrity": obj.integrity,
            "destroyed": obj.destroyed}


def constraint_break_force(obj, force, point=None, radius=None,
                           world=None, collapse=True):
    """Apply a force to the bond constraints holding ``obj`` together.

    Each intact bond is a breakable constraint whose break force is
    its ``strength`` (bond_strength x shared-face area, see
    :meth:`Destructible.build_bonds`).  A bond breaks iff the force
    reaching it exceeds that strength; with ``point``/``radius`` the
    force falls off linearly to the rim, so a localised load snaps
    only nearby constraints.  Force at/below every strength breaks
    nothing.  Afterwards (``collapse``) chunks left with no bond
    path to ground/anchor detach into ``world``.  Builds bonds with
    a default strength first if the object has none.  Returns a
    dict with broken (i, j, strength) triples, detached indices and
    intact-bond count.
    """
    force = _num(force, "force", lo=0)
    obj._ensure_fractured()
    if not obj.bonds:
        obj.build_bonds(10.0)
    if radius is not None:
        radius = _num(radius, "radius", lo=1e-9)
    point = _vec(point, "point") if point is not None else None
    by_index = {c.index: c for c in obj.chunks}
    broken = []
    for bond in obj.intact_bonds:
        reaching = force
        if point is not None and radius is not None:
            mid = tuple((by_index[bond.i].center[k]
                         + by_index[bond.j].center[k]) / 2 for k in range(3))
            dist = _len(_sub(mid, point))
            if dist > radius:
                continue
            reaching = force * max(0.0, 1.0 - dist / radius)
        if reaching > bond.strength:
            bond.broken = True
            broken.append((bond.i, bond.j, bond.strength))
    detached = []
    if collapse and broken:
        detached = [c.index for c in obj.collapse_unsupported(world=world)]
    return {"force": force, "broken_bonds": broken,
            "broken_count": len(broken), "detached": detached,
            "intact_bonds": len(obj.intact_bonds),
            "integrity": obj.integrity}


def cluster_fracture(obj, cluster_count=4, seed=0):
    """Partition attached chunks into ``cluster_count`` coherent
    clusters (Blender Cell Fracture clusters / "cluster" breakage:
    the object comes apart in a few big lumps, not single shards).

    Seeds are farthest-point sampled (seeded first pick), then
    clusters grow round-robin through chunk adjacency (shared-face
    contact), so every cluster is one connected lump.  The result
    is an exact partition of the attached chunks: disjoint, union
    = attached, cluster mass/volume sum to the attached totals.
    Each cluster dict: cluster id, chunk_indices, mass, volume,
    mass-weighted center, bounds (min, max).
    """
    cluster_count = int(cluster_count)
    if cluster_count < 1:
        raise ValueError("cluster_count must be >= 1")
    obj._ensure_fractured()
    attached = obj.attached_chunks
    if not attached:
        return []
    cluster_count = min(cluster_count, len(attached))
    by_index = {c.index: c for c in attached}
    neighbours = {c.index: [] for c in attached}
    for a in attached:
        for b in attached:
            if b.index > a.index and _shared_face_area(a, b) > 1e-9:
                neighbours[a.index].append(b.index)
                neighbours[b.index].append(a.index)
    rng = random.Random(seed)
    seeds = [attached[rng.randrange(len(attached))].index]
    while len(seeds) < cluster_count:          # farthest-point seeds
        seeds.append(max(
            (c.index for c in attached if c.index not in seeds),
            key=lambda i: min(_len(_sub(by_index[i].center,
                                        by_index[s].center))
                              for s in seeds)))
    owner = {s: n for n, s in enumerate(seeds)}
    queues = [[s] for s in seeds]
    while len(owner) < len(attached):
        progressed = False
        for n in range(cluster_count):         # one chunk per cluster
            while queues[n]:                   # per round: balanced,
                node = queues[n].pop(0)        # still connected lumps
                fresh = [nb for nb in neighbours[node] if nb not in owner]
                if fresh:
                    nb = fresh[0]
                    owner[nb] = n
                    queues[n].extend([node, nb])
                    progressed = True
                    break
        if not progressed:                     # disconnected remainder
            rest = [c.index for c in attached if c.index not in owner]
            for i in rest:                     # nearest seed centre
                owner[i] = min(range(cluster_count),
                               key=lambda n: _len(_sub(
                                   by_index[i].center,
                                   by_index[seeds[n]].center)))
    clusters = []
    for n in range(cluster_count):
        members = [by_index[i] for i in sorted(owner) if owner[i] == n]
        mass = sum(c.mass for c in members)
        center = tuple(sum(c.mass * c.center[k] for c in members) / mass
                       for k in range(3))
        clusters.append({
            "cluster": n,
            "chunk_indices": [c.index for c in members],
            "mass": mass,
            "volume": sum(c.volume for c in members),
            "center": center,
            "bounds": (tuple(min(c.minimum[k] for c in members)
                             for k in range(3)),
                       tuple(max(c.maximum[k] for c in members)
                             for k in range(3))),
        })
    return clusters


def detach_cluster(obj, cluster, world=None, impulse=2.0,
                   direction=(0.0, 0.0, 1.0)):
    """Break one cluster (from :func:`cluster_fracture`, or a plain
    index list) off as a group: its chunks detach into ``world``
    sharing one common velocity, so the lump travels together
    instead of exploding into single shards.  Returns detached
    chunk indices."""
    indices = (cluster["chunk_indices"] if isinstance(cluster, dict)
               else list(cluster))
    impulse = _num(impulse, "impulse", lo=0)
    direction = _vec(direction, "direction")
    n = _len(direction)
    unit = _mul(direction, 1.0 / n) if n > 1e-12 else (0.0, 0.0, 1.0)
    velocity = _add(_mul(unit, impulse), (0.0, 0.0, impulse * 0.25))
    by_index = {c.index: c for c in obj.chunks}
    detached = []
    for i in indices:
        chunk = by_index[int(i)]
        if not chunk.attached:
            continue
        obj._detach(chunk, chunk.center, impulse, unit, world)
        if chunk.body is not None:
            chunk.body.velocity = velocity     # one lump, one velocity
        detached.append(chunk.index)
    return detached


__all__ += ["break_on_impact", "constraint_break_force",
            "cluster_fracture", "detach_cluster"]
