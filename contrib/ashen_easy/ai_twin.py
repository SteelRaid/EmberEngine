"""AI simulation control + digital twin for EmberEngine (wave26).

Two wired halves, stdlib only, deterministic:

1. Prompt -> physics parameters (``parse_prompt`` / ``simulate``).
   A transparent rule parser -- NOT an LLM, and it says so in its trace.
   It understands planets / zero-g / underwater, explicit numbers
   ("gravity 3.5", "dropped from 6 metres", "thrown up at 8 m/s",
   "wind 12 m/s from the west"), materials and objects (rubber ball,
   steel crate, feather, ice block...), counts ("five balls"), adverbs
   (very bouncy, slightly heavy), negation ("no bounce", "no gravity")
   and relative tweaks ("make it bouncier / heavier / slower") applied
   to a live ``physics.World``.  Every decision lands in ``trace`` with
   the matched text; words it could not use land in ``unparsed`` and
   lower ``confidence`` -- nothing is silently invented.

       from ai_twin import simulate, parse_prompt
       r = simulate("very bouncy rubber ball dropped from 5 metres on "
                    "the moon, gentle wind from the west", seconds=4)
       r["metrics"]["ball"]["bounces"], r["params"]["gravity"]

2. Digital twin (``DigitalTwin``): sensor/state sync into a live scene.
   Ingest dict / JSONL / CSV / generator streams, alpha-beta filter
   noisy positions, reject single-sample outliers (accept a sustained
   teleport), EMA scalar sensors (temperature drives scene colour +
   alarms), apply every accepted sample to bound ``physics.RigidBody``
   objects AND a bound ``scene_easy.EasyScene`` (its item transforms
   and specs move, so bounds()/render see the twin) plus a plain
   ``scene_spec`` dict.  Snapshot ``diff``, physics/kinematic
   ``predict`` with uncertainty, residual RMSE + anomaly flags,
   interpolate/extrapolate history, stale detection, JSON roundtrip.

Honest limits: prompt parsing is lexicon+regex (English, the concepts
above); prediction clones the rigid solver (ground/static colliders
copied, joints not cloned); twin colour mapping is a fixed blue->red
temperature ramp.  Z-up, metres/seconds, like physics.py.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import re
from dataclasses import asdict, dataclass, field

try:
    from .physics import RigidBody, World
except ImportError:  # direct module use (proofs/tests insert this dir)
    from physics import RigidBody, World

__all__ = [
    "BodySpec", "SimParams", "parse_prompt", "build_world", "step_world",
    "simulate", "apply_prompt_to_world", "DigitalTwin", "diff_states",
    "temperature_colour",
]

Vec = tuple
_WORD_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
             "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20}
_PLANETS = {"earth": 9.81, "moon": 1.62, "mars": 3.71, "venus": 8.87,
            "jupiter": 24.79, "mercury": 3.70, "titan": 1.35}
# material -> mass kg, bounciness, friction, drag /s
_MATERIALS = {
    "rubber": (0.4, 0.85, 0.6, 0.02), "steel": (12.0, 0.35, 0.3, 0.0),
    "metal": (10.0, 0.35, 0.3, 0.0), "iron": (14.0, 0.3, 0.35, 0.0),
    "lead": (20.0, 0.1, 0.4, 0.0), "wood": (2.0, 0.4, 0.55, 0.01),
    "wooden": (2.0, 0.4, 0.55, 0.01), "ice": (3.0, 0.25, 0.03, 0.0),
    "glass": (1.5, 0.45, 0.2, 0.0), "foam": (0.15, 0.55, 0.5, 0.25),
    "plastic": (0.6, 0.6, 0.4, 0.03), "stone": (8.0, 0.2, 0.7, 0.0),
    "rock": (8.0, 0.2, 0.7, 0.0), "gold": (18.0, 0.3, 0.35, 0.0),
}
# object -> shape, radius/size, default material, mass scale
_OBJECTS = {
    "ball": ("sphere", 0.35, "rubber"), "sphere": ("sphere", 0.35, "plastic"),
    "bowling": ("sphere", 0.22, "stone"), "beach": ("sphere", 0.5, "foam"),
    "crate": ("box", 0.8, "wood"), "box": ("box", 0.8, "wood"),
    "cube": ("box", 0.7, "plastic"), "brick": ("box", 0.45, "stone"),
    "feather": ("sphere", 0.15, "foam"), "balloon": ("sphere", 0.45, "foam"),
    "boulder": ("sphere", 0.8, "stone"), "rock": ("sphere", 0.5, "stone"),
    "car": ("box", 1.6, "metal"), "barrel": ("box", 0.9, "metal"),
    "anvil": ("box", 0.6, "iron"),
}
_DIRS = {"east": (1, 0), "west": (-1, 0), "north": (0, 1), "south": (0, -1),
         "northeast": (0.707, 0.707), "northwest": (-0.707, 0.707),
         "southeast": (0.707, -0.707), "southwest": (-0.707, -0.707)}
_STOP = set("the a an and with on in of to it its is are make please drop "
            "dropped falling fall thrown throw launch launched simulate "
            "simulation scene show me at from into onto over under very "
            "really quite slightly somewhat extremely super bit little "
            "more less".split())


def _num(tok):
    tok = tok.lower()
    if tok in _WORD_NUM:
        return float(_WORD_NUM[tok])
    try:
        return float(tok)
    except ValueError:
        return None


@dataclass
class BodySpec:
    name: str
    shape: str = "sphere"
    count: int = 1
    mass: float = 1.0
    bounciness: float = 0.5
    friction: float = 0.4
    drag: float = 0.0
    radius: float = 0.35
    size: float = 0.8
    drop_height: float = 3.0
    velocity: Vec = (0.0, 0.0, 0.0)
    material: str = "default"


@dataclass
class SimParams:
    prompt: str
    gravity: Vec = (0.0, 0.0, -9.81)
    gravity_label: str = "earth"
    wind: Vec = (0.0, 0.0, 0.0)
    timescale: float = 1.0
    bodies: list = field(default_factory=list)
    relative: dict = field(default_factory=dict)   # bouncier/heavier/...
    trace: list = field(default_factory=list)      # {match, effect}
    unparsed: list = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self):
        d = asdict(self)
        d["gravity"] = list(self.gravity)
        d["wind"] = list(self.wind)
        for b in d["bodies"]:
            b["velocity"] = list(b["velocity"])
        return d


def parse_prompt(prompt):
    """Prompt text -> SimParams with trace/unparsed/confidence."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    text = " " + prompt.lower().strip() + " "
    p = SimParams(prompt=prompt)
    used = set()

    def hit(match, effect, *words):
        p.trace.append({"match": match.strip(), "effect": effect})
        for w in words:
            used.update(w.split())

    # ---- gravity: explicit number > planet > zero-g > scaled
    m = re.search(r"gravity\s*(?:of|=|is|at)?\s*(-?\d+(?:\.\d+)?)", text)
    planet = next((k for k in _PLANETS if re.search(rf"\b{k}\b", text)), None)
    if re.search(r"\b(no|zero|without)\s+gravity\b|\bweightless\b|"
                 r"\bin space\b|\borbit\b", text):
        p.gravity, p.gravity_label = (0.0, 0.0, 0.0), "zero-g"
        hit("zero gravity", "gravity=(0,0,0)", "zero gravity weightless space orbit")
    elif m:
        g = abs(float(m.group(1)))
        p.gravity, p.gravity_label = (0.0, 0.0, -g), f"explicit {g} m/s^2"
        hit(m.group(0), f"gravity=-{g} m/s^2", "gravity")
    elif planet:
        g = _PLANETS[planet]
        p.gravity, p.gravity_label = (0.0, 0.0, -g), planet
        hit(planet, f"gravity=-{g} m/s^2 ({planet})", planet)
    for word, factor in (("twice", 2.0), ("double", 2.0), ("half", 0.5),
                         ("triple", 3.0)):
        if re.search(rf"\b{word}\s+(?:the\s+)?gravity\b", text):
            p.gravity = (0.0, 0.0, p.gravity[2] * factor)
            p.gravity_label += f" x{factor}"
            hit(f"{word} gravity", f"gravity x{factor}", word, "gravity")
    if re.search(r"\bunderwater\b|\bunder water\b|\bin water\b", text):
        # buoyancy leaves ~35% effective weight; water drag on bodies below
        p.gravity = (0.0, 0.0, p.gravity[2] * 0.35)
        p.gravity_label += " underwater(buoyant)"
        hit("underwater", "gravity x0.35, body drag +1.2/s", "underwater water")
        p.relative["water_drag"] = 1.2
    if re.search(r"\bstrong(?:er)? gravity\b|\bheavy gravity\b", text):
        p.gravity = (0.0, 0.0, p.gravity[2] * 1.8 if p.gravity[2] else -17.7)
        hit("strong gravity", "gravity x1.8", "strong gravity heavy")
    if re.search(r"\bweak gravity\b|\blow gravity\b|\blight gravity\b", text):
        p.gravity = (0.0, 0.0, p.gravity[2] * 0.3 if p.gravity[2] else -2.94)
        hit("low gravity", "gravity x0.3", "weak low light gravity")

    # ---- timescale
    m = re.search(r"(?:time\s*scale|timescale|speed)\s*(?:of|=|x)?\s*"
                  r"(\d+(?:\.\d+)?)\s*x?", text)
    if re.search(r"\bslow[ -]?motion\b|\bslowmo\b", text):
        p.timescale = 0.25
        hit("slow motion", "timescale=0.25", "slow motion slowmo")
    elif re.search(r"\bfast[ -]?motion\b|\bsped up\b", text):
        p.timescale = 2.0
        hit("fast motion", "timescale=2.0", "fast motion sped up")
    elif m and "wind" not in text[max(0, m.start() - 12):m.start()]:
        p.timescale = max(0.01, min(10.0, float(m.group(1))))
        hit(m.group(0), f"timescale={p.timescale}", "timescale speed scale")

    # ---- wind: speed (explicit or adjective) + direction semantics.
    # "from the west" blows toward +x; "blowing east" also toward +x.
    wind_speed = None
    m = re.search(r"wind\s*(?:of|at)?\s*(\d+(?:\.\d+)?)\s*(?:m/s|mph|km/h)?", text)
    if m:
        wind_speed = float(m.group(1))
        if "mph" in m.group(0):
            wind_speed *= 0.44704
        elif "km/h" in m.group(0):
            wind_speed /= 3.6
        hit(m.group(0), f"wind speed {wind_speed:.2f} m/s", "wind")
    else:
        for word, spd in (("hurricane", 25.0), ("storm", 18.0),
                          ("strong wind", 9.0), ("windy", 6.0),
                          ("gentle wind", 2.5), ("light breeze", 1.5),
                          ("breeze", 2.0), ("wind", 4.0)):
            if word in text:
                wind_speed = spd
                hit(word, f"wind speed {spd} m/s", word)
                break
    if re.search(r"\bno wind\b|\bcalm\b", text):
        wind_speed = 0.0
        hit("no wind", "wind=0", "no wind calm")
    if wind_speed:
        direction, how = (1.0, 0.0), "default eastward"
        dm = re.search(r"from\s+(?:the\s+)?(north|south|east|west|"
                       r"northeast|northwest|southeast|southwest)", text)
        bm = re.search(r"(?:blowing|towards?|to\s+the)\s+(?:the\s+)?"
                       r"(north|south|east|west|northeast|northwest|"
                       r"southeast|southwest)", text)
        if dm:  # from west -> toward east: negate the named compass point
            d = _DIRS[dm.group(1)]
            direction, how = (-d[0], -d[1]), f"from {dm.group(1)}"
            used.update(dm.group(0).split())
        elif bm:
            direction, how = _DIRS[bm.group(1)], f"toward {bm.group(1)}"
            used.update(bm.group(0).split())
        p.wind = (direction[0] * wind_speed, direction[1] * wind_speed, 0.0)
        p.trace.append({"match": how,
                        "effect": f"wind vector {tuple(round(v,2) for v in p.wind)}"})

    # ---- drop height / launch velocity (shared by named bodies)
    height = 3.0
    m = re.search(r"(?:from|at|height of|dropped?)\s*(\d+(?:\.\d+)?)\s*"
                  r"(?:m\b|metres?|meters?|ft|feet)", text)
    if m and "wind" not in text[max(0, m.start() - 8):m.start()]:
        height = float(m.group(1)) * (0.3048 if re.search(r"ft|feet", m.group(0)) else 1)
        hit(m.group(0), f"drop height {height:.2f} m", "metres meters metre meter ft feet height")
    velocity = [0.0, 0.0, 0.0]
    m = re.search(r"(?:thrown|launched|shot|tossed|fired|moving|speed of|"
                  r"at)\s+(?:\w+\s+){0,2}?(\d+(?:\.\d+)?)\s*m/s", text)
    if m:
        spd = float(m.group(1))
        if re.search(r"\bup(?:ward|wards)?\b|\bup in\b", text):
            velocity[2] = spd
        elif re.search(r"\bdown(?:ward)?\b", text):
            velocity[2] = -spd
        else:
            velocity[0] = spd
        hit(m.group(0), f"initial velocity {tuple(velocity)} m/s",
            "thrown launched shot tossed fired moving upward downward up down")

    # ---- bodies: count? material? object, possibly several
    found = []
    for obj, (shape, dim, def_mat) in _OBJECTS.items():
        for m in re.finditer(rf"\b{obj}s?\b", text):
            window = text[max(0, m.start() - 42):m.start()]
            material = def_mat
            for mat in _MATERIALS:
                if re.search(rf"\b{mat}\b", window):
                    material = mat
            count = 1
            cm = re.search(r"(\d+|one|two|three|four|five|six|seven|eight|"
                           r"nine|ten|eleven|twelve|twenty)\s+(?:\w+\s+){0,2}$",
                           window)
            if cm:
                count = max(1, min(200, int(_num(cm.group(1)))))
            mass, bounce, fric, drag = _MATERIALS[material]
            if obj == "feather":
                mass, bounce, drag = 0.01, 0.05, 1.8
            if obj == "balloon":
                mass, bounce, drag = 0.05, 0.4, 0.9
            spec = BodySpec(
                name=obj, shape=shape, count=count, mass=mass,
                bounciness=bounce, friction=fric, drag=drag,
                radius=dim if shape == "sphere" else 0.35,
                size=dim if shape == "box" else 0.8,
                drop_height=height, velocity=tuple(velocity),
                material=material)
            found.append((m.start(), spec))
            used.update([obj, obj + "s", material] + ([cm.group(1)] if cm else []))
            hit(m.group(0), f"{count}x {material} {obj}: mass={mass}kg "
                            f"bounce={bounce} friction={fric} drag={drag}")
            break  # one spec per object kind; count carries multiplicity
    p.bodies = [s for _, s in sorted(found)]

    # ---- qualitative modifiers (absolute if bodies named, else relative)
    very = bool(re.search(r"\b(very|extremely|super|really)\b", text))
    slight = bool(re.search(r"\b(slightly|a bit|a little)\b", text))
    mods = []
    if re.search(r"\bno bounce\b|\bdoesn'?t bounce\b|\bdead bounce\b", text):
        mods.append(("bounciness", 0.02, "no bounce"))
    elif re.search(r"\bbouncy\b|\bbounces?\b|\bbouncing\b", text):
        mods.append(("bounciness", 0.95 if very else 0.82, "bouncy"))
    if re.search(r"\bsticky\b", text):
        mods.append(("friction", 0.95, "sticky"))
    if re.search(r"\bslippery\b|\bslick\b|\bicy\b", text):
        mods.append(("friction", 0.03, "slippery"))
    if re.search(r"\bheavy\b", text) and not re.search(r"heavy gravity", text):
        mods.append(("mass_scale", 6.0 if very else 3.0, "heavy"))
    if re.search(r"\blight(?:weight)?\b", text) and not re.search(r"light (?:gravity|breeze)", text):
        mods.append(("mass_scale", 0.2, "light"))
    for key, val, word in mods:
        used.update(word.split())
        if p.bodies:
            for s in p.bodies:
                if key == "mass_scale":
                    s.mass = round(s.mass * val, 6)
                else:
                    setattr(s, key, val)
            hit(word, f"all bodies {key} -> {val}")
        else:
            p.relative[key] = val
    # relative comparatives always recorded (live-world tweaks)
    for word, key, factor in (("bouncier", "bounciness", 1.25),
                              ("less bouncy", "bounciness", 0.6),
                              ("heavier", "mass", 2.0), ("lighter", "mass", 0.5),
                              ("slower", "timescale", 0.5),
                              ("faster", "timescale", 2.0),
                              ("more friction", "friction", 1.5),
                              ("less friction", "friction", 0.5),
                              ("windier", "wind", 1.8)):
        if word in text:
            p.relative[f"{key}_factor"] = factor
            hit(word, f"relative {key} x{factor}", word)
    if "water_drag" in p.relative:
        for s in p.bodies:
            s.drag += p.relative.pop("water_drag")

    words = [w for w in re.findall(r"[a-z']+", text) if w not in _STOP]
    p.unparsed = sorted({w for w in words if w not in used
                         and w not in _MATERIALS and len(w) > 2})
    concepts = len(p.trace)
    p.confidence = round(concepts / (concepts + len(p.unparsed)), 3) if concepts else 0.0
    return p


def build_world(params):
    """SimParams (or prompt str) -> (physics.World, SimParams)."""
    p = parse_prompt(params) if isinstance(params, str) else params
    world = World(gravity=p.gravity)
    specs = p.bodies or [BodySpec(name="ball")]
    x = -1.2 * (sum(s.count for s in specs) - 1) / 2
    for s in specs:
        for i in range(s.count):
            name = s.name if s.count == 1 else f"{s.name}{i + 1}"
            kw = dict(mass=s.mass, bounciness=s.bounciness,
                      friction=s.friction, drag=s.drag)
            if s.shape == "sphere":
                world.ball((x, 0, s.drop_height), radius=s.radius,
                           velocity=s.velocity, name=name, **kw)
            else:
                world.box((x, 0, s.drop_height),
                          size=(s.size, s.size, s.size),
                          velocity=s.velocity, name=name, **kw)
            x += 1.2
    return world, p


def step_world(world, params, dt):
    """One step incl. wind drag toward the wind vector (physics.World
    has no wind; coupling k grows with body drag, so feathers drift
    far and steel barely moves). Returns collision events."""
    if params.wind != (0.0, 0.0, 0.0):
        for b in world.bodies:
            if b.sleeping:
                continue
            k = 0.04 + b.drag * 1.5
            f = 1.0 - math.exp(-k * dt)
            b.velocity = tuple(b.velocity[i] + (params.wind[i] - b.velocity[i]) * f
                               for i in range(3))
    return world.step(dt, substeps=4)


def simulate(prompt, seconds=3.0, fps=60):
    """Parse + build + run; frames + per-body metrics. Timescale
    scales simulated dt per wall frame (slow-mo really falls slower)."""
    world, p = build_world(prompt)
    dt = 1.0 / fps
    frames, bounces, apex, first_hit = [], {}, {}, {}
    for b in world.bodies:
        bounces[b.name], apex[b.name] = 0, b.position[2]
    e0 = sum(0.5 * b.mass * b.speed ** 2 for b in world.bodies)
    for i in range(int(seconds * fps) + 1):
        frames.append({"t": round(i * dt, 4),
                       "bodies": {b.name: [round(v, 4) for v in b.position]
                                  for b in world.bodies}})
        if i == int(seconds * fps):
            break
        for ev in step_world(world, p, dt * p.timescale):
            if ev.impact_speed > 0.4:
                bounces[ev.body] = bounces.get(ev.body, 0) + 1
                first_hit.setdefault(ev.body, round((i + 1) * dt, 4))
        for b in world.bodies:
            apex[b.name] = max(apex[b.name], b.position[2])
    metrics = {b.name: {
        "final": [round(v, 4) for v in b.position],
        "final_speed": round(b.speed, 4), "apex_z": round(apex[b.name], 4),
        "bounces": bounces[b.name], "first_impact_t": first_hit.get(b.name),
        "drift_x": round(frames[-1]["bodies"][b.name][0]
                         - frames[0]["bodies"][b.name][0], 4),
        "sleeping": b.sleeping} for b in world.bodies}
    return {"params": p.to_dict(), "frames": frames, "metrics": metrics,
            "kinetic_energy_start": round(e0, 4),
            "kinetic_energy_end": round(
                sum(0.5 * b.mass * b.speed ** 2 for b in world.bodies), 4)}


def apply_prompt_to_world(world, prompt, params=None):
    """Mutate a live World from a prompt; return the exact diff applied
    (gravity, per-body fields, timescale factor). Relative words
    ('bouncier') scale current values; named material words set them."""
    p = parse_prompt(prompt) if params is None else params
    diff = {"gravity": [list(world.gravity), list(p.gravity)],
            "bodies": {}, "relative": dict(p.relative)}
    world.gravity = p.gravity
    named = {s.name: s for s in p.bodies}
    for b in world.bodies:
        before = {"mass": b.mass, "bounciness": b.bounciness,
                  "friction": b.friction, "drag": b.drag}
        spec = named.get(re.sub(r"\d+$", "", b.name))
        if spec is not None:
            b.mass, b.bounciness = spec.mass, spec.bounciness
            b.friction, b.drag = spec.friction, spec.drag
        for key in ("mass", "bounciness", "friction"):
            if f"{key}_factor" in p.relative:
                v = getattr(b, key) * p.relative[f"{key}_factor"]
                setattr(b, key, min(1.0, v) if key != "mass" else v)
        if "bounciness" in p.relative:
            b.bounciness = p.relative["bounciness"]
        if "friction" in p.relative:
            b.friction = p.relative["friction"]
        if "mass_scale" in p.relative:
            b.mass *= p.relative["mass_scale"]
        b.sleeping = False
        after = {"mass": b.mass, "bounciness": b.bounciness,
                 "friction": b.friction, "drag": b.drag}
        if after != before:
            diff["bodies"][b.name] = {"before": before, "after": after}
    return diff


# ------------------------------------------------------------ digital twin
def temperature_colour(temp, lo=0.0, hi=60.0):
    """Blue -> green -> red ramp as (r,g,b) 0..1 for scene colour."""
    f = max(0.0, min(1.0, (float(temp) - lo) / max(1e-9, hi - lo)))
    if f < 0.5:
        return (0.1, 0.2 + 1.4 * f, 1.0 - 1.6 * f)
    return (0.1 + 1.8 * (f - 0.5), 0.9 - 1.2 * (f - 0.5), 0.2 - 0.2 * (f - 0.5))


def diff_states(a, b, eps=1e-6):
    """Field-level diff of two snapshots {entity: {field: value}}.
    Vectors report delta + distance; scalars report delta."""
    out = {"added": sorted(set(b) - set(a)), "removed": sorted(set(a) - set(b)),
           "changed": {}}
    for name in sorted(set(a) & set(b)):
        fields = {}
        for key in sorted(set(a[name]) | set(b[name])):
            va, vb = a[name].get(key), b[name].get(key)
            if isinstance(va, (list, tuple)) and isinstance(vb, (list, tuple)) \
                    and len(va) == len(vb) == 3:
                delta = [round(vb[i] - va[i], 6) for i in range(3)]
                dist = math.sqrt(sum(d * d for d in delta))
                if dist > eps:
                    fields[key] = {"from": list(va), "to": list(vb),
                                   "delta": delta, "distance": round(dist, 6)}
            elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                if abs(vb - va) > eps:
                    fields[key] = {"from": va, "to": vb,
                                   "delta": round(vb - va, 6)}
            elif va != vb:
                fields[key] = {"from": va, "to": vb}
        if fields:
            out["changed"][name] = fields
    out["n_changed"] = len(out["changed"])
    return out


class DigitalTwin:
    """Live twin: sensor samples in, scene + physics bodies updated.

    Bindings: ``scene`` an EasyScene (item transforms/specs move),
    ``world`` a physics.World (bodies by name move), always a plain
    ``scene_spec`` dict.  ``alpha`` is the alpha-beta position gain
    (1 = raw passthrough); ``max_jump`` metres/sample rejects lone
    outliers; ``stale_after`` seconds flags silent entities."""

    def __init__(self, scene=None, world=None, alpha=0.65, beta=0.25,
                 max_jump=3.0, stale_after=5.0, history=2000,
                 temp_alarm=55.0):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.scene, self.world = scene, world
        self.alpha, self.beta = alpha, beta
        self.max_jump, self.stale_after = max_jump, stale_after
        self.history_cap, self.temp_alarm = int(history), temp_alarm
        self.entities = {}       # name -> state dict
        self.scene_spec = {"items": []}
        self.history = []        # [{t, entities:{name:{position,...}}}]
        self.alarms = []
        self.counters = {"ingested": 0, "accepted": 0, "outliers": 0,
                         "stale_rejected": 0, "duplicates": 0,
                         "teleports": 0, "anomalies": 0}
        self._residuals = []     # prediction-vs-sample distances
        self._pending = {}       # name -> [pos, streak] outlier candidate
        self._latencies = []

    # -- registration ---------------------------------------------------
    def add_entity(self, name, shape="sphere", at=(0, 0, 0.5), **kw):
        if name in self.entities:
            raise ValueError(f"entity {name!r} already exists")
        st = {"position": [float(v) for v in at], "velocity": [0.0] * 3,
              "rotation": [0.0] * 3, "scale": 1.0, "sensors": {},
              "shape": shape, "last_t": None, "samples": 0}
        st.update(kw)
        self.entities[name] = st
        self.scene_spec["items"].append(
            {"shape": shape, "name": name, "at": list(st["position"]),
             "rotate": list(st["rotation"]), "scale": st["scale"]})
        if self.scene is not None and name not in self.scene.names:
            self.scene.add(shape, at=tuple(st["position"]), name=name)
        if self.world is not None and not any(
                b.name == name for b in self.world.bodies):
            if shape in ("sphere", "ball"):
                self.world.ball(tuple(st["position"]), name=name)
            else:
                self.world.box(tuple(st["position"]), name=name)
        return st

    def _ensure(self, name, sample):
        if name not in self.entities:
            self.add_entity(name, shape=sample.get("shape", "sphere"),
                            at=sample.get("position") or sample.get("pos")
                            or (0, 0, 0.5))

    # -- ingest ---------------------------------------------------------
    def ingest(self, sample):
        """One sample: {t, entity, position?, velocity?, rotation?,
        scale?, sensors?{...}} or {t, entities:{name:{...}}}.
        Returns {accepted:[names], rejected:{name:reason}}."""
        if not isinstance(sample, dict):
            raise TypeError("sample must be a dict")
        t = sample.get("t", sample.get("timestamp", sample.get("time")))
        if t is None:
            raise ValueError("sample needs t/timestamp")
        t = float(t)
        if "entities" in sample:
            report = {"accepted": [], "rejected": {}}
            for name, sub in sample["entities"].items():
                r = self.ingest(dict(sub, t=t, entity=name))
                report["accepted"] += r["accepted"]
                report["rejected"].update(r["rejected"])
            return report
        name = sample.get("entity") or sample.get("id") or sample.get("name")
        if not name:
            raise ValueError("sample needs entity/id/name")
        self.counters["ingested"] += 1
        if "received_t" in sample:
            self._latencies.append(float(sample["received_t"]) - t)
        self._ensure(name, sample)
        st = self.entities[name]
        if st["last_t"] is not None and t < st["last_t"]:
            self.counters["stale_rejected"] += 1
            return {"accepted": [], "rejected": {name: "out_of_order"}}
        if st["last_t"] is not None and t == st["last_t"]:
            self.counters["duplicates"] += 1
            return {"accepted": [], "rejected": {name: "duplicate_t"}}
        dt = (t - st["last_t"]) if st["last_t"] is not None else None
        raw = sample.get("position", sample.get("pos"))
        if raw is not None:
            raw = [float(v) for v in raw]
            if len(raw) != 3 or not all(math.isfinite(v) for v in raw):
                raise ValueError(f"position must be 3 finite numbers: {raw!r}")
            if dt:
                # residual vs constant-velocity prediction (anomaly signal)
                pred = [st["position"][i] + st["velocity"][i] * dt
                        for i in range(3)]
                resid = math.dist(pred, raw)
                jump = math.dist(st["position"], raw)
                if self.max_jump and jump > self.max_jump:
                    pend = self._pending.get(name)
                    if pend and math.dist(pend[0], raw) < 0.5:
                        pend[1] += 1
                    else:
                        pend = [raw, 1]
                        self._pending[name] = pend
                    if pend[1] < 3:      # lone spike: hold, don't move twin
                        self.counters["outliers"] += 1
                        return {"accepted": [],
                                "rejected": {name: "outlier_jump"}}
                    self.counters["teleports"] += 1   # sustained: real move
                    self._pending.pop(name, None)
                    st["position"], st["velocity"] = raw, [0.0] * 3
                else:
                    self._pending.pop(name, None)
                    sigma = (math.sqrt(sum(r * r for r in self._residuals)
                                       / len(self._residuals))
                             if len(self._residuals) >= 8 else None)
                    if sigma and resid > max(0.6, 4 * sigma):
                        self.counters["anomalies"] += 1
                        self.alarms.append({"t": t, "entity": name,
                                            "kind": "residual_anomaly",
                                            "residual": round(resid, 4)})
                    self._residuals.append(resid)
                    # alpha-beta filter: predict, then correct pos+velocity
                    st["position"] = [pred[i] + self.alpha * (raw[i] - pred[i])
                                      for i in range(3)]
                    st["velocity"] = [st["velocity"][i]
                                      + (self.beta / dt) * (raw[i] - pred[i])
                                      for i in range(3)]
            else:
                st["position"] = raw
        if sample.get("velocity") is not None:
            st["velocity"] = [float(v) for v in sample["velocity"]]
        if sample.get("rotation") is not None:
            st["rotation"] = [float(v) for v in sample["rotation"]]
        if sample.get("scale") is not None:
            st["scale"] = float(sample["scale"])
        for key, val in (sample.get("sensors") or {}).items():
            val = float(val)
            old = st["sensors"].get(key)
            st["sensors"][key] = val if old is None else \
                old + 0.5 * (val - old)          # EMA for scalar sensors
            if key in ("temperature", "temp") and val >= self.temp_alarm:
                self.alarms.append({"t": t, "entity": name,
                                    "kind": "temperature_high",
                                    "value": val})
        st["last_t"], st["samples"] = t, st["samples"] + 1
        self.counters["accepted"] += 1
        self._apply(name)
        self.history.append({"t": t, "entities": {
            n: {"position": list(s["position"]),
                "velocity": list(s["velocity"])}
            for n, s in self.entities.items()}})
        if len(self.history) > self.history_cap:
            del self.history[:len(self.history) - self.history_cap]
        return {"accepted": [name], "rejected": {}}

    def _apply(self, name):
        """Push entity state into scene_spec + EasyScene + physics body."""
        st = self.entities[name]
        for item in self.scene_spec["items"]:
            if item["name"] == name:
                item["at"] = list(st["position"])
                item["rotate"] = list(st["rotation"])
                item["scale"] = st["scale"]
                temp = st["sensors"].get("temperature",
                                         st["sensors"].get("temp"))
                if temp is not None:
                    item["color"] = [round(c, 4)
                                     for c in temperature_colour(temp)]
        if self.scene is not None and name in self.scene.names:
            idx = self.scene.names.index(name)
            spec = self.scene._specs[idx]
            old = spec.get("at", [0, 0, 0])
            delta = [st["position"][i] - old[i] for i in range(3)]
            start, end = self.scene._part_span(idx)
            for j in range(start, end):
                mesh, mat, pos, rot, scale, shadow = self.scene._items[j]
                self.scene._items[j] = (
                    mesh, mat, tuple(pos[i] + delta[i] for i in range(3)),
                    tuple(st["rotation"]), st["scale"], shadow)
            spec["at"] = list(st["position"])
            spec["rotate"] = list(st["rotation"])
            spec["scale"] = st["scale"]
        if self.world is not None:
            for b in self.world.bodies:
                if b.name == name:
                    b.position = tuple(st["position"])
                    b.velocity = tuple(st["velocity"])
                    b.rotation = tuple(st["rotation"])
                    b.sleeping = False

    def ingest_stream(self, samples, max_n=None):
        """Consume an iterable/generator of samples (live feed shape)."""
        n = 0
        for sample in samples:
            self.ingest(sample)
            n += 1
            if max_n and n >= max_n:
                break
        return n

    def ingest_jsonl(self, text):
        return self.ingest_stream(
            json.loads(line) for line in text.splitlines() if line.strip())

    def ingest_csv(self, text):
        """CSV with header t,entity,x,y,z[,vx,vy,vz,temperature]."""
        def rows():
            for row in csv.DictReader(io.StringIO(text)):
                s = {"t": float(row["t"]), "entity": row["entity"],
                     "position": [float(row[k]) for k in ("x", "y", "z")]}
                if row.get("vx"):
                    s["velocity"] = [float(row[k]) for k in ("vx", "vy", "vz")]
                if row.get("temperature"):
                    s["sensors"] = {"temperature": float(row["temperature"])}
                yield s
        return self.ingest_stream(rows())

    # -- state / diff / predict -----------------------------------------
    def snapshot(self):
        return {n: {"position": list(s["position"]),
                    "velocity": list(s["velocity"]),
                    "rotation": list(s["rotation"]), "scale": s["scale"],
                    **{f"sensor.{k}": v for k, v in s["sensors"].items()}}
                for n, s in self.entities.items()}

    def diff_since(self, snapshot, eps=1e-6):
        return diff_states(snapshot, self.snapshot(), eps=eps)

    def predict(self, horizon, dt=1 / 60):
        """Future state: bound bodies run the real rigid solver on a
        clone (bounces included); unbound entities go kinematic with
        acceleration regressed from history. Uncertainty (m) grows
        with horizon and observed residual noise."""
        if horizon <= 0:
            raise ValueError("horizon must be > 0")
        noise = (math.sqrt(sum(r * r for r in self._residuals)
                           / len(self._residuals)) if self._residuals else 0.05)
        out = {}
        bound = {}
        if self.world is not None:
            clone = World(gravity=self.world.gravity, ground_z=None)
            clone.colliders = list(self.world.colliders)
            for b in self.world.bodies:
                if b.name in self.entities:
                    nb = RigidBody(b.position, b.velocity, b.shape,
                                   radius=b.radius,
                                   half_extents=b.half_extents, mass=b.mass,
                                   bounciness=b.bounciness,
                                   friction=b.friction, drag=b.drag,
                                   name=b.name)
                    clone.add(nb)
                    bound[b.name] = nb
            steps = max(1, int(round(horizon / dt)))
            for _ in range(steps):
                clone.step(horizon / steps, substeps=2)
        for name, st in self.entities.items():
            if name in bound:
                pos = list(bound[name].position)
                vel = list(bound[name].velocity)
                method = "physics_clone"
            else:
                acc = self._accel(name)
                pos = [st["position"][i] + st["velocity"][i] * horizon
                       + 0.5 * acc[i] * horizon ** 2 for i in range(3)]
                vel = [st["velocity"][i] + acc[i] * horizon for i in range(3)]
                method = "kinematic_regression"
            out[name] = {"position": [round(v, 4) for v in pos],
                         "velocity": [round(v, 4) for v in vel],
                         "method": method,
                         "uncertainty_m": round(noise + 0.15 * noise * horizon
                                                + 0.02 * horizon ** 2, 4)}
        return {"horizon": horizon, "entities": out}

    def _accel(self, name):
        pts = [(h["t"], h["entities"][name]["velocity"])
               for h in self.history[-12:] if name in h["entities"]]
        if len(pts) < 2 or pts[-1][0] == pts[0][0]:
            return [0.0] * 3
        span = pts[-1][0] - pts[0][0]
        return [(pts[-1][1][i] - pts[0][1][i]) / span for i in range(3)]

    def interpolate(self, t):
        """History state at t (linear between samples; clamps outside,
        flagged extrapolated)."""
        if not self.history:
            raise ValueError("no history yet -- ingest samples first")
        # per-entity series sorted by t (entities may interleave clocks)
        series = {}
        for h in self.history:
            for name, st in h["entities"].items():
                series.setdefault(name, {})[h["t"]] = st["position"]
        ents, extrapolated = {}, False
        for name, by_t in series.items():
            ts = sorted(by_t)
            if t <= ts[0]:
                pos, extrapolated = by_t[ts[0]], extrapolated or t < ts[0]
            elif t >= ts[-1]:
                pos, extrapolated = by_t[ts[-1]], extrapolated or t > ts[-1]
            else:
                pos = by_t[ts[-1]]
                for ta, tb in zip(ts, ts[1:]):
                    if ta <= t <= tb:
                        f = (t - ta) / max(1e-12, tb - ta)
                        pos = [by_t[ta][i] + f * (by_t[tb][i] - by_t[ta][i])
                               for i in range(3)]
                        break
            ents[name] = {"position": list(pos)}
        return {"t": t, "extrapolated": extrapolated, "entities": ents}

    def stale_entities(self, now):
        return sorted(n for n, s in self.entities.items()
                      if s["last_t"] is None
                      or now - s["last_t"] > self.stale_after)

    def metrics(self, now=None):
        res = self._residuals
        return {
            "counters": dict(self.counters),
            "entities": len(self.entities),
            "history": len(self.history),
            "residual_rmse_m": round(math.sqrt(
                sum(r * r for r in res) / len(res)), 5) if res else None,
            "residual_mae_m": round(sum(res) / len(res), 5) if res else None,
            "mean_latency_s": round(sum(self._latencies)
                                    / len(self._latencies), 5)
            if self._latencies else None,
            "alarms": len(self.alarms),
            "stale": self.stale_entities(now) if now is not None else [],
        }

    # -- persistence ------------------------------------------------------
    def to_dict(self):
        d = {"alpha": self.alpha, "beta": self.beta,
             "max_jump": self.max_jump, "stale_after": self.stale_after,
             "entities": copy.deepcopy(self.entities),
             "scene_spec": copy.deepcopy(self.scene_spec),
             "counters": dict(self.counters), "alarms": self.alarms,
             "history": self.history[-200:]}
        d["checksum"] = hashlib.sha256(json.dumps(
            d, sort_keys=True, default=str).encode()).hexdigest()[:16]
        return d

    @classmethod
    def from_dict(cls, d, scene=None, world=None):
        twin = cls(scene=scene, world=world, alpha=d["alpha"],
                   beta=d["beta"], max_jump=d["max_jump"],
                   stale_after=d["stale_after"])
        twin.entities = copy.deepcopy(d["entities"])
        twin.scene_spec = copy.deepcopy(d["scene_spec"])
        twin.counters.update(d["counters"])
        twin.alarms = list(d["alarms"])
        twin.history = list(d["history"])
        for name in twin.entities:
            if scene is not None and name not in scene.names:
                st = twin.entities[name]
                scene.add(st.get("shape", "sphere"),
                          at=tuple(st["position"]), name=name)
            twin._apply(name)
        return twin
