"""AI director / environment / film / procedural world -- wave26.

One-call, prompt-driven filmmaking for agents (no GUI, no LLM key needed:
parsing is deterministic keyword/grammar based, so the same prompt+seed
always plans the same film -- honest scope, not a cloud model).

    from ashen_easy.ai_director import make_film, plan_shots, world_from_prompt
    make_film("EXT. NEON CITY - SUNSET\\nA hero crosses the rainy street.",
              "film.mp4", seconds=6, fps=12, width=640, height=360, seed=7)
    shots = plan_shots("a robot wakes in a foggy forest", seconds=12)
    world = world_from_prompt("snowy mountain terrain at dawn", seed=3)

World space is Y-up metres (pbr_raster convention); ``to_easy_spec``
converts a world to the golden-path Z-up spec dict for make_scene().
Rendering uses the software PBR rasterizer, so it works headless.
"""
from __future__ import annotations

import hashlib, json, math, os, random, re, subprocess, tempfile
from dataclasses import dataclass, field, asdict

import numpy as np

__all__ = ["Shot", "EnvironmentPreset", "ENV_PRESETS", "CAMERA_MOVES",
           "SHOT_TYPES", "plan_shots", "camera_at", "assemble_edit",
           "environment_from_prompt", "make_hdri", "save_hdri",
           "generate_world", "world_from_prompt", "to_easy_spec",
           "build_pbr_scene", "render_world_frame", "parse_script",
           "make_film", "cheat_sheet", "describe"]


def _seeded(*parts):
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16)


def _clamp(v, lo, hi): return max(lo, min(hi, v))


def _has(text, words):
    return any(re.search(r"\b" + re.escape(w) + r"s?\b", text) for w in words)
def _lerp(a, b, t): return a + (b - a) * t
def _smooth(t):
    t = np.clip(t, 0.0, 1.0); return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- environment
@dataclass
class EnvironmentPreset:
    name: str
    sun_dir: tuple          # toward the sun, Y-up
    sun_color: tuple
    sun_intensity: float
    zenith: tuple; horizon: tuple; ground: tuple
    fog_density: float = 0.0
    fog_color: tuple = (0.7, 0.75, 0.8)
    exposure: float = 1.0
    precipitation: str = "none"     # none | rain | snow
    precip_rate: float = 0.0        # 0..1
    wind: tuple = (0.0, 0.0)        # x,z m/s-ish for particles/trees
    cloud_cover: float = 0.2
    stars: float = 0.0
    ground_color: str = "#5a6b4a"
    water_color: str = "#1d4e63"
    keywords: tuple = ()

    def to_dict(self): return asdict(self)


def _env(name, sun, scol, si, zen, hor, gnd, **kw):
    return EnvironmentPreset(name, sun, scol, si, zen, hor, gnd, **kw)


ENV_PRESETS = {p.name: p for p in [
    _env("dawn", (-0.8, 0.18, 0.25), (1, .72, .5), 2.2, (.12, .22, .45),
         (.95, .62, .42), (.08, .07, .06), fog_density=.012, cloud_cover=.3,
         keywords=("dawn", "sunrise", "early morning")),
    _env("noon", (0.35, 0.9, 0.25), (1, .97, .9), 3.4, (.07, .2, .5),
         (.55, .65, .75), (.1, .09, .07), cloud_cover=.15,
         keywords=("noon", "midday", "sunny", "bright day", "daytime")),
    _env("golden_hour", (-0.85, 0.3, 0.3), (1, .78, .52), 2.8,
         (.15, .28, .52), (.98, .7, .45), (.09, .07, .05), cloud_cover=.25,
         keywords=("golden hour", "golden", "warm evening")),
    _env("sunset", (-0.95, 0.12, 0.2), (1, .55, .32), 2.4, (.1, .14, .38),
         (1.0, .5, .3), (.06, .05, .05), fog_density=.01, cloud_cover=.35,
         keywords=("sunset", "dusk sun", "evening sky")),
    _env("dusk", (-0.7, 0.05, 0.2), (.9, .5, .45), 1.1, (.05, .08, .25),
         (.55, .32, .35), (.04, .04, .05), fog_density=.016, stars=.25,
         keywords=("dusk", "twilight", "blue hour")),
    _env("night", (0.4, 0.55, -0.3), (.65, .75, 1), .55, (.008, .015, .05),
         (.05, .08, .16), (.015, .015, .02), fog_density=.012, stars=1.0,
         exposure=1.15, ground_color="#2c3540",
         keywords=("night", "midnight", "moonlight", "starry", "neon night")),
    _env("overcast", (0.2, 0.85, 0.1), (.92, .95, 1), 1.5, (.32, .38, .45),
         (.62, .66, .7), (.12, .12, .11), fog_density=.02, cloud_cover=.95,
         keywords=("overcast", "cloudy", "grey", "gray", "gloomy")),
    _env("rain", (-0.3, 0.6, 0.2), (.8, .87, 1), 1.25, (.16, .22, .32),
         (.45, .52, .6), (.06, .07, .07), fog_density=.02, cloud_cover=1.0,
         precipitation="rain", precip_rate=.75, wind=(1.6, .4),
         ground_color="#3d4a42", keywords=("rain", "rainy", "downpour", "wet street")),
    _env("storm", (-0.5, 0.45, 0.2), (.75, .82, 1), 1.6, (.07, .1, .2),
         (.3, .36, .45), (.04, .05, .05), fog_density=.026, cloud_cover=1.0,
         precipitation="rain", precip_rate=1.0, wind=(4.5, 1.2),
         ground_color="#333d38", keywords=("storm", "thunder", "tempest")),
    _env("snow", (0.3, 0.55, 0.25), (.95, .97, 1), 2.0, (.35, .48, .68),
         (.82, .87, .94), (.55, .6, .68), fog_density=.018, cloud_cover=.8,
         precipitation="snow", precip_rate=.7, wind=(.8, .2),
         ground_color="#e8eef4", water_color="#7aa8c4",
         keywords=("snow", "snowy", "winter", "blizzard", "frozen")),
    _env("fog", (0.25, 0.6, 0.2), (.95, .96, .95), 1.4, (.5, .56, .6),
         (.74, .78, .8), (.3, .32, .3), fog_density=.034, cloud_cover=.9,
         keywords=("fog", "foggy", "mist", "misty", "haze")),
    _env("desert_noon", (0.5, 0.95, 0.2), (1, .94, .82), 3.8,
         (.08, .24, .55), (.85, .75, .58), (.45, .34, .2), fog_density=.008,
         fog_color=(.85, .75, .58), ground_color="#d9b078",
         keywords=("desert", "dunes", "sahara", "arid")),
    _env("forest_shade", (-0.45, 0.75, 0.3), (1, .95, .8), 2.5,
         (.1, .3, .42), (.5, .62, .52), (.05, .09, .04), fog_density=.018,
         fog_color=(.55, .68, .58), ground_color="#3f5a34",
         keywords=("forest", "jungle", "woods", "canopy")),
]}
_ENV_ALIASES = {"morning": "dawn", "evening": "sunset", "day": "noon"}


def environment_from_prompt(prompt, default="golden_hour"):
    """Pick (and blend weather onto) an environment preset from words.

    Weather words compose: 'rainy neon city at night' -> night + rain."""
    text = str(prompt).lower()
    # time-of-day wins when named; weather/biome compose on top below
    time_names = ("dawn", "noon", "golden_hour", "sunset", "dusk", "night")
    pool = [ENV_PRESETS[n] for n in time_names
            if _has(text, ENV_PRESETS[n].keywords)] \
        or list(ENV_PRESETS.values())
    best, score = None, 0
    for p in pool:
        s = sum(len(k) for k in p.keywords if _has(text, (k,)))
        if p.name in ("desert_noon", "forest_shade"): s *= 1.6
        if s > score: best, score = p, s
    if best is None:
        for word, name in _ENV_ALIASES.items():
            if re.search(rf"\b{word}\b", text): best = ENV_PRESETS[name]; break
    if best is None: best = ENV_PRESETS[default]
    env = EnvironmentPreset(**{**asdict(best), "keywords": best.keywords})
    # compose precipitation / fog / wind modifiers on top of time-of-day
    if env.precipitation == "none":
        if _has(text, ("rain", "rainy", "downpour", "storm")):
            env.precipitation, env.precip_rate = "rain", .8
            env.cloud_cover = max(env.cloud_cover, .9)
            env.fog_density = max(env.fog_density, .03)
            env.wind = (2.0, .5)
        elif _has(text, ("snow", "snowy", "blizzard")):
            env.precipitation, env.precip_rate = "snow", .7
            env.ground_color = "#e8eef4"
    if _has(text, ("fog", "foggy", "mist", "misty")):
        env.fog_density = max(env.fog_density, .03)
    if _has(text, ("wind", "windy")) and env.wind == (0.0, 0.0): env.wind = (2.5, .6)
    if _has(text, ("desert", "dune", "sahara")):
        env.ground_color = "#d9b078"
    if _has(text, ("forest", "jungle", "woods")) \
            and env.precipitation != "snow":
        env.ground_color = "#3f5a34"
    if _has(text, ("neon",)) and env.name not in ("night", "dusk", "rain"):
        env = EnvironmentPreset(**{**asdict(ENV_PRESETS["night"]),
                                   "keywords": ("neon",)})
        if _has(text, ("rain", "rainy")):
            env.precipitation, env.precip_rate = "rain", .8
    return env


def _value_noise(rng, w, h, cells):
    g = rng.random((cells + 1, cells + 1))
    ys, xs = np.linspace(0, cells, h), np.linspace(0, cells, w)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = _smooth(xs - x0), _smooth(ys - y0)
    x1, y1 = np.minimum(x0 + 1, cells), np.minimum(y0 + 1, cells)
    top = g[np.ix_(y0, x0)] * (1 - fx) + g[np.ix_(y0, x1)] * fx
    bot = g[np.ix_(y1, x0)] * (1 - fx) + g[np.ix_(y1, x1)] * fx
    return top * (1 - fy[:, None]) + bot * fy[:, None]


def make_hdri(env, width=512, seed=0):
    """Procedural equirect HDR sky (float32 HxWx3, linear): gradient,
    sun disc+halo, seeded fbm clouds, stars. Feeds pbr_raster.Environment
    directly and save_hdri() writes a real Radiance .hdr."""
    if isinstance(env, str): env = ENV_PRESETS[env]
    h, w = width // 2, width
    v = (np.arange(h) + .5) / h; u = (np.arange(w) + .5) / w
    phi, theta = v * math.pi, (u - .5) * 2 * math.pi
    d = np.stack([np.sin(phi)[:, None] * np.cos(theta)[None, :],
                  np.cos(phi)[:, None] * np.ones((1, w)),
                  np.sin(phi)[:, None] * np.sin(theta)[None, :]], -1)
    t = np.clip(d[..., 1:2], 0, 1) ** .55
    img = np.array(env.horizon) * (1 - t) + np.array(env.zenith) * t
    img = np.where(d[..., 1:2] > 0, img,
                   np.array(env.ground) * (.7 + .3 * np.clip(-d[..., 1:2], 0, 1)))
    sun = np.array(env.sun_dir, float); sun /= np.linalg.norm(sun)
    cosang = d @ sun
    img += (np.clip(cosang, 0, 1) ** 1200)[..., None] * (6 * env.sun_intensity) \
        * np.array(env.sun_color)
    img += (np.clip(cosang, 0, 1) ** 10)[..., None] * .3 * np.array(env.sun_color)
    if env.cloud_cover > .03:
        rng = np.random.default_rng(_seeded("clouds", seed, env.name))
        cloud = sum(_value_noise(rng, w, h, c) / (i + 1)
                    for i, c in enumerate((4, 8, 16, 32)))
        cloud /= cloud.max()
        mask = np.clip((cloud - (1 - env.cloud_cover)) * 3, 0, 1) \
            * np.clip(d[..., 1] * 2.2, 0, 1)
        lit = .35 + .65 * np.clip(cosang, 0, 1)
        cloud_rgb = (np.array(env.horizon) * .75 + .25) * lit[..., None]
        img = img * (1 - mask[..., None] * .85) + cloud_rgb * mask[..., None] * .85
    if env.stars > 0:
        rng = np.random.default_rng(_seeded("stars", seed))
        n = int(900 * env.stars)
        sx, sy = rng.integers(0, w, n), rng.integers(0, h // 2, n)
        img[sy, sx] += rng.random((n, 1)) * 2.5
    return img.astype(np.float32)


def save_hdri(env, path, width=512, seed=0):
    """Write Radiance RGBE .hdr (flat scanlines, valid for any reader)."""
    img = make_hdri(env, width, seed)
    h, w = img.shape[:2]
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {h} +X {w}\n".encode())
        m = img.max(axis=2)
        e = np.zeros_like(m)
        nz = m > 1e-32
        mant, exp = np.frexp(np.where(nz, m, 1.0))
        scale = np.where(nz, mant * 256.0 / np.where(nz, m, 1.0), 0)
        rgbe = np.zeros((h, w, 4), np.uint8)
        rgbe[..., :3] = np.clip(img * scale[..., None], 0, 255).astype(np.uint8)
        rgbe[..., 3] = np.where(nz, exp + 128, 0).astype(np.uint8)
        f.write(rgbe.tobytes())
    return {"path": str(path), "width": w, "height": h,
            "bytes": os.path.getsize(path), "max_value": float(img.max())}


# ------------------------------------------------------------------- director
SHOT_TYPES = {  # name: (distance m, height m, lens mm, subject framing)
    "aerial": (42, 26, 24), "establishing": (30, 9, 24), "wide": (18, 4.5, 28),
    "full": (11, 2.6, 35), "medium": (7, 2.0, 40), "medium_close": (4.5, 1.8, 50),
    "closeup": (2.6, 1.7, 65), "extreme_closeup": (1.4, 1.6, 85),
    "detail": (3.2, 1.2, 55), "low_angle": (8, 0.7, 28),
    "high_angle": (9, 7, 35), "over_shoulder": (3.6, 1.9, 50),
    "reaction": (3.4, 1.8, 55), "insert": (2.2, 1.0, 60),
}
CAMERA_MOVES = ("static", "push_in", "pull_out", "orbit", "arc", "pan",
                "tilt", "dolly_track", "crane_up", "crane_down",
                "handheld", "whip_pan", "dolly_zoom")
_TRANSITIONS = ("cut", "dissolve", "fade", "match_cut", "whip")
_STYLES = {  # style: (pace multiplier, preferred moves, lens bias mm)
    "cinematic": (1.0, ("push_in", "orbit", "crane_up", "dolly_track"), 0),
    "documentary": (1.15, ("handheld", "pan", "dolly_track", "static"), -5),
    "action": (0.55, ("handheld", "whip_pan", "orbit", "push_in"), -8),
    "horror": (1.3, ("push_in", "static", "dolly_zoom", "pan"), 10),
    "music_video": (0.7, ("orbit", "crane_down", "dolly_zoom", "arc"), -5),
    "product": (0.9, ("orbit", "push_in", "arc", "static"), 15),
    "calm": (1.4, ("static", "pan", "crane_up", "pull_out"), 5),
}
_EMOTION_SHOT = [
    (("fear", "scared", "horror", "terrified", "danger"), "closeup", "push_in"),
    (("joy", "happy", "laugh", "celebrat", "dance"), "medium", "orbit"),
    (("sad", "cry", "loss", "alone", "goodbye"), "medium_close", "pull_out"),
    (("run", "chase", "fight", "battle", "escape", "race"), "wide", "dolly_track"),
    (("discover", "reveal", "wonder", "amazing", "secret"), "closeup", "dolly_zoom"),
    (("city", "world", "kingdom", "planet", "landscape", "valley"), "aerial", "crane_down"),
    (("talk", "says", "asks", "tells", "dialogue", "argue"), "over_shoulder", "static"),
    (("hand", "key", "letter", "object", "pick", "open"), "insert", "push_in"),
]


@dataclass
class Shot:
    index: int; beat: str; shot_type: str; move: str
    duration: float; lens_mm: float; transition_in: str = "cut"
    subject: tuple = (0.0, 1.2, 0.0)
    azimuth_deg: float = -35.0     # camera side; kept on one axis (180 rule)
    purpose: str = ""
    start: float = 0.0             # filled by assemble_edit

    @property
    def fov_deg(self): return 2 * math.degrees(math.atan(12.0 / self.lens_mm))

    def to_dict(self):
        d = asdict(self); d["fov_deg"] = round(self.fov_deg, 2); return d


def _beats(script):
    if isinstance(script, (list, tuple)):
        return [str(b).strip() for b in script if str(b).strip()]
    text = str(script).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()
             and not re.match(r"(INT|EXT)\.", ln.strip(), re.I)]
    if len(lines) > 1: return lines
    parts = re.split(r"(?<=[.!?])\s+|;\s*|\bthen\b\s*", text)
    return [p.strip(" .") for p in parts if len(p.strip()) > 2] or [text]


def plan_shots(script, seconds=12.0, style="cinematic", seed=0,
               subject=(0.0, 1.2, 0.0), aspect="16:9"):
    """Script/prompt -> shot list: coverage pattern (establish -> develop
    -> close -> resolve), emotion-mapped framing/moves, one camera axis,
    durations weighted by beat length and style pace, summing to seconds."""
    if style not in _STYLES:
        raise ValueError(f"style must be one of {sorted(_STYLES)}, got {style!r}")
    if seconds <= 0: raise ValueError("seconds must be > 0")
    beats = _beats(script)
    pace, moves, lens_bias = _STYLES[style]
    rng = random.Random(_seeded("director", seed, style, script if isinstance(script, str) else len(beats)))
    # expand short scripts to real coverage; trim long ones to >=1.2s/shot
    max_shots = max(1, int(seconds / 1.2))
    plan = []
    if len(beats) == 1:
        plan = [(beats[0], t) for t in
                ("establishing", "wide", "medium", "closeup", "wide")]
    else:
        for i, b in enumerate(beats):
            t = ("establishing" if i == 0 else
                 "wide" if i == len(beats) - 1 else None)
            plan.append((b, t))
    plan = plan[:max_shots]
    weights, shots = [], []
    axis = rng.choice((-35.0, 35.0))          # 180-degree rule: one side
    for i, (beat, forced) in enumerate(plan):
        low = beat.lower()
        shot_type, move = forced, None
        for keys, st, mv in _EMOTION_SHOT:
            if any(k in low for k in keys):
                shot_type = shot_type or st; move = mv; break
        if shot_type is None:
            shot_type = ("medium", "medium_close", "full", "detail",
                         "reaction")[i % 5]
        if move is None:
            move = moves[i % len(moves)] if i else "crane_down"
        if i == len(plan) - 1 and len(plan) > 2: move = "pull_out"
        dist, height, lens = SHOT_TYPES[shot_type]
        weights.append((0.7 + min(len(beat), 90) / 90.0) * pace *
                       (1.25 if shot_type in ("establishing", "aerial") else 1.0))
        shots.append(Shot(i, beat, shot_type, move, 0.0,
                          float(_clamp(lens + lens_bias, 16, 135)),
                          "fade" if i == 0 else
                          ("dissolve" if shot_type == "aerial" else "cut"),
                          tuple(subject),
                          axis + rng.uniform(-14, 14),
                          {"establishing": "place", "aerial": "place",
                           "closeup": "emotion", "reaction": "emotion",
                           "insert": "detail", "detail": "detail"}.get(
                               shot_type, "action")))
    total = sum(weights)
    for s, wgt in zip(shots, weights):
        s.duration = round(seconds * wgt / total, 3)
    shots[-1].duration = round(seconds - sum(s.duration for s in shots[:-1]), 3)
    return shots


def camera_at(shot, t):
    """Camera pose at t in [0,1] of a shot -> (position, look_at, fov_deg).
    Eased moves; handheld adds seeded micro-noise; dolly_zoom counter-moves
    distance vs fov (Vertigo effect)."""
    t = _clamp(t, 0.0, 1.0); e = _smooth(t)
    dist, height, _ = SHOT_TYPES[shot.shot_type]
    az = math.radians(shot.azimuth_deg)
    fov = shot.fov_deg
    d, h, az_off, look_off = dist, height, 0.0, np.zeros(3)
    m = shot.move
    if m == "push_in": d = _lerp(dist, dist * .55, e)
    elif m == "pull_out": d = _lerp(dist * .6, dist * 1.25, e)
    elif m == "orbit": az_off = math.radians(_lerp(-38, 38, e))
    elif m == "arc": az_off = math.radians(_lerp(-18, 18, e)); d = _lerp(dist, dist * .85, e)
    elif m == "pan": look_off = np.array([_lerp(-2.2, 2.2, e), 0, 0])
    elif m == "tilt": look_off = np.array([0, _lerp(-1.2, 1.6, e), 0])
    elif m == "dolly_track": look_off = np.array([_lerp(-3, 3, e), 0, 0])
    elif m == "crane_up": h = _lerp(height * .45, height * 1.9, e); d = _lerp(dist * .8, dist * 1.1, e)
    elif m == "crane_down": h = _lerp(height * 2.0, height * .8, e); d = _lerp(dist * 1.15, dist * .9, e)
    elif m == "whip_pan": look_off = np.array([_lerp(-6, 0, _smooth(min(t * 3, 1))), 0, 0])
    elif m == "dolly_zoom":
        d = _lerp(dist * 1.5, dist * .7, e); fov = _lerp(fov * .62, fov * 1.25, e)
    subj = np.array(shot.subject, float)
    track = look_off if m == "dolly_track" else np.zeros(3)
    pos = subj + track + np.array([math.sin(az + az_off) * d, 0,
                                   -math.cos(az + az_off) * d])
    pos[1] = max(0.35, h + (subj[1] - 1.2))
    if m == "handheld":
        rng = np.random.default_rng(_seeded("hand", shot.index, shot.beat))
        ph = rng.random(6) * 6.28
        tt = t * shot.duration
        pos = pos + .05 * np.array([math.sin(tt * 2.1 + ph[0]),
                                    math.sin(tt * 2.7 + ph[1]),
                                    math.sin(tt * 1.7 + ph[2])])
        look_off = .08 * np.array([math.sin(tt * 1.9 + ph[3]),
                                   math.sin(tt * 2.3 + ph[4]), 0])
    look = subj + look_off
    return tuple(pos), tuple(look), float(fov)


def assemble_edit(shots, fps=24):
    """Edit decision list: start times, frame counts, transition overlaps."""
    t, edl = 0.0, []
    for s in shots:
        s.start = round(t, 3)
        overlap = 0.4 if s.transition_in in ("dissolve", "fade") and edl else 0.0
        edl.append({**s.to_dict(), "frames": max(1, round(s.duration * fps)),
                    "transition_overlap_s": overlap})
        t += s.duration
    return {"shots": edl, "total_seconds": round(t, 3), "fps": fps,
            "shot_count": len(edl),
            "avg_shot_seconds": round(t / max(1, len(edl)), 3)}


# ------------------------------------------------------------- procedural world
_PALETTES = {
    "city": ["#8a8f98", "#6b7280", "#a8a29e", "#7c6f64", "#5b6472", "#9a7b5f"],
    "neon": ["#232733", "#1c2030", "#2a2438", "#1f2a33"],
    "forest": ["#2e5a2e", "#3a6b35", "#24491f", "#4a7a3a", "#5a6b2e"],
    "desert": ["#d9b078", "#c49a5e", "#e3c08a", "#b98a52"],
    "snow": ["#dfe8f0", "#c8d6e2", "#eef4f8"],
    "coast": ["#d8c49a", "#7aa8a0", "#5a8a94"],
    "terrain": ["#7a7f72", "#8a8a7a", "#6b7a5e", "#9a958a"],
    "village": ["#e8dcc8", "#d9c4a8"],
}
_WORLD_KINDS = ("city", "forest", "terrain", "desert", "coast", "village")


def _heightfield(rng, size, cells, amp, ridged=False):
    n = sum(_value_noise(rng, cells, cells, c) / (i + 1)
            for i, c in enumerate((3, 6, 12, 24)))
    n /= n.max()
    if ridged: n = 1 - np.abs(2 * n - 1)
    edge = np.linspace(-1, 1, cells)
    fall = np.clip(1 - (edge[None, :] ** 2 + edge[:, None] ** 2) * .55, .15, 1)
    return (n * amp * fall).astype(np.float32)


def _terrain_mesh(heights, size):
    cells = heights.shape[0]
    xs = np.linspace(-size / 2, size / 2, cells)
    pos = np.stack(np.meshgrid(xs, xs), -1).reshape(-1, 2)
    pos = np.column_stack([pos[:, 0], heights.ravel(), pos[:, 1]])
    idx = []
    for r in range(cells - 1):
        for c in range(cells - 1):
            a = r * cells + c
            idx += [(a, a + cells, a + 1), (a + 1, a + cells, a + cells + 1)]
    idx = np.array(idx)
    nor = np.zeros_like(pos)
    tri = pos[idx]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for k in range(3): np.add.at(nor, idx[:, k], fn)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
    uv = np.column_stack([(pos[:, 0] / size + .5), (pos[:, 2] / size + .5)])
    return pos, nor, idx, uv


def _height_at(heights, size, x, z):
    cells = heights.shape[0]
    fx = _clamp((x / size + .5) * (cells - 1), 0, cells - 1.001)
    fz = _clamp((z / size + .5) * (cells - 1), 0, cells - 1.001)
    x0, z0 = int(fx), int(fz)
    return float(_lerp(_lerp(heights[z0, x0], heights[z0, x0 + 1], fx - x0),
                       _lerp(heights[z0 + 1, x0], heights[z0 + 1, x0 + 1], fx - x0),
                       fz - z0))


def generate_world(kind="city", seed=0, size=64.0, density=1.0, env=None):
    """Seeded procedural world -> dict(kind, seed, env, items, terrain,
    stats, hash). Items are primitives {shape, at, size/radius, color,
    emissive?} in Y-up metres; same seed -> identical world (hash-checked)."""
    kind = str(kind).lower()
    if kind not in _WORLD_KINDS:
        raise ValueError(f"kind must be one of {_WORLD_KINDS}, got {kind!r}")
    rng = random.Random(_seeded("world", kind, seed))
    nrng = np.random.default_rng(_seeded("world-np", kind, seed))
    env = env or ENV_PRESETS[{"desert": "desert_noon", "forest": "forest_shade"}
                             .get(kind, "golden_hour")]
    if isinstance(env, str): env = ENV_PRESETS[env]
    items, terrain = [], None
    night = env.name in ("night", "dusk") or "neon" in str(env.keywords)

    def add(shape, at, color, **kw):
        items.append({"shape": shape, "at": [round(float(v), 3) for v in at],
                      "color": color, **kw})

    if kind in ("terrain", "desert", "coast", "forest"):
        amp = {"terrain": 9, "desert": 4.5, "coast": 3.5, "forest": 2.6}[kind]
        heights = _heightfield(nrng, size, 37, amp,
                               ridged=(kind == "terrain"))
        if kind == "coast":  # slope down to water on +x
            ramp = np.linspace(1.4, -2.2, 37)[None, :]
            heights = (heights * .45 + ramp).astype(np.float32)
        if kind == "forest": heights = np.maximum(heights - .8, 0)
        terrain = {"heights": heights, "size": size,
                   "color": {"terrain": "#6b7a5e", "desert": "#d9b078",
                             "coast": "#d8c49a", "forest": "#46603a"}[kind],
                   "snowline": 6.0 if kind == "terrain" else None}
        if kind == "coast":
            add("plane", [size * .19, .02, 0], env.water_color,
                size=[size * .7, size], material="water")
        if kind == "terrain" and env.precipitation == "snow":
            terrain["color"] = "#dfe8f0"

    if kind == "city":
        neon = night
        pal = _PALETTES["neon" if neon else "city"]
        add("plane", [0, 0, 0], "#2e3238" if neon else "#4a4d52",
            size=[size, size], material="asphalt")
        blocks = int(5 * density) or 1
        step = size / blocks
        for i in range(blocks):
            for j in range(blocks):
                cx = -size / 2 + step * (i + .5); cz = -size / 2 + step * (j + .5)
                if abs(cx) < step * .6 and abs(cz) < step * .6 and rng.random() < .7:
                    add("plane", [cx, .03, cz], "#3a5a3a", size=[step * .8] * 2)
                    for _ in range(5):
                        _tree(add, rng, cx + rng.uniform(-3, 3), 0,
                              cz + rng.uniform(-3, 3), pine=False)
                    continue
                centre = 1 - math.hypot(cx, cz) / (size * .72)
                for _ in range(rng.randint(1, 3)):
                    w, d = rng.uniform(3.5, 6.5), rng.uniform(3.5, 6.5)
                    hgt = rng.uniform(4, 10) + max(0, centre) * rng.uniform(8, 26)
                    x = cx + rng.uniform(-step / 5, step / 5)
                    z = cz + rng.uniform(-step / 5, step / 5)
                    # hero plaza + camera corridor (south-west) stay clear
                    if math.hypot(x, z) < 10 or (z < 1 and -16 < x < 7):
                        continue
                    add("box", [x, hgt / 2, z], rng.choice(pal),
                        size=[w, hgt, d], roughness=.8)
                    add("box", [x, hgt + .25, z], "#22262c", size=[w * .5, .5, d * .5])
                    if night or rng.random() < .5:  # lit windows, capped
                        for _ in range(int(_clamp(hgt / 3.2, 2, 6))):
                            wy = rng.uniform(1.2, hgt - .6)
                            side = rng.choice((-1, 1))
                            add("box", [x + rng.uniform(-w / 3, w / 3), wy,
                                        z + side * (d / 2 + .04)],
                                "#ffd9a0" if not neon else
                                rng.choice(("#00e5ff", "#ff2ea6", "#ffd9a0")),
                                size=[.55, .8, .06],
                                emissive=rng.uniform(1.2, 2.6))
        for i in range(int(blocks * 2)):  # streetlights
            x = -size / 2 + i * size / max(1, blocks * 2 - 1)
            add("cylinder", [x, 2.2, step / 2], "#33383f", radius=.07, height=4.4)
            add("sphere", [x, 4.5, step / 2], "#ffe2b0", radius=.18,
                emissive=3.0 if night else .4)

    elif kind == "village":
        add("plane", [0, 0, 0], env.ground_color, size=[size, size])
        add("plane", [0, .02, 0], "#8a7a5e", size=[size, 4.5])
        for i in range(int(14 * density)):
            x = rng.uniform(-size / 2 + 5, size / 2 - 5)
            z = rng.choice((-1, 1)) * rng.uniform(5, size / 2 - 5)
            w, hgt, d = rng.uniform(3, 5), rng.uniform(2.4, 3.6), rng.uniform(3, 4.5)
            add("box", [x, hgt / 2, z], rng.choice(
                ("#e8dcc8", "#d9c4a8", "#cbb59a", "#e3d3b8")), size=[w, hgt, d])
            add("cone", [x, hgt + 1.0, z], rng.choice(("#a34a32", "#7a4a3a", "#5e6b72")),
                radius=max(w, d) * .72, height=2.0, sides=4)
            add("box", [x, .9, z + d / 2 + .03], "#ffd9a0", size=[.7, .9, .06],
                emissive=2.0 if night else .15)
        for _ in range(int(26 * density)):
            _tree(add, rng, rng.uniform(-size / 2, size / 2), 0,
                  rng.choice((-1, 1)) * rng.uniform(4, size / 2), pine=False)

    elif kind == "forest":
        heights = terrain["heights"]
        n = int(120 * density)
        placed = 0
        for _ in range(n * 3):
            if placed >= n: break
            x, z = rng.uniform(-size / 2, size / 2), rng.uniform(-size / 2, size / 2)
            if math.hypot(x, z) < 7.5: continue      # hero clearing
            _tree(add, rng, x, _height_at(heights, size, x, z), z,
                  pine=rng.random() < .65)
            placed += 1
        for _ in range(int(28 * density)):
            x, z = rng.uniform(-size / 2, size / 2), rng.uniform(-size / 2, size / 2)
            r = rng.uniform(.3, 1.1)
            add("sphere", [x, _height_at(heights, size, x, z) + r * .4, z],
                "#7a7f7a", radius=r, scale_y=.65)

    else:  # terrain / desert / coast scatter
        heights = terrain["heights"]
        n = int((60 if kind == "desert" else 90) * density)
        for _ in range(n):
            x, z = rng.uniform(-size / 2, size / 2), rng.uniform(-size / 2, size / 2)
            y = _height_at(heights, size, x, z)
            if kind == "coast" and y < .15: continue
            if kind == "desert" and rng.random() < .35:
                _cactus(add, rng, x, y, z)
            elif kind == "terrain" and y > 5.5:
                continue
            elif rng.random() < .55:
                _tree(add, rng, x, y, z, pine=(kind == "terrain"))
            else:
                r = rng.uniform(.35, 1.4)
                add("sphere", [x, y + r * .4, z],
                    rng.choice(_PALETTES[kind]), radius=r, scale_y=.7)
    digest = hashlib.sha256(json.dumps(
        {"kind": kind, "seed": seed, "items": items}, sort_keys=True
    ).encode()).hexdigest()[:16]
    return {"kind": kind, "seed": seed, "size": size, "env": env,
            "items": items, "terrain": terrain, "hash": digest,
            "stats": {"items": len(items),
                      "emissive": sum(1 for i in items if i.get("emissive")),
                      "max_height": round(max(
                          (i["at"][1] + (i.get("size", [0, 0, 0])[1] / 2
                                         if i["shape"] == "box" else
                                         i.get("height", 0) / 2)
                           for i in items), default=0), 2)}}


def _tree(add, rng, x, y, z, pine=True):
    h = rng.uniform(2.6, 4.6)
    add("cylinder", [x, y + h * .22, z], "#5a4230", radius=.14, height=h * .45)
    green = rng.choice(_PALETTES["forest"])
    if pine:
        for k in range(3):
            add("cone", [x, y + h * (.45 + .22 * k), z], green,
                radius=1.15 * (1 - .26 * k) * rng.uniform(.85, 1.1),
                height=h * .42, sides=9)
    else:
        add("sphere", [x, y + h * .78, z], green,
            radius=rng.uniform(.95, 1.45), scale_y=.9)


def _cactus(add, rng, x, y, z):
    h = rng.uniform(1.6, 2.8)
    add("cylinder", [x, y + h / 2, z], "#3a6b45", radius=.22, height=h)
    add("cylinder", [x + .45, y + h * .62, z], "#3a6b45", radius=.14, height=h * .4)


def world_from_prompt(prompt, seed=0, density=1.0):
    """Prompt -> world: kind + environment both parsed from the words."""
    text = str(prompt).lower()
    kind = "city"
    for keys, k in ((("forest", "jungle", "woods", "pine"), "forest"),
                    (("desert", "dune", "sahara", "cactus"), "desert"),
                    (("beach", "coast", "ocean", "sea", "island", "shore"), "coast"),
                    (("village", "town", "cottage", "hamlet"), "village"),
                    (("mountain", "terrain", "valley", "hill", "landscape",
                      "canyon", "peak"), "terrain"),
                    (("city", "street", "urban", "neon", "skyline"), "city")):
        if any(w in text for w in keys): kind = k; break
    return generate_world(kind, seed=seed, density=density,
                          env=environment_from_prompt(prompt))


def to_easy_spec(world):
    """World -> golden-path spec (Z-up): make_scene(spec) compatible."""
    items = []
    for it in world["items"]:
        x, y, z = it["at"]
        item = {"shape": {"plane": "box"}.get(it["shape"], it["shape"]),
                "at": [x, z, max(0.0, y - (it.get("size", [0, 0, 0])[1] / 2
                                           if it["shape"] == "box" else 0))],
                "color": it["color"]}
        if it["shape"] == "box":
            w, h, d = it["size"]; item["size"] = [w, d, h]
        elif it["shape"] == "plane":
            w, d = it["size"]; item["size"] = [w, d, .05]
        elif it["shape"] in ("sphere", "cylinder", "cone"):
            item["radius"] = it.get("radius", .5)
            if "height" in it: item["height"] = it["height"]
        items.append(item)
    lighting = {"night": "dramatic", "dusk": "sunset", "sunset": "sunset",
                "dawn": "morning", "noon": "noon", "overcast": "overcast",
                "rain": "overcast", "storm": "dramatic"}.get(
                    world["env"].name, "morning")
    return {"lighting": lighting, "items": items}


# ------------------------------------------------------------------- rendering
def _cone_mesh(radius, height, sides=12):
    from .pbr_raster import Mesh
    pos, nor, idx = [[0, height / 2, 0]], [[0, 1, 0]], []
    for s in range(sides + 1):
        th = 2 * math.pi * s / sides
        pos.append([radius * math.cos(th), -height / 2, radius * math.sin(th)])
        n = np.array([math.cos(th), radius / max(height, .01), math.sin(th)])
        nor.append(list(n / np.linalg.norm(n)))
    for s in range(sides): idx.append((0, s + 2, s + 1))
    base = len(pos); pos.append([0, -height / 2, 0]); nor.append([0, -1, 0])
    for s in range(sides): idx.append((base, s + 1, s + 2))
    return Mesh(np.array(pos, float), np.array(nor, float), np.array(idx))


_ENV_CACHE = {}


def build_pbr_scene(world, hdri_width=256, seed=0):
    """World -> pbr_raster Scene with the env HDRI as IBL + sun light."""
    from . import pbr_raster as pr
    env = world["env"]
    key = (env.name, env.precipitation, round(env.fog_density, 4),
           env.ground_color, hdri_width, seed)
    if key not in _ENV_CACHE:
        _ENV_CACHE[key] = pr.Environment(make_hdri(env, hdri_width, seed))
    scene = pr.Scene(env=_ENV_CACHE[key],
                     light=pr.DirectionalLight(
                         direction=env.sun_dir, color=env.sun_color,
                         intensity=env.sun_intensity))
    scene.ibl_intensity = .85
    cache = {}
    def mat(color, rough=.85, emissive=0.0, metal=0.0):
        key = (color, rough, round(emissive, 2), metal)
        if key not in cache:
            cache[key] = pr.PBRMaterial(
                color=color, roughness=rough, metallic=metal,
                emissive=color if emissive else "#000000",
                emissive_strength=emissive)
        return cache[key]
    if world.get("terrain"):
        t = world["terrain"]
        pos, nor, idx, uv = _terrain_mesh(t["heights"], t["size"])
        # height/slope tint texture so terrain reads as land, not clay
        cells = t["heights"].shape[0]
        base = np.array([int(t["color"][i:i + 2], 16) for i in (1, 3, 5)], float)
        hgt = t["heights"]; hn = (hgt - hgt.min()) / max(1e-6, hgt.ptp())
        tex = base[None, None, :] * (.30 + .34 * hn[..., None])  # sRGB->linear-ish
        if t.get("snowline"):
            snow = np.clip((hgt - t["snowline"]) / 2.5, 0, 1)[..., None]
            tex = tex * (1 - snow) + np.array([150, 165, 185.]) * snow
        if world["kind"] == "coast":
            wet = np.clip((.7 - hgt) / .7, 0, 1)[..., None]
            tex = tex * (1 - wet * .45)
        scene.add(pr.Mesh(pos, nor, idx, uv),
                  pr.PBRMaterial(color="#ffffff", roughness=.95,
                                 base_color_texture=np.clip(tex, 0, 255).astype(np.uint8)))
    else:
        scene.add(pr.plane(world["size"] * 2.2), mat(env.ground_color, .95),
                  position=(0, -.02, 0))
    for it in world["items"]:
        x, y, z = it["at"]; shape = it["shape"]
        water = it.get("material") == "water"
        m = mat(it["color"], .32 if water else it.get("roughness", .85),
                it.get("emissive", 0.0), .1 if water else 0.0)
        if shape == "box":
            scene.add(pr.box(tuple(it["size"])), m, position=(x, y, z))
        elif shape == "plane":
            w, d = it["size"]
            scene.add(pr.box((w, .04, d)), m, position=(x, y, z))
        elif shape == "sphere":
            r = it.get("radius", .5)
            scene.add(pr.sphere(r, 10, 7), m, position=(x, y, z),
                      scale=(1, it.get("scale_y", 1), 1))
        elif shape == "cylinder":
            scene.add(pr.cylinder(it.get("radius", .3), it.get("height", 1), 8),
                      m, position=(x, y, z))
        elif shape == "cone":
            scene.add(_cone_mesh(it.get("radius", 1), it.get("height", 2),
                                 it.get("sides", 10)), m, position=(x, y, z))
    return scene


def _weather_overlay(img, env, frame, seed=0):
    """Deterministic rain streaks / snowflakes drawn over a rendered frame."""
    if env.precipitation == "none" or env.precip_rate <= 0: return img
    from PIL import Image, ImageDraw
    im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
    w, h = im.size
    rng = np.random.default_rng(_seeded("precip", seed, frame // 2))
    n = int(200 * env.precip_rate * w / 640)
    xs, ys = rng.random(n) * w, rng.random(n) * h
    if env.precipitation == "rain":
        dx, dy = env.wind[0] * 2.4, 10.0
        for x, y in zip(xs, ys):
            dr.line([x, y, x + dx, y + dy], fill=(190, 210, 235, 75), width=1)
    else:
        for x, y, r in zip(xs, ys, rng.random(n) * 2.2 + .8):
            dr.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 200))
    return np.asarray(im)


def render_world_frame(world, shot, t=0.5, width=640, height=360,
                       frame=0, seed=0, scene=None, bloom=False):
    # bloom defaults off: measured 13.6s vs 2.8s/frame at 480x270 here
    """One directed frame: camera from the shot, env fog/exposure/weather."""
    from . import pbr_raster as pr
    env = world["env"]
    pos, look, fov = camera_at(shot, t)
    if scene is None:  # cull behind-camera / far items before rasterizing
        fwd = np.array(look) - np.array(pos)
        fwd /= max(1e-9, np.linalg.norm(fwd))
        keep = []
        for it in world["items"]:
            d = np.array(it["at"]) - np.array(pos)
            dist = np.linalg.norm(d)
            if dist < 9 or (dist < 58 and float(d @ fwd) / max(dist, 1e-9) > -.15):
                keep.append(it)
        scene = build_pbr_scene({**world, "items": keep}, seed=seed)
    out = pr.render(scene, pr.Camera(position=pos, look_at=look, fov_deg=fov),
                    width=width, height=height, exposure=env.exposure,
                    ssao=False, ssr=False, bloom=bloom, bloom_strength=.45,
                    fog_density=env.fog_density * .4)
    return _weather_overlay(out["image"], env, frame, seed)


# ------------------------------------------------------------------------ film
def parse_script(script):
    """Screenplay-ish text -> scenes [{heading, env_prompt, world_prompt,
    beats, dialogue}]. Plain prompts become one scene."""
    text = str(script).strip()
    chunks = re.split(r"(?im)^(?=(?:INT|EXT)\.)", text)
    scenes = []
    for chunk in chunks:
        lines = [ln.strip() for ln in chunk.strip().splitlines() if ln.strip()]
        if not lines: continue
        heading, body = "", lines
        if re.match(r"(?i)(INT|EXT)\.", lines[0]):
            heading, body = lines[0], lines[1:]
        dialogue = [ln for ln in body if re.match(r"^[A-Z][A-Z ]{1,20}:", ln)]
        beats = [ln for ln in body if ln not in dialogue] or [heading or text]
        scenes.append({"heading": heading or "SCENE",
                       "prompt": (heading + " " + " ".join(body)).strip(),
                       "beats": beats, "dialogue": dialogue})
    return scenes or [{"heading": "SCENE", "prompt": text,
                       "beats": _beats(text), "dialogue": []}]


def make_film(script, out="film.mp4", seconds=None, fps=12, width=640,
              height=360, style="cinematic", seed=0, captions=True,
              dry_run=False):
    """THE one call: script/prompt -> shots -> worlds -> rendered MP4.

    Returns {ok, out, seconds, fps, frames, bytes, scenes:[{heading,
    world, env, shots}], edit}. A .json sidecar with the shot list is
    written next to the MP4. dry_run plans everything, renders nothing."""
    scenes = parse_script(script)
    total = seconds or max(4.0, 3.0 * len(scenes))
    per_scene = total / len(scenes)
    plan, all_shots = [], []
    for i, sc in enumerate(scenes):
        world = world_from_prompt(sc["prompt"], seed=seed + i)
        shots = plan_shots(sc["beats"], seconds=per_scene, style=style,
                           seed=seed + i, subject=(0, 1.4, 0))
        plan.append((sc, world, shots)); all_shots += shots
    edit = assemble_edit(all_shots, fps=fps)
    result = {"ok": True, "out": str(out), "seconds": round(total, 2),
              "fps": fps, "width": width, "height": height, "style": style,
              "seed": seed, "edit": edit,
              "scenes": [{"heading": sc["heading"], "world": w["kind"],
                          "world_hash": w["hash"], "items": w["stats"]["items"],
                          "env": w["env"].name,
                          "precipitation": w["env"].precipitation,
                          "shots": [s.to_dict() for s in shots]}
                         for sc, w, shots in plan]}
    if dry_run:
        result["dry_run"] = True; return result
    from PIL import Image, ImageDraw
    frames = []
    for sc, world, shots in plan:
        scene = None
        for shot in shots:
            n = max(2, round(shot.duration * fps))
            for f in range(n):
                img = render_world_frame(world, shot, t=f / max(1, n - 1),
                                         width=width, height=height,
                                         frame=len(frames), seed=seed,
                                         scene=scene)
                if captions and shot.beat:
                    im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
                    label = f"{shot.shot_type} - {shot.move}: {shot.beat}"[:88]
                    dr.rectangle([0, height - 26, width, height], fill=(0, 0, 0, 150))
                    dr.text((10, height - 20), label, fill=(255, 255, 255))
                    img = np.asarray(im)
                if shot.transition_in == "fade" and f < max(2, fps // 3):
                    img = (img * (f / max(2, fps // 3))).astype(np.uint8)
                frames.append(img)
    with tempfile.TemporaryDirectory() as td:
        for i, img in enumerate(frames):
            Image.fromarray(img).save(os.path.join(td, f"f{i:05d}.png"))
        cmd = ["ffmpeg", "-y", "-framerate", str(fps), "-i",
               os.path.join(td, "f%05d.png"), "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", "20", str(out)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {proc.stderr[-600:]}")
    result["frames"] = len(frames)
    result["bytes"] = os.path.getsize(out)
    sidecar = os.path.splitext(str(out))[0] + ".json"
    with open(sidecar, "w") as fh: json.dump(result, fh, indent=1, default=str)
    result["sidecar"] = sidecar
    return result


def describe():
    return {"env_presets": sorted(ENV_PRESETS), "shot_types": sorted(SHOT_TYPES),
            "camera_moves": list(CAMERA_MOVES), "styles": sorted(_STYLES),
            "world_kinds": list(_WORLD_KINDS)}


def cheat_sheet():
    return """ai_director -- prompt -> film, one call (deterministic, seeded)
  make_film(script, "film.mp4", seconds=6, fps=12, style="cinematic", seed=7)
  plan_shots(beats_or_script, seconds=12, style=...) -> [Shot]; camera_at(shot,t)
  assemble_edit(shots) -> EDL dict (starts, frames, transitions)
  environment_from_prompt("rainy neon night") -> preset (weather composes)
  make_hdri(env)/save_hdri(env,"sky.hdr") -> procedural HDR sky
  generate_world("city"|"forest"|"terrain"|"desert"|"coast"|"village", seed)
  world_from_prompt("snowy mountain at dawn") ; to_easy_spec(world)
  render_world_frame(world, shot, t) -> uint8 image (fog/weather applied)
Styles: cinematic documentary action horror music_video product calm"""
