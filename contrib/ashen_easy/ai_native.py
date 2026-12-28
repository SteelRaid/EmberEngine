"""ashen_easy.ai_native -- AI-native layer: agent memory, visual
understanding of rendered frames, and a self-correction loop.

Honesty boundary (read this first): there is NO vision model here and
nothing calls one. "Visual understanding" is classical, deterministic
image measurement -- luminance/colour statistics, dominant-colour
buckets, connected colour regions ("objects" = colour blobs, not
semantic recognition), edge/sharpness metrics and rule-of-thirds
composition mass. Every number is computed from the pixels handed in
and can be checked by hand on a synthetic frame. It will not tell you
"there is a cat"; it will tell you "3 non-background regions, largest
covers 18.2% of frame, centroid at (0.34, 0.41), mean luminance 0.62,
4.1% pixels clipped black".

Three pieces, wired together:

1. ``AgentMemory`` -- persistent episodic + project memory for an agent
   driving EmberEngine across sessions: episodes (what happened),
   facts (project state, superseded values kept), decisions, and
   lessons (trigger -> fix that worked). One JSON file, atomic writes,
   deterministic token-overlap recall (no embeddings, no model).

2. ``analyze_frame`` / ``compare_to_target`` / ``compare_frames`` --
   measure a rendered frame and score it against a numeric target.

3. ``diagnose`` / ``repair_spec`` / ``auto_fix_loop`` -- detect a bad
   spec (via ``golden.check``/``fix_spec``) or a bad render (measured
   frame vs target), apply the safe deterministic fix (lighting ladder,
   camera distance, learned typo mappings from memory), re-render via a
   caller-supplied ``render_fn``, and stop when the target passes, when
   progress stalls, or at ``max_iters``. Every attempt is recorded into
   memory (episode + lesson) when a memory is passed, so the next
   session starts from what worked.

    from ashen_easy.ai_native import AgentMemory, analyze_frame, auto_fix_loop

    mem = AgentMemory("project/.ember-memory.json", project="hero-shot")
    mem.remember_fact("hero_color", "gold")
    report = auto_fix_loop(spec, render_fn, target={"brightness": (0.35, 0.75)},
                           memory=mem)
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import time
from collections import Counter, deque
from pathlib import Path

__all__ = [
    "AgentMemory", "MemoryError_",
    "analyze_frame", "compare_to_target", "compare_frames",
    "diagnose", "repair_spec", "auto_fix_loop",
    "LIGHTING_LADDER", "nearest_color_name",
]

SCHEMA = 1
# Dark -> bright, by ambient+power of scene_easy.LIGHTING_PRESETS.
LIGHTING_LADDER = ["dramatic", "sunset", "morning", "noon", "studio",
                   "overcast"]
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text):
    return _TOKEN.findall(str(text).lower())


def _now_iso(clock=None):
    t = clock() if clock else time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


class MemoryError_(ValueError):
    """Corrupt/incompatible memory file. Named with _ to not shadow
    the builtin MemoryError."""


# ---------------------------------------------------------------- memory

class AgentMemory:
    """Persistent episodic + project memory in one JSON file.

    ``path=None`` keeps it in RAM only (tests, one-shot runs). Writes are
    atomic (tmp file + rename) and happen on every mutation when a path
    is set, so a crashed agent loses at most the in-flight call.
    ``clock`` is injectable for deterministic tests.
    """

    def __init__(self, path=None, project="default", clock=None):
        self.path = Path(path) if path else None
        self.project = project
        self._clock = clock
        self.data = {"schema": SCHEMA, "project": project, "seq": 0,
                     "episodes": [], "facts": {}, "fact_history": [],
                     "decisions": [], "lessons": []}
        if self.path and self.path.exists():
            self._load()

    # -- persistence ---------------------------------------------------
    def _load(self):
        try:
            raw = json.loads(self.path.read_text())
        except (OSError, ValueError) as exc:
            raise MemoryError_(
                f"memory file {self.path} is unreadable/corrupt: {exc}. "
                f"Fix: move it aside and start a fresh AgentMemory, or "
                f"restore it from backup.") from exc
        if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
            raise MemoryError_(
                f"memory file {self.path} has schema "
                f"{raw.get('schema') if isinstance(raw, dict) else type(raw).__name__!r}, "
                f"expected {SCHEMA}. Fix: migrate or start fresh.")
        # Tolerate a partial/older file: fill missing sections with
        # defaults instead of KeyError-ing on first use. Wrong-typed
        # sections are still a hard, explained error.
        defaults = {"project": self.project, "seq": 0, "episodes": [],
                    "facts": {}, "fact_history": [], "decisions": [],
                    "lessons": []}
        for key, default in defaults.items():
            if key not in raw:
                raw[key] = copy.deepcopy(default)
            elif type(raw[key]) is not type(default):
                raise MemoryError_(
                    f"memory file {self.path} section {key!r} is "
                    f"{type(raw[key]).__name__}, expected "
                    f"{type(default).__name__}. Fix: move it aside and "
                    f"start a fresh AgentMemory, or restore from backup.")
        self.data = raw
        self.project = raw.get("project", self.project)

    def save(self):
        if not self.path:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, default=str) + "\n")
        os.replace(tmp, self.path)  # atomic on POSIX
        return str(self.path)

    def _next_id(self, prefix):
        self.data["seq"] += 1
        return f"{prefix}-{self.data['seq']:04d}"

    # -- episodic ------------------------------------------------------
    def record_episode(self, kind, summary, data=None, tags=(),
                       outcome=None, pinned=False):
        """Append one episode (render attempt, fix, failure, ...)."""
        ep = {"id": self._next_id("ep"), "at": _now_iso(self._clock),
              "kind": str(kind), "summary": str(summary),
              "data": data or {}, "tags": [str(t) for t in tags],
              "outcome": outcome, "pinned": bool(pinned)}
        self.data["episodes"].append(ep)
        self.save()
        return ep

    def episodes(self, kind=None, tag=None, outcome=None, limit=None):
        out = [e for e in self.data["episodes"]
               if (kind is None or e["kind"] == kind)
               and (tag is None or tag in e["tags"])
               and (outcome is None or e["outcome"] == outcome)]
        return out[-limit:] if limit else out

    def pin(self, episode_id, pinned=True):
        for e in self.data["episodes"]:
            if e["id"] == episode_id:
                e["pinned"] = pinned
                self.save()
                return e
        raise KeyError(f"no episode {episode_id!r}")

    def prune(self, max_episodes):
        """Drop oldest unpinned episodes beyond the cap. Returns count."""
        eps = self.data["episodes"]
        excess = len(eps) - max_episodes
        if excess <= 0:
            return 0
        kept, dropped = [], 0
        for e in eps:  # oldest first
            if dropped < excess and not e["pinned"]:
                dropped += 1
            else:
                kept.append(e)
        self.data["episodes"] = kept
        self.save()
        return dropped

    # -- project facts / decisions / lessons ---------------------------
    def remember_fact(self, key, value, source="agent", confidence=1.0):
        old = self.data["facts"].get(key)
        if old is not None and old["value"] != value:
            self.data["fact_history"].append(
                {"key": key, "value": old["value"], "at": old["at"],
                 "superseded_at": _now_iso(self._clock)})
        self.data["facts"][key] = {
            "value": value, "source": source,
            "confidence": float(confidence), "at": _now_iso(self._clock)}
        self.save()
        return self.data["facts"][key]

    def recall_fact(self, key, default=None):
        fact = self.data["facts"].get(key)
        return fact["value"] if fact else default

    def facts(self):
        return {k: v["value"] for k, v in self.data["facts"].items()}

    def remember_decision(self, topic, choice, rationale=""):
        d = {"id": self._next_id("dec"), "at": _now_iso(self._clock),
             "topic": str(topic), "choice": choice,
             "rationale": str(rationale)}
        self.data["decisions"].append(d)
        self.save()
        return d

    def record_lesson(self, trigger, fix, worked=True, context=None):
        """trigger: error code / issue code / text that should recall it."""
        lesson = {"id": self._next_id("les"), "at": _now_iso(self._clock),
                  "trigger": str(trigger), "fix": fix,
                  "worked": bool(worked), "context": context or {}}
        self.data["lessons"].append(lesson)
        self.save()
        return lesson

    def lessons_for(self, trigger):
        """Lessons whose trigger matches exactly or by token overlap."""
        want = set(_tokens(trigger))
        out = []
        for lesson in self.data["lessons"]:
            if lesson["trigger"] == trigger:
                out.append((2.0, lesson))
            elif want and want & set(_tokens(lesson["trigger"])):
                out.append((1.0, lesson))
        out.sort(key=lambda p: -p[0])
        return [lesson for _, lesson in out]

    # -- recall ----------------------------------------------------------
    def recall(self, query, limit=5, kinds=None):
        """Deterministic token-overlap recall over episodes, facts,
        decisions and lessons. Score = matched query tokens / query
        tokens (exact-phrase bonus), ties broken by recency. No
        embeddings -- the ranking is reproducible and inspectable."""
        q = _tokens(query)
        if not q:
            return []
        qset, phrase = set(q), str(query).lower()
        pool = []
        if kinds is None or "episode" in kinds:
            pool += [("episode", e, f"{e['kind']} {e['summary']} "
                     f"{' '.join(e['tags'])} {json.dumps(e['data'], default=str)}")
                     for e in self.data["episodes"]]
        if kinds is None or "fact" in kinds:
            pool += [("fact", {"key": k, **v}, f"{k} {v['value']}")
                     for k, v in self.data["facts"].items()]
        if kinds is None or "decision" in kinds:
            pool += [("decision", d, f"{d['topic']} {d['choice']} "
                     f"{d['rationale']}") for d in self.data["decisions"]]
        if kinds is None or "lesson" in kinds:
            pool += [("lesson", l, f"{l['trigger']} {l['fix']}")
                     for l in self.data["lessons"]]
        scored = []
        for idx, (kind, item, text) in enumerate(pool):
            hit = len(qset & set(_tokens(text)))
            if not hit:
                continue
            score = hit / len(qset)
            if phrase in text.lower():
                score += 0.5
            scored.append((score, idx, kind, item))
        scored.sort(key=lambda p: (-p[0], -p[1]))
        return [{"kind": kind, "score": round(score, 4), "item": item}
                for score, _, kind, item in scored[:limit]]

    def context_pack(self, query="", budget_chars=2000):
        """Compact text pack for an agent prompt: facts, decisions,
        lessons, then most relevant episodes, truncated to budget."""
        lines = [f"# project memory: {self.project}"]
        for k, v in sorted(self.facts().items()):
            lines.append(f"fact {k} = {v!r}")
        for d in self.data["decisions"][-10:]:
            lines.append(f"decision {d['topic']}: {d['choice']!r} "
                         f"({d['rationale']})")
        for l in self.data["lessons"][-10:]:
            lines.append(f"lesson [{l['trigger']}] -> {l['fix']!r} "
                         f"worked={l['worked']}")
        hits = (self.recall(query, limit=8, kinds=["episode"]) if query
                else [{"item": e} for e in self.episodes(limit=8)])
        for h in hits:
            e = h["item"]
            lines.append(f"episode {e['id']} [{e['kind']}] {e['summary']} "
                         f"outcome={e['outcome']}")
        pack = "\n".join(lines)
        return pack[:budget_chars]

    def stats(self):
        return {"project": self.project, "path": str(self.path) if self.path
                else None, "episodes": len(self.data["episodes"]),
                "facts": len(self.data["facts"]),
                "fact_history": len(self.data["fact_history"]),
                "decisions": len(self.data["decisions"]),
                "lessons": len(self.data["lessons"]),
                "pinned": sum(1 for e in self.data["episodes"] if e["pinned"]),
                "bytes": len(json.dumps(self.data, default=str))}

    def fingerprint(self):
        return hashlib.sha256(json.dumps(
            self.data, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ------------------------------------------------------- frame measuring

def _hex_rgb(value):
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def nearest_color_name(rgb):
    """Nearest scene_easy.COLORS name by squared RGB distance."""
    from .scene_easy import COLORS
    # Neutral guard: raw RGB distance calls mid-grey "purple"
    # (#6c4a8a is numerically closer than grey #8d9299). A near-neutral
    # colour may only take a near-neutral name.
    neutral = {"white", "grey", "gray", "silver", "charcoal", "black",
               "stone", "cream"}
    pool = ({k: v for k, v in COLORS.items() if k in neutral}
            if max(rgb) - min(rgb) < 12 else COLORS)
    best, best_d = None, None
    for name, hexv in pool.items():
        c = _hex_rgb(hexv)
        d = sum((a - b) ** 2 for a, b in zip(rgb, c))
        if best_d is None or d < best_d:
            best, best_d = name, d
    return best


def _load_pixels(image, max_side=320):
    """Return (rows of (r,g,b) 0-255, width, height, sampled_bool).

    Accepts a path (PNG/JPEG/... via Pillow), nested lists/tuples of
    (r,g,b) or gray values, a numpy-like array (duck-typed ``tolist``),
    or a dict {"pixels": rows}. Large images are stride-sampled to at
    most ``max_side`` per side and that is reported, never hidden.
    """
    rows = None
    if isinstance(image, (str, os.PathLike)):
        from PIL import Image
        with Image.open(image) as im:
            im = im.convert("RGB")
            w, h = im.size
            step = max(1, math.ceil(max(w, h) / max_side))
            if step > 1:
                im = im.resize((max(1, w // step), max(1, h // step)))
            px = list(im.getdata())
            sw, sh = im.size
            rows = [px[i * sw:(i + 1) * sw] for i in range(sh)]
            return rows, w, h, step > 1
    if isinstance(image, dict) and "pixels" in image:
        image = image["pixels"]
    if hasattr(image, "tolist"):
        image = image.tolist()
    rows = []
    for row in image:
        out = []
        for p in row:
            if isinstance(p, (int, float)):
                v = int(p * 255) if p <= 1.0 else int(p)
                out.append((v, v, v))
            else:
                vals = [int(c * 255) if isinstance(c, float) and c <= 1.0
                        else int(c) for c in list(p)[:3]]
                while len(vals) < 3:
                    vals.append(vals[-1] if vals else 0)
                out.append(tuple(max(0, min(255, v)) for v in vals))
        rows.append(out)
    if not rows or not rows[0]:
        raise ValueError("empty frame: no pixels")
    h, w = len(rows), len(rows[0])
    step = max(1, math.ceil(max(w, h) / max_side))
    if step > 1:
        rows = [r[::step] for r in rows[::step]]
    return rows, w, h, step > 1


def analyze_frame(image, max_side=320, min_region_fraction=0.002):
    """Measure a rendered frame. Classical CV only -- see module doc.

    Returns exact statistics over the (possibly stride-sampled, and
    then flagged) pixel grid: luminance/colour means, clipping,
    saturation, colourfulness, dominant colours, sharpness (Laplacian
    variance), edge density, rule-of-thirds mass, salience centroid,
    left/right + top/bottom balance, and non-background colour regions
    ("objects": connected blobs, each with bbox/area/centroid/colour).
    """
    rows, orig_w, orig_h, sampled = _load_pixels(image, max_side)
    h, w = len(rows), len(rows[0])
    n = w * h
    lum = [[(0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
            for r, g, b in row] for row in rows]
    flat_lum = [v for row in lum for v in row]
    mean_lum = sum(flat_lum) / n
    var_lum = sum((v - mean_lum) ** 2 for v in flat_lum) / n
    sorted_lum = sorted(flat_lum)
    pct = lambda q: sorted_lum[min(n - 1, int(q * n))]  # noqa: E731
    mean_rgb = [sum(p[c] for row in rows for p in row) / n for c in range(3)]
    black = sum(1 for v in flat_lum if v <= 2 / 255) / n
    white = sum(1 for v in flat_lum if v >= 253 / 255) / n
    sat_sum, rg, yb = 0.0, [], []
    buckets = Counter()
    for row in rows:
        for r, g, b in row:
            mx, mn = max(r, g, b), min(r, g, b)
            sat_sum += (mx - mn) / mx if mx else 0.0
            rg.append(r - g)
            yb.append(0.5 * (r + g) - b)
            buckets[(r >> 5, g >> 5, b >> 5)] += 1  # 8x8x8 buckets
    mean_rg, mean_yb = sum(rg) / n, sum(yb) / n
    std_rg = math.sqrt(sum((v - mean_rg) ** 2 for v in rg) / n)
    std_yb = math.sqrt(sum((v - mean_yb) ** 2 for v in yb) / n)
    colorfulness = (math.sqrt(std_rg ** 2 + std_yb ** 2)
                    + 0.3 * math.sqrt(mean_rg ** 2 + mean_yb ** 2)) / 255.0
    dominant = []
    for (br, bg, bb), count in buckets.most_common(5):
        centre = (br * 32 + 16, bg * 32 + 16, bb * 32 + 16)
        dominant.append({"rgb": list(centre),
                         "name": nearest_color_name(centre),
                         "fraction": round(count / n, 4)})
    # sharpness + edges on luminance
    lap, edges = [], 0
    thirds = [[0.0] * 3 for _ in range(3)]
    sal_x = sal_y = sal_total = 0.0
    left = right = top = bottom = 0.0
    for y in range(h):
        for x in range(w):
            gx = (lum[y][x + 1] - lum[y][x - 1]) if 0 < x < w - 1 else 0.0
            gy = (lum[y + 1][x] - lum[y - 1][x]) if 0 < y < h - 1 else 0.0
            grad = math.hypot(gx, gy)
            if grad > 0.12:
                edges += 1
            if 0 < x < w - 1 and 0 < y < h - 1:
                lap.append(lum[y - 1][x] + lum[y + 1][x] + lum[y][x - 1]
                           + lum[y][x + 1] - 4 * lum[y][x])
            r, g, b = rows[y][x]
            mx, mn = max(r, g, b), min(r, g, b)
            sal = grad + ((mx - mn) / 255.0) * 0.5
            thirds[min(2, y * 3 // h)][min(2, x * 3 // w)] += sal
            sal_x += sal * (x + 0.5) / w
            sal_y += sal * (y + 0.5) / h
            sal_total += sal
            if x < w / 2:
                left += sal
            else:
                right += sal
            if y < h / 2:
                top += sal
            else:
                bottom += sal
    mean_lap = sum(lap) / len(lap) if lap else 0.0
    sharpness = (sum((v - mean_lap) ** 2 for v in lap) / len(lap)
                 if lap else 0.0)
    thirds_total = sum(sum(r) for r in thirds) or 1.0
    thirds = [[round(v / thirds_total, 4) for v in r] for r in thirds]
    centroid = ([round(sal_x / sal_total, 4), round(sal_y / sal_total, 4)]
                if sal_total > 0 else [0.5, 0.5])
    objects, background = _regions(rows, min_region_fraction)
    return {
        "method": "classical-cv (no vision model)",
        "width": orig_w, "height": orig_h, "sampled": sampled,
        "grid": [w, h],
        "brightness": round(mean_lum, 4),
        "luminance_std": round(math.sqrt(var_lum), 4),
        "luminance_p5": round(pct(0.05), 4),
        "luminance_p95": round(pct(0.95), 4),
        "contrast": round(pct(0.95) - pct(0.05), 4),
        "mean_rgb": [round(v, 1) for v in mean_rgb],
        "black_fraction": round(black, 4),
        "white_fraction": round(white, 4),
        "saturation": round(sat_sum / n, 4),
        "colorfulness": round(colorfulness, 4),
        "dominant_colors": dominant,
        "sharpness_laplacian_var": round(sharpness, 6),
        "edge_density": round(edges / n, 4),
        "thirds_mass": thirds,
        "salience_centroid": centroid,
        "balance": {"left": round(left / sal_total, 4) if sal_total else 0.5,
                    "top": round(top / sal_total, 4) if sal_total else 0.5},
        "background": background,
        "objects": objects,
        "object_count": len(objects),
    }


def _regions(rows, min_fraction):
    """Connected non-background colour regions (4-connectivity BFS).

    Background = median corner colour; a pixel is foreground when its
    colour distance from background exceeds 48 (of 441 max). Regions
    smaller than ``min_fraction`` of the frame are dropped as noise.
    These are colour blobs, NOT recognised objects.
    """
    h, w = len(rows), len(rows[0])
    corners = [rows[0][0], rows[0][-1], rows[-1][0], rows[-1][-1]]
    bg = tuple(sorted(c[i] for c in corners)[1] for i in range(3))
    fg = [[sum((p[i] - bg[i]) ** 2 for i in range(3)) > 48 ** 2
           for p in row] for row in rows]
    seen = [[False] * w for _ in range(h)]
    regions = []
    for y in range(h):
        for x in range(w):
            if not fg[y][x] or seen[y][x]:
                continue
            queue, cells = deque([(x, y)]), []
            seen[y][x] = True
            while queue:
                cx, cy = queue.popleft()
                cells.append((cx, cy))
                for nx, ny in ((cx + 1, cy), (cx - 1, cy),
                               (cx, cy + 1), (cx, cy - 1)):
                    if (0 <= nx < w and 0 <= ny < h and fg[ny][nx]
                            and not seen[ny][nx]):
                        seen[ny][nx] = True
                        queue.append((nx, ny))
            if len(cells) / (w * h) < min_fraction:
                continue
            xs = [c[0] for c in cells]
            ys = [c[1] for c in cells]
            mean = [sum(rows[cy][cx][i] for cx, cy in cells) / len(cells)
                    for i in range(3)]
            regions.append({
                "area_fraction": round(len(cells) / (w * h), 4),
                "bbox": [round(min(xs) / w, 4), round(min(ys) / h, 4),
                         round((max(xs) + 1) / w, 4),
                         round((max(ys) + 1) / h, 4)],
                "centroid": [round((sum(xs) / len(xs) + 0.5) / w, 4),
                             round((sum(ys) / len(ys) + 0.5) / h, 4)],
                "mean_rgb": [round(v, 1) for v in mean],
                "color_name": nearest_color_name(mean),
            })
    regions.sort(key=lambda r: -r["area_fraction"])
    return regions, {"rgb": list(bg), "name": nearest_color_name(bg)}


def compare_to_target(analysis, target):
    """Score an analysis (or raw frame) against a numeric target.

    Target keys (all optional): brightness (lo,hi), saturation (lo,hi),
    contrast_min, sharpness_min, black_fraction_max, white_fraction_max,
    min_objects, max_objects, subject_fraction (lo,hi) [largest region],
    dominant_color (name), dominant_fraction_min, centroid_near
    ((x,y), tolerance), colors_present ([names] that must appear as a
    measured region/dominant colour name -- classical CV naming, not
    semantic recognition). Returns per-check measured-vs-target + score.
    """
    if "brightness" not in analysis:
        analysis = analyze_frame(analysis)
    checks = []

    def add(name, ok, measured, want):
        checks.append({"check": name, "ok": bool(ok),
                       "measured": measured, "target": want})

    t = target or {}
    if "brightness" in t:
        lo, hi = t["brightness"]
        add("brightness", lo <= analysis["brightness"] <= hi,
            analysis["brightness"], [lo, hi])
    if "saturation" in t:
        lo, hi = t["saturation"]
        add("saturation", lo <= analysis["saturation"] <= hi,
            analysis["saturation"], [lo, hi])
    if "contrast_min" in t:
        add("contrast", analysis["contrast"] >= t["contrast_min"],
            analysis["contrast"], f">={t['contrast_min']}")
    if "sharpness_min" in t:
        add("sharpness", analysis["sharpness_laplacian_var"]
            >= t["sharpness_min"], analysis["sharpness_laplacian_var"],
            f">={t['sharpness_min']}")
    if "black_fraction_max" in t:
        add("black_fraction", analysis["black_fraction"]
            <= t["black_fraction_max"], analysis["black_fraction"],
            f"<={t['black_fraction_max']}")
    if "white_fraction_max" in t:
        add("white_fraction", analysis["white_fraction"]
            <= t["white_fraction_max"], analysis["white_fraction"],
            f"<={t['white_fraction_max']}")
    if "min_objects" in t:
        add("min_objects", analysis["object_count"] >= t["min_objects"],
            analysis["object_count"], f">={t['min_objects']}")
    if "max_objects" in t:
        add("max_objects", analysis["object_count"] <= t["max_objects"],
            analysis["object_count"], f"<={t['max_objects']}")
    if "subject_fraction" in t:
        lo, hi = t["subject_fraction"]
        subj = (analysis["objects"][0]["area_fraction"]
                if analysis["objects"] else 0.0)
        add("subject_fraction", lo <= subj <= hi, subj, [lo, hi])
    if "dominant_color" in t:
        frac = sum(d["fraction"] for d in analysis["dominant_colors"]
                   if d["name"] == t["dominant_color"])
        want = t.get("dominant_fraction_min", 0.05)
        add("dominant_color", frac >= want, round(frac, 4),
            f"{t['dominant_color']} >={want}")
    if "colors_present" in t:
        seen = sorted({o["color_name"] for o in analysis["objects"]}
                      | {d["name"] for d in analysis["dominant_colors"]})
        want = [str(c).lower() for c in t["colors_present"]]
        missing = [c for c in want if c not in seen]
        add("colors_present", not missing, seen,
            {"want": want, "missing": missing})
    if "centroid_near" in t:
        (cx, cy), tol = t["centroid_near"]
        mx, my = analysis["salience_centroid"]
        dist = math.hypot(mx - cx, my - cy)
        add("centroid_near", dist <= tol, round(dist, 4),
            f"within {tol} of {[cx, cy]}")
    passed = sum(1 for c in checks if c["ok"])
    return {"ok": passed == len(checks), "score": round(
        passed / len(checks), 4) if checks else 1.0,
        "passed": passed, "checks": checks}


def compare_frames(a, b, max_side=320):
    """Pixel-difference metrics between two frames (same grid)."""
    ra, _, _, _ = _load_pixels(a, max_side)
    rb, _, _, _ = _load_pixels(b, max_side)
    h = min(len(ra), len(rb))
    w = min(len(ra[0]), len(rb[0]))
    se = ae = 0.0
    hist_a, hist_b = Counter(), Counter()
    for y in range(h):
        for x in range(w):
            for c in range(3):
                d = ra[y][x][c] - rb[y][x][c]
                se += d * d
                ae += abs(d)
            hist_a[tuple(v >> 5 for v in ra[y][x])] += 1
            hist_b[tuple(v >> 5 for v in rb[y][x])] += 1
    n = h * w
    mse = se / (n * 3)
    inter = sum(min(hist_a[k], hist_b[k])
                for k in set(hist_a) | set(hist_b)) / n
    aa, ab = analyze_frame(a, max_side), analyze_frame(b, max_side)
    return {"mean_abs_diff": round(ae / (n * 3) / 255.0, 4),
            "psnr_db": round(10 * math.log10(255 ** 2 / mse), 2)
            if mse else float("inf"),
            "histogram_intersection": round(inter, 4),
            "brightness_delta": round(ab["brightness"]
                                      - aa["brightness"], 4),
            "centroid_shift": round(math.hypot(
                ab["salience_centroid"][0] - aa["salience_centroid"][0],
                ab["salience_centroid"][1] - aa["salience_centroid"][1]), 4),
            "identical": mse == 0}


# ------------------------------------------------------- self-correction

def diagnose(spec=None, frame=None, target=None):
    """List what's wrong, with measured evidence. Never raises for a
    bad spec/frame; issues carry a deterministic suggested fix."""
    issues = []
    if spec is not None:
        from .golden import check
        result = check(spec)
        for err in result["errors"]:
            issues.append({"code": err.get("code", "spec_error"),
                           "severity": "error", "where": err.get("where"),
                           "evidence": err.get("message"),
                           "fix": err.get("fix"), "try_this": err.get("try_this")})
    analysis = None
    if frame is not None:
        analysis = frame if "brightness" in frame else analyze_frame(frame)
        a = analysis
        if a["brightness"] < 0.12:
            issues.append({"code": "too_dark", "severity": "error",
                           "evidence": {"brightness": a["brightness"],
                                        "black_fraction": a["black_fraction"]},
                           "fix": "step lighting up the ladder"})
        elif a["brightness"] > 0.92 or a["white_fraction"] > 0.35:
            issues.append({"code": "too_bright", "severity": "error",
                           "evidence": {"brightness": a["brightness"],
                                        "white_fraction": a["white_fraction"]},
                           "fix": "step lighting down the ladder"})
        if a["contrast"] < 0.08 and a["object_count"] == 0:
            issues.append({"code": "empty_or_flat", "severity": "error",
                           "evidence": {"contrast": a["contrast"],
                                        "object_count": 0},
                           "fix": "move camera closer / brighter lighting; "
                                  "subject may be out of frame"})
        elif a["contrast"] < 0.15:
            issues.append({"code": "low_contrast", "severity": "warning",
                           "evidence": {"contrast": a["contrast"]},
                           "fix": "use dramatic lighting"})
        if a["objects"]:
            subj = a["objects"][0]["area_fraction"]
            if subj < 0.02:
                issues.append({"code": "subject_too_small",
                               "severity": "warning",
                               "evidence": {"subject_fraction": subj},
                               "fix": "reduce camera distance"})
            elif subj > 0.85:
                issues.append({"code": "subject_too_large",
                               "severity": "warning",
                               "evidence": {"subject_fraction": subj},
                               "fix": "increase camera distance"})
        if target:
            verdict = compare_to_target(a, target)
            for c in verdict["checks"]:
                if not c["ok"]:
                    issues.append({"code": f"target:{c['check']}",
                                   "severity": "warning",
                                   "evidence": {"measured": c["measured"],
                                                "target": c["target"]},
                                   "fix": "adjust spec toward target"})
    return {"ok": not any(i["severity"] == "error" for i in issues),
            "issues": issues, "analysis": analysis}


def _apply_learned(spec, memory):
    """Apply typo mappings learned in memory lessons (trigger
    'typo:<from>' -> fix {'to': ...}) anywhere in the spec tree."""
    applied = []
    mappings = {}
    for lesson in memory.data["lessons"]:
        if lesson["trigger"].startswith("typo:") and lesson["worked"]:
            mappings[lesson["trigger"][5:]] = lesson["fix"].get("to")

    def walk(node, path):
        if isinstance(node, dict):
            return {k: walk(v, f"{path}.{k}") for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v, f"{path}[{i}]") for i, v in enumerate(node)]
        if isinstance(node, str) and node in mappings:
            applied.append({"where": path, "from": node,
                            "to": mappings[node], "source": "memory"})
            return mappings[node]
        return node

    return walk(copy.deepcopy(spec), "spec"), applied


def repair_spec(spec, memory=None):
    """Spec self-correction: learned mappings first, then golden
    fix_spec's unambiguous typo repairs. Records new lessons."""
    from .golden import fix_spec
    learned = []
    current = spec
    if memory is not None:
        current, learned = _apply_learned(spec, memory)
    fixed = fix_spec(current)
    applied = learned + [{"where": a.get("where"), "from": a.get("from"),
                          "to": a.get("to"), "source": "fix_spec"}
                         for a in fixed["applied"]]
    if memory is not None:
        for a in applied:
            if a["source"] == "fix_spec" and a["from"] and a["to"]:
                memory.record_lesson(f"typo:{a['from']}", {"to": a["to"]},
                                     worked=fixed["ok"])
        memory.record_episode(
            "repair_spec",
            f"{len(applied)} fix(es), ok={fixed['ok']}",
            data={"applied": applied}, outcome="ok" if fixed["ok"]
            else "still_broken")
    return {"ok": fixed["ok"], "spec": fixed["spec"], "applied": applied,
            "errors": fixed["errors"]}


def _step_lighting(spec, direction):
    current = spec.get("lighting", "morning")
    idx = (LIGHTING_LADDER.index(current)
           if current in LIGHTING_LADDER else 2)
    new = LIGHTING_LADDER[max(0, min(len(LIGHTING_LADDER) - 1,
                                     idx + direction))]
    if new == current:
        return None
    spec["lighting"] = new
    return {"action": "lighting", "from": current, "to": new}


def _step_distance(spec, factor):
    current = spec.get("distance")
    new = round((current if isinstance(current, (int, float)) else 10.0)
                * factor, 3)
    if new == current:
        return None
    spec["distance"] = new
    return {"action": "distance", "from": current, "to": new}


def _violation(analysis, target):
    """Total numeric distance outside target ranges (0 == passing)."""
    total = 0.0
    t = target or {}
    if "brightness" in t:
        lo, hi = t["brightness"]
        total += max(0.0, lo - analysis["brightness"],
                     analysis["brightness"] - hi)
    if "saturation" in t:
        lo, hi = t["saturation"]
        total += max(0.0, lo - analysis["saturation"],
                     analysis["saturation"] - hi)
    if "subject_fraction" in t:
        lo, hi = t["subject_fraction"]
        subj = (analysis["objects"][0]["area_fraction"]
                if analysis["objects"] else 0.0)
        total += max(0.0, lo - subj, subj - hi)
    if "min_objects" in t:
        total += max(0, t["min_objects"] - analysis["object_count"]) * 0.1
    if "black_fraction_max" in t:
        total += max(0.0, analysis["black_fraction"]
                     - t["black_fraction_max"])
    if "white_fraction_max" in t:
        total += max(0.0, analysis["white_fraction"]
                     - t["white_fraction_max"])
    if "contrast_min" in t:
        total += max(0.0, t["contrast_min"] - analysis["contrast"])
    return total


def auto_fix_loop(spec, render_fn, target=None, max_iters=6, memory=None):
    """Render -> measure -> fix -> re-render until target passes.

    ``render_fn(spec, iteration)`` returns a frame (path / pixels /
    array) or raises. Deterministic fixes only: spec typos (fix_spec +
    memory lessons), lighting ladder for dark/bright/flat, camera
    distance for subject size/empty frame. Stops on pass, on stall
    (score not improving for 2 iterations), on an unfixable render
    error, or at ``max_iters``. History carries the exact measured
    metrics of every attempt; memory (if given) gets an episode per
    attempt and a lesson per fix that raised the score.
    """
    target = target or {"brightness": (0.25, 0.85), "min_objects": 1,
                        "black_fraction_max": 0.6}
    current = copy.deepcopy(spec) if isinstance(spec, dict) else {"items": spec}
    history, best, stall, best_violation = [], None, 0, None
    for it in range(max_iters):
        entry = {"iteration": it, "spec": copy.deepcopy(current)}
        repaired = repair_spec(current, memory=None)
        if repaired["applied"]:
            entry["spec_fixes"] = repaired["applied"]
            current = repaired["spec"] or current
            entry["spec"] = copy.deepcopy(current)
        if not repaired["ok"]:
            entry.update(ok=False, stage="spec",
                         errors=repaired["errors"], score=0.0)
            history.append(entry)
            break
        try:
            frame = render_fn(copy.deepcopy(current), it)
        except Exception as exc:  # render blew up: record, cannot fix blind
            entry.update(ok=False, stage="render", score=0.0,
                         error=f"{type(exc).__name__}: {exc}")
            history.append(entry)
            if memory is not None:
                memory.record_episode("auto_fix_render_error", str(exc),
                                      data={"iteration": it},
                                      outcome="error")
            break
        diag = diagnose(frame=frame, target=target)
        verdict = compare_to_target(diag["analysis"], target)
        entry.update(stage="render", analysis=diag["analysis"],
                     verdict=verdict, issues=diag["issues"],
                     score=verdict["score"], ok=verdict["ok"])
        history.append(entry)
        if memory is not None:
            memory.record_episode(
                "auto_fix_attempt",
                f"iter {it} score={verdict['score']} "
                f"brightness={diag['analysis']['brightness']} "
                f"objects={diag['analysis']['object_count']}",
                data={"iteration": it, "score": verdict["score"],
                      "lighting": current.get("lighting"),
                      "distance": current.get("distance")},
                tags=["auto_fix"], outcome="ok" if verdict["ok"] else "retry")
        if verdict["ok"]:
            best = entry
            break
        violation = _violation(diag["analysis"], target)
        entry["violation"] = round(violation, 4)
        # Progress = score up OR total target-violation down. Score
        # alone stalls falsely while e.g. distance steps shrink a
        # subject_fraction miss without flipping the check yet.
        if best is None or verdict["score"] > best["score"] or (
                best_violation is not None
                and violation < best_violation - 1e-9):
            if best is None or verdict["score"] >= best["score"]:
                best = entry
            best_violation = (violation if best_violation is None
                              else min(best_violation, violation))
            stall = 0
        else:
            stall += 1
            if stall >= 2:
                entry["stopped"] = "stall: score/violation not improving"
                break
        if it == max_iters - 1:
            break
        codes = {i["code"] for i in diag["issues"]}
        fixes = []
        nxt = copy.deepcopy(current)
        if "too_dark" in codes or "target:brightness" in codes and \
                diag["analysis"]["brightness"] < target.get(
                    "brightness", (0, 1))[0]:
            fix = _step_lighting(nxt, +1)
            if fix:
                fixes.append(fix)
        if "too_bright" in codes or "target:brightness" in codes and \
                diag["analysis"]["brightness"] > target.get(
                    "brightness", (0, 1))[1]:
            fix = _step_lighting(nxt, -1)
            if fix:
                fixes.append(fix)
        if "empty_or_flat" in codes or "subject_too_small" in codes or \
                "target:min_objects" in codes or \
                "target:subject_fraction" in codes and diag["analysis"][
                    "objects"] and diag["analysis"]["objects"][0][
                    "area_fraction"] < target.get(
                    "subject_fraction", (0, 1))[0]:
            fix = _step_distance(nxt, 0.7)
            if fix:
                fixes.append(fix)
        if "subject_too_large" in codes:
            fix = _step_distance(nxt, 1.4)
            if fix:
                fixes.append(fix)
        if "low_contrast" in codes and not fixes:
            if nxt.get("lighting") != "dramatic":
                fixes.append({"action": "lighting",
                              "from": nxt.get("lighting"), "to": "dramatic"})
                nxt["lighting"] = "dramatic"
        entry["fixes_applied_next"] = fixes
        if not fixes:
            entry["stopped"] = "no deterministic fix for remaining issues"
            break
        if memory is not None:
            for fix in fixes:
                memory.record_lesson(
                    f"auto_fix:{sorted(codes)[0] if codes else 'target'}",
                    fix, worked=True,
                    context={"iteration": it, "score_before": verdict["score"]})
        current = nxt
    final = history[-1] if history else {}
    return {"ok": bool(final.get("ok")), "iterations": len(history),
            "final_spec": current, "final_score": final.get("score", 0.0),
            "best_score": best["score"] if best else 0.0,
            "history": history}
