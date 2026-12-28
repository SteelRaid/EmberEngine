"""ashen_easy.ai_language -- AI-native language layer: words in, scene out,
JSON back. Wave26 worker1 (extra, outside the frozen 1038).

Four pieces, all wired to the real golden path (``make_scene``/``check``)
and to a real render (golden ``render_png`` when moderngl exists, else the
in-repo CPU ``pbr_raster`` over the real built meshes):

1. Natural-language scene building -- ``parse_command`` / ``AIScene.say``
   English + Hinglish commands -> structured ops -> applied to scene state.

       scene = AIScene()
       scene.say("shaam ki light mein ek bada sunehra gola banao, "
                 "phir do neele khambe lagao")
       scene.say("add 3 red cubes in a row; camera upar se")
       scene.render("shot.png", width=480, height=270)

2. Structured inspect -- ``inspect_scene`` / ``query_scene`` return plain
   JSON-serialisable dicts (scene graph, counts, bounds, per-object dims),
   with a small query language (``"shape=sphere color=red"`` or a dict).

3. Planning -- ``plan_goal("ek chhota mandir banao sunset mein")``
   decomposes a goal into ordered tool steps with dependencies;
   ``execute_plan`` runs it through the tool registry.

4. Tool-calling registry -- ``ToolRegistry`` with JSON-Schema parameters,
   argument validation, and OpenAI / Anthropic tool-format export, so any
   external agent framework can drive the scene.

HONESTY: there is NO language model in this module. Parsing is a
rule/grammar parser over a documented vocabulary (see ``VOCABULARY``);
anything outside it returns a structured ``unknown`` op with suggestions
instead of a guessed scene. An *optional* LLM hook interface
(``LLMHook``/``LLMBridge``) lets a caller plug in their own model: the
bridge builds the prompt (tool schemas + current inspect), strictly
validates the model's JSON ops against the same op schema, and falls back
to the grammar parser -- labelled as such -- if the hook is absent or its
output is invalid. No model is bundled, downloaded, or called by default.
(Sibling wave26 modules: ai_native = memory/vision, ai_director, ai_twin;
this one is only the language/inspect/plan/tools layer.)
"""
from __future__ import annotations

import copy
import difflib
import json
import math
import re

__all__ = [
    "AIError", "AIScene", "parse_command", "execute_command",
    "inspect_scene", "query_scene", "plan_goal", "execute_plan",
    "ToolRegistry", "default_tools", "LLMHook", "FunctionHook",
    "LLMBridge", "build_llm_prompt", "parse_llm_ops", "validate_ops",
    "VOCABULARY", "OP_KINDS",
]

OP_KINDS = ("add", "remove", "move", "scale", "recolor", "set_material",
            "duplicate", "set_lighting", "set_camera", "clear", "undo",
            "redo", "inspect", "render", "unknown")


class AIError(ValueError):
    """Structured error: code/what/fix, JSON-serialisable via to_dict()."""

    def __init__(self, what, code="E_AI", fix=""):
        super().__init__(what)
        self.what, self.code, self.fix = what, code, fix

    def to_dict(self):
        return {"ok": False, "code": self.code, "what": self.what,
                "fix": self.fix}


# ---------------------------------------------------------------- vocabulary
_SHAPES = {
    "sphere": "sphere", "ball": "sphere", "gola": "sphere", "gole": "sphere",
    "cube": "cube", "box": "box", "dabba": "box", "dabbe": "box",
    "cylinder": "cylinder", "belan": "cylinder", "cone": "cone",
    "shanku": "cone", "torus": "torus", "ring": "ring", "challa": "ring",
    "vase": "vase", "ghada": "vase", "column": "column",
    "pillar": "column", "khambe": "column", "khamba": "column",
    "stambh": "column", "prism": "prism", "roof": "roof", "chhat": "roof",
    "text": "text",
}
_COMPOSITES = {"tree": "tree", "ped": "tree", "pedh": "tree",
               "building": "building", "imarat": "building",
               "temple": "temple", "mandir": "temple"}
_COLORS = {
    "red": "red", "lal": "red", "laal": "red", "orange": "orange",
    "narangi": "orange", "terracotta": "terracotta", "gold": "gold",
    "golden": "gold", "sunehra": "gold", "sunehri": "gold", "sunehre": "gold", "sona": "gold",
    "yellow": "yellow", "peela": "yellow", "peeli": "yellow", "peele": "yellow",
    "cream": "cream", "white": "white", "safed": "white", "black": "black",
    "kala": "black", "kaala": "black", "kaale": "black", "grey": "grey", "gray": "grey",
    "bhoora": "brown", "bhoore": "brown", "brown": "brown", "sage": "sage", "green": "green",
    "hara": "green", "hari": "green", "hare": "green", "teal": "teal", "blue": "blue",
    "neela": "blue", "neeli": "blue", "neele": "blue", "sky": "sky", "aasmani": "sky",
    "purple": "purple", "baingani": "purple", "pink": "pink",
    "gulabi": "pink", "baingani": "purple", "sand": "sand", "stone": "stone", "copper": "copper",
    "tamba": "copper", "silver": "silver", "chandi": "silver",
    "charcoal": "charcoal",
}
_MATERIALS = {
    "matte": "matte", "plastic": "plastic", "glossy": "glossy",
    "chamkila": "glossy", "metal": "metal", "dhatu": "metal",
    "wood": "wood", "wooden": "wood", "lakdi": "wood", "stone": "stone",
    "pathar": "stone", "clay": "clay", "mitti": "clay", "mirror": "mirror",
    "sheesha": "mirror", "glass": "mirror", "gold": "gold",
    "copper": "copper", "silver": "silver",
}
_LIGHTING = {
    "sunset": "sunset", "shaam": "sunset", "dusk": "sunset",
    "morning": "morning", "subah": "morning", "sunrise": "morning",
    "noon": "noon", "dopahar": "noon", "midday": "noon",
    "overcast": "overcast", "badal": "overcast", "cloudy": "overcast",
    "dramatic": "dramatic", "studio": "studio",
}
_CAMERAS = {
    "hero": "hero", "front": "front", "saamne": "front", "samne": "front",
    "side": "side", "bagal": "side", "back": "back", "low": "low",
    "top": "top", "close": "close", "closeup": "close", "wide": "wide",
    "portrait": "portrait",
}
_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "dozen": 12, "darjan": 12, "twenty": 20,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5,
    "panch": 5, "chhe": 6, "chhah": 6, "saat": 7, "aath": 8, "nau": 9,
    "das": 10, "gyarah": 11, "barah": 12, "bees": 20,
    "a": 1, "an": 1, "dono": 2, "both": 2,
}
_SIZE_WORDS = {
    "tiny": 0.45, "chhota": 0.7, "chota": 0.7, "chhoti": 0.7,
    "small": 0.7, "bada": 1.6, "badi": 1.6, "big": 1.6, "large": 1.6,
    "huge": 2.4, "vishal": 2.4, "giant": 2.4,
}
_TALL_WORDS = {"tall", "lamba", "lambi", "uncha", "ooncha", "high"}
_WIDE_WORDS = {"wide", "chauda", "chaudi", "broad"}
_POS_WORDS = {
    "left": (-2.5, 0.0), "bayein": (-2.5, 0.0), "baayein": (-2.5, 0.0),
    "right": (2.5, 0.0), "dayein": (2.5, 0.0), "daayein": (2.5, 0.0),
    "front": (0.0, -2.5), "aage": (0.0, -2.5),
    "back": (0.0, 2.5), "peeche": (0.0, 2.5), "pichhe": (0.0, 2.5),
    "center": (0.0, 0.0), "centre": (0.0, 0.0), "beech": (0.0, 0.0),
    "middle": (0.0, 0.0), "corner": (2.5, 2.5), "kona": (2.5, 2.5),
}
_DIRS = {
    "left": (-1, 0, 0), "bayein": (-1, 0, 0), "baayein": (-1, 0, 0),
    "right": (1, 0, 0), "dayein": (1, 0, 0), "daayein": (1, 0, 0),
    "front": (0, -1, 0), "aage": (0, -1, 0), "forward": (0, -1, 0),
    "back": (0, 1, 0), "peeche": (0, 1, 0), "backward": (0, 1, 0),
    "up": (0, 0, 1), "upar": (0, 0, 1), "down": (0, 0, -1),
    "neeche": (0, 0, -1), "niche": (0, 0, -1),
}
VOCABULARY = {
    "shapes": sorted(set(_SHAPES.values())),
    "shape_words_en_hi": sorted(_SHAPES),
    "composites": sorted(set(_COMPOSITES.values())),
    "colors": sorted(set(_COLORS.values())),
    "materials": sorted(set(_MATERIALS.values())),
    "lighting": sorted(set(_LIGHTING.values())),
    "cameras": sorted(set(_CAMERAS.values())),
    "arrangements": ["row/kataar", "grid", "circle/ghera", "stack/dher"],
    "verbs": ["add/banao/lagao/rakho", "remove/hatao", "move/khiskao",
              "bada karo/chota karo", "rang badlo/paint", "copy/ek aur",
              "clear/sab hatao", "undo/wapas", "inspect/kya hai",
              "render/photo banao"],
    "note": "rule/grammar parser -- no LLM bundled; see LLMBridge hook",
}
_DEFAULTS = {
    "sphere": {"radius": 0.6}, "cube": {"size": [1.0, 1.0, 1.0]},
    "box": {"size": [1.2, 1.2, 1.0]},
    "cylinder": {"radius": 0.45, "height": 1.6},
    "cone": {"radius": 0.6, "height": 1.4},
    "torus": {"radius": 0.7, "tube": 0.22},
    "ring": {"radius": 0.7, "tube": 0.12},
    "vase": {"radius": 0.45, "height": 1.3},
    "column": {"radius": 0.35, "height": 2.6},
    "prism": {"size": [1.4, 1.0, 1.0]}, "roof": {"size": [2.0, 1.6, 0.8]},
    "text": {"text": "Ember"},
}


def _tokens(text):
    text = text.lower().replace("×", "x")
    text = re.sub(r"(box|class|glass)es\b", r"\1", text)
    # crude plural strip, but keep radius/glass/this intact
    text = re.sub(r"([a-rtv-z])s\b", r"\1", text)
    return re.findall(r"-?\d+\.\d+|-?\d+|[a-z]+", text)


def _first_word(tokens, table):
    for t in tokens:
        if t in table:
            return table[t]
    return None


def _all_words(tokens, table):
    return [table[t] for t in tokens if t in table]


def _number(tokens, default=None):
    for t in tokens:
        if re.fullmatch(r"-?\d+", t):
            return int(t)
        if t in _NUMBERS:
            return _NUMBERS[t]
    return default


def _float_after(tokens, words):
    for i, t in enumerate(tokens):
        if t in words and i + 1 < len(tokens):
            try:
                return float(tokens[i + 1])
            except ValueError:
                pass
    return None


def _selector(tokens, exclude_shape=None):
    sel = {}
    shapes = [s for s in _all_words(tokens, _SHAPES) if s != exclude_shape]
    if shapes:
        sel["shape"] = shapes[-1]
    colors = _all_words(tokens, _COLORS)
    if colors:
        sel["color"] = colors[-1]
    if any(t in tokens for t in ("last", "aakhri", "akhri", "pichla")):
        sel["which"] = "last"
    elif any(t in tokens for t in ("first", "pehla", "pahla")):
        sel["which"] = "first"
    elif any(t in tokens for t in ("all", "sab", "sare", "saare", "every")):
        sel["which"] = "all"
    return sel


def _split_clauses(text):
    # protect decimal points (0.5) from the sentence splitter
    protected = re.sub(r"(\d)\.(\d)",
                       lambda m: m.group(1) + chr(0) + m.group(2),
                       text.lower())
    parts = [p.replace(chr(0), ".") for p in re.split(
        r"[;.\n]+|\bthen\b|\bphir\b|\buske baad\b", protected)]
    clauses = []
    for part in parts:
        while True:
            m = re.search(r"\b(?:and|aur)\b", part)
            if not m:
                break
            left, right = part[:m.start()], part[m.end():]

            def actionable(s):
                toks = _tokens(s)
                return any(t in _SHAPES or t in _COMPOSITES or
                           t in ("banao", "lagao", "rakho", "add", "hatao",
                                 "camera", "light", "render") for t in toks)
            if actionable(left) and actionable(right):
                clauses.append(left)
                part = right
            else:
                break
        clauses.append(part)
    return [c.strip(" ,") for c in clauses if c.strip(" ,")]


def _parse_clause(clause, raw):
    toks = _tokens(clause)
    if not toks:
        return []
    ops, words = [], set(toks)
    shape = _first_word(toks, _SHAPES)
    composite = _first_word(toks, _COMPOSITES)

    if words & {"undo", "wapas"} and not shape:
        return [{"op": "undo", "source": clause}]
    if "redo" in words:
        return [{"op": "redo", "source": clause}]
    if (words & {"clear", "saaf"}) or (
            words & {"sab", "all", "everything"} and
            words & {"hatao", "hata", "delete", "remove", "mitao"}):
        return [{"op": "clear", "source": clause}]
    if words & {"inspect", "list"} or "kya hai" in clause or \
            (words & {"dikhao", "show"} and words & {"scene", "sab", "kya"}):
        return [{"op": "inspect", "source": clause}]
    if words & {"render", "tasveer"} or ("photo" in words and
                                         words & {"banao", "lo", "kheecho"}):
        m = re.search(r"([\w./-]+\.png)", raw.lower())
        return [{"op": "render", "path": m.group(1) if m else "shot.png",
                 "source": clause}]

    lighting = _first_word(toks, _LIGHTING)
    if lighting:
        ops.append({"op": "set_lighting", "lighting": lighting,
                    "source": clause})
    camera = None
    if "upar se" in clause or "top view" in clause:
        camera = "top"
    elif "neeche se" in clause or "low angle" in clause:
        camera = "low"
    elif words & {"camera", "view", "angle"}:
        camera = _first_word(toks, _CAMERAS)
    if camera:
        ops.append({"op": "set_camera", "camera": camera, "source": clause})

    delete = words & {"delete", "remove", "hatao", "hata", "mitao", "nikalo"}
    move = words & {"move", "shift", "khiskao", "khiskado", "sarakao"}
    recolor = (words & {"paint", "rango"}) or "rang badlo" in clause or \
        ("color" in words and words & {"karo", "change", "badlo", "kar"})
    scale = (words & {"bada", "chota", "chhota", "bigger", "smaller",
                      "double", "aadha", "scale", "dugna"} and
             words & {"karo", "kar", "make", "scale", "double", "dugna",
                      "aadha"}) and not (shape and words &
                                         {"banao", "add", "lagao", "rakho"})
    duplicate = words & {"duplicate", "copy"} or "ek aur" in clause or \
        "same again" in clause

    if delete and not (shape and words & {"banao", "add", "lagao"}):
        ops.append({"op": "remove", "selector": _selector(toks) or
                    {"which": "last"}, "source": clause})
        return ops
    if move or (words & {"le"} and words & {"jao"}):
        direction = next((_DIRS[t] for t in toks if t in _DIRS), None)
        amount = next((float(t) for t in toks
                       if re.fullmatch(r"-?\d+(\.\d+)?", t)), 1.0)
        if direction is None:
            ops.append({"op": "unknown", "source": clause,
                        "what": "move needs a direction",
                        "fix": "say e.g. 'sphere ko 2 metre left khiskao'"})
        else:
            ops.append({"op": "move", "selector": _selector(toks) or
                        {"which": "last"},
                        "delta": [round(direction[i] * amount, 4)
                                  for i in range(3)], "source": clause})
        return ops
    if recolor:
        colors = _all_words(toks, _COLORS)
        if colors:
            ops.append({"op": "recolor",
                        "selector": {k: v for k, v in
                                     _selector(toks).items()
                                     if k != "color"} or {"which": "last"},
                        "color": colors[-1], "source": clause})
            return ops
    if scale:
        factor = 2.0 if words & {"double", "dugna"} else \
            0.5 if "aadha" in words else \
            _float_after(toks, {"scale"}) or \
            (1.5 if words & {"bada", "bigger"} else 0.67)
        ops.append({"op": "scale", "selector": _selector(toks) or
                    {"which": "last"}, "factor": factor, "source": clause})
        return ops
    if duplicate:
        ops.append({"op": "duplicate", "selector": _selector(toks) or
                    {"which": "last"}, "source": clause})
        return ops

    if shape or composite:
        count = _number(toks, 1)
        dim_vals = {_float_after(toks, {w}) for w in
                    ("radius", "height", "size", "unchaai", "lambai")}
        if float(count) in dim_vals and not any(t in _NUMBERS
                                                for t in toks):
            count = 1
        grid = re.search(r"(\d+)\s*x\s*(\d+)", clause)
        arrangement = None
        if grid:
            arrangement = {"kind": "grid", "rows": int(grid.group(1)),
                           "cols": int(grid.group(2))}
            count = arrangement["rows"] * arrangement["cols"]
        elif words & {"row", "kataar", "line", "pankti"}:
            arrangement = {"kind": "row"}
        elif words & {"grid", "jaali"}:
            side = math.ceil(math.sqrt(count))
            arrangement = {"kind": "grid", "rows": side,
                           "cols": math.ceil(count / side)}
        elif words & {"circle", "ghera"} and count > 1:
            arrangement = {"kind": "circle"}
        elif words & {"stack", "dher"} and count > 1:
            arrangement = {"kind": "stack"}
        item = {}
        colors = _all_words(toks, _COLORS)
        mats = _all_words(toks, _MATERIALS)
        if mats:
            item["material"] = mats[-1]
        if colors:
            item["color"] = colors[-1]
            if colors[-1] in ("gold", "copper", "silver") and \
                    "material" not in item:
                item["material"] = colors[-1]
        factor = next((_SIZE_WORDS[t] for t in toks if t in _SIZE_WORDS),
                      1.0)
        radius = _float_after(toks, {"radius", "trijya"})
        height = _float_after(toks, {"height", "unchaai", "lambai"})
        if height is None and words & _TALL_WORDS:
            m = re.search(r"([\d.]+)\s*(?:metre|meter|m)\b", clause)
            if m:
                height = float(m.group(1))
        size = _float_after(toks, {"size", "naap"})
        at = None
        m = re.search(r"(?:at|position)\s*\(?\s*(-?[\d.]+)[ ,]+"
                      r"(-?[\d.]+)[ ,]+(-?[\d.]+)\)?", clause)
        if m:
            at = [float(m.group(i)) for i in (1, 2, 3)]
        else:
            pos = next((_POS_WORDS[t] for t in toks if t in _POS_WORDS),
                       None)
            if pos and not (camera and pos == _POS_WORDS.get("front")):
                at = [pos[0], pos[1], 0.0]
            if words & {"hawa", "floating", "udta", "udti"}:
                at = at or [0.0, 0.0, 0.0]
                at[2] = 1.5
        relative = None
        rel = re.search(r"(?:ke|ki)\s+(upar|paas|bagal|peeche|aage|"
                        r"bayein|dayein)\b|on top of|beside|next to", clause)
        if rel:
            kind = rel.group(1) or ("upar" if "on top" in clause else "paas")
            shape_words = _all_words(toks, _SHAPES)
            if rel.group(1) and len(shape_words) >= 2:
                # Hindi "gole ke upar dabba": target first, added last.
                shape = shape_words[-1]
                sel = {"shape": shape_words[0]}
            elif len(shape_words) >= 2:
                # English "cube on top of sphere": added first.
                shape = shape_words[0]
                sel = {"shape": shape_words[-1]}
            else:
                sel = {}
            relative = {"kind": {"upar": "on_top", "paas": "beside",
                                 "bagal": "beside", "peeche": "behind",
                                 "aage": "front", "bayein": "left",
                                 "dayein": "right"}[kind],
                        "selector": sel}
        name_m = re.search(r"(?:named|naam)\s+([a-z][a-z0-9_-]*)", clause)
        quoted = re.search(r"['\"]([^'\"]+)['\"]", raw)
        op = {"op": "add", "shape": shape or composite,
              "composite": bool(composite and not shape),
              "count": max(1, min(int(count), 500)),
              "item": item, "scale_factor": factor,
              "tall": bool(words & _TALL_WORDS),
              "wide": bool(words & _WIDE_WORDS),
              "source": clause}
        if radius:
            op["item"]["radius"] = radius
        if height:
            op["item"]["height"] = height
        if size:
            op["item"]["size"] = [size, size, size]
        if at:
            op["at"] = at
        if arrangement:
            op["arrangement"] = arrangement
        if relative:
            op["relative"] = relative
        if name_m:
            op["name"] = name_m.group(1)
        if shape == "text" and quoted:
            op["item"]["text"] = quoted.group(1)
        if count > 500:
            op["warning"] = "count clamped to 500"
        ops.append(op)
        return ops

    if ops:
        return ops
    suggestions = []
    for t in toks:
        close = difflib.get_close_matches(
            t, list(_SHAPES) + list(_COLORS) + list(_LIGHTING), n=1,
            cutoff=0.75)
        if close:
            suggestions.append(f"{t!r} -> {close[0]!r}?")
    return [{"op": "unknown", "source": clause,
             "what": f"could not parse {clause!r} with the rule grammar",
             "fix": "use a known shape/color/verb, e.g. 'ek lal gola banao' "
                    "or 'add a red sphere'; vocabulary: "
                    "ai_language.VOCABULARY",
             "suggestions": suggestions}]


def parse_command(text):
    """English/Hinglish text -> list of structured ops (JSON-serialisable).

    Pure grammar parsing, no model. Unknown clauses become ``unknown`` ops
    with a fix hint -- never a silently guessed object.
    """
    if not isinstance(text, str) or not text.strip():
        raise AIError("command text is empty", "E_EMPTY",
                      "try parse_command('ek lal gola banao')")
    ops = []
    for clause in _split_clauses(text):
        ops.extend(_parse_clause(clause, text))
    return ops


def validate_ops(ops):
    """Validate ops (grammar or LLM hook) against the op schema."""
    if not isinstance(ops, list):
        raise AIError("ops must be a list", "E_OPS", "return [{...}, ...]")
    for i, op in enumerate(ops):
        if not isinstance(op, dict) or op.get("op") not in OP_KINDS:
            raise AIError(
                f"ops[{i}] has unknown op {op.get('op')!r}"
                if isinstance(op, dict) else f"ops[{i}] not a dict",
                "E_OP_KIND", f"op must be one of {OP_KINDS}")
        if op["op"] == "add" and op.get("shape") not in (
                set(_SHAPES.values()) | set(_COMPOSITES.values())):
            raise AIError(f"ops[{i}] add shape {op.get('shape')!r} unknown",
                          "E_OP_SHAPE",
                          f"shape must be one of {VOCABULARY['shapes']}")
        if op["op"] == "set_lighting" and op.get("lighting") not in \
                set(_LIGHTING.values()):
            raise AIError(f"ops[{i}] lighting {op.get('lighting')!r} unknown",
                          "E_OP_LIGHTING", str(VOCABULARY["lighting"]))
        if op["op"] == "set_camera" and op.get("camera") not in \
                set(_CAMERAS.values()):
            raise AIError(f"ops[{i}] camera {op.get('camera')!r} unknown",
                          "E_OP_CAMERA", str(VOCABULARY["cameras"]))
    return ops


# ---------------------------------------------------------------- scene state
def _dims(item):
    shape = item.get("shape")
    d = dict(_DEFAULTS.get(shape, {}))
    d.update({k: v for k, v in item.items()
              if k in ("radius", "height", "size", "tube")})
    if "size" in d:
        s = d["size"]
        return (float(s[0]), float(s[1]), float(s[2])) if \
            isinstance(s, (list, tuple)) else (float(s),) * 3
    r = float(d.get("radius", 0.5))
    if shape == "sphere":
        return (2 * r, 2 * r, 2 * r)
    if shape in ("torus", "ring"):
        return (2 * r, 2 * r, 2 * float(d.get("tube", 0.2)))
    return (2 * r, 2 * r, float(d.get("height", 1.0)))


def _volume(item):
    w, dep, h = _dims(item)
    shape = item.get("shape")
    if shape == "sphere":
        return round(4 / 3 * math.pi * (w / 2) ** 3, 4)
    if shape in ("cylinder", "column", "vase"):
        return round(math.pi * (w / 2) ** 2 * h, 4)
    if shape == "cone":
        return round(math.pi * (w / 2) ** 2 * h / 3, 4)
    return round(w * dep * h, 4)


def _expand_composite(kind, base_at, item, factor, name):
    x, y, z = base_at
    color = item.get("color")
    if kind == "tree":
        return [
            {"shape": "cylinder", "radius": 0.16 * factor,
             "height": 1.1 * factor, "at": [x, y, z], "color": "brown",
             "material": "wood", "name": f"{name}-trunk"},
            {"shape": "cone", "radius": 0.85 * factor,
             "height": 1.9 * factor, "at": [x, y, z + 1.0 * factor],
             "color": color or "green", "name": f"{name}-foliage"}]
    if kind == "building":
        h = item.get("height", 3.2) * factor
        return [{"shape": "box", "size": [1.6 * factor, 1.6 * factor, h],
                 "at": [x, y, z], "color": color or "stone", "name": name},
                {"shape": "roof",
                 "size": [1.9 * factor, 1.9 * factor, 0.5 * factor],
                 "at": [x, y, z + h], "color": "terracotta",
                 "name": f"{name}-roof"}]
    f = factor
    items = [{"shape": "box", "size": [3.4 * f, 3.4 * f, 0.4 * f],
              "at": [x, y, z], "color": color or "stone",
              "name": f"{name}-plinth"}]
    for i, (dx, dy) in enumerate(((-1.3, -1.3), (1.3, -1.3),
                                  (-1.3, 1.3), (1.3, 1.3))):
        items.append({"shape": "column", "radius": 0.22 * f,
                      "height": 2.2 * f,
                      "at": [x + dx * f, y + dy * f, z + 0.4 * f],
                      "color": "cream", "name": f"{name}-column-{i + 1}"})
    items.append({"shape": "roof", "size": [3.6 * f, 3.6 * f, 0.9 * f],
                  "at": [x, y, z + 2.6 * f], "color": "terracotta",
                  "name": f"{name}-roof"})
    items.append({"shape": "sphere", "radius": 0.32 * f,
                  "at": [x, y, z + 3.5 * f], "material": "gold",
                  "name": f"{name}-finial"})
    return items


class AIScene:
    """Mutable scene state an agent drives with language, ops, or tools.

    Holds a golden-path spec (items + lighting + camera) with stable ids;
    ``build()`` hands it to the real ``make_scene`` and ``render()`` renders
    it (golden ``render_png`` when moderngl exists, else CPU ``pbr_raster``
    over the real built meshes -- stated in the result)."""

    def __init__(self, lighting="morning", camera="hero"):
        self.items = []
        self.lighting = lighting
        self.camera = camera
        self._counter = 0
        self._undo, self._redo = [], []

    def _snapshot(self):
        return (copy.deepcopy(self.items), self.lighting, self.camera,
                self._counter)

    def _restore(self, snap):
        self.items, self.lighting, self.camera, self._counter = \
            copy.deepcopy(snap[0]), snap[1], snap[2], snap[3]

    def _push_undo(self):
        self._undo.append(self._snapshot())
        self._redo.clear()

    def to_spec(self):
        return {"lighting": self.lighting, "camera": self.camera,
                "items": [{k: copy.deepcopy(v) for k, v in it.items()
                           if k != "id"} for it in self.items]}

    @classmethod
    def from_spec(cls, spec):
        scene = cls(spec.get("lighting", "morning"),
                    spec.get("camera", "hero"))
        for item in spec.get("items", []):
            scene._append(dict(item))
        return scene

    def _append(self, item):
        self._counter += 1
        item = dict(item)
        item.setdefault("at", [0.0, 0.0, 0.0])
        item.setdefault("name",
                        f"{item.get('shape', 'object')}-{self._counter}")
        if item["name"] in {it["name"] for it in self.items}:
            item["name"] = f"{item['name']}.{self._counter:03d}"
        item["id"] = f"obj-{self._counter}"
        self.items.append(item)
        return item

    def _resolve(self, selector):
        sel = selector or {}
        pool = self.items
        if "name" in sel:
            pool = [it for it in pool if it["name"] == sel["name"]]
        if "shape" in sel:
            pool = [it for it in pool if it.get("shape") == sel["shape"]]
        if "color" in sel:
            pool = [it for it in pool if it.get("color") == sel["color"]]
        if not pool:
            return []
        which = sel.get("which")
        if which == "all":
            return list(pool)
        if which == "first":
            return [pool[0]]
        return [pool[-1]]

    def apply(self, ops):
        """Apply ops; {ok, applied, errors, inspect}. A bad selector is
        reported in errors, other ops still run."""
        validate_ops(ops)
        applied, errors = [], []
        for op in ops:
            try:
                applied.append({"op": op["op"],
                                "result": self._apply_one(op)})
            except AIError as err:
                errors.append({"op": op["op"], **err.to_dict()})
        return {"ok": not errors, "applied": applied, "errors": errors,
                "inspect": inspect_scene(self)}

    def _apply_one(self, op):
        kind = op["op"]
        if kind == "unknown":
            raise AIError(op.get("what", "unknown command"), "E_UNKNOWN",
                          op.get("fix", ""))
        if kind == "inspect":
            return inspect_scene(self)
        if kind == "render":
            return self.render(op.get("path", "shot.png"))
        if kind == "undo":
            if not self._undo:
                raise AIError("nothing to undo", "E_UNDO",
                              "add something first")
            self._redo.append(self._snapshot())
            self._restore(self._undo.pop())
            return {"objects": len(self.items)}
        if kind == "redo":
            if not self._redo:
                raise AIError("nothing to redo", "E_REDO",
                              "undo something first")
            self._undo.append(self._snapshot())
            self._restore(self._redo.pop())
            return {"objects": len(self.items)}
        self._push_undo()
        try:
            return self._mutate(op)
        except AIError:
            self._restore(self._undo.pop())
            raise

    def _mutate(self, op):
        kind = op["op"]
        if kind == "clear":
            n = len(self.items)
            self.items = []
            return {"removed": n}
        if kind == "set_lighting":
            self.lighting = op["lighting"]
            return {"lighting": self.lighting}
        if kind == "set_camera":
            self.camera = op["camera"]
            return {"camera": self.camera}
        if kind == "add":
            return {"added": [it["id"] for it in self._add(op)]}
        targets = self._resolve(op.get("selector"))
        if not targets:
            raise AIError(f"no object matches {op.get('selector')}",
                          "E_NO_MATCH",
                          "inspect the scene first: inspect_scene(scene)")
        if kind == "remove":
            ids = {it["id"] for it in targets}
            self.items = [it for it in self.items if it["id"] not in ids]
            return {"removed": sorted(ids)}
        if kind == "move":
            for it in targets:
                it["at"] = [round(it["at"][i] + op["delta"][i], 4)
                            for i in range(3)]
                it["at"][2] = max(0.0, it["at"][2])
            return {"moved": [it["id"] for it in targets]}
        if kind == "scale":
            f = float(op["factor"])
            for it in targets:
                if not any(k in it for k in ("radius", "height", "size")):
                    for k, v in _DEFAULTS.get(it["shape"], {}).items():
                        it[k] = list(v) if isinstance(v, list) else v
                if "radius" in it:
                    it["radius"] = round(it["radius"] * f, 4)
                if "height" in it:
                    it["height"] = round(it["height"] * f, 4)
                if "size" in it:
                    it["size"] = [round(s * f, 4) for s in it["size"]]
            return {"scaled": [it["id"] for it in targets], "factor": f}
        if kind == "recolor":
            for it in targets:
                it["color"] = op["color"]
            return {"recolored": [it["id"] for it in targets]}
        if kind == "set_material":
            for it in targets:
                it["material"] = op["material"]
            return {"material": op["material"],
                    "objects": [it["id"] for it in targets]}
        if kind == "duplicate":
            added = []
            for it in targets:
                clone = {k: copy.deepcopy(v) for k, v in it.items()
                         if k not in ("id", "name")}
                clone["at"] = [it["at"][0] + 1.8, it["at"][1], it["at"][2]]
                added.append(self._append(clone)["id"])
            return {"added": added}
        raise AIError(f"unhandled op {kind}", "E_OP", "")

    def _add(self, op):
        shape, count = op["shape"], int(op.get("count", 1))
        factor = float(op.get("scale_factor", 1.0))
        base_item = dict(op.get("item") or {})
        at = list(op.get("at") or [0.0, 0.0, 0.0])
        if op.get("relative"):
            rel = op["relative"]
            targets = self._resolve(rel.get("selector"))
            if targets:
                t = targets[-1]
                w, dep, h = _dims(t)
                offsets = {"on_top": (0, 0, h),
                           "beside": (w / 2 + 1.0, 0, 0),
                           "behind": (0, dep / 2 + 1.2, 0),
                           "front": (0, -(dep / 2 + 1.2), 0),
                           "left": (-(w / 2 + 1.2), 0, 0),
                           "right": (w / 2 + 1.2, 0, 0)}
                dx, dy, dz = offsets[rel["kind"]]
                at = [t["at"][0] + dx, t["at"][1] + dy, t["at"][2] + dz]
        positions = [at]
        arr = op.get("arrangement")
        if count > 1 and not arr:
            arr = {"kind": "row"}  # never silently drop counted objects
        if arr and count > 1:
            if arr["kind"] == "row":
                positions = [[at[0] + (i - (count - 1) / 2) * 1.8,
                              at[1], at[2]] for i in range(count)]
            elif arr["kind"] == "grid":
                rows, cols = arr["rows"], arr["cols"]
                positions = [[at[0] + (c - (cols - 1) / 2) * 1.8,
                              at[1] + (r - (rows - 1) / 2) * 1.8, at[2]]
                             for r in range(rows)
                             for c in range(cols)][:count]
            elif arr["kind"] == "circle":
                positions = [[at[0] + 3.0 * math.cos(2 * math.pi * i / count),
                              at[1] + 3.0 * math.sin(2 * math.pi * i / count),
                              at[2]] for i in range(count)]
            elif arr["kind"] == "stack":
                step = _dims({"shape": shape, **base_item})[2] * factor
                positions = [[at[0], at[1], at[2] + i * step]
                             for i in range(count)]
        added = []
        for i, pos in enumerate(positions):
            name = op.get("name") or f"{shape}-{self._counter + 1}"
            if count > 1 and op.get("name"):
                name = f"{op['name']}-{i + 1}"
            if op.get("composite"):
                for item in _expand_composite(shape, pos, base_item,
                                              factor, name):
                    added.append(self._append(item))
                continue
            item = dict(_DEFAULTS.get(shape, {}))
            item.update(base_item)
            item["shape"] = shape
            item["at"] = [round(v, 4) for v in pos]
            if factor != 1.0 or op.get("tall") or op.get("wide"):
                hf = factor * (1.8 if op.get("tall") else 1.0)
                wf = factor * (1.6 if op.get("wide") else 1.0)
                if "radius" in item and "radius" not in base_item:
                    item["radius"] = round(item["radius"] * wf, 4)
                if "height" in item and "height" not in base_item:
                    item["height"] = round(item["height"] * hf, 4)
                if "size" in item and "size" not in base_item:
                    s = item["size"]
                    item["size"] = [round(s[0] * wf, 4),
                                    round(s[1] * wf, 4),
                                    round(s[2] * hf, 4)]
                if "tube" in item:
                    item["tube"] = round(item["tube"] * factor, 4)
            if op.get("name"):
                item["name"] = name
            added.append(self._append(item))
        return added

    def say(self, text):
        """Parse + apply a natural-language command (grammar, no LLM)."""
        ops = parse_command(text)
        result = self.apply(ops)
        result["ops"] = ops
        result["source"] = "rule-grammar (no LLM)"
        return result

    def build(self):
        """Real (Scene, Camera) via the golden make_scene + check."""
        from .golden import check, make_scene
        spec = self.to_spec()
        report = check(spec)
        if not report["ok"]:
            raise AIError(f"scene spec invalid: {report['errors']}",
                          "E_SPEC", "inspect_scene(scene) to see the items")
        return make_scene(spec)

    def render(self, path="shot.png", width=480, height=270):
        """Render to PNG; result states which renderer actually ran."""
        scene, camera = self.build()
        try:
            import moderngl  # noqa: F401
            from .scene_easy import render_png
            render_png((scene, camera), path, width=width, height=height)
            return {"path": path, "width": width, "height": height,
                    "renderer": "ashen_core moderngl (golden render_png)"}
        except ImportError:
            pass
        import numpy as np
        from . import pbr_raster as pr
        pscene = pr.Scene()
        sun = scene.sun
        pscene.light = pr.DirectionalLight(
            direction=(sun.direction[0], sun.direction[2],
                       -sun.direction[1]),
            color=tuple(sun.color), intensity=3.0)
        for obj in scene.objects:
            pos = np.asarray(obj.mesh.positions, float) + \
                np.asarray(obj.position, float)
            nor = np.asarray(obj.mesh.normals, float)
            # core Z-up (x, y, z) -> raster Y-up (x, z, -y)
            pos_y = np.stack([pos[:, 0], pos[:, 2], -pos[:, 1]], axis=1)
            nor_y = np.stack([nor[:, 0], nor[:, 2], -nor[:, 1]], axis=1)
            idx = np.arange(len(pos_y)).reshape(-1, 3)
            mat = obj.material
            pscene.add(pr.Mesh(pos_y, nor_y, idx),
                       pr.PBRMaterial(color=mat.color,
                                      roughness=float(mat.roughness),
                                      metallic=float(mat.metallic)))
        pcam = pr.Camera(
            position=(camera.eye[0], camera.eye[2], -camera.eye[1]),
            look_at=(camera.target[0], camera.target[2],
                     -camera.target[1]),
            fov_deg=float(camera.fov))
        out = pr.render(pscene, pcam, width=width, height=height,
                        exposure=1.7,
                        ssao=False, ssr=False, transmission=False)
        pr.save_png(out["image"], path)
        return {"path": path, "width": width, "height": height,
                "renderer": "pbr_raster CPU (moderngl absent)",
                "objects": len(scene.objects)}


def execute_command(text, scene=None):
    """One-call: text -> (scene, result). Creates a scene if not given."""
    scene = scene or AIScene()
    return scene, scene.say(text)


# ---------------------------------------------------------------- inspect
def inspect_scene(scene):
    """Structured JSON scene graph: objects, counts, bounds, settings."""
    if isinstance(scene, dict):
        scene = AIScene.from_spec(scene)
    objects = []
    for it in scene.items:
        w, dep, h = _dims(it)
        at = it.get("at", [0, 0, 0])
        objects.append({
            "id": it["id"], "name": it["name"], "shape": it.get("shape"),
            "color": it.get("color"), "material": it.get("material"),
            "at": [round(float(v), 4) for v in at],
            "dims": {"width": round(w, 4), "depth": round(dep, 4),
                     "height": round(h, 4)},
            "bounds": {"min": [round(at[0] - w / 2, 4),
                               round(at[1] - dep / 2, 4),
                               round(float(at[2]), 4)],
                       "max": [round(at[0] + w / 2, 4),
                               round(at[1] + dep / 2, 4),
                               round(at[2] + h, 4)]},
            "volume_m3": _volume(it),
            "item": {k: v for k, v in it.items()
                     if k not in ("id", "name")},
        })

    def counts(key):
        out = {}
        for o in objects:
            if o.get(key):
                out[o[key]] = out.get(o[key], 0) + 1
        return out
    bounds = None
    if objects:
        bounds = {"min": [min(o["bounds"]["min"][i] for o in objects)
                          for i in range(3)],
                  "max": [max(o["bounds"]["max"][i] for o in objects)
                          for i in range(3)]}
        bounds["size"] = [round(bounds["max"][i] - bounds["min"][i], 4)
                          for i in range(3)]
    return {"schema": "ember.ai_language.inspect/1",
            "lighting": scene.lighting, "camera": scene.camera,
            "object_count": len(objects), "objects": objects,
            "counts": {"by_shape": counts("shape"),
                       "by_color": counts("color"),
                       "by_material": counts("material")},
            "bounds": bounds,
            "total_volume_m3": round(sum(o["volume_m3"] for o in objects),
                                     4)}


def query_scene(scene, query):
    """Filter objects: dict {shape,color,material,name_contains,
    min_height,max_height} or string 'shape=sphere color=red'."""
    if isinstance(query, str):
        parsed = {}
        for part in query.replace(",", " ").split():
            if "=" in part:
                k, v = part.split("=", 1)
                parsed[k.strip()] = v.strip()
        query = parsed
    out = inspect_scene(scene)["objects"]
    for key in ("shape", "color", "material", "name", "id"):
        if key in query:
            out = [o for o in out if str(o.get(key)) == str(query[key])]
    if "name_contains" in query:
        out = [o for o in out if query["name_contains"] in o["name"]]
    for key, keep in (("min_height", lambda h, v: h >= v),
                      ("max_height", lambda h, v: h <= v)):
        if key in query:
            try:
                bound = float(query[key])
            except (TypeError, ValueError):
                raise AIError(f"query {key}={query[key]!r} is not a number",
                              "E_QUERY", f"use {key}=<metres>, e.g. {key}=1.5")
            out = [o for o in out if keep(o["dims"]["height"], bound)]
    return {"query": query, "match_count": len(out), "objects": out}


# ---------------------------------------------------------------- planning
def _step(idx, tool, args, why):
    return {"id": f"step-{idx}", "tool": tool, "args": args,
            "depends_on": [f"step-{idx - 1}"] if idx > 1 else [],
            "why": why}


def plan_goal(goal, render_path=None):
    """Goal text -> ordered tool-step plan (rule templates + grammar).

    Templates: temple/mandir, forest/ped, city/sheher, product shot.
    Anything else decomposes through the command grammar. Assumptions are
    listed, never hidden; execute with execute_plan(plan, scene)."""
    if not isinstance(goal, str) or not goal.strip():
        raise AIError("goal is empty", "E_EMPTY",
                      "try plan_goal('sunset mein mandir banao')")
    toks = _tokens(goal)
    words = set(toks)
    lighting = _first_word(toks, _LIGHTING)
    steps, assumptions, source = [], [], "rule-template"
    n = 0

    def add(tool, args, why):
        nonlocal n
        n += 1
        steps.append(_step(n, tool, args, why))

    def goal_count(default):
        count = _number(toks, default)
        if count == 1 and not any(t in _NUMBERS or t.isdigit()
                                  for t in toks):
            return default
        return count

    # A template (temple/forest/city/product) only covers its own
    # composite; if the goal also asks for other objects/actions
    # ("teen ped lagao aur ek dabba rakho"), fall through to grammar
    # decomposition instead of silently dropping those clauses.
    _tmpl_shapes = ({"temple"} if words & {"mandir", "temple"} else
                    {"tree"} if words & {"forest", "jungle", "ped", "tree"}
                    else {"building"} if words & {"city", "sheher",
                                                  "shahar", "building"}
                    else {"cylinder", _first_word(toks, _SHAPES) or "sphere"}
                    if words & {"product", "poster", "advertisement"}
                    else None)
    _extra_ops = False
    if _tmpl_shapes:
        for _op in parse_command(goal):
            if (_op["op"] == "add" and _op.get("shape") not in _tmpl_shapes) \
                    or _op["op"] in ("remove", "move", "scale", "recolor",
                                     "set_material", "duplicate", "clear",
                                     "undo", "redo"):
                _extra_ops = True
                break
    if words & {"mandir", "temple"} and not _extra_ops:
        add("add_object", {"shape": "temple", "composite": True, "count": 1,
                           "item": {}, "at": [0, 0, 0]},
            "temple composite: plinth + 4 columns + roof + gold finial")
        add("set_lighting", {"lighting": lighting or "sunset"},
            "warm light for the temple")
        add("set_camera", {"camera": "hero"}, "hero framing")
        assumptions.append("temple at origin, ~3.6m wide")
    elif words & {"forest", "jungle", "ped", "tree"} and not _extra_ops:
        count = goal_count(6)
        side = math.ceil(math.sqrt(count))
        add("add_object", {"shape": "tree", "composite": True,
                           "count": count, "item": {},
                           "arrangement": {"kind": "grid", "rows": side,
                                           "cols": math.ceil(count / side)}},
            f"{count} trees (trunk+foliage each) in a grid")
        add("set_lighting", {"lighting": lighting or "morning"},
            "daylight for a forest")
        add("set_camera", {"camera": "wide"}, "wide framing for many trees")
        assumptions.append(f"tree count {count} (from goal or default 6)")
    elif words & {"city", "sheher", "shahar", "building"} and not _extra_ops:
        count = goal_count(9)
        side = math.ceil(math.sqrt(count))
        add("add_object", {"shape": "building", "composite": True,
                           "count": count, "item": {},
                           "arrangement": {"kind": "grid", "rows": side,
                                           "cols": math.ceil(count / side)}},
            f"{count} buildings in a grid")
        add("set_lighting", {"lighting": lighting or "noon"},
            "city daylight")
        add("set_camera", {"camera": "wide"}, "wide city framing")
        assumptions.append(f"building count {count}, uniform height")
    elif words & {"product", "poster", "advertisement"} and not _extra_ops:
        shape = _first_word(toks, _SHAPES) or "sphere"
        color = _first_word(toks, _COLORS)
        add("add_object", {"shape": "cylinder", "count": 1,
                           "item": {"radius": 1.1, "height": 0.35,
                                    "color": "stone"}, "at": [0, 0, 0]},
            "pedestal")
        add("add_object", {"shape": shape, "count": 1,
                           "item": {"color": color} if color else
                           {"material": "gold"},
                           "at": [0, 0, 0.35], "scale_factor": 1.4},
            "hero product on the pedestal")
        add("set_lighting", {"lighting": lighting or "studio"},
            "studio product light")
        add("set_camera", {"camera": "close"}, "close product framing")
        assumptions.append(f"hero shape {shape}")
    else:
        source = "rule-grammar decomposition"
        ops = parse_command(goal)
        if all(op["op"] == "unknown" for op in ops):
            raise AIError(f"cannot plan goal {goal!r}", "E_PLAN",
                          "name a shape/template, e.g. 'mandir banao', "
                          "'forest banao', 'lal gola banao'")
        for op in ops:
            if op["op"] == "unknown":
                assumptions.append(f"skipped unparseable clause: "
                                   f"{op.get('source')!r}")
                continue
            add("apply_op", {"op": {k: v for k, v in op.items()
                                    if k != "source"}},
                f"from clause {op.get('source', '')!r}")
    add("inspect_scene", {}, "verify what was built (structured JSON)")
    if render_path or words & {"render", "photo", "tasveer", "poster"}:
        add("render", {"path": render_path or "shot.png", "width": 480,
                       "height": 270}, "render the planned scene")
    return {"goal": goal, "source": source, "steps": steps,
            "assumptions": assumptions,
            "note": "rule-based plan, no LLM; edit steps before executing "
                    "if an assumption is wrong"}


def execute_plan(plan, scene=None, registry=None):
    """Run a plan's steps through the tool registry, in order; stops at
    the first step whose result reports ok=False."""
    scene = scene or AIScene()
    registry = registry or default_tools(scene)
    results = []
    for step in plan["steps"]:
        out = registry.call(step["tool"], step["args"])
        results.append({"step": step["id"], "tool": step["tool"],
                        "result": out})
        if isinstance(out, dict) and out.get("ok") is False:
            break
    ok = all(not (isinstance(r["result"], dict) and
                  r["result"].get("ok") is False) for r in results)
    return {"ok": ok, "scene": scene, "results": results,
            "inspect": inspect_scene(scene)}


# ---------------------------------------------------------------- tools
_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and
    not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


class ToolRegistry:
    """Named tools with JSON-Schema params + validated calls + export to
    OpenAI / Anthropic tool formats for external agent frameworks."""

    def __init__(self):
        self._tools = {}

    def register(self, name, fn, description, parameters=None):
        if name in self._tools:
            raise AIError(f"tool {name!r} already registered", "E_TOOL_DUP",
                          "pick a new name or use a fresh registry")
        self._tools[name] = {
            "name": name, "fn": fn, "description": description,
            "parameters": parameters or {"type": "object",
                                         "properties": {}, "required": []}}
        return fn

    def tool(self, name, description, parameters=None):
        def wrap(fn):
            self.register(name, fn, description, parameters)
            return fn
        return wrap

    def names(self):
        return sorted(self._tools)

    def list_tools(self):
        return [{"name": t["name"], "description": t["description"],
                 "parameters": t["parameters"]}
                for t in (self._tools[k] for k in self.names())]

    def to_openai_tools(self):
        return [{"type": "function",
                 "function": {"name": t["name"],
                              "description": t["description"],
                              "parameters": t["parameters"]}}
                for t in self.list_tools()]

    def to_anthropic_tools(self):
        return [{"name": t["name"], "description": t["description"],
                 "input_schema": t["parameters"]}
                for t in self.list_tools()]

    def call(self, name, args=None):
        args = dict(args or {})
        if name not in self._tools:
            raise AIError(f"unknown tool {name!r}", "E_TOOL",
                          f"available: {self.names()}")
        schema = self._tools[name]["parameters"]
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in args:
                raise AIError(f"tool {name} missing required arg {req!r}",
                              "E_TOOL_ARG",
                              f"required: {schema['required']}")
        for key, value in args.items():
            if key not in props:
                raise AIError(f"tool {name} got unknown arg {key!r}",
                              "E_TOOL_ARG", f"allowed: {sorted(props)}")
            spec = props[key]
            check = _TYPE_CHECKS.get(spec.get("type"))
            if check and not check(value):
                raise AIError(f"tool {name} arg {key!r} must be "
                              f"{spec['type']}, got {type(value).__name__}",
                              "E_TOOL_ARG", str(spec))
            if "enum" in spec and value not in spec["enum"]:
                raise AIError(f"tool {name} arg {key!r}={value!r} not in "
                              f"{spec['enum']}", "E_TOOL_ARG", str(spec))
        return self._tools[name]["fn"](**args)


def _schema(props, required=()):
    return {"type": "object", "properties": props,
            "required": list(required)}


def default_tools(scene):
    """Built-in tools bound to one AIScene (the agent-facing surface)."""
    reg = ToolRegistry()
    shapes = VOCABULARY["shapes"] + VOCABULARY["composites"]

    def add_object(shape, count=1, item=None, at=None, arrangement=None,
                   composite=False, scale_factor=1.0, name=None):
        op = {"op": "add", "shape": shape, "count": count,
              "item": item or {},
              "composite": composite or
              shape in VOCABULARY["composites"],
              "scale_factor": scale_factor}
        if at:
            op["at"] = at
        if arrangement:
            op["arrangement"] = arrangement
        if name:
            op["name"] = name
        return scene.apply([op])

    reg.register("add_object", add_object,
                 "Add shape(s) to the scene (row/grid/circle/stack via "
                 "arrangement). Composites: tree, building, temple.",
                 _schema({"shape": {"type": "string", "enum": shapes},
                          "count": {"type": "integer"},
                          "item": {"type": "object"},
                          "at": {"type": "array"},
                          "arrangement": {"type": "object"},
                          "composite": {"type": "boolean"},
                          "scale_factor": {"type": "number"},
                          "name": {"type": "string"}}, ["shape"]))
    reg.register("remove_object",
                 lambda selector: scene.apply(
                     [{"op": "remove", "selector": selector}]),
                 "Remove object(s) matching selector {shape,color,name,which}",
                 _schema({"selector": {"type": "object"}}, ["selector"]))
    reg.register("move_object",
                 lambda selector, delta: scene.apply(
                     [{"op": "move", "selector": selector, "delta": delta}]),
                 "Move matching object(s) by delta [dx,dy,dz] metres",
                 _schema({"selector": {"type": "object"},
                          "delta": {"type": "array"}},
                         ["selector", "delta"]))
    reg.register("scale_object",
                 lambda selector, factor: scene.apply(
                     [{"op": "scale", "selector": selector,
                       "factor": factor}]),
                 "Scale matching object(s) by factor",
                 _schema({"selector": {"type": "object"},
                          "factor": {"type": "number"}},
                         ["selector", "factor"]))
    reg.register("recolor_object",
                 lambda selector, color: scene.apply(
                     [{"op": "recolor", "selector": selector,
                       "color": color}]),
                 "Recolor matching object(s)",
                 _schema({"selector": {"type": "object"},
                          "color": {"type": "string",
                                    "enum": VOCABULARY["colors"]}},
                         ["selector", "color"]))
    reg.register("set_lighting",
                 lambda lighting: scene.apply(
                     [{"op": "set_lighting", "lighting": lighting}]),
                 "Set lighting preset",
                 _schema({"lighting": {"type": "string",
                                       "enum": VOCABULARY["lighting"]}},
                         ["lighting"]))
    reg.register("set_camera",
                 lambda camera: scene.apply(
                     [{"op": "set_camera", "camera": camera}]),
                 "Set camera view preset",
                 _schema({"camera": {"type": "string",
                                     "enum": VOCABULARY["cameras"]}},
                         ["camera"]))
    reg.register("inspect_scene", lambda: inspect_scene(scene),
                 "Structured JSON scene graph (objects, counts, bounds)",
                 _schema({}))
    reg.register("query_scene", lambda query: query_scene(scene, query),
                 "Filter objects, e.g. query='shape=sphere color=red'",
                 _schema({"query": {"type": "string"}}, ["query"]))
    reg.register("say", lambda text: scene.say(text),
                 "Natural-language command (English/Hinglish, rule grammar)",
                 _schema({"text": {"type": "string"}}, ["text"]))
    reg.register("plan_goal", lambda goal: plan_goal(goal),
                 "Decompose a goal into ordered tool steps",
                 _schema({"goal": {"type": "string"}}, ["goal"]))
    reg.register("apply_op", lambda op: scene.apply([op]),
                 "Apply one raw structured op (see OP_KINDS)",
                 _schema({"op": {"type": "object"}}, ["op"]))
    reg.register("render",
                 lambda path="shot.png", width=480, height=270:
                 scene.render(path, width, height),
                 "Render the scene to a PNG file",
                 _schema({"path": {"type": "string"},
                          "width": {"type": "integer"},
                          "height": {"type": "integer"}}))
    reg.register("undo", lambda: scene.apply([{"op": "undo"}]),
                 "Undo the last mutation", _schema({}))
    reg.register("clear", lambda: scene.apply([{"op": "clear"}]),
                 "Remove every object", _schema({}))
    return reg


# ---------------------------------------------------------------- LLM hook
class LLMHook:
    """Interface for a caller-supplied language model. Subclass and
    implement complete(prompt) -> str, or use FunctionHook(fn).
    EmberEngine bundles NO model; this is only the socket."""

    def complete(self, prompt):
        raise NotImplementedError(
            "LLMHook.complete: plug in your own model/API call here")


class FunctionHook(LLMHook):
    def __init__(self, fn):
        self._fn = fn

    def complete(self, prompt):
        return self._fn(prompt)


def build_llm_prompt(text, scene=None, registry=None):
    """Prompt for an external LLM: op schema + tools + current inspect.
    The model must answer with a JSON list of ops and nothing else."""
    scene = scene or AIScene()
    registry = registry or default_tools(scene)
    return (
        "You drive a 3D scene by emitting ops. Reply with ONLY a JSON list "
        "of ops, no prose. Each op is an object with an 'op' field, one of "
        f"{list(OP_KINDS)}. Add example: "
        '{"op":"add","shape":"sphere","count":1,"item":{"color":"red"},'
        '"at":[0,0,0]}. '
        f"Shapes: {VOCABULARY['shapes'] + VOCABULARY['composites']}. "
        f"Colors: {VOCABULARY['colors']}. "
        f"Lighting: {VOCABULARY['lighting']}. "
        f"Cameras: {VOCABULARY['cameras']}. "
        "Selectors: {shape,color,name,which:last|first|all}. "
        f"Tools available: {json.dumps(registry.list_tools())}. "
        f"Current scene: {json.dumps(inspect_scene(scene))}. "
        f"User command: {text!r}")


def parse_llm_ops(response):
    """Strictly extract + validate a JSON op list from an LLM response.
    Raises AIError on anything that is not valid ops (only repair: strip
    a markdown code fence)."""
    if not isinstance(response, str):
        raise AIError("LLM response is not text", "E_LLM",
                      "hook must return a string")
    text = response.strip()
    fence = re.match(r"```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as err:
        raise AIError(f"LLM response is not JSON: {err}", "E_LLM_JSON",
                      "model must reply with a JSON list of ops only") \
            from err
    if isinstance(data, dict) and "ops" in data:
        data = data["ops"]
    return validate_ops(data)


class LLMBridge:
    """Optional LLM front-end with honest fallback.

    hook=None (default): pure rule grammar, labelled as such.
    hook given: prompt -> model JSON ops -> strict validation -> apply.
    Invalid model output falls back to the grammar and says so in
    ``warnings``; it never pretends the model succeeded."""

    def __init__(self, scene=None, hook=None):
        self.scene = scene or AIScene()
        self.hook = hook

    def run(self, text):
        if self.hook is None:
            result = self.scene.say(text)
            result["llm_used"] = False
            return result
        try:
            ops = parse_llm_ops(self.hook.complete(
                build_llm_prompt(text, self.scene)))
        except Exception as err:
            result = self.scene.say(text)
            result["llm_used"] = False
            result["warnings"] = [f"LLM hook failed ({err}); "
                                  "fell back to rule grammar"]
            return result
        result = self.scene.apply(ops)
        result["ops"] = ops
        result["source"] = "caller-supplied LLM hook (validated ops)"
        result["llm_used"] = True
        result["warnings"] = []
        return result
