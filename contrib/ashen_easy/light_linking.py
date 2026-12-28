"""Light linking, shadow linking and light groups for Ashen Easy.

Blender Cycles semantics, in the easy layer, on top of ``lights.py``:

    from lights import light_rig
    from light_linking import LinkedRig

    rig = LinkedRig(light_rig("three_point"))
    rig.collection("hero", ["body", "face", "hat"])
    rig.link("key", "@hero")                 # key light ONLY hits hero
    rig.link("rim", "backdrop", "exclude")   # rim hits all but backdrop
    rig.shadow_link("key", "wall", "exclude")# wall casts no key shadow
    rig.group("warm", ["key"], intensity=1.0)
    rig.group("cool", ["fill", "rim"], intensity=0.8)

    rig.affects("key", "body")        # True
    rig.affects("key", "backdrop")    # False
    rig.casts_shadow_for("key", "wall")   # False
    rig.irradiance_at((0, 0, 1), (0, 0, 1), receiver="body")
    rig.irradiance_by_group((0, 0, 1), (0, 0, 1), receiver="body")
    rig.set_group_intensity("warm", 2.0)  # relight, no re-render maths
    rig.compile(["body", "backdrop", "wall"])  # renderer-ready bitmasks

Rules
-----
A link rule targets an object name (``"body"``), a collection
(``"@hero"`` or ``"collection:hero"``), or a wildcard pattern
(``"hero_*"``, fnmatch).  Each rule is ``include`` or ``exclude``.
Resolution, most specific wins:

    exact object  >  collection  >  wildcard  >  default

Ties at the same specificity: ``exclude`` wins.  The default depends on
the rule set: a light with NO include rules affects everything (minus
excludes); as soon as any include rule exists, the light affects ONLY
what its include rules cover (minus excludes) -- exactly how Cycles
behaves once you start adding receivers.  Shadow linking is the same
machinery over *blockers*: which objects may cast a shadow for a light,
independent of who receives the light.  A light with
``cast_shadow=False`` / shadow disabled casts for nobody.

Light groups (Cycles light groups): each light belongs to at most one
named group; ungrouped lights report under ``"ungrouped"``.
``irradiance_by_group`` splits a point's linked irradiance per group so
a compositor can relight: group ``intensity`` and ``tint`` multipliers
apply in ``irradiance_at(..., relight=True)`` (default) and in
``relight(passes)`` over pre-rendered per-group passes.  With
``relight=False`` the raw sum equals the plain linked sum, and the raw
per-group split always sums to it -- that identity is proof-tested.

Renderer integration: ``passes.render_passes(..., names=[...],
linked_rig=rig)`` shades real geometry with this rig -- linking filters
receivers, shadow linking filters shadow-ray occluders, and raw
light-group passes (``result.light_groups``, EXR ``lightgroup.<name>``)
relight without re-rendering.  ``compile()`` still emits bitmasks for
other renderers (multilight/pathtrace do not read them yet), and
``irradiance_at`` is the analytic reference, same maths as
``lights.py``.  Nothing here imports Ashen Core.
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field

try:  # package or flat import, like the rest of ashen_easy
    from .lights import LightRig, light_from_dict
except ImportError:  # pragma: no cover - exercised by flat test imports
    from lights import LightRig, light_from_dict

__all__ = ["LinkRule", "LinkSet", "LightGroup", "LinkedRig", "cheat_sheet",
           "UNGROUPED"]

UNGROUPED = "ungrouped"
_STATES = ("include", "exclude")


def _name(value, what):
    text = str(value).strip()
    if not text:
        raise ValueError(f"{what} name must not be empty.")
    return text


def _state(value):
    key = str(value).strip().lower()
    aliases = {"in": "include", "only": "include", "out": "exclude",
               "not": "exclude"}
    key = aliases.get(key, key)
    if key not in _STATES:
        raise ValueError(f"Link state must be 'include' or 'exclude', "
                         f"got {value!r}.")
    return key


def _targets(value):
    """One target or an iterable of targets -> list of strings."""
    if isinstance(value, str):
        return [_name(value, "link target")]
    return [_name(v, "link target") for v in value]


# ------------------------------------------------------------------- rules
@dataclass(frozen=True)
class LinkRule:
    """One include/exclude rule.  ``target``: object name, ``@collection``
    or a wildcard pattern containing ``* ? [``."""
    target: str
    state: str = "include"

    def __post_init__(self):
        object.__setattr__(self, "target", _name(self.target, "link target"))
        object.__setattr__(self, "state", _state(self.state))

    @property
    def kind(self):
        if self.target.startswith(("@", "collection:")):
            return "collection"
        if any(c in self.target for c in "*?["):
            return "pattern"
        return "object"

    @property
    def collection_name(self):
        t = self.target
        return t[1:] if t.startswith("@") else t.split(":", 1)[1]

    @property
    def specificity(self):
        return {"object": 3, "collection": 2, "pattern": 1}[self.kind]

    def matches(self, obj, collections):
        if self.kind == "object":
            return obj == self.target
        if self.kind == "pattern":
            return fnmatch.fnmatchcase(obj, self.target)
        return obj in collections.expand(self.collection_name)

    def to_dict(self):
        return dict(target=self.target, state=self.state)

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, cls):
            return data
        if isinstance(data, str):
            return cls(data)
        return cls(data["target"], data.get("state", "include"))


class Collections:
    """Named object sets; members may be ``@other`` (nested, cycle-safe)."""

    def __init__(self, data=None):
        self._map = {}
        for name, members in (data or {}).items():
            self.define(name, members)

    def define(self, name, members):
        name = _name(name, "collection")
        self._map[name] = _targets(members)
        self.expand(name)  # validate eagerly: unknown/cycle raises now
        return self

    def expand(self, name, _seen=()):
        name = _name(name, "collection")
        if name in _seen:
            raise ValueError("Collection cycle: "
                             + " -> ".join(_seen + (name,)) + ".")
        if name not in self._map:
            raise ValueError(f"No collection named '{name}'. Collections: "
                             f"{', '.join(sorted(self._map)) or '(none)'}.")
        out = set()
        for member in self._map[name]:
            if member.startswith(("@", "collection:")):
                sub = member[1:] if member.startswith("@") \
                    else member.split(":", 1)[1]
                out |= self.expand(sub, _seen + (name,))
            else:
                out.add(member)
        return out

    def names(self):
        return sorted(self._map)

    def to_dict(self):
        return {k: list(v) for k, v in self._map.items()}


class LinkSet:
    """The rules for one light (receivers, or shadow blockers)."""

    def __init__(self, rules=()):
        self.rules = [LinkRule.from_dict(r) for r in rules]

    def add(self, targets, state="include"):
        for target in _targets(targets):
            rule = LinkRule(target, state)
            self.rules = [r for r in self.rules if r.target != target]
            self.rules.append(rule)
        return self

    def remove(self, targets):
        drop = set(_targets(targets))
        self.rules = [r for r in self.rules if r.target not in drop]
        return self

    def clear(self):
        self.rules = []
        return self

    @property
    def has_include(self):
        return any(r.state == "include" for r in self.rules)

    def resolve(self, obj, collections):
        """True/False: does this set admit ``obj``?  See module rules."""
        obj = _name(obj, "object")
        best_spec, verdict = 0, None
        for rule in self.rules:
            if not rule.matches(obj, collections):
                continue
            if rule.specificity > best_spec:
                best_spec, verdict = rule.specificity, rule.state
            elif rule.specificity == best_spec and rule.state == "exclude":
                verdict = "exclude"  # tie: exclude wins
        if verdict is not None:
            return verdict == "include"
        return not self.has_include  # no include rules -> admits all

    def to_dict(self):
        return [r.to_dict() for r in self.rules]

    @classmethod
    def from_dict(cls, data):
        return cls(data or [])


# ------------------------------------------------------------------ groups
@dataclass
class LightGroup:
    """A Cycles-style light group: lights + relight multipliers."""
    name: str
    lights: list = field(default_factory=list)
    intensity: float = 1.0
    tint: tuple = (1.0, 1.0, 1.0)   # linear RGB multiplier

    def __post_init__(self):
        self.name = _name(self.name, "light group")
        self.lights = [_name(l, "light") for l in self.lights]
        if len(set(self.lights)) != len(self.lights):
            raise ValueError(f"Light group '{self.name}' lists a light twice.")
        self.intensity = float(self.intensity)
        if self.intensity < 0:
            raise ValueError(f"Light group '{self.name}' intensity must be "
                             f">= 0, got {self.intensity}.")
        tint = tuple(float(c) for c in self.tint)
        if len(tint) != 3 or any(c < 0 for c in tint):
            raise ValueError(f"Light group '{self.name}' tint must be 3 "
                             f"non-negative numbers, got {self.tint!r}.")
        self.tint = tint

    def apply(self, rgb):
        return tuple(c * self.intensity * t
                     for c, t in zip(rgb, self.tint))

    @property
    def pass_name(self):
        return f"lightgroup.{self.name}"

    def to_dict(self):
        return dict(name=self.name, lights=list(self.lights),
                    intensity=self.intensity, tint=list(self.tint))

    @classmethod
    def from_dict(cls, data):
        return cls(data["name"], data.get("lights", []),
                   data.get("intensity", 1.0),
                   tuple(data.get("tint", (1, 1, 1))))


# -------------------------------------------------------------------- rig
class LinkedRig:
    """A ``LightRig`` + light linking + shadow linking + light groups."""

    def __init__(self, rig=None, collections=None):
        if rig is None:
            rig = LightRig()
        elif not isinstance(rig, LightRig):
            rig = LightRig(lights=list(rig))
        self.rig = rig
        names = [l.name for l in rig.lights]
        if len(set(names)) != len(names):
            raise ValueError("LinkedRig needs unique light names to link "
                             f"by; got {names}. Rename duplicates.")
        self.collections = Collections(collections)
        self._links = {}         # light name -> LinkSet (receivers)
        self._shadow_links = {}  # light name -> LinkSet (blockers)
        self._groups = {}        # group name -> LightGroup

    # -- plumbing ------------------------------------------------------
    def _light(self, name):
        return self.rig.by_name(_name(name, "light"))  # raises w/ list

    def _set_for(self, store, light):
        self._light(light)
        return store.setdefault(light, LinkSet())

    @property
    def lights(self):
        return self.rig.lights

    def collection(self, name, members):
        self.collections.define(name, members)
        return self

    # -- light linking ---------------------------------------------------
    def link(self, light, receivers, state="include"):
        """Link ``light`` to receiver(s): object / @collection / pattern.
        First include rule switches the light to only-these mode."""
        self._set_for(self._links, light).add(receivers, state)
        self._validate_collections(self._links[light])
        return self

    def unlink(self, light, receivers=None):
        """Remove rules for ``receivers`` (or all rules if omitted)."""
        link_set = self._set_for(self._links, light)
        link_set.clear() if receivers is None else link_set.remove(receivers)
        return self

    def affects(self, light, receiver):
        """Does ``light`` illuminate ``receiver``? (enabled lights only
        count as affecting; a disabled light affects nobody.)"""
        obj = self._light(light)
        if not obj.enabled:
            return False
        link_set = self._links.get(light)
        return True if link_set is None else \
            link_set.resolve(receiver, self.collections)

    def lights_for(self, receiver):
        return [l.name for l in self.rig.enabled_lights
                if self.affects(l.name, receiver)]

    def receivers_for(self, light, objects):
        return [o for o in objects if self.affects(light, o)]

    # -- shadow linking --------------------------------------------------
    def shadow_link(self, light, blockers, state="include"):
        """Link which objects may cast shadows for ``light``.  First
        include rule: only those blockers cast; excludes carve out."""
        self._set_for(self._shadow_links, light).add(blockers, state)
        self._validate_collections(self._shadow_links[light])
        return self

    def shadow_unlink(self, light, blockers=None):
        link_set = self._set_for(self._shadow_links, light)
        link_set.clear() if blockers is None else link_set.remove(blockers)
        return self

    def casts_shadow_for(self, light, blocker):
        obj = self._light(light)
        if not obj.enabled or not obj.shadow.enabled:
            return False
        link_set = self._shadow_links.get(light)
        return True if link_set is None else \
            link_set.resolve(blocker, self.collections)

    def shadow_casters_for(self, light, objects):
        return [o for o in objects if self.casts_shadow_for(light, o)]

    def shadow_factor(self, light, occluders):
        """1.0 = fully lit, 0.0 = shadowed, given the objects between
        the point and ``light``.  Only shadow-linked occluders count,
        so unlinking a blocker removes its shadow but not the light."""
        return 0.0 if any(self.casts_shadow_for(light, o)
                          for o in occluders) else 1.0

    def _validate_collections(self, link_set):
        for rule in link_set.rules:
            if rule.kind == "collection":
                self.collections.expand(rule.collection_name)  # raises

    # -- light groups ------------------------------------------------------
    def group(self, name, lights, intensity=1.0, tint=(1, 1, 1)):
        """Create/replace a light group.  A light joins at most one
        group (Cycles rule); stealing one from another group raises."""
        grp = LightGroup(name, _targets(lights), intensity, tint)
        for light in grp.lights:
            self._light(light)
            owner = self.group_of(light)
            if owner is not None and owner != grp.name:
                raise ValueError(f"Light '{light}' is already in group "
                                 f"'{owner}'; a light has one group. "
                                 f"Remove it there first.")
        self._groups[grp.name] = grp
        return self

    def ungroup(self, name):
        self._groups.pop(_name(name, "light group"), None)
        return self

    def group_of(self, light):
        self._light(light)
        for grp in self._groups.values():
            if light in grp.lights:
                return grp.name
        return None

    def groups(self):
        return [self._groups[k] for k in sorted(self._groups)]

    def pass_names(self):
        """Render-pass names for the groups (+ ungrouped if any light
        is ungrouped), e.g. ``lightgroup.warm``."""
        names = [g.pass_name for g in self.groups()]
        if any(self.group_of(l.name) is None for l in self.rig.lights):
            names.append(f"lightgroup.{UNGROUPED}")
        return names

    def set_group_intensity(self, name, intensity):
        grp = self._group(name)
        grp.intensity = LightGroup(grp.name, grp.lights,
                                   intensity).intensity
        return self

    def set_group_tint(self, name, tint):
        grp = self._group(name)
        grp.tint = LightGroup(grp.name, grp.lights, 1.0, tint).tint
        return self

    def _group(self, name):
        name = _name(name, "light group")
        if name not in self._groups:
            raise ValueError(f"No light group named '{name}'. Groups: "
                             f"{', '.join(sorted(self._groups)) or '(none)'}.")
        return self._groups[name]

    # -- irradiance (CPU reference) ---------------------------------------
    def irradiance_by_light(self, point=(0, 0, 0), normal=None,
                            receiver=None, occluders=None):
        """{light name: linear RGB} after linking + shadow linking.
        ``receiver=None`` means an unnamed receiver: exclude-only and
        unlinked lights count, include-mode (only-these) lights skip it
        since it is in no include set.  ``occluders``: {light: [blockers]}."""
        out = {}
        for light in self.rig.enabled_lights:
            if receiver is not None and not self.affects(light.name,
                                                         receiver):
                continue
            if receiver is None and self._links.get(light.name) \
                    and self._links[light.name].has_include:
                continue
            rgb = light.irradiance_at(point, normal)
            factor = self.shadow_factor(
                light.name, (occluders or {}).get(light.name, ()))
            out[light.name] = tuple(c * factor for c in rgb)
        return out

    def irradiance_by_group(self, point=(0, 0, 0), normal=None,
                            receiver=None, occluders=None):
        """Raw (pre-relight) per-group split; sums to the linked total."""
        out = {}
        for light_name, rgb in self.irradiance_by_light(
                point, normal, receiver, occluders).items():
            key = self.group_of(light_name) or UNGROUPED
            acc = out.setdefault(key, [0.0, 0.0, 0.0])
            for i in range(3):
                acc[i] += rgb[i]
        return {k: tuple(v) for k, v in out.items()}

    def relight(self, group_passes):
        """Combine per-group passes {group name: rgb} with each group's
        intensity/tint -- the compositor relight step."""
        total = [0.0, 0.0, 0.0]
        for name, rgb in group_passes.items():
            grp = self._groups.get(name)
            rgb = grp.apply(rgb) if grp else tuple(rgb)
            for i in range(3):
                total[i] += rgb[i]
        return tuple(total)

    def irradiance_at(self, point=(0, 0, 0), normal=None, receiver=None,
                      occluders=None, relight=True):
        """Total linked irradiance at a point.  ``relight=True`` applies
        group intensity/tint; False is the raw linked sum."""
        by_group = self.irradiance_by_group(point, normal, receiver,
                                            occluders)
        if relight:
            return self.relight(by_group)
        total = [0.0, 0.0, 0.0]
        for rgb in by_group.values():
            for i in range(3):
                total[i] += rgb[i]
        return tuple(total)

    # -- renderer-ready compile -------------------------------------------
    def compile(self, objects):
        """Bitmasks over ``objects`` (<=64) for a renderer: per light,
        receiver_mask, shadow_mask, group index (-1 = ungrouped).
        Bit i set <=> affects/casts for objects[i]."""
        objects = [_name(o, "object") for o in objects]
        if len(objects) > 64:
            raise ValueError(f"compile() supports <=64 objects (one mask "
                             f"word), got {len(objects)}.")
        if len(set(objects)) != len(objects):
            raise ValueError(f"compile() objects must be unique: {objects}.")
        group_index = {g.name: i for i, g in enumerate(self.groups())}
        lights = []
        for light in self.rig.lights:
            recv = shadow = 0
            for i, obj in enumerate(objects):
                if self.affects(light.name, obj):
                    recv |= 1 << i
                if self.casts_shadow_for(light.name, obj):
                    shadow |= 1 << i
            owner = self.group_of(light.name)
            lights.append(dict(name=light.name, kind=light.kind,
                               enabled=light.enabled,
                               receiver_mask=recv, shadow_mask=shadow,
                               group=owner,
                               group_index=group_index.get(owner, -1)))
        return dict(objects=objects,
                    groups=[g.name for g in self.groups()],
                    lights=lights)

    # -- serialisation / describe ------------------------------------------
    def to_dict(self):
        return dict(
            rig=self.rig.to_dict(),
            collections=self.collections.to_dict(),
            links={k: v.to_dict() for k, v in self._links.items() if v.rules},
            shadow_links={k: v.to_dict()
                          for k, v in self._shadow_links.items() if v.rules},
            groups=[g.to_dict() for g in self.groups()])

    @classmethod
    def from_dict(cls, data):
        out = cls(LightRig.from_dict(data["rig"]),
                  collections=data.get("collections"))
        for light, rules in data.get("links", {}).items():
            out._set_for(out._links, light).rules = \
                [LinkRule.from_dict(r) for r in rules]
            out._validate_collections(out._links[light])
        for light, rules in data.get("shadow_links", {}).items():
            out._set_for(out._shadow_links, light).rules = \
                [LinkRule.from_dict(r) for r in rules]
            out._validate_collections(out._shadow_links[light])
        for grp in data.get("groups", []):
            g = LightGroup.from_dict(grp)
            out.group(g.name, g.lights, g.intensity, g.tint)
        return out

    def describe(self):
        lines = [self.rig.describe()]
        for name in self.collections.names():
            lines.append(f"  collection @{name}: "
                         f"{', '.join(sorted(self.collections.expand(name)))}")
        for light in self.rig.lights:
            bits = []
            for label, store in (("links", self._links),
                                 ("shadow-links", self._shadow_links)):
                rules = store.get(light.name)
                if rules and rules.rules:
                    bits.append(label + " " + ", ".join(
                        f"{'+' if r.state == 'include' else '-'}{r.target}"
                        for r in rules.rules))
            owner = self.group_of(light.name)
            if owner:
                bits.append(f"group {owner}")
            if bits:
                lines.append(f"  {light.name}: " + "; ".join(bits))
        for grp in self.groups():
            lines.append(f"  group {grp.name}: {', '.join(grp.lights)} "
                         f"x{grp.intensity:g}")
        return "\n".join(lines)


def cheat_sheet():
    return (
        "ashen_easy light linking cheat sheet\n"
        "  rig = LinkedRig(light_rig('three_point'))\n"
        "  rig.collection('hero', ['body', 'face'])\n"
        "  rig.link('key', '@hero')            # key ONLY hits hero\n"
        "  rig.link('rim', 'backdrop', 'exclude')\n"
        "  rig.link('key', 'prop_*')           # wildcards ok\n"
        "  rig.shadow_link('key', 'wall', 'exclude')  # no key shadow\n"
        "  rig.group('warm', ['key'], intensity=1.2, tint=(1,.9,.8))\n"
        "  rig.affects('key', 'body'); rig.casts_shadow_for('key', 'wall')\n"
        "  rig.lights_for('body'); rig.receivers_for('key', objects)\n"
        "  rig.irradiance_at(point, normal, receiver='body',\n"
        "                    occluders={'key': ['wall']})\n"
        "  rig.irradiance_by_group(...)  # raw split, sums to total\n"
        "  rig.set_group_intensity('warm', 2)  # relight, no re-render\n"
        "  rig.compile(objects)  # receiver/shadow bitmasks + group idx\n"
        "  Rules: exact > @collection > pattern > default; tie=exclude;\n"
        "  first include rule switches a light to only-these mode."
    )
