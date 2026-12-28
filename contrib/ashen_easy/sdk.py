"""sdk -- typed, fluent Python SDK over the ashen_easy scene spec.

The dict spec stays the wire format (see scene_schema.SCENE_SCHEMA);
this module is polish for humans and agents writing Python:

    from ashen_easy.sdk import Scene
    scene = (Scene(name="hero", lighting="sunset", camera="hero")
             .box(size=(2, 2, 1), color="terracotta")
             .sphere(radius=0.6, at=(0, 0, 1), material="gold")
             .text("EMBER", size=1.2, at=(0, 0, 2.4), color="cream"))
    assert scene.check().ok
    print(scene.preview()["bounds"])
    scene.save("hero.json")          # plain JSON spec, CLI/Rust-ready
    built, camera = scene.build()    # real Ashen Core (scene, camera)

    from ashen_easy.sdk import EmberClient
    client = EmberClient()
    resp = client.request("check", spec=scene.spec())   # ember/1 envelope
    assert resp["ok"] and resp["id"] == 1

Every builder method returns ``self`` for chaining, validates nothing
until ``check()`` (so a half-built scene is fine), and ``spec()`` returns
a fresh deep copy -- mutating it cannot corrupt the builder.  Unknown
item options raise ``TypeError`` immediately (typos fail at the call
site, not at render time).  ``CheckResult`` is a frozen dataclass with
``.ok/.errors/.warnings`` and ``.raise_if_bad()``.
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence, Union

from . import cli_easy as _cli
from .scene_schema import PROTOCOL, handle_request, validate_scene_schema

__all__ = ["Scene", "CheckResult", "EmberClient", "SpecError"]

Vec3 = Sequence[float]
_ITEM_OPTS = frozenset(_cli._ITEM_KEYS) - {"shape"}


class SpecError(ValueError):
    """Raised by CheckResult.raise_if_bad(); carries structured errors."""

    def __init__(self, errors: list):
        self.errors = list(errors)
        super().__init__("invalid scene spec:\n" + "\n".join(
            f"  - {e['path']}: {e['message']}" for e in self.errors))


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    errors: tuple = ()
    warnings: tuple = ()
    schema_errors: tuple = ()
    semantic_errors: tuple = ()

    @classmethod
    def from_validation(cls, result: dict) -> "CheckResult":
        return cls(ok=result["ok"], errors=tuple(result["errors"]),
                   warnings=tuple(result["warnings"]),
                   schema_errors=tuple(result["schema_errors"]),
                   semantic_errors=tuple(result["semantic_errors"]))

    def raise_if_bad(self) -> "CheckResult":
        if not self.ok:
            raise SpecError(list(self.errors))
        return self

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": list(self.errors),
                "warnings": list(self.warnings)}


class Scene:
    """Fluent builder for one scene spec (dict = wire format)."""

    def __init__(self, *, name: Optional[str] = None,
                 lighting: str = "noon", camera: Union[str, dict] = "hero",
                 ground: Optional[str] = "sage", ground_size: float = 24.0,
                 width: int = 1280, height: int = 720,
                 output: str = "ashen.png"):
        self._spec: dict[str, Any] = {
            "lighting": lighting, "camera": camera, "ground": ground,
            "ground_size": ground_size, "width": width, "height": height,
            "output": output, "items": []}
        if name is not None:
            self._spec["name"] = name

    # -- construction ------------------------------------------------------
    @classmethod
    def from_spec(cls, spec: Union[dict, list, str, os.PathLike]) -> "Scene":
        """Builder seeded from a dict / item list / JSON string / .json path."""
        if isinstance(spec, (str, os.PathLike)):
            text = str(spec).strip()
            data = json.loads(text) if text.startswith(("{", "[")) \
                else _cli.load_spec(text)
        else:
            data = spec
        if isinstance(data, list):
            data = {"items": data}
        if not isinstance(data, dict):
            raise SpecError([{"path": "$", "code": "E_SPEC_TYPE",
                              "message": f"spec must be dict/list/JSON/path, "
                                         f"got {type(data).__name__}"}])
        scene = cls()
        scene._spec = copy.deepcopy(data)
        scene._spec.setdefault("items", [])
        return scene

    def add(self, shape: str, **opts: Any) -> "Scene":
        """Add any shape by name; unknown options raise TypeError now."""
        unknown = sorted(set(opts) - _ITEM_OPTS)
        if unknown:
            raise TypeError(
                f"unknown item option(s) {unknown} for shape {shape!r}; "
                f"valid: {', '.join(sorted(_ITEM_OPTS))}")
        item = {"shape": shape}
        for key, value in opts.items():
            item[key] = list(value) if isinstance(value, tuple) else value
        self._spec.setdefault("items", []).append(item)
        return self

    # Named shortcuts (same options as add()).
    def box(self, **opts): return self.add("box", **opts)
    def cube(self, **opts): return self.add("cube", **opts)
    def sphere(self, **opts): return self.add("sphere", **opts)
    def cylinder(self, **opts): return self.add("cylinder", **opts)
    def cone(self, **opts): return self.add("cone", **opts)
    def torus(self, **opts): return self.add("torus", **opts)
    def vase(self, **opts): return self.add("vase", **opts)
    def column(self, **opts): return self.add("column", **opts)
    def prism(self, **opts): return self.add("prism", **opts)
    def roof(self, **opts): return self.add("roof", **opts)

    def text(self, text: str, **opts) -> "Scene":
        return self.add("text", text=text, **opts)

    def extend(self, items: Iterable[dict]) -> "Scene":
        for item in items:
            item = dict(item)
            self.add(item.pop("shape", "box"), **item)
        return self

    # -- scene-level setters (chainable) ------------------------------------
    def lighting(self, value: str) -> "Scene":
        self._spec["lighting"] = value; return self

    def camera(self, value: Union[str, dict]) -> "Scene":
        self._spec["camera"] = value; return self

    def ground(self, value: Optional[str], size: Optional[float] = None):
        self._spec["ground"] = value
        if size is not None:
            self._spec["ground_size"] = size
        return self

    def size(self, width: int, height: int) -> "Scene":
        self._spec["width"], self._spec["height"] = width, height
        return self

    def film(self, **opts) -> "Scene":
        self._spec["film"] = dict(opts); return self

    # -- outputs -------------------------------------------------------------
    def spec(self) -> dict:
        """Fresh deep copy of the wire-format spec dict."""
        return copy.deepcopy(self._spec)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self._spec, indent=indent) + "\n"

    def save(self, path: Union[str, os.PathLike]) -> str:
        """Write the JSON spec (check first: refuses to save a bad spec)."""
        self.check().raise_if_bad()
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_json())
        return str(path)

    def check(self) -> CheckResult:
        """Schema + semantic validation; never raises for a bad spec."""
        return CheckResult.from_validation(
            validate_scene_schema(self._spec))

    def preview(self) -> dict:
        """Dry-run counts/bounds/plan (raises SpecError if invalid)."""
        self.check().raise_if_bad()
        return _cli.preview_spec(self._spec)

    def build(self):
        """Real (scene, camera) via the golden path (imports Ashen Core)."""
        self.check().raise_if_bad()
        from .golden import make_scene
        return make_scene(self.spec())

    def render(self, output: Optional[str] = None, *,
               width: Optional[int] = None, height: Optional[int] = None):
        """Render to PNG via the golden path; returns the output path."""
        self.check().raise_if_bad()
        from .golden import make_scene
        from .scene_easy import render_png
        spec = self.spec()
        return render_png(make_scene(spec), output or spec["output"],
                          width=width or spec["width"],
                          height=height or spec["height"])

    def __len__(self) -> int:
        return len(self._spec.get("items") or [])

    def __repr__(self) -> str:
        return (f"Scene(name={self._spec.get('name')!r}, "
                f"items={len(self)}, lighting={self._spec.get('lighting')!r})")


class EmberClient:
    """In-process ember/1 protocol client (ids auto-increment from 1).

    Same envelopes the Rust CLI / a future socket transport speak, so
    agent code written against this client ports unchanged.
    """

    def __init__(self):
        self._next_id = 1

    def request(self, method: str, **params) -> dict:
        msg = {"protocol": PROTOCOL, "id": self._next_id,
               "method": method, "params": params}
        self._next_id += 1
        return handle_request(msg)

    def check(self, spec) -> dict:
        return self.request("check", spec=_as_spec(spec))

    def preview(self, spec) -> dict:
        return self.request("preview", spec=_as_spec(spec))

    def presets(self, kind: str = "all") -> dict:
        return self.request("presets", kind=kind)

    def schema(self, name: str = "scene") -> dict:
        return self.request("schema", name=name)


def _as_spec(spec):
    return spec.spec() if isinstance(spec, Scene) else spec
