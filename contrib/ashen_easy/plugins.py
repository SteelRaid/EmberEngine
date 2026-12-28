"""Plugin system: discovery, lifecycle, hooks, extension registry.

A plugin is a directory with ``plugin.json``::

    {"name": "my-plugin", "version": "1.0.0", "api": ">=1.0.0,<2.0.0",
     "entry": "my_plugin:register", "description": "..."}

or a single ``.py`` file defining ``PLUGIN = {...same fields...}`` and
``register(api)``.  Installed packages can also expose the entry-point
group ``ashen_easy.plugins``.  ``register(api)`` receives a PluginAPI:
``api.register_hook(name, fn)``, ``api.register_extension(kind, name, obj)``
(kinds: shape, material, format, node, exporter, importer), ``api.log``.
Hooks are fired with ``emit(name, *args)``; a failing hook is reported in
the result list, never silently swallowed and never blocks other hooks.
Disable/unload removes exactly the hooks/extensions that plugin owns.
API-version mismatch refuses the load (no half-loaded plugin).
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field

from .api_stability import API_VERSION, parse_version, require_api

__all__ = [
    "PluginError", "PluginManifest", "PluginAPI", "PluginManager",
    "manager", "load_directory", "load_entry_points", "emit",
    "register_hook", "register_extension", "get_extension",
    "list_extensions", "list_plugins", "HOOKS", "EXTENSION_KINDS",
]

HOOKS = ("scene_created", "before_render", "after_render",
         "asset_loaded", "asset_saved", "plugin_loaded")
EXTENSION_KINDS = ("shape", "material", "format", "node",
                   "exporter", "importer")


class PluginError(RuntimeError):
    pass


@dataclass
class PluginManifest:
    name: str
    version: str = "0.1.0"
    api: str = ">=1.0.0,<2.0.0"
    entry: str = ""
    description: str = ""

    @classmethod
    def from_dict(cls, data, source=""):
        if not isinstance(data, dict) or not data.get("name"):
            raise PluginError(f"plugin manifest {source} needs a name")
        m = cls(name=str(data["name"]), version=str(data.get("version", "0.1.0")),
                api=str(data.get("api", ">=1.0.0,<2.0.0")),
                entry=str(data.get("entry", "")),
                description=str(data.get("description", "")))
        try:
            parse_version(m.version)
            require_api(m.api)
        except (ValueError, RuntimeError) as exc:
            raise PluginError(f"plugin {m.name!r} refused: {exc}") from exc
        return m


@dataclass
class _Loaded:
    manifest: PluginManifest
    module: object = None
    enabled: bool = True
    hooks: list = field(default_factory=list)        # (hook, fn)
    extensions: list = field(default_factory=list)   # (kind, name)
    log: list = field(default_factory=list)


class PluginAPI:
    """Facade handed to register(); everything it registers is owned by
    the plugin, so disable/unload can remove exactly its contributions."""

    def __init__(self, mgr, loaded):
        self._mgr, self._loaded = mgr, loaded
        self.api_version = API_VERSION
        self.plugin_name = loaded.manifest.name

    def register_hook(self, name, fn):
        if not callable(fn):
            raise PluginError(f"hook {name!r} is not callable")
        self._mgr._hooks.setdefault(name, []).append((self.plugin_name, fn))
        self._loaded.hooks.append((name, fn))
        return fn

    def register_extension(self, kind, name, obj, replace=False):
        if kind not in EXTENSION_KINDS:
            raise PluginError(f"unknown extension kind {kind!r}; "
                              f"use one of {EXTENSION_KINDS}")
        key = (kind, name)
        if key in self._mgr._extensions and not replace:
            raise PluginError(f"extension {kind}:{name} already registered "
                              f"by {self._mgr._extensions[key][0]!r}")
        self._mgr._extensions[key] = (self.plugin_name, obj)
        self._loaded.extensions.append(key)
        return obj

    def log(self, message):
        self._loaded.log.append(str(message))


class PluginManager:
    def __init__(self):
        self._plugins: dict[str, _Loaded] = {}
        self._hooks: dict[str, list] = {}
        self._extensions: dict[tuple, tuple] = {}

    # -- loading ---------------------------------------------------------
    def _activate(self, manifest, register_fn, module=None):
        if manifest.name in self._plugins:
            raise PluginError(f"plugin {manifest.name!r} already loaded")
        loaded = _Loaded(manifest=manifest, module=module)
        self._plugins[manifest.name] = loaded
        try:
            register_fn(PluginAPI(self, loaded))
        except Exception:
            self._strip(loaded)          # no half-loaded plugin
            del self._plugins[manifest.name]
            raise
        self.emit("plugin_loaded", manifest.name)
        return manifest.name

    def load_module(self, module, manifest_dict=None):
        data = manifest_dict or getattr(module, "PLUGIN", None) or \
            {"name": module.__name__.rsplit(".", 1)[-1]}
        manifest = PluginManifest.from_dict(data, module.__name__)
        register = getattr(module, "register", None)
        if not callable(register):
            raise PluginError(f"plugin {manifest.name!r} has no register(api)")
        return self._activate(manifest, register, module)

    def load_file(self, path):
        path = os.path.abspath(path)
        if os.path.isdir(path):
            manifest_path = os.path.join(path, "plugin.json")
            if not os.path.isfile(manifest_path):
                raise PluginError(f"{path}: no plugin.json")
            with open(manifest_path, encoding="utf-8") as fh:
                manifest = PluginManifest.from_dict(json.load(fh), manifest_path)
            mod_name, _, attr = manifest.entry.partition(":")
            if not mod_name:
                raise PluginError(f"plugin {manifest.name!r}: entry required")
            file = os.path.join(path, mod_name.replace(".", "/") + ".py")
            module = self._import_file(file, manifest.name)
            register = getattr(module, attr or "register", None)
            if not callable(register):
                raise PluginError(f"plugin {manifest.name!r}: "
                                  f"no {attr or 'register'} in {file}")
            return self._activate(manifest, register, module)
        module = self._import_file(path, os.path.splitext(os.path.basename(path))[0])
        return self.load_module(module)

    @staticmethod
    def _import_file(file, tag):
        if not os.path.isfile(file):
            raise PluginError(f"plugin file not found: {file}")
        name = f"ashen_easy_plugin_{tag.replace('-', '_')}"
        spec = importlib.util.spec_from_file_location(name, file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
        return module

    def load_directory(self, path):
        """Load every plugin dir / .py file in `path`. Returns
        {loaded: [...], errors: {name: message}} -- one bad plugin does
        not block the rest, but its failure is reported, not hidden."""
        loaded, errors = [], {}
        for entry in sorted(os.listdir(path)):
            full = os.path.join(path, entry)
            if entry.startswith((".", "_")):
                continue
            if not (os.path.isdir(full) or entry.endswith(".py")):
                continue
            try:
                loaded.append(self.load_file(full))
            except Exception as exc:  # noqa: BLE001 - reported to caller
                errors[entry] = f"{type(exc).__name__}: {exc}"
        return {"loaded": loaded, "errors": errors}

    def load_entry_points(self, group="ashen_easy.plugins"):
        from importlib.metadata import entry_points
        try:
            eps = entry_points(group=group)
        except TypeError:  # very old importlib.metadata
            eps = entry_points().get(group, [])
        loaded, errors = [], {}
        for ep in eps:
            try:
                loaded.append(self.load_module(ep.load()))
            except Exception as exc:  # noqa: BLE001
                errors[ep.name] = f"{type(exc).__name__}: {exc}"
        return {"loaded": loaded, "errors": errors}

    # -- lifecycle -------------------------------------------------------
    def _strip(self, loaded):
        for hook, fn in loaded.hooks:
            self._hooks[hook] = [(o, f) for o, f in self._hooks.get(hook, [])
                                 if f is not fn]
        for key in loaded.extensions:
            if self._extensions.get(key, (None,))[0] == loaded.manifest.name:
                del self._extensions[key]
        loaded.hooks, loaded.extensions = [], []

    def disable(self, name):
        loaded = self._get(name)
        unregister = getattr(loaded.module, "unregister", None)
        if callable(unregister):
            unregister()
        self._strip(loaded)
        loaded.enabled = False
        return name

    def unload(self, name):
        loaded = self._get(name)
        if loaded.enabled:
            self.disable(name)
        del self._plugins[name]
        return name

    def _get(self, name):
        if name not in self._plugins:
            raise PluginError(f"no plugin {name!r}; loaded: "
                              f"{sorted(self._plugins)}")
        return self._plugins[name]

    def list_plugins(self):
        return [{"name": p.manifest.name, "version": p.manifest.version,
                 "api": p.manifest.api, "enabled": p.enabled,
                 "hooks": sorted({h for h, _ in p.hooks}),
                 "extensions": [f"{k}:{n}" for k, n in p.extensions],
                 "log": list(p.log)}
                for p in sorted(self._plugins.values(),
                                key=lambda p: p.manifest.name)]

    # -- hooks & extensions ----------------------------------------------
    def register_hook(self, name, fn, owner="<host>"):
        self._hooks.setdefault(name, []).append((owner, fn))
        return fn

    def emit(self, name, *args, **kwargs):
        """Fire a hook; returns [{plugin, ok, result|error}] per listener."""
        results = []
        for owner, fn in list(self._hooks.get(name, [])):
            try:
                results.append({"plugin": owner, "ok": True,
                                "result": fn(*args, **kwargs)})
            except Exception as exc:  # noqa: BLE001 - isolated + reported
                results.append({"plugin": owner, "ok": False,
                                "error": f"{type(exc).__name__}: {exc}"})
        return results

    def register_extension(self, kind, name, obj, replace=False):
        api = PluginAPI(self, _Loaded(PluginManifest(name="<host>")))
        return api.register_extension(kind, name, obj, replace=replace)

    def get_extension(self, kind, name, default=None):
        hit = self._extensions.get((kind, name))
        return hit[1] if hit else default

    def list_extensions(self, kind=None):
        return sorted(f"{k}:{n}" for (k, n) in self._extensions
                      if kind is None or k == kind)

    def plugin_format_extensions(self):
        return sorted(n for (k, n) in self._extensions if k == "format")


manager = PluginManager()
load_directory = manager.load_directory
load_entry_points = manager.load_entry_points
emit = manager.emit
register_hook = manager.register_hook
register_extension = manager.register_extension
get_extension = manager.get_extension
list_extensions = manager.list_extensions
list_plugins = manager.list_plugins
