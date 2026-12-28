"""EmberEngine server: MCP + REST + WebSocket live updates (stdlib-first).

One process, three protocols over the same tool/scene/render core:

  MCP        JSON-RPC 2.0 over stdio (line-delimited) and HTTP POST /mcp
             initialize / ping / tools/list / tools/call /
             resources/list+read / prompts/list+get
  REST       /health, /api/v1/tools, /api/v1/catalog,
             POST /api/v1/{check,fix,preview,describe,help,render},
             CRUD /api/v1/scenes[/{id}], POST /api/v1/scenes/{id}/render,
             GET /api/v1/jobs[/{id}], GET /api/v1/events?since=N
  WebSocket  RFC 6455 upgrade at /ws (hand-rolled, no dependency):
             client -> {"type":"subscribe","topics":["scene","job"]}
                       {"type":"ping"}  {"type":"tool","name":..,"arguments":..}
             server -> {"type":"event","event":{seq,kind,...}} live push
                       {"type":"pong"}  {"type":"tool_result",...}

Tools wrap the real golden-path API (check/fix_spec/preview/describe/help)
and a real CPU render: spec -> pbr_raster Scene -> PNG bytes (stdlib zlib
encoder).  The GPU path (render_png/moderngl) is not required.  Shapes the
CPU raster has no primitive for (torus/cone/text/...) render as a box and
are named in the result's ``approximated_shapes`` -- never silently.

Wave34: the agent_runtime unified loop is mounted too.  Every
``AgentSession`` tool is exposed as ``ember_agent_<tool>`` (say,
inspect_scene, query_scene, plan_goal, visual_check, memory_recall,
check_spec, roadmap_audit, ...) plus ``ember_agent_run_goal`` (the full
plan->tools->inspect->render->measure->fix->remember->export loop),
``ember_agent_reset`` and ``ember_agent_export_state`` /
``ember_agent_import_state`` (wave38; state as JSON, export as base64,
still no client paths), over MCP, REST (``POST /api/v1/agent/<tool>``)
and WebSocket alike -- one stateful session per ``EmberCore``, created
lazily so importing this module stays light.  The session is in-memory
only, policy-gated (``EmberCore(agent_policy=...)``; render capped at
320x180 like every server render), and client-supplied filesystem
paths are stripped: ``ember_agent_render`` returns PNG bytes like
``ember_render`` instead of writing where the client says.

Safety defaults: binds 127.0.0.1, 1 MiB body cap, render cap 320x180,
no client-supplied filesystem paths anywhere, optional bearer token
(``token=`` / env EMBER_SERVER_TOKEN) checked on every route but /health.

Run:
    PYTHONPATH=contrib python -m ashen_easy.server            # HTTP+WS+MCP :8765
    PYTHONPATH=contrib python -m ashen_easy.server --stdio    # MCP stdio only
    PYTHONPATH=contrib python -m ashen_easy.server --port 9000 --token s3cret

Embed:
    from ashen_easy.server import EmberServer
    srv = EmberServer(port=0).start()   # ephemeral port, background thread
    print(srv.url); srv.stop()
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import sys
import threading
import time
import uuid
import zlib
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

try:  # package import (normal) / direct module import (tests)
    from .golden import check as _check, describe as _describe
    from .golden import fix_spec as _fix, help as _help, preview as _preview
    from .scene_easy import (COLORS, LIGHTING_PRESETS, MATERIAL_PRESETS,
                             SHAPES, VIEW_PRESETS, EasyError, resolve_color)
except ImportError:  # pragma: no cover
    from golden import check as _check, describe as _describe
    from golden import fix_spec as _fix, help as _help, preview as _preview
    from scene_easy import (COLORS, LIGHTING_PRESETS, MATERIAL_PRESETS,
                            SHAPES, VIEW_PRESETS, EasyError, resolve_color)

SERVER_NAME = "ember-engine"
SERVER_VERSION = "26.0.0"
MCP_PROTOCOLS = ("2025-03-26", "2024-11-05")
MAX_BODY = 1 << 20
MAX_RENDER_W, MAX_RENDER_H = 320, 180
MAX_EXPORT_BYTES = 8 * 1024 * 1024  # base64 transport cap (wave38)
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

__all__ = ["EmberServer", "EmberCore", "TOOLS", "AGENT_TOOL_NAMES",
           "all_tools", "call_tool", "mcp_handle",
           "render_spec_png", "main", "SERVER_NAME", "SERVER_VERSION"]


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str))


# --------------------------------------------------------------------------
# Real CPU render: golden spec (z-up) -> pbr_raster (y-up) -> PNG bytes
# --------------------------------------------------------------------------
def _png_bytes(rgb) -> bytes:
    """Encode an (H,W,3) uint8 array as PNG with stdlib zlib only."""
    h, w = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


_RENDER_LOCK = threading.Lock()
_ENV = None


def _shared_env(Environment):
    """One small (128-wide) procedural sky for all server renders.

    The default 512-wide env's GGX prefilter costs ~19s on a shared CPU;
    at preview sizes (<=320x180) 128-wide IBL is indistinguishable and
    ~16x cheaper, and caching it makes repeat renders sub-second.
    """
    global _ENV
    if _ENV is None:
        _ENV = Environment.procedural_sky(width=128)
    return _ENV


def render_spec_png(spec, width=160, height=90):
    """Render a golden spec on the CPU rasterizer. Returns (png, meta).

    Raises ValueError with the structured check() errors if spec invalid.
    """
    width = max(16, min(int(width), MAX_RENDER_W))
    height = max(16, min(int(height), MAX_RENDER_H))
    verdict = _check(spec)
    if not verdict["ok"]:
        raise ValueError(json.dumps({"errors": verdict["errors"]}))
    try:
        from .pbr_raster import Camera, Environment, PBRMaterial, Scene
        from .pbr_raster import box, cylinder, plane, render, sphere
    except ImportError:  # pragma: no cover
        from pbr_raster import (Camera, Environment, PBRMaterial, Scene, box,
                                cylinder, plane, render, sphere)
    spec_d = spec if isinstance(spec, dict) else {"items": list(spec)}
    items = spec_d.get("items") or spec_d.get("objects") or []
    scene = Scene()
    scene.env = _shared_env(Environment)  # IBL prefilter built once, reused
    scene.add(plane(30.0), PBRMaterial(color="#8a9a7b", roughness=0.95),
              position=(0, 0, 0))
    approximated = []
    for it in items:
        if not isinstance(it, dict):
            continue
        shape = str(it.get("shape", "box")).lower()
        at = list(it.get("at") or (0, 0, 0)) + [0, 0, 0]
        x, y, z = float(at[0]), float(at[1]), float(at[2])
        size = list(it.get("size") or ()) + [1, 1, 1]
        radius = float(it.get("radius") or 0.5)
        hgt = float(it.get("height") or size[2])
        try:
            color = resolve_color(it.get("color") or "white")
        except Exception:
            color = "#ffffff"
        if isinstance(color, (tuple, list)):  # resolve_color may give rgb
            color = "#%02x%02x%02x" % tuple(
                max(0, min(255, int(round(c * 255 if c <= 1 else c))))
                for c in list(color)[:3])
        mat_kw = {}
        preset = MATERIAL_PRESETS.get(str(it.get("material", "")).lower())
        if preset:
            mat_kw = {k: preset[k] for k in ("roughness", "metallic")
                      if k in preset}
        mat = PBRMaterial(color=str(color), **mat_kw)
        if shape in ("sphere", "ball"):
            mesh, cy = sphere(radius, segments=24, rings=16), z + radius
        elif shape == "cylinder":
            mesh, cy = cylinder(radius, hgt, segments=24), z + hgt / 2
        elif shape in ("box", "cube"):
            mesh = box((float(size[0]), float(size[2]), float(size[1])))
            cy = z + float(size[2]) / 2
        else:
            approximated.append(shape)
            mesh = box((float(size[0]), float(size[2]), float(size[1])))
            cy = z + float(size[2]) / 2
        scene.add(mesh, mat, position=(x, cy, y))
    cam = Camera(position=(4.5, 3.2, 6.5), look_at=(0, 0.7, 0), fov_deg=42)
    with _RENDER_LOCK:  # CPU raster + lazy IBL caches: serialise renders
        out = render(scene, cam, width=width, height=height, bloom=False,
                     ssao=False, ssr=False)
    img = out["image"] if isinstance(out, dict) else out
    png = _png_bytes(img)
    meta = {"width": width, "height": height, "bytes": len(png),
            "sha256": hashlib.sha256(png).hexdigest(),
            "items": len(items), "renderer": "pbr_raster-cpu",
            "approximated_shapes": sorted(set(approximated))}
    return png, meta


# --------------------------------------------------------------------------
# Core: scenes, jobs, events (shared by MCP / REST / WS)
# --------------------------------------------------------------------------
class EmberCore:
    def __init__(self, agent_policy=None):
        self._lock = threading.Lock()
        self._agent_policy = agent_policy  # AgentPolicy or None (server caps)
        self._agent_session = None         # lazy AgentSession (wave34)
        self._agent_lock = threading.RLock()
        self.scenes = {}          # id -> {id,name,spec,version,created,updated}
        self.jobs = {}            # id -> job dict (png kept as bytes)
        self.events = deque(maxlen=512)
        self._seq = 0
        self._subscribers = []    # fn(event) callbacks (WS clients)

    # -- events ------------------------------------------------------------
    def emit(self, kind, **data):
        with self._lock:
            self._seq += 1
            ev = {"seq": self._seq, "kind": kind, "time": time.time(), **data}
            self.events.append(ev)
            subs = list(self._subscribers)
        for fn in subs:
            try:
                fn(ev)
            except Exception:
                pass
        return ev

    def subscribe(self, fn):
        with self._lock:
            self._subscribers.append(fn)

    def unsubscribe(self, fn):
        with self._lock:
            if fn in self._subscribers:
                self._subscribers.remove(fn)

    def events_since(self, since=0):
        with self._lock:
            return [e for e in self.events if e["seq"] > int(since)]

    # -- scenes ------------------------------------------------------------
    def scene_create(self, spec, name=None):
        verdict = _check(spec)
        if not verdict["ok"]:
            raise ValueError(json.dumps({"errors": verdict["errors"]}))
        sid = uuid.uuid4().hex[:12]
        now = time.time()
        rec = {"id": sid, "name": name or f"scene-{sid[:6]}",
               "spec": _jsonable(spec), "version": 1,
               "items": verdict["items"], "created": now, "updated": now}
        with self._lock:
            self.scenes[sid] = rec
        self.emit("scene.created", scene_id=sid, name=rec["name"],
                  version=1, items=rec["items"])
        return rec

    def scene_get(self, sid):
        with self._lock:
            rec = self.scenes.get(sid)
        if rec is None:
            raise KeyError(f"no scene {sid!r}")
        return rec

    def scene_list(self):
        with self._lock:
            return [{k: r[k] for k in ("id", "name", "version", "items",
                                       "created", "updated")}
                    for r in self.scenes.values()]

    def scene_update(self, sid, spec=None, name=None):
        rec = self.scene_get(sid)
        if spec is not None:
            verdict = _check(spec)
            if not verdict["ok"]:
                raise ValueError(json.dumps({"errors": verdict["errors"]}))
            rec["spec"], rec["items"] = _jsonable(spec), verdict["items"]
        if name:
            rec["name"] = name
        rec["version"] += 1
        rec["updated"] = time.time()
        self.emit("scene.updated", scene_id=sid, version=rec["version"],
                  items=rec["items"])
        return rec

    def scene_delete(self, sid):
        with self._lock:
            rec = self.scenes.pop(sid, None)
        if rec is None:
            raise KeyError(f"no scene {sid!r}")
        self.emit("scene.deleted", scene_id=sid)
        return {"deleted": sid}

    # -- render jobs ---------------------------------------------------------
    def job_create(self, spec, width=160, height=90, scene_id=None):
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "scene_id": scene_id, "status": "queued",
               "progress": 0, "width": int(width), "height": int(height),
               "created": time.time(), "result": None, "error": None,
               "_png": None}
        with self._lock:
            self.jobs[jid] = job
        self.emit("job.queued", job_id=jid, scene_id=scene_id)
        threading.Thread(target=self._run_job, args=(job, spec),
                         daemon=True, name=f"ember-job-{jid}").start()
        return self.job_view(job)

    def _run_job(self, job, spec):
        def step(status, progress):
            job["status"], job["progress"] = status, progress
            self.emit("job.progress", job_id=job["id"], status=status,
                      progress=progress)
        try:
            step("validating", 10)
            verdict = _check(spec)
            if not verdict["ok"]:
                raise ValueError(json.dumps({"errors": verdict["errors"]}))
            step("rendering", 40)
            png, meta = render_spec_png(spec, job["width"], job["height"])
            job["_png"], job["result"] = png, meta
            step("done", 100)
            self.emit("job.done", job_id=job["id"], result=meta)
        except Exception as exc:  # real failure, reported not hidden
            job["status"], job["error"] = "error", str(exc)
            self.emit("job.error", job_id=job["id"], error=str(exc))

    @staticmethod
    def job_view(job, include_png=False):
        view = {k: job[k] for k in ("id", "scene_id", "status", "progress",
                                    "width", "height", "created", "result",
                                    "error")}
        if include_png and job.get("_png"):
            view["png_base64"] = base64.b64encode(job["_png"]).decode()
        return view

    def job_get(self, jid, include_png=False):
        with self._lock:
            job = self.jobs.get(jid)
        if job is None:
            raise KeyError(f"no job {jid!r}")
        return self.job_view(job, include_png)

    # -- agent_runtime unified loop (wave34) -------------------------------
    def agent_session(self):
        """The core's one stateful AgentSession, created on first use.

        In-memory memory only (no client-chosen file), render capped at
        the server cap; an embedder-supplied policy is honoured but its
        render cap is clamped to the server cap too.
        """
        with self._agent_lock:
            if self._agent_session is None:
                try:
                    from .agent_runtime import AgentPolicy, AgentSession
                except ImportError:  # pragma: no cover
                    from agent_runtime import AgentPolicy, AgentSession
                policy = self._agent_policy or AgentPolicy(
                    max_tool_calls=10000, max_render_width=MAX_RENDER_W,
                    max_render_height=MAX_RENDER_H)
                if (policy.max_render_width > MAX_RENDER_W
                        or policy.max_render_height > MAX_RENDER_H
                        or policy.max_export_bytes > MAX_EXPORT_BYTES):
                    from dataclasses import replace
                    policy = replace(
                        policy,
                        max_render_width=min(policy.max_render_width,
                                             MAX_RENDER_W),
                        max_render_height=min(policy.max_render_height,
                                              MAX_RENDER_H),
                        max_export_bytes=min(policy.max_export_bytes,
                                             MAX_EXPORT_BYTES))
                self._agent_session = AgentSession(policy=policy)
            return self._agent_session

    def agent_reset(self):
        with self._agent_lock:
            self._agent_session = None
        session = self.agent_session()
        self.emit("agent.reset", objects=0)
        return {"ok": True, "reset": True,
                "object_count": len(session.scene.items),
                "tools": sorted(AGENT_TOOL_NAMES)}


# --------------------------------------------------------------------------
# Tool registry (MCP tools/list + REST /tools share this)
# --------------------------------------------------------------------------
_SPEC = {"type": ["object", "array"],
         "description": "Golden spec: {lighting, items:[{shape,at,color}]} "
                        "or a bare item list"}
TOOLS = [
    {"name": "ember_check", "description": "Validate a scene spec; never "
     "raises, returns {ok,errors,warnings,items}.",
     "inputSchema": {"type": "object", "properties": {"spec": _SPEC},
                     "required": ["spec"]}},
    {"name": "ember_fix_spec", "description": "Auto-fix unambiguous spec "
     "typos (did-you-mean), returns {ok,spec,applied,errors}.",
     "inputSchema": {"type": "object", "properties": {"spec": _SPEC},
                     "required": ["spec"]}},
    {"name": "ember_preview", "description": "Dry-run summary: counts, "
     "bounds, render plan. Renders nothing.",
     "inputSchema": {"type": "object", "properties": {"spec": _SPEC},
                     "required": ["spec"]}},
    {"name": "ember_describe", "description": "Plain-dict summary of a spec.",
     "inputSchema": {"type": "object", "properties": {"spec": _SPEC},
                     "required": ["spec"]}},
    {"name": "ember_help", "description": "Cheat-sheet text; optional topic "
     "(video|json|errors|shapes|...).",
     "inputSchema": {"type": "object",
                     "properties": {"topic": {"type": "string"}}}},
    {"name": "ember_catalog", "description": "Shapes, colours, materials, "
     "lighting and camera presets available in specs.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "ember_scene_create", "description": "Validate + store a scene; "
     "returns its id. Pushes a scene.created WebSocket event.",
     "inputSchema": {"type": "object",
                     "properties": {"spec": _SPEC,
                                    "name": {"type": "string"}},
                     "required": ["spec"]}},
    {"name": "ember_scene_list", "description": "List stored scenes.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "ember_scene_get", "description": "Fetch one stored scene.",
     "inputSchema": {"type": "object",
                     "properties": {"scene_id": {"type": "string"}},
                     "required": ["scene_id"]}},
    {"name": "ember_scene_update", "description": "Replace a scene's spec "
     "(version bumps, scene.updated event pushed).",
     "inputSchema": {"type": "object",
                     "properties": {"scene_id": {"type": "string"},
                                    "spec": _SPEC,
                                    "name": {"type": "string"}},
                     "required": ["scene_id"]}},
    {"name": "ember_scene_delete", "description": "Delete a stored scene.",
     "inputSchema": {"type": "object",
                     "properties": {"scene_id": {"type": "string"}},
                     "required": ["scene_id"]}},
    {"name": "ember_render", "description": "Render a spec (or stored "
     "scene_id) to PNG on the CPU rasterizer; returns image content. "
     "Cap 320x180.",
     "inputSchema": {"type": "object",
                     "properties": {"spec": _SPEC,
                                    "scene_id": {"type": "string"},
                                    "width": {"type": "integer"},
                                    "height": {"type": "integer"}}}},
    {"name": "ember_render_job", "description": "Start an async render job; "
     "progress/done arrive as WebSocket events. Returns job id.",
     "inputSchema": {"type": "object",
                     "properties": {"spec": _SPEC,
                                    "scene_id": {"type": "string"},
                                    "width": {"type": "integer"},
                                    "height": {"type": "integer"}}}},
    {"name": "ember_job_status", "description": "Job status/result; "
     "include_png=true adds base64 PNG when done.",
     "inputSchema": {"type": "object",
                     "properties": {"job_id": {"type": "string"},
                                    "include_png": {"type": "boolean"}},
                     "required": ["job_id"]}},
]
_TOOL_NAMES = {t["name"] for t in TOOLS}

# Wave34 agent mount: names are static (no ai_* import at server import
# time); schemas are built from a real AgentSession on first use and
# cached.  tests/test_wave34_agent_runtime_server.py asserts this tuple
# still equals the live session tool list, so it cannot drift silently.
_AGENT_SESSION_TOOLS = (
    "add_object", "apply_op", "check_spec", "clear", "export_scene",
    "export_state", "import_state", "inspect_scene",
    "memory_recall", "move_object", "plan_goal", "query_scene",
    "recolor_object", "remember_fact", "remove_object", "render",
    "repair_spec", "roadmap_audit", "say", "scale_object",
    "set_camera", "set_lighting", "undo", "visual_check")
AGENT_TOOL_NAMES = tuple(
    [f"ember_agent_{n}" for n in _AGENT_SESSION_TOOLS]
    + ["ember_agent_run_goal", "ember_agent_reset"])
_AGENT_TOOL_SET = frozenset(AGENT_TOOL_NAMES)
_AGENT_TOOLS_CACHE = None


def _agent_tools():
    """MCP-shaped tool dicts for the mounted agent loop (built once)."""
    global _AGENT_TOOLS_CACHE
    if _AGENT_TOOLS_CACHE is None:
        core = EmberCore()
        session = core.agent_session()
        tools = []
        for t in session.mcp_tools():
            schema = json.loads(json.dumps(t["inputSchema"]))
            # No client-supplied filesystem paths on the server surface.
            schema.get("properties", {}).pop("path", None)
            desc = t["description"]
            if t["name"] == "render":
                desc = ("Render the agent scene; returns PNG image "
                        "content (cap 320x180), writes no client path")
            elif t["name"] == "say":
                desc += " Rolls back on failure."
            elif t["name"] == "export_scene":
                desc = ("Export the agent scene (glb/obj/stl/...); "
                        "returns base64 bytes + sha256, writes no "
                        "client path")
            tools.append({"name": f"ember_agent_{t['name']}",
                          "description": desc, "inputSchema": schema})
        tools.append({
            "name": "ember_agent_run_goal",
            "description": "Unified loop: plan -> gated tools -> inspect/"
                           "check -> render+measure -> auto-fix -> "
                           "export (export_format) -> remember; returns "
                           "the replayable record",
            "inputSchema": {"type": "object", "properties": {
                "goal": {"type": "string"},
                "target": {"type": "object"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "auto_fix": {"type": "boolean"},
                "export_format": {"type": "string"},
                "max_fix_iters": {"type": "integer"}},
                "required": ["goal"]}})
        tools.append({
            "name": "ember_agent_reset",
            "description": "Discard the agent session (scene, memory, "
                           "transcript, budget) and start a fresh one",
            "inputSchema": {"type": "object", "properties": {}}})
        _AGENT_TOOLS_CACHE = tools
    return _AGENT_TOOLS_CACHE


def all_tools():
    """Every mounted tool: golden tools + agent_runtime loop tools."""
    return TOOLS + _agent_tools()


def catalog():
    return {"shapes": list(SHAPES), "colors": sorted(COLORS),
            "materials": sorted(MATERIAL_PRESETS),
            "lighting": sorted(LIGHTING_PRESETS),
            "cameras": sorted(VIEW_PRESETS)}


def _call_agent_tool(core: EmberCore, name: str, args: dict):
    """Dispatch one ember_agent_* tool on the core's AgentSession.

    Structured agent errors come back as {ok: False, error: {...}}
    results (like ember_check on a bad spec), never as exceptions.
    Client filesystem paths are stripped before anything runs.
    """
    short = name[len("ember_agent_"):]
    args = {k: v for k, v in args.items()
            if k not in ("path", "render_path", "export_path",
                         "memory_path", "policy")}
    if short == "reset":
        return core.agent_reset(), None
    with core._agent_lock:
        session = core.agent_session()
        if short == "run_goal":
            goal = args.get("goal")
            if not isinstance(goal, str) or not goal.strip():
                return {"ok": False, "tool": name, "error": {
                    "code": "E_ARG", "message": "goal (string) required",
                    "fix": "pass {goal: 'sunset mein ek mandir banao'}"}}, None
            import tempfile
            export_tmp = None
            export_fmt = args.get("export_format")
            if export_fmt:
                fd, export_tmp = tempfile.mkstemp(
                    suffix=f".{str(export_fmt).lower().lstrip('.')}",
                    prefix="ember-agent-export-")
                os.close(fd)
            try:
                out = session.run_goal(
                    goal, target=args.get("target"),
                    export_path=export_tmp,
                    width=max(16, min(int(args.get("width", 320)),
                                      MAX_RENDER_W)),
                    height=max(16, min(int(args.get("height", 180)),
                                       MAX_RENDER_H)),
                    verify_render=True,
                    auto_fix=bool(args.get("auto_fix", False)),
                    max_fix_iters=max(1, min(
                        int(args.get("max_fix_iters", 4)), 8)))
                result = _jsonable(out)
                if export_tmp and result.get("export"):
                    with open(export_tmp, "rb") as fh:
                        data = fh.read()
                    result["export"] = {
                        **result["export"], "path": None,
                        "base64": base64.b64encode(data).decode()}
            finally:
                if export_tmp and os.path.exists(export_tmp):
                    os.unlink(export_tmp)
        elif short == "say":
            result = _jsonable(session.say(str(args.get("text", ""))))
        elif short == "render":
            if not session.policy.allow_render:
                denied = session.call_tool("visual_check", {})
                result, png = _jsonable(denied), None
                core.emit("agent.tool", tool=name, ok=False)
                return result, png
            import tempfile
            fd, tmp = tempfile.mkstemp(suffix=".png", prefix="ember-agent-")
            os.close(fd)
            try:
                out = session.call_tool("render", {
                    "path": tmp,
                    "width": max(16, min(int(args.get("width", 320)),
                                         MAX_RENDER_W)),
                    "height": max(16, min(int(args.get("height", 180)),
                                          MAX_RENDER_H))})
                if not out["ok"]:
                    result, png = _jsonable(out), None
                else:
                    with open(tmp, "rb") as fh:
                        png = fh.read()
                    meta = dict(out.get("result") or {})
                    meta.pop("path", None)
                    result = {"ok": True, "tool": name, **_jsonable(meta),
                              "bytes": len(png),
                              "sha256": hashlib.sha256(png).hexdigest(),
                              "objects": len(session.scene.items)}
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            core.emit("agent.tool", tool=name, ok=bool(result.get("ok")))
            return result, png
        elif short == "export_scene":
            import tempfile
            fmt = str(args.get("format", "glb")).lower().lstrip(".")
            fd, tmp = tempfile.mkstemp(suffix=f".{fmt}",
                                       prefix="ember-agent-export-")
            os.close(fd)
            try:
                out = session.call_tool(
                    "export_scene", {"path": tmp, "format": fmt})
                if not out["ok"]:
                    result = _jsonable(out)
                else:
                    with open(tmp, "rb") as fh:
                        data = fh.read()
                    result = {"ok": True, "tool": name,
                              **_jsonable(out["result"]), "path": None,
                              "base64": base64.b64encode(data).decode()}
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        elif short == "export_state":
            result = {"ok": True, "tool": name,
                      "state": _jsonable(session.save_state())}
        elif short == "import_state":
            try:
                from .agent_runtime import (AgentRuntimeError,
                                            AgentSession)
            except ImportError:  # pragma: no cover
                from agent_runtime import AgentRuntimeError, AgentSession
            try:
                loaded = AgentSession.load_state(args.get("state"))
            except AgentRuntimeError as err:
                result = {"ok": False, "tool": name,
                          "error": err.to_dict()}
            else:
                from dataclasses import replace
                loaded.policy = replace(
                    loaded.policy,
                    max_render_width=min(loaded.policy.max_render_width,
                                         MAX_RENDER_W),
                    max_render_height=min(
                        loaded.policy.max_render_height, MAX_RENDER_H),
                    max_export_bytes=min(
                        loaded.policy.max_export_bytes, MAX_EXPORT_BYTES))
                core._agent_session = loaded
                result = {"ok": True, "tool": name, "imported": True,
                          "object_count": len(loaded.scene.items),
                          "tool_calls": loaded.tool_calls,
                          "transcript_hash": loaded.transcript_hash}
        else:
            result = _jsonable(session.call_tool(short, args))
    core.emit("agent.tool", tool=name,
              ok=not (isinstance(result, dict)
                      and result.get("ok") is False),
              objects=len(core.agent_session().scene.items))
    return result, None


def call_tool(core: EmberCore, name: str, args: dict):
    """Execute one tool. Returns (result_dict, png_bytes_or_None)."""
    args = args or {}
    if name in _AGENT_TOOL_SET:
        return _call_agent_tool(core, name, args)
    if name not in _TOOL_NAMES:
        raise KeyError(
            f"unknown tool {name!r}; tools: "
            f"{sorted(_TOOL_NAMES | _AGENT_TOOL_SET)}")
    spec = args.get("spec")
    if name == "ember_check":
        return _jsonable(_check(spec)), None
    if name == "ember_fix_spec":
        return _jsonable(_fix(spec)), None
    if name == "ember_preview":
        return _jsonable(_preview(spec)), None
    if name == "ember_describe":
        return _jsonable(_describe(spec)), None
    if name == "ember_help":
        return {"help": _help(args.get("topic"))}, None
    if name == "ember_catalog":
        return catalog(), None
    if name == "ember_scene_create":
        return _jsonable(core.scene_create(spec, args.get("name"))), None
    if name == "ember_scene_list":
        return {"scenes": core.scene_list()}, None
    if name == "ember_scene_get":
        return _jsonable(core.scene_get(args["scene_id"])), None
    if name == "ember_scene_update":
        return _jsonable(core.scene_update(
            args["scene_id"], spec, args.get("name"))), None
    if name == "ember_scene_delete":
        return core.scene_delete(args["scene_id"]), None
    if name in ("ember_render", "ember_render_job"):
        if spec is None and args.get("scene_id"):
            spec = core.scene_get(args["scene_id"])["spec"]
        if spec is None:
            raise ValueError("ember_render needs spec or scene_id")
        w, h = args.get("width", 160), args.get("height", 90)
        if name == "ember_render_job":
            return core.job_create(spec, w, h, args.get("scene_id")), None
        png, meta = render_spec_png(spec, w, h)
        core.emit("render.done", result=meta)
        return meta, png
    if name == "ember_job_status":
        return core.job_get(args["job_id"],
                            bool(args.get("include_png"))), None
    raise KeyError(name)  # pragma: no cover


# --------------------------------------------------------------------------
# MCP (JSON-RPC 2.0)
# --------------------------------------------------------------------------
_RESOURCES = [
    {"uri": "ember://catalog", "name": "catalog", "mimeType":
     "application/json", "description": "Shapes/colours/materials/presets"},
    {"uri": "ember://scenes", "name": "scenes", "mimeType":
     "application/json", "description": "Stored scenes"},
    {"uri": "ember://help", "name": "help", "mimeType": "text/plain",
     "description": "Golden-path cheat sheet"},
]
_PROMPTS = [{"name": "make_scene", "description": "Prompt to author a "
             "golden spec for a described shot",
             "arguments": [{"name": "shot", "required": True,
                            "description": "What the shot shows"}]}]


def mcp_handle(core: EmberCore, msg):
    """One JSON-RPC message -> response dict, or None for notifications."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" \
            or "method" not in msg:
        return {"jsonrpc": "2.0", "id": (msg or {}).get("id"),
                "error": {"code": -32600, "message": "Invalid Request"}}
    method, mid, params = msg["method"], msg.get("id"), msg.get("params") or {}
    if mid is None:  # notification (e.g. notifications/initialized)
        return None

    def ok(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def err(code, message):
        return {"jsonrpc": "2.0", "id": mid,
                "error": {"code": code, "message": message}}

    try:
        if method == "initialize":
            want = params.get("protocolVersion")
            proto = want if want in MCP_PROTOCOLS else MCP_PROTOCOLS[0]
            return ok({"protocolVersion": proto,
                       "capabilities": {"tools": {}, "resources": {},
                                        "prompts": {}},
                       "serverInfo": {"name": SERVER_NAME,
                                      "version": SERVER_VERSION}})
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": all_tools()})
        if method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            if name not in _TOOL_NAMES and name not in _AGENT_TOOL_SET:
                return err(-32602, f"unknown tool {name!r}")
            try:
                result, png = call_tool(core, name, args)
            except Exception as exc:
                return ok({"content": [{"type": "text", "text": str(exc)}],
                           "isError": True})
            content = [{"type": "text",
                        "text": json.dumps(result, default=str)}]
            if png:
                content.append({"type": "image", "mimeType": "image/png",
                                "data": base64.b64encode(png).decode()})
            return ok({"content": content,
                       "isError": bool(isinstance(result, dict)
                                       and result.get("ok") is False),
                       "structuredContent": _jsonable(result)})
        if method == "resources/list":
            return ok({"resources": _RESOURCES})
        if method == "resources/read":
            uri = params.get("uri")
            if uri == "ember://catalog":
                text, mime = json.dumps(catalog()), "application/json"
            elif uri == "ember://scenes":
                text = json.dumps({"scenes": core.scene_list()})
                mime = "application/json"
            elif uri == "ember://help":
                text, mime = _help(), "text/plain"
            else:
                return err(-32602, f"unknown resource {uri!r}")
            return ok({"contents": [{"uri": uri, "mimeType": mime,
                                     "text": text}]})
        if method == "prompts/list":
            return ok({"prompts": _PROMPTS})
        if method == "prompts/get":
            if params.get("name") != "make_scene":
                return err(-32602, f"unknown prompt {params.get('name')!r}")
            shot = (params.get("arguments") or {}).get("shot", "a hero shot")
            return ok({"description": "Author a golden spec",
                       "messages": [{"role": "user", "content": {
                           "type": "text", "text":
                           f"Build an EmberEngine golden spec for: {shot}\n"
                           f"Catalog: {json.dumps(catalog())}\n"
                           "Validate with ember_check, then ember_render."}}]})
        return err(-32601, f"Method not found: {method}")
    except Exception as exc:  # pragma: no cover - defensive
        return err(-32603, f"Internal error: {exc}")


def mcp_stdio(core=None, instream=None, outstream=None):
    """MCP over stdio: one JSON-RPC message per line."""
    core = core or EmberCore()
    instream = instream or sys.stdin
    outstream = outstream or sys.stdout
    for line in instream:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            outstream.write(json.dumps(resp) + "\n")
            outstream.flush()
            continue
        resp = mcp_handle(core, msg)
        if resp is not None:
            outstream.write(json.dumps(resp) + "\n")
            outstream.flush()
    return 0


# --------------------------------------------------------------------------
# WebSocket (RFC 6455, server side, stdlib only)
# --------------------------------------------------------------------------
def _ws_accept(key: str) -> str:
    return base64.b64encode(
        hashlib.sha1((key + _WS_GUID).encode()).digest()).decode()


def _ws_frame(payload: bytes, opcode=0x1) -> bytes:
    head = bytearray([0x80 | opcode])
    n = len(payload)
    if n < 126:
        head.append(n)
    elif n <= 0xFFFF:
        head.append(126)
        head += struct.pack(">H", n)
    else:
        head.append(127)
        head += struct.pack(">Q", n)
    return bytes(head) + payload


class _WSClient:
    """One upgraded connection: frame parser + topic-filtered event push."""

    def __init__(self, core, sock):
        self.core, self.sock = core, sock
        self.topics = None          # None = all topics
        self._send_lock = threading.Lock()
        self.alive = True

    def send_json(self, obj):
        self._send(_ws_frame(json.dumps(obj, default=str).encode()))

    def _send(self, frame):
        with self._send_lock:
            self.sock.sendall(frame)

    def on_event(self, ev):
        if not self.alive:
            return
        topic = ev["kind"].split(".")[0]
        if self.topics is not None and topic not in self.topics \
                and ev["kind"] not in self.topics:
            return
        try:
            self.send_json({"type": "event", "event": ev})
        except OSError:
            self.alive = False

    def run(self):
        self.core.subscribe(self.on_event)
        try:
            self.send_json({"type": "hello", "server": SERVER_NAME,
                            "version": SERVER_VERSION,
                            "topics": ["scene", "job", "render", "agent"]})
            buf, frag, frag_op = b"", b"", None
            while self.alive:
                chunk = self.sock.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while True:
                    parsed = self._parse(buf)
                    if parsed is None:
                        break
                    fin, opcode, payload, buf = parsed
                    if opcode == 0x8:                    # close
                        self._send(_ws_frame(payload[:2], 0x8))
                        self.alive = False
                        break
                    if opcode == 0x9:                    # ping -> pong
                        self._send(_ws_frame(payload, 0xA))
                        continue
                    if opcode == 0xA:                    # pong
                        continue
                    if opcode in (0x1, 0x2):             # text/binary
                        frag, frag_op = payload, opcode
                    elif opcode == 0x0:                  # continuation
                        frag += payload
                    if fin and frag_op is not None:
                        self._on_message(frag)
                        frag, frag_op = b"", None
        except OSError:
            pass
        finally:
            self.alive = False
            self.core.unsubscribe(self.on_event)
            try:
                self.sock.close()
            except OSError:
                pass

    @staticmethod
    def _parse(buf):
        """-> (fin, opcode, payload, rest) or None if incomplete."""
        if len(buf) < 2:
            return None
        fin, opcode = bool(buf[0] & 0x80), buf[0] & 0x0F
        masked, n = bool(buf[1] & 0x80), buf[1] & 0x7F
        pos = 2
        if n == 126:
            if len(buf) < pos + 2:
                return None
            n = struct.unpack(">H", buf[pos:pos + 2])[0]
            pos += 2
        elif n == 127:
            if len(buf) < pos + 8:
                return None
            n = struct.unpack(">Q", buf[pos:pos + 8])[0]
            pos += 8
        if n > MAX_BODY:
            raise OSError("websocket frame too large")
        mask = b""
        if masked:
            if len(buf) < pos + 4:
                return None
            mask, pos = buf[pos:pos + 4], pos + 4
        if len(buf) < pos + n:
            return None
        payload = bytearray(buf[pos:pos + n])
        if masked:
            for i in range(n):
                payload[i] ^= mask[i % 4]
        return fin, opcode, bytes(payload), buf[pos + n:]

    def _on_message(self, payload):
        try:
            msg = json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self.send_json({"type": "error", "error": "expected JSON text"})
            return
        kind = msg.get("type")
        if kind == "subscribe":
            topics = msg.get("topics")
            self.topics = set(topics) if topics else None
            self.send_json({"type": "subscribed",
                            "topics": sorted(self.topics)
                            if self.topics else "all"})
        elif kind == "ping":
            self.send_json({"type": "pong", "time": time.time()})
        elif kind == "tool":
            try:
                result, png = call_tool(self.core, msg.get("name"),
                                        msg.get("arguments") or {})
                out = {"type": "tool_result", "name": msg.get("name"),
                       "result": _jsonable(result)}
                if png:
                    out["png_base64"] = base64.b64encode(png).decode()
            except Exception as exc:
                out = {"type": "tool_result", "name": msg.get("name"),
                       "error": str(exc)}
            self.send_json(out)
        else:
            self.send_json({"type": "error",
                            "error": f"unknown message type {kind!r}; "
                                     "use subscribe|ping|tool"})


# --------------------------------------------------------------------------
# HTTP: REST + MCP-over-HTTP + WS upgrade, one ThreadingHTTPServer
# --------------------------------------------------------------------------
def _make_handler(core, token):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"{SERVER_NAME}/{SERVER_VERSION}"

        def log_message(self, *a):  # quiet; events are the log
            pass

        # -- helpers ------------------------------------------------------
        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, default=str).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _auth_ok(self, path):
            if not token or path == "/health":
                return True
            return self.headers.get("Authorization") == f"Bearer {token}"

        def _body_json(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError(f"body {n} > {MAX_BODY} byte cap")
            raw = self.rfile.read(n) if n else b"{}"
            return json.loads(raw or b"{}")

        # -- routing --------------------------------------------------------
        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def do_PUT(self):
            self._route("PUT")

        def do_DELETE(self):
            self._route("DELETE")

        def _route(self, method):
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            query = parse_qs(parsed.query)
            try:
                if path == "/ws" and method == "GET":
                    return self._upgrade_ws()
                if not self._auth_ok(path):
                    return self._send(401, {"error": "missing/bad bearer "
                                                     "token"})
                body = self._body_json() if method in ("POST", "PUT") else {}
                code, out = self._dispatch(method, path, query, body)
                if isinstance(out, tuple):      # (png_bytes, meta)
                    png, meta = out
                    if query.get("format", [""])[0] == "png":
                        return self._send(200, png, "image/png")
                    meta = dict(meta, png_base64=base64.b64encode(
                        png).decode())
                    return self._send(code, meta)
                return self._send(code, out)
            except KeyError as exc:
                return self._send(404, {"error": str(exc).strip("'")})
            except (ValueError, EasyError) as exc:
                return self._send(422, {"error": str(exc)})
            except json.JSONDecodeError as exc:
                return self._send(400, {"error": f"bad JSON: {exc}"})
            except BrokenPipeError:
                pass
            except Exception as exc:  # pragma: no cover
                return self._send(500, {"error": f"{type(exc).__name__}: "
                                                 f"{exc}"})

        def _dispatch(self, method, path, query, body):
            parts = [p for p in path.split("/") if p]
            if path in ("/", "/health") and method == "GET":
                return 200, {"ok": True, "server": SERVER_NAME,
                             "version": SERVER_VERSION,
                             "scenes": len(core.scenes),
                             "jobs": len(core.jobs),
                             "tools": len(TOOLS) + len(AGENT_TOOL_NAMES),
                             "agent_tools": len(AGENT_TOOL_NAMES),
                             "endpoints": ["/mcp", "/ws", "/api/v1/tools",
                                           "/api/v1/catalog",
                                           "/api/v1/agent/<tool>",
                                           "/api/v1/scenes",
                                           "/api/v1/jobs", "/api/v1/events"]}
            if path == "/mcp":
                if method != "POST":
                    return 405, {"error": "POST JSON-RPC to /mcp"}
                resp = mcp_handle(core, body)
                return (202, {"ok": True}) if resp is None else (200, resp)
            if parts[:2] != ["api", "v1"]:
                return 404, {"error": f"no route {method} {path}"}
            rest = parts[2:]
            if rest == ["tools"] and method == "GET":
                return 200, {"tools": all_tools()}
            if rest == ["catalog"] and method == "GET":
                return 200, catalog()
            if rest == ["events"] and method == "GET":
                since = int(query.get("since", ["0"])[0])
                return 200, {"events": core.events_since(since)}
            if len(rest) == 2 and rest[0] == "agent" and method == "POST":
                result, png = call_tool(
                    core, f"ember_agent_{rest[1]}", body)
                return 200, ((png, result) if png else result)
            if len(rest) == 1 and method == "POST" and rest[0] in (
                    "check", "fix", "preview", "describe", "help",
                    "render"):
                name = {"fix": "ember_fix_spec"}.get(
                    rest[0], f"ember_{rest[0]}")
                result, png = call_tool(core, name, body)
                return 200, ((png, result) if png else result)
            if rest == ["scenes"]:
                if method == "GET":
                    return 200, {"scenes": core.scene_list()}
                if method == "POST":
                    return 201, _jsonable(core.scene_create(
                        body.get("spec"), body.get("name")))
            if len(rest) == 2 and rest[0] == "scenes":
                sid = rest[1]
                if method == "GET":
                    return 200, _jsonable(core.scene_get(sid))
                if method == "PUT":
                    return 200, _jsonable(core.scene_update(
                        sid, body.get("spec"), body.get("name")))
                if method == "DELETE":
                    return 200, core.scene_delete(sid)
            if len(rest) == 3 and rest[0] == "scenes" \
                    and rest[2] == "render" and method == "POST":
                rec = core.scene_get(rest[1])
                job = core.job_create(rec["spec"], body.get("width", 160),
                                      body.get("height", 90), rest[1])
                return 202, job
            if rest == ["jobs"] and method == "GET":
                return 200, {"jobs": [core.job_view(j)
                                      for j in core.jobs.values()]}
            if len(rest) == 2 and rest[0] == "jobs" and method == "GET":
                return 200, core.job_get(
                    rest[1], query.get("include_png", [""])[0] == "1")
            return 404, {"error": f"no route {method} {path}"}

        def _upgrade_ws(self):
            if not self._auth_ok("/ws"):
                return self._send(401, {"error": "missing/bad bearer token"})
            key = self.headers.get("Sec-WebSocket-Key")
            if (self.headers.get("Upgrade", "").lower() != "websocket"
                    or not key):
                return self._send(400, {"error": "expected WebSocket "
                                                 "upgrade with "
                                                 "Sec-WebSocket-Key"})
            self.send_response(101, "Switching Protocols")
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", _ws_accept(key))
            self.end_headers()
            self.close_connection = True
            _WSClient(core, self.connection).run()

    return Handler


class EmberServer:
    """HTTP (REST+MCP) + WebSocket server on one port, background thread."""

    def __init__(self, host="127.0.0.1", port=8765, token=None, core=None,
                 agent_policy=None):
        self.core = core or EmberCore(agent_policy=agent_policy)
        self.token = token if token is not None else os.environ.get(
            "EMBER_SERVER_TOKEN") or None
        self.httpd = ThreadingHTTPServer(
            (host, port), _make_handler(self.core, self.token))
        self.httpd.daemon_threads = True
        self.host, self.port = self.httpd.server_address[:2]
        self.url = f"http://{self.host}:{self.port}"
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self.httpd.serve_forever,
                                        daemon=True, name="ember-server")
        self._thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="ashen_easy.server",
                                 description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=None,
                    help="bearer token (or env EMBER_SERVER_TOKEN)")
    ap.add_argument("--stdio", action="store_true",
                    help="MCP over stdio only, no HTTP")
    args = ap.parse_args(argv)
    if args.stdio:
        return mcp_stdio()
    srv = EmberServer(args.host, args.port, args.token).start()
    print(f"{SERVER_NAME} {SERVER_VERSION} on {srv.url} "
          f"(REST /api/v1, MCP POST /mcp, WS /ws)", file=sys.stderr)
    try:
        srv._thread.join()
    except KeyboardInterrupt:
        srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
