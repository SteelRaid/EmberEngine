"""ashen_easy.agent_runtime -- the closed AI-agent loop (wave33).

Roadmap audit finding: every AI-native piece already existed, but only as
isolated modules -- ``ai_language`` (NL grammar, structured inspect,
planning, tool registry), ``ai_native`` (agent memory, classical frame
measurement, self-correction), ``ai_director`` / ``ai_twin``, ``infra``
(scheduler / sandbox / deterministic mode / plugins events), ``server``
(MCP + REST + WebSocket, but only over the golden check/fix/render tools),
``plugins`` + ``api_stability`` (Phase 6) and ``reliability`` /
``recovery`` (Phase 5).  Nothing ran them as ONE loop, so an external
agent still had to hand-wire plan -> tools -> inspect -> render ->
measure -> fix -> remember, with no budget, no permission gate, no
rollback and no replayable record.  That wiring is this module; it adds
no new renderer, parser or model and reuses the modules above as-is.

    from ashen_easy.agent_runtime import AgentSession, AgentPolicy

    s = AgentSession(memory_path="project/.ember-memory.json",
                     policy=AgentPolicy(max_tool_calls=32))
    out = s.run_goal("sunset mein ek mandir banao",
                     target={"brightness": (0.15, 0.9), "min_objects": 1},
                     render_path="shot.png", auto_fix=True)
    out["ok"], out["inspect"]["object_count"], out["visual"]["verdict"]
    s.call_tool("query_scene", {"query": "shape=column"})   # structured
    s.mcp_tools()          # MCP tools/list shape (server-mountable)
    AgentSession.replay(out["record"])["matches"]           # deterministic

Guarantees (all exercised by tests/test_wave33_agent_runtime.py):

* Policy gate on EVERY tool invocation, including calls made directly
  through ``session.registry``: mutation / render / memory-write can be
  denied, a tool-call budget and an object cap are enforced, render size
  is capped.  Denials are structured ``{ok: False, error: {code, ...}}``
  results, never exceptions and never silent partial execution.
* A failed plan step (or a failed ``say``) rolls the scene back to the
  exact pre-run snapshot when ``rollback_on_failure`` is on (default).
* Hash-chained, timestamp-free transcript: each event hashes the
  previous hash + canonical JSON, so tampering is detectable
  (``verify_transcript``) and the same goal + initial spec + memory
  facts replay to the same final spec (``replay``).
* Visual verification is the real render + ``ai_native.analyze_frame``
  measurement; ``auto_fix=True`` runs the real ``auto_fix_loop`` and
  syncs its final spec (lighting/distance) back into the session scene.
* Memory is the real ``AgentMemory``: prior facts are recalled into the
  run record, the outcome is recorded as an episode + facts, and a new
  session on the same file sees them.
* Wave37 hardening: a partially-unparseable goal fails + rolls back
  (never ok with clauses silently skipped, and plan templates no
  longer swallow extra clauses); any failed mutating tool call is
  atomic; a render op nested in ``say``/``apply_op`` cannot bypass the
  render policy/size cap; ``run_goal`` auto-recovers deterministic
  spec typos (repair applied + re-checked, reported in ``recovered``)
  and render failures are structured ``E_RENDER``, not exceptions;
  ``verify_transcript`` checks the declared chain head (truncation
  detected); ``save_state``/``load_state`` persist spec+policy+memory+
  transcript with a ``state_hash`` that repeats identically across
  save -> load -> save.
* Wave38: ``export_scene`` tool (real formats.Model/save_model, policy
  ``allow_export`` + byte cap) and ``run_goal(export_path=...)`` close
  the prompt->plan->render->inspect->self-fix->export tail, on the
  server too (base64, no client path); ``roadmap_audit()`` now
  *exercises* every area with a cheap real probe (not hasattr-only)
  and reports ``exercised`` per row; run records carry memory lessons
  so replay reproduces lesson-based recovery; server exposes
  export/import of session state (no filesystem paths).

Honest limits: no LLM / vision model is bundled or called (grammar
parser + classical CV, exactly as in ai_language/ai_native).  Wave34:
``server.py`` mounts this loop (``ember_agent_*`` tools +
``ember_agent_run_goal``/``ember_agent_reset`` over MCP/REST/WS, one
in-memory policy-gated session per core, no client filesystem paths)
and ``ashen_easy/__init__`` exports it lazily; ``roadmap_audit()``
probes that mount with a real server tool call rather than trusting
the tool list.  The one remaining partial is visual understanding:
measured classical-CV metrics, no semantic/vision model, by design.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

try:  # package import (normal) / direct module import (proofs)
    from .ai_language import (AIError, AIScene, ToolRegistry, default_tools,
                              inspect_scene, parse_command, plan_goal,
                              query_scene)
    from .ai_native import (AgentMemory, analyze_frame, auto_fix_loop,
                            compare_to_target, repair_spec)
except ImportError:  # pragma: no cover
    from ai_language import (AIError, AIScene, ToolRegistry, default_tools,
                             inspect_scene, parse_command, plan_goal,
                             query_scene)
    from ai_native import (AgentMemory, analyze_frame, auto_fix_loop,
                           compare_to_target, repair_spec)

__all__ = ["AgentPolicy", "AgentSession", "AgentRuntimeError",
           "roadmap_audit", "verify_transcript", "MUTATING_TOOLS",
           "RENDER_TOOLS", "MEMORY_WRITE_TOOLS", "EXPORT_TOOLS",
           "SCHEMA"]

SCHEMA = "ember.agent_runtime/1"
MUTATING_TOOLS = frozenset({
    "add_object", "remove_object", "move_object", "scale_object",
    "recolor_object", "set_lighting", "set_camera", "apply_op", "clear",
    "undo", "say", "import_state"})
RENDER_TOOLS = frozenset({"render", "visual_check"})
MEMORY_WRITE_TOOLS = frozenset({"remember_fact"})
EXPORT_TOOLS = frozenset({"export_scene"})


class AgentRuntimeError(ValueError):
    def __init__(self, message, code="E_AGENT", fix=""):
        super().__init__(message)
        self.code, self.fix = code, fix

    def to_dict(self):
        return {"code": self.code, "message": str(self), "fix": self.fix}


@dataclass(frozen=True)
class AgentPolicy:
    """Permission + budget gate applied to every tool invocation."""
    allow_mutation: bool = True
    allow_render: bool = True
    allow_memory_write: bool = True
    allow_export: bool = True
    max_export_bytes: int = 32 * 1024 * 1024
    max_tool_calls: int = 64
    max_objects: int = 500
    max_render_width: int = 640
    max_render_height: int = 360

    def __post_init__(self):
        if self.max_tool_calls < 1 or self.max_objects < 1:
            raise AgentRuntimeError("budgets must be >= 1", "E_POLICY")
        if self.max_render_width < 16 or self.max_render_height < 16:
            raise AgentRuntimeError("render cap too small", "E_POLICY")
        if self.max_export_bytes < 1024:
            raise AgentRuntimeError("export cap too small", "E_POLICY")

    def to_dict(self):
        return {k: getattr(self, k) for k in (
            "allow_mutation", "allow_render", "allow_memory_write",
            "allow_export", "max_export_bytes", "max_tool_calls", "max_objects", "max_render_width",
            "max_render_height")}


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, default=str,
                      separators=(",", ":"))


def _hash(obj):
    return hashlib.sha256(_canonical(obj).encode()).hexdigest()


def _sanitize(obj):
    """Transcript-safe copy: filesystem paths -> basename (determinism
    across machines/temp dirs), tuples -> lists, rest JSON-plain."""
    if isinstance(obj, dict):
        return {k: (os.path.basename(str(v)) if k in ("path", "render_path")
                    and isinstance(v, (str, os.PathLike))
                    else _sanitize(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def verify_transcript(record):
    """Recompute the hash chain of an exported transcript / run record.

    Also checks the record's declared final hash (``hash`` /
    ``transcript_hash``) against the recomputed chain head, so a
    truncated transcript cannot pass, and rejects empty/malformed
    records instead of raising or vacuously passing."""
    if not isinstance(record, dict):
        return {"ok": False, "events": 0, "error": "record is not a dict"}
    events = record.get("events") or record.get("transcript") or []
    if not isinstance(events, list) or not events:
        return {"ok": False, "events": 0, "error": "no transcript events"}
    prev = "0" * 64
    for i, ev in enumerate(events):
        if not isinstance(ev, dict) or "kind" not in ev \
                or "payload" not in ev:
            return {"ok": False, "events": len(events),
                    "error": f"malformed event {i}"}
        if ev.get("seq") != i or ev.get("prev") != prev:
            return {"ok": False, "events": len(events),
                    "error": f"chain break at event {i}"}
        want = hashlib.sha256(
            (prev + _canonical({"kind": ev["kind"],
                                "payload": ev["payload"]})).encode()
        ).hexdigest()
        if want != ev.get("hash"):
            return {"ok": False, "events": len(events),
                    "error": f"hash mismatch at event {i} ({ev.get('kind')})"}
        prev = ev["hash"]
    declared = record.get("hash") or record.get("transcript_hash")
    if declared is not None and declared != prev:
        return {"ok": False, "events": len(events),
                "error": "declared hash does not match chain head "
                         "(truncated or tampered transcript)"}
    return {"ok": True, "events": len(events), "hash": prev}


def roadmap_audit():
    """Live audit of the GPT-roadmap areas against the real modules.

    Status is computed from importable symbols / the server's actual
    tool list, not asserted: present = wired end-to-end, partial =
    exists but not reachable through the unified loop/server, missing =
    no implementation found.
    """
    pkg = __package__ or "ashen_easy"

    def has(mod, *names):
        try:
            m = importlib.import_module(f".{mod}", pkg)
        except Exception:
            return False
        return all(hasattr(m, n) for n in names)

    def server_tools():
        try:
            srv = importlib.import_module(f".server", pkg)
            listed = srv.all_tools() if hasattr(srv, "all_tools") \
                else srv.TOOLS
            return {t["name"] for t in listed}
        except Exception:
            return set()

    def server_mount_probe():
        """Real call through the server dispatch, not just a name list."""
        try:
            srv = importlib.import_module(f".server", pkg)
            core = srv.EmberCore()
            listed = {t["name"] for t in srv.all_tools()}
            need = {"ember_agent_say", "ember_agent_inspect_scene",
                    "ember_agent_run_goal", "ember_agent_visual_check",
                    "ember_agent_memory_recall"}
            if not need <= listed:
                return False
            said, _ = srv.call_tool(
                core, "ember_agent_say", {"text": "add a gold sphere"})
            seen, _ = srv.call_tool(core, "ember_agent_inspect_scene", {})
            return bool(said.get("ok")
                        and seen.get("result", {}).get("object_count") == 1)
        except Exception:
            return False

    tools = server_tools()
    ai_on_server = {t for t in tools if t.startswith("ember_agent_")}
    mount_ok = server_mount_probe()

    # Wave38: exercised, not hasattr-only.  Each probe is a cheap real
    # call (no render); a failing probe demotes the row to partial.
    def probe(fn):
        try:
            return bool(fn())
        except Exception:
            return False

    def mod(name):
        return importlib.import_module(f".{name}", pkg)

    def p_inspect():
        sc = AIScene()
        sc.say("add two teal cones")
        return (inspect_scene(sc)["object_count"] == 2
                and query_scene(sc, "shape=cone")["match_count"] == 2)

    def p_memory():
        m = AgentMemory(None)
        m.remember_fact("k", "v")
        m.record_lesson("dark frame", "sunset")
        return m.recall_fact("k") == "v" and bool(m.lessons_for("dark"))

    def p_visual():
        frame = [[(200, 30, 30)] * 8 for _ in range(4)] + \
                [[(20, 20, 60)] * 8 for _ in range(4)]
        a = analyze_frame(frame)
        return a["object_count"] >= 1 and compare_to_target(
            a, {"colors_present": ["red"]})["ok"]

    def p_scheduler():
        infra = mod("infra")
        clock, out = infra.VirtualClock(), []
        sch = infra.Scheduler(clock=clock)
        sch.add("a", lambda: out.append("a"))
        sch.add("b", lambda: out.append("b"), depends_on=("a",))
        sch.run_due()
        return out == ["a", "b"]

    def p_plugin():
        infra, plugins = mod("infra"), mod("plugins")
        bus, seen = infra.PluginEventBus(), []
        bus.on("probe", lambda ev: seen.append(ev.get("v")))
        bus.emit("probe", v=7)
        return seen == [7] and plugins.PluginManager() is not None

    def p_deterministic():
        import random
        infra = mod("infra")
        with infra.DeterministicMode(7):
            a = [random.random() for _ in range(3)]
        with infra.DeterministicMode(7):
            b = [random.random() for _ in range(3)]
        return a == b

    def p_phase5():
        rec = mod("recovery")
        out = rec.run_with_recovery(
            lambda: 1 / 0, fallbacks=[("fb", lambda: 42)])
        return out.ok and out.value == 42 and out.used_fallback == "fb"

    def p_phase6():
        api = mod("api_stability")
        diff = api.diff_snapshots(api.snapshot(), api.snapshot())
        return diff["ok_for_minor"] and not diff["breaking"]

    def p_unified():
        s = AgentSession()
        said = s.say("add a gold sphere")
        exp = s.call_tool("export_scene", {"format": "glb"})
        return (said["ok"] and exp["ok"]
                and exp["result"]["bytes"] > 100
                and exp["result"]["faces"] > 0)

    probes = {
        "natural_language": lambda: parse_command(
            "add three purple cubes")[0]["count"] == 3,
        "structured_inspect": p_inspect,
        "planning": lambda: len(plan_goal(
            "add two red cubes; sunset lighting")["steps"]) >= 2,
        "tool_calling": lambda: bool(
            default_tools(AIScene()).to_openai_tools()),
        "agent_memory": p_memory,
        "visual_understanding": p_visual,
        "self_correction": lambda: repair_spec(
            {"lighting": "sunsett", "camera": "hero", "items": []})["ok"],
        "director_world_film": lambda: bool(
            mod("ai_director").world_from_prompt("small temple", seed=1)),
        "simulation_twin": lambda: bool(
            mod("ai_twin").simulate("drop a sphere", seconds=0.5,
                                    fps=12)["frames"]),
        "mcp_rest_websocket": lambda: mount_ok,
        "scheduler_jobs": p_scheduler,
        "plugin": p_plugin,
        "sandbox": lambda: mod("infra").Sandbox(
            timeout=5).run("result = 6 * 7")["result"] == 42,
        "deterministic": p_deterministic,
        "phase5_production": p_phase5,
        "phase6_production": p_phase6,
        "unified_agent_loop": p_unified,
    }
    exercised = {area: probe(fn) for area, fn in probes.items()}
    rows = [
        ("natural_language", "ai_language.parse_command/AIScene.say",
         has("ai_language", "parse_command", "AIScene"), ""),
        ("structured_inspect", "ai_language.inspect_scene/query_scene",
         has("ai_language", "inspect_scene", "query_scene"), ""),
        ("planning", "ai_language.plan_goal/execute_plan",
         has("ai_language", "plan_goal", "execute_plan"), ""),
        ("tool_calling", "ai_language.ToolRegistry (OpenAI/Anthropic export)",
         has("ai_language", "ToolRegistry"), ""),
        ("agent_memory", "ai_native.AgentMemory (episodes/facts/lessons)",
         has("ai_native", "AgentMemory"), ""),
        ("visual_understanding",
         "ai_native.analyze_frame (classical CV, no vision model)",
         has("ai_native", "analyze_frame", "compare_to_target"),
         "semantic recognition absent by design; measured metrics only"),
        ("self_correction", "ai_native.diagnose/repair_spec/auto_fix_loop",
         has("ai_native", "diagnose", "repair_spec", "auto_fix_loop"), ""),
        ("director_world_film", "ai_director.make_film/world_from_prompt",
         has("ai_director", "make_film", "world_from_prompt"), ""),
        ("simulation_twin", "ai_twin.simulate/DigitalTwin",
         has("ai_twin", "simulate", "DigitalTwin"), ""),
        ("mcp_rest_websocket",
         "server.EmberServer (MCP/REST/WS) + ember_agent_* mount of "
         "the unified loop (probe-called by this audit)",
         has("server", "EmberServer", "mcp_handle", "all_tools")
         and mount_ok,
         "" if mount_ok else
         "agent loop not reachable through server dispatch "
         f"(ai tools listed: {sorted(ai_on_server)})"),
        ("scheduler_jobs", "infra.Scheduler/JobQueue",
         has("infra", "Scheduler", "JobQueue"), ""),
        ("plugin", "plugins.PluginManager + infra.PluginEventBus",
         has("plugins", "PluginManager") and has("infra", "PluginEventBus"),
         ""),
        ("sandbox", "infra.Sandbox (subprocess+rlimits, not seccomp)",
         has("infra", "Sandbox"), ""),
        ("deterministic", "infra.DeterministicMode + project_state replay",
         has("infra", "DeterministicMode") and has("project_state", "Project"),
         ""),
        ("phase5_production",
         "reliability (regression/bench/fuzz) + recovery + disk_cache",
         has("reliability", "run_regression", "fuzz_report")
         and has("recovery", "run_with_recovery"), ""),
        ("phase6_production",
         "api_stability registry/deprecation + plugins + sdk/schema",
         has("api_stability", "snapshot", "diff_snapshots", "deprecated")
         and has("sdk", "Scene") and has("scene_schema", "SCENE_SCHEMA"), ""),
        ("unified_agent_loop",
         "agent_runtime.AgentSession (this module): plan->tools->inspect"
         "->render->measure->fix->remember->export_scene, "
         "policy/budget/rollback/replay",
         True, ""),
    ]
    out = []
    for area, evidence, present, gap in rows:
        ran = exercised.get(area, False)
        if present and not ran and not gap:
            gap = "symbols present but exercised probe failed"
        status = "present" if present and ran and not gap else (
            "partial" if present or ran else "missing")
        out.append({"area": area, "status": status, "exercised": ran,
                    "evidence": evidence, "gap": gap})
    return {"schema": SCHEMA, "areas": out,
            "counts": {s: sum(1 for r in out if r["status"] == s)
                       for s in ("present", "partial", "missing")},
            "server_tools": sorted(tools),
            "ai_tools_on_server": sorted(ai_on_server)}


class AgentSession:
    """One agent driving one scene, with memory, policy and transcript."""

    def __init__(self, scene=None, spec=None, memory=None, memory_path=None,
                 project="default", policy=None, seed=0):
        if scene is not None and spec is not None:
            raise AgentRuntimeError("pass scene or spec, not both", "E_ARG")
        self.scene = scene or (AIScene.from_spec(copy.deepcopy(spec))
                               if spec else AIScene())
        self._overrides = {k: copy.deepcopy(spec[k]) for k in ("distance",)
                           if spec and k in spec}
        self.policy = policy or AgentPolicy()
        self.seed = int(seed)
        self.memory = memory or AgentMemory(memory_path, project=project)
        self.tool_calls = 0
        self._events, self._prev = [], "0" * 64
        self.registry = default_tools(self.scene)
        self._register_runtime_tools()
        self._wrap_tools()
        self._record("session_start", {
            "seed": self.seed, "policy": self.policy.to_dict(),
            "initial_spec": self.spec(),
            "memory_facts": self.memory.facts()})

    # ------------------------------------------------------------ basics
    def spec(self):
        return {**self.scene.to_spec(), **copy.deepcopy(self._overrides)}

    def inspect(self):
        return inspect_scene(self.scene)

    def _snapshot(self):
        return (copy.deepcopy(self.scene.items), self.scene.lighting,
                self.scene.camera, self.scene._counter,
                copy.deepcopy(self._overrides))

    def _restore(self, snap):
        (self.scene.items, self.scene.lighting, self.scene.camera,
         self.scene._counter, self._overrides) = (
            copy.deepcopy(snap[0]), snap[1], snap[2], snap[3],
            copy.deepcopy(snap[4]))

    def _record(self, kind, payload):
        payload = _sanitize(payload)
        h = hashlib.sha256(
            (self._prev + _canonical({"kind": kind, "payload": payload})
             ).encode()).hexdigest()
        ev = {"seq": len(self._events), "kind": kind, "payload": payload,
              "prev": self._prev, "hash": h}
        self._events.append(ev)
        self._prev = h
        return ev

    @property
    def transcript_hash(self):
        return self._prev

    def export_transcript(self, path=None):
        record = {"schema": SCHEMA, "seed": self.seed,
                  "policy": self.policy.to_dict(), "events": self._events,
                  "hash": self._prev, "tool_calls": self.tool_calls}
        if path:
            Path(path).write_text(json.dumps(record, indent=1) + "\n")
        return copy.deepcopy(record)

    # ---------------------------------------------------- persistent state
    def save_state(self, path=None):
        """Full resumable session state as JSON: spec, policy, seed,
        tool-call count, hash-chained transcript and agent memory.
        ``state_hash`` covers the canonical core, so save -> load ->
        save repeats the identical hash (no timestamps are minted)."""
        core = {"schema": SCHEMA + "/state", "seed": self.seed,
                "policy": self.policy.to_dict(), "spec": self.spec(),
                "tool_calls": self.tool_calls,
                "events": copy.deepcopy(self._events),
                "transcript_hash": self._prev,
                "memory": copy.deepcopy(self.memory.data),
                "memory_project": self.memory.project}
        state = {**core, "state_hash": _hash(core)}
        if path:
            Path(path).write_text(json.dumps(state, indent=1) + "\n")
        return copy.deepcopy(state)

    @classmethod
    def load_state(cls, state, memory_path=None):
        """Rebuild a session from save_state() dict or JSON file path.
        Verifies state_hash + transcript chain; tamper/corruption is a
        structured AgentRuntimeError, never a half-loaded session."""
        if isinstance(state, (str, os.PathLike)):
            try:
                state = json.loads(Path(state).read_text())
            except (OSError, ValueError) as err:
                raise AgentRuntimeError(
                    f"state file unreadable/corrupt: {err}", "E_STATE",
                    "restore from backup or start a fresh AgentSession"
                ) from err
        if not isinstance(state, dict) or \
                state.get("schema") != SCHEMA + "/state":
            raise AgentRuntimeError("not an agent_runtime state",
                                    "E_STATE", "pass save_state() output")
        core = {k: v for k, v in state.items() if k != "state_hash"}
        if state.get("state_hash") != _hash(core):
            raise AgentRuntimeError("state_hash mismatch (tampered state)",
                                    "E_STATE", "restore from backup")
        chain = verify_transcript(
            {"events": state["events"],
             "transcript_hash": state["transcript_hash"]})
        if not chain["ok"]:
            raise AgentRuntimeError(
                f"transcript chain invalid: {chain['error']}", "E_STATE",
                "restore from backup")
        policy = AgentPolicy(**{k: v for k, v in state["policy"].items()
                                if k in AgentPolicy().to_dict()})
        memory = AgentMemory(memory_path,
                             project=state.get("memory_project", "default"))
        memory.data = copy.deepcopy(state["memory"])
        memory.project = state.get("memory_project", memory.project)
        if memory_path:
            memory.save()
        session = cls(spec=copy.deepcopy(state["spec"]), memory=memory,
                      policy=policy, seed=state.get("seed", 0))
        # Restore transcript/count verbatim (constructor's session_start
        # is replaced) so a re-save repeats the identical state_hash.
        session._events = copy.deepcopy(state["events"])
        session._prev = state["transcript_hash"]
        session.tool_calls = int(state["tool_calls"])
        return session

    # ------------------------------------------------------------- tools
    def _register_runtime_tools(self):
        reg, schema = self.registry, lambda p, r=(): {
            "type": "object", "properties": p, "required": list(r)}
        reg.register("check_spec", self._tool_check,
                     "Validate the current scene spec (golden check)",
                     schema({}))
        reg.register("repair_spec", self._tool_repair,
                     "Repair spec typos (memory lessons + fix_spec); "
                     "apply=true also syncs the repaired spec into the "
                     "scene (mutation-gated)",
                     schema({"apply": {"type": "boolean"}}))
        reg.register("memory_recall",
                     lambda query, limit=5: {
                         "hits": self.memory.recall(query, limit=limit),
                         "facts": self.memory.facts()},
                     "Recall agent memory (episodes/facts/lessons)",
                     schema({"query": {"type": "string"},
                             "limit": {"type": "integer"}}, ["query"]))
        reg.register("remember_fact", self._tool_remember,
                     "Store a project fact in agent memory",
                     schema({"key": {"type": "string"},
                             "value": {"type": "string"}}, ["key", "value"]))
        reg.register("visual_check", self._tool_visual,
                     "Render + measure the frame (analyze_frame) and score "
                     "it against an optional numeric target",
                     schema({"path": {"type": "string"},
                             "width": {"type": "integer"},
                             "height": {"type": "integer"},
                             "target": {"type": "object"}}))
        reg.register("roadmap_audit", roadmap_audit,
                     "Live present/partial/missing audit of the AI roadmap",
                     schema({}))
        reg.register("export_state",
                     lambda: {"ok": True, "state": self.save_state()},
                     "Export resumable session state as JSON "
                     "(spec+policy+memory+transcript, state_hash)",
                     schema({}))
        reg.register("import_state", self._tool_import_state,
                     "Replace this session from an export_state "
                     "payload; tampered state is a structured error "
                     "scene/memory unchanged",
                     schema({"state": {"type": "object"}}, ["state"]))
        reg.register("export_scene", self._tool_export,
                     "Export the built scene (incl. ground) via "
                     "formats.save_model: glb/gltf/obj/stl/ply/...; "
                     "path optional (bytes hashed, not returned); "
                     "policy-gated by allow_export/max_export_bytes",
                     schema({"path": {"type": "string"},
                             "format": {"type": "string"}}))

    def _tool_check(self):
        try:
            from .golden import check
        except ImportError:  # pragma: no cover
            from golden import check
        return check(self.spec())

    def _tool_repair(self, apply=False):
        mem = self.memory if self.policy.allow_memory_write else None
        report = repair_spec(self.spec(), memory=mem)
        if apply and report["ok"] and report["spec"]:
            self._sync_spec(report["spec"])
            report = {**report, "applied_to_scene": True,
                      "inspect": self.inspect()}
        return report

    def _sync_spec(self, spec):
        rebuilt = AIScene.from_spec(copy.deepcopy(spec))
        self.scene.items, self.scene.lighting = rebuilt.items, rebuilt.lighting
        self.scene.camera, self.scene._counter = (rebuilt.camera,
                                                  rebuilt._counter)
        if "distance" in spec:
            self._overrides["distance"] = spec["distance"]

    def _tool_import_state(self, state=None):
        try:
            loaded = AgentSession.load_state(state)
        except AgentRuntimeError as err:
            return {"ok": False, "tool": "import_state",
                    "error": err.to_dict()}
        # Adopt loaded state wholesale; registry rebuilt + re-gated.
        self.scene, self._overrides = loaded.scene, loaded._overrides
        self.policy, self.seed = loaded.policy, loaded.seed
        self.memory, self.tool_calls = loaded.memory, loaded.tool_calls
        self._events, self._prev = loaded._events, loaded._prev
        self.registry = default_tools(self.scene)
        self._register_runtime_tools()
        self._wrap_tools()
        return {"ok": True, "imported": True,
                "object_count": len(self.scene.items),
                "tool_calls": self.tool_calls,
                "transcript_hash": self._prev}

    def _tool_export(self, path=None, format="glb"):
        """Real export: build() meshes -> formats.Model -> save_model.

        Returns counts + sha256 of the exact bytes; never returns the
        bytes themselves (server layer re-reads via its own temp file
        when it must ship base64).  Empty scene / oversize / unknown
        format are structured errors and leave no file behind."""
        fmt = str(format or "glb").lower().lstrip(".")
        if path and "." in os.path.basename(str(path)):
            fmt = os.path.basename(str(path)).rsplit(".", 1)[1].lower()
        if not self.scene.items:
            return {"ok": False, "tool": "export_scene", "error": {
                "code": "E_EXPORT_EMPTY",
                "message": "scene has no objects to export",
                "fix": "say/add_object first"}}
        try:
            from . import formats
        except ImportError:  # pragma: no cover
            import formats
        scene, _camera = self.scene.build()
        vertices, normals, faces, face_materials = [], [], [], []
        materials, mat_index = [], {}
        for obj in scene.objects:
            pos = obj.mesh.positions
            nor = obj.mesh.normals
            offset = [float(v) for v in obj.position]
            base = len(vertices)
            vertices.extend(
                tuple(float(p[i]) + offset[i] for i in range(3))
                for p in pos)
            normals.extend(tuple(float(v) for v in n) for n in nor)
            color = str(getattr(obj.material, "color", "#cccccc"))
            key = (color, float(obj.material.roughness),
                   float(obj.material.metallic))
            if key not in mat_index:
                hexv = color.lstrip("#")
                rgb = ([int(hexv[i:i + 2], 16) / 255.0
                        for i in (0, 2, 4)] if len(hexv) == 6
                       else [0.8, 0.8, 0.8])
                mat_index[key] = len(materials)
                materials.append({
                    "name": f"mat-{len(materials)}-{color}",
                    "base_color": [*rgb, 1.0],
                    "roughness": key[1], "metallic": key[2]})
            for i in range(0, len(pos) - 2, 3):
                faces.append((base + i, base + i + 1, base + i + 2))
                face_materials.append(mat_index[key])
        model = formats.Model(
            vertices=vertices, faces=faces, normals=normals,
            name="ember-agent-scene", format=fmt, materials=materials,
            face_materials=face_materials)
        try:
            if path:
                formats.save_model(model, path)
                data = Path(path).read_bytes()
            else:
                data = formats.save_model_bytes(model, fmt)
        except Exception as err:
            if path and os.path.exists(path):
                os.unlink(path)
            return {"ok": False, "tool": "export_scene", "error": {
                "code": "E_EXPORT",
                "message": f"{type(err).__name__}: {err}",
                "fix": "use glb/gltf/obj/stl/ply"}}
        if len(data) > self.policy.max_export_bytes:
            if path and os.path.exists(path):
                os.unlink(path)
            return {"ok": False, "tool": "export_scene", "error": {
                "code": "E_EXPORT_CAP",
                "message": f"export {len(data)} bytes exceeds "
                           f"max_export_bytes="
                           f"{self.policy.max_export_bytes}",
                "fix": "raise AgentPolicy.max_export_bytes"}}
        return {"ok": True, "format": fmt,
                "path": os.path.basename(str(path)) if path else None,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "items": len(self.scene.items),
                "scene_objects": len(scene.objects),
                "vertices": len(vertices), "faces": len(faces),
                "materials": [m["name"] for m in materials]}

    def _tool_remember(self, key, value):
        self.memory.remember_fact(key, value, source="agent_runtime")
        return {"remembered": key, "facts": self.memory.facts()}

    def _tool_visual(self, path=None, width=320, height=180, target=None):
        return self._visual(path, width, height, target)

    def _wrap_tools(self):
        # Gate every registry entry so even direct registry.call() goes
        # through policy/budget/transcript -- no bypass surface.
        for name, entry in list(self.registry._tools.items()):
            original = entry["fn"]
            entry["fn"] = (lambda n, fn: lambda **kw: self._invoke(n, fn, kw)
                           )(name, original)

    def _deny(self, name, code, message, fix=""):
        err = {"code": code, "message": message, "fix": fix}
        self._record("tool_denied", {"tool": name, "error": err})
        return {"ok": False, "tool": name, "error": err}

    @staticmethod
    def _nested_render(name, kwargs):
        if name == "apply_op":
            op = kwargs.get("op") or {}
            return isinstance(op, dict) and op.get("op") == "render"
        if name == "say":
            try:
                return any(op.get("op") == "render"
                           for op in parse_command(kwargs.get("text", "")))
            except Exception:
                return False  # the say tool itself reports the parse error
        return False

    def _invoke(self, name, fn, kwargs):
        if self.tool_calls >= self.policy.max_tool_calls:
            return self._deny(name, "E_BUDGET",
                              f"tool-call budget {self.policy.max_tool_calls} "
                              "exhausted", "raise AgentPolicy.max_tool_calls")
        if name in MUTATING_TOOLS and not self.policy.allow_mutation:
            return self._deny(name, "E_POLICY", f"{name} mutates the scene",
                              "AgentPolicy(allow_mutation=True)")
        if name in RENDER_TOOLS and not self.policy.allow_render:
            return self._deny(name, "E_POLICY", f"{name} renders",
                              "AgentPolicy(allow_render=True)")
        if name in MEMORY_WRITE_TOOLS and not self.policy.allow_memory_write:
            return self._deny(name, "E_POLICY", f"{name} writes memory",
                              "AgentPolicy(allow_memory_write=True)")
        if name == "import_state" and not self.policy.allow_memory_write:
            return self._deny(name, "E_POLICY",
                              "import_state replaces agent memory",
                              "AgentPolicy(allow_memory_write=True)")
        if name in EXPORT_TOOLS and not self.policy.allow_export:
            return self._deny(name, "E_POLICY", f"{name} exports the scene",
                              "AgentPolicy(allow_export=True)")
        if name == "repair_spec" and kwargs.get("apply") \
                and not self.policy.allow_mutation:
            return self._deny(name, "E_POLICY",
                              "repair_spec apply=true mutates the scene",
                              "AgentPolicy(allow_mutation=True)")
        if self._nested_render(name, kwargs):
            # say/apply_op can carry a render op; it must not bypass the
            # render gate (or the size cap: nested renders are fixed
            # 480x270, so a tighter cap also denies).
            if not self.policy.allow_render:
                return self._deny(name, "E_POLICY",
                                  f"{name} contains a render op",
                                  "AgentPolicy(allow_render=True)")
            if (self.policy.max_render_width < 480
                    or self.policy.max_render_height < 270):
                return self._deny(
                    name, "E_POLICY",
                    "nested render is fixed 480x270, above the policy cap",
                    "use visual_check/render tool (size-capped) instead")
        if name in RENDER_TOOLS:
            kwargs = dict(kwargs)
            kwargs["width"] = min(int(kwargs.get("width", 320)),
                                  self.policy.max_render_width)
            kwargs["height"] = min(int(kwargs.get("height", 180)),
                                   self.policy.max_render_height)
        self.tool_calls += 1
        mutating = name in MUTATING_TOOLS or (
            name == "repair_spec" and kwargs.get("apply"))
        snap = self._snapshot() if mutating else None
        try:
            result = fn(**kwargs)
        except AIError as err:
            result = {"ok": False, "tool": name, "error": err.to_dict()}
        except Exception as err:  # tool failure is data, not a crash
            result = {"ok": False, "tool": name, "error": {
                "code": "E_TOOL_FAILED",
                "message": f"{type(err).__name__}: {err}", "fix": ""}}
        if (snap is not None and isinstance(result, dict)
                and result.get("ok") is False):
            # Atomicity: a failed mutating call (e.g. multi-clause say
            # whose last clause is unparseable) leaves no partial scene,
            # even when invoked via call_tool/registry directly.
            self._restore(snap)
        if (snap is not None and isinstance(result, dict)
                and result.get("ok") is not False
                and len(self.scene.items) > self.policy.max_objects):
            self._restore(snap)
            result = {"ok": False, "tool": name, "error": {
                "code": "E_OBJECT_CAP",
                "message": f"would exceed max_objects="
                           f"{self.policy.max_objects}; rolled back",
                "fix": "raise AgentPolicy.max_objects"}}
        self._record("tool_call", {
            "tool": name, "args": kwargs,
            "ok": not (isinstance(result, dict)
                       and result.get("ok") is False),
            "result_hash": _hash(_sanitize(result))[:16],
            "objects": len(self.scene.items)})
        return result

    def call_tool(self, name, args=None):
        """Structured tool call: {ok, result|error, tool_calls, hash}."""
        try:
            result = self.registry.call(name, dict(args or {}))
        except AIError as err:  # unknown tool / bad args (pre-invoke)
            self._record("tool_denied", {"tool": name,
                                         "error": err.to_dict()})
            return {"ok": False, "tool": name, "error": err.to_dict(),
                    "tool_calls": self.tool_calls,
                    "transcript_hash": self._prev}
        ok = not (isinstance(result, dict) and result.get("ok") is False)
        return {"ok": ok, "tool": name,
                ("result" if ok else "error"): (
                    result if ok else result.get("error", result)),
                "tool_calls": self.tool_calls,
                "transcript_hash": self._prev}

    def mcp_tools(self):
        """MCP tools/list payload for every session tool."""
        return [{"name": t["name"], "description": t["description"],
                 "inputSchema": t["parameters"]}
                for t in self.registry.list_tools()]

    def mcp_call(self, name, args=None):
        """MCP tools/call result payload (text content + isError)."""
        out = self.call_tool(name, args)
        return {"content": [{"type": "text",
                             "text": json.dumps(out, default=str)}],
                "isError": not out["ok"]}

    def to_openai_tools(self):
        return self.registry.to_openai_tools()

    def to_anthropic_tools(self):
        return self.registry.to_anthropic_tools()

    # ------------------------------------------------------------ visual
    def _visual(self, path, width, height, target):
        width = min(int(width), self.policy.max_render_width)
        height = min(int(height), self.policy.max_render_height)
        tmp = None
        if not path:
            fd, tmp = tempfile.mkstemp(suffix=".png", prefix="ember-agent-")
            os.close(fd)
            path = tmp
        try:
            render = self.scene.render(path, width=width, height=height)
            analysis = analyze_frame(path)
        finally:
            if tmp:
                os.unlink(tmp)
        verdict = compare_to_target(
            analysis, target or {"brightness": (0.15, 0.9),
                                 "min_objects": 1})
        return {"render": {**render, "path": os.path.basename(str(path))},
                "analysis": analysis, "verdict": verdict}

    def _auto_fix(self, target, width, height, max_iters):
        def render_fn(spec, _it):
            fd, tmp = tempfile.mkstemp(suffix=".png", prefix="ember-fix-")
            os.close(fd)
            try:
                AIScene.from_spec(copy.deepcopy(spec)).render(
                    tmp, width=width, height=height)
                return analyze_frame(tmp)  # frame dict, no path leaks
            finally:
                os.unlink(tmp)
        mem = self.memory if self.policy.allow_memory_write else None
        report = auto_fix_loop(self.spec(), render_fn, target=target,
                               max_iters=max_iters, memory=mem)
        final = report["final_spec"]
        self._sync_spec(final)
        return {"ok": report["ok"], "iterations": report["iterations"],
                "final_score": report["final_score"],
                "best_score": report["best_score"],
                "scores": [h.get("score") for h in report["history"]],
                "final_lighting": self.scene.lighting,
                "final_distance": self._overrides.get("distance")}

    # -------------------------------------------------------------- runs
    def say(self, text, rollback_on_failure=True):
        """One NL command through the gated ``say`` tool."""
        snap = self._snapshot()
        out = self.call_tool("say", {"text": text})
        result = out.get("result") or {}
        if not out["ok"] or result.get("errors"):
            if rollback_on_failure:
                self._restore(snap)
            return {"ok": False, "text": text, "result": result,
                    "error": out.get("error") or result.get("errors"),
                    "rolled_back": bool(rollback_on_failure),
                    "inspect": self.inspect()}
        return {"ok": True, "text": text, "result": result,
                "inspect": self.inspect()}

    def run_goal(self, goal, target=None, render_path=None, width=320,
                 height=180, verify_render=None, auto_fix=False,
                 max_fix_iters=4, rollback_on_failure=True,
                 export_path=None, export_format=None):
        """Plan -> execute tools -> inspect/check -> render/measure ->
        (auto-fix) -> export (optional) -> remember.  One structured,
        replayable result; replay re-exports and compares sha256."""
        initial_spec = self.spec()
        facts_before = self.memory.facts()
        lessons_before = copy.deepcopy(
            self.memory.data.get("lessons", []))
        snap = self._snapshot()
        self._record("run_goal", {"goal": goal, "target": target,
                                  "render": os.path.basename(render_path)
                                  if render_path else None,
                                  "auto_fix": bool(auto_fix)})
        recalled = self.memory.recall(goal, limit=5)
        errors, steps, plan, recovered = [], [], None, []
        try:
            plan = plan_goal(goal)
        except AIError as err:
            errors.append(err.to_dict())
        if plan and any("skipped unparseable" in a
                        for a in plan.get("assumptions", [])):
            # Part of the goal could not be executed: that is a failed
            # run (rolled back below), never ok=True with objects built.
            errors.append({"code": "E_PLAN_PARTIAL",
                           "message": "unparseable clause in goal: "
                           + "; ".join(a for a in plan["assumptions"]
                                       if "skipped unparseable" in a),
                           "fix": "rephrase using ai_language.VOCABULARY"})
            plan = None
        if plan:
            done = set()
            for step in plan["steps"]:
                if any(d not in done for d in step["depends_on"]):
                    errors.append({"code": "E_PLAN_DEP",
                                   "message": f"{step['id']} dependency "
                                              "not completed", "fix": ""})
                    break
                out = self.call_tool(step["tool"], step["args"])
                steps.append({"step": step["id"], "tool": step["tool"],
                              "why": step["why"], "ok": out["ok"]})
                if not out["ok"]:
                    errors.append(out["error"])
                    break
                done.add(step["id"])
        rolled_back = False
        if errors and rollback_on_failure:
            self._restore(snap)
            rolled_back = True
        check = None
        if not errors:
            try:
                check = self._tool_check()
            except Exception as err:  # bad spec types etc: data, not crash
                check = {"ok": False, "errors": [
                    {"code": "E_SPEC", "message": f"{type(err).__name__}: "
                     f"{err}"}]}
            if not check.get("ok"):
                # Automatic recovery: deterministic typo repair (memory
                # lessons + fix_spec) applied to the scene, then re-check.
                # Only when mutation is allowed; otherwise report as-is.
                repair = (self._tool_repair(apply=True)
                          if self.policy.allow_mutation else None)
                if repair and repair.get("ok") and repair.get("applied"):
                    recovered = repair["applied"]
                    self._record("spec_recovery", {"applied": recovered})
                    check = self._tool_check()
                if not check.get("ok"):
                    errors.append({"code": "E_SPEC",
                                   "message": str(check["errors"]),
                                   "fix": "repair_spec tool"})
        visual = None
        want_visual = (verify_render if verify_render is not None
                       else bool(render_path or target or auto_fix))
        if want_visual and not errors:
            if not self.policy.allow_render:
                errors.append({"code": "E_POLICY",
                               "message": "visual verification needs render",
                               "fix": "AgentPolicy(allow_render=True)"})
            elif self.tool_calls >= self.policy.max_tool_calls:
                errors.append({"code": "E_BUDGET",
                               "message": "tool-call budget exhausted "
                               "before visual verification",
                               "fix": "raise AgentPolicy.max_tool_calls"})
            else:
                self.tool_calls += 1  # visual verification is a tool call
                try:
                    visual = self._visual(render_path, width, height, target)
                except Exception as err:
                    errors.append({"code": "E_RENDER",
                                   "message": f"{type(err).__name__}: {err}",
                                   "fix": "check_spec / repair_spec, then "
                                          "retry"})
                    visual = None
            if visual is not None:
                self._record("visual_check", {
                    "brightness": visual["analysis"]["brightness"],
                    "objects": visual["analysis"]["object_count"],
                    "verdict": visual["verdict"]})
                if not visual["verdict"]["ok"] and auto_fix:
                    try:
                        fix = self._auto_fix(
                            target or {"brightness": (0.15, 0.9),
                                       "min_objects": 1},
                            width, height, max_fix_iters)
                        visual["auto_fix"] = fix
                        self._record("auto_fix", fix)
                        visual.update(self._visual(render_path, width,
                                                   height, target))
                    except Exception as err:
                        errors.append({"code": "E_RENDER",
                                       "message": f"auto_fix: "
                                       f"{type(err).__name__}: {err}",
                                       "fix": "check_spec / repair_spec"})
                if not visual["verdict"]["ok"] and not any(
                        e["code"] == "E_RENDER" for e in errors):
                    errors.append({"code": "E_VISUAL",
                                   "message": "frame misses target: "
                                   + _canonical(visual["verdict"]["checks"]),
                                   "fix": "auto_fix=True or adjust target"})
        export = None
        want_export = bool(export_path or export_format)
        if want_export and not errors:
            fmt = export_format or (
                os.path.basename(str(export_path)).rsplit(".", 1)[1]
                if export_path and "." in os.path.basename(
                    str(export_path)) else "glb")
            out = self.call_tool("export_scene",
                                 {"path": export_path, "format": fmt})
            if out["ok"]:
                export = out["result"]
                self._record("export_scene", export)
            else:
                errors.append(out.get("error") or {
                    "code": "E_EXPORT", "message": "export failed",
                    "fix": ""})
        ok = not errors
        if self.policy.allow_memory_write:
            self.memory.record_episode(
                "agent_run", f"goal {goal!r} ok={ok} "
                f"objects={len(self.scene.items)}",
                data={"goal": goal, "ok": ok,
                      "objects": len(self.scene.items)},
                tags=["agent_runtime"], outcome="ok" if ok else "failed")
            self.memory.remember_fact("last_goal", goal,
                                      source="agent_runtime")
            self.memory.remember_fact("last_object_count",
                                      len(self.scene.items),
                                      source="agent_runtime")
        self._record("run_result", {"goal": goal, "ok": ok,
                                    "objects": len(self.scene.items),
                                    "spec_hash": _hash(self.spec())[:16],
                                    "rolled_back": rolled_back})
        record = {"schema": SCHEMA, "goal": goal, "target": _sanitize(target),
                  "initial_spec": initial_spec,
                  "memory_facts_before": facts_before,
                  "memory_lessons_before": lessons_before,
                  "export_format": (export or {}).get("format"),
                  "export_sha256": (export or {}).get("sha256"),
                  "render_basename": os.path.basename(render_path)
                  if render_path else None,
                  "width": width, "height": height,
                  "verify_render": want_visual, "auto_fix": bool(auto_fix),
                  "max_fix_iters": max_fix_iters, "seed": self.seed,
                  "policy": self.policy.to_dict(),
                  "final_spec": self.spec(), "final_ok": ok,
                  "transcript": copy.deepcopy(self._events),
                  "transcript_hash": self._prev}
        return {"ok": ok, "goal": goal, "plan": plan, "steps": steps,
                "errors": errors, "rolled_back": rolled_back,
                "recovered": recovered,
                "recalled": recalled, "check": check,
                "inspect": self.inspect(), "spec": self.spec(),
                "visual": visual, "export": export,
                "tool_calls": self.tool_calls,
                "transcript_hash": self._prev,
                "memory": self.memory.stats(), "record": record}

    @classmethod
    def replay(cls, record):
        """Re-run a run_goal record from its initial spec + memory facts
        and verify the final spec / outcome match exactly."""
        chain = verify_transcript(record)
        memory = AgentMemory(None, project="replay")
        for k, v in (record.get("memory_facts_before") or {}).items():
            memory.remember_fact(k, v, source="replay")
        # Wave38: lessons too, so lesson-based spec recovery replays.
        if record.get("memory_lessons_before"):
            memory.data["lessons"] = copy.deepcopy(
                record["memory_lessons_before"])
        policy = AgentPolicy(**{k: v for k, v in
                                (record.get("policy") or {}).items()
                                if k in AgentPolicy().to_dict()})
        session = cls(spec=copy.deepcopy(record["initial_spec"]),
                      memory=memory, policy=policy,
                      seed=record.get("seed", 0))
        render_path = None
        export_path = None
        tmpdir = None
        if record.get("render_basename") or record.get("export_format"):
            tmpdir = tempfile.mkdtemp(prefix="ember-replay-")
        if record.get("render_basename"):
            render_path = os.path.join(tmpdir, record["render_basename"])
        if record.get("export_format"):
            export_path = os.path.join(
                tmpdir, f"replay.{record['export_format']}")
        try:
            out = session.run_goal(
                record["goal"], target=record.get("target"),
                render_path=render_path, width=record.get("width", 320),
                height=record.get("height", 180),
                verify_render=record.get("verify_render"),
                auto_fix=record.get("auto_fix", False),
                max_fix_iters=record.get("max_fix_iters", 4),
                export_path=export_path)
        finally:
            for f in (render_path, export_path):
                if f and os.path.exists(f):
                    os.unlink(f)
            if tmpdir:
                os.rmdir(tmpdir)
        export_matches = None
        if record.get("export_sha256"):
            export_matches = bool(
                out.get("export")
                and out["export"]["sha256"] == record["export_sha256"])
        matches = (out["ok"] == record["final_ok"]
                   and _canonical(out["spec"]) == _canonical(
                       record["final_spec"])
                   and export_matches is not False)
        return {"ok": bool(matches and chain["ok"]), "matches": matches,
                "chain": chain, "replayed_ok": out["ok"],
                "expected_ok": record["final_ok"],
                "export_matches": export_matches,
                "final_spec": out["spec"],
                "expected_spec": record["final_spec"],
                "objects": out["inspect"]["object_count"]}
