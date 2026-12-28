"""Wave26 AI-native proof (worker1, extra -- separate from frozen 1038):
natural-language scene building (English/Hinglish, rule grammar -- NO LLM),
structured inspect/query, goal planning, tool registry, optional LLM hook,
wired end-to-end to a real build + small render.

Run: python3 proof_wave26_ai_native.py   (from contrib/ashen_easy)
Writes proof/wave26_ai_native.json + proof/wave26_ai_native.png
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ashen_easy.ai_language import (  # noqa: E402
    AIScene, FunctionHook, LLMBridge, VOCABULARY, default_tools,
    execute_plan, inspect_scene, plan_goal, query_scene)

t0 = time.time()
checks = []


def check(name, ok, detail):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name, "-", detail)


# 1. Hinglish + English commands build the scene, clause by clause.
scene = AIScene()
r1 = scene.say("shaam ki light mein ek bada sunehra gola banao, "
               "phir do neele khambe lagao")
check("hinglish_build", r1["ok"] and scene.lighting == "sunset"
      and r1["inspect"]["object_count"] == 3,
      f"ops={[o['op'] for o in r1['ops']]} counts={r1['inspect']['counts']}")
r2 = scene.say("gole ke upar ek lal dabba rakho; "
               "add 3 green cones in a row at the back")
info = inspect_scene(scene)
check("relative_and_row", r2["ok"] and info["object_count"] == 7
      and info["counts"]["by_shape"].get("cone") == 3,
      f"objects={info['object_count']} by_shape={info['counts']['by_shape']}")
json.dumps(info)
check("inspect_is_plain_json", info["bounds"]["size"][2] > 2.5,
      f"bounds_size={info['bounds']['size']} "
      f"volume_m3={info['total_volume_m3']}")

# 2. Structured query over the scene graph.
q = query_scene(scene, "shape=column color=blue")
check("query_scene", q["match_count"] == 2,
      f"'shape=column color=blue' -> {q['match_count']} matches")

# 3. Unknown language is reported, never guessed.
r3 = scene.say("xyzzy frobnicate the wombat")
check("unknown_honest", not r3["ok"]
      and r3["errors"][0]["code"] == "E_UNKNOWN"
      and inspect_scene(scene)["object_count"] == 7,
      r3["errors"][0]["fix"][:80])

# 4. Planning: goal -> steps -> executed through the tool registry.
plan = plan_goal("sunset mein ek mandir banao")
out = execute_plan(plan)
check("plan_temple_executed", out["ok"]
      and out["inspect"]["object_count"] == 7
      and out["scene"].lighting == "sunset",
      f"steps={[s['tool'] for s in plan['steps']]} "
      f"assumptions={plan['assumptions']}")

# 5. Tool registry: schemas + OpenAI/Anthropic export + validated call.
reg = default_tools(scene)
check("tool_registry", len(reg.names()) == 15
      and reg.to_openai_tools()[0]["type"] == "function"
      and "input_schema" in reg.to_anthropic_tools()[0],
      f"{len(reg.names())} tools: {reg.names()}")

# 6. LLM hook: absent = grammar (labelled); test-double = validated ops;
#    garbage from hook = labelled fallback. No model is bundled or called.
no_hook = LLMBridge(AIScene()).run("ek lal gola banao")
double = LLMBridge(AIScene(), hook=FunctionHook(
    lambda prompt: json.dumps([{"op": "add", "shape": "cone", "count": 1,
                                "item": {"color": "teal"}}]))
).run("model, do your thing")
garbage = LLMBridge(AIScene(), hook=FunctionHook(
    lambda prompt: "lovely scene coming right up!")).run("ek neela dabba banao")
check("llm_hook_honesty",
      no_hook["llm_used"] is False and double["llm_used"] is True
      and garbage["llm_used"] is False and bool(garbage["warnings"]),
      f"no_hook={no_hook['source']!r} double_llm={double['llm_used']} "
      f"garbage_fallback={garbage['warnings'][0][:60]!r}")

# 7. Real build + render of the language-built scene (small proof).
core_scene, camera = scene.build()
png = Path(__file__).parent / "proof" / "wave26_ai_native.png"
render = scene.render(str(png), width=320, height=180)
from PIL import Image  # noqa: E402
img = Image.open(png).convert("RGB")
colors = len(set(img.getdata()))
check("build_and_render", len(core_scene.objects) >= 8 and colors > 200,
      f"core_objects={len(core_scene.objects)} renderer={render['renderer']}"
      f" png={img.size} unique_colors={colors} bytes={png.stat().st_size}")

report = {
    "proof": "wave26_ai_native (worker1: NL build + inspect + planning "
             "+ tool registry + LLM hook)",
    "module": "ashen_easy/ai_language.py (ai_native.py = sibling "
              "memory/vision module, untouched)",
    "extra_not_frozen1038": True,
    "llm_claim": "NONE -- rule/grammar parser; LLMHook is an optional "
                 "caller-supplied socket, validated + labelled fallback",
    "vocabulary_sizes": {k: len(v) for k, v in VOCABULARY.items()
                         if isinstance(v, list)},
    "scene_inspect": info,
    "plan": plan,
    "render": render,
    "checks": checks,
    "all_ok": all(c["ok"] for c in checks),
    "seconds": round(time.time() - t0, 2),
}
out_path = Path(__file__).parent / "proof" / "wave26_ai_native.json"
out_path.write_text(json.dumps(report, indent=1))
print(f"\n{sum(c['ok'] for c in checks)}/{len(checks)} checks ok, "
      f"{report['seconds']}s -> proof/wave26_ai_native.json + .png")
sys.exit(0 if report["all_ok"] else 1)
