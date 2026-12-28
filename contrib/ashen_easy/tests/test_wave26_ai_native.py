"""Wave26 AI-native (worker1): NL scene building (EN/Hinglish), structured
inspect/query, goal planning, tool registry, optional LLM hook.
Module: ashen_easy.ai_language (ai_native.py is the sibling memory/vision
module). Extra count, separate from frozen 1038. No LLM is used here --
the hook tests use a labelled test-double function."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ashen_easy.ai_language import (  # noqa: E402
    AIError, AIScene, FunctionHook, LLMBridge, ToolRegistry, VOCABULARY,
    build_llm_prompt, default_tools, execute_command, execute_plan,
    inspect_scene, parse_command, parse_llm_ops, plan_goal, query_scene,
    validate_ops)



def approx(x, tol=1e-6):
    return _Approx(x, tol)


class _Approx:
    def __init__(self, x, tol):
        self.x, self.tol = x, tol
    def __eq__(self, other):
        return abs(other - self.x) <= self.tol * max(1, abs(self.x))
    __repr__ = lambda self: f"approx({self.x})"


class TestWave26AINative(unittest.TestCase):
    # NL parsing
    def test_english_add(self):
        ops = parse_command("add a big red sphere")
        assert ops[0]["op"] == "add" and ops[0]["shape"] == "sphere"
        assert ops[0]["item"]["color"] == "red"
        assert ops[0]["scale_factor"] == 1.6


    def test_hinglish_add_with_lighting(self):
        ops = parse_command("shaam ki light mein ek bada sunehra gola banao")
        assert ops[0] == {"op": "set_lighting", "lighting": "sunset",
                          "source": ops[0]["source"]}
        assert ops[1]["shape"] == "sphere" and ops[1]["item"]["color"] == "gold"
        assert ops[1]["item"]["material"] == "gold"


    def test_hinglish_count_and_color_plural(self):
        scene = AIScene()
        r = scene.say("do neele khambe lagao")
        assert r["ok"] and r["inspect"]["counts"]["by_shape"] == {"column": 2}
        assert r["inspect"]["counts"]["by_color"] == {"blue": 2}
        xs = [o["at"][0] for o in r["inspect"]["objects"]]
        assert xs[0] < 0 < xs[1]  # counted objects are spread, not stacked


    def test_multi_clause_and_aur(self):
        scene = AIScene()
        r = scene.say("ek lal gola banao aur ek neela dabba banao; "
                      "phir teen hare ped lagao")
        assert r["ok"], r["errors"]
        counts = r["inspect"]["counts"]["by_shape"]
        assert counts["sphere"] == 1 and counts["box"] == 1
        assert counts["cone"] == 3 and counts["cylinder"] == 3  # 3 trees


    def test_arrangements_row_grid_circle_stack(self):
        scene = AIScene()
        scene.say("add 3 red cubes in a row")
        scene.say("3x3 grid of spheres")
        scene.say("6 columns in a circle")
        scene.say("stack 3 boxes")
        counts = inspect_scene(scene)["counts"]["by_shape"]
        assert counts == {"cube": 3, "sphere": 9, "column": 6, "box": 3}


    def test_explicit_dims_and_position(self):
        ops = parse_command("add a cylinder radius 0.5 height 3 at 1, 2, 0")
        assert ops[0]["item"] == {"radius": 0.5, "height": 3.0}
        assert ops[0]["at"] == [1.0, 2.0, 0.0] and ops[0]["count"] == 1


    def test_relative_on_top_hindi_and_english(self):
        scene = AIScene()
        scene.say("ek bada gola banao")
        r = scene.say("gole ke upar ek lal dabba rakho")
        box = r["inspect"]["objects"][-1]
        assert box["shape"] == "box" and box["at"][2] == approx(1.92)
        r = scene.say("add a blue cone beside the sphere")
        cone = r["inspect"]["objects"][-1]
        assert cone["shape"] == "cone" and cone["at"][0] > 1.5


    def test_edit_verbs_move_recolor_scale_duplicate_remove(self):
        scene = AIScene()
        scene.say("ek lal gola banao")
        scene.say("gole ko 2 metre left khiskao")
        assert scene.items[0]["at"][0] == -2.0
        scene.say("gole ka rang badlo, neela karo")
        assert scene.items[0]["color"] == "blue"
        scene.say("gola bada karo")
        assert scene.items[0]["radius"] == approx(0.9)
        scene.say("ek aur gola")  # duplicate last sphere
        assert inspect_scene(scene)["object_count"] == 2
        scene.say("aakhri gola hatao")
        assert inspect_scene(scene)["object_count"] == 1


    def test_camera_and_lighting_only_commands(self):
        scene = AIScene()
        scene.say("camera upar se")
        assert scene.camera == "top"
        scene.say("subah ki light karo")
        assert scene.lighting == "morning"


    def test_undo_redo_clear(self):
        scene = AIScene()
        scene.say("ek gola banao")
        scene.say("undo")
        assert not scene.items
        scene.say("redo")
        assert len(scene.items) == 1
        scene.say("sab hatao")
        assert not scene.items


    def test_unknown_is_structured_not_guessed(self):
        scene = AIScene()
        r = scene.say("xyzzy plugh frobnicate")
        assert not r["ok"] and r["errors"][0]["code"] == "E_UNKNOWN"
        assert r["errors"][0]["fix"] and not scene.items
        assert r["source"] == "rule-grammar (no LLM)"


    def test_empty_command_raises(self):
        with self.assertRaises(AIError):
            parse_command("   ")


    def test_composites_tree_temple_building(self):
        scene = AIScene()
        scene.say("ek mandir banao")
        names = [o["name"] for o in inspect_scene(scene)["objects"]]
        assert len(names) == 7 and any("finial" in n for n in names)
        scene.say("ek imarat banao")
        assert inspect_scene(scene)["object_count"] == 9


    def test_named_object_and_selector(self):
        scene = AIScene()
        scene.say("add a sphere named hero")
        assert scene.items[0]["name"] == "hero"
        r = scene.apply([{"op": "recolor", "selector": {"name": "hero"},
                          "color": "red"}])
        assert r["ok"] and scene.items[0]["color"] == "red"


    def test_bad_selector_reported_others_still_run(self):
        scene = AIScene()
        r = scene.apply([{"op": "remove", "selector": {"shape": "vase"}},
                         {"op": "add", "shape": "sphere", "count": 1,
                          "item": {}}])
        assert not r["ok"] and len(r["errors"]) == 1
        assert inspect_scene(scene)["object_count"] == 1


    # ---------------------------------------------------------- inspect/query
    def test_inspect_json_roundtrip_and_bounds(self):
        scene, _ = execute_command("do lal gole banao aur ek khamba lagao")
        info = inspect_scene(scene)
        json.dumps(info)  # must be plain JSON
        assert info["schema"] == "ember.ai_language.inspect/1"
        assert info["object_count"] == 3
        assert info["bounds"]["size"][2] == approx(2.6)  # column height
        assert info["total_volume_m3"] > 0
        obj = info["objects"][0]
        assert obj["dims"]["height"] == approx(1.2)
        assert obj["bounds"]["max"][2] == approx(1.2)


    def test_query_string_and_dict(self):
        scene = AIScene()
        scene.say("teen lal gole banao; do neele dabbe lagao")
        q = query_scene(scene, "shape=sphere color=red")
        assert q["match_count"] == 3
        q = query_scene(scene, {"shape": "box", "min_height": 0.5})
        assert q["match_count"] == 2
        assert query_scene(scene, "color=purple")["match_count"] == 0


    def test_inspect_from_spec_dict(self):
        info = inspect_scene({"lighting": "sunset", "camera": "hero",
                              "items": [{"shape": "sphere", "color": "red",
                                         "at": [0, 0, 0]}]})
        assert info["lighting"] == "sunset" and info["object_count"] == 1


    # ---------------------------------------------------------- planning
    def test_plan_temple_steps_and_dependencies(self):
        plan = plan_goal("sunset mein ek mandir banao")
        tools = [s["tool"] for s in plan["steps"]]
        assert tools == ["add_object", "set_lighting", "set_camera",
                         "inspect_scene"]
        assert plan["steps"][1]["depends_on"] == ["step-1"]
        assert plan["assumptions"] and "no LLM" in plan["note"]


    def test_plan_execute_forest_and_product(self):
        # "poster" plan includes a render step; with moderngl present
        # that needs a display (GL context), no CPU fallback is taken.
        if (sys.platform.startswith("linux")
                and not os.environ.get("DISPLAY")
                and importlib.util.find_spec("moderngl") is not None):
            self.skipTest("no DISPLAY for moderngl poster render")
        out = execute_plan(plan_goal("paanch ped ka forest banao"))
        assert out["ok"] and out["inspect"]["object_count"] == 10  # 5 trees x2
        out = execute_plan(plan_goal("gold sphere product poster"))
        assert out["ok"] and out["scene"].lighting == "studio"
        assert out["scene"].camera == "close"


    def test_plan_generic_goal_decomposes(self):
        plan = plan_goal("ek lal gola banao aur do neele khambe lagao")
        assert plan["source"] == "rule-grammar decomposition"
        out = execute_plan(plan)
        assert out["ok"] and out["inspect"]["object_count"] == 3


    def test_plan_unplannable_goal_raises(self):
        with self.assertRaises(AIError):
            plan_goal("kuch ajeeb sa kar do please")


    # ---------------------------------------------------------- tool registry
    def test_default_tools_call_and_export_formats(self):
        scene = AIScene()
        reg = default_tools(scene)
        assert "add_object" in reg.names() and "say" in reg.names()
        out = reg.call("add_object", {"shape": "sphere", "count": 2,
                                      "item": {"color": "red"}})
        assert out["ok"] and inspect_scene(scene)["object_count"] == 2
        openai = reg.to_openai_tools()
        assert openai[0]["type"] == "function"
        assert openai[0]["function"]["parameters"]["type"] == "object"
        anthropic = reg.to_anthropic_tools()
        assert "input_schema" in anthropic[0]
        json.dumps(openai); json.dumps(anthropic)


    def test_tool_validation_errors(self):
        reg = default_tools(AIScene())
        with self.assertRaises(AIError):  # missing required
            reg.call("add_object", {})
        with self.assertRaises(AIError):  # enum
            reg.call("add_object", {"shape": "spaceship"})
        with self.assertRaises(AIError):  # type
            reg.call("add_object", {"shape": "sphere", "count": "three"})
        with self.assertRaises(AIError):  # unknown arg
            reg.call("inspect_scene", {"bogus": 1})
        with self.assertRaises(AIError):  # unknown tool
            reg.call("teleport", {})


    def test_custom_tool_registration(self):
        reg = ToolRegistry()

        @reg.tool("double", "double a number",
                  {"type": "object",
                   "properties": {"x": {"type": "number"}},
                   "required": ["x"]})
        def double(x):
            return x * 2
        assert reg.call("double", {"x": 21}) == 42
        with self.assertRaises(AIError):
            reg.register("double", double, "dup")


    # ---------------------------------------------------------- LLM hook (honest)
    def test_no_hook_means_grammar_labelled(self):
        bridge = LLMBridge()
        r = bridge.run("ek lal gola banao")
        assert r["llm_used"] is False and "no LLM" in r["source"]
        assert r["inspect"]["object_count"] == 1


    def test_hook_valid_json_ops_applied(self):
        # Test double, NOT a model: returns canned ops to prove the socket.
        hook = FunctionHook(lambda prompt: json.dumps(
            [{"op": "add", "shape": "cone", "count": 1,
              "item": {"color": "teal"}, "at": [1, 0, 0]}]))
        r = LLMBridge(hook=hook).run("anything the model understands")
        assert r["llm_used"] is True
        assert r["inspect"]["counts"]["by_shape"] == {"cone": 1}


    def test_hook_invalid_output_falls_back_labelled(self):
        hook = FunctionHook(lambda prompt: "sure! here is a lovely scene...")
        r = LLMBridge(hook=hook).run("ek neela dabba banao")
        assert r["llm_used"] is False and r["warnings"]
        assert r["inspect"]["counts"]["by_shape"] == {"box": 1}


    def test_parse_llm_ops_strict(self):
        assert parse_llm_ops('```json\n[{"op":"clear"}]\n```')[0]["op"] == "clear"
        with self.assertRaises(AIError):
            parse_llm_ops('[{"op":"explode"}]')
        with self.assertRaises(AIError):
            parse_llm_ops('[{"op":"add","shape":"spaceship"}]')
        with self.assertRaises(AIError):
            parse_llm_ops("not json")


    def test_llm_prompt_contains_schema_and_scene(self):
        scene = AIScene()
        scene.say("ek gola banao")
        prompt = build_llm_prompt("add a cube", scene)
        assert "JSON list of ops" in prompt and "sphere" in prompt
        assert "add a cube" in prompt


    def test_validate_ops_rejects_bad_lighting(self):
        with self.assertRaises(AIError):
            validate_ops([{"op": "set_lighting", "lighting": "disco"}])


    # ---------------------------------------------------------- end to end
    def test_build_real_scene_via_golden(self):
        scene = AIScene()
        scene.say("shaam mein ek sunehra gola banao phir do neele khambe lagao")
        core_scene, camera = scene.build()
        # ground + gold sphere + 2 columns (each column = several core
        # meshes: shaft/capital/base, so >= 4 core objects)
        assert len(core_scene.objects) >= 4
        colors = [o.material.color for o in core_scene.objects]
        assert "#efb049" in colors and "#2e5f8a" in colors
        assert camera.fov > 0


    def test_vocabulary_documented(self):
        assert "sphere" in VOCABULARY["shapes"]
        assert "gola" in VOCABULARY["shape_words_en_hi"]
        assert "no LLM" in VOCABULARY["note"]


if __name__ == "__main__":
    unittest.main()
