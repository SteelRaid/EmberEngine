"""Wave19 A01: modifier stack + advanced collections/linking tests.

    python -m unittest contrib.ashen_easy.tests.test_wave19_a01_modifiers_linking
"""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import MODIFIER_TYPES, EasyError, SceneGraph  # noqa: E402
from ashen_easy.mesh_ops import is_closed, mesh_volume  # noqa: E402


class ModifierStackTests(unittest.TestCase):
    def test_mirror_doubles_and_is_symmetric(self):
        g = SceneGraph()
        g.add_box("Pillar", size=(0.4, 0.4, 2), at=(1, 0, 0))
        g.add_modifier("Pillar", "mirror", axis="x")
        mesh = g.evaluated_mesh("Pillar")
        lo, hi = mesh.bounds()
        self.assertAlmostEqual(lo[0], -hi[0])
        self.assertEqual(len(mesh.faces), 12)
        self.assertEqual(len(g.get_mesh("Pillar").faces), 6)  # base intact

    def test_mirror_bisect_and_two_axes(self):
        g = SceneGraph()
        g.add_box("B", size=(2, 2, 1), at=(0.5, 0.5, 0))
        g.add_modifier("B", "mirror", axis=("x", "y"), bisect=True)
        lo, hi = g.evaluated_mesh("B").bounds()
        self.assertAlmostEqual(lo[0], -hi[0])
        self.assertAlmostEqual(lo[1], -hi[1])

    def test_mirror_object_reference_moves_plane(self):
        g = SceneGraph()
        g.add_empty("MirrorAt", at=(2, 0, 0))
        g.add_box("B", size=(0.4, 0.4, 1), at=(1, 0, 0))
        g.add_modifier("B", "mirror", axis="x", mirror_object="MirrorAt")
        lo, hi = g.evaluated_mesh("B").bounds()
        # local space: plane at x=1 (empty world 2 - object world 1)
        self.assertAlmostEqual(hi[0], 2.2, places=5)

    def test_array_count_offset_relative_and_object(self):
        g = SceneGraph()
        g.add_box("B", size=(1, 1, 1))
        g.add_modifier("B", "array", count=4, offset=(2, 0, 0))
        mesh = g.evaluated_mesh("B")
        self.assertEqual(len(mesh.faces), 24)
        self.assertAlmostEqual(mesh.bounds()[1][0], 6.5)
        g.set_modifier("B", "Array", relative_offset=(1, 0, 0),
                       offset=(0, 0, 0))
        self.assertAlmostEqual(g.evaluated_mesh("B").bounds()[1][0], 3.5)

        g2 = SceneGraph()
        # Blender radial array: geometry offset from origin, empty rotates
        g2.add_empty("Step", at=(0, 0, 0), rotate=(0, 0, 45))
        g2.add_box("P", size=(0.3, 0.3, 1))
        mesh = g2.get_mesh("P")
        mesh.vertices = [(v[0] + 2, v[1], v[2]) for v in mesh.vertices]
        g2.add_modifier("P", "array", count=8, object_offset="Step")
        self.assertEqual(len(g2.evaluated_mesh("P").faces), 48)
        lo, hi = g2.evaluated_mesh("P").bounds()
        self.assertAlmostEqual(lo[0], -hi[0], delta=0.45)

    def test_solidify_plane_becomes_closed_slab(self):
        g = SceneGraph()
        g.add_plane("P", size=(2, 2))
        g.add_modifier("P", "solidify", thickness=0.2)
        mesh = g.evaluated_mesh("P")
        self.assertTrue(is_closed(mesh))
        self.assertAlmostEqual(abs(mesh_volume(mesh)), 0.8, delta=0.05)
        self.assertAlmostEqual(mesh.bounds()[0][2], -0.2)

    def test_screw_profile(self):
        g = SceneGraph()
        g.add_plane("Profile", size=(0.5, 1), at=(0.75, 0, 0))
        g.add_modifier("Profile", "screw", steps=16, screw_offset=0.5)
        mesh = g.evaluated_mesh("Profile")
        self.assertEqual(len(mesh.faces), 16 * 4)
        self.assertAlmostEqual(mesh.bounds()[1][2], 0.5, delta=0.01)

    def test_wireframe_and_replace_off(self):
        g = SceneGraph()
        g.add_box("B")
        g.add_modifier("B", "wireframe", thickness=0.05)
        mesh = g.evaluated_mesh("B")
        self.assertEqual(len(mesh.faces), 12 * 6)  # 12 edges x 6 faces
        g.set_modifier("B", "Wireframe", replace=False)
        self.assertEqual(len(g.evaluated_mesh("B").faces), 72 + 6)

    def test_subdivision_render_levels_and_toggles(self):
        g = SceneGraph()
        g.add_box("B")
        mod = g.add_modifier("B", "subdivision", levels=1, render_levels=2)
        self.assertEqual(len(g.evaluated_mesh("B", for_render=False).faces),
                         24)
        self.assertEqual(len(g.evaluated_mesh("B").faces), 96)
        g.set_modifier("B", mod.name, show_render=False)
        self.assertEqual(len(g.evaluated_mesh("B").faces), 6)
        self.assertEqual(len(g.evaluated_mesh("B", for_render=False).faces),
                         24)

    def test_triangulate_weld_decimate_explode(self):
        g = SceneGraph()
        g.add_box("B")
        g.add_modifier("B", "triangulate")
        self.assertTrue(all(len(f) == 3
                            for f in g.evaluated_mesh("B").faces))
        g2 = SceneGraph()
        g2.add_box("B")
        g2.add_modifier("B", "weld")
        self.assertEqual(len(g2.evaluated_mesh("B").vertices), 8)
        g3 = SceneGraph()
        g3.add_sphere("S", segments=24, rings=16)
        before = len(g3.get_mesh("S").vertices)
        g3.add_modifier("S", "decimate", ratio=0.3)
        self.assertLess(len(g3.evaluated_mesh("S").vertices), before)
        g4 = SceneGraph()
        g4.add_box("B")
        g4.add_modifier("B", "explode", factor=0.5)
        self.assertEqual(len(g4.evaluated_mesh("B").vertices), 24)
        self.assertGreater(g4.evaluated_mesh("B").bounds()[1][0], 0.5)

    def test_deformers_move_real_vertices(self):
        cases = [
            ("cast", {"factor": 1.0}),
            ("simple_deform", {"mode": "twist", "angle": 180}),
            ("simple_deform", {"mode": "bend", "angle": 90}),
            ("simple_deform", {"mode": "taper", "factor": 1.0}),
            ("simple_deform", {"mode": "stretch", "factor": 1.0}),
            ("displace", {"strength": 0.3, "seed": 7}),
            ("lattice", {"resolution": (2, 2, 2),
                         "offsets": {"1,1,1": (0.5, 0, 0.5)}}),
            ("smooth", {"iterations": 3}),
        ]
        for kind, params in cases:
            g = SceneGraph()
            g.add_cylinder("C", radius=0.5, height=2, sides=16)
            base = list(g.get_mesh("C").vertices)
            g.add_modifier("C", kind, **params)
            moved = g.evaluated_mesh("C").vertices
            self.assertTrue(
                any(math.dist(a, b) > 1e-6 for a, b in zip(base, moved))
                or len(moved) != len(base), kind)

    def test_displace_is_deterministic(self):
        def build():
            g = SceneGraph()
            g.add_sphere("S")
            g.add_modifier("S", "displace", strength=0.2, seed=3)
            return g.evaluated_mesh("S").vertices
        self.assertEqual(build(), build())

    def test_vertex_group_masks_deformer(self):
        g = SceneGraph()
        obj = g.add_box("B", size=(1, 1, 2))
        mesh = g.get_mesh(obj.mesh)
        weights = [1.0 if v[2] > 1 else 0.0 for v in mesh.vertices]
        mesh.add_attribute("point", "weight", weights)
        g.add_modifier("B", "simple_deform", mode="taper", factor=2.0,
                       vertex_group="weight")
        out = g.evaluated_mesh("B")
        for before, after, w in zip(mesh.vertices, out.vertices, weights):
            if w == 0:
                self.assertEqual(before, after)

    def test_hook_and_shrinkwrap(self):
        g = SceneGraph()
        g.add_box("B")
        g.add_modifier("B", "hook", vertices=[0, 1], offset=(0, 0, 1))
        out = g.evaluated_mesh("B")
        self.assertAlmostEqual(out.vertices[0][2], 1.0)
        self.assertAlmostEqual(out.vertices[5][2], 1.0)  # untouched top
        g2 = SceneGraph()
        g2.add_sphere("Target", radius=1)
        g2.add_plane("P", size=(1, 1), at=(0, 0, 3))
        g2.add_modifier("P", "shrinkwrap", target="Target", offset=0.0)
        for v in g2.evaluated_mesh("P").vertices:
            world = (v[0], v[1], v[2] + 3)  # plane object sits at z=3
            self.assertAlmostEqual(math.dist(world, (0, 0, 1)), 1.0,
                                   delta=0.35)

    def test_boolean_modifier_hides_operand(self):
        g = SceneGraph()
        g.add_box("Block", size=(2, 2, 2))
        g.add_sphere("Cutter", radius=0.7, at=(0, 0, 0.5),
                     segments=16, rings=12)
        g.add_modifier("Block", "boolean", object="Cutter", resolution=16)
        mesh = g.evaluated_mesh("Block")
        self.assertLess(abs(mesh_volume(mesh)), 8.0)
        self.assertEqual([e.name for e in g.evaluate()], ["Block"])

    def test_stack_order_move_remove_apply(self):
        g = SceneGraph()
        g.add_box("B", size=(0.4, 0.4, 1), at=(1, 0, 0))
        g.add_modifier("B", "array", count=3, offset=(1, 0, 0))
        g.add_modifier("B", "mirror", axis="x")
        self.assertEqual(len(g.evaluated_mesh("B").faces), 36)
        g.move_modifier("B", "Mirror", 0)
        self.assertEqual([m.type for m in g.modifiers_of("B")],
                         ["mirror", "array"])
        g.remove_modifier("B", "Array")
        self.assertEqual(len(g.modifiers_of("B")), 1)
        g.apply_modifier("B")
        self.assertEqual(g.modifiers_of("B"), [])
        self.assertEqual(len(g.get_mesh("B").faces), 12)

    def test_apply_all_and_shared_mesh_guard(self):
        g = SceneGraph()
        g.add_box("A", at=(1, 0, 0))
        dup = g.duplicate("A", linked=True)
        g.add_modifier("A", "mirror", axis="x")
        with self.assertRaises(EasyError):
            g.apply_modifier("A")
        g.apply_all_modifiers("A", single_user=True)
        self.assertEqual(len(g.get_mesh(g.get("A").mesh).faces), 12)
        self.assertEqual(len(g.evaluated_mesh(dup.name).faces), 6)

    def test_bad_modifier_errors_are_easy(self):
        g = SceneGraph()
        g.add_box("B")
        for args in [("nope", {}), ("array", {"count": 0}),
                     ("array", {"bogus": 1}), ("mirror", {"axis": "w"})]:
            with self.assertRaises(EasyError, msg=str(args)):
                g.add_modifier("B", args[0], **args[1])
        self.assertEqual(len(MODIFIER_TYPES), 19)

    def test_save_load_round_trip_stack(self):
        g = SceneGraph()
        g.add_box("B", at=(1, 0, 0))
        g.add_modifier("B", "array", count=3, offset=(1, 0, 0))
        g.add_modifier("B", "mirror", axis=("x", "y"), show_render=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.scene.json")
            g.save(path)
            loaded = SceneGraph.load(path)
        self.assertEqual([m.type for m in loaded.modifiers_of("B")],
                         ["array", "mirror"])
        self.assertFalse(loaded.modifiers_of("B")[1].show_render)
        self.assertEqual(len(loaded.evaluated_mesh("B").faces), 18)


class LinkingTests(unittest.TestCase):
    def _library(self):
        lib = SceneGraph("Kit")
        lib.create_collection("LampKit")
        lib.add_cylinder("Post", radius=0.08, height=1.6,
                         collection="LampKit", color="charcoal")
        lib.add_sphere("Globe", radius=0.25, at=(0, 0, 1.6),
                       collection="LampKit", color="gold")
        lib.add_modifier("Globe", "displace", strength=0.02, seed=1)
        return lib

    def test_link_override_relink_make_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "kit.scene.json")
            self._library().save(path)
            g = SceneGraph()
            col = g.link_collection(path, "LampKit")
            self.assertEqual(sorted(g.collection_objects(col.name)),
                             ["Globe", "Post"])
            self.assertEqual(g.library_status()["LampKit"]["objects"], 2)
            self.assertTrue(g.library_status()["LampKit"]["file_exists"])
            # override: move the globe locally
            g.make_override("Globe")
            g.get("Globe").transform.location = (1, 0, 1.6)
            # upstream changes, relink keeps the override
            lib2 = self._library()
            lib2.get("Post").transform.location = (0, 2, 0)
            lib2.save(path)
            g.relink_library("LampKit")
            self.assertEqual(g.get("Globe").transform.location, (1, 0, 1.6))
            self.assertEqual(g.get("Post").transform.location, (0, 2, 0))
            g.make_local("LampKit")
            self.assertEqual(g.libraries, {})
            self.assertIsNone(g.get("Globe").library)

    def test_unlink_and_missing_library(self):
        g = SceneGraph()
        g.link_collection(self._library(), "LampKit")
        self.assertEqual(len(g.evaluate()), 2)
        g.unlink_library("LampKit")
        self.assertEqual(len(g.objects), 0)
        with self.assertRaises(EasyError):
            g.unlink_library("LampKit")

    def test_collection_flags_and_queries(self):
        g = SceneGraph()
        g.create_collection("Hidden")
        g.add_box("A", collection="Hidden")
        g.add_box("B")
        g.add_modifier("B", "mirror", axis="x")
        g.set_collection_flags("Hidden", exclude=True, color_tag="red")
        self.assertEqual([e.name for e in g.evaluate()], ["B"])
        self.assertEqual(g.find_objects(pattern="B*"), ["B"])
        self.assertEqual(g.find_objects(has_modifiers=True), ["B"])
        self.assertEqual(g.find_objects(visible=False), ["A"])
        g.set_collection_flags("Hidden", exclude=False, holdout=True)
        evaluated = {e.name: e for e in g.evaluate()}
        self.assertTrue(evaluated["A"].holdout)

    def test_duplicate_collection_linked_and_copied(self):
        g = SceneGraph()
        g.create_collection("Props")
        g.add_box("Crate", collection="Props")
        linked = g.duplicate_collection("Props", linked=True)
        self.assertEqual(g.collection_objects(linked.name), ["Crate"])
        copied = g.duplicate_collection("Props")
        self.assertNotEqual(g.collection_objects(copied.name), ["Crate"])
        self.assertEqual(len(g.objects), 2)

    def test_move_link_bounds_origin_make_real(self):
        g = SceneGraph()
        g.create_collection("Props")
        g.add_box("Crate", size=(2, 2, 2), at=(3, 0, 0))
        g.move_to_collection("Crate", "Props")
        self.assertEqual(g.collections_of("Crate"), ["Props"])
        lo, hi = g.collection_bounds("Props")
        self.assertAlmostEqual(lo[0], 2.0)
        self.assertAlmostEqual(hi[0], 4.0)
        g.origin_set("Crate", "geometry_to_origin")
        lo, hi = g.object_bounds("Crate")
        self.assertAlmostEqual(lo[0], 2.0)
        self.assertAlmostEqual(g.get("Crate").transform.location[0], 3.0)
        g.instance_collection("PropsInstance", "Props", at=(0, 5, 0))
        made = g.make_collection_instance_real("PropsInstance")
        self.assertEqual(len(made), 1)
        self.assertAlmostEqual(g.world_location(made[0])[1], 5.0)

    def test_check_flags_dangling_modifier_ref(self):
        g = SceneGraph()
        g.add_box("B")
        g.add_modifier("B", "boolean", object="Ghost")
        codes = [i["code"] for i in g.check()["issues"]]
        self.assertIn("E_MODIFIER_REF", codes)


if __name__ == "__main__":
    unittest.main()
