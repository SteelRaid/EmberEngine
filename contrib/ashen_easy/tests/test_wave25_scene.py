"""Wave25 SCENE retry: the six frozen GAP rows, wired + tested.

Rows (CHECKLIST-FINAL, 1 Scene & Objects):
  One-call scene build / ground auto-added
  Named objects & hierarchy / duplicate name warning
  Named objects & hierarchy / delete and duplicate object
  Transforms / origin pivot point
  Transforms / apply transform bake
  Transforms / non-uniform scale normals
Run: python -m unittest contrib.ashen_easy.tests.test_wave25_scene
"""
import math
import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.scene_easy import (  # noqa: E402
    DuplicateNameWarning, EasyError, EasyScene, make_scene,
)
from ashen_easy.scene_graph import IndexedMesh, SceneGraph  # noqa: E402


def close(a, b, tol=1e-6):
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))


class TestGroundAutoAdded(unittest.TestCase):
    def test_make_scene_auto_adds_ground(self):
        scene, _ = make_scene([{"shape": "cube"}])  # no ground mentioned
        self.assertEqual(len(scene.objects), 2)  # ground + cube
        self.assertTrue(scene.ground_auto_added)
        self.assertFalse(scene.objects[0].casts_shadow)  # the ground
        # ground top at z=0: mesh spans z -0.2..0 at position z=-0.2
        ground = scene.objects[0]
        top = max(p[2] for p in ground.mesh.positions) + ground.position[2]
        self.assertAlmostEqual(float(top), 0.0, places=5)

    def test_empty_scene_is_auto_ground_only(self):
        scene, _ = make_scene([])
        self.assertEqual(len(scene.objects), 1)
        self.assertTrue(scene.ground_auto_added)

    def test_explicit_and_no_ground_are_not_auto(self):
        self.assertFalse(EasyScene(ground="sage").ground_auto_added)
        self.assertTrue(EasyScene(ground="sage").has_ground)
        none = EasyScene(ground=None)
        self.assertFalse(none.has_ground)
        self.assertFalse(none.ground_auto_added)
        scene, _ = make_scene([{"shape": "cube"}], ground=None)
        self.assertEqual(len(scene.objects), 1)
        self.assertFalse(scene.ground_auto_added)
        # manual toggle after construction is explicit, not auto
        shot = EasyScene()
        self.assertTrue(shot.describe()["ground_auto_added"])
        shot.ground("sand")
        self.assertFalse(shot.ground_auto_added)
        shot.ground(None)
        self.assertFalse(shot.has_ground)

    def test_scene_graph_build_core_auto_ground(self):
        g = SceneGraph()
        g.add_box("Cube")
        scene, _ = g.build_core()  # ground not mentioned
        self.assertEqual(len(scene.objects), 2)
        self.assertTrue(scene.ground_auto_added)
        scene, _ = g.build_core(ground=None)
        self.assertEqual(len(scene.objects), 1)
        self.assertFalse(scene.ground_auto_added)


class TestDuplicateNameWarning(unittest.TestCase):
    def test_add_same_name_warns_and_renames(self):
        g = SceneGraph()
        g.add_box("Cube", color="red")
        with self.assertWarns(DuplicateNameWarning) as ctx:
            second = g.add_box("Cube", color="blue")
        self.assertEqual(second.name, "Cube.001")
        self.assertIn("'Cube'", str(ctx.warning))
        self.assertIn("'Cube.001'", str(ctx.warning))
        self.assertEqual(sorted(g.objects), ["Cube", "Cube.001"])

    def test_first_use_and_auto_duplicate_do_not_warn(self):
        g = SceneGraph()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DuplicateNameWarning)
            g.add_box("Cube")
            g.duplicate("Cube")            # auto .001: asked for, no warning
            g.create_collection("Props")
            g.duplicate_collection("Props")  # auto .001, no warning
        self.assertIn("Cube.001", g.objects)
        self.assertIn("Props.001", g.collections)

    def test_duplicate_explicit_taken_name_warns_never_overwrites(self):
        g = SceneGraph()
        g.add_box("Cube", color="red")
        g.add_box("Other", color="blue", at=(5, 0, 0))
        with self.assertWarns(DuplicateNameWarning):
            dup = g.duplicate("Cube", new_name="Other")
        self.assertEqual(dup.name, "Other.001")
        # the pre-existing Other is untouched (regression: silent overwrite)
        self.assertTrue(close(g.get("Other").transform.location, (5, 0, 0)))
        self.assertEqual(len(g.objects), 3)

    def test_collection_name_collision_warns(self):
        g = SceneGraph()
        g.create_collection("Props")
        with self.assertWarns(DuplicateNameWarning):
            again = g.create_collection("Props")
        self.assertEqual(again.name, "Props.001")

    def test_easy_scene_name_collision_warns(self):
        shot = EasyScene(ground=None)
        shot.box(name="Hero")
        with self.assertWarns(DuplicateNameWarning):
            shot.sphere(name="Hero")
        self.assertEqual(shot.names, ["Hero", "Hero.001"])


class TestDeleteDuplicate(unittest.TestCase):
    def test_graph_duplicate_linked_and_copied(self):
        g = SceneGraph()
        g.add_box("Cube")
        linked = g.duplicate("Cube", linked=True, at_offset=(2, 0, 0))
        copied = g.duplicate("Cube", linked=False, at_offset=(4, 0, 0))
        self.assertEqual(linked.mesh, g.get("Cube").mesh)
        self.assertNotEqual(copied.mesh, g.get("Cube").mesh)
        g.delete(linked.name)
        self.assertNotIn(linked.name, g.objects)
        self.assertIn("Cube", g.objects)
        with self.assertRaises(EasyError):
            g.delete("Nope")

    def test_easy_scene_delete_duplicate_multipart(self):
        shot = EasyScene(ground=None)
        shot.column(name="Col")          # 3 mesh parts, one label
        shot.box(name="Hero", at=(3, 0, 0))
        self.assertEqual(len(shot.build()[0].objects), 4)
        self.assertEqual(shot.duplicate("Col", at_offset=(2, 0, 0)), "Col.001")
        self.assertEqual(len(shot.build()[0].objects), 7)
        shot.delete("Hero")
        self.assertEqual(shot.names, ["Col", "Col.001"])
        self.assertEqual(len(shot.build()[0].objects), 6)
        shot.delete("Col")
        self.assertEqual(len(shot.build()[0].objects), 3)
        with self.assertRaises(EasyError) as ctx:
            shot.delete("Hero")
        self.assertEqual(ctx.exception.code, "E_NO_OBJECT")
        with self.assertRaises(EasyError):
            shot.duplicate("Hero")


class TestOriginPivot(unittest.TestCase):
    def test_pivot_point_sits_at_origin_and_rotates_about_it(self):
        g = SceneGraph()
        g.add_box("Door", size=(2, 0.2, 2), at=(0, 0, 0), pivot=(-1, 0, 0),
                  rotate=(0, 0, 90))
        from ashen_easy.scene_graph import _mat_point
        # hinge edge (pivot) stays at the origin under rotation
        self.assertTrue(close(_mat_point(g.world_matrix("Door"), (-1, 0, 0)),
                              (0, 0, 0)))
        lo, hi = g.object_bounds("Door")
        self.assertTrue(close((lo[0], hi[0]), (-0.1, 0.1), tol=1e-5))

    def test_geometry_to_origin_with_pivot_keeps_world_place(self):
        g = SceneGraph()
        g.add_box("P", size=(2, 2, 2), pivot=(1, 0, 1), rotate=(0, 0, 30),
                  scale=(1, 2, 1))
        before = g.object_bounds("P")
        g.origin_set("P", "geometry_to_origin")
        obj = g.get("P")
        self.assertEqual(obj.transform.pivot, (0.0, 0.0, 0.0))
        after = g.object_bounds("P")
        self.assertTrue(close(before[0], after[0], tol=1e-5))
        self.assertTrue(close(before[1], after[1], tol=1e-5))
        # geometry centre is now the object origin
        centre = tuple((after[0][i] + after[1][i]) / 2 for i in range(3))
        self.assertTrue(close(centre, obj.transform.location, tol=1e-5))

    def test_origin_to_geometry_keeps_world_place(self):
        g = SceneGraph()
        g.add_box("P", size=(2, 2, 2), at=(3, 0, 0), rotate=(0, 0, 20))
        before = g.object_bounds("P")
        g.origin_set("P", "origin_to_geometry")
        after = g.object_bounds("P")
        self.assertTrue(close(before[0], after[0], tol=1e-5))
        self.assertTrue(close(before[1], after[1], tol=1e-5))
        self.assertTrue(close(g.get("P").transform.pivot, (0, 0, 1)))


class TestApplyTransform(unittest.TestCase):
    def test_bake_resets_transform_keeps_world_bounds(self):
        g = SceneGraph()
        g.add_box("Cube", size=(1, 1, 1), at=(2, 1, 0.5), rotate=(0, 0, 30),
                  scale=(2, 1, 3), pivot=(0.5, 0, 0))
        before = g.object_bounds("Cube")
        g.apply_transform("Cube")
        t = g.get("Cube").transform
        self.assertEqual((t.location, t.rotation, t.scale, t.pivot),
                         ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                          (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)))
        after = g.object_bounds("Cube")
        self.assertTrue(close(before[0], after[0], tol=1e-5))
        self.assertTrue(close(before[1], after[1], tol=1e-5))

    def test_bake_mirrored_scale_keeps_normals_outward(self):
        g = SceneGraph()
        g.add_box("M", size=(2, 2, 2), scale=(-1, 1, 1))
        g.apply_transform("M")
        mesh = g.get_mesh(g.get("M").mesh)
        self.assertTrue(close(mesh.face_normal(1), (0, 0, 1)))   # top
        self.assertTrue(close(mesh.face_normal(0), (0, 0, -1)))  # bottom
        self.assertTrue(close(mesh.bounds()[0], (-1, -1, 0)))
        self.assertTrue(close(mesh.bounds()[1], (1, 1, 2)))

    def test_bake_shared_mesh_guard(self):
        g = SceneGraph()
        g.add_box("Cube", at=(1, 0, 0))
        g.duplicate("Cube", linked=True)
        with self.assertRaises(EasyError) as ctx:
            g.apply_transform("Cube")
        self.assertEqual(ctx.exception.code, "E_SHARED_MESH")
        g.apply_transform("Cube", single_user=True)
        self.assertTrue(close(g.get("Cube").transform.location, (0, 0, 0)))


class TestNonUniformScaleNormals(unittest.TestCase):
    def _slant(self, scale):
        # slanted quad, local normal (sqrt.5, -sqrt.5, 0)
        mesh = IndexedMesh("Slant", [(0, 0, 0), (1, 1, 0), (1, 1, 1),
                                     (0, 0, 1)], [(0, 1, 2, 3)])
        g = SceneGraph()
        g.add_object("Slant", mesh=mesh, scale=scale)
        return g

    def test_inverse_transpose_not_naive_matrix(self):
        g = self._slant((3, 1, 1))
        (normal,) = g.world_face_normals("Slant")
        # inverse-transpose: (nx/3, ny, nz) normalised
        self.assertTrue(close(normal, (0.31622776601683794,
                                       -0.9486832980505139, 0.0)))
        # naive model-matrix transform would give the opposite skew
        naive_x = 3 * math.sqrt(0.5)
        naive = (naive_x / math.hypot(naive_x, math.sqrt(0.5)),
                 -math.sqrt(0.5) / math.hypot(naive_x, math.sqrt(0.5)))
        self.assertGreater(abs(normal[0] - naive[0]), 0.5)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in normal)), 1.0)

    def test_renderer_normals_match_world_face_normals(self):
        g = self._slant((3, 1, 1))
        scene, _ = g.build_core(ground=None)
        core_normals = scene.objects[0].mesh.normals
        expected = g.world_face_normals("Slant")[0]
        for n in core_normals:
            self.assertTrue(close(tuple(float(v) for v in n), expected,
                                  tol=1e-5))

    def test_mirrored_object_renderer_normals_outward(self):
        g = SceneGraph()
        g.add_box("M", size=(2, 2, 2), scale=(-1, 1, 1))
        scene, _ = g.build_core(ground=None)
        normals = [tuple(float(v) for v in n)
                   for n in scene.objects[0].mesh.normals]
        # top face (+z) and bottom face (-z) both present, none flipped
        self.assertIn((0.0, 0.0, 1.0), normals)
        self.assertIn((0.0, 0.0, -1.0), normals)
        world = g.world_face_normals("M")
        self.assertTrue(close(world[1], (0, 0, 1)))


if __name__ == "__main__":
    unittest.main()
