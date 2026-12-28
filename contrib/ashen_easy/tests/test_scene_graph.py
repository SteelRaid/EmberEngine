"""Tests for ashen_easy.scene_graph (named objects/hierarchy/collections/
material slots/indexed mesh+UV/scene save-load). No GPU needed:

    python -m unittest contrib.ashen_easy.tests.test_scene_graph
    # or: python contrib/ashen_easy/tests/test_scene_graph.py
"""
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import (  # noqa: E402
    EasyError, IndexedMesh, SceneGraph, Transform, box_mesh, cylinder_mesh,
    plane_mesh, sphere_mesh,
)
from ashen_easy.scene_graph import ROOT_COLLECTION  # noqa: E402
from ashen_easy.scene_easy import DuplicateNameWarning  # noqa: E402


def close(a, b, tol=1e-6):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


class TestNamedObjectsHierarchy(unittest.TestCase):
    def test_add_named_and_auto_unique(self):
        g = SceneGraph()
        a = g.add_box("Cube")
        with self.assertWarns(DuplicateNameWarning):  # wave25: never silent
            b = g.add_box("Cube")
        self.assertEqual((a.name, b.name), ("Cube", "Cube.001"))
        self.assertIn("Cube.001", g)
        self.assertEqual(len(g), 2)

    def test_parent_child_transform(self):
        g = SceneGraph()
        g.add_empty("Rig", at=(1, 0, 0), rotate=(0, 0, 90))
        g.add_box("Crate", at=(2, 0, 0), parent="Rig")
        self.assertTrue(close(g.world_location("Crate"), (1, 2, 0)))

    def test_parent_scale_and_rotation_compose(self):
        g = SceneGraph()
        g.add_empty("Rig", scale=2)
        g.add_box("Crate", at=(1, 0, 0.5), parent="Rig")
        self.assertTrue(close(g.world_location("Crate"), (2, 0, 1)))

    def test_keep_world_parent_and_unparent(self):
        g = SceneGraph()
        g.add_empty("Rig", at=(5, 0, 0), rotate=(0, 0, 45))
        g.add_box("Crate", at=(1, 2, 0))
        before = g.world_location("Crate")
        g.set_parent("Crate", "Rig", keep_world=True)
        self.assertTrue(close(g.world_location("Crate"), before))
        g.unparent("Crate", keep_world=True)
        self.assertTrue(close(g.world_location("Crate"), before))
        self.assertIsNone(g.get("Crate").parent)

    def test_parent_cycle_refused(self):
        g = SceneGraph()
        g.add_empty("A")
        g.add_empty("B", parent="A")
        with self.assertRaises(EasyError) as ctx:
            g.set_parent("A", "B")
        self.assertEqual(ctx.exception.code, "E_PARENT_CYCLE")

    def test_shear_keep_world_refused_not_faked(self):
        g = SceneGraph()
        g.add_empty("Rig", rotate=(0, 0, 45), scale=(2, 1, 1))
        g.add_box("Crate", at=(1, 0, 0), rotate=(0, 0, 30))
        with self.assertRaises(EasyError) as ctx:
            g.set_parent("Crate", "Rig", keep_world=True)
        self.assertEqual(ctx.exception.code, "E_SHEAR")

    def test_rename_updates_refs(self):
        g = SceneGraph()
        g.add_empty("Rig")
        g.add_box("Crate", parent="Rig")
        g.create_collection("Props")
        g.link_object("Crate", "Props")
        g.add_camera("Cam")
        g.rename("Rig", "Stage")
        g.rename("Crate", "Box")
        g.rename("Cam", "HeroCam")
        self.assertEqual(g.get("Box").parent, "Stage")
        self.assertIn("Box", g.collection_objects("Props"))
        self.assertEqual(g.active_camera, "HeroCam")
        with self.assertRaises(EasyError):
            g.rename("Box", "Stage")

    def test_duplicate_linked_shares_mesh_unlinked_copies(self):
        g = SceneGraph()
        g.add_box("Cube", color="red")
        linked = g.duplicate("Cube", linked=True, at_offset=(2, 0, 0))
        copied = g.duplicate("Cube", linked=False, at_offset=(4, 0, 0))
        self.assertEqual(linked.mesh, g.get("Cube").mesh)
        self.assertNotEqual(copied.mesh, g.get("Cube").mesh)
        self.assertTrue(close(linked.transform.location, (2, 0, 0)))
        g.get_mesh(copied.mesh).vertices[0] = (9, 9, 9)
        self.assertNotEqual(g.get_mesh(g.get("Cube").mesh).vertices[0], (9, 9, 9))

    def test_duplicate_children_remaps_parents(self):
        g = SceneGraph()
        g.add_empty("Rig")
        g.add_box("Crate", parent="Rig")
        dup = g.duplicate("Rig", children=True)
        kids = g.children_of(dup.name)
        self.assertEqual(len(kids), 1)
        self.assertNotEqual(kids[0], "Crate")

    def test_delete_modes(self):
        g = SceneGraph()
        g.add_empty("Rig", at=(3, 0, 0))
        g.add_box("Crate", at=(1, 0, 0), parent="Rig")
        g.delete("Rig", children="orphan")
        self.assertIn("Crate", g)
        self.assertTrue(close(g.world_location("Crate"), (4, 0, 0)))
        g.add_empty("Rig2")
        g.set_parent("Crate", "Rig2")
        g.delete("Rig2", children="delete")
        self.assertNotIn("Crate", g)

    def test_traversal_preorder(self):
        g = SceneGraph()
        g.add_empty("A")
        g.add_empty("B", parent="A")
        g.add_empty("C", parent="A")
        g.add_empty("D", parent="B")
        g.add_empty("E")
        self.assertEqual(g.traverse(),
                         [(0, "A"), (1, "B"), (2, "D"), (1, "C"), (0, "E")])
        self.assertEqual(g.descendants("A"), ["B", "D", "C"])
        self.assertEqual(g.roots(), ["A", "E"])

    def test_pivot_and_apply_transform(self):
        g = SceneGraph()
        obj = g.add_box("Cube", size=(2, 2, 2), at=(0, 0, 0), pivot=(1, 0, 1))
        # pivot point (1,0,1) of the mesh sits at the object origin
        mesh = g.get_mesh(obj.mesh)
        from ashen_easy.scene_graph import _mat_point
        self.assertTrue(close(_mat_point(g.world_matrix("Cube"), (1, 0, 1)),
                              (0, 0, 0)))
        g.apply_transform("Cube")
        self.assertEqual(g.get("Cube").transform.location, (0.0, 0.0, 0.0))
        lo, hi = mesh.bounds()
        self.assertTrue(close(lo, (-2, -1, -1)) and close(hi, (0, 1, 1)))

    def test_apply_transform_shared_mesh_guard(self):
        g = SceneGraph()
        g.add_box("Cube", at=(1, 0, 0))
        g.duplicate("Cube", linked=True)
        with self.assertRaises(EasyError) as ctx:
            g.apply_transform("Cube")
        self.assertEqual(ctx.exception.code, "E_SHARED_MESH")
        g.apply_transform("Cube", single_user=True)  # copies first, ok

    def test_empty_plane_camera_objects(self):
        g = SceneGraph()
        g.add_empty("Marker", at=(1, 1, 1))
        g.add_plane("Floor", size=(4, 4))
        cam = g.add_camera("Hero", at=(5, -7, 3), target=(0, 0, 1), fov=35)
        self.assertEqual(cam.type, "CAMERA")
        self.assertEqual(g.active_camera, "Hero")
        scene, camera = g.build_core(ground=None)
        self.assertEqual(len(scene.objects), 1)  # plane only
        self.assertEqual(camera.fov, 35)
        self.assertTrue(close(camera.eye, (5, -7, 3)))

    def test_transform_matrix_roundtrip(self):
        t = Transform(location=(1, 2, 3), rotation=(10, 20, 30), scale=(2, 3, 4))
        back = Transform.from_matrix(t.matrix())
        self.assertTrue(close(back.location, t.location))
        self.assertTrue(close(back.rotation, t.rotation, tol=1e-5))
        self.assertTrue(close(back.scale, t.scale))


class TestCollections(unittest.TestCase):
    def test_create_nest_link_many(self):
        g = SceneGraph()
        g.add_box("Cube")
        g.create_collection("Props")
        g.create_collection("Hero", parent="Props")
        g.link_object("Cube", "Props")
        g.link_object("Cube", "Hero")
        self.assertEqual(sorted(g.collections_of("Cube")),
                         sorted([ROOT_COLLECTION, "Props", "Hero"]))
        self.assertEqual(g.collection_objects("Props"), ["Cube"])
        g.unlink_object("Cube", "Hero")
        self.assertNotIn("Hero", g.collections_of("Cube"))

    def test_collection_cycle_refused(self):
        g = SceneGraph()
        g.create_collection("A")
        g.create_collection("B", parent="A")
        with self.assertRaises(EasyError):
            g.set_collection_parent("A", "B")

    def test_hide_show_collection_controls_evaluate(self):
        g = SceneGraph()
        g.create_collection("Props")
        g.add_box("Cube", collection="Props")
        g.unlink_object("Cube", ROOT_COLLECTION)
        self.assertEqual(len(g.evaluate()), 1)
        g.hide_collection("Props")
        self.assertFalse(g.is_visible("Cube"))
        self.assertEqual(len(g.evaluate()), 0)
        g.show_collection("Props")
        self.assertEqual(len(g.evaluate()), 1)

    def test_nested_hidden_parent_hides_child_collection(self):
        g = SceneGraph()
        g.create_collection("Outer")
        g.create_collection("Inner", parent="Outer")
        g.add_box("Cube", collection="Inner")
        g.unlink_object("Cube", ROOT_COLLECTION)
        g.hide_collection("Outer")
        self.assertEqual(len(g.evaluate()), 0)

    def test_hide_render_object_and_ancestor(self):
        g = SceneGraph()
        g.add_empty("Rig")
        g.add_box("Cube", parent="Rig")
        g.set_hide_render("Cube")
        self.assertEqual(len(g.evaluate()), 0)
        g.set_hide_render("Cube", hide=False)
        g.set_hide_render("Rig")
        self.assertEqual(len(g.evaluate()), 0)

    def test_collection_instance_expands_live(self):
        g = SceneGraph()
        g.create_collection("ChairSet")
        g.add_box("Seat", size=(1, 1, 0.2), at=(0, 0, 0.5), collection="ChairSet")
        g.add_cylinder("Leg", radius=0.05, height=0.5, collection="ChairSet")
        g.unlink_object("Seat", ROOT_COLLECTION)
        g.unlink_object("Leg", ROOT_COLLECTION)
        g.hide_collection("ChairSet")  # source hidden, instances still show
        g.instance_collection("ChairA", "ChairSet", at=(-2, 0, 0))
        g.instance_collection("ChairB", "ChairSet", at=(2, 0, 0),
                              rotate=(0, 0, 90))
        evaluated = g.evaluate()
        self.assertEqual([e.name for e in evaluated],
                         ["ChairA/Seat", "ChairA/Leg", "ChairB/Seat", "ChairB/Leg"])
        self.assertTrue(close(evaluated[0].location, (-2, 0, 0.5)))
        # live: editing the source mesh changes both instances
        g.get_mesh(g.get("Seat").mesh).vertices[0] = (0, 0, 0)
        self.assertEqual(len(g.evaluate()), 4)

    def test_instance_cycle_refused(self):
        g = SceneGraph()
        g.create_collection("Loop")
        g.instance_collection("Self", "Loop", collection="Loop")
        g.unlink_object("Self", ROOT_COLLECTION)
        g.instance_collection("Top", "Loop")
        with self.assertRaises(EasyError) as ctx:
            g.evaluate()
        self.assertEqual(ctx.exception.code, "E_INSTANCE_CYCLE")

    def test_delete_collection(self):
        g = SceneGraph()
        g.create_collection("Props")
        g.add_box("Cube", collection="Props")
        g.delete_collection("Props")
        self.assertIn("Cube", g)  # object survives, still in root
        with self.assertRaises(EasyError):
            g.delete_collection(ROOT_COLLECTION)


class TestIndexedMeshUV(unittest.TestCase):
    def test_box_is_indexed_with_uv(self):
        mesh = box_mesh("B", (1, 2, 3))
        self.assertEqual(len(mesh.vertices), 24)
        self.assertEqual(len(mesh.faces), 6)
        self.assertTrue(all(len(f) == 4 for f in mesh.faces))
        self.assertEqual(mesh.active_uv, "UVMap")
        self.assertEqual(len(mesh.uv_layers["UVMap"]), 24)  # per corner
        self.assertEqual(mesh.face_normal(1), (0.0, 0.0, 1.0))   # top
        self.assertEqual(mesh.face_normal(0), (0.0, 0.0, -1.0))  # bottom
        expanded = mesh.expanded()
        self.assertEqual(len(expanded["positions"]), 36)  # 12 tris
        self.assertEqual(len(expanded["uvs"]), 36)
        self.assertEqual(mesh.uv_for_face(1), [(0, 0), (1, 0), (1, 1), (0, 1)])

    def test_shared_vertex_mesh_stays_indexed(self):
        mesh = IndexedMesh("Tri", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
                           [(0, 1, 2), (0, 2, 3)],
                           uv_layers={"UVMap": [(0, 0), (1, 0), (1, 1), (0, 1)]})
        # per-vertex UV broadcast to 6 corners
        self.assertEqual(len(mesh.uv_layers["UVMap"]), 6)
        self.assertEqual(mesh.uv_for_face(1), [(0, 0), (1, 1), (0, 1)])
        self.assertEqual(len(mesh.vertices), 4)  # not expanded in storage

    def test_bad_mesh_inputs_raise_structured(self):
        with self.assertRaises(EasyError):
            IndexedMesh("X", [(0, 0, 0)], [(0, 1, 2)])
        with self.assertRaises(EasyError) as ctx:
            IndexedMesh("X", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 5)])
        self.assertEqual(ctx.exception.code, "E_BAD_FACE")
        mesh = plane_mesh("P")
        with self.assertRaises(EasyError):
            mesh.add_uv_layer("Bad", [(0, 0)])

    def test_cylinder_and_sphere_uv(self):
        cyl = cylinder_mesh("C", radius=0.5, height=2, sides=12)
        self.assertEqual(len(cyl.vertices), 24)
        self.assertEqual(len(cyl.faces), 14)  # 12 sides + 2 ngon caps
        self.assertEqual(len(cyl.triangulate()), 12 * 2 + 10 + 10)
        sph = sphere_mesh("S", radius=1, segments=12, rings=8)
        self.assertEqual(len(sph.faces), 96)
        uvs = sph.uv_layers["UVMap"]
        self.assertTrue(all(0 <= u <= 1 and 0 <= v <= 1 for u, v in uvs))
        lo, hi = sph.bounds()
        self.assertTrue(close((lo[2], hi[2]), (0, 2)))

    def test_attributes_domains(self):
        mesh = box_mesh("B")
        mesh.add_attribute("face", "wear", [0.1] * 6)
        mesh.add_attribute("point", "id", list(range(24)))
        mesh.add_attribute("corner", "ao", [1.0] * 24)
        self.assertEqual(mesh.get_attribute("face", "wear"), [0.1] * 6)
        with self.assertRaises(EasyError):
            mesh.add_attribute("face", "bad", [1, 2])
        with self.assertRaises(EasyError):
            mesh.add_attribute("edge", "bad", [])


class TestMaterialSlots(unittest.TestCase):
    def test_per_face_slot_and_build_split(self):
        g = SceneGraph()
        g.add_box("Cube", color="terracotta")
        slot = g.add_slot("Cube", "gold")
        g.assign_faces("Cube", [1], slot=slot)  # top face gold
        mesh = g.get_mesh(g.get("Cube").mesh)
        self.assertEqual(mesh.face_materials, [0, 1, 0, 0, 0, 0])
        scene, _ = g.build_core(ground=None)
        self.assertEqual(len(scene.objects), 2)  # one core mesh per slot
        colors = sorted(o.material.color for o in scene.objects)
        self.assertEqual(colors, ["#bc552c", "#efb049"])
        # gold part is exactly the top quad = 2 triangles = 6 corners
        gold = [o for o in scene.objects if o.material.color == "#efb049"][0]
        self.assertEqual(len(gold.mesh.positions), 6)

    def test_slot_add_remove_remaps_faces(self):
        g = SceneGraph()
        g.add_box("Cube")
        g.add_slot("Cube", "red")
        g.add_slot("Cube", "blue")
        g.assign_faces("Cube", [0, 1], slot=1)
        g.assign_faces("Cube", [2], slot=2)
        g.remove_slot("Cube", 1)
        mesh = g.get_mesh(g.get("Cube").mesh)
        self.assertEqual(mesh.face_materials, [0, 0, 1, 0, 0, 0])
        self.assertEqual(len(mesh.material_slots), 2)
        g.remove_slot("Cube", 1)
        with self.assertRaises(EasyError) as ctx:
            g.remove_slot("Cube", 0)
        self.assertEqual(ctx.exception.code, "E_LAST_SLOT")

    def test_object_vs_data_link(self):
        g = SceneGraph()
        g.add_box("Cube", color="red")
        twin = g.duplicate("Cube", linked=True, at_offset=(2, 0, 0))
        # data-linked change hits both objects sharing the mesh
        g.set_slot_material("Cube", 0, color="blue")
        self.assertEqual(g.effective_slots(twin.name)[0].material["color"],
                         "#2e5f8a")
        # object-linked override hits only this object
        g.set_slot_link("Cube", 0, "object")
        g.set_slot_material("Cube", 0, color="green")
        self.assertEqual(g.effective_slots("Cube")[0].material["color"],
                         "#3e7c4f")
        self.assertEqual(g.effective_slots(twin.name)[0].material["color"],
                         "#2e5f8a")
        # back to data: override drops
        g.set_slot_link("Cube", 0, "data")
        self.assertEqual(g.effective_slots("Cube")[0].material["color"],
                         "#2e5f8a")

    def test_object_linked_new_slot(self):
        g = SceneGraph()
        g.add_box("Cube", color="red")
        twin = g.duplicate("Cube", linked=True, at_offset=(2, 0, 0))
        idx = g.add_slot("Cube", "gold", link="object")
        g.assign_faces("Cube", [1], slot=idx)
        self.assertEqual(g.effective_slots("Cube")[idx].link, "object")
        # twin sees the data slot at that index, not Cube's gold override
        self.assertNotEqual(
            g.effective_slots(twin.name)[idx].material["color"], "#efb049")


class TestSaveLoad(unittest.TestCase):
    def build_sample(self):
        g = SceneGraph(name="Shot", lighting="sunset")
        g.create_collection("Props")
        g.create_collection("Hidden", hide_render=True)
        g.add_empty("Rig", rotate=(0, 0, 30))
        g.add_box("Crate", size=(1, 1, 1), at=(2, 0, 0), parent="Rig",
                  color="terracotta", collection="Props")
        g.add_slot("Crate", "gold", link="object")
        g.assign_faces("Crate", [1], slot=1)
        g.add_sphere("Ball", radius=0.5, at=(-2, 0, 0), material="glossy",
                     color="teal", collection="Hidden")
        g.instance_collection("PropsCopy", "Props", at=(0, 4, 0))
        g.add_camera("Hero", at=(6, -8, 4), target=(0, 0, 0.7), fov=38)
        mesh = g.get_mesh(g.get("Crate").mesh)
        mesh.add_attribute("face", "wear", [0.0, 1.0, 0, 0, 0, 0])
        return g

    def test_roundtrip_exact_dict(self):
        g = self.build_sample()
        loaded = SceneGraph.loads(g.dumps())
        self.assertEqual(loaded.to_dict(), g.to_dict())
        self.assertEqual(loaded.describe(), g.describe())
        self.assertTrue(loaded.check()["ok"])

    def test_save_load_file_atomic(self):
        g = self.build_sample()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "sub", "shot.scene.json")
            g.save(path)
            self.assertTrue(os.path.isfile(path))
            self.assertFalse(os.path.exists(path + ".tmp"))
            self.assertEqual(SceneGraph.load(path).to_dict(), g.to_dict())
            with self.assertRaises(EasyError) as ctx:
                SceneGraph.load(os.path.join(folder, "nope.json"))
            self.assertEqual(ctx.exception.code, "E_NO_SCENE_FILE")

    def test_versioning_and_migration(self):
        v1 = {"version": 1, "name": "Old", "objects": [
            {"name": "Cube", "location": [1, 2, 0],
             "mesh": {"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                      "faces": [[0, 1, 2]], "material": "red"}},
            {"name": "Marker", "location": [0, 0, 1]}]}
        g = SceneGraph.from_dict(v1)
        self.assertEqual(g.get("Cube").type, "MESH")
        self.assertEqual(g.world_location("Cube"), (1.0, 2.0, 0.0))
        self.assertEqual(g.effective_slots("Cube")[0].material["color"],
                         "#c0392b")
        self.assertEqual(g.to_dict()["version"], 2)
        with self.assertRaises(EasyError) as ctx:
            SceneGraph.from_dict({"version": 99, "objects": []})
        self.assertEqual(ctx.exception.code, "E_SCENE_VERSION")

    def test_autosave_recover(self):
        g = self.build_sample()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "shot.json")
            g.save(path)
            g.add_box("Late", at=(5, 5, 0))
            g.save_autosave(path)
            self.assertTrue(SceneGraph.has_recovery(path))
            recovered = SceneGraph.recover(path)
            self.assertIn("Late", recovered)
            self.assertNotIn("Late", SceneGraph.load(path))
            self.assertTrue(SceneGraph.clear_autosave(path))
            self.assertFalse(SceneGraph.has_recovery(path))
            self.assertNotIn("Late", SceneGraph.recover(path))

    def test_broken_saved_scene_refused(self):
        g = self.build_sample()
        data = json.loads(g.dumps())
        data["objects"][1]["parent"] = "Ghost"
        with self.assertRaises(EasyError):
            SceneGraph.from_dict(data)

    def test_describe_check_counts(self):
        g = self.build_sample()
        d = g.describe()
        self.assertEqual(d["objects"], 5)  # Rig, Crate, Ball, PropsCopy, Hero
        self.assertEqual(d["collections"], 3)
        self.assertEqual(d["meshes"], 2)
        self.assertEqual(d["hidden_collections"], 1)
        # Crate + PropsCopy/Crate evaluated; Ball hidden via collection
        self.assertEqual(d["evaluated"], 2)
        self.assertTrue(g.check()["ok"])


class TestBuildCore(unittest.TestCase):
    def test_world_baked_and_hidden_excluded(self):
        g = SceneGraph()
        g.add_empty("Rig", rotate=(0, 0, 90))
        g.add_box("Crate", size=(1, 1, 1), at=(2, 0, 0), parent="Rig",
                  color="red")
        g.add_box("Ghost", at=(0, 0, 5), hide_render=True)
        scene, _ = g.build_core(ground=None)
        self.assertEqual(len(scene.objects), 1)
        positions = scene.objects[0].mesh.positions
        # crate centre baked to (0, 2, 0.5)
        centre = positions.mean(axis=0)
        self.assertTrue(close(tuple(centre), (0, 2, 0.5), tol=1e-5))

    def test_sphere_poles_build_without_degenerate_crash(self):
        g = SceneGraph()
        g.add_sphere("Ball", radius=0.75, color="teal")
        scene, _ = g.build_core(ground=None)
        self.assertEqual(len(scene.objects), 1)
        self.assertGreater(len(scene.objects[0].mesh.positions), 100)

    def test_ground_and_default_camera(self):
        g = SceneGraph(lighting="morning")
        g.add_box("Cube")
        scene, camera = g.build_core()
        self.assertEqual(len(scene.objects), 2)  # ground + cube
        self.assertEqual(type(scene).__name__, "Scene")
        self.assertEqual(type(camera).__name__, "Camera")

    def test_errors_are_structured(self):
        g = SceneGraph()
        with self.assertRaises(EasyError) as ctx:
            g.get("Nope")
        err = ctx.exception
        self.assertTrue(err.code and err.what and err.fix)
        self.assertEqual(err.to_dict()["code"], "E_NO_OBJECT")


if __name__ == "__main__":
    unittest.main(verbosity=2)
