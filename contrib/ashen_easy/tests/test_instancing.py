"""Tests for contrib/ashen_easy/instancing.py (wave 4 speed).

CPU tests need only numpy (duck-typed fakes). GL tests use the real
ashen_core + moderngl and skip cleanly when unavailable.
Run from repo root:
    python -m unittest discover -s contrib/ashen_easy/tests -p test_instancing.py
    xvfb-run -a python -m unittest discover -s contrib/ashen_easy/tests -p test_instancing.py
"""
import math
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import instancing as inst  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "Ashen Core", "src"))


class FakeMaterial:
    def __init__(self, rgb=(0.5, 0.25, 0.125), roughness=0.7, metallic=0.1,
                 grain=0.2, reflection=0.3):
        self._rgb = np.array(rgb)
        self.roughness, self.metallic = roughness, metallic
        self.grain, self.reflection = grain, reflection

    def linear_rgb(self):
        return self._rgb.copy()

    def __hash__(self):
        return hash((tuple(self._rgb), self.roughness, self.metallic,
                     self.grain, self.reflection))

    def __eq__(self, other):
        return isinstance(other, FakeMaterial) and hash(self) == hash(other)


def box_mesh(half=0.5, height=1.0):
    corners = np.array([[x, y, z] for z in (0, height)
                        for y in (-half, half) for x in (-half, half)],
                       dtype="f4")
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5),
             (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
             (1, 5, 7), (1, 7, 3)]
    pos = corners[np.array(faces).ravel()]
    normals = np.tile(np.array([[0, 0, 1]], dtype="f4"), (len(pos), 1))
    return SimpleNamespace(positions=pos, normals=normals)


def rotation(rx, ry, rz):
    ax, ay, az = (math.radians(a) for a in (rx, ry, rz))
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)],
                   [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0],
                   [-math.sin(ay), 0, math.cos(ay)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0],
                   [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def make_scene(specs):
    objects = []
    for mesh, mat, pos, rot, scale, casts in specs:
        objects.append(SimpleNamespace(
            mesh=mesh, material=mat, position=np.array(pos, dtype=float),
            transform=rotation(*rot) @ np.diag(scale), casts_shadow=casts))
    return SimpleNamespace(objects=objects)


def naive_world(item):
    pos = item.mesh.positions @ item.transform.T + item.position
    normals = item.mesh.normals @ np.linalg.inv(item.transform)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return pos, normals


class CompileTests(unittest.TestCase):
    def setUp(self):
        self.mesh_a, self.mesh_b = box_mesh(), box_mesh(0.25, 2.0)
        self.mat = FakeMaterial()
        rng = np.random.default_rng(7)
        specs = []
        for i in range(60):
            specs.append((self.mesh_a if i % 3 else self.mesh_b, self.mat,
                          rng.uniform(-10, 10, 3), rng.uniform(0, 360, 3),
                          rng.uniform(0.5, 2.5, 3), i % 4 != 0))
        self.scene = make_scene(specs)

    def test_grouping_and_counts(self):
        compiled = inst.compile_scene(self.scene)
        self.assertEqual(compiled.objects, 60)
        self.assertEqual(len(compiled.groups), 2)
        self.assertEqual(sorted(len(g) for g in compiled.groups), [20, 40])
        for group in compiled.groups:
            self.assertEqual(group.rows.shape, (len(group), inst.INSTANCE_FLOATS))
            self.assertEqual(group.rows.dtype, np.float32)

    def test_rows_reconstruct_world_geometry(self):
        compiled = inst.compile_scene(self.scene)
        group = max(compiled.groups, key=len)
        item = next(o for o in self.scene.objects if o.mesh is group.mesh)
        row = group.rows[0].astype("f8")
        local = group.mesh.positions.astype("f8")
        world = np.column_stack([
            local @ row[0:3] + row[3], local @ row[4:7] + row[7],
            local @ row[8:11] + row[11]])
        expected, expected_normals = naive_world(item)
        np.testing.assert_allclose(world, expected, atol=1e-5)
        t = np.stack([row[0:3], row[4:7], row[8:11]])
        nmat = np.stack([np.cross(t[1], t[2]), np.cross(t[2], t[0]),
                         np.cross(t[0], t[1])]) * row[19]
        normals = group.mesh.normals.astype("f8") @ nmat.T
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        np.testing.assert_allclose(normals, expected_normals, atol=1e-5)
        np.testing.assert_allclose(row[12:19],
                                   [0.5, 0.25, 0.125, 0.7, 0.1, 0.2, 0.3],
                                   atol=1e-6)

    def test_caster_bounds_exact_vs_naive(self):
        compiled = inst.compile_scene(self.scene)
        casters = np.concatenate([naive_world(o)[0] for o in self.scene.objects
                                  if o.casts_shadow])
        np.testing.assert_allclose(compiled.caster_low, casters.min(axis=0),
                                   atol=1e-5)
        np.testing.assert_allclose(compiled.caster_high, casters.max(axis=0),
                                   atol=1e-5)

    def test_sphere_contains_all_world_vertices(self):
        compiled = inst.compile_scene(self.scene)
        for group in compiled.groups:
            items = [o for o in self.scene.objects if o.mesh is group.mesh]
            for i, item in enumerate(items):
                world, _ = naive_world(item)
                dist = np.linalg.norm(world - group.centres[i], axis=1)
                self.assertLessEqual(dist.max(), group.radii[i] + 1e-9)

    def test_empty_and_no_casters(self):
        empty = inst.compile_scene(make_scene([]))
        self.assertEqual((empty.objects, empty.groups), (0, []))
        self.assertIsNone(empty.caster_low)
        scene = make_scene([(self.mesh_a, self.mat, (0, 0, 0), (0, 0, 0),
                             (1, 1, 1), False)])
        self.assertIsNone(inst.compile_scene(scene).caster_low)

    def test_singular_transform_rejected(self):
        scene = make_scene([(self.mesh_a, self.mat, (0, 0, 0), (0, 0, 0),
                             (1, 1, 1), True)])
        scene.objects[0].transform[1] = 0
        with self.assertRaises(ValueError):
            inst.compile_scene(scene)

    def test_recompile_same_scene_is_cached(self):
        first = inst.compile_scene(self.scene)
        self.assertIs(inst.compile_scene(self.scene, first), first)

    def test_in_place_update_only_changed_row(self):
        first = inst.compile_scene(self.scene)
        group = first.groups[0]
        before = group.rows.copy()
        version = group.version
        # Move the first object (belongs to groups[0] by construction order
        # only if its mesh is first-seen; find its slot generally).
        self.scene.objects[1].position = np.array([100.0, 0, 0])  # a caster
        updated = inst.compile_scene(self.scene, first)
        self.assertIs(updated, first)
        moved_group = next(g for g in updated.groups
                           if g.mesh is self.scene.objects[1].mesh)
        self.assertGreater(moved_group.version, 0)
        self.assertTrue(np.any(moved_group.rows[:, 3] == 100.0))
        other = next(g for g in updated.groups if g is not moved_group)
        self.assertEqual(other.version, 0)
        if group is other:
            np.testing.assert_array_equal(group.rows, before)
            self.assertEqual(group.version, version)
        # Bounds follow the moved caster.
        self.assertGreater(updated.caster_high[0], 99.0)


class CullingTests(unittest.TestCase):
    def vp(self):
        # Simple perspective looking down -Y from origin-ish, Z up:
        # build via core Camera if available, else a plain proj*view.
        try:
            from ashen_core.scene import Camera
            return Camera.orbit((0, 0, 0), 20, 0, 20).matrix(16 / 9)
        except Exception:
            return np.eye(4)

    def test_behind_and_far_culled_centre_kept(self):
        planes = inst.frustum_planes(self.vp())
        centres = np.array([[0, 0, 0], [500, 0, 0], [0, 500, 0],
                            [0, 0, 500]], dtype=float)
        mask = inst.visible_mask(centres, np.ones(4), planes)
        self.assertEqual(mask.tolist(), [True, False, False, False])

    def test_conservative_random(self):
        """Never cull an instance with any vertex inside the frustum."""
        rng = np.random.default_rng(11)
        mesh, mat = box_mesh(), FakeMaterial()
        specs = [(mesh, mat, rng.uniform(-40, 40, 3), rng.uniform(0, 360, 3),
                  rng.uniform(0.5, 3, 3), True) for _ in range(400)]
        scene = make_scene(specs)
        compiled = inst.compile_scene(scene)
        group = compiled.groups[0]
        matrix = self.vp()
        mask = inst.visible_mask(group.centres, group.radii,
                                 inst.frustum_planes(matrix))
        for i, item in enumerate(scene.objects):
            world, _ = naive_world(item)
            clip = np.column_stack([world, np.ones(len(world))]) @ matrix.T
            inside = np.all(np.abs(clip[:, :3]) <= clip[:, 3:4], axis=1)
            if inside.any():
                self.assertTrue(mask[i], f"instance {i} wrongly culled")
        # And it does cull a meaningful share of this spread-out scene.
        self.assertLess(mask.mean(), 0.9)

    def test_shadow_relevant_conservative(self):
        """Keep every caster whose swept shadow sphere can enter frame."""
        rng = np.random.default_rng(3)
        centres = rng.uniform(-60, 60, (500, 3))
        radii = rng.uniform(0.5, 3, 500)
        planes = inst.frustum_planes(self.vp())
        sun = np.array([-0.55, -0.55, 0.8])
        sun = sun / np.linalg.norm(sun)
        mask = inst.shadow_relevant_mask(centres, radii, planes, sun)
        for i in range(500):
            # Brute force: some t>=0 puts the sphere inside all planes.
            ts = np.linspace(0, 300, 601)
            swept = centres[i] - np.outer(ts, sun)
            dist = swept @ planes[:, :3].T + planes[:, 3]
            if np.any(np.all(dist >= -radii[i], axis=1)):
                self.assertTrue(mask[i], f"caster {i} wrongly culled")
        self.assertLess(mask.mean(), 1.0)  # it does cull some

    def test_sun_matrix_matches_core(self):
        try:
            from ashen_core.renderer import _geometry, _sun_matrix
            from ashen_core.scene import Scene, Material, unit
            from ashen_core.geometry import box
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"core unavailable: {exc}")
        scene = Scene()
        for i in range(30):
            scene.add(box(1, 1, 2), Material("#cb7545"),
                      position=(i - 15, (i * 7) % 11 - 5, 0),
                      rotation=(0, 0, i * 13))
        compiled = inst.compile_scene(scene)
        direction = unit(scene.sun.direction, "sun")
        _opaque, _transparent, casters = _geometry(scene)
        np.testing.assert_allclose(
            inst.sun_matrix_from_bounds(compiled.caster_low,
                                        compiled.caster_high, direction),
            _sun_matrix(casters, direction), atol=1e-9)



class BatchingTests(unittest.TestCase):
    def test_plan_batches_small_groups_only(self):
        rng = np.random.default_rng(5)
        mat = FakeMaterial()
        big = box_mesh()
        specs = [(big, mat, (i, 0, 0), (0, 0, 0), (1, 1, 1), True)
                 for i in range(50)]
        # 30 unique meshes, one instance each -> batched.
        for i in range(30):
            specs.append((box_mesh(0.2 + i * 0.01, 1.0), mat,
                          (rng.uniform(-20, 20), rng.uniform(-20, 20), 0),
                          (0, 0, i * 11), (1, 1, 1), i % 3 != 0))
        compiled = inst.compile_scene(make_scene(specs))
        surface, depth, batched_groups, batched_instances = \
            inst.plan_batches(compiled, threshold=8, max_instances=16)
        self.assertEqual(batched_instances, 30)
        self.assertEqual(len(batched_groups), 30)
        self.assertEqual(sum(c.instances for c in surface), 30)
        self.assertGreaterEqual(len(surface), 2)  # chunk cap honoured
        for chunk in surface:
            self.assertLessEqual(chunk.instances, 16)
            self.assertEqual(chunk.vertices.shape[1],
                             inst.BATCH_VERTEX_FLOATS)
            # Chunk sphere contains every baked vertex.
            dist = np.linalg.norm(
                chunk.vertices[:, :3].astype("f8") - chunk.centre, axis=1)
            self.assertLessEqual(float(dist.max()), chunk.radius + 1e-5)
        # Depth chunks: only the 20 casters among the unique meshes.
        self.assertEqual(sum(c.instances for c in depth), 20)
        for chunk in depth:
            self.assertEqual(chunk.vertices.shape[1], 3)
        # Big group untouched by batching.
        big_group = max(compiled.groups, key=len)
        self.assertNotIn(id(big_group), batched_groups)

    def test_baked_vertices_match_naive_world(self):
        mesh, mat = box_mesh(0.5, 2.0), FakeMaterial()
        scene = make_scene([(mesh, mat, (3, -2, 1), (10, 20, 30),
                             (1, 2, 0.5), True)])
        compiled = inst.compile_scene(scene)
        surface, _depth, _g, _n = inst.plan_batches(compiled, threshold=8)
        chunk = surface[0]
        pos, normals = naive_world(scene.objects[0])
        np.testing.assert_allclose(chunk.vertices[:, :3], pos, atol=1e-5)
        np.testing.assert_allclose(chunk.vertices[:, 3:6], normals,
                                   atol=1e-5)
        np.testing.assert_allclose(chunk.vertices[0, 6:13],
                                   [0.5, 0.25, 0.125, 0.7, 0.1, 0.2, 0.3],
                                   atol=1e-6)

    def test_threshold_one_disables_batching(self):
        scene = make_scene([(box_mesh(), FakeMaterial(), (0, 0, 0),
                             (0, 0, 0), (1, 1, 1), True)])
        compiled = inst.compile_scene(scene)
        self.assertEqual(inst.plan_batches(compiled, threshold=1),
                         ([], [], set(), 0))


try:
    import moderngl  # noqa: F401
    import ashen_core  # noqa: F401
    HAS_GL = True
except Exception:
    HAS_GL = False


@unittest.skipUnless(HAS_GL, "moderngl/ashen_core unavailable")
class GLTests(unittest.TestCase):
    def build_scene(self, reflection=True):
        from ashen_core import Scene, Camera, Material
        from ashen_core.geometry import box, cylinder
        scene = Scene(reflection_z=0.0 if reflection else None)
        b, c = box(1, 1, 1), cylinder(0.4, 2, 24)
        for i in range(120):
            scene.add(b, Material("#cb7545", roughness=0.6),
                      position=(i % 15 - 7, i // 15 - 4, 0),
                      rotation=(0, 0, i * 7))
            scene.add(c, Material("#3a6ea5"),
                      position=(i % 15 - 7, i // 15 - 4, 1))
        scene.add(box(30, 30, 0.1), Material("#888888"), position=(0, 0, -0.1))
        # Far-away instances the camera cannot see: must be culled,
        # and must not change a single pixel vs main.
        for i in range(50):
            scene.add(b, Material("#00ff00"), position=(200 + i, 200, 0))
        return scene, Camera.orbit((0, 0, 1), 18, 30, 25)

    def test_pixels_match_main_and_culling_active(self):
        import ashen_core
        scene, camera = self.build_scene()
        with ashen_core.Renderer(480, 270) as r:
            ref = r.render(scene, camera)
        with inst.InstancedRenderer(480, 270) as r:
            out = r.render(scene, camera)
            stats = dict(r.last_stats)
        diff = np.abs(ref.astype(int) - out.astype(int))
        self.assertLessEqual(int(diff.max()), 2)
        self.assertLess(int((diff.max(axis=2) > 0).sum()), 480 * 270 // 100)
        self.assertGreaterEqual(stats["culled_main"], 50)
        self.assertEqual(stats["groups"], 3)
        # Instanced draw calls: groups x passes, not instances.
        self.assertLessEqual(stats["draw_calls"], 3 * 3 + 2)

    def test_persistent_buffers_zero_upload_camera_only(self):
        from ashen_core import Camera
        scene, camera = self.build_scene()
        with inst.InstancedRenderer(320, 180) as r:
            r.render(scene, camera)
            first = dict(r.last_stats)
            self.assertGreater(first["allocations"], 0)
            self.assertGreater(first["upload_bytes"], 0)
            r.render(scene, Camera.orbit((0, 0, 1), 18, 31, 25))
            second = dict(r.last_stats)
        self.assertEqual(second["allocations"], 0)
        self.assertEqual(second["upload_bytes"], 0)

    def test_moved_instance_updates_pixels(self):
        scene, camera = self.build_scene(reflection=False)
        with inst.InstancedRenderer(320, 180) as r:
            before = r.render(scene, camera)
            scene.objects[0].position = np.array([0.0, 0.0, 6.0])
            after = r.render(scene, camera)
            stats = dict(r.last_stats)
        self.assertGreater(int(np.abs(before.astype(int)
                                      - after.astype(int)).max()), 10)
        # Only compacted visible rows re-upload, far below a full
        # main-style vertex re-upload (instances*verts*13 floats).
        self.assertLess(stats["upload_bytes"], 291 * 36 * 13 * 4)

    def test_empty_scene_and_shadows_off(self):
        from ashen_core import Scene, Camera
        with inst.InstancedRenderer(160, 90) as r:
            out = r.render(Scene(), Camera.orbit((0, 0, 0), 10, 0, 20),
                           shadows=False)
        self.assertEqual(out.shape, (90, 160, 3))

    def test_batching_and_transparent_match_main(self):
        import ashen_core
        from ashen_core import Scene, Camera, Material
        from ashen_core.geometry import box
        scene = Scene(reflection_z=0.0)
        # 60 unique meshes (batched) + repeated mesh (instanced) +
        # transparent/transmissive panes + emissive.
        for i in range(60):
            scene.add(box(0.4 + i * 0.01, 0.5, 1 + i * 0.02),
                      Material("#7a9a4d"), position=(i % 12 - 6, i // 12, 0))
        b = box(1, 1, 1)
        for i in range(40):
            scene.add(b, Material("#cb7545", emissive="#331100"),
                      position=(i % 10 - 5, -4 + i // 10, 0),
                      rotation=(0, 0, i * 9))
        for i in range(8):
            scene.add(box(1, 0.1, 2),
                      Material("#aaccff", alpha=0.4, alpha_mode="blend",
                               transmission=0.5),
                      position=(i - 4, -7, 1))
        scene.add(box(30, 30, 0.1), Material("#888888"),
                  position=(0, 0, -0.1))
        camera = Camera.orbit((0, 0, 1), 18, 30, 25)
        with ashen_core.Renderer(320, 180) as r:
            ref = r.render(scene, camera)
        with inst.InstancedRenderer(320, 180, batching=True) as r:
            out = r.render(scene, camera)
            stats = dict(r.last_stats)
            r.render(scene, Camera.orbit((0, 0, 1), 18, 30.5, 25))
            steady = dict(r.last_stats)
        with inst.InstancedRenderer(320, 180, batching=False) as r:
            r.render(scene, camera)
            unbatched = dict(r.last_stats)
        diff = np.abs(ref.astype(int) - out.astype(int))
        # float32 shader transform vs core float64 CPU: a handful of
        # silhouette/shadow-edge pixels can differ strongly (wave-4
        # measured max 19-30 on 11-199 px); the count must stay tiny.
        self.assertLessEqual(int(diff.max()), 32)
        self.assertLess(int((diff.max(axis=2) > 2).sum()), 320 * 180 // 200)
        self.assertGreaterEqual(stats["batched_instances"], 60)
        self.assertGreaterEqual(stats["batches"], 1)
        # Batching collapses the 61 small groups' draws per pass.
        self.assertLess(stats["draw_calls"] * 3, unbatched["draw_calls"])
        self.assertEqual(steady["allocations"], 0)
        self.assertEqual(steady["upload_bytes"], 0)

    def test_culling_disabled_same_pixels(self):
        scene, camera = self.build_scene()
        with inst.InstancedRenderer(320, 180, culling=True) as r:
            culled = r.render(scene, camera)
        with inst.InstancedRenderer(320, 180, culling=False) as r:
            full = r.render(scene, camera)
            self.assertEqual(r.last_stats["culled_main"], 0)
        diff = np.abs(culled.astype(int) - full.astype(int))
        self.assertLessEqual(int(diff.max()), 1)


if __name__ == "__main__":
    unittest.main()
