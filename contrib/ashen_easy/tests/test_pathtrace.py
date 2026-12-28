"""Tests for contrib/ashen_easy/pathtrace.py. Run from anywhere:

    python contrib/ashen_easy/tests/test_pathtrace.py
    # or: python -m unittest discover -s contrib/ashen_easy/tests -p test_pathtrace.py

The module is loaded by file path on purpose: pathtrace is stdlib-only and
must stay usable without importing the rest of ashen_easy / Ashen Core.
Renders here are tiny (<=48x27, few spp) so the suite stays fast.
"""
import importlib.util
import math
import os
import random
import struct
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    "pathtrace", os.path.join(_HERE, "..", "pathtrace.py"))
pt = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("pathtrace", pt)  # dataclasses look the module up
_SPEC.loader.exec_module(pt)


def many_spheres(count=60, seed=7):
    rng = random.Random(seed)
    return [pt.Sphere((rng.uniform(-6, 6), rng.uniform(0, 10),
                       rng.uniform(0.3, 3.5)),
                      rng.uniform(0.25, 0.9),
                      pt.Material((rng.random(), rng.random(), rng.random())))
            for _ in range(count)]


class TestGeometry(unittest.TestCase):
    def test_sphere_hit_and_miss(self):
        scene = pt.Scene(spheres=[pt.Sphere((0, 0, 1), 1.0)])
        hit = scene.intersect((0, -5, 1), (0, 1, 0))
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.t, 4.0)
        self.assertAlmostEqual(hit.point[1], -1.0)
        self.assertEqual(hit.normal, (0.0, -1.0, 0.0))
        self.assertTrue(hit.front_face)
        self.assertIsNone(scene.intersect((3, -5, 1), (0, 1, 0)))
        self.assertIsNone(scene.intersect((0, -5, 1), (0, -1, 0)))

    def test_ray_inside_sphere_hits_far_side(self):
        scene = pt.Scene(spheres=[pt.Sphere((0, 0, 0), 2.0)])
        hit = scene.intersect((0, 0, 0), (1, 0, 0))
        self.assertAlmostEqual(hit.t, 2.0)
        self.assertFalse(hit.front_face)
        self.assertEqual(hit.normal, (-1.0, 0.0, 0.0))  # flipped to face ray

    def test_plane_hit_parallel_miss_and_checker(self):
        floor = pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material((1, 1, 1)), checker=((0, 0, 0), 1.0))
        scene = pt.Scene(planes=[floor])
        hit = scene.intersect((0.2, 0.2, 3), (0, 0, -1))
        self.assertAlmostEqual(hit.t, 3.0)
        self.assertEqual(hit.albedo, (1.0, 1.0, 1.0))
        other = scene.intersect((1.2, 0.2, 3), (0, 0, -1))
        self.assertEqual(other.albedo, (0.0, 0.0, 0.0))  # next cell flips
        self.assertIsNone(scene.intersect((0, 0, 3), (1, 0, 0)))  # parallel

    def test_nearest_object_wins(self):
        scene = pt.Scene(spheres=[pt.Sphere((0, 3, 1), 1.0),
                                  pt.Sphere((0, 0, 1), 1.0)])
        hit = scene.intersect((0, -5, 1), (0, 1, 0))
        self.assertAlmostEqual(hit.t, 4.0)

    def test_shadow_occlusion(self):
        scene = pt.Scene(spheres=[pt.Sphere((0, 0, 1), 1.0)],
                         planes=[pt.Plane()])
        self.assertTrue(scene.occluded((0, 0, 0.01), (0, 0, 1)))
        self.assertFalse(scene.occluded((3, 0, 0.01), (0, 0, 1)))


class TestBVH(unittest.TestCase):
    def test_bvh_matches_brute_force(self):
        spheres = many_spheres()
        brute = pt.Scene(spheres=spheres, use_bvh=False)
        fast = pt.Scene(spheres=spheres, use_bvh=True)
        rng = random.Random(3)
        hits = 0
        for _ in range(300):
            origin = (rng.uniform(-6, 6), -8.0, rng.uniform(0, 4))
            direction = (rng.uniform(-0.4, 0.4), 1.0, rng.uniform(-0.3, 0.3))
            a = brute.intersect(origin, direction)
            b = fast.intersect(origin, direction)
            self.assertEqual(a is None, b is None)
            if a is not None:
                hits += 1
                self.assertAlmostEqual(a.t, b.t, places=9)
                self.assertEqual(a.point, b.point)
        self.assertGreater(hits, 50)  # the comparison actually exercised hits

    def test_bvh_structure_and_auto_threshold(self):
        bvh = pt.BVH(many_spheres(64))
        self.assertGreater(len(bvh.nodes), 1)
        self.assertEqual(sorted(bvh.order), list(range(64)))
        self.assertFalse(pt.Scene(spheres=many_spheres(3)).use_bvh)
        self.assertTrue(pt.Scene(spheres=many_spheres(20)).use_bvh)
        self.assertEqual(pt.BVH([]).nodes, [])


class TestMaterialsAndShading(unittest.TestCase):
    def test_hex_albedo_converts_to_linear(self):
        mat = pt.Material("#ffffff")
        self.assertEqual(mat.albedo, (1.0, 1.0, 1.0))
        red = pt.Material("#ff0000")
        self.assertEqual(red.albedo, (1.0, 0.0, 0.0))
        mid = pt.Material("#808080").albedo[0]
        self.assertLess(mid, 0.5)  # sRGB 0.5 -> linear ~0.22

    def test_fresnel_rises_at_grazing_angles(self):
        head_on = pt.fresnel_schlick(1.0, 0.04)
        grazing = pt.fresnel_schlick(0.0, 0.04)
        self.assertAlmostEqual(head_on, 0.04)
        self.assertAlmostEqual(grazing, 1.0)
        rgb = pt.fresnel_schlick(0.5, (0.9, 0.6, 0.2))
        self.assertTrue(all(0.0 < c < 1.0 for c in rgb))

    def test_ggx_peaks_when_aligned_and_sharpens_with_smoothness(self):
        self.assertGreater(pt.ggx_distribution(1.0, 0.2),
                           pt.ggx_distribution(0.7, 0.2))
        self.assertGreater(pt.ggx_distribution(1.0, 0.1),
                           pt.ggx_distribution(1.0, 0.9))


class TestRender(unittest.TestCase):
    def small(self, scene=None, **kw):
        kw.setdefault("width", 32)
        kw.setdefault("height", 18)
        kw.setdefault("spp", 4)
        return pt.render(scene or pt.default_scene(), pt.Camera(), **kw)

    def test_render_shape_finite_and_timed(self):
        img = self.small()
        self.assertEqual(len(img.pixels), 32 * 18)
        self.assertTrue(all(math.isfinite(c) and c >= 0.0
                            for px in img.pixels for c in px))
        self.assertGreater(img.elapsed_ms, 0.0)
        self.assertGreater(img.rays, 32 * 18 * 4)
        self.assertGreater(img.rays_per_second, 0.0)
        # Not a blank frame: real brightness variation across the image.
        lums = [sum(px) for px in img.pixels]
        self.assertGreater(max(lums) - min(lums), 0.2)

    def test_deterministic_per_seed(self):
        a = self.small(seed=5)
        b = self.small(seed=5)
        c = self.small(seed=6)
        self.assertEqual(a.pixels, b.pixels)
        self.assertNotEqual(a.pixels, c.pixels)

    def test_empty_scene_is_sky_gradient(self):
        img = pt.render(pt.Scene(), pt.Camera(eye=(0, -5, 1),
                                              target=(0, 0, 1)),
                        width=8, height=16, spp=2, max_depth=0)
        top, bottom = img.pixel(4, 0), img.pixel(4, 15)
        # Zenith is deeper blue than the pale horizon: less red, bluer ratio.
        self.assertLess(top[0], bottom[0])
        self.assertGreater(top[2] / top[0], bottom[2] / bottom[0])

    def test_emissive_sphere_glows(self):
        scene = pt.Scene(
            spheres=[pt.Sphere((0, 0, 1), 1.0,
                               pt.Material("#ffffff",
                                           emission=(4.0, 4.0, 4.0)))],
            sun_power=0.0)
        img = pt.render(scene, pt.Camera(eye=(0, -5, 1), target=(0, 0, 1)),
                        width=16, height=16, spp=4)
        self.assertGreater(sum(img.pixel(8, 8)), 3.0)   # centre = lamp
        self.assertLess(sum(img.pixel(0, 0)), 3.0)      # corner = sky

    def test_sphere_casts_shadow_on_floor(self):
        # Sun straight overhead, no sky bounce (depth 0): floor under the
        # sphere must be darker than open floor beside it.
        scene = pt.Scene(spheres=[pt.Sphere((0, 0, 1.5), 1.0)],
                         planes=[pt.Plane(material=pt.Material((0.9, 0.9, 0.9)))],
                         sun_direction=(0, 0, 1), sun_power=3.0)
        img = pt.render(scene, pt.Camera(eye=(0, -6, 6), target=(0, 0.8, 0)),
                        width=33, height=33, spp=8, max_depth=0, seed=2)
        centre_column = [sum(img.pixel(16, y)) for y in range(33)]
        side_column = [sum(img.pixel(2, y)) for y in range(33)]
        self.assertLess(min(centre_column), min(side_column) * 0.6)

    def test_benchmark_reports_ms(self):
        result = pt.benchmark(width=24, height=14, spp=2)
        self.assertGreater(result["elapsed_ms"], 0.0)
        self.assertEqual(result["width"], 24)
        self.assertGreater(result["rays"], 0)
        self.assertGreater(result["rays_per_second"], 0)


class TestDenoiseAndPng(unittest.TestCase):
    def test_denoise_reduces_noise_on_flat_area(self):
        rng = random.Random(9)
        noisy = [(0.5 + rng.uniform(-0.3, 0.3),) * 3 for _ in range(20 * 20)]
        cleaned = pt.denoise(noisy, 20, 20)
        def variance(px):
            mean = sum(p[0] for p in px) / len(px)
            return sum((p[0] - mean) ** 2 for p in px) / len(px)
        self.assertLess(variance(cleaned), variance(noisy) * 0.5)
        self.assertEqual(len(cleaned), len(noisy))

    def test_denoise_preserves_hard_edge_and_zero_strength(self):
        pixels = [(0.0, 0.0, 0.0) if x < 5 else (1.0, 1.0, 1.0)
                  for _y in range(10) for x in range(10)]
        cleaned = pt.denoise(pixels, 10, 10)
        self.assertLess(cleaned[4][0], 0.1)    # last black column stays dark
        self.assertGreater(cleaned[5][0], 0.9)  # first white column stays bright
        self.assertEqual(pt.denoise(pixels, 10, 10, strength=0), pixels)

    def test_save_png_writes_valid_header(self):
        img = pt.render(pt.default_scene(), pt.Camera(),
                        width=24, height=14, spp=2, denoise_image=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "proof", "pathtrace.png")
            pt.save_png(img, path)  # creates the folder too
            with open(path, "rb") as fh:
                data = fh.read()
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(data[12:16], b"IHDR")
        width, height = struct.unpack(">II", data[16:24])
        self.assertEqual((width, height), (24, 14))
        self.assertGreater(len(data), 100)


class TestValidation(unittest.TestCase):
    def assertFix(self, fn, *needles):
        with self.assertRaises(ValueError) as ctx:
            fn()
        for needle in needles:
            self.assertIn(needle, str(ctx.exception))

    def test_bad_geometry_and_material(self):
        self.assertFix(lambda: pt.Sphere((0, 0, 1), 0), "radius", "positive")
        self.assertFix(lambda: pt.Sphere((0, 0), 1), "three")
        self.assertFix(lambda: pt.Plane(normal=(0, 0, 0)), "non-zero")
        self.assertFix(lambda: pt.Material("#xyz"), "#c0392b")
        self.assertFix(lambda: pt.Material((2, 0, 0)), "0..1", "emission")
        self.assertFix(lambda: pt.Material(roughness=2), "roughness", "0..1")
        self.assertFix(lambda: pt.Scene(spheres=["ball"]), "Sphere")

    def test_bad_camera_and_render_args(self):
        self.assertFix(lambda: pt.Camera(eye=(0, 0, 0), target=(0, 0, 0)),
                       "same point")
        self.assertFix(lambda: pt.Camera(fov_deg=200), "fov_deg")
        scene, cam = pt.default_scene(), pt.Camera()
        self.assertFix(lambda: pt.render(scene, cam, width=0), "width=192")
        self.assertFix(lambda: pt.render(scene, cam, spp=0), "spp=16")
        self.assertFix(lambda: pt.render("scene", cam), "Scene and a Camera")
        self.assertFix(lambda: pt.save_png(pt.Image(1, 1, [(0, 0, 0)]), "x.jpg"),
                       ".png")
        self.assertFix(lambda: pt.denoise([(0, 0, 0)], 4, 4), "expected 16")


class TestTriangles(unittest.TestCase):
    def tri(self, **kw):
        # Right triangle in z=0 plane, winding normal +Z.
        return pt.Triangle((-1, -1, 0), (1, -1, 0), (0, 1, 0), **kw)

    def test_hit_miss_barycentric_and_backface(self):
        scene = pt.Scene(triangles=[self.tri()])
        hit = scene.intersect((0, -0.333, 3), (0, 0, -1))  # near centroid
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.t, 3.0)
        self.assertEqual(hit.normal, (0.0, 0.0, 1.0))
        self.assertTrue(hit.front_face)
        self.assertAlmostEqual(sum(hit.barycentric), 1.0)
        self.assertTrue(all(0.0 <= w <= 1.0 for w in hit.barycentric))
        self.assertIsInstance(hit.primitive, pt.Triangle)
        self.assertIsNone(scene.intersect((2, 2, 3), (0, 0, -1)))   # outside
        self.assertIsNone(scene.intersect((0, 0, 3), (1, 0, 0)))     # parallel
        self.assertIsNone(scene.intersect((0, 0, -3), (0, 0, -1)))   # behind
        # Double-sided (default): back face hits with flipped normal.
        back = scene.intersect((0, 0, -3), (0, 0, 1))
        self.assertIsNotNone(back)
        self.assertFalse(back.front_face)
        self.assertEqual(back.normal, (0.0, 0.0, -1.0))
        # Single-sided culls it.
        single = pt.Scene(triangles=[self.tri(double_sided=False)])
        self.assertIsNone(single.intersect((0, 0, -3), (0, 0, 1)))
        self.assertIsNotNone(single.intersect((0, 0, 3), (0, 0, -1)))

    def test_smooth_normal_and_uv_interpolation(self):
        tri = self.tri(normals=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                       uvs=((0, 0), (1, 0), (0, 1)))
        hit = pt.Scene(triangles=[tri]).intersect((0, -1, 3), (0, 0, -1))
        # Point is midpoint of v0-v1: barycentric (0.5, 0.5, 0).
        self.assertAlmostEqual(hit.barycentric[0], 0.5)
        self.assertAlmostEqual(hit.barycentric[1], 0.5)
        self.assertAlmostEqual(hit.uv[0], 0.5)
        self.assertAlmostEqual(hit.uv[1], 0.0)
        inv = 1.0 / math.sqrt(2.0)
        self.assertAlmostEqual(hit.normal[0], inv)
        self.assertAlmostEqual(hit.normal[1], inv)
        self.assertAlmostEqual(hit.normal[2], 0.0)


class TestTriangleMesh(unittest.TestCase):
    def test_quad_fan_box_and_uv_sphere(self):
        quad = pt.TriangleMesh([(-1, -1, 0), (1, -1, 0), (1, 1, 0),
                                (-1, 1, 0)], [(0, 1, 2, 3)])
        self.assertEqual(quad.triangle_count, 2)  # fan split
        box = pt.box_mesh((0, 0, 0.5), (1, 1, 1))
        self.assertEqual(box.triangle_count, 12)
        scene = pt.Scene(meshes=[box])
        for origin, direction, normal in [
                ((0, -5, 0.5), (0, 1, 0), (0, -1, 0)),
                ((0, 5, 0.5), (0, -1, 0), (0, 1, 0)),
                ((0, 0, 5), (0, 0, -1), (0, 0, 1)),
                ((0, 0, -5), (0, 0, 1), (0, 0, -1)),
                ((-5, 0, 0.5), (1, 0, 0), (-1, 0, 0)),
                ((5, 0, 0.5), (-1, 0, 0), (1, 0, 0))]:
            hit = scene.intersect(origin, direction)
            self.assertIsNotNone(hit, origin)
            self.assertTrue(hit.front_face, origin)  # outward winding
            self.assertEqual(tuple(round(c) for c in hit.normal), normal)
        # Inside a single-sided box: far wall is a back face -> no hit.
        inside = pt.Scene(meshes=[pt.box_mesh((0, 0, 0.5), (1, 1, 1),
                                              double_sided=False)])
        self.assertIsNone(inside.intersect((0, 0, 0.5), (0, 1, 0)))
        ball = pt.uv_sphere_mesh((0, 0, 1), 1.0, segments=16, rings=8)
        self.assertGreater(ball.triangle_count, 100)
        hit = pt.Scene(meshes=[ball]).intersect((0, -5, 1), (0, 1, 0))
        self.assertAlmostEqual(hit.t, 4.0, places=5)
        self.assertTrue(hit.front_face)
        self.assertAlmostEqual(hit.normal[1], -1.0, places=5)

    def test_smooth_normals_translated_scaled(self):
        ball = pt.uv_sphere_mesh((0, 0, 0), 1.0, segments=8, rings=4)
        flat = pt.TriangleMesh(ball.vertices, ball.faces)  # no normals
        self.assertIsNone(flat.triangles()[0].normals)
        smooth = pt.TriangleMesh(ball.vertices, ball.faces, smooth=True)
        self.assertIsNotNone(smooth.triangles()[0].normals)
        moved = pt.box_mesh((0, 0, 0.5), (1, 1, 1)).translated((3, 0, 0))
        self.assertEqual(moved.bounds[0][0], 2.5)
        big = pt.box_mesh((0, 0, 0), (1, 1, 1)).scaled(2.0)
        self.assertEqual(big.bounds, ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))

    def test_from_model_duck_and_real_obj(self):
        class FakeModel:  # formats.Model / MeshData / IndexedMesh shape
            vertices = [(-1, -1, 0), (1, -1, 0), (0, 1, 0)]
            faces = [(0, 1, 2)]
            normals = [(0, 0, 1)] * 3
            uvs = [(0, 0), (1, 0), (0, 1)]
            name = "fake"
        mesh = pt.TriangleMesh.from_model(FakeModel(), material="#ff0000")
        self.assertEqual(mesh.name, "fake")
        hit = pt.Scene(meshes=[mesh]).intersect((0, 0, 3), (0, 0, -1))
        self.assertEqual(hit.albedo, (1.0, 0.0, 0.0))
        self.assertIsNotNone(mesh.triangles()[0].normals)
        # Real integration: formats.load_model on an OBJ file.
        spec = importlib.util.spec_from_file_location(
            "ashen_easy_formats", os.path.join(_HERE, "..", "formats.py"))
        formats = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("ashen_easy_formats", formats)
        spec.loader.exec_module(formats)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tri.obj")
            with open(path, "w") as fh:
                fh.write("v -1 -1 0\nv 1 -1 0\nv 0 1 0\n"
                         "vn 0 0 1\nvt 0 0\nvt 1 0\nvt 0 1\n"
                         "f 1/1/1 2/2/1 3/3/1\n")
            model = formats.load_model(path)
        mesh = pt.TriangleMesh.from_model(model, material=(0.2, 0.4, 0.6))
        self.assertEqual(mesh.triangle_count, 1)
        self.assertIsNotNone(pt.Scene(meshes=[mesh])
                             .intersect((0, 0, 3), (0, 0, -1)))

    def test_mesh_validation(self):
        with self.assertRaises(ValueError):  # degenerate triangle
            pt.Triangle((0, 0, 0), (1, 0, 0), (2, 0, 0))
        with self.assertRaises(ValueError):  # face index out of range
            pt.TriangleMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 9)])
        with self.assertRaises(ValueError):  # normals length mismatch
            pt.TriangleMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)],
                            normals=[(0, 0, 1)])
        with self.assertRaises(ValueError):  # scene meshes wrong type
            pt.Scene(meshes=["teapot"])
        with self.assertRaises(ValueError):  # skeleton-only model
            class Skeleton:
                vertices, faces, name = [(0, 0, 0)], [], "bones"
            pt.TriangleMesh.from_model(Skeleton())


class TestMeshBVH(unittest.TestCase):
    def test_mixed_bvh_matches_brute_force(self):
        meshes = [pt.uv_sphere_mesh((0, 2, 1), 1.0, segments=24, rings=12),
                  pt.box_mesh((-2, 3, 0.5), (1, 1, 1))]
        spheres = many_spheres(20)
        brute = pt.Scene(spheres=spheres, meshes=meshes, use_bvh=False)
        fast = pt.Scene(spheres=spheres, meshes=meshes, use_bvh=True)
        self.assertEqual(len(fast.primitives),
                         20 + sum(m.triangle_count for m in meshes))
        self.assertGreater(len(fast.bvh.nodes), 1)
        rng = random.Random(11)
        hits = tri_hits = 0
        for _ in range(300):
            origin = (rng.uniform(-4, 4), -6.0, rng.uniform(0, 3))
            direction = (rng.uniform(-0.3, 0.3), 1.0, rng.uniform(-0.2, 0.2))
            a, b = brute.intersect(origin, direction), \
                fast.intersect(origin, direction)
            self.assertEqual(a is None, b is None)
            self.assertEqual(brute.occluded(origin, direction),
                             fast.occluded(origin, direction))
            if a is not None:
                hits += 1
                tri_hits += isinstance(a.primitive, pt.Triangle)
                self.assertAlmostEqual(a.t, b.t, places=9)
                self.assertEqual(a.point, b.point)
        self.assertGreater(hits, 50)
        self.assertGreater(tri_hits, 10)  # triangles really were hit
        # Auto-BVH counts triangles, not just spheres.
        self.assertTrue(pt.Scene(meshes=meshes).use_bvh)
        self.assertTrue(pt.Scene(meshes=[pt.box_mesh()]).use_bvh)  # 12 tris

    def test_benchmark_bvh_speedup_and_match(self):
        mesh = pt.uv_sphere_mesh((0, 0, 1), 1.0, segments=24, rings=12)
        result = pt.benchmark_bvh(mesh, ray_count=200, repeats=1, seed=4)
        self.assertTrue(result["hits_match"])
        self.assertEqual(result["triangles"], mesh.triangle_count)
        self.assertGreater(result["hits"], 50)
        self.assertGreater(result["speedup"], 1.5)
        self.assertGreater(result["bvh_rays_per_second"],
                           result["brute_rays_per_second"])

    def test_mesh_shadow_and_render(self):
        scene = pt.Scene(meshes=[pt.box_mesh((0, 0, 1.5), (1.4, 1.4, 1.4))],
                         planes=[pt.Plane(material=pt.Material((0.9,) * 3))],
                         sun_direction=(0, 0, 1), sun_power=3.0)
        self.assertTrue(scene.occluded((0, 0, 0.01), (0, 0, 1)))
        self.assertFalse(scene.occluded((3, 0, 0.01), (0, 0, 1)))
        img = pt.render(pt.mesh_scene(), pt.Camera(),
                        width=32, height=18, spp=4, seed=2)
        self.assertTrue(all(math.isfinite(c) and c >= 0.0
                            for px in img.pixels for c in px))
        lums = [sum(px) for px in img.pixels]
        self.assertGreater(max(lums) - min(lums), 0.2)  # not blank
        bench = pt.benchmark(pt.mesh_scene(), width=16, height=9, spp=2)
        self.assertGreater(bench["triangles"], 2000)
        self.assertEqual(bench["meshes"], 2)
        self.assertTrue(bench["use_bvh"])


class TestGlassIor(unittest.TestCase):
    def test_fresnel_dielectric_exact_values(self):
        # Normal incidence air->glass is exactly ((1-1.5)/(1+1.5))^2.
        self.assertAlmostEqual(pt.fresnel_dielectric(1.0, 1.0, 1.5), 0.04)
        self.assertAlmostEqual(pt.fresnel_dielectric(1.0, 1.5, 1.0), 0.04)
        # Grazing -> total reflection; inside glass past critical angle
        # (asin(1/1.5)=41.8deg, cos=0.745) -> TIR = 1.
        self.assertGreater(pt.fresnel_dielectric(0.01, 1.0, 1.5), 0.9)
        self.assertEqual(pt.fresnel_dielectric(0.5, 1.5, 1.0), 1.0)
        self.assertLess(pt.fresnel_dielectric(0.9, 1.5, 1.0), 0.1)

    def test_refract_snell_and_tir(self):
        # 45deg incidence air->glass bends toward the normal:
        # sin(theta_t) = sin(45)/1.5.
        d = pt._norm((1.0, 0.0, -1.0))
        out = pt.refract_direction(d, (0.0, 0.0, 1.0), 1.0 / 1.5)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(abs(out[0]), math.sin(math.radians(45)) / 1.5,
                               places=6)
        self.assertLess(out[2], 0.0)  # keeps travelling downward
        # Inside glass at 60deg from normal: past critical, TIR.
        d2 = pt._norm((math.sqrt(3.0), 0.0, 1.0))  # 60deg, heading up-out
        self.assertIsNone(pt.refract_direction(d2, (0.0, 0.0, -1.0), 1.5))
        # Normal incidence passes straight through.
        straight = pt.refract_direction((0, 0, -1), (0, 0, 1), 1 / 1.5)
        self.assertAlmostEqual(straight[2], -1.0, places=9)

    def test_glass_material_validation(self):
        glass = pt.Material.glass("#a8d8b9", ior=1.45)
        self.assertEqual(glass.transmission, 1.0)
        self.assertEqual(glass.ior, 1.45)
        with self.assertRaises(ValueError):
            pt.Material(transmission=1.5)
        with self.assertRaises(ValueError):
            pt.Material(ior=0.5)
        with self.assertRaises(ValueError):
            pt.Material(absorption=(-1, 0, 0))

    def test_glass_shadow_is_tinted_not_black(self):
        scene = pt.Scene(spheres=[
            pt.Sphere((0, 0, 1.5), 1.0, pt.Material.glass("#7fc8a9"))])
        shadow = scene._shadow_transmittance((0, 0, 0.01), (0, 0, 1))
        self.assertGreater(max(shadow), 0.05)   # light gets through
        self.assertLess(max(shadow), 0.95)      # but attenuated
        self.assertGreater(shadow[1], shadow[0])  # green tint survives
        # caustics=False: glass blocks fully.
        self.assertEqual(scene._shadow_transmittance(
            (0, 0, 0.01), (0, 0, 1), caustics=False), (0.0, 0.0, 0.0))
        opaque = pt.Scene(spheres=[pt.Sphere((0, 0, 1.5), 1.0)])
        self.assertEqual(opaque._shadow_transmittance(
            (0, 0, 0.01), (0, 0, 1)), (0.0, 0.0, 0.0))
        self.assertEqual(opaque._shadow_transmittance(
            (5, 0, 0.01), (0, 0, 1)), (1.0, 1.0, 1.0))


class TestMis(unittest.TestCase):
    def test_mis_weight_power_heuristic(self):
        for a, b in ((0.1, 0.3), (1.0, 1.0), (2.5, 0.01), (0.0, 0.5)):
            self.assertAlmostEqual(pt.mis_weight(a, b) + pt.mis_weight(b, a),
                                   1.0)
        self.assertEqual(pt.mis_weight(0.0, 0.0), 0.0)
        self.assertGreater(pt.mis_weight(1.0, 0.1), 0.98)

    def test_emissive_spheres_registered_as_lights(self):
        scene = pt.Scene(spheres=[
            pt.Sphere((0, 0, 2), 0.3,
                      pt.Material("#ffffff", emission=(5, 5, 5))),
            pt.Sphere((1, 0, 1), 0.5)])
        self.assertEqual(len(scene.lights), 1)
        # Light pdf from below the lamp is positive and finite.
        hit = scene.intersect((0, 0, 0), (0, 0, 1))
        self.assertGreater(scene._light_pdf((0, 0, 0), hit), 0.0)


class TestVolumetrics(unittest.TestCase):
    def test_hg_phase_normalised_and_forward(self):
        # Numeric integral over the sphere ~= 1 for several g.
        for g in (-0.5, 0.0, 0.35, 0.8):
            total, steps = 0.0, 4000
            for i in range(steps):
                cos_theta = -1.0 + 2.0 * (i + 0.5) / steps
                total += pt.hg_phase(cos_theta, g) * 2.0 / steps
            self.assertAlmostEqual(total * 2.0 * math.pi, 1.0, places=2)
        self.assertGreater(pt.hg_phase(1.0, 0.6), pt.hg_phase(-1.0, 0.6))
        self.assertAlmostEqual(pt.hg_phase(0.3, 0.0), 1.0 / (4 * math.pi))

    def test_medium_validation_and_segment(self):
        with self.assertRaises(ValueError):
            pt.Medium(density=-1)
        with self.assertRaises(ValueError):
            pt.Medium(anisotropy=2)
        with self.assertRaises(ValueError):
            pt.Medium(box=((1, 1, 1), (0, 2, 2)))
        medium = pt.Medium(density=0.1, box=((-1, -1, 0), (1, 1, 2)))
        self.assertEqual(medium.segment((0, -5, 1), (0, 1, 0), 100.0),
                         (4.0, 6.0))
        self.assertEqual(medium.segment((5, -5, 1), (0, 1, 0), 100.0),
                         (0.0, 0.0))


class TestAdaptiveAndPsnr(unittest.TestCase):
    def test_psnr_identical_and_known(self):
        img = pt.Image(2, 1, [(0.5, 0.5, 0.5), (0.0, 0.0, 0.0)])
        self.assertEqual(pt.psnr(img, img), math.inf)
        self.assertEqual(pt.mse(img, img), 0.0)
        other = pt.Image(2, 1, [(0.5, 0.5, 0.5), (1.0, 1.0, 1.0)])
        self.assertGreater(pt.mse(img, other), 0.0)
        self.assertLess(pt.psnr(img, other), 20.0)
        with self.assertRaises(ValueError):
            pt.psnr(img, pt.Image(1, 1, [(0, 0, 0)]))

    def test_adaptive_spends_less_on_flat_sky(self):
        img = pt.render(pt.Scene(), pt.Camera(eye=(0, -5, 1),
                                              target=(0, 0, 1)),
                        width=16, height=16, spp=128, max_depth=2,
                        adaptive=True, adaptive_threshold=0.02, seed=3)
        self.assertLess(img.mean_spp, 32)          # << 128 cap
        self.assertGreaterEqual(min(img.sample_counts), 8)
        again = pt.render(pt.Scene(), pt.Camera(eye=(0, -5, 1),
                                                target=(0, 0, 1)),
                          width=16, height=16, spp=128, max_depth=2,
                          adaptive=True, adaptive_threshold=0.02, seed=3)
        self.assertEqual(img.pixels, again.pixels)  # deterministic
        self.assertEqual(img.sample_counts, again.sample_counts)

    def test_workers_bit_identical(self):
        one = pt.render(pt.default_scene(), pt.Camera(),
                        width=32, height=18, spp=4, seed=5)
        many = pt.render(pt.default_scene(), pt.Camera(),
                         width=32, height=18, spp=4, seed=5, workers=2)
        self.assertEqual(one.pixels, many.pixels)
        self.assertEqual(one.sample_counts, many.sample_counts)

    def test_render_toggle_validation(self):
        with self.assertRaises(ValueError):
            pt.render(pt.default_scene(), pt.Camera(), workers=0)
        with self.assertRaises(ValueError):
            pt.render(pt.default_scene(), pt.Camera(),
                      adaptive=True, adaptive_threshold=0)


class TestAdvancedRenders(unittest.TestCase):
    """Render-level proofs. Small frames, workers=2 (bit-identical to 1),
    fixed seeds; margins set from measured values with room to spare."""

    def test_glass_sees_red_ball_behind_it(self):
        def scene(mat):
            return pt.Scene(
                spheres=[pt.Sphere((0, -1.2, 1), 0.8, mat),
                         pt.Sphere((0, 1.2, 1), 0.9,
                                   pt.Material("#c0392b", roughness=0.9))],
                planes=[pt.Plane(material=pt.Material((0.7, 0.7, 0.7)))])
        cam = pt.Camera(eye=(0, -6, 1.6), target=(0, 0, 1))
        glass = pt.render(scene(pt.Material.glass()), cam, width=33,
                          height=33, spp=24, max_depth=6, workers=2,
                          backend="python")
        opaque = pt.render(scene(pt.Material((0.9, 0.9, 0.9))), cam,
                           width=33, height=33, spp=24, max_depth=6,
                           workers=2, backend="python")
        # Through glass the centre is the red ball (R >> G); the opaque
        # ball centre reflects sky (B > R), no red. Measured at 32 spp:
        # glass (0.32,0.08,0.09), opaque (0.66,0.82,0.99).
        g, o = glass.pixel(16, 16), opaque.pixel(16, 16)
        self.assertGreater(g[0], g[1] * 2.0)
        self.assertLess(o[0], o[2])

    def test_caustics_brighten_floor(self):
        cam = pt.Camera(eye=(3.0, -4.8, 2.2), target=(0, 0, 0.85),
                        fov_deg=42)
        floor = {}
        for caustics in (True, False):
            img = pt.render(pt.advanced_scene(), cam, width=64, height=36,
                            spp=48, max_depth=6, seed=3, workers=2, backend="python",
                            caustics=caustics)
            vals = [sum(img.pixel(x, y)) for y in range(24, 36)
                    for x in range(64)]
            floor[caustics] = sum(vals) / len(vals)
        # Measured at 80x45/48spp: floor mean 1.058 on vs 0.922 off.
        self.assertGreater(floor[True], floor[False] * 1.08)

    def test_mis_beats_no_mis_psnr_at_equal_spp(self):
        # Dark room, lamp is the only real light: bounce-only sampling
        # almost never finds it, MIS next-event estimation does.
        scene = pt.Scene(
            spheres=[pt.Sphere((0, 0, 2.2), 0.25,
                               pt.Material("#ffffff",
                                           emission=(8, 7, 6))),
                     pt.Sphere((-1, 0, 0.6), 0.6,
                               pt.Material("#2e5f8a", roughness=0.7))],
            planes=[pt.Plane(material=pt.Material((0.75, 0.75, 0.75)))],
            sun_power=0.0, sky_horizon=(0.01, 0.01, 0.02),
            sky_zenith=(0.0, 0.0, 0.01))
        cam = pt.Camera(eye=(3.4, -5, 2.6), target=(0, 0, 0.8))
        reference = pt.render(scene, cam, width=48, height=27, spp=256,
                              max_depth=5, seed=99, workers=2,
                              backend="python")
        scores = {}
        for mis in (True, False):
            img = pt.render(scene, cam, width=48, height=27, spp=16,
                            max_depth=5, seed=7, workers=2, mis=mis,
                            backend="python")
            scores[mis] = pt.psnr(img, reference)
        # Measured at 64x36, ref 512: MIS 18.5 dB vs no-MIS 15.5 dB,
        # and MIS mean brightness matches the reference (0.217 vs
        # 0.212) while no-MIS underestimates it (0.179).
        self.assertGreater(scores[True], scores[False] + 1.5)

    def test_adaptive_spends_where_noise_is(self):
        cam = pt.Camera(eye=(3.0, -4.8, 2.2), target=(0, 0, 0.85),
                        fov_deg=42)
        img = pt.render(pt.advanced_scene(), cam, width=48, height=27,
                        spp=64, max_depth=6, seed=5, workers=2,
                        adaptive=True, adaptive_threshold=0.03,
                        backend="python")
        # Spend is uneven (flat areas stop at the minimum, caustic /
        # lamp pixels run long) and the mean is under the cap.
        # Measured at 80x45 cap256 threshold0.02: mean 190, min 8.
        self.assertLess(img.mean_spp, 64)
        self.assertEqual(min(img.sample_counts), 8)
        self.assertGreater(max(img.sample_counts), 32)

    def test_clamp_caps_firefly_samples(self):
        cam = pt.Camera(eye=(3.0, -4.8, 2.2), target=(0, 0, 0.85),
                        fov_deg=42)
        img = pt.render(pt.advanced_scene(), cam, width=32, height=18,
                        spp=16, max_depth=6, seed=7, workers=2, clamp=2.0,
                        backend="python")
        self.assertTrue(all(c <= 2.0 for px in img.pixels for c in px))
        with self.assertRaises(ValueError):
            pt.render(pt.default_scene(), pt.Camera(), clamp=-1)

    def test_volume_fog_inscatters_and_washes_contrast(self):
        def scene(medium):
            return pt.Scene(
                spheres=[pt.Sphere((0, 1, 1.2), 1.0,
                                   pt.Material("#c0392b", roughness=0.6))],
                planes=[pt.Plane(material=pt.Material((0.7, 0.7, 0.7)))],
                sun_direction=(0.3, -0.4, 1), medium=medium)
        cam = pt.Camera(eye=(0, -6, 1.6), target=(0, 0, 1))
        clear = pt.render(scene(None), cam, width=33, height=33, spp=24,
                          max_depth=5, seed=2, workers=2,
                          backend="python")
        foggy = pt.render(scene(pt.Medium(
            density=0.25, anisotropy=0.4, box=((-4, -4, 0), (4, 4, 4)))),
            cam, width=33, height=33, spp=24, max_depth=5, seed=2,
            workers=2, backend="python")
        mean = lambda img: sum(sum(p) for p in img.pixels) / len(img.pixels)
        # Measured at 32 spp: mean 2.04 clear -> 1.75 fog (extinction
        # wins over in-scatter at density 0.25), red centre desaturates
        # toward the fog colour (R/G 7.0 -> 1.2).
        self.assertLess(mean(foggy), mean(clear) * 0.95)
        self.assertLess(foggy.pixel(16, 14)[0] / max(foggy.pixel(16, 14)[1], 1e-6),
                        clear.pixel(16, 14)[0] / max(clear.pixel(16, 14)[1], 1e-6))



class TestRustBackend(unittest.TestCase):
    """Rust hot path (rust/ashen_pathtrace). Skipped when the shared
    library is not built; the Python backend must pass everything else
    in this file either way."""

    def setUp(self):
        if not pt.backend_info()["rust_available"]:
            self.skipTest("Rust library not built: "
                          + pt.backend_info()["build_hint"])

    def test_backend_info_and_scene_backend(self):
        info = pt.backend_info()
        self.assertTrue(info["rust_available"])
        self.assertEqual(info["rust_version"], 1)
        self.assertEqual(pt.Scene(backend="rust").backend, "rust")
        self.assertEqual(pt.Scene(backend="python").backend, "python")
        with self.assertRaises(ValueError):
            pt.Scene(backend="gpu")

    def test_rust_intersect_matches_python(self):
        scene = pt.mesh_scene()
        rng = random.Random(11)
        hits = 0
        for _ in range(300):
            origin = (rng.uniform(-4, 4), -6.0, rng.uniform(0, 3))
            direction = pt._norm((rng.uniform(-0.3, 0.3), 1.0,
                                  rng.uniform(-0.2, 0.2)))
            a = scene._intersect_python(origin, direction)
            b = scene._intersect(origin, direction)  # Rust
            self.assertEqual(a is None, b is None)
            self.assertEqual(scene.occluded(origin, direction),
                             pt.Scene(meshes=scene.meshes,
                                      spheres=scene.spheres,
                                      planes=scene.planes,
                                      backend="python")
                             .occluded(origin, direction))
            if a is not None:
                hits += 1
                self.assertAlmostEqual(a.t, b.t, places=9)
                self.assertEqual(a.point, b.point)
                self.assertEqual(type(a.primitive), type(b.primitive))
        self.assertGreater(hits, 50)

    def test_rust_render_matches_python_same_seed(self):
        # Same MT19937 stream + consumption order: pixels agree to
        # float rounding, except rare sun-disc edge flips, so compare
        # the mean and the bulk of pixels, not every pixel.
        for make in (pt.default_scene, pt.mesh_scene, pt.advanced_scene):
            scene = make()
            a = pt.render(scene, pt.Camera(), width=48, height=27, spp=16,
                          seed=5, backend="python")
            b = pt.render(scene, pt.Camera(), width=48, height=27, spp=16,
                          seed=5, backend="rust", threads=1)
            self.assertEqual(b.backend, "rust")
            self.assertEqual(a.rays, b.rays)
            diffs = sorted(max(abs(a.pixels[i][c] - b.pixels[i][c])
                               for c in range(3))
                           for i in range(len(a.pixels)))
            self.assertLess(diffs[len(diffs) // 2], 1e-9)   # median
            self.assertLess(diffs[int(len(diffs) * 0.99)], 1e-6)
            mean_a = sum(sum(px) for px in a.pixels) / len(a.pixels)
            mean_b = sum(sum(px) for px in b.pixels) / len(b.pixels)
            self.assertAlmostEqual(mean_a, mean_b, delta=0.1)  # disc flips

    def test_rust_threads_deterministic(self):
        scene = pt.mesh_scene()
        one = pt.render(scene, pt.Camera(), width=32, height=18, spp=4,
                        seed=5, backend="rust", threads=1)
        many = pt.render(scene, pt.Camera(), width=32, height=18, spp=4,
                         seed=5, backend="rust", threads=4)
        self.assertEqual(one.pixels, many.pixels)
        self.assertEqual(one.sample_counts, many.sample_counts)

    def test_explicit_rust_textured_scene_raises_auto_falls_back(self):
        class FakeTexture:
            width = height = 2
            def sample_linear(self, u, v):
                return (1.0, 0.5, 0.25)
        scene = pt.Scene(spheres=[pt.Sphere(
            (0, 0, 1), 1.0, pt.Material(texture=FakeTexture()))])
        with self.assertRaises(ValueError):
            pt.render(scene, pt.Camera(), width=8, height=8, spp=1,
                      backend="rust")
        img = pt.render(scene, pt.Camera(), width=8, height=8, spp=1)
        self.assertEqual(img.backend, "python")  # auto fallback, labelled

    def test_benchmark_rust_vs_python(self):
        result = pt.benchmark_rust_vs_python(width=32, height=18, spp=2,
                                             ray_count=300)
        self.assertTrue(result["intersect"]["hits_match"])
        self.assertGreater(result["intersect"]["speedup"], 3.0)
        self.assertGreater(
            result["render"]["rust_1_thread"]["speedup_vs_python"], 3.0)
        bvh = pt.benchmark_bvh(ray_count=300, repeats=1, backend="rust")
        self.assertTrue(bvh["hits_match"])
        self.assertEqual(bvh["backend"], "rust")
        self.assertGreater(bvh["speedup"], 1.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestRustAdvanced(unittest.TestCase):
    """SAH BVH / cone MIS / clamp / AOVs / batch / denoiser hook."""

    def setUp(self):
        info = pt.backend_info()
        if not info["rust_available"] or not info["rust_features"]:
            self.skipTest("advanced Rust build not present: "
                          + info["build_hint"])

    def test_features_and_bvh_stats(self):
        info = pt.backend_info()
        for feature in ("sah_bvh", "batch_intersect", "aovs", "clamp",
                        "cone_mis", "any_hit"):
            self.assertIn(feature, info["rust_features"])
        stats = pt.mesh_scene().bvh_stats()
        self.assertEqual(stats["backend"], "rust")
        self.assertEqual(stats["primitives"], 2221)
        self.assertGreater(stats["bvh_leaves"], 1)
        self.assertLessEqual(stats["bvh_max_depth"], 32)
        self.assertEqual(stats["use_bvh"], 1)

    def test_intersect_batch_matches_single(self):
        scene = pt.mesh_scene()
        rng = random.Random(7)
        rays = [((rng.uniform(-4, 4), -6.0, rng.uniform(0, 3)),
                 pt._norm((rng.uniform(-0.3, 0.3), 1.0,
                           rng.uniform(-0.2, 0.2))))
                for _ in range(400)]
        batch = scene.intersect_batch(rays, threads=1)
        single = [scene._intersect(o, d) for o, d in rays]
        self.assertEqual(len(batch), len(rays))
        for a, b in zip(batch, single):
            self.assertEqual(a is None, b is None)
            if a is not None:
                self.assertAlmostEqual(a.t, b.t, places=9)
        self.assertGreater(sum(h is not None for h in batch), 100)

    def test_cone_mis_pdf_and_parity(self):
        # _light_pdf is the cone solid-angle pdf, not uniform-area.
        lamp = pt.Sphere((0, 0, 1), 0.5,
                         pt.Material("#ffffff", emission=(4, 4, 4)))
        scene = pt.Scene(spheres=[lamp], backend="python")
        hit = scene.intersect((0, -4, 1), (0, 1, 0))
        cos_max = math.sqrt(1.0 - 0.25 / 16.0)
        want = 1.0 / (2.0 * math.pi * (1.0 - cos_max))
        self.assertAlmostEqual(scene._light_pdf((0, -4, 1), hit), want,
                               places=9)
        # Cone sampling keeps same-seed Rust/Python parity + ray count.
        scene = pt.default_scene()
        a = pt.render(scene, pt.Camera(), width=32, height=18, spp=8,
                      seed=5, backend="python")
        b = pt.render(scene, pt.Camera(), width=32, height=18, spp=8,
                      seed=5, backend="rust", threads=1)
        self.assertEqual(a.rays, b.rays)
        diffs = sorted(max(abs(a.pixels[i][c] - b.pixels[i][c])
                           for c in range(3))
                       for i in range(len(a.pixels)))
        self.assertLess(diffs[len(diffs) // 2], 1e-9)

    def test_clamp_runs_in_rust(self):
        img = pt.render(pt.advanced_scene(), pt.Camera(), width=32,
                        height=18, spp=8, seed=5, backend="rust",
                        clamp=1.0)
        self.assertEqual(img.backend, "rust")
        self.assertLessEqual(max(max(px) for px in img.pixels), 1.0)

    def test_render_aovs_rust_matches_python(self):
        scene = pt.default_scene()
        cam = pt.Camera()
        rust = pt.render_aovs(scene, cam, 48, 27, backend="rust")
        py = pt.render_aovs(scene, cam, 48, 27, backend="python")
        self.assertEqual(len(rust["depth"]), 48 * 27)
        for rd, pd in zip(rust["depth"], py["depth"]):
            self.assertEqual(math.isinf(rd), math.isinf(pd))
            if not math.isinf(rd):
                self.assertAlmostEqual(rd, pd, places=9)
        for ra, pa in zip(rust["albedo"], py["albedo"]):
            for c in range(3):
                self.assertAlmostEqual(ra[c], pa[c], places=9)

    def test_denoiser_hook_improves_psnr(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        cam = pt.Camera()
        noisy = pt.render(pt.default_scene(), cam, width=64, height=36,
                          spp=4, seed=3, backend="rust")
        clean = pt.render(pt.default_scene(), cam, width=64, height=36,
                          spp=4, seed=3, backend="rust",
                          denoiser="balanced")
        ref = pt.render(pt.default_scene(), cam, width=64, height=36,
                        spp=256, seed=99, backend="rust")
        self.assertEqual(clean.denoiser, "balanced")
        self.assertEqual(clean.backend, "rust")
        self.assertEqual(clean.rays, noisy.rays)
        self.assertGreater(pt.psnr(clean, ref), pt.psnr(noisy, ref) + 1.0)

    def test_denoiser_custom_hook_and_validation(self):
        seen = {}

        def hook(image, aovs):
            seen["aovs"] = sorted(aovs)
            return [(0.25, 0.5, 0.75)] * (image.width * image.height)

        img = pt.render(pt.default_scene(), pt.Camera(), width=16,
                        height=9, spp=1, seed=1, backend="rust",
                        denoiser=hook)
        self.assertEqual(img.denoiser, "custom")
        self.assertEqual(seen["aovs"], ["albedo", "depth", "normal"])
        self.assertEqual(img.pixel(0, 0), (0.25, 0.5, 0.75))
        with self.assertRaises(ValueError):
            pt.render(pt.default_scene(), pt.Camera(), denoiser="ultra")
        with self.assertRaises(ValueError):
            pt.render(pt.default_scene(), pt.Camera(), denoiser="fast",
                      denoise_image=True)
