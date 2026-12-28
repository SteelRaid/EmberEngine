"""Wave25 volumes: VDB density+temperature/transform/external hint,
volume boolean, marching-cubes truth. Small grids only (BistroClips
08:00 light). Run: python this file."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vdb_io
import volumes
import volumetrics
from vdb_io import UnsupportedVDBError, VDBGrid
from volumes import Volume


def hot_volume():
    v = Volume(size=(3.0, 2.0, 4.0), resolution=(12, 8, 16),
               origin=(-1.0, -0.5, 0.0))
    v.puff((0, 0, 2), radius=0.8, density=1.2, temperature=1400.0)
    return v


class TestVDBDensityTemperature(unittest.TestCase):
    def test_density_temperature_pair_roundtrip(self):
        v = hot_volume()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "hot.vdb"
            v.save_vdb(path)
            grids = vdb_io.read_vdb(path)
            self.assertEqual(sorted(grids), ["density", "temperature"])
            self.assertAlmostEqual(grids["temperature"].background,
                                   v.ambient, delta=0.01)
            self.assertAlmostEqual(
                max(grids["temperature"].voxels.values()), 1400.0)
            # temperature stored exactly where density is active
            self.assertEqual(set(grids["temperature"].voxels),
                             set(grids["density"].voxels))
            back = Volume.load_vdb(path)
        self.assertEqual(back.resolution, v.resolution)
        self.assertEqual(back.size, v.size)
        self.assertEqual(back.origin, v.origin)
        self.assertAlmostEqual(max(back.density), max(v.density), places=5)
        self.assertAlmostEqual(max(back.temperature), 1400.0)
        self.assertAlmostEqual(back.sample_temperature((0, 0, 2)), 1400.0)
        self.assertAlmostEqual(back.sample_temperature((10, 10, 10)),
                               v.ambient)

    def test_missing_temperature_is_ambient_not_invented(self):
        v = hot_volume()
        density_only = {"density": vdb_io.grids_from_volume(v)[0]}
        back = vdb_io.volume_from_grids(density_only)
        self.assertEqual(max(back.temperature), back.ambient)
        with self.assertRaises(vdb_io.VDBError):
            vdb_io.volume_from_grids({})


class TestVDBTransform(unittest.TestCase):
    def test_anisotropic_transform_roundtrip_and_inverse(self):
        v = hot_volume()  # cell (0.25, 0.25, 0.25) -> use uneven below
        v = Volume(size=(3.0, 1.0, 4.0), resolution=(12, 8, 16),
                   origin=(-1.0, -0.5, 0.0))
        v.puff((0, 0, 2), radius=0.6, density=1.0, temperature=900.0)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "t.vdb"
            v.save_vdb(path)
            grid = vdb_io.read_vdb(path)["density"]
        # voxel (i,j,k) centre = origin + (i+.5)*cell, cell=(.25,.125,.25)
        self.assertEqual(grid.index_to_world((0, 0, 0)),
                         (-0.875, -0.4375, 0.125))
        for coord in [(0, 0, 0), (5, 3, 9), (11, 7, 15)]:
            back = grid.world_to_index(grid.index_to_world(coord))
            for got, want in zip(back, coord):
                self.assertAlmostEqual(got, want, places=9)

    def test_rotated_matrix_inverse_and_singular_rejected(self):
        c, s = math.cos(0.5), math.sin(0.5)
        matrix = (0.2 * c, 0.2 * s, 0, 0, -0.3 * s, 0.3 * c, 0, 0,
                  0, 0, 0.4, 0, 1.0, 2.0, 3.0, 1.0)
        grid = VDBGrid("density", {(1, 2, 3): 1.0}, matrix=matrix)
        back = grid.world_to_index(grid.index_to_world((1, 2, 3)))
        for got, want in zip(back, (1, 2, 3)):
            self.assertAlmostEqual(got, want, places=9)
        moved = grid.with_transform(origin=(9, 9, 9))
        self.assertEqual(moved.index_to_world((0, 0, 0)), (9.0, 9.0, 9.0))
        with self.assertRaises(ValueError):
            VDBGrid("density", {}, matrix=(0.0,) * 16)


class TestExternalHint(unittest.TestCase):
    def test_unsupported_carries_external_lib_hint(self):
        err = UnsupportedVDBError("Blosc-compressed .vdb")
        self.assertIn("pyopenvdb", str(err))
        self.assertIn("Blender/Houdini", str(err))
        self.assertIn("pyopenvdb", vdb_io.external_lib_hint("point grids"))


class TestVolumeBoolean(unittest.TestCase):
    def setUp(self):
        self.a = Volume(size=(2, 2, 2), resolution=(8, 8, 8))
        self.a.puff((0, 0, 1), 0.7, 1.0, 1300.0)
        self.b = Volume(size=(2, 2, 2), resolution=(8, 8, 8))
        self.b.puff((0.4, 0, 1), 0.7, 1.0, 400.0)

    def test_boolean_identities(self):
        sa, sb = sum(self.a.density), sum(self.b.density)
        union = self.a.boolean(self.b, "union")
        inter = self.a.boolean(self.b, "intersection")
        diff = self.a.boolean(self.b, "difference")
        xor = volumes.volume_boolean(self.a, self.b, "xor")
        self.assertGreaterEqual(sum(union.density), max(sa, sb))
        self.assertLessEqual(sum(inter.density), min(sa, sb))
        self.assertLess(sum(diff.density), sa)
        # fuzzy-set identity: union + intersection = a + b (max+min)
        self.assertAlmostEqual(sum(union.density) + sum(inter.density),
                               sa + sb, places=6)
        self.assertAlmostEqual(sum(xor.density),
                               sum(union.density) - sum(inter.density),
                               places=6)
        # self intact, heat follows winner, carved cells go ambient
        self.assertAlmostEqual(sum(self.a.density), sa)
        self.assertAlmostEqual(max(union.temperature), 1300.0)
        for d, t in zip(diff.density, diff.temperature):
            if d == 0:
                self.assertEqual(t, diff.ambient)
        with self.assertRaises(ValueError):
            self.a.boolean(self.b, "nand")
        with self.assertRaises(ValueError):
            self.a.boolean(Volume(resolution=(4, 4, 4)), "union")

    def test_analytic_boolean_field(self):
        hot = volumetrics.SphereField(center=(0, 0, 1), radius=1.0,
                                      density=1.0, temperature=1200.0)
        cut = volumetrics.SphereField(center=(0.5, 0, 1), radius=0.8,
                                      density=1.0)
        diff = volumetrics.boolean_field(hot, cut, "difference")
        d_in, t_in = diff.sample_one((-0.7, 0, 1))   # in hot, outside cut
        d_cut, _ = diff.sample_one((0.5, 0, 1))      # carved centre
        self.assertGreater(d_in, 0.5)
        self.assertGreater(t_in, 800.0)
        self.assertAlmostEqual(d_cut, 0.0, places=6)


class TestMarchingCubesTruth(unittest.TestCase):
    def test_sphere_volume_area_watertight(self):
        # density = 1.5 - r, iso 0.5 -> exact sphere r=1
        v = Volume(size=(4, 4, 4), resolution=(24, 24, 24),
                   origin=(-2, -2, -2))
        for k in range(24):
            for j in range(24):
                for i in range(24):
                    x, y, z = v.cell_center(i, j, k)
                    v.density[v.index(i, j, k)] = max(
                        0.0, 1.5 - math.sqrt(x * x + y * y + z * z))
        mesh = v.to_mesh(iso=0.5)
        self.assertTrue(mesh.is_watertight())
        self.assertAlmostEqual(mesh.volume(), 4 / 3 * math.pi,
                               delta=0.03 * 4 / 3 * math.pi)
        self.assertAlmostEqual(mesh.area(), 4 * math.pi,
                               delta=0.03 * 4 * math.pi)
        lo, hi = mesh.bbox()
        for a in range(3):
            self.assertAlmostEqual(lo[a], -1.0, delta=0.05)
            self.assertAlmostEqual(hi[a], 1.0, delta=0.05)
        smooth = v.to_mesh(iso=0.5, smooth=3)
        self.assertTrue(smooth.is_watertight())
        self.assertEqual(len(smooth.faces), len(mesh.faces))
        self.assertAlmostEqual(smooth.volume(), mesh.volume(),
                               delta=0.02 * mesh.volume())

    def test_boolean_then_mesh_carves(self):
        a = Volume(size=(3, 3, 3), resolution=(18, 18, 18),
                   origin=(-1.5, -1.5, -1.5))
        a.puff((0, 0, 0), 1.0, 1.5, 1000.0)
        b = Volume(size=(3, 3, 3), resolution=(18, 18, 18),
                   origin=(-1.5, -1.5, -1.5))
        b.puff((0.6, 0, 0), 0.8, 1.5, 300.0)
        whole = a.to_mesh(iso=0.5)
        carved = a.boolean(b, "difference").to_mesh(iso=0.5)
        self.assertTrue(carved.is_watertight())
        self.assertLess(carved.volume(), whole.volume())


if __name__ == "__main__":
    unittest.main(verbosity=2)
