"""Tests for contrib/ashen_easy/vdb_io.py (OpenVDB subset).

Run: python -m pytest this file, or plain: python this file.
"""
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vdb_io
from vdb_io import (UnsupportedVDBError, VDBError, VDBGrid, grid_from_dense,
                    read_vdb, read_vdb_header, write_vdb)


def sample_voxels():
    return {(i, j, k): (i + 10 * j + 100 * k) / 7.0
            for i in range(-3, 20) for j in range(-2, 9)
            for k in range(12) if (i + j + k) % 3}


class VDBTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "test.vdb"

    def tearDown(self):
        self.tmp.cleanup()


class TestRoundTrip(VDBTestCase):
    def test_all_compressions_and_half(self):
        vox = sample_voxels()
        grid = VDBGrid("density", vox, voxel_size=0.1, origin=(1, 2, 3),
                       grid_class="fog volume",
                       metadata={"note": "hi", "frame": 7, "ratio": 0.5,
                                 "flag": True, "centre": (1.0, 2.0, 3.0)})
        vel = VDBGrid("velocity", {(0, 0, 0): (1, 2, 3),
                                   (-5, 4, 2): (-1, 0.5, 0)},
                      value_type="vec3s", voxel_size=0.1, origin=(1, 2, 3))
        sizes = {}
        for compression in ("none", "active_mask", "zip", "zip+active_mask"):
            for half in (False, True):
                write_vdb(self.path, [grid, vel], compression=compression,
                          half=half)
                sizes[(compression, half)] = self.path.stat().st_size
                back = read_vdb(self.path)
                self.assertEqual(set(back), {"density", "velocity"})
                got = back["density"]
                self.assertEqual(set(got.voxels), set(vox))
                tol = 0.06 if half else 1e-5
                for coord, value in vox.items():
                    self.assertAlmostEqual(got.voxels[coord], value,
                                           delta=tol)
                self.assertEqual(got.grid_class, "fog volume")
                self.assertAlmostEqual(got.voxel_size, 0.1, places=9)
                self.assertEqual(got.index_to_world((0, 0, 0)),
                                 (1.0, 2.0, 3.0))
                self.assertEqual(got.metadata["note"], "hi")
                self.assertEqual(got.metadata["frame"], 7)
                self.assertEqual(got.metadata["file_bbox_min"], (-3, -2, 0))
                self.assertEqual(back["velocity"].voxels[(0, 0, 0)],
                                 (1.0, 2.0, 3.0))
        # compression actually compresses
        self.assertLess(sizes[("active_mask", False)], sizes[("none", False)] / 4)
        self.assertLess(sizes[("zip+active_mask", False)],
                        sizes[("active_mask", False)])

    def test_magic_and_header_offsets(self):
        write_vdb(self.path, VDBGrid("density", {(0, 0, 0): 1.0}))
        data = self.path.read_bytes()
        self.assertEqual(data[:8], b" BDV\x00\x00\x00\x00")  # real OpenVDB magic (wave26)
        self.assertEqual(struct.unpack("<I", data[8:12])[0], 224)
        header = read_vdb_header(self.path)
        self.assertEqual(header["grid_count"], 1)
        self.assertEqual(header["grids"][0]["name"], "density")
        self.assertEqual(header["grids"][0]["tree_type"], "Tree_float_5_4_3")
        self.assertEqual(header["grids"][0]["data_end"], len(data))

    def test_negative_and_far_apart_roots(self):
        vox = {(0, 0, 0): 1.0, (5000, -5000, 9000): 2.0, (-4097, 0, 0): 3.0}
        write_vdb(self.path, VDBGrid("far", vox))
        self.assertEqual(read_vdb(self.path)["far"].voxels, vox)

    def test_empty_grid_and_background(self):
        write_vdb(self.path, VDBGrid("surface", {}, background=0.3,
                                     grid_class="level set"))
        got = read_vdb(self.path)["surface"]
        self.assertEqual(len(got), 0)
        self.assertAlmostEqual(got.background, 0.3, places=6)
        self.assertEqual(got.grid_class, "level set")
        self.assertIsNone(got.bbox())

    def test_types(self):
        grids = [
            VDBGrid("d", {(1, 2, 3): 0.123456789012}, value_type="double"),
            VDBGrid("v", {(1, 2, 3): (0.1, 0.2, 0.3)}, value_type="vec3d"),
            VDBGrid("i", {(1, 2, 3): -42}, value_type="int32"),
        ]
        write_vdb(self.path, grids)
        back = read_vdb(self.path)
        self.assertAlmostEqual(back["d"].voxels[(1, 2, 3)],
                               0.123456789012, places=12)
        self.assertEqual(back["v"].voxels[(1, 2, 3)], (0.1, 0.2, 0.3))
        self.assertEqual(back["i"].voxels[(1, 2, 3)], -42)

    def test_inactive_value_reconstruction_codes(self):
        # Background != 0 exercises mask-compression codes with
        # +/-background inactive values inside leaves.
        vox = {(i, 0, 0): 1.0 for i in range(4)}
        grid = VDBGrid("surface", vox, background=0.25,
                       grid_class="level set")
        for compression in ("none", "active_mask", "zip+active_mask"):
            write_vdb(self.path, grid, compression=compression)
            got = read_vdb(self.path)["surface"]
            self.assertEqual(got.voxels, vox)
            self.assertAlmostEqual(got.background, 0.25, places=6)


class TestDense(VDBTestCase):
    def test_dense_round_trip(self):
        import numpy as np
        arr = np.zeros((4, 5, 6))
        arr[1, 2, 3] = 0.7
        arr[0, 0, 0] = -0.2
        grid = grid_from_dense(arr, threshold=0.05, bbox_min=(-2, 0, 10))
        self.assertEqual(set(grid.voxels), {(1, 2, 11), (-2, 0, 10)})
        dense, lo = grid.to_dense()
        self.assertEqual(lo, (-2, 0, 10))
        self.assertAlmostEqual(float(dense[1, 2, 3]), 0.7, places=6)

    def test_volume_bridge(self):
        import volumes
        vol = volumes.fog(size=(2, 2, 2), resolution=(8, 8, 8))
        vol.step(0.1)
        grid = vdb_io.grid_from_volume(vol, threshold=0.05)
        self.assertGreater(len(grid), 0)
        write_vdb(self.path, grid)
        self.assertEqual(len(read_vdb(self.path)["density"]), len(grid))


class TestHonestFailures(VDBTestCase):
    def test_not_a_vdb(self):
        self.path.write_bytes(b"not a vdb file at all........")
        with self.assertRaises(VDBError):
            read_vdb(self.path)

    def test_truncated(self):
        write_vdb(self.path, VDBGrid("density", sample_voxels()))
        data = self.path.read_bytes()
        self.path.write_bytes(data[:len(data) // 2])
        with self.assertRaises(VDBError):
            read_vdb(self.path)

    def test_blosc_flag_on_non_blosc_payload_rejected(self):
        # Wave26: Blosc payloads are really decompressed; a file whose
        # flag claims Blosc but whose payload is not a Blosc chunk
        # must fail loudly, never silently misread.
        write_vdb(self.path, VDBGrid("density", {(0, 0, 0): 1.0}),
                  compression="none")
        data = bytearray(self.path.read_bytes())
        # compression u32 sits at descriptor offset (from header)
        header = read_vdb_header(self.path)
        pos = header["grids"][0]["descriptor_offset"]
        data[pos:pos + 4] = struct.pack("<I", vdb_io.COMPRESS_BLOSC)
        self.path.write_bytes(bytes(data))
        with self.assertRaises(vdb_io.VDBError) as ctx:
            read_vdb(self.path)
        self.assertIn("Blosc", str(ctx.exception))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            VDBGrid("x", {}, value_type="bool")
        with self.assertRaises(ValueError):
            VDBGrid("x", {(0, 0, 0): math.inf})
        with self.assertRaises(ValueError):
            write_vdb(self.path, [])
        with self.assertRaises(ValueError):
            write_vdb(self.path, VDBGrid("x", {}), compression="blosc")
        with self.assertRaises(ValueError):
            write_vdb(self.path, [VDBGrid("x", {}), VDBGrid("x", {})])
        with self.assertRaises(ValueError):
            write_vdb(self.path,
                      VDBGrid("x", {}, value_type="int32"), half=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
