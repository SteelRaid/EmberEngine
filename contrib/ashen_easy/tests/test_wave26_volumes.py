"""Wave26 volumes: pressure projection (A13-3), production grid API
(A13-4), external-format VDB read fixes (A13-6: real magic/UUID/
transform/Blosc layouts, verified against a Houdini-written file in
the proof; unit tests here use small synthetic fixtures built to the
real layout). Run: python this file."""
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

import fluid_volume
import vdb_io
from fluid_volume import PressureFluid, production_smoke


def source_flow(sim):
    n = sim.resolution[0]
    xs = ((np.arange(n + 1) - n / 2) / n).astype(np.float32)
    sim.set_velocity(
        u=np.broadcast_to(xs, (n, n, n + 1)).copy(),
        v=np.broadcast_to(xs[None, :, None], (n, n + 1, n)).copy(),
        w=np.broadcast_to(xs[:, None, None], (n + 1, n, n)).copy())
    return sim


class TestPressureProjection(unittest.TestCase):
    def test_analytic_source_divergence_killed(self):
        sim = source_flow(PressureFluid(resolution=(32, 32, 32),
                                        size=(4, 4, 4)))
        before = sim.divergence_stats()
        self.assertGreater(before["max"], 5.0)
        out = sim.project(1 / 24)
        self.assertLess(out["divergence_max_after"], 1e-4)
        self.assertLess(out["divergence_rms_after"],
                        before["rms"] * 1e-4)
        self.assertLess(out["poisson_rel_residual"], 1e-5)
        self.assertGreater(out["multigrid_cycles"], 0)
        # Boundary faces stay no-through.
        self.assertEqual(float(abs(sim.u[:, :, 0]).max()), 0.0)
        self.assertEqual(float(abs(sim.w[-1]).max()), 0.0)

    def test_projection_is_what_kills_divergence(self):
        # Same sim, projection off: divergence stays orders larger.
        on = production_smoke(resolution=(24, 24, 24))
        off = production_smoke(resolution=(24, 24, 24))
        for _ in range(8):
            r_on = on.step(1 / 24, project=True)
            r_off = off.step(1 / 24, project=False)
        self.assertLess(r_on["divergence_max_after"], 1e-3)
        self.assertGreater(r_off["divergence_max_after"],
                           100 * r_on["divergence_max_after"])

    def test_density_temperature_behave(self):
        hot = production_smoke(resolution=(24, 24, 24))
        cold = PressureFluid(resolution=(24, 24, 24), size=(4, 4, 4),
                             buoyancy=3.2)
        cold.add_emitter((0, 0, 0.35), radius=0.42, rate=3.2,
                         temperature=293.15, velocity=(0, 0, 0.0))
        for _ in range(24):
            hot.step(1 / 24)
            cold.step(1 / 24)
        # Hot plume rises higher: density centroid z greater.
        def centroid_z(sim):
            z = (np.arange(sim.resolution[2]) + 0.5) * sim.h
            return float((sim.density.sum(axis=(1, 2)) * z).sum()
                         / sim.density.sum())
        self.assertGreater(centroid_z(hot), centroid_z(cold) + 0.1)
        self.assertGreater(float(hot.temperature.max()), 600.0)
        self.assertLess(float(cold.temperature.max()), 320.0)
        self.assertGreater(float(hot.density.sum()), 0.0)

    def test_dissipation_and_cooling_decay(self):
        sim = PressureFluid(resolution=(16, 16, 16), size=(2, 2, 2),
                            buoyancy=0.0, dissipation=0.5, cooling=1.0)
        sim.puff((0, 0, 1.0), radius=0.5, density=1.0,
                 temperature=1200.0)
        d0, t0 = float(sim.density.sum()), float(sim.temperature.max())
        for _ in range(24):
            sim.step(1 / 24)
        self.assertLess(float(sim.density.sum()), d0 * 0.75)
        self.assertLess(float(sim.temperature.max()), t0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            PressureFluid(resolution=(4, 4, 4))
        with self.assertRaises(ValueError):  # non-cubic cells
            PressureFluid(resolution=(16, 16, 16), size=(4, 2, 4))
        sim = PressureFluid(resolution=(16, 16, 16), size=(2, 2, 2))
        with self.assertRaises(ValueError):
            sim.step(0)
        with self.assertRaises(ValueError):
            sim.set_velocity(u=np.zeros((2, 2, 2), dtype=np.float32))


class TestProductionGridAPI(unittest.TestCase):
    def test_production_preset_shape_and_memory_estimate(self):
        sim = production_smoke()  # 128^3 default; construction only
        self.assertEqual(sim.resolution, (128, 128, 128))
        self.assertEqual(sim.density.size, 128 ** 3)
        est = fluid_volume.estimate_memory_bytes((128, 128, 128))
        self.assertGreater(est, 50_000_000)
        self.assertLess(est, 2_000_000_000)
        field = sim.to_grid_field()
        self.assertEqual(field.density.shape, (128, 128, 128))


class TestExternalVDBLayout(unittest.TestCase):
    def test_written_magic_and_uuid_are_real_layout(self):
        grid = vdb_io.VDBGrid("density", {(0, 0, 0): 1.0, (3, 2, 1): 0.5},
                              voxel_size=0.25, origin=(1.0, 2.0, 3.0))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.vdb"
            vdb_io.write_vdb(path, [grid])
            data = path.read_bytes()
            # Real OpenVDB magic (i64 LE 0x56444220) + fixed 36B UUID.
            self.assertEqual(data[:8], b" BDV\x00\x00\x00\x00")
            self.assertEqual(data[29:30], b"-")  # uuid at 21, first dash +8
            header = vdb_io.read_vdb_header(path)
            self.assertEqual(len(header["uuid"]), 36)
            back = vdb_io.read_vdb(path)["density"]
        self.assertEqual(back.voxels[(3, 2, 1)], 0.5)

    def test_legacy_magic_still_reads(self):
        grid = vdb_io.VDBGrid("density", {(0, 0, 0): 2.0})
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.vdb"
            vdb_io.write_vdb(path, [grid])
            data = bytearray(path.read_bytes())
            data[:8] = b" VDB\x00\x00\x00\x00"  # pre-wave26 writer bug
            path.write_bytes(bytes(data))
            back = vdb_io.read_vdb(path)["density"]
        self.assertEqual(back.voxels[(0, 0, 0)], 2.0)

    def test_blosc_memcpy_and_lz4_split_chunks(self):
        # Memcpyed chunk: header + raw.
        raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        chunk = struct.pack("<BBBBiii", 2, 1, 0x23, 4, len(raw),
                            len(raw), 16 + len(raw)) + raw
        self.assertEqual(vdb_io._blosc_decompress(chunk, len(raw)), raw)
        # Split LZ4 chunk built like the real file: typesize 4,
        # 4 plane streams, raw when incompressible (csize == usize).
        try:
            import lz4.block
        except ImportError:
            self.skipTest("python-lz4 not available")
        block = bytes(range(256)) * 4  # 1024 bytes, planes identical
        planes = [block[j * 256:(j + 1) * 256] for j in range(4)]
        streams = b""
        for plane in planes:
            comp = lz4.block.compress(plane, store_size=False)
            if len(comp) >= len(plane):
                comp = plane
            streams += struct.pack("<i", len(comp)) + comp
        chunk = (struct.pack("<BBBBiii", 2, 1, 0x21, 4, 1024, 1024,
                             20 + len(streams))
                 + struct.pack("<i", 20) + streams)
        out = vdb_io._blosc_decompress(chunk, 1024)
        # Unshuffled: element i byte j = planes[j][i].
        self.assertEqual(len(out), 1024)
        for i in (0, 1, 100, 255):
            for j in range(4):
                self.assertEqual(out[i * 4 + j], planes[j][i])

    def test_blosc_zlib_codec_and_bad_codec_honest(self):
        raw = b"\x00" * 64
        comp = zlib.compress(raw)
        streams = struct.pack("<i", len(comp)) + comp
        chunk = (struct.pack("<BBBBiii", 2, 1, 0x70, 1, 64, 64,
                             20 + len(streams))
                 + struct.pack("<i", 20) + streams)
        self.assertEqual(vdb_io._blosc_decompress(chunk, 64), raw)
        bad = (struct.pack("<BBBBiii", 2, 1, 0x80, 1, 64, 64, 24)
               + struct.pack("<i", 20) + struct.pack("<i", 0))
        with self.assertRaises(vdb_io.UnsupportedVDBError):
            vdb_io._blosc_decompress(bad, 64)


    def test_empty_blosc_buffer_full_vs_half(self):
        # Real files: full-precision empty buffer = i64 16 + 16B empty
        # Blosc chunk (smoke2/fire); half-float empty = nothing at all
        # (smoke). Mixing these up desyncs every following node.
        empty = struct.pack("<q", 16) + bytes(
            [2, 1, 0x33, 4]) + struct.pack("<iii", 0, 1, 16)
        r = vdb_io._Reader(empty + b"TAIL")
        out = vdb_io._read_payload(r, 0, vdb_io.COMPRESS_BLOSC,
                                   empty_written=True)
        self.assertEqual(out, b"")
        self.assertEqual(r.data[r.pos:], b"TAIL")
        r = vdb_io._Reader(b"TAIL")
        out = vdb_io._read_payload(r, 0, vdb_io.COMPRESS_BLOSC,
                                   empty_written=False)
        self.assertEqual(out, b"")
        self.assertEqual(r.pos, 0)

    def test_selective_read_skips_other_grids(self):
        a = vdb_io.VDBGrid("density", {(0, 0, 0): 1.0})
        b = vdb_io.VDBGrid("temperature", {(1, 1, 1): 900.0})
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.vdb"
            vdb_io.write_vdb(path, [a, b])
            only_b = vdb_io.read_vdb(path, only=["temperature"])
            only_a = vdb_io.read_vdb(path, only=["density"])
        self.assertEqual(list(only_b), ["temperature"])
        self.assertEqual(only_b["temperature"].voxels[(1, 1, 1)], 900.0)
        self.assertEqual(list(only_a), ["density"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
