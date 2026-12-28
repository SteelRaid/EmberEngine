"""Wave31 N3060 kit unit tests (no GL): detection, verdict honesty, PNG.

The rows breadth-n3060 / A20-4 stay NO on every machine that is not a
real Celeron N3060, even with perfect numbers; on a real N3060 the kit
only ever reports a candidate pending adjudication.
"""
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from ashen_easy import n3060_kit as kit

FORK_OK = {"ok": True, "median_frame_ms": 100.0,
           "peak_rss_mib_max": 200.0, "non_blank": True}
UP_OK = {"ok": True, "median_frame_ms": 300.0,
         "peak_rss_mib_max": 210.0, "non_blank": True}


def system(model, ram=3900.0):
    return {"cpu_model": model, "is_n3060": kit.is_n3060(model),
            "ram_total_mib": ram,
            "ram_approx_4gb": bool(ram and 3000 <= ram <= 4600)}


class TestDetection(unittest.TestCase):
    def test_cpu_model_parse(self):
        text = "processor\t: 0\nmodel name\t: Intel(R) Celeron(R) CPU N3060 @ 1.60GHz\n"
        self.assertIn("N3060", kit.cpu_model(text))
        self.assertTrue(kit.is_n3060(kit.cpu_model(text)))

    def test_not_n3060(self):
        self.assertFalse(kit.is_n3060("AMD EPYC 9D25 126-Core Processor"))
        self.assertFalse(kit.is_n3060("Intel(R) Celeron(R) CPU N3050"))
        self.assertFalse(kit.is_n3060(""))


class TestVerdictHonesty(unittest.TestCase):
    def test_local_perfect_numbers_still_no(self):
        v = kit.verdict(system("AMD EPYC 9D25", ram=8000.0),
                        FORK_OK, UP_OK)
        self.assertEqual(v["breadth_n3060"], "NO")
        self.assertEqual(v["A20-4"], "NO")
        self.assertTrue(v["budget_met_on_this_machine"])
        self.assertEqual(v["speed_vs_ashen_main_median_x"], 3.0)
        self.assertTrue(v["speed_ge_main"])

    def test_real_n3060_budget_met_is_candidate_not_pass(self):
        v = kit.verdict(system("Intel(R) Celeron(R) CPU N3060 @ 1.60GHz"),
                        FORK_OK, UP_OK)
        self.assertEqual(v["A20-4"],
                         "CANDIDATE_PASS_PENDING_ADJUDICATION")
        self.assertNotEqual(v["A20-4"], "PASS")

    def test_real_n3060_budget_missed_is_no(self):
        fat = dict(FORK_OK, peak_rss_mib_max=2000.0)
        v = kit.verdict(system("Intel(R) Celeron(R) CPU N3060 @ 1.60GHz"),
                        fat, UP_OK)
        self.assertEqual(v["A20-4"], "NO")
        self.assertFalse(v["checks"]["rss_within_1536_mib"])

    def test_no_upstream_speed_is_none_not_invented(self):
        v = kit.verdict(system("Intel(R) Celeron(R) CPU N3060 @ 1.60GHz"),
                        FORK_OK, {"ok": False, "skipped": "no .git"})
        self.assertIsNone(v["speed_vs_ashen_main_median_x"])
        self.assertIsNone(v["speed_ge_main"])


class TestPngWriter(unittest.TestCase):
    def test_png_roundtrip(self):
        w, h = 4, 3
        rgb = bytes(range(w * h * 3))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.png"
            size = kit.write_png(path, rgb, w, h)
            data = path.read_bytes()
        self.assertEqual(size, len(data))
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        ihdr = data[16:29]
        self.assertEqual(struct.unpack(">II", ihdr[:8]), (w, h))
        idat = data[data.index(b"IDAT") + 4:-12]
        self.assertEqual(zlib.decompress(idat),
                         b"".join(b"\x00" + rgb[y * w * 3:(y + 1) * w * 3]
                                  for y in range(h)))


if __name__ == "__main__":
    unittest.main()
