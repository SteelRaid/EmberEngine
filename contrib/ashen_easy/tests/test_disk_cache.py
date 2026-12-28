"""Tests for disk_cache.py. Run: python -m pytest this file, or plain."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from disk_cache import BakeCache, resume_bake, spec_key


class TestDiskCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "cache"

    def tearDown(self):
        self.tmp.cleanup()

    def test_bake_then_full_reuse(self):
        calls = []
        cache = BakeCache(self.root, spec={"seed": 7, "fps": 24})
        stats = cache.resume_bake(10, lambda i: calls.append(i) or {"f": i})
        self.assertEqual((stats["computed"], stats["reused"]), (10, 0))
        stats2 = BakeCache(self.root, spec={"fps": 24, "seed": 7}).resume_bake(
            10, lambda i: calls.append(i) or {"f": i})
        self.assertEqual((stats2["computed"], stats2["reused"]), (0, 10))
        self.assertEqual(len(calls), 10)        # producer never re-ran
        self.assertEqual(cache.load_frames(), [{"f": i} for i in range(10)])

    def test_resume_after_crash_computes_only_missing(self):
        cache = BakeCache(self.root, spec={"seed": 1})

        def crashing(i):
            if i == 6:
                raise RuntimeError("simulated kill at frame 6")
            return {"f": i, "pos": [i * 0.5, 0, 1]}

        with self.assertRaises(RuntimeError):
            cache.resume_bake(10, crashing)
        self.assertEqual(cache.cached_indices(), [0, 1, 2, 3, 4, 5])
        done = []
        stats = BakeCache(self.root, spec={"seed": 1}).resume_bake(
            10, lambda i: done.append(i) or {"f": i, "pos": [i * 0.5, 0, 1]})
        self.assertEqual(done, [6, 7, 8, 9])   # resumed, not restarted
        self.assertEqual((stats["computed"], stats["reused"]), (4, 6))

    def test_spec_change_is_a_fresh_cache(self):
        BakeCache(self.root, spec={"seed": 1}).resume_bake(3, lambda i: i)
        other = BakeCache(self.root, spec={"seed": 2})
        self.assertEqual(other.cached_indices(), [])
        self.assertNotEqual(spec_key({"a": 1, "b": 2}),
                            spec_key({"a": 1, "b": 3}))
        self.assertEqual(spec_key({"a": 1, "b": 2}),
                         spec_key({"b": 2, "a": 1}))

    def test_corrupt_frame_detected_and_recomputed(self):
        cache = BakeCache(self.root, spec={"seed": 9})
        cache.resume_bake(5, lambda i: {"f": i})
        cache.frame_path(2).write_bytes(b'{"f": 999, "tampered": true}')
        self.assertFalse(cache.has_frame(2))
        self.assertEqual(cache.missing(5), [2])
        stats = cache.resume_bake(5, lambda i: {"f": i})
        self.assertEqual((stats["computed"], stats["reused"]), (1, 4))
        self.assertEqual(cache.read_frame(2), {"f": 2})

    def test_lost_manifest_adopts_frames_on_disk(self):
        cache = BakeCache(self.root, spec={"seed": 4})
        cache.resume_bake(4, lambda i: {"f": i})
        (cache.dir / "manifest.json").unlink()
        revived = BakeCache(self.root, spec={"seed": 4})
        self.assertEqual(revived.cached_indices(), [0, 1, 2, 3])
        stats = revived.resume_bake(4, lambda i: {"f": -1})
        self.assertEqual(stats["reused"], 4)

    def test_no_tmp_files_left_and_info_prune(self):
        cache = BakeCache(self.root, spec={"seed": 5}, name="smoke")
        cache.resume_bake(6, lambda i: {"particles": [[i, i, i]] * 20})
        self.assertEqual(list(cache.dir.glob("*.tmp*")), [])
        info = cache.info()
        self.assertTrue(info["complete"])
        self.assertEqual(info["cached_frames"], 6)
        self.assertGreater(info["bytes"], 0)
        self.assertEqual(cache.prune(keep_frames=2), 4)
        self.assertEqual(cache.cached_indices(), [0, 1])

    def test_one_call_resume_bake_and_missing_read_raises(self):
        frames, stats = resume_bake(self.root, {"seed": 3}, 3,
                                    lambda i: [i, i * i])
        self.assertEqual(frames, [[0, 0], [1, 1], [2, 4]])
        cache = BakeCache(self.root, spec={"seed": 3})
        with self.assertRaises(KeyError):
            cache.read_frame(99)


if __name__ == "__main__":
    unittest.main()
