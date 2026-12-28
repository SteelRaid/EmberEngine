"""Wave35 SPEED ops: Camera.look_at exact-class fast path semantics.

    python3 -m unittest discover -s contrib/ashen_easy/tests \
        -p test_wave35_speed_ops.py
"""
import dataclasses
import pathlib
import pickle
import sys
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "Ashen Core" / "src"))

from ashen_core import Camera  # noqa: E402


class TestLookAtFastPath(unittest.TestCase):
    def test_identical_to_direct_construct(self):
        a = Camera.look_at((0, 0, 5), (0, 0, 0))
        b = Camera((0, 0, 5), (0, 0, 0))
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(repr(a), repr(b))

    def test_tuple_conversion_and_fields(self):
        a = Camera.look_at([0, 0, 5], [0, 0, 0], 50, 0.1, 100)
        self.assertEqual(a, Camera((0, 0, 5), (0, 0, 0), 50, 0.1, 100))
        self.assertEqual(
            Camera.look_at(np.array([0.0, 0, 5]), (0, 0, 0)).eye,
            (0.0, 0.0, 5.0))

    def test_frozen_replace_pickle(self):
        a = Camera.look_at((0, 0, 5), (0, 0, 0))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            a.fov = 1
        self.assertEqual(dataclasses.replace(a, fov=60).fov, 60)
        self.assertEqual(pickle.loads(pickle.dumps(a)), a)

    def test_subclass_uses_its_init(self):
        class Sub(Camera):
            def __init__(self, eye, target, fov=45, near=0.08, far=250):
                super().__init__(eye, target, fov, near, far)
                object.__setattr__(self, "marker", "sub")

        s = Sub.look_at((0, 0, 5), (0, 0, 0))
        self.assertIs(type(s), Sub)
        self.assertEqual(s.marker, "sub")

    def test_orbit_still_works(self):
        o = Camera.orbit((0, 0, 0), 10, 30, 20)
        self.assertEqual(o.target, (0, 0, 0))
        self.assertTrue(np.isfinite(o.matrix(16 / 9)).all())


if __name__ == "__main__":
    unittest.main()
