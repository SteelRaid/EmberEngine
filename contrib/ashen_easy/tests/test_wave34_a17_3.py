"""Wave34 A17-3: portable Blend + Alembic via real Blender.

Functional tests skipUnless Blender is really installed (never
faked).  Run: python tests/test_wave34_a17_3.py -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))
from ashen_easy import extlib, formats  # noqa: E402

BLEND_SRC = _HERE.parent / "proof" / "wave30_a17_1_source.blend"


class RegistryTests(unittest.TestCase):
    def test_blender_registered_and_alias(self):
        self.assertIn("blender", extlib.SPECS)
        self.assertEqual(extlib.detect("blend")["name"], "blender")
        self.assertEqual(len(extlib.SPECS), 8)

    def test_disabled_blender_and_alembic_refuse(self):
        with mock.patch.dict(
                os.environ,
                {"EMBER_EXTLIB_DISABLE": "blender,alembic"}):
            extlib.detect(refresh=True)
            self.assertFalse(extlib.available("blender"))
            # No Blender -> no portable Alembic claim either.
            self.assertFalse(extlib.available("alembic"))
            with self.assertRaises(extlib.ExtLibUnavailable) as cm:
                extlib.load("blender")
            self.assertIn("apt install blender", str(cm.exception))
        extlib.detect(refresh=True)


@unittest.skipUnless(extlib.available("blender"),
                     "blender not installed")
class BlenderRouteTests(unittest.TestCase):
    def test_version_and_modern_blend(self):
        blender = extlib.load("blender")
        self.assertRegex(blender.version_str(), r"^\d+\.\d+\.\d+$")
        r = blender.load_blend(BLEND_SRC)
        self.assertEqual(len(r["vertices"]), 3909)
        self.assertEqual(len(r["faces"]), 7700)
        self.assertEqual(len(r["materials"]), 5)

    def test_formats_blend_roundtrip_and_usdc(self):
        m = formats.load_model(BLEND_SRC)
        self.assertEqual((m.vertex_count, m.face_count), (3909, 7700))
        self.assertIn("Blender", m.metadata["via"])
        with tempfile.TemporaryDirectory() as td:
            blend = Path(td) / "out.blend"
            formats.save_model(m, blend)
            back = formats.load_model(blend)
            self.assertEqual((back.vertex_count, back.face_count),
                             (3909, 7700))
            usdc = Path(td) / "out.usdc"
            formats.save_model(m, usdc)
            self.assertEqual(usdc.read_bytes()[:8], b"PXR-USDC")

    def test_alembic_portable_route(self):
        with mock.patch.dict(
                os.environ, {"EMBER_EXTLIB_ALEMBIC_ROUTE": "blender"}):
            extlib.detect(refresh=True)
            alembic = extlib.load("alembic")
            self.assertEqual(alembic.route, "blender-alembic")
            with tempfile.TemporaryDirectory() as td:
                cube = Path(td) / "cube.abc"
                alembic.write_cube(cube)
                dump = alembic.dump(cube)
                self.assertEqual(dump["total_verts"], 8)
                self.assertEqual(dump["total_faces"], 12)
                native = formats.load_model(cube)
                self.assertEqual(native.face_count, 12)
        extlib.detect(refresh=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
