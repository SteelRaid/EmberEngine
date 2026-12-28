"""Wave26 AREA14 raster tests: transmission/TAA/probes/contact/
external-scene loader/all-systems hero builder.

Run: PYTHONPATH=contrib python3 -m pytest \
  contrib/ashen_easy/tests/test_wave26_raster.py
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy.pbr_raster import (Camera, DirectionalLight, Environment,
                                   PBRMaterial, PointLight, Scene,
                                   bake_light_cache, box, plane, render,
                                   render_taa, sphere)
from ashen_easy.raster_scene import load_external_scene

CAM = Camera(position=(0, 1.6, 4.4), look_at=(0, 0.6, -0.3), fov_deg=45)


def scene():
    sc = Scene(env=Environment.procedural_sky(
        sun_dir=(0.5, 0.8, 0.4), width=128))
    sc.light = DirectionalLight(direction=(0.5, 0.8, 0.4), intensity=3.0)
    sc.add(plane(12), PBRMaterial("#8a7a66", roughness=0.12,
                                  metallic=0.1))
    sc.add(sphere(0.7, 28, 20), PBRMaterial("#c03028", roughness=0.35),
           position=(-1.1, 0.7, -0.5))
    sc.add(sphere(0.6, 28, 20),
           PBRMaterial("#bfe8ff", roughness=0.05, transmission=1.0,
                       ior=1.5, thickness=0.9),
           position=(0.7, 0.65, 0.3))
    sc.add(box((0.8, 1.4, 0.8)), PBRMaterial("#2850a0", roughness=0.4),
           position=(1.6, 0.7, -1.2))
    return sc


def diff_frac(a, b):
    return float((np.abs(a.astype(int) - b.astype(int)).max(2) > 8).mean())


class TestWave26Raster(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = scene()
        cls.base = render(cls.scene, CAM, width=256, height=144)

    def test_transmission_material_validation(self):
        with self.assertRaises(ValueError):
            PBRMaterial(transmission=1.5)
        with self.assertRaises(ValueError):
            PBRMaterial(ior=0.5)
        with self.assertRaises(ValueError):
            PBRMaterial(thickness=-1)

    def test_transmission_moves_pixels(self):
        off = render(self.scene, CAM, width=256, height=144,
                     transmission=False)
        self.assertGreater(
            float((self.base["passes"]["transmission_weight"] > 0.01)
                  .mean()), 0.01)
        self.assertGreater(diff_frac(self.base["image"], off["image"]),
                           0.01)

    def test_contact_shadows_darken(self):
        on = render(self.scene, CAM, width=256, height=144,
                    contact_shadows=True)
        contact = on["passes"]["contact_shadow"]
        self.assertLess(float(contact.min()), 0.6)
        self.assertGreater(float((contact < 0.98).mean()), 0.001)
        self.assertLessEqual(float(on["image"].mean()),
                             float(self.base["image"].mean()) + 0.5)

    def test_point_contact_shadow_occludes(self):
        sc = scene()
        sc.point_lights.append(PointLight(position=(0.7, 0.65, 0.3),
                                          intensity=8.0))
        on = render(sc, CAM, width=256, height=144, contact_shadows=True)
        off = render(sc, CAM, width=256, height=144, contact_shadows=False)
        self.assertGreater(diff_frac(on["image"], off["image"]), 0.001)

    def test_probes_bake_and_sample(self):
        grid = bake_light_cache(
            self.scene, ((-2.5, 0.2, -2.5), (2.5, 2.2, 1.5)),
            resolution=(4, 3, 3), samples=40)
        stats = grid.stats()
        self.assertEqual(stats["probes"], 36)
        self.assertTrue(stats["visibility"])
        on = render(self.scene, CAM, width=256, height=144, probes=grid)
        self.assertIsNotNone(on["passes"]["probe_irradiance"])
        self.assertTrue(np.isfinite(on["image"]).all())
        self.assertGreater(diff_frac(on["image"], self.base["image"]),
                           0.002)
        # light-cache file roundtrip
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "cache.npz")
            grid.save(path)
            from ashen_easy.lightprobes import ProbeGrid
            loaded = ProbeGrid.load(path)
            self.assertEqual(loaded.stats()["probes"], 36)

    def test_taa_converges_and_smooths(self):
        out = render_taa(self.scene, CAM, width=256, height=144,
                         frames=8, contact_shadows=True)
        self.assertEqual(out["taa"]["frames"], 8)
        self.assertGreater(out["taa"]["history_valid_frac"], 0.3)
        self.assertLess(out["taa"]["edge_energy_taa"],
                        out["taa"]["edge_energy_raw"] * 1.02)
        self.assertGreater(
            diff_frac(out["image"], out["passes"]["taa_raw_image"]), 0.002)
        with self.assertRaises(ValueError):
            render_taa(self.scene, CAM, frames=1)

    def test_external_scene_loader_generic(self):
        # minimal GLB built in-test: 1 textured-material cube, own
        # camera + directional/point lights; loader must use them
        pos = np.array([[-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5],
                        [-.5, .5, .5], [-.5, -.5, -.5], [.5, -.5, -.5],
                        [.5, .5, -.5], [-.5, .5, -.5]], np.float32)
        nor = np.tile([0, 0, 1], (8, 1)).astype(np.float32)
        uv = np.zeros((8, 2), np.float32)
        idx = np.array([0, 1, 2, 0, 2, 3, 1, 5, 6, 1, 6, 2,
                        5, 4, 7, 5, 7, 6, 4, 0, 3, 4, 3, 7,
                        3, 2, 6, 3, 6, 7, 4, 5, 1, 4, 1, 0],
                       np.uint16)
        blob = pos.tobytes() + nor.tobytes() + uv.tobytes() \
            + idx.tobytes()
        views, offset = [], 0
        for arr in (pos, nor, uv, idx):
            views.append({"buffer": 0, "byteOffset": offset,
                          "byteLength": arr.nbytes})
            offset += arr.nbytes
        doc = {
            "asset": {"version": "2.0", "generator": "test"},
            "scene": 0, "scenes": [{"nodes": [0, 1, 2, 3]}],
            "nodes": [
                {"mesh": 0, "name": "cube"},
                {"camera": 0, "name": "cam",
                 "translation": [0, 0.4, 3.2]},
                {"name": "sun", "rotation": [0.3, 0, 0, 0.95],
                 "extensions": {"KHR_lights_punctual": {"light": 0}}},
                {"name": "lamp", "translation": [1.2, 1.0, 1.0],
                 "extensions": {"KHR_lights_punctual": {"light": 1}}}],
            "cameras": [{"type": "perspective", "perspective":
                         {"yfov": 0.7, "znear": 0.1, "zfar": 50}}],
            "extensions": {"KHR_lights_punctual": {"lights": [
                {"type": "directional", "intensity": 500.0,
                 "color": [1, 0.9, 0.8]},
                {"type": "point", "intensity": 900.0,
                 "color": [0.5, 0.7, 1]}]}},
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1,
                               "TEXCOORD_0": 2},
                "indices": 3, "material": 0}]}],
            "materials": [{"pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.2, 0.1, 1],
                "roughnessFactor": 0.4, "metallicFactor": 0.1},
                "extensions": {"KHR_materials_transmission":
                               {"transmissionFactor": 0.6}}}],
            "buffers": [{"byteLength": len(blob)}],
            "bufferViews": views,
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 8,
                 "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 8,
                 "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": 8,
                 "type": "VEC2"},
                {"bufferView": 3, "componentType": 5123, "count": 36,
                 "type": "SCALAR"}],
        }
        raw_json = json.dumps(doc).encode()
        raw_json += b" " * (-len(raw_json) % 4)
        blob += b"\0" * (-len(blob) % 4)
        glb = b"glTF" + struct.pack("<II", 2, 12 + 8 + len(raw_json)
                                    + 8 + len(blob)) \
            + struct.pack("<I4s", len(raw_json), b"JSON") + raw_json \
            + struct.pack("<I4s", len(blob), b"BIN\0") + blob
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "scene.glb"
            path.write_bytes(glb)
            sc, cam, info = load_external_scene(str(path))
        self.assertEqual(info["camera"]["source"], "file camera node")
        self.assertEqual(info["lights_in_file"], 2)
        self.assertEqual(info["triangles"], 12)
        self.assertLess(info["light_scale"], 0.01)   # physical -> scaled
        self.assertEqual(len(sc.point_lights), 1)
        self.assertAlmostEqual(sc._items[0][1].transmission, 0.6)
        out = render(sc, cam, width=160, height=90)
        self.assertTrue(np.isfinite(out["image"]).all())
        self.assertGreater(float(out["image"].mean()), 5)

    def test_all_systems_builder_toggles(self):
        from ashen_easy.raster_hero import SYSTEMS, build_all_systems_scene
        sc, cam, info = build_all_systems_scene(
            systems={"character": False, "volume": False})
        self.assertEqual(info["counts"]["scatter_instances"], 150)
        self.assertEqual(info["counts"]["point_lights"], 2)
        self.assertIsNone(info["volume"])
        self.assertNotIn("character", info["systems_on"])
        with self.assertRaises(ValueError):
            build_all_systems_scene(systems={"nope": True})
        self.assertEqual(len(SYSTEMS), 7)


if __name__ == "__main__":
    unittest.main()
