"""Wave14 isolated breadth rows: freestyle, light probes, baking
ORM/diffuse/AO, microdisplacement, specular tint. Each test isolates
one capability (same scene, only that switch/channel changes)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402

from ashen_easy.baking import bake, box_occluder, grid_mesh  # noqa: E402
from ashen_easy.displacement import microdisplace_report  # noqa: E402
from ashen_easy.freestyle import LineSet, LineStyle, classify_edges, line_art  # noqa: E402
from ashen_easy.lightprobes import ProbeGrid  # noqa: E402
from ashen_easy.materials import PrincipledParams, shade_principled, specular_tint  # noqa: E402
from ashen_easy.scene_graph import box_mesh, plane_mesh  # noqa: E402


class TestWave14Freestyle(unittest.TestCase):
    def test_material_boundary_isolated(self):
        cube = {"mesh": box_mesh("Cube", size=(1.4, 1.4, 1.4)),
                "face_materials": [0, 1, 0, 0, 0, 0],
                "material_colors": {0: "#3366cc", 1: "#cc3333"}}
        mb = [e for e in classify_edges([cube])
              if "material_boundary" in e["types"]]
        self.assertEqual(len(mb), 4)
        sil = line_art([cube], line_sets=[LineSet(
            "S", ("silhouette", "border"), LineStyle(thickness=4))],
            width=320, height=320).render(fill=True)
        both = line_art([cube], line_sets=[
            LineSet("S", ("silhouette", "border"), LineStyle(thickness=4)),
            LineSet("B", ("material_boundary",),
                    LineStyle(color="#ffd23f", thickness=6))],
            width=320, height=320).render(fill=True)
        yellow = lambda im: int(((im[..., 0] > 0.9) & (im[..., 1] > 0.75)  # noqa: E731
                                 & (im[..., 2] < 0.4)).sum())
        self.assertEqual(yellow(sil), 0)
        self.assertGreater(yellow(both), 200)


class TestWave14LightProbes(unittest.TestCase):
    def test_visibility_cuts_wall_leak(self):
        def fn(p, d):
            return (2.0, 0.2, 0.2) if p[0] < 0 else (0.05, 0.05, 0.05)

        def dist(p, d):
            if p[0] < 0 and d[0] > 0.05:
                return min((0 - p[0]) / d[0], 6.0)
            if p[0] >= 0 and d[0] < -0.05:
                return min((0 - p[0]) / d[0], 6.0)
            return 6.0
        grid = ProbeGrid.from_function(fn, ((-2, -1, 0), (2, 1, 2)),
                                       (4, 3, 3), samples=256,
                                       distance_fn=dist)
        on = grid.irradiance((0.3, 0, 1), (0, 0, 1))[0]
        off = grid.irradiance((0.3, 0, 1), (0, 0, 1), visibility=False)[0]
        self.assertLess(on, off * 0.5)


class TestWave14Baking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = bake(grid_mesh(segments=14, bump=0.35, uv_margin=0.06),
                     size=256, ao_samples=32, margin=6,
                     occluders=[box_occluder(at=(-0.35, 0.30, 0.80),
                                             size=(1.15, 1.15, 0.5))],
                     light_dir=(0.45, 0.35, 0.82))

    def test_orm_channels_exact(self):
        orm = self.r.orm(metallic=0.85)
        self.assertTrue(np.array_equal(orm[..., 0], self.r.ao))
        self.assertTrue(np.array_equal(orm[..., 1], self.r.roughness))
        self.assertTrue(np.allclose(orm[..., 2][self.r.mask], 0.85))

    def test_diffuse_checker_and_ao_occluder(self):
        r = self.r
        self.assertGreater(float(r.diffuse[r.mask].std()), 0.15)
        under = float(r.ao[52:104, 52:104][r.mask[52:104, 52:104]].mean())
        open_ = float(r.ao[196:228, 196:228][r.mask[196:228, 196:228]].mean())
        self.assertLess(under, open_ - 0.2)


class TestWave14Microdisplacement(unittest.TestCase):
    def test_near_dices_finer_than_far_same_bump(self):
        bump = lambda x, y, z, u, v: math.exp(-8 * (x * x + y * y))  # noqa: E731
        plane = plane_mesh("Ground", size=(4, 4))
        near, nr = microdisplace_report(plane, bump, camera=(0, -3, 2.5),
                                        scale=0.8, dicing_rate=1.0)
        far, fr = microdisplace_report(plane, bump, camera=(0, -20, 12),
                                       scale=0.8, dicing_rate=1.0)
        self.assertGreater(len(list(near.triangulate())),
                           2 * len(list(far.triangulate())))
        self.assertLessEqual(nr["max_error_ratio"], 1.0)
        self.assertLessEqual(fr["max_error_ratio"], 1.0)


class TestWave14SpecularTint(unittest.TestCase):
    def test_f0_neutral_to_tinted(self):
        grey = specular_tint("#c0392b", metallic=0.0, tint_amount=0.0)
        tinted = specular_tint("#c0392b", metallic=0.0, tint_amount=1.0)
        self.assertTrue(all(abs(c - 0.04) < 1e-9 for c in grey))
        self.assertGreater(tinted[0], tinted[1])
        self.assertGreater(tinted[1], tinted[2])

    def test_shaded_highlight_reddens_only_with_tint(self):
        def shade(tint):
            p = PrincipledParams(base_color="#c0392b", roughness=0.18,
                                 metallic=0.0, specular_tint_amount=tint)
            return shade_principled(p, (0.3, 0.4, 0.866), (0, 0, 1),
                                    (0.45, 0.55, 0.7),
                                    light_color=(3.0, 3.0, 3.0))
        off, on = shade(0.0), shade(1.0)
        self.assertGreater(on[0] - on[2], off[0] - off[2])


if __name__ == "__main__":
    unittest.main()
