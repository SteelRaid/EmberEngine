"""Soft body + hair: springs, goal, collision, volume, bake, plastic;
hair strands, dynamics, clumping, groom guides, tubes, children."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from ashen_easy.soft_hair import (Hair, SoftHairError, cheat_sheet,
                                  hair_cap, jelly_cube, soft_ball)


def height(body):
    lo, hi = body.bounds()
    return hi[2] - lo[2]


def width(body):
    lo, hi = body.bounds()
    return hi[0] - lo[0]


def drop(body, frames=48):
    heights = []
    for _ in range(frames):
        body.step(1 / 24, substeps=12)
        heights.append(height(body))
    return heights


class SoftBodyTest(unittest.TestCase):
    def test_soft_body_springs_squash_and_recover(self):
        j = jelly_cube(size=1.2, at=(0, 0, 2.0), resolution=3)
        kinds = {s.kind for s in j.springs}
        self.assertEqual(kinds, {"structural", "shear", "bend"})
        heights = drop(j)
        self.assertLess(min(heights), 1.0)          # squashed on landing
        self.assertGreater(heights[-1], min(heights) + 0.15)  # recovered
        self.assertAlmostEqual(j.rest_volume, 1.2 ** 3, places=6)

    def test_soft_ball_volume_and_shape(self):
        b = soft_ball(radius=0.7, at=(0, 0, 2.0), rings=6, sectors=10)
        self.assertGreater(b.rest_volume, 1.1)      # near 4/3 pi r^3=1.44
        self.assertLess(b.rest_volume, 1.44)
        heights = drop(b)
        self.assertLess(min(heights), 1.25)
        self.assertGreater(heights[-1], 1.15)

    def test_goal_stiffness_pulls_to_goal(self):
        free = jelly_cube(size=1.0, at=(0, 0, 3), resolution=3,
                          gravity=(0, 0, 0), ground_z=None)
        goal = jelly_cube(size=1.0, at=(0, 0, 3), resolution=3,
                          gravity=(0, 0, 0), ground_z=None,
                          goal_stiffness=0.9)
        goal.move_goal((1.5, 0, 0))
        for _ in range(36):
            free.step(1 / 24, substeps=8)
            goal.step(1 / 24, substeps=8)
        self.assertAlmostEqual(free.centroid()[0], 0.0, places=6)
        self.assertGreater(goal.centroid()[0], 1.2)

    def test_soft_collision_ground_and_sphere(self):
        j = jelly_cube(size=1.0, at=(0, 0, 1.8), resolution=3)
        j.add_sphere((0, 0, 0.45), radius=0.45)
        for _ in range(60):
            j.step(1 / 24, substeps=12)
            self.assertGreaterEqual(min(p[2] for p in j.positions), -1e-9)
            for p in j.positions:
                self.assertGreaterEqual(math.dist(p, (0, 0, 0.45)), 0.45 - 1e-6)
        # draped over the sphere: centre sits higher than the corners
        self.assertGreater(j.centroid()[2], 0.42)  # held up by sphere

    def test_volume_preserve_bulges(self):
        loose = jelly_cube(size=1.2, at=(0, 0, 2.0), resolution=3,
                           volume_stiffness=0.0)
        firm = jelly_cube(size=1.2, at=(0, 0, 2.0), resolution=3,
                          volume_stiffness=1.0)
        ratios, widths = [], []
        for body in (loose, firm):
            worst, widest = 1.0, 0.0
            for _ in range(36):
                body.step(1 / 24, substeps=12)
                worst = min(worst, abs(body.volume()) / body.rest_volume)
                widest = max(widest, width(body))
            ratios.append(worst)
            widths.append(widest)
        self.assertGreater(ratios[1], ratios[0] + 0.02)   # volume kept
        self.assertGreater(widths[1], widths[0])          # bulges sideways

    def test_soft_bake_frames(self):
        j = jelly_cube(size=1.0, at=(0, 0, 1.8), resolution=3)
        frames = j.bake(duration=1.0, fps=12, substeps=10)
        self.assertEqual(len(frames), 13)
        self.assertEqual(frames[0]["time"], 0.0)
        self.assertAlmostEqual(frames[-1]["time"], 1.0)
        self.assertLess(min(f["height"] for f in frames), 0.95)
        self.assertTrue(all(len(f["positions"]) == j.particle_count
                            for f in frames))

    def test_plastic_deformation_stays(self):
        elastic = jelly_cube(size=1.0, at=(0, 0, 3.0), resolution=3,
                             velocity=(0, 0, -4))
        plastic = jelly_cube(size=1.0, at=(0, 0, 3.0), resolution=3,
                             velocity=(0, 0, -4), plastic_yield=0.05,
                             plastic_rate=1.0)
        for body in (elastic, plastic):
            for _ in range(72):
                body.step(1 / 24, substeps=12)
        self.assertTrue(all(s.rest == r for s, r in
                            zip(elastic.springs, elastic._rest_lengths)))
        self.assertGreater(max(abs(s.rest - r) for s, r in
                               zip(plastic.springs, plastic._rest_lengths)),
                           0.01)
        self.assertLess(height(plastic), height(elastic) - 0.01)

    def test_soft_validation_and_determinism(self):
        with self.assertRaises(SoftHairError):
            jelly_cube(size=-1)
        with self.assertRaises(SoftHairError):
            jelly_cube(volume_stiffness=2)
        runs = []
        for _ in range(2):
            j = jelly_cube(size=1.0, at=(0, 0, 1.8), resolution=3)
            drop(j, frames=24)
            runs.append(j.positions)
        self.assertEqual(runs[0], runs[1])
        self.assertIn("jelly_cube", cheat_sheet())


def tip_spread(hair):
    tips, mean = hair.tips(), hair.stats()["mean_tip"]
    return sum(math.dist(t, mean) for t in tips) / len(tips)


class HairTest(unittest.TestCase):
    def test_hair_strands_curves_on_scalp(self):
        h = hair_cap(guides=32, length=1.1, seed=3)
        strands = h.strands()
        self.assertEqual(len(strands), 32)
        for strand in strands:
            self.assertEqual(len(strand), h.segments + 1)
            self.assertAlmostEqual(math.dist(strand[0], h.center),
                                   h.radius, places=6)
            total = sum(math.dist(strand[k], strand[k - 1])
                        for k in range(1, len(strand)))
            self.assertGreater(total, 0.85)
            self.assertLess(total, 1.3)

    def test_hair_dynamics_wind_and_gravity(self):
        calm = hair_cap(guides=32, length=1.1, clump=0.0)
        windy = hair_cap(guides=32, length=1.1, clump=0.0, wind=(4, 1.5, 0))
        start_z = calm.stats()["mean_tip"][2]
        for _ in range(36):
            calm.step(1 / 24, substeps=10)
            windy.step(1 / 24, substeps=10)
        self.assertLess(calm.stats()["mean_tip"][2], start_z - 0.1)
        self.assertGreater(windy.stats()["mean_tip"][0],
                           calm.stats()["mean_tip"][0] + 0.15)
        for strand in windy.strands():      # segment lengths preserved
            for k in range(1, len(strand)):
                self.assertLess(math.dist(strand[k], strand[k - 1]), 0.22)

    def test_hair_clumping_reduces_spread(self):
        loose = hair_cap(guides=40, length=1.1, clump=0.0, wind=(4, 1.5, 0))
        clumped = hair_cap(guides=40, length=1.1, clump=1.0, wind=(4, 1.5, 0))
        for _ in range(36):
            loose.step(1 / 24, substeps=10)
            clumped.step(1 / 24, substeps=10)
        self.assertLess(tip_spread(clumped), tip_spread(loose) - 0.08)

    def test_hair_groom_guides_and_comb(self):
        h = Hair(guides=0, center=(0, 0, 1.6), radius=0.55)
        h.add_guide((0, 0, 2.15), (0, 0, 1), length=1.0)
        h.add_guide((0.4, 0, 1.9), (1, 0, 0.2), length=0.8)
        self.assertEqual(h.guide_count, 2)
        before = h.tips()[0]
        h.comb((1, 0, 0), strength=0.8)
        self.assertGreater(h.tips()[0][0], before[0] + 0.3)
        with self.assertRaises(SoftHairError):
            h.add_guide((0, 0, 2), (0, 0, 0))

    def test_hair_children_interpolate(self):
        h = hair_cap(guides=16, length=1.0, seed=2)
        for _ in range(12):
            h.step(1 / 24, substeps=8)
        children = h.children(per_guide=3, spread=0.08)
        self.assertEqual(len(children), 48)
        guide_roots = [s[0] for s in h.strands()]
        for child in children:
            self.assertEqual(len(child), h.segments + 1)
            nearest = min(math.dist(child[0], r) for r in guide_roots)
            self.assertLess(nearest, 0.2)
        self.assertEqual(len(h.all_strands(children_per_guide=2)), 16 + 32)

    def test_hair_render_tubes(self):
        h = hair_cap(guides=12, length=1.0)
        mesh = h.tube_mesh(radius=0.02, sides=5, children_per_guide=2)
        strands = 12 + 24
        self.assertEqual(len(mesh.vertices),
                         strands * ((h.segments + 1) * 5 + 1))
        self.assertEqual(len(mesh.faces),
                         strands * (h.segments * 5 * 2 + 5))
        # tapered: tip ring closer to strand tip than root ring to root
        strand = h.strands()[0]
        root_r = math.dist(mesh.vertices[0], strand[0])
        tip_ring = mesh.vertices[h.segments * 5]
        self.assertLess(math.dist(tip_ring, strand[-1]), root_r)

    def test_hair_scalp_move_and_bake(self):
        h = hair_cap(guides=20, length=1.0, clump=0.0)
        frames = h.bake(duration=0.5, fps=12, substeps=8)
        self.assertEqual(len(frames), 7)
        root0 = h.strands()[0][0]
        tip0 = h.stats()["mean_tip"]
        h.move_scalp((0.8, 0, 1.6))
        self.assertAlmostEqual(h.strands()[0][0][0], root0[0] + 0.8)
        for _ in range(36):
            h.step(1 / 24, substeps=10)
        self.assertGreater(h.stats()["mean_tip"][0], tip0[0] + 0.4)
        for strand in h.strands():          # never inside scalp
            for p in strand[1:]:
                self.assertGreaterEqual(math.dist(p, h.center),
                                        h.radius - 1e-6)


if __name__ == "__main__":
    unittest.main()
