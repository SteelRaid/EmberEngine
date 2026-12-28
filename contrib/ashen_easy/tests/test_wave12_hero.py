"""Wave12: core PBR + multilight + AgX integration regressions (no GL)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import area_ltc  # noqa: E402
import color_management as cm  # noqa: E402
import multilight as ml  # noqa: E402
import shadow_atlas  # noqa: E402

STOCK = """#version 330
void main() {
    vec3 radiance = ao*ambient*sky*base + lit*power*light_color*(base*nl+spec*nl*2.8);
    vec3 rgb = pow(1.0-exp(-max(radiance,vec3(0))), vec3(1.0/2.2));
}
"""
LEGACY = STOCK.replace("ao*ambient", "ambient")


class TestWave12Integration(unittest.TestCase):
    def test_multilight_accepts_core_pbr_ao_line_and_legacy(self):
        self.assertIn("ao*ambient*sky*base + (ml_count > 0 ?",
                      ml.patch_surface_fragment(STOCK))
        self.assertIn("ambient*sky*base + (ml_count > 0 ?",
                      ml.patch_surface_fragment(LEGACY))

    def test_agx_patch_replaces_stock_tonemap(self):
        patched = cm.patch_agx_fragment(STOCK)
        self.assertIn("vec3 rgb = ashen_agx(radiance);", patched)
        self.assertNotIn("1.0-exp(-max(radiance", patched)
        self.assertIn("0.842479062253094", patched)  # CPU inset constant
        with self.assertRaises(ValueError):
            cm.patch_agx_fragment(patched)
        with self.assertRaises(ValueError):
            cm.patch_agx_fragment("#version 330\nvoid main() {}")

    def test_agx_patch_real_surface_both_mains(self):
        # Regression (wave37): real surface.frag has a fast main
        # (cubic-gamma tonemap) and an ASHEN_PIXEL_COMPAT #else main
        # (pow tonemap).  Patching only the pow line left the compiled
        # fast branch on the stock display transform.
        frag = (Path(__file__).resolve().parents[3] / "Ashen Core" / "src"
                / "ashen_core" / "shaders" / "surface.frag").read_text()
        patched = cm.patch_agx_fragment(frag)
        self.assertNotIn("1.0-exp(-max(radiance", patched)
        self.assertNotIn("1.259852", patched)
        self.assertEqual(patched.count("vec3 rgb = ashen_agx(radiance);"), 2)
        # ashen_agx defined once, before the compat conditional, so
        # both mains can call it.
        self.assertEqual(patched.count("vec3 ashen_agx(vec3 radiance)"), 1)
        self.assertLess(patched.index("vec3 ashen_agx(vec3 radiance)"),
                        patched.index("#ifndef ASHEN_PIXEL_COMPAT\nvoid main()"))
        with self.assertRaises(ValueError):
            cm.patch_agx_fragment(patched)

    def test_multilight_and_agx_compose_both_orders(self):
        for patched in (ml.patch_surface_fragment(cm.patch_agx_fragment(STOCK)),
                        cm.patch_agx_fragment(ml.patch_surface_fragment(STOCK))):
            self.assertIn("ashen_multilight(world_pos", patched)
            self.assertIn("ashen_agx(radiance)", patched)

    def test_texture_units_clear_of_core_pbr_maps(self):
        # Core binds 0 shadow, 1 mirror, 2 slope, 3-7 maps, 8 scene,
        # 9 shadow_min early-out (clobbered LTC when it lived on 9).
        units = {area_ltc.LTC_MAT_UNIT, area_ltc.LTC_AMP_UNIT,
                 shadow_atlas.TEXTURE_UNIT}
        self.assertEqual(units, {11, 12, 13})


if __name__ == "__main__":
    unittest.main()
