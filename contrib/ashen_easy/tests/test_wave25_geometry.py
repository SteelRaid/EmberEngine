import math, os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from ashen_easy.scatter import (scatter_points, slope_mask, height_mask,
    instance_on_points, color_ramp_attribute, instance_on_particles,
    trail_ribbons, rocks, ScatterError)
from ashen_easy.instancing import occlusion_mask, lod_level, lod_groups
from ashen_easy.mesh_ops import (set_custom_attribute, get_custom_attribute,
    apply_custom_attribute_materials, transform_mesh, MeshOpError)
from ashen_easy.scene_graph import box_mesh

class OcclusionLod(unittest.TestCase):
    def test_occlusion_hides_fully_covered_keeps_partial(self):
        keep = occlusion_mask([[0,10,0],[0,20,0],[6,20,0]],[2,1,1],(0,0,0))
        self.assertEqual(keep.tolist(), [True, False, True])
    def test_lod_switch_and_hysteresis(self):
        self.assertEqual([lod_level(d,(8,15)) for d in (5,8,20)],[0,1,2])
        self.assertEqual(lod_level(8.5,(8,15),previous=0,hysteresis=0.2),0)
        with self.assertRaises(ValueError): lod_level(1,(15,8))
    def test_lod_groups_compose_with_occlusion(self):
        c=np.array([[0,10,0],[0,20,0],[6,20,0]],float)
        g=lod_groups(c,(0,0,0),(12,22),keep=occlusion_mask(c,[2,1,1],(0,0,0)))
        self.assertEqual(sum(len(v) for v in g.values()),2)

class ScatterWave25(unittest.TestCase):
    def test_slope_and_height_masks(self):
        steep=lambda x,y:2*x; gentle=lambda x,y:0.05*x
        self.assertLess(slope_mask(steep,28)(0,0),0.05)
        self.assertGreater(slope_mask(gentle,28)(0,0),0.95)
        self.assertGreater(height_mask(gentle,low=-1,high=1)(0,0),0.9)
        with self.assertRaises(ScatterError): slope_mask(3)
    def test_height_terrain_and_slope_scatter(self):
        h=lambda x,y:0.3*math.sin(x)
        pts=scatter_points(30,size=(10,6),seed=2,height=h,
                           mask=slope_mask(h,40),on_shortfall="return")
        self.assertTrue(all(abs(p[2]-h(p[0],p[1]))<1e-9 for p in pts.positions))
    def test_grid_spacing_jitter(self):
        g=scatter_points(25,shape="grid",size=(8,8),spacing=2.0)
        self.assertEqual(sorted({p[0] for p in g.positions}),[-4,-2,0,2,4])
        j=scatter_points(25,shape="grid",size=(8,8),spacing=2.0,jitter=0.4,seed=1)
        self.assertNotEqual(j.positions,g.positions)
    def test_color_per_instance(self):
        pts=color_ramp_attribute(scatter_points(20,size=(10,6),seed=1),"u",
                                 [(0,"#ff0000"),(1,"#0000ff")])
        items=instance_on_points(pts,variants={"shape":"cone"}).to_items()
        self.assertGreater(len({i["color"] for i in items}),5)
    def test_particle_age_color_scale_and_trail(self):
        ps=[{"position":(i,0,0),"age":i*0.25,"lifetime":1} for i in range(5)]
        inst=instance_on_particles(ps,variants={"shape":"sphere","radius":0.1})
        self.assertEqual(inst.to_items()[0]["color"],"#ffffff")
        self.assertGreater(inst.instances[0].scale[0],inst.instances[-1].scale[0])
        self.assertEqual(inst.instances[-1].attributes["age_frac"],1.0)
        self.assertEqual(len(trail_ribbons([[(0,0,0),(1,0,0),(2,0,1)]])["faces"]),2)
    def test_rock_color_variation(self):
        self.assertGreater(len({i.attributes.get("color") for i in rocks(count=30)}),3)

class CustomAttributes(unittest.TestCase):
    def test_set_get_drives_materials_survives_transform(self):
        box=box_mesh("B",size=(2,2,2)); box.add_slot("orange"); box.add_slot("red")
        heat=set_custom_attribute(box,"heat",lambda i,p:p[2]/2)
        self.assertEqual(max(get_custom_attribute(heat,"heat")),1.0)
        self.assertEqual(set(apply_custom_attribute_materials(heat,"heat",[0.25,0.75]).face_materials),{0,1,2})
        self.assertEqual(get_custom_attribute(transform_mesh(heat,translate=(1,0,0)),"heat"),
                         get_custom_attribute(heat,"heat"))
        with self.assertRaises(MeshOpError): set_custom_attribute(box,"x",[1,2])
        with self.assertRaises(MeshOpError): get_custom_attribute(box,"nope")

if __name__=="__main__": unittest.main()
