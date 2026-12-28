"""Wave23 animation named tests: one per row flipped by
proof_wave23_animation.py. Run: python3 this file, or pytest."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import animation as a, constraints as con, drivers as drv

def state():
    return {"Hero":{"location":(3,4,0),"rotation":(0,0,90),"scale":(2,2,2),
                    "props":{"speed":2.0}},
            "Cam":{"location":(0,0,0),"rotation":(0,0,270),"scale":(1,1,1),"props":{}}}

class TestWave23Animation(unittest.TestCase):
    def test_wave23_clip_dict_fluent_build(self):
        clip=a.Clip("wave",{"arm":[(0,0),(1,90)]})
        self.assertEqual(clip.sample(0.5),{"arm":45.0}); self.assertEqual(clip.duration,1.0)
        fluent=a.Clip("wave").key("arm",0,0,"ease_out").key("arm",1,90)
        self.assertEqual(fluent.sample(1),{"arm":90.0})
    def test_wave23_sample_modes_duration(self):
        clip=a.Clip("c",{"x":[(0,0),(2,10)]},duration=4)
        self.assertEqual(clip.duration,4.0); self.assertEqual(clip.sample(99),{"x":10.0})
        self.assertEqual(clip.sample(5,mode="loop"),{"x":5.0})
        self.assertEqual(clip.sample(6,mode="pingpong"),{"x":10.0})
        with self.assertRaises(ValueError): clip.sample(0,mode="spin")
    def test_wave23_orbit_azimuth_elevation(self):
        path=a.orbit(target=(0,0,1),radius=10,azimuth=(0,90),elevation=0,duration=4,easing="linear")
        self.assertEqual(path.sample(0).eye,(10.0,0.0,1.0))
        end=path.sample(4).eye; self.assertAlmostEqual(end[0],0.0,places=9)
        self.assertEqual(end[1:],(10.0,1.0))
        top=a.OrbitPath((0,0,0),10,0,90,duration=1).sample(0).eye
        self.assertAlmostEqual(top[0],0.0,places=9); self.assertEqual(top[1:],(0.0,10.0))
    def test_wave23_keyframed_poses_easing(self):
        track=a.PoseTrack([(0,(0,-10,2),(0,0,1),40,"ease_in"),(2,(10,0,2),(0,0,1),60)])
        self.assertEqual(track.duration,2.0)
        mid=track.sample(1); self.assertEqual(mid.eye,(2.5,-7.5,2.0)); self.assertEqual(mid.fov,45.0)
        self.assertEqual(track.sample(99).fov,60.0)
    def test_wave23_layered_sample(self):
        walk=a.Clip("walk",{"bob":[(0,0.0),(0.5,0.1),(1,0.0)]})
        wave=a.Clip("wave",{"arm":[(0,0),(1,90)]})
        mixer=a.Mixer([a.Layer("base",[a.Strip(walk,repeat=4)]),
                       a.Layer("top",[a.Strip(wave,start=1,blend_in=0.5)])])
        self.assertNotIn("arm",mixer.sample(0.25))
        out=mixer.sample(1.25)
        self.assertAlmostEqual(out["bob"],0.05); self.assertAlmostEqual(out["arm"],22.5)
        self.assertEqual(mixer.duration,4.0)
    def test_wave23_replace_blend_base(self):
        clip=a.Clip("c",{"x":[(0,100),(2,100)]})
        mixer=a.Mixer([a.Layer("l",[a.Strip(clip,blend_in=2)])],base={"x":0})
        self.assertEqual(mixer.sample(0)["x"],0.0)
        self.assertAlmostEqual(mixer.sample(1)["x"],50.0)
        self.assertAlmostEqual(mixer.sample(2)["x"],100.0)
    def test_wave23_blend_out_weight(self):
        clip=a.Clip("c",{"x":[(0,100),(2,100)]})
        mixer=a.Mixer([a.Layer("l",[a.Strip(clip,blend_out=2,weight=0.5)])],base={"x":0})
        self.assertAlmostEqual(mixer.sample(1)["x"],25.0)
    def test_wave23_influence_weight(self):
        pose=a.CameraPose((0,-10,2),(0,0,0),45)
        for inf,want in ((0,0.0),(0.5,5.0),(1,10.0)):
            self.assertEqual(a.LookAtConstraint((10,0,0),influence=inf).apply(pose).target,
                             (want,0.0,0.0))
    def test_wave23_copy_rotation(self):
        out=con.ConstraintStack([con.CopyRotation("Hero")]).evaluate(state(),"Cam")["Cam"]
        self.assertEqual(out["rotation"],(0.0,0.0,90.0))
        s0=state(); s0["Cam"]["rotation"]=(0,0,0)
        inv=con.ConstraintStack([con.CopyRotation("Hero",invert=True)]).evaluate(s0,"Cam")["Cam"]
        self.assertEqual(inv["rotation"],(0.0,0.0,-90.0))
    def test_wave23_limit_rotation(self):
        for z,want in ((-270,-90),(-45,-45),(45,45),(270,90)):
            s=state(); s["Cam"]["rotation"]=(0,0,z)
            out=con.ConstraintStack([con.LimitRotation(z=(-90,90))]).evaluate(s,"Cam")["Cam"]
            self.assertEqual(out["rotation"][2],want)
    def test_wave23_scripted_driver(self):
        dvr=drv.Driver("Cam.rotation.z","speed*frame",variables={"speed":"Hero.props.speed"})
        self.assertEqual(dvr.driver_type,"scripted")
        self.assertEqual([dvr.value(state(),frame=f) for f in (0,10,24)],[0.0,20.0,48.0])
        with self.assertRaises(drv.DriverError): drv.Driver("Cam.rotation.z")
    def test_wave23_driver_fcurve_modifier(self):
        gen=drv.Driver("Cam.rotation.z","10",modifiers=[a.GeneratorModifier(coefficients=(0,0.5))])
        self.assertEqual([gen.value(state(),frame=f) for f in (0,10,20)],[0.0,5.0,10.0])
        lim=drv.Driver("Cam.rotation.z","100",modifiers=[a.LimitsModifier(max_y=30)])
        self.assertEqual([lim.value(state(),frame=f) for f in (0,10,20)],[30.0,30.0,30.0])

if __name__=="__main__": unittest.main()
