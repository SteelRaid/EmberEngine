import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from ashen_easy import make_camera, make_scene, preset_scene
from ashen_easy.animation import fly, map_path

class TestWave23SceneCamera(unittest.TestCase):
    def test_wave23_preset_scenes(self):
        counts={n:len(preset_scene(n)[0].objects) for n in ("studio","sunset","colonnade","product")}
        self.assertTrue(all(v>1 for v in counts.values()))
    def test_wave23_lighting_preset_applied(self):
        noon,_=make_scene([],lighting="noon"); sunset,_=make_scene([],lighting="sunset")
        self.assertNotEqual(noon.sun.direction,sunset.sun.direction); self.assertLess(sunset.ambient,noon.ambient)
    def test_wave23_camera_preset_applied(self):
        eyes={n:make_scene([],camera=n)[1].eye for n in ("hero","low","close")}
        self.assertEqual(len(set(eyes.values())),3)
    def test_wave23_torus_and_ring(self):
        for sh in ("torus","ring"):
            s,_=make_scene([{"shape":sh,"height":2}],ground=None); self.assertEqual(len(s.objects),1)
    def test_wave23_vase_column_prism_roof(self):
        self.assertEqual(len(make_scene([{"shape":"column","height":2}],ground=None)[0].objects),3)
        for sh in ("vase","prism","roof"):
            self.assertEqual(len(make_scene([{"shape":sh,"height":2}],ground=None)[0].objects),1)
    def test_wave23_no_ground_mode(self):
        self.assertEqual(len(make_scene([{"shape":"cube"}])[0].objects),2)
        self.assertEqual(len(make_scene([{"shape":"cube"}],ground=None)[0].objects),1)
    def test_wave23_make_camera(self):
        c=make_camera("hero",distance=9); self.assertEqual(type(c).__name__,"Camera")
    def test_wave23_eye_position(self):
        self.assertEqual(make_camera(eye=(4,-7,3),target=(0,0,0.5)).eye,(4.0,-7.0,3.0))
    def test_wave23_top_view(self):
        self.assertGreater(make_camera("top",distance=9).eye[2],make_camera("hero",distance=9).eye[2])
    def test_wave23_front_side_views(self):
        f,s=make_camera("front",distance=9),make_camera("side",distance=9)
        self.assertEqual(f.eye[0],0.0); self.assertLess(f.eye[1],0); self.assertEqual(s.eye[1],0.0); self.assertGreater(s.eye[0],0)
    def test_wave23_fly_path(self):
        p=fly([(0,-10,2),(5,-5,4),(10,0,3)],look_at=(0,0,1),duration=4,easing="linear")
        self.assertEqual(p.sample(0).eye,(0.0,-10.0,2.0)); self.assertEqual(p.sample(4).eye,(10.0,0.0,3.0))
    def test_wave23_map_path_north_up(self):
        m=map_path([(0,0),(0,40),(30,40)],height=(60,25),duration=6,easing="linear",tilt_deg=30)
        for i in range(13):
            pose=m.sample(i*0.5); self.assertAlmostEqual(pose.eye[0],pose.target[0]); self.assertLessEqual(pose.eye[1],pose.target[1])
if __name__=="__main__": unittest.main()
