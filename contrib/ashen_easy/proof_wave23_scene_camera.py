"""Wave23 light proof: Scene&Objects + Camera, 12 API+TEST NO-PROOF rows.
No render: real Scene/Camera objects + diagram contact sheet (PIL)."""
import json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ashen_easy import EasyScene, make_camera, make_scene, preset_scene
from ashen_easy.scene_easy import LIGHTING_PRESETS, VIEW_PRESETS
from ashen_easy.animation import fly, map_path

HERE = os.path.dirname(__file__); PROOF = os.path.join(HERE, "proof")
r2 = lambda v: [round(float(x), 3) for x in v]

def collect():
    rows = []
    presets = {n: len(preset_scene(n)[0].objects) for n in ("studio","sunset","colonnade","product")}
    rows.append(("1 Scene & Objects","One-call scene build","preset scenes","preset_scene",
        "test_make_scene_builds_real_scene_and_camera",{"objects_per_preset":presets},
        all(v > 1 for v in presets.values()) and len(set(presets.values())) > 1))
    lights = {}
    for n in LIGHTING_PRESETS:
        s,_ = make_scene([], lighting=n); lights[n] = {"sun_dir":r2(s.sun.direction),"power":s.sun.power,"ambient":s.ambient}
    rows.append(("1 Scene & Objects","One-call scene build","lighting preset applied","LIGHTING_PRESETS",
        "test_unknown_lighting_and_camera_and_preset",{"presets":lights},
        lights["sunset"]["ambient"] < lights["noon"]["ambient"] and lights["noon"]["sun_dir"] != lights["sunset"]["sun_dir"]))
    cams = {}
    for n in ("hero","low","close"):
        _,c = make_scene([], camera=n); cams[n] = {"eye":r2(c.eye),"fov":c.fov}
    rows.append(("1 Scene & Objects","One-call scene build","camera preset applied","make_scene(camera=)/VIEW_PRESETS",
        "test_unknown_lighting_and_camera_and_preset",{"cameras":cams},
        len({tuple(v["eye"]) for v in cams.values()}) == 3 and cams["close"]["fov"] < cams["hero"]["fov"]))
    shapes = {}
    for sh in ("torus","ring"):
        s,_ = make_scene([{"shape":sh,"height":2}], ground=None)
        shapes[sh] = {"objects":len(s.objects),"pos_z":round(float(s.objects[0].position[2]),3)}
    rows.append(("1 Scene & Objects","Primitive objects","torus and ring","SHAPES",
        "test_torus_base_sits_at_at",shapes, all(v["objects"]==1 for v in shapes.values())))
    shapes2 = {}
    for sh in ("vase","column","prism","roof"):
        s,_ = make_scene([{"shape":sh,"height":2}], ground=None)
        shapes2[sh] = {"objects":len(s.objects),"z":[round(float(o.position[2]),3) for o in s.objects]}
    rows.append(("1 Scene & Objects","Primitive objects","vase column prism roof","SHAPES",
        "test_column_is_three_parts",shapes2,
        shapes2["column"]["objects"]==3 and all(shapes2[s]["objects"]==1 for s in ("vase","prism","roof"))))
    with_g,_ = make_scene([{"shape":"cube"}]); no_g,_ = make_scene([{"shape":"cube"}], ground=None)
    rows.append(("1 Scene & Objects","Ground & environment object","no-ground mode","EasyScene.__init__(ground=None)",
        "test_empty_scene_is_ground_only",{"with_ground_objects":len(with_g.objects),"no_ground_objects":len(no_g.objects)},
        len(with_g.objects)==2 and len(no_g.objects)==1))
    c = make_camera("hero", distance=9)
    rows.append(("2 Camera","Camera creation","make_camera","make_camera",
        "test_make_scene_builds_real_scene_and_camera",{"eye":r2(c.eye),"target":r2(c.target),"fov":c.fov,"type":type(c).__name__},
        type(c).__name__=="Camera" and abs(math.dist(c.eye,c.target)-9) < 1e-6))
    c = make_camera(eye=(4,-7,3), target=(0,0,0.5))
    rows.append(("2 Camera","Camera creation","eye position","make_camera(eye=)",
        "test_bad_position",{"eye":r2(c.eye),"target":r2(c.target)}, tuple(c.eye)==(4.0,-7.0,3.0)))
    top, hero = make_camera("top",distance=9), make_camera("hero",distance=9)
    rows.append(("2 Camera","View presets","top view","VIEW_PRESETS['top']",
        "test_camera_views_differ_and_top_is_high",{"top_eye":r2(top.eye),"hero_eye":r2(hero.eye),"top_fov":top.fov},
        top.eye[2] > hero.eye[2]))
    front, side = make_camera("front",distance=9), make_camera("side",distance=9)
    rows.append(("2 Camera","View presets","front side views","VIEW_PRESETS",
        "test_camera_views_differ_and_top_is_high",{"front_eye":r2(front.eye),"side_eye":r2(side.eye)},
        front.eye[0]==0.0 and front.eye[1]<0 and side.eye[1]==0.0 and side.eye[0]>0))
    p = fly([(0,-10,2),(5,-5,4),(10,0,3)], look_at=(0,0,1), duration=4, easing="linear")
    eyes = [r2(p.sample(t).eye) for t in (0,2,4)]
    rows.append(("2 Camera","Camera animation paths","fly path","CameraPath/fly",
        "test_shot_combines_path_mixer_constraints",{"eyes_t0_2_4":eyes,"duration":p.duration},
        eyes[0]==[0,-10,2] and eyes[-1]==[10,0,3]))
    m = map_path([(0,0),(0,40),(30,40)], height=(60,25), duration=6, easing="linear", tilt_deg=30)
    poses = [(r2(m.sample(t).eye), r2(m.sample(t).target)) for t in (0,3,6)]
    ok = all(abs(m.sample(i*0.5).eye[0]-m.sample(i*0.5).target[0])<1e-9 and
             m.sample(i*0.5).eye[1] <= m.sample(i*0.5).target[1] for i in range(13))
    rows.append(("2 Camera","Camera animation paths","map path north-up","MapPath/map_path",
        "test_north_up_invariants",{"eye_target_t0_3_6":poses}, ok))
    return [{"area":a,"parent":p,"row":r,"api":api,"named_test":t,
             "checklist_status_before":"API+TEST, NO INSPECTED PROOF",
             "metrics":m,"check":bool(ok)} for a,p,r,api,t,m,ok in rows]

def sheet(rows, path):
    from PIL import Image, ImageDraw
    W,H,cols = 1200,900,3; pw,ph = W//cols, H//4
    img = Image.new("RGB",(W,H),(18,20,28)); d = ImageDraw.Draw(img)
    for i,r in enumerate(rows):
        x,y = (i%cols)*pw,(i//cols)*ph
        d.rectangle([x+6,y+6,x+pw-6,y+ph-6],outline=(90,200,160),width=2)
        d.text((x+16,y+14),f"{i+1}. {r['row']}",fill=(255,255,255))
        d.text((x+16,y+34),r["parent"],fill=(160,180,200))
        txt = json.dumps(r["metrics"])[:220]
        for j in range(0,len(txt),46):
            d.text((x+16,y+58+j//46*16),txt[j:j+46],fill=(210,220,230))
        # simple diagram: bars/dots from numeric leaves
        nums=[]
        def walk(v):
            if isinstance(v,(int,float)): nums.append(float(v))
            elif isinstance(v,dict):
                for q in v.values(): walk(q)
            elif isinstance(v,list):
                for q in v: walk(q)
        walk(r["metrics"]); nums=nums[:8]
        if nums:
            mx=max(abs(n) for n in nums) or 1
            for k,n in enumerate(nums):
                bh=int(38*abs(n)/mx); bx=x+20+k*42
                d.rectangle([bx,y+ph-18-bh,bx+26,y+ph-18],fill=(70,160,220))
        d.text((x+pw-52,y+14),"OK" if r["check"] else "FAIL",fill=(90,230,140))
    img.save(path)

if __name__ == "__main__":
    t0=time.time(); rows=collect(); assert len(rows)==12 and all(r["check"] for r in rows), rows
    os.makedirs(PROOF,exist_ok=True)
    png=os.path.join(PROOF,"wave23_scene_camera_contact.png"); sheet(rows,png)
    out={"wave":23,"area":"Scene&Objects+Camera","baseline_breadth":608,"candidate_flip_to":620,
         "advanced":101,"rows":rows,"row_count":12,"checks_all_true":True,
         "contact_sheet":"proof/wave23_scene_camera_contact.png","seconds":round(time.time()-t0,3),
         "heavy_render":False,"github_push":False}
    with open(os.path.join(PROOF,"wave23_scene_camera.json"),"w") as f: json.dump(out,f,indent=1)
    print(json.dumps({"rows":12,"all_ok":True,"seconds":out["seconds"],"png":png}))
