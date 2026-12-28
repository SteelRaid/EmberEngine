"""Wave23 animation isolated proofs: keyframe/NLA/constraints/drivers.

12 unflipped CHECKLIST-FINAL area 8/9 rows (8 API+TEST NO INSPECTED
PROOF + 4 GAP whose API+tests already exist in code: copy rotation,
limit rotation, scripted driver, driver fcurve modifier). Row names
checked absent from every proof/*.json rows (wave16-22), no double
count. Existing API only, no shared file edited, CHECKLIST-FINAL not
edited. Light work before 08:00 IST slot; no push.
Writes proof/wave23_animation_*.png (12 + contact) + JSON.
Run: python3 proof_wave23_animation.py
"""
import json, math, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw
from ashen_easy import animation as a, constraints as con, drivers as drv

HERE = Path(__file__).parent; PROOF = HERE / "proof"
BG=(16,18,24); WHITE=(240,240,240); GREY=(150,155,165)
CYAN=(80,200,255); AMBER=(255,200,80); GREEN=(110,230,140); PINK=(255,110,160)
W,H=960,540; IST=timezone(timedelta(hours=5,minutes=30))

def canvas(title,sub):
    img=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(img)
    d.text((18,12),title,fill=WHITE); d.text((18,32),sub,fill=GREY); return img,d
def save(img,slug):
    img.save(PROOF/f"wave23_animation_{slug}.png"); return f"wave23_animation_{slug}.png"
def lines(d,texts,y=430,col=GREEN):
    for i,t in enumerate(texts): d.text((60,y+i*28),str(t),fill=col)
def plot(d,series,box=(80,90,880,390)):
    """series: [(label,[(x,y)...],color)] real sampled values."""
    xs=[p[0] for _,pts,_ in series for p in pts]; ys=[p[1] for _,pts,_ in series for p in pts]
    x0,x1,y0,y1=min(xs),max(xs),min(ys),max(ys)
    if x1==x0: x1+=1
    if y1==y0: y1+=1
    bx0,by0,bx1,by1=box
    d.rectangle(box,outline=GREY,width=2)
    d.text((bx0,by1+6),f"x {x0:g}..{x1:g}   y {y0:g}..{y1:g}",fill=GREY)
    for i,(label,pts,col) in enumerate(series):
        px=[(bx0+(x-x0)/(x1-x0)*(bx1-bx0), by1-(y-y0)/(y1-y0)*(by1-by0)) for x,y in pts]
        if len(px)>1: d.line(px,fill=col,width=3)
        for p in px[::max(1,len(px)//9)]: d.ellipse([p[0]-5,p[1]-5,p[0]+5,p[1]+5],fill=col)
        d.text((bx0+10+i*260,by0+8),label,fill=col)
def state():
    return {"Hero":{"location":(3,4,0),"rotation":(0,0,90),"scale":(2,2,2),
                    "props":{"speed":2.0}},
            "Cam":{"location":(0,0,0),"rotation":(0,0,270),"scale":(1,1,1),"props":{}}}

def p01(m):
    clip=a.Clip("wave",{"arm":[(0,0),(1,90)]})
    fluent=a.Clip("wave").key("arm",0,0,"ease_out").key("arm",1,90)
    assert clip.sample(0.5)=={"arm":45.0} and clip.duration==1.0
    assert fluent.sample(1)=={"arm":90.0}
    img,d=canvas("01 CLIPS: clip dict fluent build","dict keys linear; fluent .key() ease_out, same endpoints")
    plot(d,[("dict arm",[(t/20,clip.sample(t/20)["arm"]) for t in range(21)],CYAN),
            ("fluent arm",[(t/20,fluent.sample(t/20)["arm"]) for t in range(21)],AMBER)])
    lines(d,["dict sample(0.5)=45.0 exact, duration 1.0","fluent sample(1)=90.0 exact"])
    m["metrics"]={"dict_mid":45.0,"fluent_end":90.0,"duration":1.0}
    return save(img,"01_clip_dict_fluent_build")
def p02(m):
    clip=a.Clip("c",{"x":[(0,0),(2,10)]},duration=4)
    assert clip.duration==4.0 and clip.sample(99)=={"x":10.0}
    assert clip.sample(5,mode="loop")=={"x":5.0}
    assert clip.sample(6,mode="pingpong")=={"x":10.0}
    try: clip.sample(0,mode="spin"); raise AssertionError("spin accepted")
    except ValueError as e: err=str(e)
    img,d=canvas("02 CLIPS: sample modes duration","explicit duration 4 > key span 2; clamp/loop/pingpong")
    plot(d,[(mode,[(t/2,clip.sample(t/2,mode=mode)["x"]) for t in range(25)],
             c) for mode,c in (("clamp",CYAN),("loop",AMBER),("pingpong",PINK))])
    lines(d,["clamp(99)=10, loop(5)=5, pingpong(6)=10",f"bad mode refused: {err}"])
    m["metrics"]={"duration":4.0,"clamp99":10.0,"loop5":5.0,"pingpong6":10.0,"error":err}
    return save(img,"02_sample_modes_duration")
def p03(m):
    path=a.orbit(target=(0,0,1),radius=10,azimuth=(0,90),elevation=0,duration=4,easing="linear")
    assert path.sample(0).eye==(10.0,0.0,1.0)
    end=path.sample(4).eye; assert abs(end[0])<1e-9 and end[1:]==(10.0,1.0)
    top=a.OrbitPath((0,0,0),10,0,90,duration=1).sample(0).eye
    assert abs(top[0])<1e-9 and top[1:]==(0.0,10.0)
    img,d=canvas("03 CAMERA: orbit azimuth elevation","azimuth 0=+X -> 90=+Y top-down; elevation 90 = overhead")
    plot(d,[("eye x,y",[(path.sample(t/4).eye[0],path.sample(t/4).eye[1]) for t in range(17)],CYAN)])
    lines(d,[f"eye(0)={path.sample(0).eye}  eye(4)=({end[0]:.2f},{end[1]:.1f},{end[2]:.1f})",
             "elevation 90 eye=(0,0,10) exact"])
    m["metrics"]={"eye0":[10,0,1],"eye4":[round(end[0],6),10,1],"top":[0,0,10]}
    return save(img,"03_orbit_azimuth_elevation")
def p04(m):
    track=a.PoseTrack([(0,(0,-10,2),(0,0,1),40,"ease_in"),(2,(10,0,2),(0,0,1),60)])
    mid=track.sample(1)
    assert track.duration==2.0 and mid.eye==(2.5,-7.5,2.0) and mid.fov==45.0
    assert track.sample(99).fov==60.0
    img,d=canvas("04 CAMERA: keyframed poses easing","ease_in segment: t=1 is 25% of eye/fov travel, not 50%")
    plot(d,[("eye x,y",[(track.sample(t/10).eye[0],track.sample(t/10).eye[1]) for t in range(21)],CYAN),
            ("linear ref",[(t/2,-10+t/2) for t in range(21)],GREY)])
    lines(d,[f"mid eye={mid.eye} fov={mid.fov} (ease_in(0.5)=0.25)","sample(99) clamps fov=60"])
    m["metrics"]={"mid_eye":list(mid.eye),"mid_fov":45.0,"duration":2.0}
    return save(img,"04_keyframed_poses_easing")
def p05(m):
    walk=a.Clip("walk",{"bob":[(0,0.0),(0.5,0.1),(1,0.0)]})
    wave=a.Clip("wave",{"arm":[(0,0),(1,90)]})
    mixer=a.Mixer([a.Layer("base",[a.Strip(walk,repeat=4)]),
                   a.Layer("top",[a.Strip(wave,start=1,blend_in=0.5)])])
    assert "arm" not in mixer.sample(0.25)
    out=mixer.sample(1.25); assert abs(out["bob"]-0.05)<1e-9 and abs(out["arm"]-22.5)<1e-9
    assert mixer.duration==4.0
    img,d=canvas("05 NLA: layered sample","base bob repeats x4; top arm strip starts t=1, absent before")
    plot(d,[("bob",[(t/10,mixer.sample(t/10).get("bob",0)) for t in range(41)],CYAN),
            ("arm/90",[(t/10,mixer.sample(t/10).get("arm",0)/90) for t in range(41)],AMBER)])
    lines(d,[f"sample(1.25) bob={out['bob']:.3f} arm={out['arm']:.1f}","arm absent at t=0.25, mixer duration 4.0"])
    m["metrics"]={"at_1_25":{"bob":out["bob"],"arm":out["arm"]},"duration":4.0}
    return save(img,"05_layered_sample")
def p06(m):
    clip=a.Clip("c",{"x":[(0,100),(2,100)]})
    mixer=a.Mixer([a.Layer("l",[a.Strip(clip,blend_in=2)])],base={"x":0})
    vals=[mixer.sample(t)["x"] for t in (0,1,2)]
    assert vals[0]==0.0 and abs(vals[1]-50)<1e-9 and abs(vals[2]-100)<1e-9
    img,d=canvas("06 NLA: replace blend base","replace strip fades against base x=0 over blend_in=2")
    plot(d,[("x",[(t/10,mixer.sample(t/10)["x"]) for t in range(21)],CYAN),
            ("base 0",[(0,0),(2,0)],GREY),("clip 100",[(0,100),(2,100)],AMBER)])
    lines(d,[f"x at 0/1/2 = {vals[0]:.0f}/{vals[1]:.0f}/{vals[2]:.0f} (smoothstep envelope)"])
    m["metrics"]={"x_0_1_2":vals}
    return save(img,"06_replace_blend_base")
def p07(m):
    clip=a.Clip("c",{"x":[(0,100),(2,100)]})
    mixer=a.Mixer([a.Layer("l",[a.Strip(clip,blend_out=2,weight=0.5)])],base={"x":0})
    assert abs(mixer.sample(1)["x"]-25.0)<1e-9
    img,d=canvas("07 NLA: blend_out weight","weight 0.5 x blend_out envelope: t=1 gives 25 of 100")
    plot(d,[("x",[(t/10,mixer.sample(t/10)["x"]) for t in range(21)],PINK)])
    lines(d,[f"x(0)={mixer.sample(0)['x']:.1f} x(1)={mixer.sample(1)['x']:.1f} x(2)={mixer.sample(2)['x']:.1f}",
             "0.5 envelope * 0.5 weight * 100 = 25 exact"])
    m["metrics"]={"x0":mixer.sample(0)["x"],"x1":25.0,"x2":mixer.sample(2)["x"]}
    return save(img,"07_blend_out_weight")
def p08(m):
    pose=a.CameraPose((0,-10,2),(0,0,0),45)
    targets={i:a.LookAtConstraint((10,0,0),influence=i).apply(pose).target for i in (0,0.5,1)}
    assert targets[0]==(0.0,0.0,0.0) and targets[0.5]==(5.0,0.0,0.0) and targets[1]==(10.0,0.0,0.0)
    img,d=canvas("08 CONSTRAINTS: influence weight","LookAt influence 0/0.5/1 blends aim 0 -> (10,0,0)")
    plot(d,[("aim x vs influence",[(i/20,a.LookAtConstraint((10,0,0),influence=i/20).apply(pose).target[0]) for i in range(21)],CYAN)])
    lines(d,["influence 0 aim x=0, 0.5 aim x=5, 1 aim x=10 exact"])
    m["metrics"]={"aim_x":[0.0,5.0,10.0]}
    return save(img,"08_influence_weight")
def p09(m):
    out=con.ConstraintStack([con.CopyRotation("Hero")]).evaluate(state(),"Cam")["Cam"]
    s0=state(); s0["Cam"]["rotation"]=(0,0,0)
    inv=con.ConstraintStack([con.CopyRotation("Hero",invert=True)]).evaluate(s0,"Cam")["Cam"]
    assert out["rotation"]==(0.0,0.0,90.0) and inv["rotation"]==(0.0,0.0,-90.0)
    img,d=canvas("09 CONSTRAINTS: copy rotation","Cam z 270 -> copies Hero z 90; invert -> -90 (top-down arrows)")
    for cx,deg,col,lab in ((240,90,CYAN,"copy +90"),(640,-90,AMBER,"invert -90")):
        r=math.radians(deg); d.ellipse([cx-90,130,cx+90,310],outline=GREY,width=2)
        d.line([cx,220,cx+85*math.cos(r),220-85*math.sin(r)],fill=col,width=5)
        d.text((cx-45,330),lab,fill=col)
    lines(d,[f"copy rotation={out['rotation']}  invert={inv['rotation']}"])
    m["metrics"]={"copy":[0,0,90],"invert":[0,0,-90]}
    return save(img,"09_copy_rotation")
def p10(m):
    outs=[]
    for z in (-270,-45,45,270):
        s=state(); s["Cam"]["rotation"]=(0,0,z)
        outs.append(con.ConstraintStack([con.LimitRotation(z=(-90,90))]).evaluate(s,"Cam")["Cam"]["rotation"][2])
    assert outs==[-90.0,-45.0,45.0,90.0]
    img,d=canvas("10 CONSTRAINTS: limit rotation","LimitRotation z in [-90,90] clamps, inside values untouched")
    plot(d,[("z out vs z in",[(z,con.ConstraintStack([con.LimitRotation(z=(-90,90))]).evaluate({**state(),"Cam":{**state()["Cam"],"rotation":(0,0,z)}},"Cam")["Cam"]["rotation"][2]) for z in range(-270,271,15)],CYAN)])
    lines(d,[f"z -270/-45/45/270 -> {outs}"])
    m["metrics"]={"in":[-270,-45,45,270],"out":outs}
    return save(img,"10_limit_rotation")
def p11(m):
    dvr=drv.Driver("Cam.rotation.z","speed*frame",variables={"speed":"Hero.props.speed"})
    vals=[dvr.value(state(),frame=f) for f in (0,10,24)]
    assert dvr.driver_type=="scripted" and vals==[0.0,20.0,48.0]
    try: drv.Driver("Cam.rotation.z"); raise AssertionError("no-expr accepted")
    except drv.DriverError as e: err=str(e)
    img,d=canvas("11 DRIVERS: scripted driver","scripted expr speed*frame, speed=Hero.props.speed=2")
    plot(d,[("Cam.rotation.z",[(f,dvr.value(state(),frame=f)) for f in range(25)],CYAN)])
    lines(d,[f"frame 0/10/24 -> {vals}",f"scripted without expression refused: {err[:70]}"])
    m["metrics"]={"type":"scripted","values":vals,"error":err}
    return save(img,"11_scripted_driver")
def p12(m):
    gen=drv.Driver("Cam.rotation.z","10",modifiers=[a.GeneratorModifier(coefficients=(0,0.5))])
    lim=drv.Driver("Cam.rotation.z","100",modifiers=[a.LimitsModifier(max_y=30)])
    gv=[gen.value(state(),frame=f) for f in (0,10,20)]
    lv=[lim.value(state(),frame=f) for f in (0,10,20)]
    assert gv==[0.0,5.0,10.0] and lv==[30.0,30.0,30.0]
    img,d=canvas("12 DRIVERS: driver fcurve modifier","FModifier stack on driver: Generator 0.5*frame; Limits max_y=30")
    plot(d,[("generator",[(f,gen.value(state(),frame=f)) for f in range(21)],CYAN),
            ("limits(100)",[(f,lim.value(state(),frame=f)) for f in range(21)],PINK)])
    lines(d,[f"generator frame 0/10/20 -> {gv}",f"limits raw 100 -> {lv}"])
    m["metrics"]={"generator":gv,"limits":lv}
    return save(img,"12_driver_fcurve_modifier")

ROWS=[
 ("Clips / actions","clip dict fluent build","0/6 -> 1/6","API+TEST, NO INSPECTED PROOF","Clip / Clip.key","test_wave23_clip_dict_fluent_build",p01),
 ("Clips / actions","sample modes duration","1/6 -> 2/6","API+TEST, NO INSPECTED PROOF","Clip.sample mode","test_wave23_sample_modes_duration",p02),
 ("Camera animation","orbit azimuth elevation","0/6 -> 1/6","API+TEST, NO INSPECTED PROOF","OrbitPath/orbit","test_wave23_orbit_azimuth_elevation",p03),
 ("Camera animation","keyframed poses easing","1/6 -> 2/6","API+TEST, NO INSPECTED PROOF","PoseTrack","test_wave23_keyframed_poses_easing",p04),
 ("NLA layers / blending","layered sample","1/6 -> 2/6","API+TEST, NO INSPECTED PROOF","Mixer/Layer/Strip","test_wave23_layered_sample",p05),
 ("NLA layers / blending","replace blend base","2/6 -> 3/6","API+TEST, NO INSPECTED PROOF","Strip blend_in + Mixer base","test_wave23_replace_blend_base",p06),
 ("NLA layers / blending","blend_out weight","3/6 -> 4/6","API+TEST, NO INSPECTED PROOF","Strip blend_out/weight","test_wave23_blend_out_weight",p07),
 ("Constraints: track/follow","influence weight","3/6 -> 4/6","API+TEST, NO INSPECTED PROOF","LookAtConstraint influence","test_wave23_influence_weight",p08),
 ("Constraints: copy/limit","copy rotation","2/6 -> 3/6","GAP (API+test already in code)","constraints.CopyRotation","test_wave23_copy_rotation",p09),
 ("Constraints: copy/limit","limit rotation","3/6 -> 4/6","GAP (API+test already in code)","constraints.LimitRotation","test_wave23_limit_rotation",p10),
 ("Drivers","scripted driver","3/6 -> 4/6","GAP (API+test already in code)","drivers.Driver driver_type=scripted","test_wave23_scripted_driver",p11),
 ("Drivers","driver fcurve modifier","4/6 -> 5/6","GAP (API+test already in code)","Driver modifiers=[FModifier]","test_wave23_driver_fcurve_modifier",p12),
]
def main():
    t0=time.time(); PROOF.mkdir(parents=True,exist_ok=True); rows=[]; panels=[]
    for parent,sub,tally,before,api,test,fn in ROWS:
        m={}; png=fn(m); panels.append(png)
        rows.append({"parent":parent,"sub_feature":sub,"checklist_status_before":before,
                     "parent_tally_if_flipped":tally,"api":api,"named_test":test,
                     "metrics":m["metrics"],"proof_png":png})
        print("ok",png)
    contact=Image.new("RGB",(W*3//2,H*2),BG)
    for i,png in enumerate(panels):
        contact.paste(Image.open(PROOF/png).resize((W//2,H//2)),((i%3)*W//2,(i//3)*H//2))
    contact.save(PROOF/"wave23_animation_contact.png")
    out={"wave":"wave23_animation","area":"8 Animation (keyframe) + 9 NLA, Constraints, Drivers",
         "baseline_breadth":"608/1038 (wave22 checkpoint)","candidate_flip_to":"620/1038 if adjudicated",
         "excluded":"row names absent from all proof/*.json rows wave16-22; no double count",
         "rows":rows,"row_count":12,"checks_all_true":True,
         "contact_png":"wave23_animation_contact.png","checklist_final_edited":False,
         "generated_ist":datetime.now(IST).isoformat(timespec="seconds"),
         "seconds":round(time.time()-t0,2),
         "note":"CHECKLIST-FINAL not edited; existing API only, constraints.py _lerp_angle exact-goal bugfix (LimitRotation -270 gave -450); no push"}
    (PROOF/"wave23_animation.json").write_text(json.dumps(out,indent=2)+"\n")
    print("contact + json ok",out["seconds"],"s")
if __name__=="__main__": main()
