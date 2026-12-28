"""Wave25 GEOMETRY proof: occlusion/LOD/instance-on-points/custom attrs.

Panels (top-down diagrams of the real computed data, not renders):
1 occlusion culling  2 LOD switching  3 terrain height+slope scatter,
instance colour/scale attributes  4 grid spacing/jitter + point attrs
5 custom attribute -> material slots + particles/trails  6 presets
Writes proof/wave25_geometry.png + .json with checks and timings.
Run: python3 proof_wave25_geometry.py
"""
import json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw
from ashen_easy.scatter import (scatter_points, grid_points, instance_on_points,
    color_ramp_attribute, random_attribute, noise_attribute, remap_attribute,
    slope_mask, height_mask, noise_mask, forest, rocks, scatter_preset,
    cheat_sheet, instance_on_particles, trail_ribbons, SCATTER_PRESETS)
from ashen_easy.instancing import occlusion_mask, lod_level, lod_levels, lod_groups, select_instances
from ashen_easy.mesh_ops import (set_custom_attribute, get_custom_attribute,
    custom_attribute_names, apply_custom_attribute_materials, transform_mesh)
from ashen_easy.scene_graph import box_mesh

checks = {}
def ok(name, cond):
    checks[name] = bool(cond)
    assert cond, name

# 1 occlusion: big occluder hides the one directly behind, side one kept
centres = np.array([[0,10,0],[0,20,0],[6,20,0],[-6,18,0],[0,30,0]], float)
radii = np.array([2.0,1.0,1.0,1.0,0.8])
keep_occ = occlusion_mask(centres, radii, (0,0,0))
ok("occlusion_hides_behind", keep_occ.tolist() == [True,False,True,True,False])
ok("occlusion_partial_kept", occlusion_mask([[4.0,20,0]],[1.0],(0,0,0),
    occluder_centres=[[0,10,0]], occluder_radii=[2.0])[0])
_, stats = select_instances(centres, radii, eye=(0,0,0), occlude=True)
ok("select_instances_occlusion_stage", stats["after_occlusion"] == 3)

# 2 LOD switching + hysteresis + groups composing with occlusion keep
ok("lod_levels", [lod_level(d,(8,15)) for d in (5,8,20)] == [0,1,2])
ok("lod_hysteresis_no_flicker", lod_level(8.5,(8,15),previous=0,hysteresis=0.2)==0
   and lod_level(10,(8,15),previous=0,hysteresis=0.2)==1)
groups = lod_groups(centres,(0,0,0),(12,22),keep=keep_occ)
ok("lod_groups_after_occlusion", sum(len(v) for v in groups.values())==3)
rng = np.random.default_rng(7)
field = rng.uniform(-40,40,(300,2)); field3 = np.c_[field, np.zeros(300)]
lv = lod_levels(field3,(0,0,0),(10,20,35))
ok("lod_field_all_levels", set(lv.tolist())=={0,1,2,3})

# 3 terrain: height fn + slope mask + instance colour/scale attributes
terrain = lambda x,y: 1.2*math.sin(x*0.35)*math.cos(y*0.3) + 0.08*x
pts = scatter_points(160, size=(24,16), seed=3, height=terrain,
                     mask=slope_mask(terrain, 28), on_shortfall="return")
ok("height_terrain_followed", all(abs(p[2]-terrain(p[0],p[1]))<1e-9 for p in pts.positions))
ok("slope_mask_keeps_gentle", slope_mask(terrain,28).slope_degrees(0,0) < 28
   and slope_mask(lambda x,y: 2*x, 28)(0,0) < 0.05)
ok("height_mask", height_mask(terrain, low=-0.5, high=0.5)(0,0) > 0.9)
masked = scatter_points(60, size=(20,14), seed=5, mask=noise_mask(seed=2),
                        on_shortfall="return")
ok("noise_mask_density_attr", "density" in masked.attributes and len(masked)>0)
pts = color_ramp_attribute(pts, "u", [(0,"#2255ff"),(0.5,"#22cc66"),(1,"#ff4422")])
pts = pts.with_attribute("scale", lambda p,i: 0.6+0.8*((p[0]+12)/24))
inst = instance_on_points(pts, variants={"shape":"cone","radius":0.5,"height":1.6}, seed=3)
items = inst.to_items()
ok("color_per_instance", len({it["color"] for it in items}) > 20)
ok("scale_attribute_wired", max(i.scale[0] for i in inst) > 1.2 > min(i.scale[0] for i in inst))

# 4 grid distribution/spacing/jitter + point attributes
grid = scatter_points(25, shape="grid", size=(8,8), spacing=2.0, seed=1)
xs = sorted({round(p[0],6) for p in grid.positions})
ok("grid_distribution_spacing", len(grid)==25 and xs==[-4,-2,0,2,4])
jit = scatter_points(25, shape="grid", size=(8,8), spacing=2.0, jitter=0.4, seed=1)
ok("grid_jitter", jit.positions != grid.positions and
   all(abs(a[0]-b[0])<=0.4+1e-9 for a,b in zip(jit.positions,grid.positions)))
cloud = grid_points(rows=4, cols=5, spacing=1.5)
cloud = cloud.with_attribute("w", 2.0).with_attribute("v", list(range(20)))
cloud = cloud.with_attribute("f", lambda p,i: i*0.5)
ok("with_attribute_scalar_list_fn", cloud.attribute("w")==[2.0]*20
   and cloud.attribute("v")[7]==7 and cloud.attribute("f")[4]==2.0)
ok("filter_attribute", len(cloud.filter_attribute("v", lo=10))==10
   and len(cloud.filter(lambda p,i,a: a["v"][i]<5))==5)
cloud2 = remap_attribute(noise_attribute(random_attribute(cloud,"r",seed=4),"n",seed=4),
                         "n", (0,1), (10,20))
ok("random_noise_remap_attrs", all(10<=v<=20 for v in cloud2.attribute("n")))
joined = cloud.join(cloud.transformed(translate=(10,0,0)))
ok("join_transform_roundtrip", len(joined)==40 and joined.bounds()[1][0]>=10)
try:
    scatter_points(500, size=(4,4), min_distance=2.0, seed=1, attempts=2000)
    ok("shortfall_raises", False)
except Exception as e:
    ok("shortfall_raises", "on_shortfall" in str(e))
try:
    instance_on_points(cloud, variants={"pine":{"shape":"cone"}})
    bad = cloud.with_attribute("variant", ["pien"]*20)
    instance_on_points(bad, variants={"pine":{"shape":"cone"}})
    ok("instance_errors_explain", False)
except Exception as e:
    ok("instance_errors_explain", "pine" in str(e))

# 5 custom attributes -> material slots; particles + trails
box = box_mesh("Heat", size=(2,2,2))
# add 2 extra slots via scene_graph API if present, else rebuild slots list
try:
    box.add_slot("orange"); box.add_slot("red")
except Exception:
    from ashen_easy.scene_graph import MaterialSlot
    box.material_slots += [MaterialSlot("orange"), MaterialSlot("red")]
heat = set_custom_attribute(box, "heat", lambda i,p: p[2]/2.0)
ok("custom_attribute_set_get", custom_attribute_names(heat)["point"]==["heat"]
   and max(get_custom_attribute(heat,"heat"))==1.0)
ok("custom_attribute_input_untouched", custom_attribute_names(box)["point"]==[])
slotted = apply_custom_attribute_materials(heat, "heat", [0.25,0.75])
ok("custom_attribute_drives_materials", set(slotted.face_materials)=={0,1,2}
   and custom_attribute_names(slotted)["point"]==["heat"])
moved = transform_mesh(heat, translate=(5,0,0))
ok("custom_attribute_survives_transform", get_custom_attribute(moved,"heat")==get_custom_attribute(heat,"heat"))
particles = [{"position":(i*0.4, math.sin(i)*0.5, i*0.15), "age":i*0.1,
              "lifetime":1.0, "velocity":(1,0,0.4)} for i in range(11)]
pinst = instance_on_particles(particles, variants={"shape":"sphere","radius":0.12})
pitems = pinst.to_items()
ok("particle_instance_age_color_scale", pitems[0]["color"]=="#ffffff"
   and pinst.instances[0].scale[0] > pinst.instances[-1].scale[0]
   and pinst.instances[-1].attributes["age_frac"]==1.0)
trail = trail_ribbons([[(i*0.4, math.sin(i)*0.5, i*0.15) for i in range(11)]], width=0.08)
ok("trail_ribbons", len(trail["faces"])==10 and len(trail["vertices"])==22)

# 6 presets: forest/rocks colour variation, names, cheat sheet
fset, rset = forest(count=40, seed=7), rocks(count=40, seed=11)
ok("forest_rocks_counts", len(fset)==40 and len(rset)==40)
ok("rock_color_variation", len({i.attributes.get("color") for i in rset})>3)
ok("preset_names_cheat_sheet", set(SCATTER_PRESETS)=={"forest","rocks"}
   and "instance_on_points" in cheat_sheet()
   and len(scatter_preset("rocks", count=5))==5)

# timing (light): LOD 100k, occlusion 20k targets x 64 occluders, scatter+instance 10k
def timed(fn):
    t0=time.perf_counter(); out=fn(); return out, round((time.perf_counter()-t0)*1000,1)
big = rng.uniform(-80,80,(100_000,3))
_, t_lod = timed(lambda: lod_levels(big,(0,0,0),(10,25,60)))
occ_c = rng.uniform(-20,20,(64,3)); occ_c[:,1]=np.abs(occ_c[:,1])+5
tgt = rng.uniform(-40,40,(20_000,3)); tgt[:,1]=np.abs(tgt[:,1])+15
keep_big, t_occ = timed(lambda: occlusion_mask(tgt, np.ones(20_000), (0,0,0),
                                                occluder_centres=occ_c,
                                                occluder_radii=np.full(64,2.0)))
_, t_scatter = timed(lambda: instance_on_points(
    scatter_points(10_000, size=(60,40), seed=9), variants={"shape":"cone"}, seed=9))
timing = {"lod_100k_ms":t_lod, "occlusion_20k_x_64occluders_ms":t_occ,
          "occlusion_kept":int(keep_big.sum()), "scatter_instance_10k_ms":t_scatter}

# ---- draw panels ----
W,H = 1440, 960; img = Image.new("RGB",(W,H),(18,20,26)); d = ImageDraw.Draw(img)
def panel(idx,title):
    x0,y0 = (idx%3)*480, (idx//3)*480
    d.rectangle([x0+6,y0+6,x0+474,y0+474], outline=(90,100,120), width=2)
    d.text((x0+16,y0+14), title, fill=(240,240,240)); return x0,y0
def dot(x0,y0,x,y,r,color,scale=11,cx=240,cy=250):
    px,py = x0+cx+x*scale, y0+cy-y*scale
    d.ellipse([px-r,py-r,px+r,py+r], fill=color); return px,py
x0,y0 = panel(0,"1 occlusion culling (red X = culled)")
dot(x0,y0,0,-14,7,(255,255,0),scale=11)  # eye below
for c,r,k in zip(centres,radii,keep_occ):
    px,py = dot(x0,y0,c[0],c[1]-14,r*11,(80,200,120) if k else (120,60,60),scale=11)
    if not k:
        d.line([px-10,py-10,px+10,py+10],fill=(255,60,60),width=3)
        d.line([px-10,py+10,px+10,py-10],fill=(255,60,60),width=3)
d.text((x0+16,y0+440),f"kept {int(keep_occ.sum())}/5  eye=yellow",fill=(200,200,200))
x0,y0 = panel(1,"2 LOD switching (rings 10/20/35)")
cols=[(80,220,120),(240,200,60),(240,130,50),(200,70,70)]
for ring in (35,20,10):
    rr=ring*3.4; d.ellipse([x0+240-rr,y0+250-rr,x0+240+rr,y0+250+rr],outline=(70,80,100))
for p,l in zip(field,lv): dot(x0,y0,p[0],p[1],3,cols[l],scale=3.4)
d.text((x0+16,y0+440),"green L0 full -> red L3 far",fill=(200,200,200))
x0,y0 = panel(2,"3 terrain slope-mask + colour/scale attrs")
for it,i in zip(items,inst):
    c=it["color"].lstrip("#"); rgb=tuple(int(c[j:j+2],16) for j in (0,2,4))
    dot(x0,y0,i.position[0],i.position[1],max(2,int(5*i.scale[0])),rgb,scale=15)
d.text((x0+16,y0+440),f"{len(inst)} instances, colour by u, size by scale attr",fill=(200,200,200))
x0,y0 = panel(3,"4 grid spacing=2 (left) jitter=0.4 (right)")
for p in grid.positions: dot(x0,y0,p[0]-6,p[1],4,(120,200,255),scale=16)
for p in jit.positions: dot(x0,y0,p[0]+6,p[1],4,(255,180,90),scale=16)
x0,y0 = panel(4,"5 custom attr heat->slots | particle age")
for i,f_ in enumerate(slotted.faces):
    slot=slotted.face_materials[i]
    d.rectangle([x0+40+i*55,y0+90,x0+85+i*55,y0+190],
                fill=[(60,90,200),(240,160,50),(230,60,40)][slot])
    d.text((x0+52+i*55,y0+200),f"s{slot}",fill=(220,220,220))
for it,i in zip(pitems,pinst):
    c=it["color"].lstrip("#"); rgb=tuple(int(c[j:j+2],16) for j in (0,2,4))
    dot(x0,y0,i.position[0]-2,i.position[1]-2.2,max(3,int(14*i.scale[0])),rgb,scale=42)
d.text((x0+16,y0+440),"face slots from heat attr; particles white->grey, shrink",fill=(200,200,200))
x0,y0 = panel(5,"6 forest + rocks presets (per-instance colour)")
for i in fset: dot(x0,y0,i.position[0],i.position[1]+6,5,(70,180,90),scale=11)
for i in rset:
    c=(i.attributes.get("color") or "#888888").lstrip("#")
    rgb=tuple(int(c[j:j+2],16) for j in (0,2,4)) if len(c)==6 else (140,140,140)
    dot(x0,y0,i.position[0],i.position[1]-8,5,rgb,scale=11)
d.text((x0+16,y0+440),f"forest {len(fset)} rocks {len(rset)} rock colours {len({i.attributes.get('color') for i in rset})}",fill=(200,200,200))

os.makedirs(os.path.join(os.path.dirname(__file__),"proof"),exist_ok=True)
png=os.path.join(os.path.dirname(__file__),"proof","wave25_geometry.png")
img.save(png)
report={"checks":checks,"passed":sum(checks.values()),"total":len(checks),
        "timing":timing,"occlusion_keep":keep_occ.tolist(),
        "lod_hist":{str(k):int((lv==k).sum()) for k in range(4)},
        "instances":len(inst),"distinct_instance_colors":len({it['color'] for it in items})}
with open(os.path.join(os.path.dirname(__file__),"proof","wave25_geometry.json"),"w") as fh:
    json.dump(report,fh,indent=1)
print(json.dumps(report,indent=1)); print(png)
