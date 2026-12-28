"""Wave23 rigging isolated probes: 12 unflipped API+TEST rows.

Frozen CHECKLIST-FINAL area 10 (Rigging/Skinning/ShapeKeys), excluding
rows already flipped wave19-22 (wave21 breadth4 flipped FK rotate/
accumulates/euler, IK default-pole/too-close/validation, rest-pose).
Baseline breadth 608, advanced 101 (wave22 checkpoint). Each probe
asserts against real rigging.py before returning metrics.
"""
from __future__ import annotations
import math
try:
    from .rigging import (Armature, Rig, ShapeKeys, deform, humanoid,
                          normalize_weights, prune_weights, skin,
                          weights_from_groups)
except ImportError:
    from rigging import (Armature, Rig, ShapeKeys, deform, humanoid,
                         normalize_weights, prune_weights, skin,
                         weights_from_groups)

ROWS = [
 ("Armature bones","remove reparent","3/6 -> 4/6","Armature.remove_bone/set_parent","test_wave23_remove_reparent"),
 ("Armature bones","dict roundtrip pose","4/6 -> 5/6","Armature.to_dict/from_dict","test_wave23_dict_roundtrip_pose"),
 ("Armature bones","bone validation","5/6 -> 6/6 DONE","Armature.add_bone/add_chain","test_wave23_bone_validation"),
 ("Humanoid rig preset","humanoid preset bones","0/6 -> 1/6","humanoid()","test_wave23_humanoid_preset_bones"),
 ("Humanoid rig preset","rig object deform","1/6 -> 2/6","Rig.deform/solve_ik/reset_pose","test_wave23_rig_object_deform"),
 ("Skinning weights","weighted average normalised","2/6 -> 3/6","skin() LBS","test_wave23_weighted_average_normalised"),
 ("Skinning weights","weight formats zero","3/6 -> 4/6","skin() weight formats/on_zero","test_wave23_weight_formats_zero"),
 ("Skinning weights","groups normalize prune","4/6 -> 5/6","weights_from_groups/normalize/prune","test_wave23_groups_normalize_prune"),
 ("Skinning weights","skin matrices dict","5/6 -> 6/6 DONE","Armature.skin_matrices()+skin()","test_wave23_skin_matrices_dict"),
 ("Shape keys","stored values extrapolation","2/6 -> 3/6","ShapeKeys.set/blend(clamp)","test_wave23_stored_values_extrapolation"),
 ("Shape keys","shape validation roundtrip","3/6 -> 4/6","ShapeKeys add/blend/to_dict","test_wave23_shape_validation_roundtrip"),
 ("Shape keys","deform shape then skin","4/6 -> 5/6","deform(shape_keys=...)","test_wave23_deform_shape_then_skin"),
]
def chain():
    a=Armature(); a.add_chain(["upper","fore","hand"],[(0,0,1.4),(.3,0,1.4),(.55,0,1.4),(.7,0,1.4)]); return a
def close(a,b): assert math.dist(a,b)<1e-9,(a,b)
def raises(fn):
    try: fn()
    except ValueError as e: return str(e)[:60]
    raise AssertionError("expected ValueError")

def p1():
    a=chain(); e=raises(lambda:a.remove_bone("fore"))
    a.remove_bone("fore",reparent_children=True)
    assert a["hand"].parent=="upper" and a.names==["upper","hand"]
    cyc=raises(lambda:a.set_parent("upper","hand"))
    a.set_parent("hand",None); assert a.roots==["upper","hand"]
    return {"lines":["remove fore (has child) refused","remove fore reparent_children=True","hand.parent: fore -> upper","names now [upper, hand]","cycle upper->hand refused","set_parent(hand,None) roots=[upper,hand]"],"metrics":{"hand_parent":"upper","roots":a.roots}}
def p2():
    a=chain(); a.rotate("upper",(0,0,1),30); a.move("upper",(.1,0,0))
    c=Armature.from_dict(a.to_dict()); close(c.tail("fore"),a.tail("fore")); close(c.head("upper"),(.1,0,1.4)); close(a.copy().tail("hand"),a.tail("hand"))
    return {"lines":["rotate upper 30deg Z + move x+0.1",f"fore tail {tuple(round(x,4) for x in a.tail('fore'))}","to_dict -> from_dict clone","clone fore tail identical (dist<1e-9)","clone upper head (0.1, 0, 1.4)","copy() hand tail identical"],"metrics":{"fore_tail":list(a.tail("fore")),"clone_dist":math.dist(c.tail("fore"),a.tail("fore"))}}
def p3():
    a=Armature(); a.add_bone("hips",(0,0,1),(0,0,1.2)); errs=[]
    for fn in [lambda:a.add_bone("hips",(0,0,0),(0,0,1)),lambda:a.add_bone("spine",(0,0,1.2),(0,0,1.4),parent="nope"),lambda:a.add_bone("dot",(0,0,0),(0,0,0)),lambda:a.add_bone("bad",(0,0,float('inf')),(0,0,1)),lambda:a.bone("nope"),lambda:a.add_chain(["x"],[(0,0,0),(1,0,0),(2,0,0)])]:
        errs.append(raises(fn))
    assert a.names==["hips"]
    return {"lines":["duplicate hips refused","unknown parent 'nope' refused","zero-length dot refused","non-finite inf refused","unknown lookup refused","bad chain count refused, nothing added","names still [hips] only"],"metrics":{"rejected":len(errs),"names":a.names}}
def p4():
    a=humanoid(height=1.8); need=["hips","spine","chest","neck","head","upper_arm.L","forearm.R","hand.L","thigh.L","shin.R","foot.L"]
    assert all(n in a for n in need); close(a.tail("head"),(0,0,1.8))
    assert abs(a.head("upper_arm.L")[0]+a.head("upper_arm.R")[0])<1e-9 and a.tail("foot.L")[2]<0.05
    r=a.solve_ik("thigh.L","shin.L",target=(.09,.3,.5),pole=(.09,1,.5)); assert r.reached
    return {"lines":[f"humanoid(1.8) bones: {len(a.names)}",", ".join(need[:6]),", ".join(need[6:]),"head tail (0,0,1.8) exact height","arms symmetric L/R, foot z<0.05","leg IK thigh.L->shin.L reached"],"metrics":{"bones":len(a.names),"names":a.names,"head_tail":list(a.tail("head"))}}
def p5():
    a=humanoid(); verts=[a.head("hand.L"),a.head("foot.L"),(0,0,1.2)]; rig=Rig(a,verts)
    for g,w in zip(rig.deform(),verts): close(g,w)
    rig.solve_ik("upper_arm.L","forearm.L",target=(.3,.3,1.2),pole=(.3,-1,1.4)); moved=rig.deform(); d=math.dist(moved[0],verts[0]); assert d>0.05
    rig.reset_pose()
    for g,w in zip(rig.deform(),verts): close(g,w)
    return {"lines":["Rig(humanoid, 3 verts) auto-weights","rest deform == input verts exact","solve_ik upper_arm.L target (.3,.3,1.2)",f"hand vertex moved {d:.3f} m (>0.05)","reset_pose -> deform == rest exact"],"metrics":{"hand_moved":d}}
def p6():
    a=chain(); a.rotate("fore",(0,1,0),90)
    got=skin([(.55,0,1.4)],[{"upper":2,"fore":2}],a)[0]; close(got,(.425,0,1.275))
    got2=skin([(.55,0,1.4)],[{"upper":1,"fore":1}],a)[0]; close(got2,got)
    return {"lines":["fore rotated 90deg (points down)","wrist (.55,0,1.4) weights upper:2 fore:2","upper-only -> (.55,0,1.4) fore-only -> (.3,0,1.15)","blend -> (0.425, 0, 1.275) exact midpoint","weights 1:1 give identical result","=> normalised weighted average"],"metrics":{"blended":list(got)}}
def p7():
    a=chain(); a.rotate("upper",(0,1,0),-90); verts=[(.3,0,1.4)]*4
    out=skin(verts,["upper",("upper",3),[("upper",1)],{}],a)
    for g in out[:3]: close(g,(0,0,1.7))
    close(out[3],(.3,0,1.4)); raises(lambda:skin(verts,["upper",("upper",3),[("upper",1)],{}],a,on_zero="error"))
    raises(lambda:skin([(0,0,0)],[{"nope":1}],a)); raises(lambda:skin(verts,["upper"],a))
    return {"lines":["upper rotated -90deg, elbow vert (.3,0,1.4)","format 'upper'        -> (0,0,1.7)","format ('upper',3)    -> (0,0,1.7)","format [('upper',1)]  -> (0,0,1.7)","format {} zero-weight -> stays (.3,0,1.4)","on_zero='error' / unknown / count mismatch refused"],"metrics":{"zero_stays":list(out[3])}}
def p8():
    w=weights_from_groups({"upper":[0,1],"fore":{1:3}},2); assert w[0]=={"upper":1.0}
    n=normalize_weights(w); assert abs(n[1]["fore"]-.75)<1e-9 and abs(sum(n[1].values())-1)<1e-9
    pr=prune_weights([{"a":.6,"b":.3,"c":.1}],max_bones=2); assert set(pr[0])=={"a","b"} and abs(sum(pr[0].values())-1)<1e-9
    raises(lambda:weights_from_groups({"upper":[5]},2))
    return {"lines":["groups upper:[0,1] fore:{1:3}","vert0 {upper:1.0}","vert1 normalised fore=0.75 upper=0.25 sum=1","prune a.6/b.3/c.1 max2 -> {a,b} renormalised sum=1","out-of-range group index 5 refused"],"metrics":{"vert1":n[1],"pruned":pr[0]}}
def p9():
    a=chain(); a.rotate("upper",(0,1,0),-90); mats=a.skin_matrices()
    assert set(mats)=={"upper","fore","hand"}
    got=skin([(.3,0,1.4)],["upper"],mats)[0]; close(got,(0,0,1.7))
    got2=skin([(.3,0,1.4)],["upper"],a)[0]; close(got,got2)
    return {"lines":["skin_matrices() dict keys [upper,fore,hand]","upper rotated -90deg","skin(vert, ['upper'], matrices_dict)","-> (0,0,1.7) posed elbow exact","identical to skin(..., armature) result"],"metrics":{"result":list(got),"keys":sorted(mats)}}
def keys():
    base=[(0,0,0),(1,0,0),(0,1,0)]; k=ShapeKeys(base); k.add("up",[(0,0,1),(1,0,1),(0,1,1)]); k.add_delta("wide",[(0,0,0),(1,0,0),(0,0,0)]); return base,k
def p10():
    base,k=keys(); k.set("up",2.0); close(k.blend()[0],(0,0,2)); close(k.blend(clamp=True)[0],(0,0,1)); k.reset(); assert k.blend()==base
    return {"lines":["shape 'up' lifts z +1","set('up', 2.0) stored value","blend() -> (0,0,2) extrapolation","blend(clamp=True) -> (0,0,1)","reset() -> blend == base exact"],"metrics":{"extrapolated":[0,0,2],"clamped":[0,0,1]}}
def p11():
    base,k=keys(); errs=[raises(lambda:k.add("up",base)),raises(lambda:k.add("short",[(0,0,0)])),raises(lambda:k.blend({"nope":1}))]
    c=ShapeKeys.from_dict(k.to_dict()); close(c.blend({"wide":1})[1],(2,0,0))
    return {"lines":["duplicate 'up' refused","wrong vertex count refused","unknown key 'nope' in blend refused","to_dict -> from_dict clone","clone blend wide=1 vert1 -> (2,0,0) exact"],"metrics":{"rejected":len(errs)}}
def p12():
    a=chain(); base=[(.55,0,1.4)]; k=ShapeKeys(base); k.add_delta("reach",[(.1,0,0)]); a.rotate("upper",(0,1,0),-90)
    got=deform(base,["upper"],a,shape_keys=k,shape_weights={"reach":1})[0]; close(got,(0,0,2.05))
    no_shape=deform(base,["upper"],a)[0]
    return {"lines":["wrist vert (.55,0,1.4), shape reach +0.1 X (rest)","upper rotated -90deg: +X becomes +Z","deform shape-then-skin -> (0,0,2.05)","= 1.4 + 0.55 + 0.10 exact",f"without shape -> {tuple(round(x,3) for x in no_shape)}"],"metrics":{"result":list(got),"without_shape":list(no_shape)}}
PROBES=[p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12]
def run_all():
    rows=[]
    for (parent,sub,tally,api,test),fn in zip(ROWS,PROBES):
        r=fn(); rows.append({"parent":parent,"sub_feature":sub,"parent_tally_if_flipped":tally,"api":api,"named_test":test,"prior_status":"API+TEST, NO INSPECTED PROOF","lines":r["lines"],"metrics":r["metrics"],"check":True})
    return {"wave":"wave23_rigging","baseline_breadth":608,"advanced":101,"candidate_flip_to":620,"rows":rows,"checks_all_true":all(r["check"] for r in rows)}
if __name__=="__main__":
    import json; print(json.dumps(run_all(),indent=1))
