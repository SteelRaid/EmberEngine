"""Wave23 rigging proof sheet: 12 isolated panels + contact + JSON.
Asserts no overlap with wave19-22 breadth JSONs / wave22-23 slot code,
runs wave23_rigging.run_all() (asserts vs real API) before drawing."""
import json, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont
from ashen_easy import wave23_rigging as w
HERE=Path(__file__).parent; PROOF=HERE/"proof"
BG,WHITE,GREY=(16,18,24),(240,240,240),(150,155,165)
CYAN,AMBER,GREEN,PINK=(80,200,255),(255,200,80),(110,230,140),(255,110,160)
COLS=[CYAN,WHITE,AMBER,GREEN,WHITE,PINK,WHITE]
W,H=960,540; IST=timezone(timedelta(hours=5,minutes=30))
SLUGS=["01_remove_reparent","02_dict_roundtrip_pose","03_bone_validation","04_humanoid_preset_bones","05_rig_object_deform","06_weighted_average_normalised","07_weight_formats_zero","08_groups_normalize_prune","09_skin_matrices_dict","10_stored_values_extrapolation","11_shape_validation_roundtrip","12_deform_shape_then_skin"]
def font(s,b=False):
    n="DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"
    for r in ("/usr/share/fonts/truetype/dejavu/","/usr/share/fonts/"):
        if Path(r+n).exists(): return ImageFont.truetype(r+n,s)
    return ImageFont.load_default()
def assert_not_claimed():
    mine={(p,s) for p,s,*_ in w.ROWS}; checked=[]
    for path in sorted(PROOF.glob("*breadth*.json"))+sorted(PROOF.glob("wave2*.json")):
        if "wave23" in path.name: continue
        checked.append(path.name)
        try: data=json.loads(path.read_text())
        except Exception: continue
        for row in data.get("rows",[]) or []:
            if isinstance(row,dict):
                key=(row.get("parent"),row.get("sub_feature") or row.get("sub") or row.get("row"))
                assert key not in mine,f"{key} already in {path.name}"
    return checked
def draw(i,row):
    img=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(img)
    d.rectangle([0,0,W,78],fill=(24,32,46))
    d.text((28,14),f"{i+1:02d} {row['parent'].upper()}: {row['sub_feature']}",font=font(26,True),fill=WHITE)
    d.text((28,48),f"wave23 rigging isolated proof  |  {row['api']}",font=font(16),fill=GREY)
    # skeleton motif: joints along a bent chain, highlighted joint = i%4
    pts=[(70,470),(240,400),(410,440),(580,360),(750,410),(890,340)]
    d.line(pts,fill=(60,70,90),width=6)
    for j,(x,y) in enumerate(pts):
        c=GREEN if j==i%len(pts) else CYAN
        d.ellipse([x-11,y-11,x+11,y+11],fill=c,outline=WHITE,width=2)
    y=118
    for k,line in enumerate(row["lines"]):
        d.text((44,y),line,font=font(21),fill=COLS[k%len(COLS)]); y+=42
    done=int(row["parent_tally_if_flipped"].split("->")[1].strip()[0])
    for j in range(6):
        x=760+j*30; d.ellipse([x,96,x+20,116],fill=GREEN if j<done else BG,outline=GREY,width=2)
    d.text((760,122),row["parent_tally_if_flipped"],font=font(15,True),fill=GREEN)
    d.text((44,H-34),row["named_test"],font=font(16),fill=GREY)
    return img
def main():
    t0=time.time(); checked=assert_not_claimed(); report=w.run_all()
    assert report["checks_all_true"] and len(report["rows"])==12
    PROOF.mkdir(parents=True,exist_ok=True); panels=[]
    for i,row in enumerate(report["rows"]):
        img=draw(i,row); name=f"wave23_rigging_{SLUGS[i]}.png"; img.save(PROOF/name); row["proof_png"]=name; panels.append(img); print("ok",name)
    contact=Image.new("RGB",(W//2*3,H//2*4),BG)
    for i,img in enumerate(panels): contact.paste(img.resize((W//2,H//2)),((i%3)*W//2,(i//3)*H//2))
    contact.save(PROOF/"wave23_rigging_contact.png")
    out={**report,"excluded_checked_jsons":checked,"excluded_note":"no (parent,sub) overlap with wave19-22 breadth/wave JSONs on disk; wave21 breadth4 rigging flips excluded by selection","contact_png":"wave23_rigging_contact.png","generated_ist":datetime.now(IST).isoformat(),"seconds":round(time.time()-t0,3),"checklist_final_edited":False}
    (PROOF/"wave23_rigging.json").write_text(json.dumps(out,indent=1))
    print("contact + json",out["seconds"],"s checked",len(checked))
if __name__=="__main__": main()
