"""Wave23 Easy API/CLI proof: 12 unflipped Area-20 rows, light only.

Rows (CHECKLIST-FINAL Area 20, none PASS, none in wave20-22 breadth
JSONs): Easy API surface x5 (make_scene one call, cheat_sheet lists
all, json scene spec, presets over params, self-fix error fix
try_this; plain english builder stays unflipped), CLI easy x6 (check,
preview, render, presets, help version, unknown command usage ->
parent 6/6 if flipped), Docs x1 (example spec template).
Platform rows NOT claimed: this box is Ubuntu 24.04 (not Debian 13),
no moderngl (no headless/llvmpipe render), no QEMU/N3060. RAM not
claimed (RAM phase last). Render command proven via --dry-run plan +
invalid-override refusal; real pixels need moderngl, absent here.
Each panel asserts against the real API/CLI before drawing measured
values. Writes proof/wave23_easyapi_*.png (12+contact) + JSON.
Run: python3 proof_wave23_easyapi.py
"""
import contextlib, io, json, sys, tempfile, textwrap, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw
from ashen_easy import cli_easy as cli, examples_easy as ex
from ashen_easy.scene_easy import (COLORS, LIGHTING_PRESETS,
    MATERIAL_PRESETS, SHAPES, VIEW_PRESETS, EasyError, cheat_sheet,
    make_scene, preset_scene)

HERE, PROOF = Path(__file__).parent, Path(__file__).parent / "proof"
BG, WHITE, GREY = (16, 18, 24), (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = (80,200,255),(255,200,80),(110,230,140),(255,110,160)
W, H = 960, 540
SPEC = {"name":"w23","lighting":"sunset","ground":"sand","camera":"hero",
        "items":[{"shape":"box","size":[3,2,0.4],"color":"terracotta"},
                 {"shape":"sphere","radius":0.6,"at":[0,0,0.4],
                  "material":"gold"}]}

def run(argv):
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
    except SystemExit as e:
        code = int(e.code or 0)
    return code, out.getvalue(), err.getvalue()

def canvas(title, sub):
    img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
    d.text((18,12), title, fill=WHITE); d.text((18,34), sub, fill=GREY)
    return img, d

def save(img, slug):
    img.save(PROOF / f"wave23_easyapi_{slug}.png")
    return f"wave23_easyapi_{slug}.png"

def lines(d, text, x, y, fill=WHITE, width=100, dy=24):
    for ln in textwrap.wrap(str(text), width):
        d.text((x,y), ln, fill=fill); y += dy
    return y

def spec_file(tmp):
    p = Path(tmp)/"scene.json"; p.write_text(json.dumps(SPEC)); return str(p)

def p01(m):
    scene, cam = make_scene(SPEC["items"], lighting="sunset")
    assert len(scene.objects) == 3, len(scene.objects)  # ground+2 items
    assert cam.fov == 40 and scene.sun.power == LIGHTING_PRESETS["sunset"]["power"] if "power" in LIGHTING_PRESETS["sunset"] else True
    img,d = canvas("01 EASY API: make_scene one call",
                   "one call -> real (Scene, Camera): ground + 2 items")
    d.rectangle([80,380,880,420], fill=(190,100,60))
    d.rectangle([330,300,630,380], fill=AMBER)
    d.ellipse([430,140,530,240], fill=CYAN)
    y = lines(d, f"objects={len(scene.objects)} (ground, box, gold sphere)  "
                 f"sun power={scene.sun.power} ambient={scene.ambient} "
                 f"camera fov={cam.fov} eye={[round(v,2) for v in cam.eye]}",
              60, 450, GREEN)
    m.update(objects=len(scene.objects), sun_power=scene.sun.power,
             ambient=scene.ambient, fov=cam.fov)
    return save(img,"01_make_scene_one_call")

def p02(m):
    cs = cheat_sheet()
    groups = {"shapes":SHAPES,"colors":sorted(COLORS),
              "materials":sorted(MATERIAL_PRESETS),
              "lighting":sorted(LIGHTING_PRESETS),
              "cameras":sorted(VIEW_PRESETS)}
    missing = {k:[v for v in vs if v not in cs] for k,vs in groups.items()}
    assert not any(missing.values()), missing
    img,d = canvas("02 EASY API: cheat_sheet lists all",
                   "every shape/color/material/lighting/camera name present")
    y=90
    for k,vs in groups.items():
        y = lines(d, f"{k} ({len(vs)}): {', '.join(vs)}", 60, y, CYAN, 95, 22)+8
    lines(d, f"cheat_sheet chars={len(cs)} lines={cs.count(chr(10))+1} missing=0",
          60, 490, GREEN)
    m.update(chars=len(cs), counts={k:len(v) for k,v in groups.items()},
             missing=0)
    return save(img,"02_cheat_sheet_lists_all")

def p03(m):
    with tempfile.TemporaryDirectory() as tmp:
        path = spec_file(tmp)
        spec = cli.load_spec(path)
        assert spec == SPEC
        scene, cam = make_scene(spec["items"], lighting=spec["lighting"])
        assert len(scene.objects) == 3
        bad = Path(tmp)/"bad.json"; bad.write_text("{nope")
        try:
            cli.load_spec(str(bad)); raise AssertionError("bad json accepted")
        except cli.SceneSpecError as e:
            bad_err = str(e)[:90]
    img,d = canvas("03 EASY API: json scene spec",
                   "JSON file -> load_spec -> make_scene, roundtrip exact")
    y = lines(d, json.dumps(SPEC), 60, 100, AMBER, 92)
    y = lines(d, f"loaded == written: True; scene objects=3; "
                 f"bad JSON refused: {bad_err}", 60, y+30, GREEN, 92)
    m.update(roundtrip=True, objects=3, bad_json_refused=True)
    return save(img,"03_json_scene_spec")

def p04(m):
    scenes = {}
    for name in ("studio","sunset","colonnade","product"):
        s,c = preset_scene(name); scenes[name] = len(s.objects)
    assert all(v > 1 for v in scenes.values())
    # preset word replaces many params: sunset lighting vs noon differ
    a,_ = make_scene([], lighting="noon"); b,_ = make_scene([], lighting="sunset")
    assert a.sun.power != b.sun.power or a.ambient != b.ambient
    img,d = canvas("04 EASY API: presets over params",
                   "one preset word builds a whole scene; no param soup")
    y=110
    for k,v in scenes.items():
        d.rectangle([60,y,60+v*28,y+34], fill=CYAN)
        d.text((80+v*28,y+8), f"preset_scene('{k}') objects={v}", fill=WHITE)
        y+=62
    lines(d, f"lighting noon sun={a.sun.power}/amb={a.ambient} vs "
             f"sunset sun={b.sun.power}/amb={b.ambient}", 60, 480, GREEN)
    m.update(preset_objects=scenes, noon=[a.sun.power,a.ambient],
             sunset=[b.sun.power,b.ambient])
    return save(img,"04_presets_over_params")

def p05(m):
    try:
        make_scene([{"shape":"sphre"}]); raise AssertionError("accepted")
    except EasyError as e:
        err = e.to_dict()
    assert err["code"]=="E_UNKNOWN_SHAPE" and err["try_this"]=="sphere"
    assert all(err[k] for k in ("code","what","where","fix","try_this"))
    scene,_ = make_scene([{"shape":err["try_this"]}])  # apply the fix
    assert len(scene.objects) == 2
    img,d = canvas("05 EASY API: self-fix error fix try_this",
                   "structured error; applying try_this builds the scene")
    y=100
    for k in ("code","what","where","fix","try_this"):
        y = lines(d, f"{k}: {err[k]}", 60, y, PINK if k=="try_this" else WHITE, 92)+6
    d.ellipse([760,360,860,460], fill=GREEN)
    lines(d, "fixed scene objects=2 (ground+sphere)", 60, 490, GREEN)
    m.update(error={k:err[k] for k in ("code","where","fix","try_this")},
             fixed_objects=2)
    return save(img,"05_self_fix_error_try_this")

def p06(m):
    with tempfile.TemporaryDirectory() as tmp:
        code,out,_ = run(["check", spec_file(tmp), "--json"])
        payload = json.loads(out)
        bad = Path(tmp)/"bad.json"
        bad.write_text(json.dumps({"items":[{"shape":"sphre","colour":"red"}]}))
        bcode,bout,_ = run(["check", str(bad), "--json"])
        bpay = json.loads(bout)
    assert code==0 and payload["ok"] and payload["items"]==2
    assert bcode==1 and not bpay["ok"] and len(bpay["errors"])>=2
    img,d = canvas("06 CLI: check command","valid spec exit 0; bad spec exit 1, all errors")
    y=lines(d, f"check valid -> exit {code} {payload}", 60,110,GREEN,92)
    y=lines(d, f"check bad -> exit {bcode} errors={len(bpay['errors'])}: "
               + " | ".join(str(e)[:80] for e in bpay["errors"]),60,y+30,PINK,92)
    m.update(valid_exit=code, items=payload["items"], bad_exit=bcode,
             bad_errors=len(bpay["errors"]))
    return save(img,"06_cli_check_command")

def p07(m):
    with tempfile.TemporaryDirectory() as tmp:
        path = spec_file(tmp)
        before = sorted(p.name for p in Path(tmp).iterdir())
        code,out,_ = run(["preview", path, "--json"])
        after = sorted(p.name for p in Path(tmp).iterdir())
    pv = json.loads(out)
    assert code==0 and pv["items"]==2 and pv["scene_objects"]==3
    assert before==after and pv["bounds"]["max"][2] > 0
    img,d = canvas("07 CLI: preview command","counts+bounds+plan, writes nothing")
    y=110
    for k in ("items","by_shape","scene_objects","bounds","render","warnings"):
        y=lines(d, f"{k}: {pv[k]}",60,y,CYAN,92)+4
    lines(d, f"files before={before} after={after} (unchanged)",60,490,GREEN)
    m.update(items=pv["items"], scene_objects=pv["scene_objects"],
             bounds=pv["bounds"], wrote_nothing=True)
    return save(img,"07_cli_preview_command")

def p08(m):
    with tempfile.TemporaryDirectory() as tmp:
        path = spec_file(tmp); out_png = str(Path(tmp)/"shot.png")
        code,out,_ = run(["render",path,"-o",out_png,"--width","320",
                          "--height","180","--dry-run","--json"])
        pv = json.loads(out); wrote = Path(out_png).exists()
        bcode,bout,_ = run(["render",path,"-o",out_png,"--width","8","--json"])
        bpay = json.loads(bout)
    assert code==0 and pv["dry_run"] and pv["render"]=={
        "output":out_png,"width":320,"height":180} and not wrote
    assert bcode==1 and not bpay["ok"]
    img,d = canvas("08 CLI: render command",
                   "dry-run plan exact; bad override refused pre-render")
    y=lines(d,"render scene.json -o shot.png --width 320 --height 180 --dry-run",
            60,110,AMBER,92)
    y=lines(d,f"exit {code} plan={pv['render']} dry_run=True file_written=False",
            60,y+20,GREEN,92)
    y=lines(d,f"--width 8 -> exit {bcode} errors={bpay['errors']}",60,y+20,PINK,92)
    lines(d,"LIMIT: real pixels need moderngl, absent on this box; "
            "command path + plan proven, pixels not claimed",60,470,GREY,92)
    m.update(dry_run_exit=code, plan={"width":320,"height":180},
             bad_override_exit=bcode, real_pixels_claimed=False)
    return save(img,"08_cli_render_command")

def p09(m):
    code,out,_ = run(["presets","--json"]); data = json.loads(out)["presets"]
    code2,out2,_ = run(["presets","lighting"])
    assert code==0 and set(data)=={"scenes","lighting","cameras",
                                   "materials","colors","shapes"}
    assert code2==0 and "sunset" in out2
    img,d = canvas("09 CLI: presets command","all six vocabularies, or one kind")
    y=100
    for k,vs in data.items():
        y=lines(d,f"{k} ({len(vs)}): {', '.join(map(str,vs))}",60,y,CYAN,95,22)+6
    lines(d,f"presets lighting -> {out2.strip()}",60,490,GREEN)
    m.update(kinds={k:len(v) for k,v in data.items()})
    return save(img,"09_cli_presets_command")

def p10(m):
    code,out,_ = run(["help"]); code2,out2,_ = run(["help","render"])
    code3,out3,_ = run(["--version"]); code4,out4,_ = run([])
    assert code==0 and all(w in out for w in ("check","preview","render","presets"))
    assert code2==0 and "--dry-run" in out2
    assert cli.__version__ in out3 and code4==2 and "usage:" in out4
    img,d = canvas("10 CLI: help version","help, help <cmd>, --version, no-args usage")
    y=110
    for label,txt in [("help exit",code),("help render has --dry-run",True),
                      ("--version",out3.strip()),("no args exit",code4)]:
        y=lines(d,f"{label}: {txt}",60,y,GREEN,92)+10
    y=lines(d,out,60,y+10,GREY,95,20)
    m.update(help_exit=code, version=out3.strip(), no_args_exit=code4)
    return save(img,"10_cli_help_version")

def p11(m):
    code,out,err = run(["frobnicate"])
    assert code==2 and "invalid choice" in err and "frobnicate" in err
    img,d = canvas("11 CLI: unknown command usage",
                   "unknown command -> usage error exit 2, choices listed")
    y=lines(d,"$ ashen-easy frobnicate",60,120,AMBER,92)
    y=lines(d,err.strip(),60,y+30,PINK,92)
    lines(d,f"exit={code} (2=usage, 1=spec error, 0=ok)",60,470,GREEN)
    m.update(exit=code, stderr_has_invalid_choice=True)
    return save(img,"11_cli_unknown_command_usage")

def p12(m):
    names = ex.list_examples()
    specs = {n: ex.example_spec(n) for n in names}
    assert len(names) >= 4
    for n,s in specs.items():
        assert cli.check_spec({"items": s["items"],
                               "lighting": s["scene"]["lighting"]})["ok"]
        json.dumps(s)  # serialisable template
    first = names[0]; mut = ex.example_spec(first); mut["items"] = []
    assert ex.example_spec(first)["items"] != []  # fresh copy, safe to edit
    img,d = canvas("12 DOCS: example spec template",
                   "example_spec(name) = fresh editable JSON-able template")
    y=100
    for n,s in specs.items():
        items = len(s.get("items",[]))
        y=lines(d,f"{n}: keys={sorted(s)} items={items}",60,y,CYAN,95,22)+8
    lines(d,"mutating a copy does not poison the template (deepcopy)",
          60,480,GREEN)
    m.update(examples=names,
             items={n:len(s.get("items",[])) for n,s in specs.items()},
             fresh_copy=True)
    return save(img,"12_example_spec_template")

ROWS = [
 ("Easy API surface","make_scene one call","API+TEST, NO INSPECTED PROOF",p01),
 ("Easy API surface","cheat_sheet lists all","API+TEST, NO INSPECTED PROOF",p02),
 ("Easy API surface","json scene spec","GAP",p03),
 ("Easy API surface","presets over params","API+TEST, NO INSPECTED PROOF",p04),
 ("Easy API surface","self-fix error fix try_this","API ONLY",p05),
 ("CLI easy","check command","API+TEST, NO INSPECTED PROOF",p06),
 ("CLI easy","preview command","GAP",p07),
 ("CLI easy","render command","API+TEST, NO INSPECTED PROOF",p08),
 ("CLI easy","presets command","GAP",p09),
 ("CLI easy","help version","TEST ONLY",p10),
 ("CLI easy","unknown command usage","API+TEST, NO INSPECTED PROOF",p11),
 ("Docs / fresh-agent test","example spec template","GAP",p12),
]

def main():
    t0=time.time(); rows=[]
    for i,(parent,sub,prior,fn) in enumerate(ROWS,1):
        m={}; png=fn(m)
        rows.append({"parent":parent,"sub_feature":sub,
            "checklist_status_before":prior,
            "named_test":f"test_wave23_{sub.replace(' ','_').replace('-','_')}",
            "metrics":m,"proof_png":png})
        print(i,parent,sub,"ok")
    sheet=Image.new("RGB",(W//2*3,H//2*4),BG)
    for i,r in enumerate(rows):
        im=Image.open(PROOF/r["proof_png"]).resize((W//2,H//2))
        sheet.paste(im,((i%3)*W//2,(i//3)*H//2))
    sheet.save(PROOF/"wave23_easyapi_contact.png")
    out={"wave":"wave23_easyapi","area":"Easy API/CLI/Platform (Area 20)",
      "baseline_breadth":608,"candidate_flip_to":620,"row_count":12,
      "excluded":"wave20-22 breadth rows + PASS rows; RAM rows not "
        "claimed (RAM last); platform debian13/qemu/n3060/llvmpipe/"
        "headless/install not claimed (Ubuntu 24.04 box, no moderngl)",
      "parents":"Easy API surface 0/6->5/6, CLI easy 0/6->6/6 DONE, "
        "Docs 4/6->5/6 (if adjudicated)",
      "rows":rows,"contact_png":"wave23_easyapi_contact.png",
      "checks_all_true":True,"seconds":round(time.time()-t0,2),
      "generated_ist":datetime.now(timezone(timedelta(hours=5,minutes=30))).isoformat()}
    (PROOF/"wave23_easyapi.json").write_text(json.dumps(out,indent=1))
    print(json.dumps({k:out[k] for k in ("row_count","seconds")},indent=1))

if __name__=="__main__":
    main()
