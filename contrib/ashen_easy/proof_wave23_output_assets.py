"""Wave23 Output/Video/VSE+Assets: 12 remaining unflipped rows.

All 12 were API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL areas
18/19 and were NOT flipped in wave22 (breadth11/12). Each panel
asserts against the real API before drawing measured values.
Existing API only; CHECKLIST-FINAL not edited. Light: no render/ffmpeg.
Writes proof/wave23_output_assets_*.png (12+contact) + JSON.
Run: python3 proof_wave23_output_assets.py
"""
import hashlib, json, shutil, sys, tempfile, textwrap, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw
from ashen_easy import assets as A, output as o
from ashen_easy.timeline import Timeline, TimelineError, audio_strip

HERE, PROOF = Path(__file__).parent, Path(__file__).parent / "proof"
BG, WHITE, GREY = (16,18,24), (240,240,240), (150,155,165)
CYAN, AMBER, GREEN, PINK = (80,200,255),(255,200,80),(110,230,140),(255,110,160)
W,H, IST = 960,540, timezone(timedelta(hours=5,minutes=30))

def panel(title, sub, lines, bars=()):
    img=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(img)
    d.text((18,12),title,fill=WHITE); d.text((18,34),sub,fill=GREY)
    y=80
    for ln,col in lines:
        for w in textwrap.wrap(ln,98):
            d.text((40,y),w,fill=col); y+=24
        y+=8
    for label,frac,col in bars:
        d.rectangle([40,y,640,y+26],outline=GREY)
        d.rectangle([40,y,40+600*max(0,min(1,frac)),y+26],fill=col)
        d.text((660,y+4),label,fill=WHITE); y+=44
    return img

ROWS=[]
def row(parent,name,api,test,img,metrics):
    slug=f"{len(ROWS)+1:02d}_{name.replace(' ','_').replace('/','_')}"
    fn=f"wave23_output_assets_{slug}.png"; img.save(PROOF/fn)
    ROWS.append(dict(parent=parent,sub_feature=name,api=api,
        existing_test=test,proof=fn,metrics=metrics,status_before=
        "API+TEST, NO INSPECTED PROOF"))

def main():
    t0=time.time(); PROOF.mkdir(exist_ok=True)
    # 1 named looks overrides
    glow=o.get_look("glow"); tuned=o.get_look("glow",glow_strength=0.1)
    assert glow.glow_strength==0.55 and tuned.glow_strength==0.1
    assert o.get_look("clean").is_identity and o.get_look(None).is_identity
    row("Looks / grade on output","named looks overrides","get_look",
      "test_named_looks_and_overrides",
      panel("01 LOOKS: named looks + overrides","override copies, original untouched",
        [(f"glow: strength={glow.glow_strength} vignette={glow.vignette_strength}",CYAN),
         (f"tuned glow_strength=0.1 -> {tuned.glow_strength}; original still {glow.glow_strength}",AMBER),
         ("clean.is_identity=True, get_look(None).is_identity=True",GREEN)],
        [("glow 0.55",.55,CYAN),("tuned 0.10",.10,AMBER)]),
      dict(glow=glow.glow_strength,tuned=tuned.glow_strength))
    # 2 look dict roundtrip
    look=o.get_look({"glow_strength":0.5,"vignette_strength":0.3})
    assert look.name=="custom" and o.get_look(look.to_dict())==look
    assert o.get_look({"name":"cinematic"})==o.get_look("cinematic")
    row("Looks / grade on output","look dict roundtrip","Look",
      "test_look_from_dict_and_roundtrip",
      panel("02 LOOKS: dict roundtrip","dict -> Look -> dict -> equal Look",
        [(f"in: {{glow_strength:0.5, vignette_strength:0.3}} name={look.name}",CYAN),
         (f"to_dict: {look.to_dict()}",AMBER),
         ("get_look(to_dict)==look True; {name:cinematic}==cinematic True",GREEN)],
        [("glow 0.5",.5,CYAN),("vignette 0.3",.3,PINK)]),
      dict(name=look.name,roundtrip=True))
    # 3 glow radius scales
    g1=o.filter_complex("shorts","glow"); g4=o.filter_complex("shorts_4k","glow")
    assert "gblur=sigma=36" in g1 and "gblur=sigma=72" in g4
    row("Looks / grade on output","glow radius scales","Look",
      "test_glow_radius_scales_with_width",
      panel("03 LOOKS: glow radius scales with width","1080 wide sigma36 -> 2160 wide sigma72 (2x)",
        [("shorts 1080x1920: gblur=sigma=36",CYAN),
         ("shorts_4k 2160x3840: gblur=sigma=72",AMBER),("ratio exactly 2.0",GREEN)],
        [("sigma 36",.5,CYAN),("sigma 72",1.0,AMBER)]),
      dict(sigma_1080=36,sigma_2160=72))
    # 4 clean simple graph
    g=o.filter_complex("film","clean")
    assert "split" not in g and "vignette" not in g
    assert "scale=1920:1080" in g and "fps=24" in g
    row("Looks / grade on output","clean simple graph","_SAFE_ALIASES",
      "test_filter_complex_clean_is_simple",
      panel("04 LOOKS: clean graph is simple","no split/vignette nodes for identity look",
        [(g,CYAN),("split: absent  vignette: absent",AMBER),
         ("scale=1920:1080 fps=24 present",GREEN)]),
      dict(graph=g,has_split=False,has_vignette=False))
    # 5 film no audio
    cmd=o.mux_command(frames="render.mov",out="film.mp4",preset="film")
    j=" ".join(cmd); assert "-i render.mov" in j and "1:a:0" not in j and "-r 24" in j
    row("ffmpeg mux builder","film no audio","mux_command",
      "test_film_video_input_no_audio",
      panel("05 FFMPEG: film input, no audio","single video input, no audio map",
        [(j,CYAN),("audio map 1:a:0 absent; -r 24 present",GREEN)]),
      dict(command=cmd,audio_map=False))
    # 6 still needs duration
    try: o.mux_command(frames="poster.png",out="x.mp4"); err=""
    except ValueError as e: err=str(e)
    assert err
    cmd=o.mux_command(frames="poster.png",out="x.mp4",duration_s=5)
    assert "-loop" in cmd and "-t" in cmd
    row("ffmpeg mux builder","still needs duration","mux_command",
      "test_still_image_needs_duration",
      panel("06 FFMPEG: still image needs duration","refused bare, looped with duration_s=5",
        [(f"poster.png no duration -> ValueError: {err}",PINK),
         (" ".join(cmd),CYAN),("-loop and -t present",GREEN)]),
      dict(error=err,loop=True))
    # 7 normalize overwrite
    cmd=o.mux_command(frames="f/%04d.png",audio="a.wav",out="x.mp4",
                      overwrite=True,normalize_audio=True)
    assert "-y" in cmd and any("loudnorm=I=-14" in p for p in cmd)
    row("ffmpeg mux builder","normalize overwrite","mux_command",
      "test_normalize_and_overwrite_flags",
      panel("07 FFMPEG: normalize + overwrite flags","-y plus loudnorm I=-14",
        [(" ".join(cmd),CYAN),("-y present; loudnorm=I=-14 present",GREEN)]),
      dict(command=cmd,overwrite=True,loudnorm="I=-14"))
    # 8 command quoted
    text=o.mux_command_str(frames="my frames/%06d.png",out="my short.mp4")
    assert "'my frames/%06d.png'" in text and "'my short.mp4'" in text
    row("ffmpeg mux builder","command quoted","mux_command_str",
      "test_command_str_is_quoted",
      panel("08 FFMPEG: command string quoted","paths with spaces shell-quoted",
        [(text,CYAN),("'my frames/%06d.png' and 'my short.mp4' quoted",GREEN)]),
      dict(command_str=text))
    # 9 queued transition
    try: Timeline().crossfade(seconds=0.5).video("a.mp4",seconds=2); err=""
    except TimelineError as e: err=str(e)
    assert err
    tl=Timeline(fps=30).video("a.mp4",seconds=2).crossfade(seconds=0.5).video("b.mp4",seconds=2)
    assert tl.validate()==[], tl.validate()
    row("Transitions","queued transition","Timeline.transition",
      "test_queued_transition_without_previous_strip",
      panel("09 VSE: queued transition","crossfade before any strip refused; after strip valid",
        [(f"crossfade-first -> TimelineError: {err}",PINK),
         ("a.mp4 2s -> crossfade 0.5s -> b.mp4 2s : validate()=[]",GREEN)],
        [("a 2s",.44,CYAN),("xfade .5s",.11,AMBER),("b 2s",.44,GREEN)]),
      dict(error=err,valid_validate=[]))
    # 10 fade audio
    spec=audio_strip("music",volume_db=-18,pan=-0.5,fade_in_frames=30,fade_out_frames=60)
    f=spec.ffmpeg_filters(fps=30,duration_frames=300)
    assert "afade=t=in:st=0:d=1" in f and "afade=t=out:st=8:d=2" in f
    row("Transitions","fade audio","audio_strip",
      "test_audio_strip_factory_and_filters",
      panel("10 VSE: fade audio","30f in / 60f out at 30fps on 300f strip",
        [("filters: "+", ".join(f),CYAN),
         ("afade in st=0 d=1s; afade out st=8 d=2s (10s-2s)",GREEN)],
        [("fade-in 1s",.1,CYAN),("body",.7,GREEN),("fade-out 2s",.2,AMBER)]),
      dict(filters=f))
    # 11 fix_missing saves
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"assets"; (root/"audio").mkdir(parents=True)
        (root/"audio"/"rain_loop.wav").write_bytes(b"RIFF rain")
        lib=A.catalog(root,hash_files=True); lib.save()
        true=Path(d)/"true"; decoy=Path(d)/"decoy"; true.mkdir(); decoy.mkdir()
        shutil.copy(root/"audio"/"rain_loop.wav",true/"rain_loop.wav")
        (decoy/"rain_loop.wav").write_bytes(b"RIFF fake")
        (root/"audio"/"rain_loop.wav").unlink()
        rep=A.fix_missing(root/A.CATALOG_FILENAME,search_in=[true,decoy])
        assert len(rep["relinked"])==1 and rep["relinked"][0]["how"]=="sha256"
        assert rep["saved"]
        reloaded=A.AssetLibrary.load(root/A.CATALOG_FILENAME)
        assert reloaded.get("rain_loop").exists(reloaded.root)
        sha=hashlib.sha256(b"RIFF rain").hexdigest()[:12]
    row("Relink / fix missing","fix_missing saves","fix_missing",
      "test_relink_ambiguous_never_guessed_and_fix_missing_saves",
      panel("11 ASSETS: fix_missing saves","hash picks true copy over same-size decoy, catalog saved",
        [(f"rain_loop.wav sha256[:12]={sha} how=sha256",CYAN),
         (f"relinked=1 saved={rep['saved']} still_missing={rep['still_missing']}",AMBER),
         ("reloaded catalog: rain_loop exists True",GREEN)]),
      dict(relinked=1,how="sha256",saved=True,sha256_12=sha))
    # 12 bare paths relink
    with tempfile.TemporaryDirectory() as d:
        tex=Path(d)/"textures"; tex.mkdir()
        (tex/"wood.png").write_bytes(b"wood"); (tex/"stone.png").write_bytes(b"stone")
        dupe=Path(d)/"dupe"; dupe.mkdir(); (dupe/"stone.png").write_bytes(b"other stone")
        present=tex/"wood.png"
        refs=[str(present),"old/project/wood.png","old/stone.png","old/ghost.png"]
        r=A.relink_references(refs,[tex,dupe])
        assert r["mapping"][str(present)]==str(present)
        assert r["mapping"]["old/project/wood.png"]==str(present)
        assert r["mapping"]["old/stone.png"] is None
        assert len(r["ambiguous"]["old/stone.png"])==2
        assert set(r["still_missing"])=={"old/ghost.png","old/stone.png"}
        wood=str(present)
    row("Relink / fix missing","bare paths relink","relink_references",
      "test_relink_references_bare_paths",
      panel("12 ASSETS: bare-path relink","unique fixed, ambiguous/ghost left missing, never guessed",
        [(f"old/project/wood.png -> {wood}",GREEN),
         ("old/stone.png -> None (2 candidates, ambiguous)",AMBER),
         ("old/ghost.png -> still_missing",PINK)]),
      dict(wood_fixed=True,stone_ambiguous=2,
           still_missing=["old/ghost.png","old/stone.png"]))
    # contact sheet 3x4 downscaled
    sheet=Image.new("RGB",(1440,1080),BG)
    for i,r in enumerate(ROWS):
        im=Image.open(PROOF/r["proof"]).resize((480,270))
        sheet.paste(im,((i%3)*480,(i//3)*270))
    sheet.save(PROOF/"wave23_output_assets_contact.png")
    report=dict(wave=23,area="18 Output/Video/Timeline (VSE) + 19 Assets & Library",
      date_ist=datetime.now(IST).isoformat(timespec="seconds"),
      rows_flipped=len(ROWS),rows=ROWS,
      contact="wave23_output_assets_contact.png",
      remaining_unflipped_after="14 of 26: batch 5, mux validation 1, transition aliases GAP 1, search folders 1, Asset API ease 6; checklist not edited",
      seconds=round(time.time()-t0,2))
    (PROOF/"wave23_output_assets.json").write_text(json.dumps(report,indent=1))
    print(json.dumps({k:report[k] for k in
        ("rows_flipped","contact","seconds")},indent=1))

if __name__=="__main__": main()
