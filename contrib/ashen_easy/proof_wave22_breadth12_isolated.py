"""Wave22 breadth12 isolated proofs: assets catalog / packs / relink.

12 frozen rows, all API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL
area 19 (Assets & Library) at breadth 457 (wave20 +24 = 481,
wave21 breadth1-8 +96 = 577 candidate; none of these rows in any
wave20/21 breadth JSON, and no other wave22 breadth slot on disk
claims them -- asserted below before drawing). Asset catalog scan
closes 2/6 -> 6/6, Asset packs closes 0/6 -> 6/6, Relink advances
1/6 -> 3/6. Each panel isolates one row; metrics come from
wave22_breadth12.run_all() which asserts numerically against the
real assets.py API before any PNG is drawn. Existing API only, no
shared file edited. CHECKLIST-FINAL NOT edited. Local only.
Writes proof/wave22_breadth12_*.png (12 + contact) + JSON.
Run: python3 proof_wave22_breadth12_isolated.py
"""
import json
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ashen_easy import wave22_breadth12 as b12  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG, WHITE, GREY = (16, 18, 24), (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = ((80, 200, 255), (255, 200, 80),
                            (110, 230, 140), (255, 110, 160))
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))
SLUGS = ["01_search_ranking_typos", "02_get_add_remove_merge",
         "03_save_load_refresh", "04_check_missing_duplicates",
         "05_pack_manifest_verify", "06_unpack_import",
         "07_tamper_zip_slip_refused", "08_pack_author_name",
         "09_inspect_pack", "10_verify_manifest",
         "11_relink_manual_auto", "12_ambiguous_never_guessed"]


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/"):
        if Path(root + name).exists():
            return ImageFont.truetype(root + name, size)
    return ImageFont.load_default()


def assert_not_claimed_elsewhere():
    """Exclude wave21/22: no other breadth JSON or wave22 slot code
    may already claim any of these (parent, sub-feature) rows."""
    mine = {(p, s) for p, s, *_ in b12.ROWS}
    checked = []
    for path in sorted(PROOF.glob("*breadth*.json")):
        if path.name == "wave22_breadth12.json":
            continue
        checked.append(path.name)
        try:
            data = json.loads(path.read_text())
        except ValueError:
            continue
        for row in data.get("rows", []) or []:
            if not isinstance(row, dict):
                continue
            key = (row.get("parent"),
                   row.get("sub_feature") or row.get("sub") or row.get("row"))
            assert key not in mine, f"{key} already in {path.name}"
    for path in sorted(HERE.glob("*wave22_breadth*.py")) + \
            sorted((HERE / "tests").glob("*wave22_breadth*.py")):
        if "breadth12" in path.name:
            continue
        checked.append(path.name)
        text = path.read_text(errors="ignore")
        for parent, sub in mine:
            assert sub not in text, f"{sub!r} claimed in {path.name}"
    return checked


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 78], fill=(24, 32, 46))
    d.text((28, 14), title, font=font(27, True), fill=WHITE)
    d.text((28, 48), subtitle, font=font(17), fill=GREY)
    return img, d


def lines(d, rows, x=44, y=118, dy=42, size=21):
    for text, colour in rows:
        d.text((x, y), text, font=font(size), fill=colour)
        y += dy
    return y


def tally_dots(d, tally):
    """6 dots, filled = parent PASS count after this row flips."""
    done = int(tally.split("->")[1].strip()[0])
    for i in range(6):
        x = 760 + i * 30
        d.ellipse([x, 96, x + 20, 116],
                  fill=GREEN if i < done else BG, outline=GREY, width=2)
    d.text((760, 122), tally, font=font(16, True), fill=GREEN)


def boxes(d, labels, y=400, col=CYAN):
    x = 44
    for label in labels:
        w = 26 + len(label) * 13
        if x + w > W - 30:
            x, y = 44, y + 56
        d.rounded_rectangle([x, y, x + w, y + 42], 10, outline=col, width=3)
        d.text((x + 13, y + 9), label, font=font(19), fill=WHITE)
        x += w + 18


def draw(i, row):
    m = row["metrics"]
    img, d = canvas(f"{i + 1:02d} {row['parent'].upper()}: "
                    f"{row['sub_feature']}",
                    f"wave22 breadth12 isolated proof  |  {row['api']}")
    tally_dots(d, row["parent_tally_if_flipped"])
    if i == 0:
        lines(d, [(f"search 'brass lamp'  -> {m['exact']}", CYAN),
                  (f"search 'bras lammp'  -> {m['typo']}  (typo)", AMBER),
                  (f"search 'brass' ranked -> {m['ranked_brass']}", WHITE),
                  ("name match outranks tag-only steel_lamp", GREEN),
                  (f"tags hero+warm -> {m['by_tag']}   models {m['models']}",
                   WHITE)])
        boxes(d, ["brass_lamp #1", "steel_lamp #2", "6 assets"])
    elif i == 1:
        lines(d, [("get by path / id / filename -> same brass_lamp", CYAN),
                  (f"typo get: {m['suggest_error']}...", AMBER),
                  (f"add_file loose.stl -> {m['added']}  count "
                   f"{m['count_after_add']}", WHITE),
                  ("add again refused: already cataloged", PINK),
                  (f"remove -> {m['removed']}   merge added "
                   f"{m['merge_added']} skipped {m['merge_skipped']}", GREEN)])
        boxes(d, ["get x3", "add", "remove", "merge 0/6"])
    elif i == 2:
        lines(d, [(f"save -> {m['catalog_file']}  ({m['saved_assets']} assets)",
                   CYAN),
                  ("folder moved -> open_library healthy: "
                   f"{m['healthy_after_move']}", GREEN),
                  (f"tag '{m['tag_preserved']}' preserved across move", WHITE),
                  (f"refresh: added {m['refresh_added']}  removed "
                   f"{m['refresh_removed']}  changed {m['refresh_changed']}",
                   AMBER)])
        boxes(d, ["save", "move folder", "load", "refresh 1/1/1"])
    elif i == 3:
        lines(d, [(f"deep check healthy before: {m['healthy_before']}  "
                   f"hashes {m['hashes_filled']}", CYAN),
                  (f"duplicates: {m['duplicate_group']}", AMBER),
                  (f"after tamper+delete: missing {m['missing']}", PINK),
                  (f"changed {m['changed']}   healthy {m['healthy_after']}",
                   WHITE)])
        boxes(d, ["marble x2 dup", "bell missing", "desk changed"], col=PINK)
    elif i == 4:
        lines(d, [(f"make_pack {m['pack']}  assets {m['asset_count']}  "
                   f"bytes {m['total_size']}", CYAN),
                  (f"verify_pack ok {m['verify_ok']}  errors {m['errors']}  "
                   f"extra {m['extra']}", GREEN),
                  (f"entry {m['entry_path']}", WHITE),
                  (f"sha256 {m['sha256_prefix']}... == hash_file(source)",
                   AMBER)])
        boxes(d, ["manifest", "sha256", "verify ok"])
    elif i == 5:
        lines(d, [(f"unpack written {m['written']} files, "
                   f"{m['unpacked_assets']} assets, healthy {m['healthy']}",
                   CYAN),
                  (f"tags survived: '{m['tags_survived']}' on brass_lamp",
                   GREEN),
                  (f"unpack again: written {m['second_unpack_written']}  "
                   f"skipped {m['second_unpack_skipped']}", WHITE),
                  (f"import_pack search 'lamp' -> {m['import_search_lamp']}",
                   AMBER)])
        boxes(d, ["unpack", "catalog", "import", "search"])
    elif i == 6:
        lines(d, [(f"tampered pack verify ok: {m['tamper_ok']}", PINK),
                  (f"errors {m['tamper_errors']}", WHITE),
                  (f"extra {m['extra']}", AMBER),
                  ("unpack refused: pack failed verification", PINK),
                  (f"zip-slip refused: {m['zip_slip_refused']}", GREEN),
                  (f"escape.obj written: {m['escape_written']}", WHITE)])
        boxes(d, ["tamper X", "extra X", "../escape X"], col=PINK)
    elif i == 7:
        lines(d, [(f"pack name '{m['pack_name']}'  author '{m['author']}'",
                   CYAN),
                  (f"version {m['pack_version']}  license {m['license']}",
                   WHITE),
                  (f"manifest() name '{m['manifest_name']}' author "
                   f"'{m['manifest_author']}'", AMBER),
                  (f"per-asset author kept: '{m['asset_author']}'", GREEN)])
        boxes(d, [m["pack_name"], m["author"], "v" + m["pack_version"]])
    elif i == 8:
        lines(d, [(f"inspect_pack '{m['name']}'  assets {m['asset_count']}  "
                   f"bytes {m['total_size']}", CYAN),
                  (f"assets {m['assets']}", WHITE),
                  (f"extracted nothing: {m['extracted_nothing']}", GREEN),
                  ("plain zip refused: not an Ashen pack", PINK)])
        boxes(d, m["assets"])
    elif i == 9:
        lines(d, [(f"verify_manifest ok {m['ok_before']}  present "
                   f"{len(m['present'])}/3", GREEN),
                  (f"dict form ok: {m['dict_form_ok']}", CYAN),
                  (f"after edit: {m['changed_errors']}", PINK),
                  (f"after delete: {m['missing_errors']}", AMBER)])
        boxes(d, ["present 3", "changed X", "missing X"], col=AMBER)
    elif i == 10:
        lines(d, [(f"missing before {m['missing_before']}", PINK),
                  (f"auto_relink dry-run: {m['dry_run_relinked']} found, "
                   "nothing changed", AMBER),
                  (f"auto_relink: {m['auto_relinked']} relinked, "
                   f"still missing {m['still_missing']}", GREEN),
                  (f"id + tags kept: {m['id_and_tags_kept']}", WHITE),
                  (f"manual wrong-ext refused, force ok: "
                   f"{m['manual_forced_ok']}", CYAN)])
        boxes(d, ["dry-run", "auto x2", "manual force"])
    else:
        lines(d, [("two identical bell.wav candidates, no hashes", AMBER),
                  (f"relinked {m['ambiguous_relinked']}  ambiguous "
                   f"candidates {m['ambiguous_candidates']} -- never guessed",
                   PINK),
                  (f"still missing {m['still_missing']}", WHITE),
                  (f"with hashes: relinked {m['hash_relinked']} by "
                   f"{m['hash_how']} (decoy rejected)", GREEN),
                  (f"catalog saved + reloaded ok: "
                   f"{m['saved_and_reloaded_ok']}", CYAN)])
        boxes(d, ["candidate A", "candidate B", "sha256 wins"], col=AMBER)
    d.text((44, H - 34), row["named_test"], font=font(16), fill=GREY)
    return img


def main():
    started = time.time()
    excluded_checked = assert_not_claimed_elsewhere()
    report = b12.run_all()          # asserts every row before drawing
    PROOF.mkdir(parents=True, exist_ok=True)
    panels = []
    for i, row in enumerate(report["rows"]):
        img = draw(i, row)
        name = f"wave22_breadth12_{SLUGS[i]}.png"
        img.save(PROOF / name)
        row["proof_png"] = name
        row["prior_status"] = "API+TEST, NO INSPECTED PROOF"
        panels.append(img)
        print("ok", name)
    contact = Image.new("RGB", (W // 2 * 3, H // 2 * 4), BG)
    for i, img in enumerate(panels):
        contact.paste(img.resize((W // 2, H // 2)),
                      ((i % 3) * W // 2, (i // 3) * H // 2))
    contact.save(PROOF / "wave22_breadth12_contact.png")
    out = {"wave": "wave22_breadth12",
           "baseline_breadth": 577,
           "baseline_note": "457 CHECKLIST-FINAL + 24 wave20 + 96 wave21 "
                            "breadth1-8 candidate flips",
           "candidate_flip_to": 589,
           "excluded": "wave21 breadth1-8 + wave20 + all earlier breadth "
                       "flips + other wave22 breadth slots on disk; "
                       f"{len(excluded_checked)} files checked",
           "parents_closing_to_6_of_6": ["Asset catalog scan",
                                         "Asset packs"],
           "parents_advancing": ["Relink / fix missing 1/6 -> 3/6"],
           "rows": report["rows"], "row_count": 12,
           "checks_all_true": True,
           "contact_png": "wave22_breadth12_contact.png",
           "checklist_final_edited": False,
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "seconds": round(time.time() - started, 2),
           "note": "CHECKLIST-FINAL not edited; existing assets.py API "
                   "only, no shared file edited"}
    (PROOF / "wave22_breadth12.json").write_text(
        json.dumps(out, indent=2) + "\n")
    print(json.dumps({"rows": 12, "checks_all_true": True,
                      "seconds": out["seconds"],
                      "excluded_files_checked": len(excluded_checked),
                      "contact": "proof/wave22_breadth12_contact.png"}))


if __name__ == "__main__":
    main()
