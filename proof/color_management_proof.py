"""Proof for color_management: contact sheet + numeric table + OCIO export.

Run from repo root:
    python3 contrib/ashen_easy/proof/color_management_proof.py
Writes proof/color_management.png, proof/color_management.json and
proof/color_management_ocio/{config.ocio,luts/*.spi1d}.
Rows = view transforms, columns = scene-linear patches (grey ramp in
stops, then saturated colours at high intensity). Raw row is clamped
only for display in the sheet; the JSON keeps the true values.
"""
import json
import os
import time
import struct
import sys
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import color_management as cm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PATCHES = [(0.18 * 2 ** ev,) * 3 for ev in (-6, -4, -2, 0, 2, 4, 6)] + [
    (8.0, 0.05, 0.02), (0.05, 8.0, 0.1), (0.05, 0.2, 8.0),
    (4.0, 2.0, 0.05), (0.02, 1.0, 2.0), (2.0, 0.05, 1.0)]
VIEWS = ["AgX", "Filmic", "Standard", "ACES", "False Color", "Raw"]
CELL_W, CELL_H = 64, 56


def write_png(path, rows):
    height, width = len(rows), len(rows[0])
    raw = bytearray()
    for row in rows:
        raw.append(0)
        for px in row:
            raw.extend(max(0, min(255, round(255 * c))) for c in px[:3])

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height,
                                        8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(png)


def main():
    table, sheet = {}, []
    for view in VIEWS:
        table[view] = []
        row_px = []
        for patch in PATCHES:
            out = cm.view_transform(patch, view)
            table[view].append([round(c, 4) for c in out])
            shown = tuple(min(1.0, max(0.0, c)) for c in out)
            if view == "Raw":  # sheet only: gamma so HDR row is visible
                shown = tuple(c ** (1 / 2.2) for c in shown)
            row_px.append(shown)
        for _ in range(CELL_H):
            sheet.append([px for px in row_px for _ in range(CELL_W)])
    png_path = os.path.join(HERE, "color_management.png")
    write_png(png_path, sheet)
    ocio = cm.export_ocio_config(os.path.join(HERE, "color_management_ocio"))
    report = {
        "patches_scene_linear": PATCHES,
        "views_rows_top_to_bottom": VIEWS,
        "display_values": table,
        "mid_grey_0.18": {v: table[v][3] for v in VIEWS},
        "exposure_plus1_agx_grey": cm.view_transform(
            (0.18,) * 3, "AgX", exposure=1.0),
        "acescg_grey_to_srgb": cm.convert((0.18,) * 3, "ACEScg", "sRGB"),
        "rec2020_red_to_linear_rec709": cm.convert(
            (1, 0, 0), "Linear Rec.2020", "Linear Rec.709"),
        "pq_1000_nits": cm.linear_to_pq(0.1),
        "cdl_roundtrip": cm.cdl_from_cc(cm.cdl_to_cc(
            cm.CDL(slope=1.1, saturation=0.85, id="proof"))).to_dict(),
        "ocio_export": ocio,
        "ocio_parsed": cm.parse_ocio_config(ocio["config"]),
        "describe_counts": {
            "color_spaces": len(cm.COLOR_SPACES), "views": len(cm.VIEWS),
            "looks": len(cm.LOOKS), "displays": len(cm.DISPLAYS)},
    }
    # Depth checks: inverse views, LUT bake error, out-of-gamut
    # round-trip, timing, and real PyOpenColorIO verification of the
    # exported config when that package is importable (optional).
    inv_err = 0.0
    for view in ("AgX", "Filmic", "Standard", "ACES", "Reinhard"):
        for px in [(0.18,) * 3, (4.0, 0.2, 0.05), (0.01, 0.5, 2.0)]:
            if view == "Standard" and max(px) > 1:
                continue
            back = cm.inverse_view_transform(
                cm.view_transform(px, view), view)
            inv_err = max(inv_err,
                          max(abs(a - b) for a, b in zip(px, back)))
    cube = cm.parse_lut(cm.cube_lut_text("AgX", size=33, domain_max=4.0))
    cube_err = max(
        max(abs(a - b) for a, b in zip(cm.apply_lut(px, cube), cm.agx(px)))
        for px in PATCHES if max(px) <= 4.0)
    oog = cm.convert((1.0, 0.0, 0.0), "Linear Rec.2020", "sRGB")
    oog_back = cm.convert(oog, "sRGB", "Linear Rec.2020")
    timing = {}
    for name, fn in (("agx", cm.agx), ("filmic", cm.filmic)):
        start = time.time()
        for _ in range(2000):
            fn((0.18, 0.1, 0.05))
        timing[name + "_2000px_s"] = round(time.time() - start, 4)
    report["depth"] = {
        "inverse_view_max_err": inv_err,
        "cube33_domain4_max_err": cube_err,
        "out_of_gamut_rec2020_red_in_srgb": oog,
        "out_of_gamut_roundtrip": oog_back,
        "timing": timing,
        "looks_agx_grey_0.01_0.18_2.0": {
            look: [cm.agx((v,) * 3, look)[0] for v in (0.01, 0.18, 2.0)]
            for look in cm.LOOKS},
        "displays_saturated_4_0.2_0.05_agx": {
            d: cm.view_transform((4.0, 0.2, 0.05), "AgX", display=d)
            for d in cm.DISPLAYS},
    }
    try:
        import PyOpenColorIO as ocio
    except ImportError:
        report["ocio_real"] = None
        report["ocio_real_note"] = ("PyOpenColorIO not importable in "
                                    "this run; config not verified.")
    else:
        cfg = ocio.Config.CreateFromFile(report["ocio_export"]["config"])
        pxs = PATCHES + [(0.0, 0.0, 0.0), (64.0, 0.0, 0.0)]
        view_err = look_err = cs_err = 0.0
        for display in report["ocio_export"]["displays"]:
            for view in report["ocio_export"]["views"]:
                if (display, view) == ("Rec.709", "Raw"):
                    continue  # decode LUT clamps HDR encode (noted)
                cpu = cfg.getProcessor(
                    "Linear Rec.709", display, view,
                    ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()
                for px in pxs:
                    got = cpu.applyRGB(list(px))
                    want = cm.view_transform(px, view, display=display)
                    view_err = max(view_err, max(
                        abs(a - b) for a, b in zip(got, want)))
        for view in ("AgX", "Filmic"):
            for look in cm.LOOKS[1:]:
                cpu = cfg.getProcessor(
                    "Linear Rec.709", "sRGB", f"{view} ({look})",
                    ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()
                for px in pxs:
                    got = cpu.applyRGB(list(px))
                    want = cm.view_transform(px, view, look=look)
                    look_err = max(look_err, max(
                        abs(a - b) for a, b in zip(got, want)))
        for src in cm.COLOR_SPACES:
            if src == "Non-Color":
                continue
            for dst in ("Linear Rec.709", "sRGB", "ACEScg",
                        "Rec.2020 PQ"):
                cpu = cfg.getProcessor(src, dst).getDefaultCPUProcessor()
                for px in [(0.5, 0.2, 0.1), (0.18,) * 3]:
                    got = cpu.applyRGB(list(px))
                    want = cm.convert(px, src, dst)
                    cs_err = max(cs_err, max(
                        abs(a - b) for a, b in zip(got, want)))
        report["ocio_real"] = {
            "pyopencolorio_version": ocio.__version__,
            "config_loaded": True,
            "displays": list(cfg.getDisplays()),
            "srgb_views": list(cfg.getViews("sRGB")),
            "max_view_display_err_vs_python": view_err,
            "max_look_err_vs_python": look_err,
            "max_colorspace_err_vs_python_in_gamut": cs_err,
            "excluded": "Rec.709/Raw HDR (decode LUT clamps encode)",
        }
    json_path = os.path.join(HERE, "color_management.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(png_path)
    print(json_path)
    print(json.dumps(report["mid_grey_0.18"], indent=1))
    print(report["describe_counts"])


if __name__ == "__main__":
    main()
