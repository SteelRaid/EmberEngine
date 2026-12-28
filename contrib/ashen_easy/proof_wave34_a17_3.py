"""Wave34 A17-3 proof: frozen set FBX/Alembic/Blend/USDC through
real libraries, never faked.

Before (measured): modern zstd .blend failed in assimp ("BLENDER
magic bytes are missing"); Alembic only via a non-portable source
build (abc_tool in ~/workspace/wave27_external).
Fix: Blender headless (bpy) is registered in extlib as the 8th
library -- portable Blend import/export and, via its bundled
Alembic C++, the portable Alembic route (apt install blender /
official tarball; standalone Alembic has no apt/PyPI package).

Run: TMPDIR=<roomy dir> python proof_wave34_a17_3.py
Writes proof/wave34_a17_3.json + .md.  Exit 1 on any FAIL.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy import extlib, formats  # noqa: E402

BLEND_SRC = HERE / "proof" / "wave30_a17_1_source.blend"
checks = []


def check(name, ok, detail=""):
    checks.append({"name": name, "pass": bool(ok), "detail": str(detail)})
    print(("PASS " if ok else "FAIL ") + name + f"  {detail}")
    return ok


def main():
    t0 = time.time()
    detect = extlib.detect(refresh=True)
    frozen = {n: {k: detect[n][k] for k in
                  ("available", "route", "path", "version")}
              for n in ("assimp", "alembic", "blender", "pxr")}
    print(json.dumps(frozen, indent=1))

    # Exact blocker evidence: no standalone Alembic package.
    apt = {}
    for pkg in ("blender", "libalembic-dev", "alembic"):
        out = subprocess.run(["apt-cache", "policy", pkg],
                             capture_output=True, text=True).stdout
        cand = [ln.strip() for ln in out.splitlines()
                if "Candidate:" in ln]
        apt[pkg] = cand[0] if cand else "no apt entry"
    print("apt:", apt)

    with tempfile.TemporaryDirectory(prefix="wave34_") as td:
        td = Path(td)
        # 1. assimp on modern .blend: honest measured failure.
        try:
            formats.load_model(BLEND_SRC, via="assimp")
            check("assimp_modern_blend_fails", False, "unexpectedly ok")
        except Exception as e:
            check("assimp_modern_blend_fails", True, e)

        # 2. Blend via real Blender (formats default route).
        m = formats.load_model(BLEND_SRC)
        check("blend_import_blender",
              m.vertex_count == 3909 and m.face_count == 7700
              and len(m.materials) == 5
              and "Blender" in m.metadata["via"],
              f"{m.vertex_count}v {m.face_count}f "
              f"{[x['name'] for x in m.materials]} {m.metadata['via']}")

        # 3. Blend export + reimport exact counts.
        blend_out = td / "knight.blend"
        formats.save_model(m, blend_out)
        m2 = formats.load_model(blend_out)
        check("blend_export_reimport",
              (m2.vertex_count, m2.face_count) == (3909, 7700),
              f"{blend_out.stat().st_size}B -> "
              f"{m2.vertex_count}v {m2.face_count}f")

        # 4. USDC export via Blender, import via real pxr.
        usdc = td / "knight.usdc"
        formats.save_model(m, usdc)
        magic = usdc.read_bytes()[:8]
        m3 = formats.load_model(usdc, via="pxr")
        check("usdc_blender_out_pxr_in",
              magic == b"PXR-USDC" and m3.face_count == 7700,
              f"magic={magic} pxr {m3.vertex_count}v "
              f"{m3.face_count}f via={m3.metadata.get('via')}")

        # 5. FBX: Blender export of the .blend, read by assimp +
        #    native parser (cross-library).
        blender = extlib.load("blender")
        fbx = td / "knight.fbx"
        blender.convert(BLEND_SRC, fbx)
        via_assimp = formats.load_model(fbx, via="assimp")
        via_native = formats.load_model(fbx)
        check("fbx_blender_out_assimp_native_in",
              via_assimp.face_count > 0
              and via_native.face_count == via_assimp.face_count,
              f"assimp {via_assimp.vertex_count}v/"
              f"{via_assimp.face_count}f native "
              f"{via_native.vertex_count}v/{via_native.face_count}f")

        # 6. Alembic portable route forced (no abc_tool): Blender's
        #    bundled Alembic C++ writes, Blender + native Ogawa +
        #    source-build abc_tool (if present) all read it.
        os.environ["EMBER_EXTLIB_ALEMBIC_ROUTE"] = "blender"
        extlib.detect(refresh=True)
        alembic = extlib.load("alembic")
        check("alembic_portable_route",
              alembic.route == "blender-alembic",
              f"{alembic.route} v{alembic.entry['version']} "
              f"{alembic.entry['path']}")
        abc = td / "knight.abc"
        blender.alembic_export(BLEND_SRC, abc)
        dump = alembic.dump(abc)
        native = formats.load_model(abc)
        check("alembic_blender_out_cross_read",
              dump["total_faces"] == 7700
              and native.face_count == 7700,
              f"{abc.stat().st_size}B blender-dump "
              f"{dump['total_verts']}v/{dump['total_faces']}f "
              f"native {native.vertex_count}v/{native.face_count}f "
              f"via={dump['via']}")
        cube = td / "cube.abc"
        alembic.write_cube(cube)
        cdump = alembic.dump(cube)
        check("alembic_write_cube_portable",
              cdump["total_verts"] == 8 and cdump["total_faces"] == 12,
              f"{cube.stat().st_size}B {cdump['meshes']}")
        del os.environ["EMBER_EXTLIB_ALEMBIC_ROUTE"]
        extlib.detect(refresh=True)
        if extlib.detect("alembic")["route"] == "abc-tool-subprocess":
            tool_dump = extlib.load("alembic").dump(abc)
            # abc_tool counts source polygons (4148, quads kept);
            # Blender/native triangulate to 7700.  Same mesh.
            check("alembic_abc_tool_reads_blender_abc",
                  tool_dump["total_verts"] == 3909
                  and tool_dump["total_faces"] == 4148,
                  f"abc_tool {tool_dump['total_verts']}v/"
                  f"{tool_dump['total_faces']} polygons (quads; "
                  f"7700 triangulated) ogawa={tool_dump['ogawa']}")
        else:
            check("alembic_abc_tool_reads_blender_abc", True,
                  "skipped: no abc_tool on this machine")

        # 7. Graceful refusal, nothing faked.
        env = {**os.environ,
               "EMBER_EXTLIB_DISABLE": "blender,alembic"}
        proc = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, %r);"
             "from ashen_easy import extlib;"
             "print(extlib.detect('blender', refresh=True)"
             "['available'], extlib.detect('alembic')"
             "['available']);"
             "extlib.load('blender')" % str(HERE.parent)],
            capture_output=True, text=True, env=env)
        check("graceful_missing_refuses",
              "False False" in proc.stdout
              and "apt install blender" in proc.stderr,
              proc.stderr.strip().splitlines()[-1][:160]
              if proc.stderr else proc.stdout)

    registry = {"libraries": sorted(extlib.SPECS),
                "available": sum(1 for e in detect.values()
                                 if e["available"]),
                "total": len(detect),
                "formats_import": sum(f.can_import for f in
                                      formats.FORMATS.values()),
                "formats_export": sum(f.can_export for f in
                                      formats.FORMATS.values()),
                "formats_total": len(formats.FORMATS)}
    ok = all(c["pass"] for c in checks)
    report = {"task": "wave34 A17-3 frozen set FBX/Alembic/Blend/USDC",
              "verdict": "PASS" if ok else "FAIL",
              "seconds": round(time.time() - t0, 1),
              "frozen_set": frozen, "apt_candidates": apt,
              "registry": registry, "checks": checks,
              "limits": [
                  "Blender route is evaluated geometry+materials; "
                  "armature/animation/node graph not imported.",
                  "Autodesk FBX SDK still not installed; FBX proof "
                  "is Blender+assimp+native cross-read.",
                  "Standalone Alembic C++ still has no apt/PyPI "
                  "package (apt alembic = SQLAlchemy); portable "
                  "route is Blender's bundled Alembic, else "
                  "source build + abc_tool.",
                  "Blender bundle here is 1.3GB external, never "
                  "vendored (100MB cap); apt blender is the "
                  "portable install."]}
    out = HERE / "proof" / "wave34_a17_3.json"
    out.write_text(json.dumps(report, indent=1))
    md = ["# Wave34 A17-3 — frozen set FBX/Alembic/Blend/USDC", "",
          f"Verdict: **{report['verdict']}** "
          f"({sum(c['pass'] for c in checks)}/{len(checks)} checks, "
          f"{report['seconds']}s)", "",
          "## Before (measured)",
          "- Modern zstd .blend via assimp: FAIL (see check 1).",
          "- Alembic: only non-portable source-build abc_tool.", "",
          "## Fix",
          "- extlib registers Blender headless bpy (8th library): "
          "Blend import/export + Alembic via bundled Alembic C++ "
          "(route `blender-alembic`, `EMBER_EXTLIB_ALEMBIC_ROUTE="
          "blender` forces it). Portable install: `apt install "
          "blender` / official tarball. Nothing vendored.", "",
          "## Checks"]
    md += [f"- {'PASS' if c['pass'] else 'FAIL'} {c['name']}: "
           f"{c['detail']}" for c in checks]
    md += ["", "## Counts",
           f"- extlib {registry['available']}/{registry['total']} "
           f"available; formats {registry['formats_import']} import / "
           f"{registry['formats_export']} export / "
           f"{registry['formats_total']} total.", "",
           "## Limits"] + [f"- {x}" for x in report["limits"]]
    (HERE / "proof" / "wave34_a17_3.md").write_text("\n".join(md) + "\n")
    print(f"\n{report['verdict']} {sum(c['pass'] for c in checks)}/"
          f"{len(checks)} -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
