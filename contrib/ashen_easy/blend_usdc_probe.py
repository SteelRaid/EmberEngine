"""Native .blend / .usdc container probes (stdlib only, wave34).

Honest scope: this is NOT a native Blend or USDC geometry importer.
Geometry for both still goes through the real libraries (Blender
headless bpy / assimp pre-2.8-DNA fallback for .blend, pxr/Blender
for .usdc -- see formats.py FORMATS notes). What this module adds
natively, with no library installed:

* ``blend_probe`` -- detects gzip/zstd compression (zstd via ctypes
  libzstd when present, the same system library Blender itself uses),
  parses the classic 12-byte header (pointer size, endianness,
  version), walks the BHead block table, and inventories the DNA1
  SDNA (struct/type/name counts) plus ID names of OB/ME/MA/CA/LA/SC
  blocks. Modern files (Blender 5.x ``BLENDER17-01v050`` header,
  zstd-compressed -- measured on proof/wave30_a17_1_source.blend)
  are recognised and reported with their exact blocker instead of
  assimp's misleading "BLENDER magic bytes are missing".
* ``usdc_probe`` -- parses the PXR-USDC bootstrap (version, TOC
  offset) and the section table of contents (TOKENS/STRINGS/FIELDS/
  FIELDSETS/PATHS/SPECS names, offsets, sizes). Decoding specs/fields
  (integer-compressed path/field indices, value reps) is the pxr
  crate reader's job; that is the exact native blocker.

    from blend_usdc_probe import blend_probe, usdc_probe
    blend_probe("scene.blend")   # dict, never raises on bad input
    usdc_probe("scene.usdc")
"""
from __future__ import annotations

import gzip
import re
import struct
from collections import Counter
from pathlib import Path

__all__ = ["blend_probe", "usdc_probe"]

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_MODERN_BLEND = re.compile(rb"BLENDER(\d\d)-(\d\d)([vV])(\d\d\d)")


def _read(source) -> bytes:
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    return bytes(source)


def _zstd_decompress(data: bytes):
    """Decompress via system libzstd (ctypes); None if unavailable."""
    try:
        import ctypes
        lib = ctypes.CDLL("libzstd.so.1")
    except OSError:
        return None
    lib.ZSTD_findDecompressedSize.restype = ctypes.c_ulonglong
    lib.ZSTD_findDecompressedSize.argtypes = [ctypes.c_char_p,
                                              ctypes.c_size_t]
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_char_p,
                                             ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_decompress.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                                    ctypes.c_char_p, ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    # Blender writes multi-frame zstd; findDecompressedSize totals
    # all frames where getFrameContentSize only sees the first.
    size = lib.ZSTD_findDecompressedSize(data, len(data))
    if size in (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFE) or size == 0:
        size = lib.ZSTD_getFrameContentSize(data, len(data))
    if size in (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFE) or size == 0:
        return None
    out = ctypes.create_string_buffer(size)
    got = lib.ZSTD_decompress(out, size, data, len(data))
    if lib.ZSTD_isError(got):
        return None
    return out.raw[:got]


def _sdna_inventory(data: bytes, block):
    """DNA1 block -> {names, types, structs, struct_names} or None."""
    _code, size, _addr, _sdna, _count, off = block
    end = off + size
    p = off
    if data[p:p + 4] != b"SDNA":
        return None
    p += 4

    def names(tag):
        nonlocal p
        if data[p:p + 4] != tag:
            raise ValueError(tag)
        p += 4
        n = struct.unpack_from("<I", data, p)[0]
        p += 4
        out = []
        for _ in range(n):
            e = data.index(b"\0", p, end)
            out.append(data[p:e].decode("utf-8", "replace"))
            p = e + 1
        p = (p + 3) & ~3
        return out

    try:
        nm = names(b"NAME")
        tp = names(b"TYPE")
        if data[p:p + 4] != b"TLEN":
            return None
        p += 4 + 2 * len(tp)
        p = (p + 3) & ~3
        if data[p:p + 4] != b"STRC":
            return None
        p += 4
        nstructs = struct.unpack_from("<I", data, p)[0]
        p += 4
        struct_names = []
        for _ in range(nstructs):
            ti, nf = struct.unpack_from("<HH", data, p)
            p += 4 + 4 * nf
            if ti < len(tp):
                struct_names.append(tp[ti])
    except (ValueError, struct.error, IndexError):
        return None
    return {"names": len(nm), "types": len(tp), "structs": nstructs,
            "struct_names": struct_names}


def blend_probe(source) -> dict:
    """Native .blend container inventory; geometry still needs
    Blender/assimp (see module docstring for the exact split)."""
    raw = _read(source)
    out = {"format": "blend", "bytes": len(raw), "compression": "none",
           "native_geometry": False}
    data = raw
    if raw[:2] == b"\x1f\x8b":
        out["compression"] = "gzip"
        try:
            data = gzip.decompress(raw)
        except Exception as e:  # noqa: BLE001
            out["blocker"] = f"gzip .blend failed to decompress: {e}"
            return out
    elif raw[:4] == _ZSTD_MAGIC:
        out["compression"] = "zstd"
        data = _zstd_decompress(raw)
        if data is None:
            out["blocker"] = ("zstd-compressed .blend and libzstd is "
                              "unavailable to decompress it natively; "
                              "assimp also rejects it (no BLENDER "
                              "magic until decompressed)")
            return out
    out["decompressed_bytes"] = len(data)
    modern = _MODERN_BLEND.match(data)
    if modern and not data[7:8] in (b"-", b"_"):
        out.update({
            "header": data[:17].decode("latin1"),
            "header_size": int(modern.group(1)),
            "pointer_bits": 64,
            "endianness": "little" if modern.group(3) == b"v" else "big",
            # modern header carries a 2-digit major: 050 -> 5.0
            "blender_version": f"{int(modern.group(4)[:2])}."
                               f"{int(modern.group(4)[2:])}",
            "modern_header": True,
            "blocker": ("Blender 5.x modern .blend header "
                        f"({data[:17].decode('latin1')!r}) + zstd "
                        "compression: assimp's Blend importer reads "
                        "pre-2.8 DNA only and rejects this file; "
                        "native geometry extraction would need the "
                        "new BHead layout + attribute-storage mesh "
                        "DNA, so geometry goes through real Blender "
                        "headless bpy (formats via='blender')"),
        })
        return out
    if not data.startswith(b"BLENDER") or len(data) < 12:
        out["blocker"] = "not a .blend file (no BLENDER magic)"
        return out
    ptr = 8 if data[7:8] == b"-" else 4
    endian = "<" if data[8:9] == b"v" else ">"
    ver = data[9:12].decode("latin1")
    out.update({"header": data[:12].decode("latin1"),
                "pointer_bits": ptr * 8,
                "endianness": "little" if endian == "<" else "big",
                "blender_version": f"{int(ver[:1])}.{int(ver[1:])}",
                "modern_header": False})
    # BHead walk: code[4], len u32, old addr (ptr), SDNAnr u32, nr u32
    head = 4 + 4 + ptr + 4 + 4
    blocks, off = [], 12
    while off + head <= len(data):
        code = data[off:off + 4].decode("latin1")
        size = struct.unpack_from(endian + "I", data, off + 4)[0]
        addr = struct.unpack_from(
            endian + ("Q" if ptr == 8 else "I"), data, off + 8)[0]
        sdna, count = struct.unpack_from(endian + "II", data,
                                         off + 8 + ptr)
        blocks.append((code, size, addr, sdna, count, off + head))
        off += head + size
        if code == "ENDB":
            break
    out["blocks"] = len(blocks)
    out["block_counts"] = dict(Counter(b[0].strip("\0 ") for b in blocks))
    dna = next((b for b in blocks if b[0] == "DNA1"), None)
    if dna is not None and endian == "<":
        inv = _sdna_inventory(data, dna)
        if inv:
            out["sdna"] = {k: inv[k] for k in ("names", "types",
                                               "structs")}
            out["has_mesh_dna"] = "Mesh" in inv["struct_names"]
    # ID names: ID struct is next/prev/newid/lib pointers, then
    # char name[66] with a 2-char type prefix (OBCube, MECube, ...)
    ids = {}
    for code, size, _a, _s, _c, boff in blocks:
        kind = code.strip("\0 ")
        if kind not in ("OB", "ME", "MA", "CA", "LA", "SC", "AR", "WO"):
            continue
        for name_off in (4 * ptr, 2 * ptr):
            raw_name = data[boff + name_off:boff + name_off + 66]
            name = raw_name.split(b"\0")[0].decode("utf-8", "replace")
            if name.startswith(kind) and len(name) > 2 and \
                    all(32 <= ord(ch) < 127 for ch in name):
                ids.setdefault(kind, []).append(name[2:])
                break
    if ids:
        out["id_names"] = ids
    out["blocker"] = ("classic .blend container/DNA inventoried "
                      "natively; mesh geometry extraction is "
                      "version-dependent DNA (MVert/MPoly pre-3.6, "
                      "attribute storage after) and stays with "
                      "Blender bpy / assimp (pre-2.8 DNA) in "
                      "formats.py")
    return out


def usdc_probe(source) -> dict:
    """Native USDC bootstrap + TOC inventory; spec/field decoding
    still needs pxr (see module docstring)."""
    data = _read(source)
    out = {"format": "usdc", "bytes": len(data),
           "native_geometry": False}
    if data[:8] != b"PXR-USDC":
        out["blocker"] = "not a USDC file (no PXR-USDC magic)"
        return out
    if len(data) < 24:
        out["blocker"] = "truncated USDC bootstrap"
        return out
    version = tuple(data[8:16])
    toc_offset = struct.unpack_from("<q", data, 16)[0]
    out["version"] = ".".join(str(v) for v in version[:3])
    out["version_bytes"] = list(version)
    out["toc_offset"] = toc_offset
    sections = []
    if 0 < toc_offset < len(data) - 8:
        count = struct.unpack_from("<Q", data, toc_offset)[0]
        p = toc_offset + 8
        for _ in range(min(count, 64)):
            if p + 32 > len(data):
                break
            name = data[p:p + 16].split(b"\0")[0].decode(
                "utf-8", "replace")
            start, size = struct.unpack_from("<qq", data, p + 16)
            sections.append({"name": name, "start": start,
                             "size": size})
            p += 32
    out["sections"] = sections
    out["blocker"] = ("USDC bootstrap/TOC parsed natively; decoding "
                      "TOKENS/STRINGS/FIELDS/FIELDSETS/PATHS/SPECS "
                      "(integer-compressed indices + value reps) "
                      "needs the pxr crate reader (usd-core) or "
                      "Blender's USD exporter/importer -- no tested "
                      "native spec decoder here, export USDA/USDZ "
                      "instead")
    return out
