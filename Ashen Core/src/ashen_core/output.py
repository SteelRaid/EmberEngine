from pathlib import Path
import math
import os
import struct
import tempfile
import zlib

import numpy as np
from PIL import Image


def _png_bytes_fast(rgb):
    """PNG bytes via zlib level 1 + Up filter (wave34).

    Pixels are identical to the PIL path; files are larger (level 1
    vs PIL's default 6, one filter instead of per-row heuristics)
    in exchange for a several-times faster encode, which is the
    bottleneck of render_sequence. ASHEN_PNG_FAST=0 restores PIL.
    """
    height, width = rgb.shape[:2]
    rgb = np.ascontiguousarray(rgb)
    rows = np.empty((height, 1 + width * 3), dtype=np.uint8)
    rows[:, 0] = 2  # Up filter; first row overridden below
    rows[0, 0] = 0
    rows[:, 1:] = rgb.reshape(height, width * 3)
    if height > 1:
        # uint8 subtraction wraps mod 256, exactly PNG filter math.
        rows[1:, 1:] = (rgb[1:] - rgb[:-1]).reshape(height - 1, width * 3)
    compressed = zlib.compress(rows.tobytes(), 1)

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", compressed) + chunk(b"IEND", b""))


def save_png(path, rgb):
    dest = Path(path)
    if dest.suffix.lower() != ".png":
        raise ValueError("output must have a .png suffix")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("save_png requires H×W×3 uint8")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False,suffix=".tmp") as tmp:
        name = tmp.name
        if os.environ.get("ASHEN_PNG_FAST", "1") != "0":
            tmp.write(_png_bytes_fast(rgb))
    try:
        if os.environ.get("ASHEN_PNG_FAST", "1") == "0":
            Image.fromarray(rgb).save(name,format="PNG")
        os.replace(name,dest)
    finally:
        Path(name).unlink(missing_ok=True)


def render_sequence(renderer, frame_scene, directory, count, fps=24, start=0):
    if not isinstance(count,int) or count < 1 or not isinstance(start,int) or start < 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("count and fps must be positive and start a nonnegative integer")
    folder = Path(directory)
    folder.mkdir(parents=True,exist_ok=True)
    paths = [folder/f"frame_{i:06d}.png" for i in range(start,start+count)]
    if any(p.exists() for p in paths):
        raise FileExistsError("sequence overlaps existing frames; choose another directory or range")
    # Keep the previous frame referenced until the next render
    # returns (wave39): the renderer's whole-frame memo holds only
    # a weakref to the last returned image (wave27 RAM: no stored
    # copy), so dropping it here made the memo unreachable in a
    # sequence -- a static/repeated frame (e.g. courtyard, whose
    # builder ignores time) re-rendered in full every frame despite
    # ASHEN_FRAME_CACHE being on. Holding it costs one frame of
    # RAM during the next render (2.76 MB at 720p) and changes no
    # pixels: a memo hit returns a verified copy, a miss renders
    # exactly as before. ASHEN_FRAME_CACHE=0 disables the memo.
    previous = None
    for i,path in enumerate(paths,start):
        scene,camera = frame_scene(i/fps)
        previous = renderer.render(scene,camera)
        save_png(path,previous)
    return paths
