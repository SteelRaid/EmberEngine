"""Wave3 proof: force fields + destruction + disk-cache resume, end to end.

Run:  python3 proof/wave3_proof.py     (from contrib/ashen_easy/)
Writes proof/wave3_proof.json + proof/wave3_proof.png (top-down trails).
The bake is deliberately crashed at frame 30, then resumed: the JSON
records computed vs reused so resume is proved, not claimed.
"""
import json
import math
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from destruction import crate, explode
from disk_cache import BakeCache
from force_fields import magnet, step_with_fields, tornado
from physics import Emitter, World

HERE = Path(__file__).resolve().parent
FPS, FRAMES = 24, 72


def simulate():
    """Deterministic scene; returns list of per-frame dicts."""
    world = World()
    the_crate = crate(center=(2.5, 0, 0.5), health=40, chunks=18, seed=3)
    dust = Emitter(origin=(0, 0, 0.2), rate=160, lifetime=(1.2, 2.4),
                   speed=(0.4, 1.0), gravity=(0, 0, -3.0),  # hot smoke
                   size=(0.03, 0.07), color="#d8c9a8",
                   ground_action="none", seed=5)
    fields = tornado(center=(0, 0, 0), strength=9, seed=5) + [
        magnet(center=(-3, 2, 2), strength=6, radius=5)]
    frames, blast = [], None
    for i in range(FRAMES):
        if i == 24:                      # t=1s: blow the crate
            blast = explode(world, center=(2.5, 0, 0.6), power=7, radius=5,
                            destructibles=[the_crate])
        step_with_fields(dust, fields, 1 / FPS)
        world.step(1 / FPS, substeps=2)
        frames.append({
            "frame": i, "time": round(i / FPS, 4),
            "particles": [[round(v, 3) for v in p] for p in dust.positions()],
            "chunks": [[round(v, 3) for v in b.position] for b in world.bodies],
            "crate_integrity": round(the_crate.integrity, 3),
        })
    return frames, blast


def draw_png(frames, path, size=480):
    """Top-down (x,y) particle trails + final chunk positions, stdlib PNG."""
    px = bytearray(size * size * 3)
    for i in range(0, len(px), 3):
        px[i:i + 3] = b"\x12\x14\x1c"

    def plot(x, y, rgb):
        cx, cy = int((x + 6) / 12 * size), int((6 - y) / 12 * size)
        if 0 <= cx < size and 0 <= cy < size:
            o = (cy * size + cx) * 3
            px[o:o + 3] = bytes(rgb)

    for frame in frames[::3]:
        for x, y, _z in frame["particles"]:
            plot(x, y, (120, 180, 255))
    for x, y, _z in frames[-1]["chunks"]:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                plot(x + dx * 0.06, y + dy * 0.06, (255, 170, 60))
    raw = b"".join(b"\x00" + bytes(px[r * size * 3:(r + 1) * size * 3])
                   for r in range(size))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw))
           + chunk(b"IEND", b""))
    path.write_bytes(png)


def main():
    frames, blast = simulate()
    cache = BakeCache(HERE / "wave3_cache",
                      spec={"seed": 5, "fps": FPS, "scene": "tornado+crate"},
                      name="wave3")
    cache.clear()

    def crashing(i):
        if i == 30:
            raise RuntimeError("simulated crash at frame 30")
        return frames[i]

    try:
        cache.resume_bake(FRAMES, crashing)
        crashed = False
    except RuntimeError:
        crashed = True
    stats = cache.resume_bake(FRAMES, lambda i: frames[i])
    loaded = cache.load_frames(FRAMES)
    assert loaded == json.loads(json.dumps(frames)), "cache round-trip differs"

    heights = [p[2] for f in frames for p in f["particles"]]
    radii = [math.hypot(p[0], p[1]) for f in frames[-12:]
             for p in f["particles"]]
    proof = {
        "frames": FRAMES, "fps": FPS,
        "particles_final": len(frames[-1]["particles"]),
        "particle_max_height_m": round(max(heights), 2),
        "particle_mean_orbit_radius_m": round(sum(radii) / len(radii), 2),
        "crate_chunks_detached": blast["chunks_detached"],
        "crate_integrity_final": frames[-1]["crate_integrity"],
        "cache_crash_simulated": crashed,
        "cache_resume": {"computed": stats["computed"],
                         "reused": stats["reused"],
                         "bytes": stats["bytes"]},
        "cache_roundtrip_exact": True,
    }
    (HERE / "wave3_proof.json").write_text(json.dumps(proof, indent=1))
    draw_png(frames, HERE / "wave3_proof.png")
    print(json.dumps(proof, indent=1))


if __name__ == "__main__":
    main()
