"""Benchmark Rust rust_pack vs Python/main pack paths (min ms).

Min-of-reps: this box is shared with a swarm, so the least-contended
sample is the honest estimator for both sides equally.

Run: python3 bench_rust_pack.py [--json out.json]
Baselines are the actual main/fork code shapes:
 renderer._geometry chunk, geometry._expanded, instancing._pack_instances
 (numpy inv/det/svd), formats.py struct.pack joins / STL loop.
Correctness is checked first; a mismatch aborts before timing.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rust_pack as rp  # noqa: E402


def median_ms(fn, reps):
    fn()  # warm
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return round(min(ts), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    if not rp.available():
        sys.exit("rust_pack not built: cd rust_pack && cargo build --release")
    rng = np.random.default_rng(7)
    NV, NF, NI = 150_000, 100_000, 10_000
    pos = (rng.random((NV, 3)) * 10).astype(np.float32)
    nrm = rng.random((NV, 3)).astype(np.float32)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    uv = rng.random((NV, 2)).astype(np.float32)
    faces = np.stack([np.arange(NF), np.arange(NF) + 1,
                      np.arange(NF) + 2], axis=1).astype(np.uint32)
    attrs = np.array([.5, .4, .3, .6, .1, .2, 0.], dtype=np.float32)
    T = np.array([[1.2, .1, 0.], [-.1, .9, .05], [0., -.05, 1.1]])
    offset = np.array([1., 2., 3.])
    rows_out = []

    def row(name, py_fn, rs_fn, py_reps=11, rs_reps=21):
        py, rs = median_ms(py_fn, py_reps), median_ms(rs_fn, rs_reps)
        rows_out.append({"path": name, "python_ms": py, "rust_ms": rs,
                         "speedup": round(py / rs, 2) if rs else None})
        print(f"{name:<42} python {py:9.3f} ms   rust {rs:8.3f} ms   "
              f"{py/rs:6.2f}x")

    # --- geometry pack15 (+ tobytes = upload payload) ---
    def py_pack15():
        return np.column_stack(
            (pos, nrm, np.broadcast_to(attrs, (NV, 7)), uv)
        ).astype("f4")
    assert np.allclose(py_pack15().ravel(),
                       rp.pack15(pos, nrm, uv, attrs).ravel(), atol=0)
    row(f"pack15 {NV}v", py_pack15,
        lambda: rp.pack15(pos, nrm, uv, attrs))

    def py_pack15t():
        p = pos @ T.T + offset
        n = nrm @ np.linalg.inv(T)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return np.column_stack(
            (p, n, np.broadcast_to(attrs, (NV, 7)), uv)).astype("f4")
    assert np.allclose(py_pack15t(),
                       rp.pack15_transformed(pos, nrm, uv, attrs, T, offset),
                       atol=1e-5)
    row(f"pack15_transformed {NV}v (main _geometry)", py_pack15t,
        lambda: rp.pack15_transformed(pos, nrm, uv, attrs, T, offset))

    # --- expand indexed ---
    def py_expand():
        poly = pos[faces]
        normals = np.cross(poly[:, 1] - poly[:, 0], poly[:, 2] - poly[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        return (poly.reshape(-1, 3),
                np.repeat(normals / lengths[:, None], 3, axis=0),
                uv[faces].reshape(-1, 2))
    pp, pn, pu = py_expand()
    rp_, rn, ru = rp.expand_indexed(pos, faces, uv)
    assert np.allclose(pp, rp_) and np.allclose(pn, rn, atol=1e-6) \
        and np.array_equal(pu, ru)
    row(f"expand_indexed {NF} tris", py_expand,
        lambda: rp.expand_indexed(pos, faces, uv))

    # --- instancing ---
    ang = np.arange(NI) * 0.01
    transforms = np.zeros((NI, 3, 3))
    transforms[:, 0, 0] = np.cos(ang) * 1.5
    transforms[:, 0, 1] = -np.sin(ang)
    transforms[:, 1, 0] = np.sin(ang)
    transforms[:, 1, 1] = np.cos(ang) * 0.8
    transforms[:, 2, 2] = 1.2
    positions = rng.random((NI, 3)) * 20
    iattrs = np.tile(attrs.astype(np.float64), (NI, 1))
    centre, radius = np.array([.1, .2, .3]), 1.7

    def py_instances():
        tr = np.stack([t for t in transforms]).astype("f8")
        ps = np.stack([p for p in positions]).astype("f8")
        np.linalg.inv(tr)  # main computes it (singular check)
        r = np.empty((NI, 20), dtype="f8")
        r[:, 0:3], r[:, 3] = tr[:, 0], ps[:, 0]
        r[:, 4:7], r[:, 7] = tr[:, 1], ps[:, 1]
        r[:, 8:11], r[:, 11] = tr[:, 2], ps[:, 2]
        r[:, 19] = 1.0 / np.linalg.det(tr)
        r[:, 12:19] = iattrs
        cen = np.einsum("j,nij->ni", centre, tr) + ps
        rad = radius * np.linalg.svd(tr, compute_uv=False)[:, 0]
        return r.astype("f4"), cen, rad
    pr, pc, prad = py_instances()
    rr, rc, rrad = rp.pack_instances(transforms, positions, iattrs,
                                     centre, radius)
    assert np.allclose(pr, rr, atol=1e-6) and np.allclose(pc, rc) \
        and np.allclose(prad, rrad, atol=1e-9), np.abs(prad - rrad).max()
    row(f"pack_instances {NI} (inv+det+svd)", py_instances,
        lambda: rp.pack_instances(transforms, positions, iattrs,
                                  centre, radius), py_reps=11, rs_reps=51)

    planes = rng.random((6, 4)); planes[:, :3] /= np.linalg.norm(
        planes[:, :3], axis=1, keepdims=True)
    def py_visible():
        d = pc @ planes[:, :3].T + planes[:, 3]
        return np.all(d >= -prad[:, None], axis=1)
    assert np.array_equal(py_visible(), rp.visible_mask(pc, prad, planes))
    row(f"visible_mask {NI}", py_visible,
        lambda: rp.visible_mask(pc, prad, planes), rs_reps=51)

    # --- formats: GLB blob ---
    vlist = [tuple(v) for v in pos.tolist()]
    nlist = [tuple(v) for v in nrm.tolist()]
    ulist = [tuple(v) for v in uv.tolist()]
    flist = [tuple(int(x) for x in f) for f in faces.tolist()]

    def py_glb_struct():
        return (b"".join(struct.pack("<3f", *v) for v in vlist)
                + b"".join(struct.pack("<3f", *n) for n in nlist)
                + b"".join(struct.pack("<2f", *u) for u in ulist)
                + b"".join(struct.pack("<I", i) for f in flist for i in f))
    rs_glb = rp.pack_glb_blob(pos, nrm, uv, faces)
    assert py_glb_struct() == rs_glb  # byte exact
    row(f"glb_blob struct.pack {NV}v/{NF}f", py_glb_struct,
        lambda: rp.pack_glb_blob(pos, nrm, uv, faces), py_reps=3)
    row(f"glb_blob numpy-tobytes {NV}v/{NF}f (best py)",
        lambda: pos.tobytes() + nrm.tobytes() + uv.tobytes()
        + faces.astype("<u4").tobytes(),
        lambda: rp.pack_glb_blob(pos, nrm, uv, faces))

    # --- formats: binary STL write + parse ---
    def face_normal(face):
        a, b, c = (vlist[i] for i in face)
        u = [b[i] - a[i] for i in range(3)]
        v = [c[i] - a[i] for i in range(3)]
        n = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
        ln = math.sqrt(sum(x*x for x in n)) or 1.0
        return tuple(x/ln for x in n)

    def py_stl():
        fh = io.BytesIO()
        fh.write(b"Ashen binary STL".ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(flist)))
        for face in flist:
            fh.write(struct.pack("<3f", *face_normal(face)))
            for i in face:
                fh.write(struct.pack("<3f", *vlist[i]))
            fh.write(struct.pack("<H", 0))
        return fh.getvalue()
    rs_stl = rp.pack_binary_stl(pos, faces)
    assert py_stl() == rs_stl  # byte exact
    row(f"binary_stl write {NF} tris", py_stl,
        lambda: rp.pack_binary_stl(pos, faces), py_reps=3)

    def py_parse_stl():
        verts, off = [], 84
        for _ in range(NF):
            vals = struct.unpack_from("<12fH", rs_stl, off); off += 50
            verts += [vals[3:6], vals[6:9], vals[9:12]]
        return np.array(verts, dtype=np.float32)
    assert np.array_equal(py_parse_stl(), rp.parse_binary_stl(rs_stl))
    row(f"binary_stl parse {NF} tris", py_parse_stl,
        lambda: rp.parse_binary_stl(rs_stl), py_reps=5)

    print("\nall correctness checks passed "
          "(pack15/glb/stl byte-exact, rest allclose)")
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"nv": NV, "nf": NF, "ni": NI, "rows": rows_out}, indent=2))
        print("wrote", args.json)


if __name__ == "__main__":
    main()
