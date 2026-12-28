"""Wave8 tests: USD hierarchy/time-samples/variants + Alembic Ogawa subset.

Run: python3 contrib/ashen_easy/tests/test_wave8_usd_abc.py
 or: python3 -m pytest contrib/ashen_easy/tests/test_wave8_usd_abc.py -q
"""
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from usd_abc import (OgawaError, build_usda, detect_abc_flavour,  # noqa: E402
                     parse_usda, read_abc, write_abc)

HAND_USDA = """#usda 1.0
(
    defaultPrim = </World>
    startTimeCode = 1
    endTimeCode = 25
    upAxis = "Y"
)
def Xform "World" {
    double3 xformOp:translate = (10, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Xform "Rig" {
        float3 xformOp:rotateXYZ = (0, 0, 90)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
        def Mesh "Hero" (
            variantSets = ["look"]
            variants = { string look = "small" }
        ) {
            point3f[] points.timeSamples = {
                1: [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                25: [(0, 0, 0), (3, 0, 0), (0, 1, 0)],
            }
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            variantSet "look" = {
                "small" {
                }
                "big" {
                    over Mesh "Hero" {
                        point3f[] points.timeSamples = {
                            1: [(0, 0, 0), (9, 0, 0), (0, 1, 0)],
                        }
                    }
                }
                "hidden" {
                    over Mesh "Hero" {
                        token visibility = "invisible"
                    }
                }
            }
        }
    }
    def Mesh "Quad" {
        matrix4d xformOp:transform = ((1, 0, 0, 0), (0, 1, 0, 0),
                                      (0, 0, 1, 0), (0, 5, 0, 1))
        uniform token[] xformOpOrder = ["xformOp:transform"]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
    }
}
"""


def close(a, b, tol=1e-6):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def test_usd_hierarchy_world_transform():
    st = parse_usda(HAND_USDA)
    assert st.time_range == (1, 25) and st.metadata["upAxis"] == "Y"
    assert [p.path for p in st.prims()] == \
        ["/World", "/World/Rig", "/World/Rig/Hero", "/World/Quad"]
    hero, quad = st.evaluate(time=1)
    # Rig rotateZ 90deg: (1,0,0)->(0,1,0); then World translate +10x.
    assert close(hero["vertices"][0], (10, 0, 0)), hero["vertices"]
    assert close(hero["vertices"][1], (10, 1, 0)), hero["vertices"]
    assert close(hero["vertices"][2], (9, 0, 0)), hero["vertices"]
    # matrix4d translation is in the last row: +5y, plus World +10x.
    assert close(quad["vertices"][0], (10, 5, 0)), quad["vertices"]
    assert quad["faces"] == [(0, 1, 2), (0, 2, 3)]  # quad fan-triangulated


def test_usd_time_samples_interpolate_and_clamp():
    st = parse_usda(HAND_USDA)
    mid = st.evaluate(time=13)[0]["vertices"]   # halfway 1->25: x 1->3 = 2
    assert close(mid[1], (10, 2, 0)), mid
    assert close(st.evaluate(time=-100)[0]["vertices"][1], (10, 1, 0))
    assert close(st.evaluate(time=999)[0]["vertices"][1], (10, 3, 0))


def test_usd_variants_default_override_and_visibility():
    st = parse_usda(HAND_USDA)
    assert st.evaluate(time=1)[0]["visible"] is True       # default small
    big = st.evaluate(time=1, variants={"/World/Rig/Hero": {"look": "big"}})
    assert close(big[0]["vertices"][1], (10, 9, 0)), big[0]["vertices"]
    hidden = st.evaluate(time=1, variants={"Hero": {"look": "hidden"}})
    assert hidden[0]["visible"] is False
    assert hidden[0]["vertices"]  # reported, not dropped


def test_usd_writer_roundtrip_and_usdc_refusal():
    spec = {"name": "World", "type": "Xform", "translate": (1, 2, 3),
            "children": [{"name": "M", "type": "Mesh", "scale": (2, 2, 2),
                          "points": [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                          "counts": [3], "indices": [0, 1, 2],
                          "time_samples": {"xformOp:translate":
                                           {1: (0, 0, 0), 11: (10, 0, 0)}}}]}
    st = parse_usda(build_usda(spec, {"startTimeCode": 1}))
    # t=6: translate x=5; vertex1 = World(1,2,3)+5x + scale2*(1,0,0)
    v = st.evaluate(time=6)[0]["vertices"]
    assert close(v[1], (8, 2, 3)), v
    try:
        parse_usda("PXR-USDC" + "\0" * 32)
        raise AssertionError("USDC accepted as USDA")
    except ValueError as e:
        assert "pxr" in str(e)


def _abc_spec():
    return [{"name": "Hero", "metadata": {"schema": "AbcGeom_PolyMesh_v1"},
             "properties": [{"name": ".geom", "kind": "compound",
                             "children": [
                                 {"name": "P", "kind": "array",
                                  "pod": "float32", "extent": 3,
                                  "time_sampling_index": 0,
                                  "samples": [[(0, 0, 0), (1, 0, 0),
                                               (0, 1, 0), (1, 1, 0)],
                                              [(0, 0, 0), (2, 0, 0),
                                               (0, 1, 0), (2, 1, 0)]]},
                                 {"name": "faceIndices", "kind": "array",
                                  "pod": "int32", "samples": [[0, 1, 3, 2]]},
                                 {"name": "faceCounts", "kind": "array",
                                  "pod": "int32", "samples": [[4]]},
                                 {"name": "gain", "kind": "scalar",
                                  "pod": "float64", "next_sample_index": 3,
                                  "samples": [2.5]},
                                 {"name": "ramp", "kind": "scalar",
                                  "pod": "int32", "next_sample_index": 5,
                                  "first_changed": 2, "last_changed": 3,
                                  "samples": [10, 20, 30]},
                             ]}],
             "children": [{"name": "Child", "properties": []}]}]


def test_abc_ogawa_roundtrip_hierarchy_mesh_times():
    data = write_abc(None, _abc_spec(),
                     metadata={"_ai_Application": "ashen"},
                     time_samplings=[{"samples": [0.0, 1.0],
                                      "time_per_cycle": 1.0}])
    assert data[:5] == b"Ogawa" and data[5] == 0xFF and data[6:8] == b"\0\1"
    assert detect_abc_flavour(data) == "ogawa"
    arc = read_abc(data)
    assert arc.objects() == ["/", "/Hero", "/Hero/Child"]
    assert arc.metadata["_ai_Application"] == "ashen"
    assert arc.time_samplings[0]["samples"] == [0.0, 1.0]
    assert arc.file_version == 10800 and arc.frozen
    m0, m1 = arc.mesh_at(0.0), arc.mesh_at(0.9)
    assert m0["sample_index"] == 0 and m1["sample_index"] == 1
    assert m0["vertices"][1] == (1.0, 0.0, 0.0)
    assert m1["vertices"][1] == (2.0, 0.0, 0.0)
    assert m0["faces"] == [(0, 1, 3), (0, 3, 2)]
    geom = arc.get("/Hero").properties.child(".geom")
    assert geom.child("P").extent == 3
    assert [geom.child("gain").sample(i) for i in range(3)] == [2.5] * 3
    # changed-index mapping: 0,1->stored0; 2->stored1; 3,4->stored2
    assert [geom.child("ramp").sample(i) for i in range(5)] == \
        [10, 10, 20, 30, 30]


def test_abc_reader_against_hand_built_ogawa_bytes():
    """Independent fixture: bytes laid out by hand per the Ogawa spec,
    not by write_abc -- guards against writer/reader sharing a bug."""
    # Layout: header(16) | data blobs/groups appended with known offsets.
    blobs = []          # (offset, bytes)
    pos = 16

    def data_node(payload):
        nonlocal pos
        off = pos
        blob = struct.pack("<Q", len(payload)) + payload
        blobs.append((off, blob))
        pos += len(blob)
        return off | (1 << 63)

    def group_node(child_offsets):
        nonlocal pos
        off = pos
        blob = struct.pack("<Q", len(child_offsets)) + b"".join(
            struct.pack("<Q", c) for c in child_offsets)
        blobs.append((off, blob))
        pos += len(blob)
        return off

    # Empty compound property group: 0 props + empty headers data.
    empty_props = group_node([data_node(b"")])
    root_obj = group_node([empty_props, data_node(b"")])  # no children
    root = group_node([
        data_node(struct.pack("<i", 0)),        # archive version
        data_node(struct.pack("<i", 10505)),    # file version 1.5.5
        root_obj,
        data_node(b"app=handbuilt"),
        data_node(struct.pack("<IdI", 0, 0.0, 1) + struct.pack("<d", 0.0)),
        data_node(b""),                          # indexed metadata
    ])
    buf = bytearray(pos)
    buf[0:5] = b"Ogawa"
    buf[5] = 0xFF
    buf[7] = 1
    struct.pack_into("<Q", buf, 8, root)
    for off, blob in blobs:
        buf[off:off + len(blob)] = blob
    arc = read_abc(bytes(buf))
    assert arc.file_version == 10505
    assert arc.metadata == {"app": "handbuilt"}
    assert arc.objects() == ["/"]
    assert arc.time_samplings[0]["samples"] == [0.0]


def test_abc_refusals():
    assert detect_abc_flavour(b"\x89HDF\r\n\x1a\n" + b"\0" * 8) == "hdf5"
    for bad, needle in [(b"\x89HDF\r\n\x1a\n" + b"\0" * 64, "HDF5"),
                        (b"not alembic at all", "Ogawa"),
                        (write_abc(None, _abc_spec())[:40], "bounds")]:
        try:
            read_abc(bad)
            raise AssertionError(f"accepted bad abc: {bad[:8]!r}")
        except OgawaError as e:
            assert needle in str(e), (needle, e)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} wave8 tests passed")
