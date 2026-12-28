"""Proof: GN fields-as-sockets + Repeat Zone + Simulation Zone.

Numeric proof with asserts (no render): field-scaled instances,
repeat-zone staircase, simulation-zone gravity vs analytic
semi-implicit Euler, JSON round-trip of a zone graph, determinism.

    python3 proof_geometry_nodes_fields_zones.py
    -> proof/geometry_nodes_fields_zones.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ashen_easy.geometry_nodes import (  # noqa: E402
    GeometryNodes, index_field, position_field,
)

HERE = Path(__file__).resolve().parent


def gravity_body(inner, cur):
    vel = inner.field_math(
        inner.field_attribute(name="velocity"),
        inner.field_math(inner.field_constant(value=9.8),
                         inner.field_zone(name="delta_time"),
                         operation="multiply"),
        operation="subtract")
    cur = inner.store_attribute(cur, vel, name="velocity")
    offset = inner.field_vector(z=inner.field_math(
        inner.field_attribute(name="velocity"),
        inner.field_zone(name="delta_time"), operation="multiply"))
    return inner.set_position(cur, offset_field=offset)


def main():
    started = time.perf_counter()

    # 1. fields: scale = 0.5 + index, selection = index >= 2, z = x^2
    g = GeometryNodes("fields")
    pts = g.points(positions=[(i, 0, 0) for i in range(5)])
    scale = g.field_math(g.field_index(), g.field_constant(value=0.5),
                         operation="add")
    stored = g.evaluate(g.store_attribute(pts, scale, name="scale"))
    assert stored.points.attributes["scale"] == [0.5, 1.5, 2.5, 3.5, 4.5]
    inst = g.evaluate(g.instance_on_points(
        pts, g.cube(size=(1, 1, 1)), scale_field=scale))
    heights = [round(i.bounds()[1][2], 6) for i in inst.instances]
    assert heights == [0.5, 1.5, 2.5, 3.5, 4.5], heights
    assert (index_field() * 2 + 1).evaluate(stored) == [1, 3, 5, 7, 9]
    assert position_field().component("x").evaluate(stored) == \
        [0.0, 1.0, 2.0, 3.0, 4.0]

    # 2. repeat zone: staircase, one cube per iteration at (i, 0, i)
    g2 = GeometryNodes("repeat")
    out = g2.repeat(
        g2.cube(size=(1, 1, 1)), iterations=3,
        body=lambda inner, cur: inner.join(
            cur, inner.transform(
                inner.cube(size=(1, 1, 1)),
                translate=inner.combine_vector(
                    x=inner.zone_value(name="iteration"),
                    z=inner.zone_value(name="iteration")))))
    g2.set_output(out)
    stairs = g2.evaluate()
    assert len(stairs.mesh.faces) == 24, stairs.describe()
    assert stairs.bounds() == ((-0.5, -0.5, 0.0), (2.5, 0.5, 3.0))

    # 3. simulation zone: gravity, 24 frames at dt=1/24 from z=10
    g3 = GeometryNodes("sim")
    pts3 = g3.points(positions=[(0, 0, 10), (1, 0, 10)],
                     attributes={"velocity": [0.0, 0.0]})
    sim = g3.simulate(pts3, frames=24, dt=1 / 24, body=gravity_body)
    g3.set_output(sim)
    fallen = g3.evaluate()
    expected_z = 10 - 9.8 * (1 / 24) ** 2 * 24 * 25 / 2
    assert all(abs(p[2] - expected_z) < 1e-9
               for p in fallen.points.positions)
    assert all(abs(v + 9.8) < 1e-9
               for v in fallen.points.attributes["velocity"])

    # 4. zone graph JSON round-trip + determinism
    restored = GeometryNodes.from_dict(
        json.loads(json.dumps(g3.to_dict()))).evaluate()
    assert restored.points.positions == fallen.points.positions
    assert g3.evaluate().points.positions == fallen.points.positions

    report = {
        "fields": {"scale_attribute": stored.points.attributes["scale"],
                   "instance_heights": heights},
        "repeat_zone": {"iterations": 3,
                        "faces": len(stairs.mesh.faces),
                        "bounds": [list(b) for b in stairs.bounds()]},
        "simulation_zone": {
            "frames": 24, "dt": round(1 / 24, 6),
            "final_z": round(fallen.points.positions[0][2], 6),
            "expected_z": round(expected_z, 6),
            "final_velocity": round(
                fallen.points.attributes["velocity"][0], 6)},
        "json_round_trip_identical": True,
        "deterministic": True,
        "total_s": round(time.perf_counter() - started, 3),
    }
    proof = HERE / "proof"
    proof.mkdir(exist_ok=True)
    (proof / "geometry_nodes_fields_zones.json").write_text(
        json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("OK", proof / "geometry_nodes_fields_zones.json")


if __name__ == "__main__":
    main()
