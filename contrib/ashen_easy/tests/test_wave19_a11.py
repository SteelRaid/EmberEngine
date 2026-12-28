"""Wave19 A11 tests: rigid joints, stacking, CCD, colliding particles."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy.wave19_a11_physics import (  # noqa: E402
    ParticleSystem, World, cheat_sheet, distance, fixed, generic,
    generic_spring, hinge, motor, piston, point, rope, slider, spring,
)


def run(world, seconds, fps=60):
    events = []
    for _ in range(round(seconds * fps)):
        events.extend(world.step(1 / fps))
    return events


# ---------------------------------------------------------------- stacking
def test_tower_of_six_sleeps_upright():
    w = World()
    for i in range(6):
        w.box((0, 0, 0.51 + i * 1.02), size=(1, 1, 1),
              bounciness=0, friction=0.6, name=f"c{i}")
    run(w, 6)
    assert all(b.sleeping for b in w.bodies)
    assert max(b.speed for b in w.bodies) == 0.0
    assert abs(w.bodies[-1].position[2] - 5.5) < 0.05
    assert all(abs(b.position[0]) < 0.02 for b in w.bodies)


def test_pyramid_and_offset_wall_sleep():
    w = World()
    for row, n in enumerate((4, 3, 2, 1)):
        for k in range(n):
            w.box(((k - (n - 1) / 2) * 1.02, 0, 0.51 + row * 1.02),
                  size=(1, 1, 1), bounciness=0, friction=0.7)
    run(w, 6)
    assert all(b.sleeping for b in w.bodies)
    assert abs(max(b.position[2] for b in w.bodies) - 3.5) < 0.05

    w = World()
    for row in range(4):
        for k in range(5):
            w.box(((k - 2) * 1.02 + (0.5 if row % 2 else 0), 0,
                   0.51 + row * 1.02), size=(1, 1, 1),
                  bounciness=0, friction=0.7)
    run(w, 6)
    assert all(b.sleeping for b in w.bodies), \
        [(b.name, b.speed) for b in w.bodies if not b.sleeping]


def test_drop_onto_sleeping_stack_wakes_and_resleeps():
    w = World()
    for i in range(4):
        w.box((0, 0, 0.51 + i * 1.02), size=(1, 1, 1),
              bounciness=0, friction=0.6)
    run(w, 5)
    assert all(b.sleeping for b in w.bodies)
    w.box((0.1, 0, 6.5), size=(1, 1, 1), bounciness=0, friction=0.6,
          name="drop")
    run(w, 7)
    assert all(b.sleeping for b in w.bodies)
    assert abs(w.bodies[-1].position[2] - 4.5) < 0.08


def test_bounce_height_and_elastic_momentum():
    w = World()
    b = w.ball((0, 0, 3), radius=0.5, bounciness=0.8, friction=0)
    zs = []
    for _ in range(360):
        w.step(1 / 60)
        zs.append(b.position[2])
    assert abs(max(zs[40:160]) - 2.1) < 0.15     # e^2 * drop height
    assert b.sleeping and abs(b.position[2] - 0.5) < 0.02

    w = World(ground_z=None)
    a = w.ball((-2, 0, 1), radius=0.5, velocity=(2, 0, 0),
               gravity_scale=0, bounciness=1, friction=0)
    c = w.ball((2, 0, 1), radius=0.5, velocity=(-2, 0, 0),
               gravity_scale=0, bounciness=1, friction=0)
    run(w, 2)
    assert a.velocity[0] < -1.9 and c.velocity[0] > 1.9


def test_friction_stops_sliding_crate():
    w = World()
    c = w.box((0, 0, 0.5), size=(1, 1, 1), velocity=(3, 0, 0),
              bounciness=0, friction=0.5)
    run(w, 5)
    assert c.sleeping and 0.3 < c.position[0] < 2.5


# ---------------------------------------------------------------- CCD
def test_ccd_bullet_cannot_tunnel_thin_wall():
    w = World(ground_z=None)
    b = w.ball((0, 0, 0.5), radius=0.12, velocity=(140, 0, 0),
               gravity_scale=0, bounciness=0.4, name="bullet")
    w.add_static_box((3.2, 0, 0.5), size=(0.08, 4, 4), name="thin")
    events = run(w, 0.5)
    assert b.position[0] < 3.2 and b.velocity[0] < 0
    assert any(e.ccd and e.other == "thin" and e.impact_speed > 130
               for e in events)
    assert w.stats["ccd_hits"] >= 1


def test_ccd_off_tunnels_proving_the_difference():
    w = World(ground_z=None, ccd=False)
    b = w.ball((0, 0, 0.5), radius=0.12, velocity=(140, 0, 0),
               gravity_scale=0, name="bullet")
    w.add_static_box((3.2, 0, 0.5), size=(0.08, 4, 4), name="thin")
    run(w, 0.5)
    assert b.position[0] > 10


def test_ccd_fast_ball_vs_dynamic_ball_and_plane():
    w = World(ground_z=None)
    a = w.ball((-3, 0, 1), radius=0.15, velocity=(120, 0, 0),
               gravity_scale=0, bounciness=0.5)
    b = w.ball((2, 0, 1), radius=0.4, gravity_scale=0, bounciness=0.5)
    run(w, 0.35)
    assert b.velocity[0] > 20            # momentum transferred, no pass-through
    assert a.position[0] < b.position[0]

    w = World()
    fast = w.ball((0, 0, 5), radius=0.1, velocity=(0, 0, -200),
                  gravity_scale=0, bounciness=0.5)
    events = run(w, 0.2)
    assert fast.position[2] > 0 and fast.velocity[2] > 0
    assert any(e.ccd for e in events)


def test_ccd_box_vs_thin_wall_and_corner_slide():
    w = World(ground_z=None)
    crate = w.box((0, 0, 1), size=(0.4, 0.4, 0.4), velocity=(90, 12, 0),
                  gravity_scale=0, bounciness=0.2, friction=0.1)
    w.add_static_box((4, 0, 1), size=(0.06, 6, 6), name="wall")
    run(w, 0.3)
    assert crate.position[0] < 4 and crate.velocity[0] < 0
    assert crate.position[1] > 0.5       # tangential motion kept (slide)


# ---------------------------------------------------------------- joints
def test_hinge_motor_door_hits_limit():
    w = World()
    door = w.box((0.8, 3, 1), size=(1.6, 0.1, 2), gravity_scale=0)
    j = hinge(w, door, pivot=(0, 3, 1), axis=(0, 0, 1),
              limits=(0, 110), motor_speed=45)
    run(w, 4)
    assert abs(j.hinge_angle - 110) < 2
    assert abs(math.hypot(door.position[0], door.position[1] - 3) - 0.8) < 0.02


def test_point_pendulum_keeps_length():
    w = World()
    bob = w.ball((1.5, 0, 2.0), radius=0.25)
    point(w, bob, pivot=(0, 0, 3.5))
    run(w, 4)
    length = math.dist(bob.position, (0, 0, 3.5))
    assert abs(length - math.hypot(1.5, 1.5)) < 0.01


def test_slider_motor_and_limits():
    w = World()
    cart = w.box((0, 0, 0.5), size=(1, 1, 1))
    j = slider(w, cart, axis=(1, 0, 0), limits=(-1, 2), motor_speed=0.5)
    run(w, 6)
    assert abs(j.travel - 2.0) < 0.02
    assert abs(cart.position[1]) < 0.01


def test_spring_oscillates_and_rope_goes_taut():
    w = World(ground_z=None)
    ball = w.ball((0, 0, 0), radius=0.2, gravity_scale=0)
    j = spring(w, ball, anchor=(2, 0, 0), stiffness=40, damping=0.2,
               rest_length=1.0)
    lengths = []
    for _ in range(180):
        w.step(1 / 60)
        lengths.append(j.length)
    assert min(lengths) < 0.5 and max(lengths) > 1.7  # real oscillation

    w = World()
    crate = w.box((0, 0, 4), size=(0.6, 0.6, 0.6))
    r = rope(w, crate, anchor=(0, 0, 6), length=1.5)
    run(w, 3)
    assert r.taut and abs(r.length - 1.5) < 0.02
    assert crate.position[2] > 4.3       # hanging, never hit the ground


def test_fixed_weld_and_two_body_hinge():
    w = World()
    a = w.box((0, 0, 2), size=(1, 1, 1))
    b = w.box((1.2, 0, 2), size=(1, 1, 1))
    fixed(w, a, b)
    run(w, 4)
    assert abs(math.dist(a.position, b.position) - 1.2) < 0.02
    assert a.sleeping and b.sleeping


def test_breakable_joint_snaps_under_load():
    w = World()
    heavy = w.box((0, 0, 3), size=(1, 1, 1), mass=50)
    j = rope(w, heavy, anchor=(0, 0, 6), length=1.0, break_force=50)
    run(w, 3)
    assert j.broken and j.break_load > 50
    assert heavy.position[2] < 1.0       # fell after the snap


def test_piston_generic_motor_and_generic_spring():
    w = World()
    rod = w.box((0, 0, 2), size=(0.4, 0.4, 0.4), gravity_scale=0)
    p = piston(w, rod, axis=(1, 0, 0), limits=(0, 1), motor_speed=0.4,
               spin_speed=90, spin_limits=(0, 180))
    run(w, 4)
    assert abs(p.travel - 1.0) < 0.02 and abs(p.angle - 180) < 1

    w = World(ground_z=None)
    b = w.ball((0, 0, 0), radius=0.2, gravity_scale=0, velocity=(2, 0, 0))
    generic(w, b, linear_limits=((-0.5, 0.5), None, None))
    run(w, 1)
    assert b.position[0] <= 0.51

    w = World(ground_z=None)
    b = w.ball((1, 0, 0), radius=0.2, gravity_scale=0)
    generic_spring(w, b, stiffness=(30, 0, 0), damping=(1, 0, 0))
    run(w, 2)
    assert abs(b.position[0] - 1.0) < 0.4   # pulled back toward start pose

    w = World(ground_z=None)
    b = w.ball((0, 0, 0), radius=0.2, gravity_scale=0)
    motor(w, b, axis=(0, 1, 0), speed=1.5)
    run(w, 1)
    assert abs(b.velocity[1] - 1.5) < 0.05


def test_joint_validation_errors_are_helpful():
    w = World()
    b = w.ball((0, 0, 1))
    for make in (lambda: hinge(w, b, pivot=(0, 0, 1), axis=(0, 0, 1)),
                 lambda: rope(w, b, anchor=(0, 0, 3)),
                 lambda: distance(w, b, anchor=(0, 0, 3))):
        try:
            make()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_determinism_and_bake():
    def build():
        w = World()
        for i in range(4):
            w.box((0.01 * i, 0, 0.51 + i * 1.02), size=(1, 1, 1),
                  bounciness=0, friction=0.6)
        return w.bake(duration=3, fps=60)
    first, second = build(), build()
    assert first == second
    assert len(first) == 181
    assert "ccd" in cheat_sheet()


# ---------------------------------------------------------------- particles
def test_particles_collide_with_crate_not_through_it():
    w = World()
    w.box((0, 0, 0.5), size=(2, 2, 1), name="crate")
    ps = ParticleSystem(origin=(0, 0, 3), rate=0, direction=(0, 0, -1),
                        spread_degrees=5, speed=(3, 4), lifetime=(2, 3),
                        seed=3)
    ps.burst(200)
    for _ in range(90):
        ps.step(1 / 60, world=w)
    assert ps.collisions > 100
    inside = [p for p in ps.particles
              if abs(p.position[0]) < 0.9 and abs(p.position[1]) < 0.9
              and p.position[2] < 0.95]
    assert not inside
    assert min(p.position[2] for p in ps.particles) > -0.05


def test_particles_bounce_off_wall_and_ground():
    w = World()
    w.add_static_box((2, 0, 1), size=(0.2, 6, 2), name="wall")
    ps = ParticleSystem(origin=(0, 0, 1), rate=0, direction=(1, 0, 0.2),
                        spread_degrees=4, speed=(6, 7), lifetime=(2, 3),
                        gravity=(0, 0, -2), seed=1)
    ps.burst(120)
    max_x = 0.0
    for _ in range(120):
        ps.step(1 / 60, world=w)
        max_x = max(max_x, max(p.position[0] for p in ps.particles))
    assert max_x < 1.95                  # never crossed the wall face
    assert ps.collisions > 50


def test_particle_particle_repulsion_and_two_way_push():
    ps = ParticleSystem(origin=(0, 0, 2), rate=0, speed=(0.1, 0.2),
                        lifetime=(3, 4), gravity=(0, 0, 0), seed=5,
                        collide_particles=True, particle_radius=0.08,
                        spawn_box=(0.15, 0.15, 0.15))
    ps.burst(60)
    for _ in range(60):
        ps.step(1 / 60)
    assert ps.collisions > 0
    closest = min(math.dist(a.position, b.position)
                  for i, a in enumerate(ps.particles)
                  for b in ps.particles[i + 1:])
    assert closest > 0.05

    w = World(ground_z=None)
    target = w.ball((1.5, 0, 1), radius=0.4, gravity_scale=0, mass=0.5)
    ps = ParticleSystem(origin=(0, 0, 1), rate=0, direction=(1, 0, 0),
                        spread_degrees=3, speed=(8, 9), lifetime=(1, 2),
                        gravity=(0, 0, 0), seed=2, two_way=True,
                        particle_mass=0.05)
    ps.burst(150)
    for _ in range(60):
        ps.step(1 / 60, world=w)
    assert target.velocity[0] > 0.05     # particles pushed the body


def test_particle_presets_and_determinism():
    def make():
        ps = ParticleSystem.fountain(origin=(0, 0, 0.2), rate=300, seed=7)
        ps.prewarm(1.0)
        return [(round(p.position[0], 6), round(p.position[2], 6))
                for p in ps.particles]
    assert make() == make()
    assert len(ParticleSystem.sparks(seed=1).burst(50)) == 50
    rain = ParticleSystem.rain(seed=1).prewarm(0.5)
    assert len(rain) > 50
