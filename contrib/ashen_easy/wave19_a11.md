# Wave19 A11 — rigid joints, stacking, CCD, particles

Freeze-safe: new `wave19_a11_*` files only; no shared module edited
(`physics.py` / `joints.py` untouched, A08 freeze respected).

## Files
- `wave19_a11_physics.py` — engine (stdlib only, deterministic)
- `tests/test_wave19_a11.py` — 22 tests
- `proof_wave19_a11.py` — rendered hero + CCD-off baseline + JSON metrics
- `proof/wave19_a11_hero_720p.png`, `proof/wave19_a11_baseline_720p.png`,
  `proof/wave19_a11_contact.png`, `proof/wave19_a11.json`

## What it adds over physics.py / joints.py
- **CCD**: swept sphere/AABB vs plane, AABB, sphere, and relative-motion
  vs dynamic bodies; time-of-impact advance, up to 4 bounces/substep,
  auto-on when a step would move > half the body's smallest extent
  (`ccd=None|True|False` per body, `World(ccd=False)` global off).
  A 140 m/s bullet no longer tunnels an 8 cm wall (baseline proves it
  does with CCD off).
- **Stacking**: sequential-impulse contacts (Coulomb friction, slop,
  restitution threshold, capped Baumgarte bias), fresh-contact positional
  projection passes, PBD velocity update for slow contacted bodies
  (kills the resting limit cycle), and island sleeping (union-find over
  contacts + joints; a tower sleeps/wakes as one). 6- and 10-crate
  towers, a 10-crate pyramid and a 20-crate offset wall all sleep
  upright; a crate dropped on a sleeping stack wakes and re-sleeps it.
- **Rigid joints** in the same solver: hinge, slider, spring, point
  (cone), fixed, distance/rope, piston, generic, generic-spring, motor;
  two-body or world-anchor forms; `break_force` on every kind
  (`joint.broken` / `break_load` / `load`).
- **Particles that collide**: `ParticleSystem` (fountain/sparks/rain/snow
  presets) collides with static plane/box/sphere and dynamic bodies,
  optional particle-particle repulsion (spatial hash) and two-way
  impulse (`two_way=True` lets particles push bodies).

## Easy API
```python
from wave19_a11_physics import World, hinge, rope, ParticleSystem

world = World()                       # Z-up, CCD + island sleep on
for i in range(6):
    world.box((0, 0, 0.51 + i * 1.02), size=(1, 1, 1), friction=0.6)
bullet = world.ball((-4, 0, 2), radius=0.12, velocity=(140, 0, 0),
                    gravity_scale=0)
world.add_static_box((2, 0, 2), size=(0.08, 4, 4), name="thin_wall")
door = world.box((3, 3, 1), size=(1.6, 0.1, 2))
hinge(world, door, pivot=(2.2, 3, 1), axis=(0, 0, 1),
      limits=(0, 110), motor_speed=45)
frames = world.bake(duration=3, fps=60)

sparks = ParticleSystem.sparks(origin=(2, 0, 2), seed=1).burst(200)
sparks.step(1 / 60, world=world)
```

## Honest limits
- Collision shapes are spheres / axis-aligned boxes; rotation is visual
  (no torque/inertia tensor — joints constrain centres, stacks cannot
  tip from off-centre loads).
- CCD vs a dynamic body sweeps against its substep-start pose
  (relative sweep still catches head-on fast bodies).
- Particle-particle is positional repulsion, not SPH pressure.
- Pure Python: ~20-body stacks at 60 fps are fine; hundreds of bodies
  will want the Rust core (which has no joints/CCD yet).
