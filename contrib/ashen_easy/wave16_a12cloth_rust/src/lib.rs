//! Wave16 A12 cloth core: XPBD cloth on an *animated* character.
//!
//! The existing `rust_core` cloth solver (cloth.py / rust_accel.py) only
//! supports static sphere/box/plane colliders and teleported pins, and it
//! is unstable at >=10k verts with 1 constraint iteration (measured:
//! 101x101 hanging grid, mean strain explodes by step ~12 at
//! substeps=10/iterations=1; iterations=3 is stable).  This core adds
//! what cloth-on-character actually needs, in one zero-dependency
//! cdylib loaded via ctypes from `wave16_a12cloth_character.py`:
//!
//! * **Animated capsule colliders** (limbs/torso/head): each capsule is
//!   given at t0 and t1 and interpolated *per substep*, with surface
//!   velocity (endpoint motion at the closest-point parameter) used for
//!   positional + velocity friction, so a swinging thigh drags the cape
//!   instead of merely projecting it out.
//! * **Kinematic pins** (cape clasp line on the shoulders): pin targets
//!   at t0/t1 interpolated per substep, pin velocity set from the
//!   motion, so attachments do not pop at frame rate.
//! * Symmetric (forward/backward alternating) Gauss-Seidel XPBD
//!   distance constraints with per-constraint compliance, structural /
//!   shear / bend sets supplied by the caller.
//! * Per-triangle aerodynamic wind, ground plane, optional
//!   spatial-hash self-collision (fixed table, no per-substep alloc
//!   beyond scratch vectors reused across substeps).
//! * Solver stats out: contact count, worst penetration *before*
//!   projection, max speed, self-contact count, finite flag.
//!
//! Deterministic: fixed iteration order, no randomness, no threads.
//! f64 throughout (matches cloth.py).

use std::slice;

type V3 = [f64; 3];

#[inline]
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline]
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline]
fn mul(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
#[inline]
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
     a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn len(a: V3) -> f64 { dot(a, a).sqrt() }
#[inline]
fn lerp(a: V3, b: V3, t: f64) -> V3 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
     a[2] + (b[2] - a[2]) * t]
}
#[inline]
fn get(buf: &[f64], i: usize) -> V3 { [buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]] }
#[inline]
fn put(buf: &mut [f64], i: usize, v: V3) {
    buf[i * 3] = v[0]; buf[i * 3 + 1] = v[1]; buf[i * 3 + 2] = v[2];
}

#[no_mangle]
pub extern "C" fn wave16_a12cloth_version() -> i32 { 1 }

/// One `CharacterCloth.step(dt)` in Rust.
///
/// Buffers (all caller-owned, mutated in place where noted):
/// * `pos`, `vel`: n*3 f64 in/out. `inv_mass`: n f64 (pinned entries
///   are ignored; pins are listed explicitly).
/// * `con_idx`: m*2 i32. `con_val`: m*3 f64 (rest, compliance, lambda
///   in/out; lambda is reset every substep).
/// * `faces`: f*3 i32 (wind only).
/// * `pin_idx`: p i32; `pin0`, `pin1`: p*3 f64 pin targets at t, t+dt.
/// * `capsules`: c*13 f64: a0(3) b0(3) a1(3) b1(3) radius.
/// * `tether_rest`: n f64 long-range-attachment rest length per
///   particle (0 = none); `tether_pin`: n i32 pin slot it is tethered
///   to (-1 = none).  Inequality constraint: a particle may not move
///   farther from its (moving) pin anchor than its geodesic rest
///   distance along the cloth -- this caps the overstretch that
///   under-converged Gauss-Seidel allows on long chains.
/// * `params`: 18 f64: gravity3, wind3, wind_strength, damping,
///   friction, thickness, ground_z (NaN = none), mass, dt, substeps,
///   iterations, self_collision(0/1), cols, collide_last_only(0/1).
/// * `stats`: 8 f64 out: contacts, max_penetration_before_projection,
///   max_speed, self_contacts, substeps, finite(1/0),
///   max_pin_speed, mean_contact_penetration_before_projection.
/// Returns 0 on success, negative on bad input.
#[no_mangle]
pub unsafe extern "C" fn wave16_a12cloth_step(
    pos: *mut f64, vel: *mut f64, inv_mass: *const f64, n: i64,
    con_idx: *const i32, con_val: *mut f64, m: i64,
    faces: *const i32, n_faces: i64,
    pin_idx: *const i32, pin0: *const f64, pin1: *const f64, n_pins: i64,
    capsules: *const f64, n_caps: i64,
    tether_rest: *const f64, tether_pin: *const i32,
    params: *const f64, stats: *mut f64,
) -> i64 {
    if n <= 0 || m < 0 || n_faces < 0 || n_pins < 0 || n_caps < 0 {
        return -1;
    }
    let (n, m, nf, np, nc) = (n as usize, m as usize, n_faces as usize,
                              n_pins as usize, n_caps as usize);
    let pos = slice::from_raw_parts_mut(pos, n * 3);
    let vel = slice::from_raw_parts_mut(vel, n * 3);
    let inv_mass = slice::from_raw_parts(inv_mass, n);
    let con_idx = if m == 0 { &[][..] }
                  else { slice::from_raw_parts(con_idx, m * 2) };
    let con_val = if m == 0 { &mut [][..] }
                  else { slice::from_raw_parts_mut(con_val, m * 3) };
    let faces = if nf == 0 { &[][..] }
                else { slice::from_raw_parts(faces, nf * 3) };
    let pin_idx = if np == 0 { &[][..] }
                  else { slice::from_raw_parts(pin_idx, np) };
    let pin0 = if np == 0 { &[][..] }
               else { slice::from_raw_parts(pin0, np * 3) };
    let pin1 = if np == 0 { &[][..] }
               else { slice::from_raw_parts(pin1, np * 3) };
    let caps = if nc == 0 { &[][..] }
               else { slice::from_raw_parts(capsules, nc * 13) };
    let tether_rest = slice::from_raw_parts(tether_rest, n);
    let tether_pin = slice::from_raw_parts(tether_pin, n);
    let p = slice::from_raw_parts(params, 18);
    let stats = slice::from_raw_parts_mut(stats, 8);

    let gravity = [p[0], p[1], p[2]];
    let wind = [p[3], p[4], p[5]];
    let (wind_strength, damping, friction, thickness) = (p[6], p[7], p[8], p[9]);
    let ground_z = p[10];
    let mass = p[11];
    let dt = p[12];
    let substeps = (p[13] as i64).max(1) as usize;
    let iterations = (p[14] as i64).max(1) as usize;
    let self_collision = p[15] != 0.0;
    let cols = (p[16] as i64).max(1) as usize;
    let collide_last_only = p[17] != 0.0;
    if !(dt > 0.0) || !dt.is_finite() { return -2; }
    let h = dt / substeps as f64;

    let mut pinned = vec![false; n];
    for k in 0..np {
        let i = pin_idx[k];
        if i < 0 || i as usize >= n { return -3; }
        pinned[i as usize] = true;
    }
    // Effective inverse mass: 0 at pins.
    let w: Vec<f64> = (0..n).map(|i| if pinned[i] { 0.0 } else { inv_mass[i] })
        .collect();

    let mut acc = vec![[0.0f64; 3]; n];
    let mut prev = vec![0.0f64; n * 3];
    // Contact record per particle for the velocity pass:
    // (normal, surface velocity) of the last contact this substep.
    let mut contact: Vec<Option<(V3, V3)>> = vec![None; n];

    let mut contacts_total: f64 = 0.0;
    let mut pen_sum: f64 = 0.0;
    let mut pen_max: f64 = 0.0;
    let mut self_contacts: f64 = 0.0;
    let mut max_pin_speed: f64 = 0.0;
    for k in 0..np {
        let v = len(mul(sub(get(pin1, k), get(pin0, k)), 1.0 / dt));
        if v > max_pin_speed { max_pin_speed = v; }
    }

    // Self-collision scratch: fixed spatial hash, reused every substep.
    const TABLE: usize = 1 << 15;
    let mut heads = vec![-1i32; TABLE];
    let mut next = vec![-1i32; n];
    let mut cells = vec![[0i64; 3]; n];
    let mut touched: Vec<usize> = Vec::with_capacity(n.min(TABLE));

    for s in 0..substeps {
        let alpha0 = s as f64 / substeps as f64;
        let alpha1 = (s + 1) as f64 / substeps as f64;

        // -- accelerations: gravity + per-triangle aerodynamic wind
        for a in acc.iter_mut() { *a = gravity; }
        if wind_strength != 0.0 && len(wind) > 0.0 && nf > 0 {
            let m_p = mass / n as f64;
            for f in 0..nf {
                let (a, b, c) = (faces[f * 3] as usize, faces[f * 3 + 1] as usize,
                                 faces[f * 3 + 2] as usize);
                let (pa, pb, pc) = (get(pos, a), get(pos, b), get(pos, c));
                let n2 = cross(sub(pb, pa), sub(pc, pa));
                let area2 = len(n2);
                if area2 < 1e-14 { continue; }
                let nrm = mul(n2, 1.0 / area2);
                let v_tri = mul(add(add(get(vel, a), get(vel, b)),
                                    get(vel, c)), 1.0 / 3.0);
                let rel = sub(wind, v_tri);
                let fv = mul(nrm, wind_strength * dot(nrm, rel)
                             * (area2 / 2.0) / (3.0 * m_p));
                for i in [a, b, c] { acc[i] = add(acc[i], fv); }
            }
        }

        // -- predict; pins are kinematic (interpolated, with velocity)
        prev.copy_from_slice(pos);
        let damp = (-damping * h).exp();
        for i in 0..n {
            if pinned[i] { continue; }
            let v = mul(add(get(vel, i), mul(acc[i], h)), damp);
            put(vel, i, v);
            let q = add(get(pos, i), mul(v, h));
            put(pos, i, q);
        }
        for k in 0..np {
            let i = pin_idx[k] as usize;
            let target = lerp(get(pin0, k), get(pin1, k), alpha1);
            put(pos, i, target);
            put(vel, i, mul(sub(get(pin1, k), get(pin0, k)), 1.0 / dt));
        }
        for c in 0..m { con_val[c * 3 + 2] = 0.0; }  // lambda reset
        for c in contact.iter_mut() { *c = None; }

        // Capsule poses at the end of this substep + endpoint velocities.
        // (a, b, radius, vel_a, vel_b, aabb_min, aabb_max)
        let mut cap_pose: Vec<(V3, V3, f64, V3, V3, V3, V3)> =
            Vec::with_capacity(nc);
        for k in 0..nc {
            let o = k * 13;
            let a0 = [caps[o], caps[o + 1], caps[o + 2]];
            let b0 = [caps[o + 3], caps[o + 4], caps[o + 5]];
            let a1 = [caps[o + 6], caps[o + 7], caps[o + 8]];
            let b1 = [caps[o + 9], caps[o + 10], caps[o + 11]];
            let r = caps[o + 12];
            let a = lerp(a0, a1, alpha1);
            let b = lerp(b0, b1, alpha1);
            let va = mul(sub(a1, a0), 1.0 / dt);
            let vb = mul(sub(b1, b0), 1.0 / dt);
            let reach = r + thickness;
            let lo = [a[0].min(b[0]) - reach, a[1].min(b[1]) - reach,
                      a[2].min(b[2]) - reach];
            let hi = [a[0].max(b[0]) + reach, a[1].max(b[1]) + reach,
                      a[2].max(b[2]) + reach];
            cap_pose.push((a, b, r, va, vb, lo, hi));
        }
        let _ = alpha0;

        let pin_now: Vec<V3> = (0..np)
            .map(|k| lerp(get(pin0, k), get(pin1, k), alpha1)).collect();

        // -- constraint iterations (symmetric Gauss-Seidel) + contacts
        for it in 0..iterations {
            let forward = it % 2 == 0;
            for ci in 0..m {
                let c = if forward { ci } else { m - 1 - ci };
                let a = con_idx[c * 2] as usize;
                let b = con_idx[c * 2 + 1] as usize;
                let (wa, wb) = (w[a], w[b]);
                let w_sum = wa + wb;
                if w_sum == 0.0 { continue; }
                let (pa, pb) = (get(pos, a), get(pos, b));
                let d = sub(pa, pb);
                let dist = len(d);
                if dist < 1e-12 { continue; }
                let alpha_tilde = con_val[c * 3 + 1] / (h * h);
                let lambda = con_val[c * 3 + 2];
                let d_lambda = (-(dist - con_val[c * 3])
                                - alpha_tilde * lambda) / (w_sum + alpha_tilde);
                con_val[c * 3 + 2] = lambda + d_lambda;
                let s = d_lambda / dist;
                if wa != 0.0 {
                    put(pos, a, add(pa, mul(d, s * wa)));
                }
                if wb != 0.0 {
                    put(pos, b, sub(pb, mul(d, s * wb)));
                }
            }
            // Long-range attachments (inequality, anchor is kinematic).
            if np > 0 {
                for i in 0..n {
                    let rest = tether_rest[i];
                    let slot = tether_pin[i];
                    if rest <= 0.0 || slot < 0 || pinned[i] { continue; }
                    let anchor = pin_now[slot as usize];
                    let delta = sub(get(pos, i), anchor);
                    let dist = len(delta);
                    if dist > rest && dist > 1e-12 {
                        put(pos, i, add(anchor, mul(delta, rest / dist)));
                    }
                }
            }
            if !collide_last_only || it + 1 == iterations {
                collide(pos, &prev, &pinned, &cap_pose, thickness, ground_z,
                        friction, h, &mut contact,
                        &mut contacts_total, &mut pen_sum, &mut pen_max);
            }
        }
        if self_collision {
            self_contacts += self_collide(pos, &w, &pinned, thickness, cols,
                                          &mut heads, &mut next, &mut cells,
                                          &mut touched) as f64;
            // Re-project out of the body after self push-apart so the
            // frame never ends inside a capsule.
            collide(pos, &prev, &pinned, &cap_pose, thickness, ground_z,
                    friction, h, &mut contact,
                    &mut contacts_total, &mut pen_sum, &mut pen_max);
        }

        // -- velocity from positions; contact friction vs surface motion
        for i in 0..n {
            if pinned[i] { continue; }  // pin velocity already set
            let mut v = mul(sub(get(pos, i), get(&prev, i)), 1.0 / h);
            if let Some((normal, surf_v)) = contact[i] {
                let vn = dot(v, normal);
                let surf_n = dot(surf_v, normal);
                // Inelastic in the surface frame: never sink into the
                // moving surface, free to leave it.
                if vn < surf_n {
                    v = add(v, mul(normal, surf_n - vn));
                }
                // Tangential: damp motion relative to the surface.
                let rel = sub(v, surf_v);
                let rel_n = mul(normal, dot(rel, normal));
                let rel_t = sub(rel, rel_n);
                let keep = (1.0 - friction * h * 24.0).max(0.0);
                v = sub(v, mul(rel_t, 1.0 - keep));
            }
            put(vel, i, v);
        }
    }

    let mut max_speed: f64 = 0.0;
    let mut finite = 1.0f64;
    for i in 0..n {
        let v = len(get(vel, i));
        if v > max_speed { max_speed = v; }
        let p = get(pos, i);
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            finite = 0.0;
        }
    }
    stats[0] = contacts_total;
    stats[1] = pen_max;
    stats[2] = max_speed;
    stats[3] = self_contacts;
    stats[4] = substeps as f64;
    stats[5] = finite;
    stats[6] = max_pin_speed;
    stats[7] = if contacts_total > 0.0 { pen_sum / contacts_total } else { 0.0 };
    0
}

/// Project particles out of animated capsules + ground plane.
/// Positional friction acts on tangential travel *relative to the
/// surface displacement* this substep (prev is the substep start).
#[allow(clippy::too_many_arguments)]
fn collide(
    pos: &mut [f64], prev: &[f64], pinned: &[bool],
    cap_pose: &[(V3, V3, f64, V3, V3, V3, V3)],
    thickness: f64, ground_z: f64, friction: f64, h: f64,
    contact: &mut [Option<(V3, V3)>],
    contacts_total: &mut f64, pen_sum: &mut f64, pen_max: &mut f64,
) {
    let n = pinned.len();
    for i in 0..n {
        if pinned[i] { continue; }
        let mut p = get(pos, i);
        let mut hit: Option<(V3, V3)> = None;
        for &(a, b, r, va, vb, lo, hi) in cap_pose {
            if p[0] < lo[0] || p[0] > hi[0] || p[1] < lo[1] || p[1] > hi[1]
                || p[2] < lo[2] || p[2] > hi[2] {
                continue;
            }
            let ab = sub(b, a);
            let denom = dot(ab, ab);
            let t = if denom > 1e-14 {
                (dot(sub(p, a), ab) / denom).clamp(0.0, 1.0)
            } else { 0.0 };
            let closest = add(a, mul(ab, t));
            let delta = sub(p, closest);
            let dist = len(delta);
            let reach = r + thickness;
            if dist < reach {
                let pen = reach - dist;
                *contacts_total += 1.0;
                *pen_sum += pen;
                if pen > *pen_max { *pen_max = pen; }
                let normal = if dist > 1e-9 {
                    mul(delta, 1.0 / dist)
                } else {
                    [0.0, -1.0, 0.0]  // cape side; degenerate centre hit
                };
                p = add(closest, mul(normal, reach));
                let surf_v = lerp(va, vb, t);
                hit = Some((normal, surf_v));
            }
        }
        if !ground_z.is_nan() && p[2] < ground_z + thickness {
            let pen = ground_z + thickness - p[2];
            *contacts_total += 1.0;
            *pen_sum += pen;
            if pen > *pen_max { *pen_max = pen; }
            p[2] = ground_z + thickness;
            hit = Some(([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]));
        }
        if let Some((normal, surf_v)) = hit {
            if friction != 0.0 {
                // Tangential travel this substep, minus the surface's
                // own tangential travel: give back `friction` of the
                // relative slip (XPBD positional friction).
                let travel = sub(p, get(prev, i));
                let rel = sub(travel, mul(surf_v, h));
                let tangent = sub(rel, mul(normal, dot(rel, normal)));
                p = sub(p, mul(tangent, friction));
            }
            contact[i] = Some((normal, surf_v));
        }
        put(pos, i, p);
    }
}

/// Thickness push-apart for non-neighbour particles (spatial hash).
/// Returns the number of resolved pairs.  Deterministic order.
#[allow(clippy::too_many_arguments)]
fn self_collide(
    pos: &mut [f64], w: &[f64], pinned: &[bool], thickness: f64,
    cols: usize, heads: &mut [i32], next: &mut [i32],
    cells: &mut [[i64; 3]], touched: &mut Vec<usize>,
) -> usize {
    let n = pinned.len();
    let min_dist = (2.0 * thickness).max(1e-4);
    let cell = min_dist;
    let table = heads.len();
    touched.clear();
    let hash = |c: [i64; 3]| -> usize {
        let mut x = (c[0] as u64).wrapping_mul(0x9E3779B97F4A7C15);
        x ^= (c[1] as u64).wrapping_mul(0xC2B2AE3D27D4EB4F);
        x ^= (c[2] as u64).wrapping_mul(0x165667B19E3779F9);
        (x >> 32) as usize & (table - 1)
    };
    for i in 0..n {
        let p = get(pos, i);
        let c = [(p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64,
                 (p[2] / cell).floor() as i64];
        cells[i] = c;
        let bucket = hash(c);
        if heads[bucket] < 0 { touched.push(bucket); }
        next[i] = heads[bucket];
        heads[bucket] = i as i32;
    }
    let mut resolved = 0usize;
    for i in 0..n {
        let ci = cells[i];
        for dx in -1..=1i64 {
            for dy in -1..=1i64 {
                for dz in -1..=1i64 {
                    let want = [ci[0] + dx, ci[1] + dy, ci[2] + dz];
                    let mut j = heads[hash(want)];
                    while j >= 0 {
                        let ju = j as usize;
                        j = next[ju];
                        if ju <= i || cells[ju] != want { continue; }
                        // Skip grid neighbours (constraints own them).
                        if (i % cols).abs_diff(ju % cols) <= 1
                            && (i / cols).abs_diff(ju / cols) <= 1 {
                            continue;
                        }
                        let pi = get(pos, i);
                        let pj = get(pos, ju);
                        let delta = sub(pi, pj);
                        let dist = len(delta);
                        if dist >= min_dist || dist < 1e-12 { continue; }
                        let (wa, wb) = (w[i], w[ju]);
                        if wa + wb == 0.0 { continue; }
                        let push = (min_dist - dist) / (wa + wb);
                        let nrm = mul(delta, 1.0 / dist);
                        put(pos, i, add(pi, mul(nrm, push * wa)));
                        put(pos, ju, sub(pj, mul(nrm, push * wb)));
                        resolved += 1;
                    }
                }
            }
        }
    }
    for &bucket in touched.iter() { heads[bucket] = -1; }
    resolved
}
