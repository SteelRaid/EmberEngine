//! Rust hot-loop solver core for `ashen_easy` physics / cloth / soft body / hair / liquid / image ops.
//!
//! Zero-dependency `cdylib` with a plain C ABI, loaded from Python via
//! `ctypes` (see `../rust_accel.py`).  The Python API is unchanged; these
//! kernels only replace the inner solver loops and every entry point has
//! an exact pure-Python fallback in the calling module.
//!
//! Buffer layouts (all `f64` unless noted, row-major, in-place):
//!
//! * physics body, stride 24: pos3 vel3 rot3 angvel3 half3 radius mass
//!   bounciness friction drag gravity_scale shape(0 sphere,1 box) sleeping _
//! * physics/cloth collider, stride 8: kind, centre-or-normal3, half3,
//!   offset-or-radius.  Physics kinds: 0 plane, 1 sphere, 2 box.
//!   Cloth kinds: 0 sphere, 1 box, 2 plane (radius/offset in slot 4).
//! * physics event, stride 10: body_idx, other_code (>=0 body index,
//!   <0 collider index as -1-k), normal3, impact_speed, point3, _
//!
//! Determinism: single-threaded, fixed iteration order mirroring the
//! Python reference, so results match it to floating-point rounding
//! (physics/cloth/soft/hair: same operation order; liquid: pair/CG order
//! differs from numpy, agreement is to solver tolerance).

use std::cell::RefCell;
use std::collections::HashMap;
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
fn len(a: V3) -> f64 { dot(a, a).sqrt() }
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
     a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo { lo } else if v > hi { hi } else { v }
}

#[no_mangle]
pub extern "C" fn ashen_rust_version() -> i32 { 4 }  // v4: +image blur/resize

// =====================================================================
// PHYSICS  (mirrors physics.World._step and helpers, same order)
// =====================================================================

const BODY: usize = 24;
const COLL: usize = 8;
const EVENT: usize = 10;

thread_local! {
    static EVENTS: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Copy the events produced by the last `ashen_physics_step` on this
/// thread into `out` (capacity `cap` events).  Returns the event count.
#[no_mangle]
pub unsafe extern "C" fn ashen_copy_events(out: *mut f64, cap: i64) -> i64 {
    EVENTS.with(|e| {
        let e = e.borrow();
        let n = e.len() / EVENT;
        let take = n.min(cap.max(0) as usize);
        if take > 0 && !out.is_null() {
            std::ptr::copy_nonoverlapping(e.as_ptr(), out, take * EVENT);
        }
        n as i64
    })
}

struct Phys<'a> {
    b: &'a mut [f64],
    n: usize,
    coll: &'a [f64],
    ncoll: usize,
    gravity: V3,
    rest_speed: f64,
    sleep_speed: f64,
    events: Vec<f64>,
    touched: Vec<bool>,
}

impl<'a> Phys<'a> {
    #[inline] fn pos(&self, i: usize) -> V3 {
        let o = i * BODY; [self.b[o], self.b[o + 1], self.b[o + 2]]
    }
    #[inline] fn vel(&self, i: usize) -> V3 {
        let o = i * BODY; [self.b[o + 3], self.b[o + 4], self.b[o + 5]]
    }
    #[inline] fn set_pos(&mut self, i: usize, p: V3) {
        let o = i * BODY; self.b[o] = p[0]; self.b[o + 1] = p[1]; self.b[o + 2] = p[2];
    }
    #[inline] fn set_vel(&mut self, i: usize, v: V3) {
        let o = i * BODY; self.b[o + 3] = v[0]; self.b[o + 4] = v[1]; self.b[o + 5] = v[2];
    }
    #[inline] fn half(&self, i: usize) -> V3 {
        let o = i * BODY; [self.b[o + 12], self.b[o + 13], self.b[o + 14]]
    }
    #[inline] fn radius(&self, i: usize) -> f64 { self.b[i * BODY + 15] }
    #[inline] fn inv_mass(&self, i: usize) -> f64 { 1.0 / self.b[i * BODY + 16] }
    #[inline] fn is_box(&self, i: usize) -> bool { self.b[i * BODY + 21] != 0.0 }
    #[inline] fn sleeping(&self, i: usize) -> bool { self.b[i * BODY + 22] != 0.0 }
    #[inline] fn set_sleeping(&mut self, i: usize, s: bool) {
        self.b[i * BODY + 22] = if s { 1.0 } else { 0.0 };
    }
    #[inline] fn extent_along(&self, i: usize, normal: V3) -> f64 {
        if !self.is_box(i) { return self.radius(i); }
        let h = self.half(i);
        normal[0].abs() * h[0] + normal[1].abs() * h[1] + normal[2].abs() * h[2]
    }

    fn push_event(&mut self, body: usize, other: i64, normal: V3,
                  impact: f64, point: V3) {
        self.events.extend_from_slice(&[
            body as f64, other as f64, normal[0], normal[1], normal[2],
            impact, point[0], point[1], point[2], 0.0]);
    }

    /// Mirror of World._bounce.  Returns true if a Collision was made.
    fn bounce(&mut self, i: usize, normal: V3, other: i64, point: V3) -> bool {
        let vel = self.vel(i);
        let vn = dot(vel, normal);
        if vn >= 0.0 { return false; }
        let impact = -vn;
        let bounciness = self.b[i * BODY + 17];
        let friction = self.b[i * BODY + 18];
        let rest = if impact <= self.rest_speed { 0.0 } else { bounciness };
        let v = sub(vel, mul(normal, (1.0 + rest) * vn));
        let tangent = sub(v, mul(normal, dot(v, normal)));
        let v = sub(v, mul(tangent, friction));
        self.set_vel(i, v);
        if rest != 0.0 {
            let o = i * BODY;
            for k in 9..12 { self.b[o + k] *= 0.7; }
        }
        self.push_event(i, other, normal, impact, point);
        true
    }

    /// Mirror of World._pair_impulse (a is on the +normal side).
    fn pair_impulse(&mut self, a: usize, b: usize, normal: V3,
                    push: f64) -> bool {
        let (ia, ib) = (self.inv_mass(a), self.inv_mass(b));
        let total_inv = ia + ib;
        let pa = add(self.pos(a), mul(normal, push * ia / total_inv));
        self.set_pos(a, pa);
        let pb = sub(self.pos(b), mul(normal, push * ib / total_inv));
        self.set_pos(b, pb);
        let rel = dot(sub(self.vel(a), self.vel(b)), normal);
        if rel >= 0.0 { return false; }
        let rest = if -rel <= self.rest_speed { 0.0 } else {
            (self.b[a * BODY + 17] + self.b[b * BODY + 17]) / 2.0
        };
        let j = -(1.0 + rest) * rel / total_inv;
        let va = add(self.vel(a), mul(normal, j * ia));
        self.set_vel(a, va);
        let vb = sub(self.vel(b), mul(normal, j * ib));
        self.set_vel(b, vb);
        let point = mul(add(self.pos(a), self.pos(b)), 0.5);
        self.push_event(a, b as i64, normal, -rel, point);
        true
    }

    fn sphere_vs_sphere(&mut self, i: usize, center: V3, radius: f64,
                        other: i64, pair: Option<usize>) -> bool {
        let delta = sub(self.pos(i), center);
        let dist = len(delta);
        let reach = self.radius(i) + radius;
        if dist >= reach { return false; }
        let normal = if dist > 1e-12 { mul(delta, 1.0 / dist) }
                     else { [0.0, 0.0, 1.0] };
        let push = reach - dist;
        match pair {
            None => {
                let p = add(self.pos(i), mul(normal, push));
                self.set_pos(i, p);
                let point = add(center, mul(normal, radius));
                self.bounce(i, normal, other, point)
            }
            Some(j) => self.pair_impulse(i, j, normal, push),
        }
    }

    fn sphere_vs_box(&mut self, i: usize, center: V3, half: V3,
                     other: i64, pair: Option<usize>) -> bool {
        let pos = self.pos(i);
        let closest = [
            clamp(pos[0], center[0] - half[0], center[0] + half[0]),
            clamp(pos[1], center[1] - half[1], center[1] + half[1]),
            clamp(pos[2], center[2] - half[2], center[2] + half[2]),
        ];
        let delta = sub(pos, closest);
        let dist = len(delta);
        let (normal, push, point);
        if dist > 1e-12 {
            if dist >= self.radius(i) { return false; }
            normal = mul(delta, 1.0 / dist);
            push = self.radius(i) - dist;
            point = closest;
        } else {
            let gaps = [half[0] - (pos[0] - center[0]).abs(),
                        half[1] - (pos[1] - center[1]).abs(),
                        half[2] - (pos[2] - center[2]).abs()];
            let mut axis = 0;
            for k in 1..3 { if gaps[k] < gaps[axis] { axis = k; } }
            let sign = if pos[axis] >= center[axis] { 1.0 } else { -1.0 };
            let mut n = [0.0; 3]; n[axis] = sign;
            normal = n;
            push = gaps[axis] + self.radius(i);
            point = pos;
        }
        match pair {
            None => {
                let p = add(self.pos(i), mul(normal, push));
                self.set_pos(i, p);
                self.bounce(i, normal, other, point)
            }
            Some(j) => self.pair_impulse(i, j, normal, push),
        }
    }

    fn box_vs_sphere(&mut self, i: usize, center: V3, radius: f64,
                     other: i64) -> bool {
        let pos = self.pos(i);
        let half = self.half(i);
        let closest = [
            clamp(center[0], pos[0] - half[0], pos[0] + half[0]),
            clamp(center[1], pos[1] - half[1], pos[1] + half[1]),
            clamp(center[2], pos[2] - half[2], pos[2] + half[2]),
        ];
        let delta = sub(closest, center);
        let dist = len(delta);
        if dist >= radius { return false; }
        let (normal, push) = if dist > 1e-12 {
            (mul(delta, 1.0 / dist), radius - dist)
        } else { ([0.0, 0.0, 1.0], radius) };
        let p = add(self.pos(i), mul(normal, push));
        self.set_pos(i, p);
        self.bounce(i, normal, other, closest)
    }

    fn box_vs_box(&mut self, i: usize, center: V3, half: V3,
                  other: i64, pair: Option<usize>) -> bool {
        let pos = self.pos(i);
        let own = self.half(i);
        let overlap = [
            own[0] + half[0] - (pos[0] - center[0]).abs(),
            own[1] + half[1] - (pos[1] - center[1]).abs(),
            own[2] + half[2] - (pos[2] - center[2]).abs(),
        ];
        if overlap[0].min(overlap[1]).min(overlap[2]) <= 0.0 {
            return false;
        }
        let mut axis = 0;
        for k in 1..3 { if overlap[k] < overlap[axis] { axis = k; } }
        let sign = if pos[axis] >= center[axis] { 1.0 } else { -1.0 };
        let mut normal = [0.0; 3]; normal[axis] = sign;
        match pair {
            None => {
                let p = add(self.pos(i), mul(normal, overlap[axis]));
                self.set_pos(i, p);
                let point = self.pos(i);
                self.bounce(i, normal, other, point)
            }
            Some(j) => self.pair_impulse(i, j, normal, overlap[axis]),
        }
    }

    fn vs_static(&mut self, i: usize, k: usize) -> bool {
        let o = k * COLL;
        let kind = self.coll[o] as i32;
        let c = [self.coll[o + 1], self.coll[o + 2], self.coll[o + 3]];
        let half = [self.coll[o + 4], self.coll[o + 5], self.coll[o + 6]];
        let extra = self.coll[o + 7];
        let other = -1 - k as i64;
        match kind {
            0 => { // plane: c = normal, extra = offset
                let extent = self.extent_along(i, c);
                let depth = extra + extent - dot(self.pos(i), c);
                if depth <= 0.0 { return false; }
                let p = add(self.pos(i), mul(c, depth));
                self.set_pos(i, p);
                let point = sub(self.pos(i), mul(c, self.extent_along(i, c)));
                self.bounce(i, c, other, point)
            }
            1 => { // static sphere: c = centre, extra = radius
                if !self.is_box(i) {
                    self.sphere_vs_sphere(i, c, extra, other, None)
                } else {
                    self.box_vs_sphere(i, c, extra, other)
                }
            }
            _ => { // static box
                if !self.is_box(i) {
                    self.sphere_vs_box(i, c, half, other, None)
                } else {
                    self.box_vs_box(i, c, half, other, None)
                }
            }
        }
    }

    fn vs_body(&mut self, a: usize, b: usize) -> bool {
        match (self.is_box(a), self.is_box(b)) {
            (false, false) => {
                let (p, r) = (self.pos(b), self.radius(b));
                self.sphere_vs_sphere(a, p, r, b as i64, Some(b))
            }
            (false, true) => {
                let (p, h) = (self.pos(b), self.half(b));
                self.sphere_vs_box(a, p, h, b as i64, Some(b))
            }
            (true, false) => {
                // Python swaps: sphere is `a` in the impulse/event.
                let (p, h) = (self.pos(a), self.half(a));
                self.sphere_vs_box(b, p, h, a as i64, Some(a))
            }
            (true, true) => {
                let (p, h) = (self.pos(b), self.half(b));
                self.box_vs_box(a, p, h, b as i64, Some(b))
            }
        }
    }

    fn step_once(&mut self, dt: f64) {
        for t in self.touched.iter_mut() { *t = false; }
        for i in 0..self.n {
            if self.sleeping(i) { continue; }
            let o = i * BODY;
            let gs = self.b[o + 20];
            let mut v = add(self.vel(i), mul(self.gravity, gs * dt));
            let drag = self.b[o + 19];
            if drag != 0.0 { v = mul(v, (-drag * dt).exp()); }
            self.set_vel(i, v);
            let p = add(self.pos(i), mul(v, dt));
            self.set_pos(i, p);
            for k in 0..3 {
                let rot = self.b[o + 6 + k] + self.b[o + 9 + k] * dt;
                self.b[o + 6 + k] = rot.rem_euclid(360.0);
            }
        }
        for i in 0..self.n {
            if self.sleeping(i) { continue; }
            for k in 0..self.ncoll {
                if self.vs_static(i, k) { self.touched[i] = true; }
            }
        }
        for a in 0..self.n {
            for b in (a + 1)..self.n {
                if self.sleeping(a) && self.sleeping(b) { continue; }
                if self.vs_body(a, b) {
                    self.touched[a] = true;
                    self.touched[b] = true;
                    self.set_sleeping(a, false);
                    self.set_sleeping(b, false);
                }
            }
        }
        for i in 0..self.n {
            if self.touched[i] && len(self.vel(i)) <= self.sleep_speed {
                self.set_vel(i, [0.0; 3]);
                let o = i * BODY;
                self.b[o + 9] = 0.0; self.b[o + 10] = 0.0; self.b[o + 11] = 0.0;
                self.set_sleeping(i, true);
            }
        }
    }
}

/// params: gravity3, rest_speed, sleep_speed, dt, substeps.
/// Returns the number of collision events (fetch via ashen_copy_events).
#[no_mangle]
pub unsafe extern "C" fn ashen_physics_step(
    bodies: *mut f64, n_bodies: i64,
    colliders: *const f64, n_colliders: i64,
    params: *const f64,
) -> i64 {
    let n = n_bodies.max(0) as usize;
    let ncoll = n_colliders.max(0) as usize;
    let b = slice::from_raw_parts_mut(bodies, n * BODY);
    let coll = if ncoll == 0 { &[][..] }
               else { slice::from_raw_parts(colliders, ncoll * COLL) };
    let p = slice::from_raw_parts(params, 7);
    let substeps = (p[6] as i64).max(1);
    let dt = p[5] / substeps as f64;
    let mut phys = Phys {
        b, n, coll, ncoll,
        gravity: [p[0], p[1], p[2]],
        rest_speed: p[3], sleep_speed: p[4],
        events: Vec::new(), touched: vec![false; n],
    };
    for _ in 0..substeps { phys.step_once(dt); }
    let count = (phys.events.len() / EVENT) as i64;
    EVENTS.with(|e| *e.borrow_mut() = phys.events);
    count
}

// =====================================================================
// CLOTH  (mirrors cloth.Cloth._substep and helpers, same order)
// =====================================================================

/// One full `Cloth.step(dt, substeps, iterations)` in Rust.
///
/// * `pos`, `vel`: n*3 in-place. `w`: n inverse masses (0 = pinned).
///   `pinned`: n bytes.
/// * constraints: `con_idx` m*2 i32, `con_val` m*3 (rest, compliance,
///   lambda in/out), `con_alive` m bytes in/out, `con_struct` m bytes.
/// * `faces`: f*3 i32 (wind). Colliders stride 8, kinds 0 sphere
///   (centre, radius in slot 4), 1 box (centre, half3), 2 plane
///   (normal, offset in slot 4); ground plane appended last, as Python.
/// * params: gravity3, wind3, wind_strength, damping, friction,
///   thickness, ground_z (NaN = none), mass, tear_strain (NaN = none),
///   dt, substeps, iterations, self_collision(0/1), cols, pressure.
/// Returns the number of newly torn constraints.
#[no_mangle]
pub unsafe extern "C" fn ashen_cloth_step(
    pos: *mut f64, vel: *mut f64, w: *const f64, pinned: *const u8, n: i64,
    con_idx: *const i32, con_val: *mut f64, con_alive: *mut u8,
    con_struct: *const u8, m: i64,
    faces: *const i32, n_faces: i64,
    colliders: *const f64, n_colliders: i64,
    params: *const f64,
) -> i64 {
    let n = n.max(0) as usize;
    let m = m.max(0) as usize;
    let nf = n_faces.max(0) as usize;
    let ncoll = n_colliders.max(0) as usize;
    let pos = slice::from_raw_parts_mut(pos, n * 3);
    let vel = slice::from_raw_parts_mut(vel, n * 3);
    let w = slice::from_raw_parts(w, n);
    let pinned = slice::from_raw_parts(pinned, n);
    let con_idx = slice::from_raw_parts(con_idx, m * 2);
    let con_val = slice::from_raw_parts_mut(con_val, m * 3);
    let con_alive = slice::from_raw_parts_mut(con_alive, m);
    let con_struct = slice::from_raw_parts(con_struct, m);
    let faces = slice::from_raw_parts(faces, nf * 3);
    let coll = if ncoll == 0 { &[][..] }
               else { slice::from_raw_parts(colliders, ncoll * COLL) };
    let p = slice::from_raw_parts(params, 19);
    let gravity = [p[0], p[1], p[2]];
    let wind = [p[3], p[4], p[5]];
    let (wind_strength, damping, friction, thickness) = (p[6], p[7], p[8], p[9]);
    let ground_z = p[10];
    let mass = p[11];
    let tear_strain = p[12];
    let substeps = (p[14] as i64).max(1);
    let iterations = (p[15] as i64).max(1);
    let self_collision = p[16] != 0.0;
    let cols = (p[17] as i64).max(1) as usize;
    let pressure = p[18];
    let h = p[13] / substeps as f64;

    let get = |buf: &[f64], i: usize| -> V3 {
        [buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]]
    };
    let mut torn: i64 = 0;
    let mut acc = vec![[0.0f64; 3]; n];
    let mut prev = vec![0.0f64; n * 3];

    for _ in 0..substeps {
        // -- accelerations: gravity + per-triangle aerodynamic wind
        for a in acc.iter_mut() { *a = gravity; }
        if (wind_strength != 0.0 && len(wind) > 0.0) || pressure != 0.0 {
            let m_p = mass / n as f64;
            for f in 0..nf {
                let (a, b, c) = (faces[f * 3] as usize,
                                 faces[f * 3 + 1] as usize,
                                 faces[f * 3 + 2] as usize);
                let (pa, pb, pc) = (get(pos, a), get(pos, b), get(pos, c));
                let n2 = cross(sub(pb, pa), sub(pc, pa));
                let area2 = len(n2);
                if area2 < 1e-14 { continue; }
                let nrm = mul(n2, 1.0 / area2);
                let v_tri = mul(add(add(get(vel, a), get(vel, b)),
                                    get(vel, c)), 1.0 / 3.0);
                let rel = sub(wind, v_tri);
                // Exact Python op order (bit-identical claim):
                // (wind_strength * dot(n, rel) + pressure)
                //     * (area2 / 2) / (3 * m_p)
                let fv = mul(nrm, (wind_strength * dot(nrm, rel) + pressure)
                             * (area2 / 2.0) / (3.0 * m_p));
                for i in [a, b, c] { acc[i] = add(acc[i], fv); }
            }
        }
        // -- predict
        prev.copy_from_slice(pos);
        let damp = (-damping * h).exp();
        for i in 0..n {
            if pinned[i] != 0 { continue; }
            let v = mul(add(get(vel, i), mul(acc[i], h)), damp);
            vel[i * 3] = v[0]; vel[i * 3 + 1] = v[1]; vel[i * 3 + 2] = v[2];
            let q = add(get(pos, i), mul(v, h));
            pos[i * 3] = q[0]; pos[i * 3 + 1] = q[1]; pos[i * 3 + 2] = q[2];
        }
        for c in 0..m { con_val[c * 3 + 2] = 0.0; }  // lambda reset
        let mut contacts: Vec<Option<V3>> = vec![None; n];
        for _ in 0..iterations {
            // -- XPBD distance constraints
            for c in 0..m {
                if con_alive[c] == 0 { continue; }
                let a = con_idx[c * 2] as usize;
                let b = con_idx[c * 2 + 1] as usize;
                let (wa, wb) = (w[a], w[b]);
                let w_sum = wa + wb;
                if w_sum == 0.0 { continue; }
                let (pa, pb) = (get(pos, a), get(pos, b));
                let (dx, dy, dz) = (pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist < 1e-12 { continue; }
                let alpha_tilde = con_val[c * 3 + 1] / (h * h);
                let lambda = con_val[c * 3 + 2];
                let d_lambda = (-(dist - con_val[c * 3])
                                - alpha_tilde * lambda) / (w_sum + alpha_tilde);
                con_val[c * 3 + 2] = lambda + d_lambda;
                let s = d_lambda / dist;
                if wa != 0.0 {
                    let k = s * wa;
                    pos[a * 3] = pa[0] + dx * k;
                    pos[a * 3 + 1] = pa[1] + dy * k;
                    pos[a * 3 + 2] = pa[2] + dz * k;
                }
                if wb != 0.0 {
                    let k = s * wb;
                    pos[b * 3] = pb[0] - dx * k;
                    pos[b * 3 + 1] = pb[1] - dy * k;
                    pos[b * 3 + 2] = pb[2] - dz * k;
                }
            }
            // -- colliders (+ ground last), positional friction
            contacts = cloth_collide(pos, &prev, pinned, n, coll, ncoll,
                                     thickness, ground_z, friction);
            if self_collision {
                cloth_self_collide(pos, w, pinned, n, thickness, cols);
            }
        }
        // -- velocity from positions, inelastic contact + friction
        for i in 0..n {
            if pinned[i] != 0 {
                vel[i * 3] = 0.0; vel[i * 3 + 1] = 0.0; vel[i * 3 + 2] = 0.0;
                continue;
            }
            let mut v = mul(sub(get(pos, i), get(&prev, i)), 1.0 / h);
            if let Some(normal) = contacts[i] {
                let vn = mul(normal, dot(v, normal));
                let tangent = sub(v, vn);
                let keep = (1.0 - friction * h * 24.0).max(0.0);
                v = mul(tangent, keep);
            }
            vel[i * 3] = v[0]; vel[i * 3 + 1] = v[1]; vel[i * 3 + 2] = v[2];
        }
        // -- tearing (structural only)
        if !tear_strain.is_nan() {
            for c in 0..m {
                if con_alive[c] != 0 && con_struct[c] != 0 {
                    let a = con_idx[c * 2] as usize;
                    let b = con_idx[c * 2 + 1] as usize;
                    let d = len(sub(get(pos, a), get(pos, b)));
                    if d > con_val[c * 3] * (1.0 + tear_strain) {
                        con_alive[c] = 0;
                        torn += 1;
                    }
                }
            }
        }
    }
    torn
}

fn cloth_collide(pos: &mut [f64], prev: &[f64], pinned: &[u8], n: usize,
                 coll: &[f64], ncoll: usize, thickness: f64,
                 ground_z: f64, friction: f64) -> Vec<Option<V3>> {
    let mut contacts: Vec<Option<V3>> = vec![None; n];
    let t = thickness;
    let total = ncoll + if ground_z.is_nan() { 0 } else { 1 };
    for i in 0..n {
        if pinned[i] != 0 { continue; }
        let mut p = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
        for k in 0..total {
            // (kind, centre/normal, half, extra); ground = plane last
            let (kind, c, half, extra) = if k < ncoll {
                let o = k * COLL;
                (coll[o] as i32,
                 [coll[o + 1], coll[o + 2], coll[o + 3]],
                 [coll[o + 4], coll[o + 5], coll[o + 6]],
                 coll[o + 4])
            } else {
                (2, [0.0, 0.0, 1.0], [0.0; 3], ground_z)
            };
            match kind {
                2 => { // plane
                    let depth = extra + t - dot(p, c);
                    if depth > 0.0 {
                        p = add(p, mul(c, depth));
                        contacts[i] = Some(c);
                    }
                }
                0 => { // sphere
                    let delta = sub(p, c);
                    let dist = len(delta);
                    let reach = extra + t;
                    if dist < reach {
                        let nrm = if dist > 1e-12 { mul(delta, 1.0 / dist) }
                                  else { [0.0, 0.0, 1.0] };
                        p = add(c, mul(nrm, reach));
                        contacts[i] = Some(nrm);
                    }
                }
                _ => { // box
                    let local = sub(p, c);
                    if (0..3).all(|a| local[a].abs() < half[a] + t) {
                        let gaps = [half[0] + t - local[0].abs(),
                                    half[1] + t - local[1].abs(),
                                    half[2] + t - local[2].abs()];
                        let mut axis = 0;
                        for a in 1..3 { if gaps[a] < gaps[axis] { axis = a; } }
                        let sign = if local[axis] >= 0.0 { 1.0 } else { -1.0 };
                        let mut nrm = [0.0; 3]; nrm[axis] = sign;
                        p = add(p, mul(nrm, gaps[axis]));
                        contacts[i] = Some(nrm);
                    }
                }
            }
        }
        if let Some(nrm) = contacts[i] {
            if friction != 0.0 {
                let prev_i = [prev[i * 3], prev[i * 3 + 1], prev[i * 3 + 2]];
                let mv = sub(p, prev_i);
                let tangent = sub(mv, mul(nrm, dot(mv, nrm)));
                p = sub(p, mul(tangent, friction));
            }
        }
        pos[i * 3] = p[0]; pos[i * 3 + 1] = p[1]; pos[i * 3 + 2] = p[2];
    }
    contacts
}

fn cloth_self_collide(pos: &mut [f64], w: &[f64], pinned: &[u8], n: usize,
                      thickness: f64, cols: usize) {
    let min_dist = (2.0 * thickness).max(1e-4);
    let cell = min_dist;
    let key = |p: V3| -> (i64, i64, i64) {
        ((p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64,
         (p[2] / cell).floor() as i64)
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for i in 0..n {
        grid.entry(key([pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]]))
            .or_default().push(i);
    }
    for i in 0..n {
        let (cx, cy, cz) = key([pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]]);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(members) = grid.get(&(cx + dx, cy + dy, cz + dz))
                        else { continue };
                    // member lists are fixed at build time (as Python);
                    // index-copy each j so pos can mutate during the pass
                    for mi in 0..members.len() {
                        let j = members[mi];
                        if j <= i { continue; }
                        if (i % cols).abs_diff(j % cols) <= 1
                            && (i / cols).abs_diff(j / cols) <= 1 {
                            continue;
                        }
                        let pi = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
                        let pj = [pos[j * 3], pos[j * 3 + 1], pos[j * 3 + 2]];
                        let delta = sub(pi, pj);
                        let dist = len(delta);
                        if dist >= min_dist || dist < 1e-12 { continue; }
                        let wa = if pinned[i] != 0 { 0.0 } else { w[i] };
                        let wb = if pinned[j] != 0 { 0.0 } else { w[j] };
                        // NB: Python uses _inv_mass (unpinned weight);
                        // w[] equals that for unpinned particles.
                        if wa + wb == 0.0 { continue; }
                        let push = (min_dist - dist) / (wa + wb);
                        let nrm = mul(delta, 1.0 / dist);
                        let qi = add(pi, mul(nrm, push * wa));
                        let qj = sub(pj, mul(nrm, push * wb));
                        pos[i * 3] = qi[0]; pos[i * 3 + 1] = qi[1];
                        pos[i * 3 + 2] = qi[2];
                        pos[j * 3] = qj[0]; pos[j * 3 + 1] = qj[1];
                        pos[j * 3 + 2] = qj[2];
                    }
                }
            }
        }
    }
}

// =====================================================================
// SOFT BODY + HAIR  (mirror soft_hair.SoftBody.step / Hair.step)
// =====================================================================


/// CPython 3.12+ `sum()` over floats: Neumaier compensated summation.
/// The Python reference uses `sum(...)` for the soft-body volume
/// denominator and the hair clump centre; a naive sequential sum
/// differs by ~1 ulp and then diverges over steps, so mirror it.
#[inline]
fn neumaier_sum<I: Iterator<Item = f64>>(iter: I) -> f64 {
    let (mut sum, mut c) = (0.0f64, 0.0f64);
    for x in iter {
        let t = sum + x;
        if sum.abs() >= x.abs() { c += (sum - t) + x; }
        else { c += (x - t) + sum; }
        sum = t;
    }
    sum + c
}

/// One XPBD distance spring, exact `_solve_springs` operation order.
/// `pos` is the whole flat buffer; `a`/`b` are particle indices.
#[inline]
fn solve_spring(pos: &mut [f64], a: usize, b: usize, rest: f64,
                compliance: f64, lambda: &mut f64, wa: f64, wb: f64,
                dt: f64) {
    let w = wa + wb;
    if w == 0.0 { return; }
    let pa = [pos[a * 3], pos[a * 3 + 1], pos[a * 3 + 2]];
    let pb = [pos[b * 3], pos[b * 3 + 1], pos[b * 3 + 2]];
    let d = sub(pb, pa);
    let dist = len(d);
    if dist < 1e-12 { return; }
    let n = mul(d, 1.0 / dist);
    let c = dist - rest;
    let alpha_tilde = compliance / (dt * dt);
    let dlambda = (-c - alpha_tilde * *lambda) / (w + alpha_tilde);
    *lambda += dlambda;
    let corr = mul(n, dlambda);
    if wa != 0.0 {
        let q = sub(pa, mul(corr, wa));
        pos[a * 3] = q[0]; pos[a * 3 + 1] = q[1]; pos[a * 3 + 2] = q[2];
    }
    if wb != 0.0 {
        // NB: pb was read before a moved, exactly as the Python tuples.
        let q = add(pb, mul(corr, wb));
        pos[b * 3] = q[0]; pos[b * 3 + 1] = q[1]; pos[b * 3 + 2] = q[2];
    }
}

/// One full `SoftBody.step(dt, substeps, iterations)` in Rust.
///
/// * `pos`, `vel`: n*3 in-place. `pinned`: n bytes (inv_mass 0/1).
/// * springs: `spr_idx` m*2 i32, `spr_val` m*3 (rest in/out -- plastic
///   creep mutates it -- compliance, lambda in/out).
/// * `faces`: f*3 i32 (volume pass). `goal`: n*3, `goal_w`: n.
/// * `spheres`: s*4 (centre3, radius).
/// * params: gravity3, damping, ground_z (NaN = none), friction,
///   volume_stiffness, rest_volume, goal_stiffness,
///   plastic_yield (NaN = none), plastic_rate, dt, substeps, iterations.
/// Returns 1.
#[no_mangle]
pub unsafe extern "C" fn ashen_soft_step(
    pos: *mut f64, vel: *mut f64, n: i64, pinned: *const u8,
    spr_idx: *const i32, spr_val: *mut f64, m: i64,
    faces: *const i32, n_faces: i64,
    goal: *const f64, goal_w: *const f64,
    spheres: *const f64, n_spheres: i64,
    params: *const f64,
) -> i64 {
    let n = n.max(0) as usize;
    let m = m.max(0) as usize;
    let nf = n_faces.max(0) as usize;
    let ns = n_spheres.max(0) as usize;
    if n == 0 { return 1; }
    let pos = slice::from_raw_parts_mut(pos, n * 3);
    let vel = slice::from_raw_parts_mut(vel, n * 3);
    let pinned = slice::from_raw_parts(pinned, n);
    let spr_idx = slice::from_raw_parts(spr_idx, m * 2);
    let spr_val = slice::from_raw_parts_mut(spr_val, m * 3);
    let faces = slice::from_raw_parts(faces, nf * 3);
    let goal = slice::from_raw_parts(goal, n * 3);
    let goal_w = slice::from_raw_parts(goal_w, n);
    let spheres = if ns == 0 { &[][..] }
                  else { slice::from_raw_parts(spheres, ns * 4) };
    let p = slice::from_raw_parts(params, 15);
    let gravity = [p[0], p[1], p[2]];
    let (damping, ground_z, friction) = (p[3], p[4], p[5]);
    let (volume_stiffness, rest_volume) = (p[6], p[7]);
    let goal_stiffness = p[8];
    let (plastic_yield, plastic_rate) = (p[9], p[10]);
    let substeps = (p[12] as i64).max(1);
    let iterations = (p[13] as i64).max(1);
    // p[14] reserved (keeps the params block even-length for callers)
    let h = p[11] / substeps as f64;
    let inv_mass: Vec<f64> = (0..n)
        .map(|i| if pinned[i] != 0 { 0.0 } else { 1.0 }).collect();
    let damp = (-damping * h).exp();
    let get = |buf: &[f64], i: usize| -> V3 {
        [buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]]
    };
    let mut prev = vec![0.0f64; n * 3];
    let mut grads = vec![[0.0f64; 3]; n];

    for _ in 0..substeps {
        prev.copy_from_slice(pos);
        for i in 0..n {
            if inv_mass[i] == 0.0 {
                vel[i * 3] = 0.0; vel[i * 3 + 1] = 0.0; vel[i * 3 + 2] = 0.0;
                continue;
            }
            let v = mul(add(get(vel, i), mul(gravity, h)), damp);
            vel[i * 3] = v[0]; vel[i * 3 + 1] = v[1]; vel[i * 3 + 2] = v[2];
            let q = add(get(pos, i), mul(v, h));
            pos[i * 3] = q[0]; pos[i * 3 + 1] = q[1]; pos[i * 3 + 2] = q[2];
        }
        for s in 0..m { spr_val[s * 3 + 2] = 0.0; }  // lambda reset
        for _ in 0..iterations {
            for s in 0..m {
                let a = spr_idx[s * 2] as usize;
                let b = spr_idx[s * 2 + 1] as usize;
                let (rest, compliance) = (spr_val[s * 3], spr_val[s * 3 + 1]);
                let mut lambda = spr_val[s * 3 + 2];
                solve_spring(pos, a, b, rest, compliance, &mut lambda,
                             inv_mass[a], inv_mass[b], h);
                spr_val[s * 3 + 2] = lambda;
            }
            // -- volume-preservation (pressure) pass
            if volume_stiffness > 0.0 {
                for g in grads.iter_mut() { *g = [0.0; 3]; }
                let mut vol = 0.0f64;
                for f in 0..nf {
                    let (a, b, c) = (faces[f * 3] as usize,
                                     faces[f * 3 + 1] as usize,
                                     faces[f * 3 + 2] as usize);
                    let (pa, pb, pc) = (get(pos, a), get(pos, b), get(pos, c));
                    vol += dot(pa, cross(pb, pc)) / 6.0;
                    for (i, g) in [(a, cross(pb, pc)), (b, cross(pc, pa)),
                                   (c, cross(pa, pb))] {
                        grads[i] = add(grads[i], mul(g, 1.0 / 6.0));
                    }
                }
                let err = vol.abs() - rest_volume;
                let denom = neumaier_sum(
                    (0..n).map(|i| inv_mass[i] * dot(grads[i], grads[i])));
                if denom >= 1e-18 {
                    let sign = if vol >= 0.0 { 1.0 } else { -1.0 };
                    let scale = -sign * err / denom * volume_stiffness;
                    for i in 0..n {
                        if inv_mass[i] != 0.0 {
                            let q = add(get(pos, i),
                                        mul(grads[i], scale * inv_mass[i]));
                            pos[i * 3] = q[0];
                            pos[i * 3 + 1] = q[1];
                            pos[i * 3 + 2] = q[2];
                        }
                    }
                }
            }
            // -- goal stiffness
            if goal_stiffness > 0.0 {
                for i in 0..n {
                    let w = goal_w[i] * goal_stiffness;
                    if w != 0.0 && inv_mass[i] != 0.0 {
                        let pi = get(pos, i);
                        let q = add(pi, mul(sub(get(goal, i), pi), w * 0.25));
                        pos[i * 3] = q[0]; pos[i * 3 + 1] = q[1];
                        pos[i * 3 + 2] = q[2];
                    }
                }
            }
            // -- collide: ground (positional friction) then spheres
            for i in 0..n {
                if pinned[i] != 0 { continue; }
                let (mut x, mut y, mut z) =
                    (pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
                if !ground_z.is_nan() && z < ground_z {
                    x += (prev[i * 3] - x) * friction;
                    y += (prev[i * 3 + 1] - y) * friction;
                    z = ground_z;
                }
                for s in 0..ns {
                    let centre = [spheres[s * 4], spheres[s * 4 + 1],
                                  spheres[s * 4 + 2]];
                    let radius = spheres[s * 4 + 3];
                    let d = sub([x, y, z], centre);
                    let dist = len(d);
                    if dist < radius {
                        let nrm = if dist > 1e-12 { mul(d, 1.0 / dist) }
                                  else { [0.0, 0.0, 1.0] };
                        let q = add(centre, mul(nrm, radius));
                        x = q[0]; y = q[1]; z = q[2];
                    }
                }
                pos[i * 3] = x; pos[i * 3 + 1] = y; pos[i * 3 + 2] = z;
            }
        }
        for i in 0..n {
            if inv_mass[i] != 0.0 {
                let v = mul(sub(get(pos, i), get(&prev, i)), 1.0 / h);
                vel[i * 3] = v[0]; vel[i * 3 + 1] = v[1]; vel[i * 3 + 2] = v[2];
            }
        }
        // -- plastic creep of rest lengths past the yield strain
        if !plastic_yield.is_nan() && plastic_rate > 0.0 {
            for s in 0..m {
                let a = spr_idx[s * 2] as usize;
                let b = spr_idx[s * 2 + 1] as usize;
                let rest = spr_val[s * 3];
                let dist = len(sub(get(pos, b), get(pos, a)));
                let strain = (dist - rest) / rest;
                if strain.abs() > plastic_yield {
                    let excess = dist
                        - rest * (1.0 + plastic_yield.copysign(strain));
                    spr_val[s * 3] = rest + excess * plastic_rate * 0.05;
                }
            }
        }
    }
    1
}

/// One full `Hair.step(dt, substeps)` in Rust.
///
/// Guides are flattened guide-major: guide g point k is particle
/// `g * (segments + 1) + k`, root (k = 0) pinned.  `pos`, `vel`,
/// `prev` are guides*(segments+1)*3 in-place; `lengths` is per-guide.
/// Clump neighbours (4 nearest roots, Python `sorted(...)[1:5]`
/// semantics incl. index tie-break) are found here, not in Python.
/// params: accel3 (gravity + wind*wind_strength, precomputed by the
/// caller), damping, centre3, radius, clump, bend_compliance, dt,
/// substeps.  Returns 1.
#[no_mangle]
pub unsafe extern "C" fn ashen_hair_step(
    pos: *mut f64, vel: *mut f64, prev: *mut f64,
    guides: i64, segments: i64, lengths: *const f64,
    params: *const f64,
) -> i64 {
    let g_count = guides.max(0) as usize;
    let seg_count = segments.max(0) as usize;
    if g_count == 0 || seg_count == 0 { return 1; }
    let per = seg_count + 1;
    let total = g_count * per;
    let pos = slice::from_raw_parts_mut(pos, total * 3);
    let vel = slice::from_raw_parts_mut(vel, total * 3);
    let prev = slice::from_raw_parts_mut(prev, total * 3);
    let lengths = slice::from_raw_parts(lengths, g_count);
    let p = slice::from_raw_parts(params, 12);
    let accel = [p[0], p[1], p[2]];
    let damping = p[3];
    let centre = [p[4], p[5], p[6]];
    let (radius, clump, bend_compliance) = (p[7], p[8], p[9]);
    let substeps = (p[11] as i64).max(1);
    let h = p[10] / substeps as f64;
    let damp = (-damping * h).exp();
    let get = |buf: &[f64], i: usize| -> V3 {
        [buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]]
    };

    // clump neighbours by root distance (roots move together)
    let mut neighbours: Vec<Vec<usize>> = Vec::new();
    if clump > 0.0 && g_count > 2 {
        let roots: Vec<V3> = (0..g_count).map(|g| get(pos, g * per)).collect();
        for i in 0..g_count {
            // distances precomputed once (same values the comparator
            // would recompute; order incl. index tie-break unchanged)
            let dists: Vec<f64> = (0..g_count)
                .map(|j| len(sub(roots[j], roots[i]))).collect();
            let mut order: Vec<usize> = (0..g_count).collect();
            order.sort_by(|&a, &b| {
                dists[a].partial_cmp(&dists[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            neighbours.push(order[1..5.min(g_count)].to_vec());
        }
    }

    let mut snapshot = vec![0.0f64; total * 3];
    // per-guide spring lambdas: segments (structural) then bends;
    // fresh (zeroed) every substep, kept across the 2 iterations.
    let mut lambdas = vec![0.0f64; seg_count + seg_count.saturating_sub(1)];

    for _ in 0..substeps {
        snapshot.copy_from_slice(pos);
        for gi in 0..g_count {
            let base = gi * per;
            let seg = lengths[gi] / seg_count as f64;
            for k in 1..=seg_count {
                let i = base + k;
                let v = mul(add(get(vel, i), mul(accel, h)), damp);
                vel[i * 3] = v[0]; vel[i * 3 + 1] = v[1]; vel[i * 3 + 2] = v[2];
                prev[i * 3] = pos[i * 3];
                prev[i * 3 + 1] = pos[i * 3 + 1];
                prev[i * 3 + 2] = pos[i * 3 + 2];
                let q = add(get(pos, i), mul(v, h));
                pos[i * 3] = q[0]; pos[i * 3 + 1] = q[1]; pos[i * 3 + 2] = q[2];
            }
            for l in lambdas.iter_mut() { *l = 0.0; }
            for _ in 0..2 {
                for k in 1..=seg_count {
                    let mut lambda = lambdas[k - 1];
                    solve_spring(pos, base + k - 1, base + k, seg, 0.0,
                                 &mut lambda,
                                 if k == 1 { 0.0 } else { 1.0 }, 1.0, h);
                    lambdas[k - 1] = lambda;
                }
                for k in 2..=seg_count {
                    let li = seg_count + (k - 2);
                    let mut lambda = lambdas[li];
                    solve_spring(pos, base + k - 2, base + k, 2.0 * seg,
                                 bend_compliance, &mut lambda,
                                 if k == 2 { 0.0 } else { 1.0 }, 1.0, h);
                    lambdas[li] = lambda;
                }
                // root pinned to the substep-start snapshot
                pos[base * 3] = snapshot[base * 3];
                pos[base * 3 + 1] = snapshot[base * 3 + 1];
                pos[base * 3 + 2] = snapshot[base * 3 + 2];
                if !neighbours.is_empty() {
                    let near = &neighbours[gi];
                    for k in 2..=seg_count {
                        let t = k as f64 / seg_count as f64;
                        let mut c = [0.0f64; 3];
                        for axis in 0..3 {
                            c[axis] = neumaier_sum(near.iter().map(
                                |&j| snapshot[(j * per + k) * 3 + axis]))
                                / near.len() as f64;
                        }
                        let i = base + k;
                        let pi = get(pos, i);
                        let q = add(pi, mul(sub(c, pi),
                                            clump * 0.0025 * t * t));
                        pos[i * 3] = q[0]; pos[i * 3 + 1] = q[1];
                        pos[i * 3 + 2] = q[2];
                    }
                }
                // scalp collision: keep points outside the sphere
                for k in 1..=seg_count {
                    let i = base + k;
                    let d = sub(get(pos, i), centre);
                    let dist = len(d);
                    if dist < radius {
                        let nrm = if dist > 1e-12 { mul(d, 1.0 / dist) }
                                  else { [0.0, 0.0, 1.0] };
                        let q = add(centre, mul(nrm, radius));
                        pos[i * 3] = q[0]; pos[i * 3 + 1] = q[1];
                        pos[i * 3 + 2] = q[2];
                    }
                }
            }
            for k in 1..=seg_count {
                let i = base + k;
                let v = mul(sub(get(pos, i), get(prev, i)), 1.0 / h);
                vel[i * 3] = v[0]; vel[i * 3 + 1] = v[1]; vel[i * 3 + 2] = v[2];
            }
        }
    }
    1
}

// =====================================================================
// LIQUID  (mirrors liquid.Liquid._step_sph / _step_flip)
// =====================================================================

/// Mirror of Liquid._clamp_to_domain.  Obstacles: k * (lo3, hi3).
fn liquid_clamp(pos: &mut [f64], vel: &mut [f64], n: usize,
                origin: V3, size: V3, obstacles: &[f64]) {
    let margin = 1e-4;
    for i in 0..n {
        for a in 0..3 {
            let lo = origin[a];
            let hi = lo + size[a];
            if pos[i * 3 + a] < lo + margin {
                pos[i * 3 + a] = lo + margin;
                vel[i * 3 + a] = 0.0;
            } else if pos[i * 3 + a] > hi - margin {
                pos[i * 3 + a] = hi - margin;
                vel[i * 3 + a] = 0.0;
            }
        }
        for ob in obstacles.chunks_exact(6) {
            let inside = (0..3).all(|a| pos[i * 3 + a] > ob[a]
                                     && pos[i * 3 + a] < ob[3 + a]);
            if !inside { continue; }
            let mut axis = 0;
            let mut best = f64::INFINITY;
            for a in 0..3 {
                let d = (pos[i * 3 + a] - ob[a]).min(ob[3 + a] - pos[i * 3 + a]);
                if d < best { best = d; axis = a; }
            }
            let depth_lo = pos[i * 3 + axis] - ob[axis];
            let depth_hi = ob[3 + axis] - pos[i * 3 + axis];
            pos[i * 3 + axis] = if depth_lo < depth_hi {
                ob[axis] - margin
            } else {
                ob[3 + axis] + margin
            };
            vel[i * 3 + axis] = 0.0;
        }
    }
}

/// Neighbour pairs i<j, |xi-xj| < h, via spatial hash (cell = h).
/// Deterministic: i ascending, fixed neighbour-cell scan order.
fn neighbour_pairs(pos: &[f64], n: usize, origin: V3, h: f64)
    -> Vec<(usize, usize)>
{
    let cell_of = |i: usize| -> (i64, i64, i64) {
        (((pos[i * 3] - origin[0]) / h).floor() as i64,
         ((pos[i * 3 + 1] - origin[1]) / h).floor() as i64,
         ((pos[i * 3 + 2] - origin[2]) / h).floor() as i64)
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for i in 0..n { grid.entry(cell_of(i)).or_default().push(i); }
    let mut pairs = Vec::new();
    for i in 0..n {
        let (cx, cy, cz) = cell_of(i);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(members) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &j in members {
                            if j <= i { continue; }
                            let d2 = (pos[i * 3] - pos[j * 3]).powi(2)
                                + (pos[i * 3 + 1] - pos[j * 3 + 1]).powi(2)
                                + (pos[i * 3 + 2] - pos[j * 3 + 2]).powi(2);
                            if d2 < h * h { pairs.push((i, j)); }
                        }
                    }
                }
            }
        }
    }
    pairs
}

/// WCSPH step(s), mirroring Liquid._step_sph (poly6 density + wall
/// kernel correction, Tait EOS, spiky pressure, viscosity laplacian,
/// XSPH, anti-clumping).  `pos`/`vel` n*3 and `density` n in-place
/// (numpy buffers passed zero-copy from Python).
/// `wall_table`: 41 values of the missing-kernel fraction F(u),
/// u = 0, 1/40, ..., 1 (same table Python builds).
/// params: origin3, size3, gravity3, h, particle_mass, rest_density,
/// stiffness, viscosity, xsph, spacing, dt, substeps.
#[no_mangle]
pub unsafe extern "C" fn ashen_sph_step(
    pos: *mut f64, vel: *mut f64, density: *mut f64, n: i64,
    obstacles: *const f64, n_obstacles: i64,
    wall_table: *const f64, params: *const f64,
) {
    let n = n.max(0) as usize;
    if n == 0 { return; }
    let pos = slice::from_raw_parts_mut(pos, n * 3);
    let vel = slice::from_raw_parts_mut(vel, n * 3);
    let density = slice::from_raw_parts_mut(density, n);
    let obstacles = if n_obstacles <= 0 { &[][..] } else {
        slice::from_raw_parts(obstacles, n_obstacles as usize * 6)
    };
    let wall = slice::from_raw_parts(wall_table, 41);
    let p = slice::from_raw_parts(params, 17);
    let origin = [p[0], p[1], p[2]];
    let size = [p[3], p[4], p[5]];
    let gravity = [p[6], p[7], p[8]];
    let (h, mass, rho0, stiffness, viscosity, xsph, spacing) =
        (p[9], p[10], p[11], p[12], p[13], p[14], p[15]);
    let dt = p[16]; // one substep; caller loops (emitters run in Python)
    let pi = std::f64::consts::PI;
    let poly6 = 315.0 / (64.0 * pi * h.powi(9));

    {
        let pairs = neighbour_pairs(pos, n, origin, h);
        // density: poly6, self term included
        let self_term = mass * poly6 * h.powi(6);
        for d in density.iter_mut() { *d = self_term; }
        for &(i, j) in &pairs {
            let r2 = (pos[i * 3] - pos[j * 3]).powi(2)
                + (pos[i * 3 + 1] - pos[j * 3 + 1]).powi(2)
                + (pos[i * 3 + 2] - pos[j * 3 + 2]).powi(2);
            let wgt = mass * poly6 * (h * h - r2).powi(3);
            density[i] += wgt;
            density[j] += wgt;
        }
        // wall kernel correction (missing half-space fraction x rho0)
        for i in 0..n {
            let mut frac = 0.0;
            for a in 0..3 {
                for dist in [pos[i * 3 + a] - origin[a],
                             origin[a] + size[a] - pos[i * 3 + a]] {
                    let u = clamp(dist / h, 0.0, 1.0) * 40.0;
                    let lo = (u.floor() as usize).min(39);
                    frac += wall[lo] + (wall[lo + 1] - wall[lo]) * (u - lo as f64);
                }
            }
            density[i] += rho0 * frac;
        }
        // Tait EOS, clamped at/below rest density
        let pressure: Vec<f64> = density.iter().map(|&rho| {
            stiffness * rho0 * (clamp(rho / rho0, 1.0, 1.3).powi(7) - 1.0) / 7.0
        }).collect();
        let mut accel = vec![0.0f64; n * 3];
        for i in 0..n {
            accel[i * 3] = gravity[0];
            accel[i * 3 + 1] = gravity[1];
            accel[i * 3 + 2] = gravity[2];
        }
        let spiky = -45.0 / (pi * h.powi(6));
        let lap_c = 45.0 / (pi * h.powi(6));
        for &(i, j) in &pairs {
            let diff = [pos[i * 3] - pos[j * 3],
                        pos[i * 3 + 1] - pos[j * 3 + 1],
                        pos[i * 3 + 2] - pos[j * 3 + 2]];
            let r = dot(diff, diff).max(1e-12).sqrt();
            let grad_w = spiky * (h - r).powi(2) / r;
            let p_term = mass * (pressure[i] / density[i].powi(2)
                                 + pressure[j] / density[j].powi(2));
            let lap_w = lap_c * (h - r);
            let v_term = mass * viscosity * lap_w / density[j].max(1.0);
            let v_term_i = mass * viscosity * lap_w / density[i].max(1.0);
            for a in 0..3 {
                let f_press = -(p_term * grad_w) * diff[a];
                let dv = vel[j * 3 + a] - vel[i * 3 + a];
                accel[i * 3 + a] += f_press + v_term * dv;
                accel[j * 3 + a] += -f_press - v_term_i * dv;
            }
        }
        for i in 0..n * 3 { vel[i] += accel[i] * dt; }
        if xsph != 0.0 && !pairs.is_empty() {
            let mut corr = vec![0.0f64; n * 3];
            for &(i, j) in &pairs {
                let r2 = (pos[i * 3] - pos[j * 3]).powi(2)
                    + (pos[i * 3 + 1] - pos[j * 3 + 1]).powi(2)
                    + (pos[i * 3 + 2] - pos[j * 3 + 2]).powi(2);
                let w_poly = poly6 * (h * h - r2).powi(3);
                let weight = mass * w_poly
                    / (0.5 * (density[i] + density[j])).max(1.0);
                for a in 0..3 {
                    let dv = (vel[j * 3 + a] - vel[i * 3 + a]) * weight;
                    corr[i * 3 + a] += dv;
                    corr[j * 3 + a] -= dv;
                }
            }
            for i in 0..n * 3 { vel[i] += xsph * corr[i]; }
        }
        for i in 0..n * 3 { pos[i] += vel[i] * dt; }
        // anti-clumping position correction (same pairs, 2 passes)
        for _ in 0..2 {
            let mut push = vec![0.0f64; n * 3];
            let mut any = false;
            for &(i, j) in &pairs {
                let diff = [pos[i * 3] - pos[j * 3],
                            pos[i * 3 + 1] - pos[j * 3 + 1],
                            pos[i * 3 + 2] - pos[j * 3 + 2]];
                let r = dot(diff, diff).max(1e-12).sqrt();
                if r >= spacing { continue; }
                any = true;
                let amount = 0.5 * (spacing - r) / r;
                for a in 0..3 {
                    push[i * 3 + a] += diff[a] * amount;
                    push[j * 3 + a] -= diff[a] * amount;
                }
            }
            if !any { break; }
            for i in 0..n * 3 { pos[i] += push[i]; }
        }
        liquid_clamp(pos, vel, n, origin, size, obstacles);
    }
}

/// Trilinear corners for one particle in face-grid index space.
/// Mirrors Liquid._trilinear_weights: corner order dx,dy,dz nested,
/// indices clipped into the grid.  Returns (flat index, weight) x8.
/// `shape` is (nz, ny, nx)-style for the face grid being addressed.
#[inline]
fn trilinear(coords: V3, shape: (usize, usize, usize))
    -> [(usize, f64); 8]
{
    let base = [coords[0].floor(), coords[1].floor(), coords[2].floor()];
    let frac = [coords[0] - base[0], coords[1] - base[1], coords[2] - base[2]];
    let dims = [shape.2, shape.1, shape.0]; // x, y, z extents
    let mut out = [(0usize, 0.0f64); 8];
    let mut corner = 0;
    for dx in 0..2i64 {
        for dy in 0..2i64 {
            for dz in 0..2i64 {
                let off = [dx, dy, dz];
                let mut idx = [0usize; 3];
                let mut wgt = 1.0;
                for a in 0..3 {
                    let v = base[a] as i64 + off[a];
                    idx[a] = v.clamp(0, dims[a] as i64 - 1) as usize;
                    wgt *= if off[a] == 1 { frac[a] } else { 1.0 - frac[a] };
                }
                out[corner] = ((idx[2] * shape.1 + idx[1]) * shape.2 + idx[0], wgt);
                corner += 1;
            }
        }
    }
    out
}

/// FLIP step (one substep; caller loops for emitters), mirroring
/// Liquid._step_flip: P2G transfer, gravity, MAC pressure projection
/// (Jacobi-preconditioned CG, solid=Neumann, air=Dirichlet p=0),
/// PIC/FLIP blend back to particles, advect, clamp.
/// `solid`: nz*ny*nx bytes.  Returns projected divergence RMS (1/s).
/// params: origin3, size3, cell3, gravity3, flip_ratio, dt.
#[no_mangle]
pub unsafe extern "C" fn ashen_flip_step(
    pos: *mut f64, vel: *mut f64, n: i64,
    solid: *const u8, nx: i64, ny: i64, nz: i64,
    obstacles: *const f64, n_obstacles: i64,
    params: *const f64,
) -> f64 {
    let n = n.max(0) as usize;
    let (nx, ny, nz) = (nx as usize, ny as usize, nz as usize);
    let pos = slice::from_raw_parts_mut(pos, n * 3);
    let vel = slice::from_raw_parts_mut(vel, n * 3);
    let solid = slice::from_raw_parts(solid, nx * ny * nz);
    let obstacles = if n_obstacles <= 0 { &[][..] } else {
        slice::from_raw_parts(obstacles, n_obstacles as usize * 6)
    };
    let p = slice::from_raw_parts(params, 14);
    let origin = [p[0], p[1], p[2]];
    let size = [p[3], p[4], p[5]];
    let cell = [p[6], p[7], p[8]];
    let gravity = [p[9], p[10], p[11]];
    let (alpha, dt) = (p[12], p[13]);

    // MAC face grid shapes (nz, ny, nx)-style per component
    let shapes = [(nz, ny, nx + 1), (nz, ny + 1, nx), (nz + 1, ny, nx)];
    let face_coords = |pos: &[f64], i: usize, axis: usize| -> V3 {
        let mut c = [(pos[i * 3] - origin[0]) / cell[0],
                     (pos[i * 3 + 1] - origin[1]) / cell[1],
                     (pos[i * 3 + 2] - origin[2]) / cell[2]];
        for a in 0..3 { if a != axis { c[a] -= 0.5; } }
        c
    };

    // -- particles to grid
    let mut grids: [Vec<f64>; 3] = [vec![], vec![], vec![]];
    for axis in 0..3 {
        let shape = shapes[axis];
        let total = shape.0 * shape.1 * shape.2;
        let mut wsum = vec![0.0f64; total];
        let mut vsum = vec![0.0f64; total];
        for i in 0..n {
            for (flat, wgt) in trilinear(face_coords(pos, i, axis), shape) {
                wsum[flat] += wgt;
                vsum[flat] += wgt * vel[i * 3 + axis];
            }
        }
        let mut grid = vec![0.0f64; total];
        for k in 0..total {
            if wsum[k] > 1e-12 { grid[k] = vsum[k] / wsum[k]; }
        }
        for g in grid.iter_mut() { *g += gravity[axis] * dt; }
        grids[axis] = grid;
    }
    let old = grids.clone();

    // -- fluid mask
    let ncells = nx * ny * nz;
    let mut fluid = vec![false; ncells];
    for i in 0..n {
        let mut c = [0usize; 3];
        let dims = [nx, ny, nz];
        for a in 0..3 {
            // Python: .astype(int) truncates toward zero, then clip
            let v = ((pos[i * 3 + a] - origin[a]) / cell[a]) as i64;
            c[a] = v.clamp(0, dims[a] as i64 - 1) as usize;
        }
        fluid[(c[2] * ny + c[1]) * nx + c[0]] = true;
    }
    for k in 0..ncells { if solid[k] != 0 { fluid[k] = false; } }

    // -- pressure projection
    let div_rms = flip_project(&mut grids, &fluid, solid, nx, ny, nz, cell);

    // -- grid to particles: PIC/FLIP blend, then advect
    for axis in 0..3 {
        let shape = shapes[axis];
        let delta: Vec<f64> = grids[axis].iter().zip(&old[axis])
            .map(|(a, b)| a - b).collect();
        for i in 0..n {
            let corners = trilinear(face_coords(pos, i, axis), shape);
            let (mut pic, mut d) = (0.0, 0.0);
            for (flat, wgt) in corners {
                pic += grids[axis][flat] * wgt;
                d += delta[flat] * wgt;
            }
            let flip = vel[i * 3 + axis] + gravity[axis] * dt + d;
            vel[i * 3 + axis] = (1.0 - alpha) * pic + alpha * flip;
        }
    }
    for i in 0..n * 3 { pos[i] += vel[i] * dt; }
    liquid_clamp(pos, vel, n, origin, size, obstacles);
    div_rms
}

fn flip_project(grids: &mut [Vec<f64>; 3], fluid: &[bool], solid: &[u8],
                nx: usize, ny: usize, nz: usize, cell: V3) -> f64 {
    let (hx, hy, hz) = (cell[0], cell[1], cell[2]);
    // face index helpers: u (nz,ny,nx+1), v (nz,ny+1,nx), w (nz+1,ny,nx)
    let ui = |i: usize, j: usize, k: usize| (k * ny + j) * (nx + 1) + i;
    let vi = |i: usize, j: usize, k: usize| (k * (ny + 1) + j) * nx + i;
    let wi = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    let ci = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;

    let zero_solid_faces = |g: &mut [Vec<f64>; 3]| {
        for k in 0..nz { for j in 0..ny {
            g[0][ui(0, j, k)] = 0.0;
            g[0][ui(nx, j, k)] = 0.0;
            for i in 1..nx {
                if solid[ci(i - 1, j, k)] != 0 || solid[ci(i, j, k)] != 0 {
                    g[0][ui(i, j, k)] = 0.0;
                }
            }
        }}
        for k in 0..nz { for i in 0..nx {
            g[1][vi(i, 0, k)] = 0.0;
            g[1][vi(i, ny, k)] = 0.0;
            for j in 1..ny {
                if solid[ci(i, j - 1, k)] != 0 || solid[ci(i, j, k)] != 0 {
                    g[1][vi(i, j, k)] = 0.0;
                }
            }
        }}
        for j in 0..ny { for i in 0..nx {
            g[2][wi(i, j, 0)] = 0.0;
            g[2][wi(i, j, nz)] = 0.0;
            for k in 1..nz {
                if solid[ci(i, j, k - 1)] != 0 || solid[ci(i, j, k)] != 0 {
                    g[2][wi(i, j, k)] = 0.0;
                }
            }
        }}
    };
    zero_solid_faces(grids);

    let divergence = |g: &[Vec<f64>; 3], i: usize, j: usize, k: usize| -> f64 {
        (g[0][ui(i + 1, j, k)] - g[0][ui(i, j, k)]) / hx
            + (g[1][vi(i, j + 1, k)] - g[1][vi(i, j, k)]) / hy
            + (g[2][wi(i, j, k + 1)] - g[2][wi(i, j, k)]) / hz
    };

    let ncells = nx * ny * nz;
    let mut rhs = vec![0.0f64; ncells];
    let mut coeff = vec![0.0f64; ncells];
    for k in 0..nz { for j in 0..ny { for i in 0..nx {
        let c = ci(i, j, k);
        if !fluid[c] { continue; }
        rhs[c] = -divergence(grids, i, j, k);
        // diagonal: fluid/air (i.e. non-solid) in-domain neighbours
        let mut co = 0.0;
        if i > 0 && solid[ci(i - 1, j, k)] == 0 { co += 1.0 / (hx * hx); }
        if i + 1 < nx && solid[ci(i + 1, j, k)] == 0 { co += 1.0 / (hx * hx); }
        if j > 0 && solid[ci(i, j - 1, k)] == 0 { co += 1.0 / (hy * hy); }
        if j + 1 < ny && solid[ci(i, j + 1, k)] == 0 { co += 1.0 / (hy * hy); }
        if k > 0 && solid[ci(i, j, k - 1)] == 0 { co += 1.0 / (hz * hz); }
        if k + 1 < nz && solid[ci(i, j, k + 1)] == 0 { co += 1.0 / (hz * hz); }
        coeff[c] = co;
    }}}

    let apply_a = |p: &[f64], out: &mut [f64]| {
        for k in 0..nz { for j in 0..ny { for i in 0..nx {
            let c = ci(i, j, k);
            if !fluid[c] { out[c] = 0.0; continue; }
            let mut v = coeff[c] * p[c];
            if i > 0 && fluid[ci(i - 1, j, k)] {
                v -= p[ci(i - 1, j, k)] / (hx * hx);
            }
            if i + 1 < nx && fluid[ci(i + 1, j, k)] {
                v -= p[ci(i + 1, j, k)] / (hx * hx);
            }
            if j > 0 && fluid[ci(i, j - 1, k)] {
                v -= p[ci(i, j - 1, k)] / (hy * hy);
            }
            if j + 1 < ny && fluid[ci(i, j + 1, k)] {
                v -= p[ci(i, j + 1, k)] / (hy * hy);
            }
            if k > 0 && fluid[ci(i, j, k - 1)] {
                v -= p[ci(i, j, k - 1)] / (hz * hz);
            }
            if k + 1 < nz && fluid[ci(i, j, k + 1)] {
                v -= p[ci(i, j, k + 1)] / (hz * hz);
            }
            out[c] = v;
        }}}
    };

    // Jacobi-preconditioned CG, fluid cells only (mirrors Python)
    let mut p = vec![0.0f64; ncells];
    let mut r = rhs.clone();
    let inv_diag: Vec<f64> = coeff.iter()
        .map(|&c| if c > 0.0 { 1.0 / c.max(1e-12) } else { 0.0 }).collect();
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(a, b)| a * b).collect();
    let mut direction = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let rhs2: f64 = rhs.iter().map(|a| a * a).sum();
    let tol = 1e-9 * rhs2.max(1.0);
    let mut ad = vec![0.0f64; ncells];
    for _ in 0..300 {
        if r.iter().map(|a| a * a).sum::<f64>() <= tol { break; }
        apply_a(&direction, &mut ad);
        let denom: f64 = direction.iter().zip(&ad).map(|(a, b)| a * b).sum();
        if denom <= 0.0 { break; }
        let alpha = rz / denom;
        for c in 0..ncells {
            p[c] += alpha * direction[c];
            r[c] -= alpha * ad[c];
        }
        for c in 0..ncells { z[c] = r[c] * inv_diag[c]; }
        let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz;
        for c in 0..ncells { direction[c] = z[c] + beta * direction[c]; }
        rz = rz_new;
    }

    // subtract pressure gradient (boundary faces use p_air = 0)
    for k in 0..nz { for j in 0..ny {
        grids[0][ui(0, j, k)] -= p[ci(0, j, k)] / hx;
        grids[0][ui(nx, j, k)] -= -p[ci(nx - 1, j, k)] / hx;
        for i in 1..nx {
            grids[0][ui(i, j, k)] -= (p[ci(i, j, k)] - p[ci(i - 1, j, k)]) / hx;
        }
    }}
    for k in 0..nz { for i in 0..nx {
        grids[1][vi(i, 0, k)] -= p[ci(i, 0, k)] / hy;
        grids[1][vi(i, ny, k)] -= -p[ci(i, ny - 1, k)] / hy;
        for j in 1..ny {
            grids[1][vi(i, j, k)] -= (p[ci(i, j, k)] - p[ci(i, j - 1, k)]) / hy;
        }
    }}
    for j in 0..ny { for i in 0..nx {
        grids[2][wi(i, j, 0)] -= p[ci(i, j, 0)] / hz;
        grids[2][wi(i, j, nz)] -= -p[ci(i, j, nz - 1)] / hz;
        for k in 1..nz {
            grids[2][wi(i, j, k)] -= (p[ci(i, j, k)] - p[ci(i, j, k - 1)]) / hz;
        }
    }}
    zero_solid_faces(grids);

    let (mut sum, mut count) = (0.0f64, 0usize);
    for k in 0..nz { for j in 0..ny { for i in 0..nx {
        if fluid[ci(i, j, k)] {
            let d = divergence(grids, i, j, k);
            sum += d * d;
            count += 1;
        }
    }}}
    if count > 0 { (sum / count as f64).sqrt() } else { 0.0 }
}

// =====================================================================
// IMAGE OPS (wave26: compositor gaussian blur + resize)
// Mirrors compositor.py `_blur`/`_blur_axis` (separable, edge-replicate,
// kernel weights computed by the caller so they are identical) and
// `resize`/`_sample_rows` (bilinear edge-clamped, nearest with Python
// round-half-even). Buffers are f64 HxWxC row-major; src != dst.
// =====================================================================

/// mode: 0 = horizontal then vertical, 1 = horizontal only,
/// 2 = vertical only. Returns 1 on success, 0 on invalid input.
#[no_mangle]
pub unsafe extern "C" fn ashen_image_blur(
    src: *const f64, dst: *mut f64, h: i64, w: i64, c: i64,
    kernel: *const f64, radius: i64, mode: i64,
) -> i64 {
    if src.is_null() || dst.is_null() || kernel.is_null()
        || h <= 0 || w <= 0 || c <= 0 || radius < 0 || !(0..=2).contains(&mode) {
        return 0;
    }
    let (h, w, c, r) = (h as usize, w as usize, c as usize, radius as isize);
    let n = h * w * c;
    let input = slice::from_raw_parts(src, n);
    let output = slice::from_raw_parts_mut(dst, n);
    let k = slice::from_raw_parts(kernel, (2 * radius + 1) as usize);
    // One separable pass: axis 1 = horizontal, 0 = vertical,
    // edge-replicate, kernel-order accumulation (as the numpy path).
    fn pass(input: &[f64], target: &mut [f64], h: usize, w: usize,
            c: usize, k: &[f64], r: isize, axis: usize) {
        for y in 0..h {
            for x in 0..w {
                let base = (y * w + x) * c;
                for ch in 0..c {
                    let mut acc = 0.0f64;
                    for (i, &weight) in k.iter().enumerate() {
                        let (sx, sy) = if axis == 1 {
                            ((x as isize + i as isize - r)
                                .clamp(0, w as isize - 1) as usize, y)
                        } else {
                            (x, (y as isize + i as isize - r)
                                .clamp(0, h as isize - 1) as usize)
                        };
                        acc += weight * input[(sy * w + sx) * c + ch];
                    }
                    target[base + ch] = acc;
                }
            }
        }
    }
    match mode {
        1 => pass(input, output, h, w, c, k, r, 1),
        2 => pass(input, output, h, w, c, k, r, 0),
        _ => {
            let mut scratch = vec![0.0f64; n];
            pass(input, &mut scratch, h, w, c, k, r, 1);
            pass(&scratch, output, h, w, c, k, r, 0);
        }
    }
    1
}

#[inline]
fn round_half_even(v: f64) -> i64 {
    // Python round(float): ties to even.
    let f = v.floor();
    let frac = v - f;
    let fi = f as i64;
    if frac < 0.5 { fi }
    else if frac > 0.5 { fi + 1 }
    else if fi % 2 == 0 { fi } else { fi + 1 }
}

/// method: 0 = bilinear, 1 = nearest. Returns 1 ok, 0 invalid.
#[no_mangle]
pub unsafe extern "C" fn ashen_image_resize(
    src: *const f64, dst: *mut f64, h: i64, w: i64, c: i64,
    out_h: i64, out_w: i64, method: i64,
) -> i64 {
    if src.is_null() || dst.is_null() || h <= 0 || w <= 0 || c <= 0
        || out_h <= 0 || out_w <= 0 || !(0..=1).contains(&method) {
        return 0;
    }
    let (h, w, c) = (h as usize, w as usize, c as usize);
    let (oh, ow) = (out_h as usize, out_w as usize);
    let input = slice::from_raw_parts(src, h * w * c);
    let output = slice::from_raw_parts_mut(dst, oh * ow * c);
    for y in 0..oh {
        let sy = (y as f64 + 0.5) * h as f64 / oh as f64 - 0.5;
        for x in 0..ow {
            let sx = (x as f64 + 0.5) * w as f64 / ow as f64 - 0.5;
            let base = (y * ow + x) * c;
            if method == 1 {
                let iy = round_half_even(sy).clamp(0, h as i64 - 1) as usize;
                let ix = round_half_even(sx).clamp(0, w as i64 - 1) as usize;
                let sbase = (iy * w + ix) * c;
                output[base..base + c].copy_from_slice(&input[sbase..sbase + c]);
            } else {
                let cx = clamp(sx, 0.0, w as f64 - 1.0);
                let cy = clamp(sy, 0.0, h as f64 - 1.0);
                let x0 = cx as usize;
                let y0 = cy as usize;
                let x1 = (x0 + 1).min(w - 1);
                let y1 = (y0 + 1).min(h - 1);
                let fx = cx - x0 as f64;
                let fy = cy - y0 as f64;
                for ch in 0..c {
                    output[base + ch] =
                        input[(y0 * w + x0) * c + ch] * (1.0 - fx) * (1.0 - fy)
                        + input[(y0 * w + x1) * c + ch] * fx * (1.0 - fy)
                        + input[(y1 * w + x0) * c + ch] * (1.0 - fx) * fy
                        + input[(y1 * w + x1) * c + ch] * fx * fy;
                }
            }
        }
    }
    1
}

#[cfg(test)]
mod image_tests {
    use super::*;

    #[test]
    fn blur_solid_stays_solid_and_spreads() {
        let src = vec![2.0f64; 5 * 5 * 3];
        let mut dst = vec![0.0f64; 5 * 5 * 3];
        let k = [0.25, 0.5, 0.25];
        let ok = unsafe {
            ashen_image_blur(src.as_ptr(), dst.as_mut_ptr(), 5, 5, 3,
                             k.as_ptr(), 1, 0)
        };
        assert_eq!(ok, 1);
        assert!(dst.iter().all(|v| (v - 2.0).abs() < 1e-12));
        // Impulse spreads to neighbours, centre keeps k0^2 of it.
        let mut imp = vec![0.0f64; 5 * 5];
        imp[2 * 5 + 2] = 1.0;
        let mut out = vec![0.0f64; 5 * 5];
        unsafe {
            ashen_image_blur(imp.as_ptr(), out.as_mut_ptr(), 5, 5, 1,
                             k.as_ptr(), 1, 0);
        }
        assert!((out[2 * 5 + 2] - 0.25).abs() < 1e-12);
        assert!((out[2 * 5 + 3] - 0.125).abs() < 1e-12);
        assert!((out.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn resize_bilinear_and_nearest_half_even() {
        // 2x2 grey ramp -> 1x1 bilinear is the mean; nearest 4->2 picks
        // sy = 0.5 -> round-half-even 0, sy = 2.5 -> 2 (not 1/3).
        let src = [0.0, 1.0, 2.0, 3.0];
        let mut one = [0.0f64; 1];
        unsafe {
            ashen_image_resize(src.as_ptr(), one.as_mut_ptr(), 2, 2, 1,
                               1, 1, 0);
        }
        assert!((one[0] - 1.5).abs() < 1e-12);
        let col: Vec<f64> = (0..4).map(|i| i as f64).collect();
        let mut two = [0.0f64; 2];
        unsafe {
            ashen_image_resize(col.as_ptr(), two.as_mut_ptr(), 4, 1, 1,
                               2, 1, 1);
        }
        assert_eq!(two, [0.0, 2.0]);
        assert_eq!(round_half_even(-0.5), 0);
        assert_eq!(round_half_even(-1.5), -2);
        assert_eq!(round_half_even(2.5), 2);
    }

    #[test]
    fn image_invalid_inputs_rejected() {
        let src = [1.0f64; 4];
        let mut dst = [0.0f64; 4];
        let k = [1.0f64];
        unsafe {
            assert_eq!(ashen_image_blur(src.as_ptr(), dst.as_mut_ptr(),
                                        0, 2, 1, k.as_ptr(), 0, 0), 0);
            assert_eq!(ashen_image_resize(src.as_ptr(), dst.as_mut_ptr(),
                                          2, 2, 1, 0, 2, 0), 0);
            assert_eq!(ashen_image_resize(src.as_ptr(), dst.as_mut_ptr(),
                                          2, 2, 1, 2, 2, 7), 0);
        }
    }
}
