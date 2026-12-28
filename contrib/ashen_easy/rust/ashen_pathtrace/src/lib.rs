//! ashen_pathtrace -- Rust hot path for `contrib/ashen_easy/pathtrace.py`.
//!
//! Std-only, no external crates. Exposed to Python through a small C ABI
//! (ctypes), so building needs nothing but `cargo build --release` --
//! no PyO3, no maturin, no network.
//!
//! What lives here (the hot path):
//!   * BVH build (16-bin SAH over all centroid axes, leaf <= 8 unless
//!     SAH says a leaf up to 16 is cheaper; median fallback when the
//!     centroids are degenerate) and iterative slab-test traversal
//!     with best-t pruning, near child first. Any-hit occlusion
//!     traversal exits on the first blocker. Batched intersect and
//!     primary-ray AOV (albedo/normal/depth, for the denoiser hook)
//!     exports avoid per-ray ctypes overhead.
//!   * Ray/sphere, ray/triangle (Moeller-Trumbore, double/single-sided)
//!     and ray/plane intersection, closest-hit and any-hit (occlusion).
//!     Arithmetic mirrors the Python formulas op-for-op in f64, so hit
//!     distances agree with the Python reference to the last bit in
//!     practice (tests assert < 1e-9).
//!   * The full Monte Carlo render loop (cosine diffuse + roughness-
//!     jittered specular, Schlick Fresnel, GGX direct sun with shadow
//!     rays, emissive, sky gradient, principled lobes: subsurface,
//!     clearcoat, sheen, anisotropy, specular tint, thin film),
//!     row-parallel over std threads, deterministic per seed.
//!     Textured materials and HDRI environments stay on the Python
//!     path (pathtrace.py decides); everything else renders here.
//!
//! Flat f64 input layouts (kept in sync with pathtrace.py):
//!   prim  stride 32: [kind(0 sphere|1 tri), mat, double_sided,
//!     has_normals, v0/center xyz, radius|e1x, e1y, e1z, e2 xyz,
//!     geo_normal xyz, n0 xyz, n1 xyz, n2 xyz, pad x7]
//!   plane stride 16: [point xyz, normal xyz, mat, has_checker,
//!     checker_rgb, checker_scale, pad x4]
//!   mat   stride 32: [albedo rgb, roughness, metallic, emission rgb,
//!     subsurface, subsurface_color rgb, subsurface_radius rgb, coat,
//!     coat_roughness, sheen, sheen_color rgb, sheen_roughness,
//!     anisotropy, specular_tint, thin_film, thin_film_nm, transmission,
//!     ior, absorption rgb, pad]

use std::os::raw::c_int;

pub const PRIM_STRIDE: usize = 32;
pub const PLANE_STRIDE: usize = 16;
pub const MAT_STRIDE: usize = 32;
const EPS: f64 = 1e-4;
const LEAF_SIZE: usize = 8;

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
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn norm(a: V3) -> V3 {
    let n = dot(a, a).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

#[derive(Clone, Copy)]
struct Prim {
    kind: u8, // 0 sphere, 1 triangle
    mat: usize,
    double_sided: bool,
    has_normals: bool,
    v0: V3,      // sphere centre / triangle v0
    radius: f64, // sphere only
    e1: V3,
    e2: V3,
    geo_normal: V3,
    normals: [V3; 3],
    centroid: V3,
    lo: V3,
    hi: V3,
}

#[derive(Clone, Copy)]
struct Plane {
    point: V3,
    normal: V3,
    mat: usize,
    checker: Option<(V3, f64)>,
}

#[derive(Clone, Copy)]
struct Material {
    albedo: V3,
    roughness: f64,
    metallic: f64,
    emission: V3,
    subsurface: f64,
    subsurface_color: V3,
    subsurface_radius: V3,
    coat: f64,
    coat_roughness: f64,
    sheen: f64,
    sheen_color: V3,
    sheen_roughness: f64,
    anisotropy: f64,
    specular_tint: f64,
    thin_film: f64,
    thin_film_nm: f64,
    transmission: f64,
    ior: f64,
    absorption: V3,
}

#[derive(Clone, Copy)]
struct Node {
    lo: V3,
    hi: V3,
    left: i32,
    right: i32,
    start: usize,
    count: usize, // >0 = leaf
}

pub struct Scene {
    prims: Vec<Prim>,
    planes: Vec<Plane>,
    mats: Vec<Material>,
    nodes: Vec<Node>,
    order: Vec<usize>,
    use_bvh: bool,
    lights: Vec<usize>, // prim indices of emissive spheres (MIS area lights)
    light_powers: Vec<f64>,
    light_power_total: f64,
    bvh_leaves: usize,
    bvh_max_depth: usize,
}

impl Scene {
    fn build_bvh(&mut self) {
        self.order = (0..self.prims.len()).collect();
        self.nodes = Vec::new();
        self.bvh_leaves = 0;
        self.bvh_max_depth = 0;
        if !self.prims.is_empty() && self.use_bvh {
            self.build_node(0, self.prims.len(), 0);
        }
    }

    fn build_node(&mut self, start: usize, end: usize, depth: usize) -> usize {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut clo = [f64::INFINITY; 3];
        let mut chi = [f64::NEG_INFINITY; 3];
        for &i in &self.order[start..end] {
            let p = &self.prims[i];
            for a in 0..3 {
                lo[a] = lo[a].min(p.lo[a]);
                hi[a] = hi[a].max(p.hi[a]);
                clo[a] = clo[a].min(p.centroid[a]);
                chi[a] = chi[a].max(p.centroid[a]);
            }
        }
        let idx = self.nodes.len();
        self.nodes.push(Node { lo, hi, left: -1, right: -1, start, count: 0 });
        let count = end - start;
        self.bvh_max_depth = self.bvh_max_depth.max(depth);
        // Binned SAH (16 bins/axis). Split cost = SA(L)*nL + SA(R)*nR
        // vs leaf cost SA(node)*count (unit traversal/intersect costs;
        // the ratio is what matters). Leaves are capped at 16 prims so
        // a pathological SAH leaf cannot wreck worst-case traversal.
        const BINS: usize = 16;
        const MAX_LEAF: usize = 16;
        fn surf_area(lo: V3, hi: V3) -> f64 {
            let d = [ (hi[0]-lo[0]).max(0.0), (hi[1]-lo[1]).max(0.0),
                      (hi[2]-lo[2]).max(0.0) ];
            2.0 * (d[0]*d[1] + d[1]*d[2] + d[2]*d[0])
        }
        let mut best: Option<(f64, usize, usize)> = None; // cost, axis, bin split
        if count > LEAF_SIZE {
            for axis in 0..3 {
                let extent = chi[axis] - clo[axis];
                if extent <= 0.0 { continue; }
                let scale = BINS as f64 / extent;
                let mut bin_count = [0usize; BINS];
                let mut bin_lo = [[f64::INFINITY; 3]; BINS];
                let mut bin_hi = [[f64::NEG_INFINITY; 3]; BINS];
                for &i in &self.order[start..end] {
                    let p = &self.prims[i];
                    let b = (((p.centroid[axis] - clo[axis]) * scale) as usize)
                        .min(BINS - 1);
                    bin_count[b] += 1;
                    for a in 0..3 {
                        bin_lo[b][a] = bin_lo[b][a].min(p.lo[a]);
                        bin_hi[b][a] = bin_hi[b][a].max(p.hi[a]);
                    }
                }
                // Sweep splits between bins, accumulating bounds.
                for split in 1..BINS {
                    let (mut nl, mut nr) = (0usize, 0usize);
                    let (mut llo, mut lhi) = ([f64::INFINITY;3], [f64::NEG_INFINITY;3]);
                    let (mut rlo, mut rhi) = ([f64::INFINITY;3], [f64::NEG_INFINITY;3]);
                    for b in 0..split {
                        nl += bin_count[b];
                        for a in 0..3 {
                            llo[a]=llo[a].min(bin_lo[b][a]);
                            lhi[a]=lhi[a].max(bin_hi[b][a]);
                        }
                    }
                    for b in split..BINS {
                        nr += bin_count[b];
                        for a in 0..3 {
                            rlo[a]=rlo[a].min(bin_lo[b][a]);
                            rhi[a]=rhi[a].max(bin_hi[b][a]);
                        }
                    }
                    if nl == 0 || nr == 0 { continue; }
                    let cost = surf_area(llo, lhi) * nl as f64
                        + surf_area(rlo, rhi) * nr as f64;
                    if best.map_or(true, |(c, _, _)| cost < c) {
                        best = Some((cost, axis, split));
                    }
                }
            }
        }
        let leaf_cost = surf_area(lo, hi) * count as f64;
        let split_at = match best {
            Some((cost, axis, split))
                if count > MAX_LEAF || cost < leaf_cost =>
            {
                let extent = chi[axis] - clo[axis];
                let threshold = clo[axis] + extent * split as f64 / BINS as f64;
                // Stable partition: centroid < threshold goes left.
                let prims = &self.prims;
                let mut mid = start;
                for i in start..end {
                    if prims[self.order[i]].centroid[axis] < threshold {
                        self.order.swap(i, mid);
                        mid += 1;
                    }
                }
                if mid == start || mid == end { None } else { Some(mid) }
            }
            _ => None,
        };
        let mid = match split_at {
            Some(m) => m,
            None if count > MAX_LEAF => {
                // Degenerate centroids (all identical): median split so
                // traversal depth stays logarithmic.
                start + count / 2
            }
            None => {
                self.nodes[idx].count = count;
                self.bvh_leaves += 1;
                return idx;
            }
        };
        let left = self.build_node(start, mid, depth + 1) as i32;
        let right = self.build_node(mid, end, depth + 1) as i32;
        self.nodes[idx].left = left;
        self.nodes[idx].right = right;
        idx
    }

    /// Closest hit. Returns (t, code, bary) where code >= 0 is a
    /// primitive index and code < 0 encodes plane index as -1 - idx.
    fn intersect(&self, o: V3, d: V3, t_min: f64, t_max: f64) -> Option<(f64, i64, V3)> {
        let mut best_t = t_max;
        let mut best: Option<(i64, V3)> = None;
        if self.use_bvh && !self.nodes.is_empty() {
            self.traverse(o, d, t_min, &mut best_t, &mut best);
        } else {
            for i in 0..self.prims.len() {
                self.test_prim(i, o, d, t_min, &mut best_t, &mut best);
            }
        }
        for (pi, plane) in self.planes.iter().enumerate() {
            let denom = dot(d, plane.normal);
            if denom > -1e-12 && denom < 1e-12 {
                continue;
            }
            let t = dot(sub(plane.point, o), plane.normal) / denom;
            if t >= t_min && t <= best_t {
                best_t = t;
                best = Some((-1 - pi as i64, [0.0; 3]));
            }
        }
        best.map(|(code, bary)| (best_t, code, bary))
    }

    /// Slab test: entry t of the node box clipped to [t_min, t_max],
    /// or None on miss.
    #[inline]
    fn slab_entry(&self, node: &Node, o: V3, inv: V3,
                  t_min: f64, t_max: f64) -> Option<f64> {
        let mut t0 = t_min;
        let mut t1 = t_max;
        for a in 0..3 {
            let mut ta = (node.lo[a] - o[a]) * inv[a];
            let mut tb = (node.hi[a] - o[a]) * inv[a];
            if ta > tb { std::mem::swap(&mut ta, &mut tb); }
            if ta > t0 { t0 = ta; }
            if tb < t1 { t1 = tb; }
            if t0 > t1 { return None; }
        }
        Some(t0)
    }

    fn traverse(&self, o: V3, d: V3, t_min: f64, best_t: &mut f64,
                best: &mut Option<(i64, V3)>) {
        let inv = [
            if d[0] != 0.0 { 1.0 / d[0] } else { f64::INFINITY },
            if d[1] != 0.0 { 1.0 / d[1] } else { f64::INFINITY },
            if d[2] != 0.0 { 1.0 / d[2] } else { f64::INFINITY },
        ];
        // Stack of (node, entry t); near child pushed last so it pops
        // first and tightens best_t before the far child is visited.
        let mut stack = [(0usize, 0.0f64); 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (node_idx, entry) = stack[sp];
            if entry > *best_t { continue; }
            let node = &self.nodes[node_idx];
            if node.count > 0 {
                for k in 0..node.count {
                    let i = self.order[node.start + k];
                    self.test_prim(i, o, d, t_min, best_t, best);
                }
            } else if sp + 2 <= stack.len() {
                let (l, r) = (node.left as usize, node.right as usize);
                let el = self.slab_entry(&self.nodes[l], o, inv, t_min, *best_t);
                let er = self.slab_entry(&self.nodes[r], o, inv, t_min, *best_t);
                match (el, er) {
                    (Some(a), Some(b)) => {
                        let (near, far) = if a <= b { ((l, a), (r, b)) }
                                          else { ((r, b), (l, a)) };
                        stack[sp] = far;
                        stack[sp + 1] = near;
                        sp += 2;
                    }
                    (Some(a), None) => { stack[sp] = (l, a); sp += 1; }
                    (None, Some(b)) => { stack[sp] = (r, b); sp += 1; }
                    (None, None) => {}
                }
            }
        }
    }

    #[inline]
    fn test_prim(&self, i: usize, o: V3, d: V3, t_min: f64,
                 best_t: &mut f64, best: &mut Option<(i64, V3)>) {
        let p = &self.prims[i];
        if p.kind == 0 {
            // Sphere, same quadratic as Python _intersect.
            let oc = sub(o, p.v0);
            let half_b = dot(oc, d);
            let c = dot(oc, oc) - p.radius * p.radius;
            let disc = half_b * half_b - c;
            if disc < 0.0 {
                return;
            }
            let root = disc.sqrt();
            let mut t = -half_b - root;
            if t < t_min || t > *best_t {
                t = -half_b + root;
                if t < t_min || t > *best_t {
                    return;
                }
            }
            *best_t = t;
            *best = Some((i as i64, [0.0; 3]));
        } else {
            // Triangle, Moeller-Trumbore, same ops as Python.
            let (e1, e2) = (p.e1, p.e2);
            let pv = cross(d, e2);
            let det = dot(e1, pv);
            if p.double_sided {
                if det > -1e-12 && det < 1e-12 {
                    return;
                }
            } else if det < 1e-12 {
                return;
            }
            let inv_det = 1.0 / det;
            let tv = sub(o, p.v0);
            let u = dot(tv, pv) * inv_det;
            if u < 0.0 || u > 1.0 {
                return;
            }
            let qv = cross(tv, e1);
            let v = dot(d, qv) * inv_det;
            if v < 0.0 || u + v > 1.0 {
                return;
            }
            let t = dot(e2, qv) * inv_det;
            if t < t_min || t > *best_t {
                return;
            }
            *best_t = t;
            *best = Some((i as i64, [1.0 - u - v, u, v]));
        }
    }

    /// RGB light fraction along the ray: glass attenuates/tints,
    /// opaque blocks, medium Beer-attenuates. Port of Python
    /// Scene._shadow_transmittance.
    fn shadow_transmittance(&self, p: &RenderParams, origin: V3, d: V3,
                            max_t: f64) -> V3 {
        let mut trans = [1.0f64; 3];
        let mut pos = origin;
        let mut remaining = max_t;
        for _ in 0..8 {
            let hit = self.intersect(pos, d, EPS, remaining);
            let (t, code, bary) = match hit {
                None => break,
                Some(h) => h,
            };
            let point = add(pos, mul(d, t));
            let (_, albedo, mat) = self.shade_hit(code, bary, point, d).0;
            if mat.transmission <= 0.0 || !p.caustics {
                return [0.0; 3];
            }
            for c in 0..3 {
                trans[c] *= mat.transmission * (0.35 + 0.65 * albedo[c]);
            }
            if trans[0].max(trans[1]).max(trans[2]) < 1e-4 {
                return [0.0; 3];
            }
            pos = add(point, mul(d, 1e-3));
            remaining -= t + 1e-3;
            if remaining <= 0.0 {
                break;
            }
        }
        if p.medium_density > 0.0 {
            let cap = if max_t.is_finite() { max_t } else { p.medium_sky_distance };
            let (t0, t1) = p.medium_segment(origin, d, cap);
            if t1 > t0 {
                let att = (-p.medium_density * (t1 - t0)).exp();
                for c in 0..3 {
                    trans[c] *= att;
                }
            }
        }
        trans
    }

    /// Solid-angle pdf of sampling emissive prim `code` from `from`
    /// by uniform cone sampling (the NEE technique): the cone that
    /// exactly subtends the sphere, pdf = choice / (2*pi*(1-cos_max)).
    /// Inside the sphere the cone is undefined; NEE falls back to
    /// uniform-area there, and so does this pdf. Port of Python
    /// Scene._light_pdf -- keep the two in sync.
    fn light_pdf(&self, from: V3, code: i64, point: V3) -> f64 {
        if code < 0 || self.light_power_total <= 0.0 {
            return 0.0;
        }
        let Some(li) = self.lights.iter().position(|&i| i == code as usize)
        else {
            return 0.0;
        };
        let prim = &self.prims[code as usize];
        let choice = self.light_powers[li] / self.light_power_total;
        let to_center = sub(prim.v0, from);
        let dist2 = dot(to_center, to_center);
        let r2 = prim.radius * prim.radius;
        if dist2 > r2 {
            let cos_max = (1.0 - r2 / dist2).max(0.0).sqrt();
            return choice / (2.0 * std::f64::consts::PI * (1.0 - cos_max));
        }
        let to_point = sub(point, from);
        let pdist2 = dot(to_point, to_point);
        if pdist2 <= 0.0 {
            return 0.0;
        }
        let outward = mul(sub(point, prim.v0), 1.0 / prim.radius);
        let cos_light = dot(outward, mul(to_point, -1.0 / pdist2.sqrt()));
        if cos_light <= 0.0 {
            return 0.0;
        }
        choice * pdist2
            / (4.0 * std::f64::consts::PI * r2 * cos_light)
    }

    fn occluded(&self, o: V3, d: V3, max_t: f64) -> bool {
        // True any-hit: first blocker wins, no closest-hit search.
        if self.use_bvh && !self.nodes.is_empty() {
            let inv = [
                if d[0] != 0.0 { 1.0 / d[0] } else { f64::INFINITY },
                if d[1] != 0.0 { 1.0 / d[1] } else { f64::INFINITY },
                if d[2] != 0.0 { 1.0 / d[2] } else { f64::INFINITY },
            ];
            let mut stack = [0usize; 64];
            let mut sp = 1usize;
            while sp > 0 {
                sp -= 1;
                let node = &self.nodes[stack[sp]];
                if self.slab_entry(node, o, inv, EPS, max_t).is_none() {
                    continue;
                }
                if node.count > 0 {
                    for k in 0..node.count {
                        let i = self.order[node.start + k];
                        let mut t = max_t;
                        let mut hit = None;
                        self.test_prim(i, o, d, EPS, &mut t, &mut hit);
                        if hit.is_some() {
                            return true;
                        }
                    }
                } else if sp + 2 <= stack.len() {
                    stack[sp] = node.left as usize;
                    stack[sp + 1] = node.right as usize;
                    sp += 2;
                }
            }
        } else {
            for i in 0..self.prims.len() {
                let mut t = max_t;
                let mut hit = None;
                self.test_prim(i, o, d, EPS, &mut t, &mut hit);
                if hit.is_some() {
                    return true;
                }
            }
        }
        for plane in &self.planes {
            let denom = dot(d, plane.normal);
            if denom > -1e-12 && denom < 1e-12 {
                continue;
            }
            let t = dot(sub(plane.point, o), plane.normal) / denom;
            if t >= EPS && t <= max_t {
                return true;
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// RNG: MT19937 with CPython's seeding (init_by_array over the little-
// endian u32 chunks of abs(seed)) and CPython's random() construction,
// so a given seed produces the SAME stream as Python's random.Random.
// Combined with the same consumption order in trace(), renders match
// the Python backend to float-rounding (~ulps), not just statistically.
// ---------------------------------------------------------------------------
struct Rng {
    mt: [u32; 624],
    index: usize,
}

impl Rng {
    fn new(seed: i64) -> Self {
        let mut rng = Rng { mt: [0; 624], index: 624 };
        // init_genrand(19650218)
        rng.mt[0] = 19650218;
        for i in 1..624 {
            rng.mt[i] = 1812433253u32
                .wrapping_mul(rng.mt[i - 1] ^ (rng.mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        // init_by_array(key): key = u32 chunks of abs(seed), >= 1 chunk.
        let abs = seed.unsigned_abs();
        let mut key = [abs as u32, (abs >> 32) as u32];
        let key_len = if key[1] != 0 { 2 } else { 1 };
        let key = &mut key[..key_len];
        let (mut i, mut j) = (1usize, 0usize);
        let mut k = 624usize.max(key_len);
        while k > 0 {
            rng.mt[i] = (rng.mt[i]
                ^ ((rng.mt[i - 1] ^ (rng.mt[i - 1] >> 30)).wrapping_mul(1664525)))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                rng.mt[0] = rng.mt[623];
                i = 1;
            }
            if j >= key_len {
                j = 0;
            }
            k -= 1;
        }
        let mut k = 623usize;
        while k > 0 {
            rng.mt[i] = (rng.mt[i]
                ^ ((rng.mt[i - 1] ^ (rng.mt[i - 1] >> 30)).wrapping_mul(1566083941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                rng.mt[0] = rng.mt[623];
                i = 1;
            }
            k -= 1;
        }
        rng.mt[0] = 0x8000_0000;
        rng
    }

    fn genrand_int32(&mut self) -> u32 {
        if self.index >= 624 {
            for i in 0..624 {
                let y = (self.mt[i] & 0x8000_0000)
                    | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                let mut x = self.mt[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    x ^= 0x9908_b0df;
                }
                self.mt[i] = x;
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// CPython random(): 53-bit float in [0, 1).
    #[inline]
    fn f64(&mut self) -> f64 {
        let a = (self.genrand_int32() >> 5) as f64;
        let b = (self.genrand_int32() >> 6) as f64;
        (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)
    }
}

// ---------------------------------------------------------------------------
// Shading (port of pathtrace.py _trace, minus HDRI/textures: Python keeps
// those scenes on the reference path).
// ---------------------------------------------------------------------------
#[inline]
fn fresnel(cos_theta: f64, f0: f64) -> f64 {
    let m = 1.0 - cos_theta.clamp(0.0, 1.0);
    let m5 = m * m * m * m * m;
    f0 + (1.0 - f0) * m5
}

#[inline]
fn ggx(cos_half: f64, roughness: f64) -> f64 {
    let alpha = roughness.max(0.02).powi(2);
    let a2 = alpha * alpha;
    let denom = cos_half * cos_half * (a2 - 1.0) + 1.0;
    a2 / (std::f64::consts::PI * denom * denom)
}

#[inline]
fn mis_weight(pdf_a: f64, pdf_b: f64) -> f64 {
    let (a2, b2) = (pdf_a * pdf_a, pdf_b * pdf_b);
    let total = a2 + b2;
    if total > 0.0 { a2 / total } else { 0.0 }
}

#[inline]
fn hg_phase(cos_theta: f64, g: f64) -> f64 {
    let denom = 1.0 + g * g - 2.0 * g * cos_theta;
    (1.0 - g * g) / (4.0 * std::f64::consts::PI * denom.powf(1.5))
}

fn sample_hg(rng: &mut Rng, direction: V3, g: f64) -> V3 {
    let cos_theta = if g.abs() < 1e-3 {
        1.0 - 2.0 * rng.f64()
    } else {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * rng.f64());
        (1.0 + g * g - s * s) / (2.0 * g)
    }.clamp(-1.0, 1.0);
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = std::f64::consts::TAU * rng.f64();
    let helper = if direction[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let tangent = norm(cross(helper, direction));
    let bitangent = cross(direction, tangent);
    norm(add(
        add(mul(tangent, sin_theta * phi.cos()),
            mul(bitangent, sin_theta * phi.sin())),
        mul(direction, cos_theta),
    ))
}

fn random_unit_vector(rng: &mut Rng) -> V3 {
    let z = 1.0 - 2.0 * rng.f64();
    let phi = std::f64::consts::TAU * rng.f64();
    let r = (1.0 - z * z).max(0.0).sqrt();
    [r * phi.cos(), r * phi.sin(), z]
}

#[inline]
fn fresnel_dielectric(cos_theta_i: f64, n1: f64, n2: f64) -> f64 {
    let cos_i = cos_theta_i.clamp(0.0, 1.0);
    let sin2_t = (n1 / n2).powi(2) * (1.0 - cos_i * cos_i);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let r_s = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    let r_p = (n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i);
    0.5 * (r_s * r_s + r_p * r_p)
}

#[inline]
fn reflect_direction(d: V3, n: V3) -> V3 {
    sub(d, mul(n, 2.0 * dot(d, n)))
}

fn refract_direction(d: V3, n: V3, eta: f64) -> Option<V3> {
    let cos_i = -dot(d, n);
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if sin2_t >= 1.0 {
        return None;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    Some(norm(add(mul(d, eta), mul(n, eta * cos_i - cos_t))))
}

fn random_cosine_hemisphere(rng: &mut Rng, normal: V3) -> V3 {
    let (r1, r2) = (rng.f64(), rng.f64());
    let phi = std::f64::consts::TAU * r1;
    let r = r2.sqrt();
    let (x, y) = (r * phi.cos(), r * phi.sin());
    let z = (1.0 - r2).max(0.0).sqrt();
    let helper = if normal[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let tangent = norm(cross(helper, normal));
    let bitangent = cross(normal, tangent);
    norm(add(add(mul(tangent, x), mul(bitangent, y)), mul(normal, z)))
}

fn random_in_sphere(rng: &mut Rng) -> V3 {
    loop {
        let p = [
            -1.0 + 2.0 * rng.f64(),
            -1.0 + 2.0 * rng.f64(),
            -1.0 + 2.0 * rng.f64(),
        ];
        if dot(p, p) < 1.0 {
            return p;
        }
    }
}

struct RenderParams {
    eye: V3,
    forward: V3,
    right: V3,
    true_up: V3,
    tan_half: f64,
    aspect: f64,
    width: usize,
    height: usize,
    spp: usize,
    max_depth: usize,
    seed: i64,
    sun_dir: V3,
    sun_colour: V3,
    sun_power: f64,
    sky_horizon: V3,
    sky_zenith: V3,
    sun_angle_deg: f64,
    mis: bool,
    caustics: bool,
    adaptive: bool,
    adaptive_threshold: f64,
    adaptive_min_spp: usize,
    medium_density: f64,
    medium_albedo: V3,
    medium_anisotropy: f64,
    medium_box: Option<(V3, V3)>,
    medium_emission: V3,
    medium_sky_distance: f64,
    clamp: f64, // per-sample firefly clamp, 0 = off
}

impl RenderParams {
    /// (t_enter, t_exit) inside the medium, clipped to [0, t_max].
    /// Port of Python Medium.segment.
    fn medium_segment(&self, origin: V3, direction: V3, t_max: f64) -> (f64, f64) {
        let (mut t0, mut t1) = (0.0f64, t_max);
        if let Some((lo, hi)) = self.medium_box {
            for a in 0..3 {
                let d = direction[a];
                if d.abs() < 1e-12 {
                    if origin[a] < lo[a] || origin[a] > hi[a] {
                        return (0.0, 0.0);
                    }
                    continue;
                }
                let mut ta = (lo[a] - origin[a]) / d;
                let mut tb = (hi[a] - origin[a]) / d;
                if ta > tb {
                    std::mem::swap(&mut ta, &mut tb);
                }
                t0 = t0.max(ta);
                t1 = t1.min(tb);
                if t1 <= t0 {
                    return (0.0, 0.0);
                }
            }
        }
        (t0, t1)
    }
}

impl Scene {
    fn sky(&self, p: &RenderParams, d: V3, include_sun_disc: bool) -> V3 {
        let k = (0.5 + 0.5 * d[2]).clamp(0.0, 1.0).powf(0.7);
        let mut colour = [
            p.sky_horizon[0] + (p.sky_zenith[0] - p.sky_horizon[0]) * k,
            p.sky_horizon[1] + (p.sky_zenith[1] - p.sky_horizon[1]) * k,
            p.sky_horizon[2] + (p.sky_zenith[2] - p.sky_horizon[2]) * k,
        ];
        if include_sun_disc && p.sun_power > 0.0 && p.sun_angle_deg > 0.0 {
            let cos_angle = p.sun_angle_deg.to_radians().cos();
            let cos_edge = (p.sun_angle_deg * 0.8).to_radians().cos();
            let dd = dot(d, p.sun_dir);
            if dd > cos_angle {
                let s = ((dd - cos_angle) / (cos_edge - cos_angle).max(1e-9)).min(1.0);
                let disc = s * s * (3.0 - 2.0 * s);
                let solid_angle = 2.0 * std::f64::consts::PI * (1.0 - cos_angle);
                let radiance = p.sun_power / solid_angle * disc;
                for c in 0..3 {
                    colour[c] += p.sun_colour[c] * radiance;
                }
            }
        }
        colour
    }

    /// Resolve (normal, albedo, material) for a hit -- the no-texture
    /// branch of Python's Hit construction.
    fn shade_hit(&self, code: i64, bary: V3, point: V3, d: V3) -> ((V3, V3, Material), bool) {
        if code >= 0 {
            let prim = &self.prims[code as usize];
            let mat = self.mats[prim.mat];
            if prim.kind == 0 {
                let outward = mul(sub(point, prim.v0), 1.0 / prim.radius);
                let front = dot(d, outward) < 0.0;
                let n = if front { outward } else { mul(outward, -1.0) };
                ((n, mat.albedo, mat), front)
            } else {
                let front = dot(d, prim.geo_normal) < 0.0;
                let mut n = if prim.has_normals {
                    let interp = add(
                        add(mul(prim.normals[0], bary[0]), mul(prim.normals[1], bary[1])),
                        mul(prim.normals[2], bary[2]),
                    );
                    if dot(interp, interp) > 1e-12 { norm(interp) } else { prim.geo_normal }
                } else {
                    prim.geo_normal
                };
                if !front {
                    n = mul(n, -1.0);
                }
                ((n, mat.albedo, mat), front)
            }
        } else {
            let plane = &self.planes[(-1 - code) as usize];
            let mat = self.mats[plane.mat];
            let front = dot(d, plane.normal) < 0.0;
            let n = if front { plane.normal } else { mul(plane.normal, -1.0) };
            let albedo = match plane.checker {
                None => mat.albedo,
                Some((colour2, scale)) => {
                    let cell = (point[0] / scale).floor() + (point[1] / scale).floor();
                    if (cell as i64) % 2 == 0 { mat.albedo } else { colour2 }
                }
            };
            ((n, albedo, mat), front)
        }
    }

    fn trace(&self, p: &RenderParams, mut origin: V3, mut direction: V3,
             rng: &mut Rng) -> (V3, u64) {
        // Port of pathtrace.py _trace (no HDRI: Python keeps those
        // scenes). prev_kind: 0 primary, 1 diffuse, 2 specular,
        // 3 dielectric, 4 volume.
        let mut radiance = [0.0f64; 3];
        let mut throughput = [1.0f64; 3];
        let mut rays: u64 = 0;
        let mut prev_kind = 0u8;
        let mut prev_pdf = 0.0f64;
        let mut prev_point: Option<V3> = None;
        let mut visited_diffuse = false;
        for bounce in 0..=p.max_depth {
            rays += 1;
            let hit = self.intersect(origin, direction, EPS, f64::INFINITY);

            // Volumetrics: free-flight sampling inside the medium.
            if p.medium_density > 0.0 {
                let seg_max = match hit {
                    Some((t, _, _)) => t,
                    None => p.medium_sky_distance,
                };
                let (t0, t1) = p.medium_segment(origin, direction, seg_max);
                if t1 > t0 {
                    let free = -(1.0 - rng.f64()).ln() / p.medium_density;
                    if free < t1 - t0 {
                        let point = add(origin, mul(direction, t0 + free));
                        if p.sun_power > 0.0 {
                            rays += 1;
                            let shadow = self.shadow_transmittance(
                                p, point, p.sun_dir, f64::INFINITY);
                            let phase = hg_phase(
                                dot(direction, p.sun_dir), p.medium_anisotropy);
                            for c in 0..3 {
                                radiance[c] += throughput[c]
                                    * p.medium_albedo[c] * phase * p.sun_power
                                    * p.sun_colour[c] * shadow[c];
                            }
                        }
                        for c in 0..3 {
                            radiance[c] += throughput[c] * p.medium_emission[c];
                            throughput[c] *= p.medium_albedo[c];
                        }
                        if throughput[0].max(throughput[1]).max(throughput[2])
                            < 1e-3 || bounce == p.max_depth
                        {
                            break;
                        }
                        direction = sample_hg(rng, direction, p.medium_anisotropy);
                        origin = point;
                        prev_kind = 4;
                        prev_point = Some(point);
                        continue;
                    }
                }
            }

            let (t, code, bary) = match hit {
                None => {
                    let caustic_path = prev_kind == 3 && visited_diffuse;
                    if !(caustic_path && !p.caustics) {
                        let include_disc = prev_kind == 0 || prev_kind == 2
                            || (prev_kind == 3 && p.caustics);
                        let sky = self.sky(p, direction, include_disc);
                        for c in 0..3 {
                            radiance[c] += throughput[c] * sky[c];
                        }
                    }
                    break;
                }
                Some(h) => h,
            };
            let point = add(origin, mul(direction, t));
            let ((n, albedo, mat), front_face) =
                self.shade_hit(code, bary, point, direction);

            let mut emission_weight = 1.0;
            if prev_kind == 3 && visited_diffuse && !p.caustics {
                emission_weight = 0.0;
            } else if p.mis && prev_kind == 1 && prev_point.is_some()
                && mat.emission[0].max(mat.emission[1]).max(mat.emission[2]) > 0.0
            {
                let pdf_light = self.light_pdf(prev_point.unwrap(), code, point);
                if pdf_light > 0.0 {
                    emission_weight = mis_weight(prev_pdf, pdf_light);
                }
            }
            if emission_weight > 0.0 {
                for c in 0..3 {
                    radiance[c] += throughput[c] * mat.emission[c] * emission_weight;
                }
            }

            let view = mul(direction, -1.0);
            let cos_view = dot(n, view).max(0.0);
            let mut f0 = [
                0.04 + (albedo[0] - 0.04) * mat.metallic,
                0.04 + (albedo[1] - 0.04) * mat.metallic,
                0.04 + (albedo[2] - 0.04) * mat.metallic,
            ];
            if mat.transmission > 0.0 {
                let glass_f0 = ((mat.ior - 1.0) / (mat.ior + 1.0)).powi(2);
                for c in 0..3 {
                    f0[c] += (glass_f0 - f0[c]) * mat.transmission;
                }
            }
            if mat.specular_tint > 0.0 && mat.metallic < 1.0 {
                let lum = (0.2126 * albedo[0] + 0.7152 * albedo[1]
                    + 0.0722 * albedo[2]).max(1e-6);
                for c in 0..3 {
                    f0[c] += (0.04 * (albedo[c] / lum).min(2.5) - f0[c])
                        * mat.specular_tint * (1.0 - mat.metallic);
                }
            }
            let fres = [
                fresnel(cos_view, f0[0]),
                fresnel(cos_view, f0[1]),
                fresnel(cos_view, f0[2]),
            ];
            let spec_prob = (mat.metallic * 0.85 + (1.0 - mat.roughness) * 0.35)
                .clamp(0.05, 0.9);
            let diffuse_pdf_factor = (1.0 - mat.transmission) * (1.0 - spec_prob);
            let opaque = 1.0 - mat.transmission;

            // Direct sun NEE; glass tints the shadow (transmittance).
            if p.sun_power > 0.0 {
                let sun_dir = p.sun_dir;
                let cos_sun = dot(n, sun_dir);
                if cos_sun > 0.0 || mat.subsurface > 0.0 {
                    rays += 1;
                    let shadow_origin = add(point, mul(n, EPS));
                    let shadow = if cos_sun <= 0.0 {
                        [1.0; 3]
                    } else {
                        self.shadow_transmittance(
                            p, shadow_origin, sun_dir, f64::INFINITY)
                    };
                    if shadow[0].max(shadow[1]).max(shadow[2]) > 0.0 {
                        let half = if cos_sun > 0.0 {
                            norm(add(view, sun_dir))
                        } else {
                            n
                        };
                        let cos_nh = dot(n, half).max(0.0);
                        let mut spec = ggx(cos_nh, mat.roughness)
                            * fresnel(dot(view, half).max(0.0), f0[0])
                            * cos_sun.max(0.0) * 0.25 * opaque;
                        if mat.anisotropy > 0.0 && cos_sun > 0.0 {
                            let helper = if n[2].abs() < 0.9 {
                                [0.0, 0.0, 1.0]
                            } else {
                                [1.0, 0.0, 0.0]
                            };
                            let tan = norm(cross(helper, n));
                            let bit = cross(n, tan);
                            let aspect =
                                (1.0 - 0.9 * mat.anisotropy).max(0.05).sqrt();
                            let rt = (mat.roughness / aspect).min(1.0);
                            let rb = (mat.roughness * aspect).max(0.02);
                            let den = (dot(half, tan) / rt.max(0.02)).powi(2)
                                + (dot(half, bit) / rb.max(0.02)).powi(2)
                                + cos_nh * cos_nh;
                            let aniso_d = 1.0 / (std::f64::consts::PI
                                * rt.max(0.02) * rb.max(0.02) * den * den);
                            spec *= (aniso_d
                                / ggx(cos_nh, mat.roughness).max(1e-9))
                                .clamp(0.05, 8.0);
                        }
                        let mut coat_spec = 0.0;
                        if mat.coat > 0.0 && cos_sun > 0.0 {
                            coat_spec = mat.coat * ggx(cos_nh, mat.coat_roughness)
                                * fresnel(dot(view, half).max(0.0), 0.04)
                                * cos_sun * 0.25 * opaque;
                        }
                        let film = thin_film(&mat, cos_view);
                        let diffuse = (1.0 - mat.metallic) * cos_sun.max(0.0)
                            / std::f64::consts::PI
                            * (1.0 - 0.5 * mat.subsurface) * opaque;
                        let through =
                            dot(view, mul(sun_dir, -1.0)).max(0.0).powi(3);
                        let grazing = (1.0 - cos_view).powi(2);
                        for c in 0..3 {
                            let mut extra = (spec + coat_spec) * film[c];
                            if mat.subsurface > 0.0 {
                                let wrap =
                                    (0.55 * mat.subsurface_radius[c]).min(0.9);
                                let wrapped = ((cos_sun + wrap) / (1.0 + wrap))
                                    .max(0.0).powi(2);
                                extra += opaque * mat.subsurface
                                    * mat.subsurface_color[c]
                                    * ((wrapped - cos_sun.max(0.0)).max(0.0)
                                        + through
                                            * mat.subsurface_radius[c].min(1.0)
                                            * 0.85)
                                    / std::f64::consts::PI * 2.2;
                            }
                            if mat.sheen > 0.0 && cos_sun > 0.0 {
                                let sin_nh =
                                    (1.0 - cos_nh * cos_nh).max(0.0).sqrt();
                                let r = mat.sheen_roughness.max(0.05);
                                let charlie = (2.0 + 1.0 / r)
                                    * sin_nh.powf(1.0 / r)
                                    / (2.0 * std::f64::consts::PI);
                                extra += opaque * (mat.sheen
                                    * mat.sheen_color[c] * charlie * cos_sun
                                    * (0.25 + grazing)).min(2.0);
                            }
                            radiance[c] += throughput[c] * p.sun_power
                                * p.sun_colour[c] * shadow[c]
                                * (albedo[c] * diffuse + extra);
                        }
                    }
                }
            }

            // Emissive-sphere area lights: NEE + MIS vs diffuse pdf.
            if p.mis && !self.lights.is_empty() && opaque > 0.0
                && mat.metallic < 1.0
            {
                let mut pick = rng.f64() * self.light_power_total;
                let mut light_index = self.lights.len() - 1;
                for (idx, &power) in self.light_powers.iter().enumerate() {
                    pick -= power;
                    if pick <= 0.0 {
                        light_index = idx;
                        break;
                    }
                }
                let light_prim = self.lights[light_index];
                if code != light_prim as i64 {
                    let light = &self.prims[light_prim];
                    // Uniform cone sampling toward the sphere (solid
                    // angle), not uniform area: every sample lands on
                    // the visible cap, none wasted on the back face.
                    // Inside the sphere, fall back to uniform area.
                    // Same RNG consumption (2 draws) and arithmetic as
                    // Python _trace -- same-seed renders still match.
                    let to_center = sub(light.v0, point);
                    let dist_center2 = dot(to_center, to_center);
                    let (light_dir, dist, pdf_light) =
                        if dist_center2 > light.radius * light.radius {
                            let dist_center = dist_center2.sqrt();
                            let cos_max = (1.0
                                - light.radius * light.radius / dist_center2)
                                .max(0.0).sqrt();
                            let cos_theta = 1.0
                                - rng.f64() * (1.0 - cos_max);
                            let sin_theta =
                                (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
                            let phi = std::f64::consts::TAU * rng.f64();
                            let axis = mul(to_center, 1.0 / dist_center);
                            let helper = if axis[2].abs() < 0.9 {
                                [0.0, 0.0, 1.0]
                            } else {
                                [1.0, 0.0, 0.0]
                            };
                            let tangent = norm(cross(helper, axis));
                            let bitangent = cross(axis, tangent);
                            let dir = norm(add(
                                add(mul(tangent, sin_theta * phi.cos()),
                                    mul(bitangent, sin_theta * phi.sin())),
                                mul(axis, cos_theta),
                            ));
                            // Ray/sphere near intersection distance.
                            let half_b = dot(mul(to_center, -1.0), dir);
                            let c = dist_center2
                                - light.radius * light.radius;
                            let disc = (half_b * half_b - c).max(0.0);
                            let dist = -half_b - disc.sqrt();
                            let choice = self.light_powers[light_index]
                                / self.light_power_total;
                            let pdf = choice
                                / (2.0 * std::f64::consts::PI
                                    * (1.0 - cos_max));
                            (dir, dist, pdf)
                        } else {
                            let unit = random_unit_vector(rng);
                            let light_point =
                                add(light.v0, mul(unit, light.radius));
                            let to_light = sub(light_point, point);
                            let dist = dot(to_light, to_light).sqrt();
                            let dir = if dist > 0.0 {
                                mul(to_light, 1.0 / dist)
                            } else {
                                [0.0; 3]
                            };
                            let cos_light = dot(unit, mul(dir, -1.0));
                            let choice = self.light_powers[light_index]
                                / self.light_power_total;
                            let pdf = if cos_light > 0.0 {
                                choice * dist * dist
                                    / (4.0 * std::f64::consts::PI
                                        * light.radius * light.radius
                                        * cos_light)
                            } else {
                                0.0
                            };
                            (dir, dist, pdf)
                        };
                    if dist > EPS && pdf_light > 0.0 {
                        let cos_surf = dot(n, light_dir);
                        if cos_surf > 0.0 {
                            rays += 1;
                            let shadow = self.shadow_transmittance(
                                p, add(point, mul(n, EPS)), light_dir,
                                dist - 1e-3);
                            if shadow[0].max(shadow[1]).max(shadow[2]) > 0.0 {
                                let pdf_bsdf = diffuse_pdf_factor * cos_surf
                                    / std::f64::consts::PI;
                                let weight = mis_weight(pdf_light, pdf_bsdf);
                                let k = opaque * (1.0 - mat.metallic) * cos_surf
                                    / (std::f64::consts::PI * pdf_light) * weight;
                                let emission =
                                    self.mats[light.mat].emission;
                                for c in 0..3 {
                                    radiance[c] += throughput[c] * albedo[c]
                                        * emission[c] * k * shadow[c];
                                }
                            }
                        }
                    }
                }
            }

            if bounce == p.max_depth {
                break;
            }

            // Bounce sampling.
            if mat.transmission > 0.0 && rng.f64() < mat.transmission {
                let (n1, n2) = if front_face {
                    (1.0, mat.ior)
                } else {
                    (mat.ior, 1.0)
                };
                if !front_face
                    && mat.absorption[0].max(mat.absorption[1])
                        .max(mat.absorption[2]) > 0.0
                {
                    for c in 0..3 {
                        throughput[c] *= (-mat.absorption[c] * t).exp();
                    }
                }
                let reflect_prob = fresnel_dielectric(cos_view, n1, n2);
                let mut refracted = None;
                if rng.f64() >= reflect_prob {
                    refracted = refract_direction(direction, n, n1 / n2);
                }
                let (mut new_direction, tint) = match refracted {
                    None => (reflect_direction(direction, n), [1.0; 3]),
                    Some(r) => (r, albedo),
                };
                if mat.roughness > 0.0 {
                    let jittered = add(new_direction,
                        mul(random_in_sphere(rng), mat.roughness.powi(2)));
                    if dot(jittered, n) * dot(new_direction, n) > 0.0 {
                        new_direction = norm(jittered);
                    }
                }
                for c in 0..3 {
                    throughput[c] *= tint[c];
                }
                origin = add(point, mul(new_direction, EPS));
                direction = new_direction;
                prev_kind = 3;
            } else if rng.f64() < spec_prob {
                prev_kind = 2;
                let reflected = reflect_direction(direction, n);
                let jitter = mul(random_in_sphere(rng), mat.roughness.powi(2));
                direction = add(reflected, jitter);
                if dot(direction, n) <= 0.0 {
                    break;
                }
                direction = norm(direction);
                let film = thin_film(&mat, cos_view);
                for c in 0..3 {
                    throughput[c] *= fres[c] * film[c] / spec_prob;
                }
                origin = add(point, mul(n, EPS));
            } else {
                prev_kind = 1;
                visited_diffuse = true;
                direction = random_cosine_hemisphere(rng, n);
                let cos_bounce = dot(n, direction).max(0.0);
                prev_pdf = diffuse_pdf_factor * cos_bounce
                    / std::f64::consts::PI;
                let scale = (1.0 - mat.metallic) / (1.0 - spec_prob);
                for c in 0..3 {
                    throughput[c] *= albedo[c] * scale;
                }
                origin = add(point, mul(n, EPS));
            }
            prev_point = Some(point);
            if throughput[0].max(throughput[1]).max(throughput[2]) < 1e-3 {
                break;
            }
        }
        (radiance, rays)
    }

    fn render_rows(&self, p: &RenderParams, y0: usize, out: &mut [f64],
                   counts: &mut [u32]) -> u64 {
        let mut total_rays: u64 = 0;
        let rows = out.len() / (p.width * 3);
        for row in 0..rows {
            let y = y0 + row;
            for x in 0..p.width {
                // Same per-pixel seed scheme as Python render().
                let seed = p.seed.wrapping_mul(1_000_003)
                    + (y * p.width + x) as i64;
                let mut rng = Rng::new(seed);
                let mut acc = [0.0f64; 3];
                let mut taken = 0usize;
                let (mut mean_lum, mut m2) = (0.0f64, 0.0f64);
                while taken < p.spp {
                    let batch = if p.adaptive {
                        4.min(p.spp - taken)
                    } else {
                        p.spp - taken
                    };
                    for _ in 0..batch {
                        let u = (2.0 * ((x as f64 + rng.f64()) / p.width as f64)
                            - 1.0) * p.aspect * p.tan_half;
                        let v = (1.0 - 2.0 * ((y as f64 + rng.f64())
                            / p.height as f64)) * p.tan_half;
                        let direction = norm(add(
                            p.forward,
                            add(mul(p.right, u), mul(p.true_up, v)),
                        ));
                        let (mut colour, rays) =
                            self.trace(p, p.eye, direction, &mut rng);
                        if p.clamp > 0.0 {
                            for c in 0..3 {
                                colour[c] = colour[c].min(p.clamp);
                            }
                        }
                        total_rays += rays;
                        taken += 1;
                        for c in 0..3 {
                            acc[c] += colour[c];
                        }
                        if p.adaptive {
                            let lum = 0.2126 * colour[0] + 0.7152 * colour[1]
                                + 0.0722 * colour[2];
                            let delta = lum - mean_lum;
                            mean_lum += delta / taken as f64;
                            m2 += delta * (lum - mean_lum);
                        }
                    }
                    if p.adaptive && taken >= p.adaptive_min_spp && taken >= 2 {
                        let variance = m2 / (taken - 1) as f64;
                        let stderr = (variance.max(0.0) / taken as f64).sqrt();
                        if stderr <= p.adaptive_threshold * (mean_lum + 0.05) {
                            break;
                        }
                    }
                }
                let base = (row * p.width + x) * 3;
                for c in 0..3 {
                    out[base + c] = acc[c] / taken as f64;
                }
                if !counts.is_empty() {
                    counts[row * p.width + x] = taken as u32;
                }
            }
        }
        total_rays
    }
}

fn thin_film(mat: &Material, cos_view: f64) -> V3 {
    if mat.thin_film <= 0.0 {
        return [1.0, 1.0, 1.0];
    }
    let sin_t = (1.0 - cos_view * cos_view).max(0.0).sqrt() / 1.3;
    let cos_t = (1.0 - sin_t * sin_t).max(0.0).sqrt();
    let path = 2.0 * 1.3 * mat.thin_film_nm * cos_t;
    let mut film = [1.0; 3];
    for (c, wl) in [650.0, 550.0, 450.0].iter().enumerate() {
        film[c] = 1.0
            + ((0.5 + 0.5 * (2.0 * std::f64::consts::PI * path / wl
                + std::f64::consts::PI).cos()) * 1.6 - 0.8) * mat.thin_film;
    }
    film
}

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------
#[no_mangle]
pub extern "C" fn ashen_pt_version() -> u32 {
    1
}

fn parse_scene(prims: &[f64], planes: &[f64], mats: &[f64], use_bvh: bool) -> Scene {
    let mut materials = Vec::with_capacity(mats.len() / MAT_STRIDE);
    for m in mats.chunks_exact(MAT_STRIDE) {
        materials.push(Material {
            albedo: [m[0], m[1], m[2]],
            roughness: m[3],
            metallic: m[4],
            emission: [m[5], m[6], m[7]],
            subsurface: m[8],
            subsurface_color: [m[9], m[10], m[11]],
            subsurface_radius: [m[12], m[13], m[14]],
            coat: m[15],
            coat_roughness: m[16],
            sheen: m[17],
            sheen_color: [m[18], m[19], m[20]],
            sheen_roughness: m[21],
            anisotropy: m[22],
            specular_tint: m[23],
            thin_film: m[24],
            thin_film_nm: m[25],
            transmission: m[26],
            ior: if m[27] == 0.0 { 1.5 } else { m[27] },
            absorption: [m[28], m[29], m[30]],
        });
    }
    let mut primitives = Vec::with_capacity(prims.len() / PRIM_STRIDE);
    for q in prims.chunks_exact(PRIM_STRIDE) {
        let kind = q[0] as u8;
        let v0 = [q[4], q[5], q[6]];
        let (centroid, lo, hi, radius, e1, e2);
        if kind == 0 {
            radius = q[7];
            e1 = [0.0; 3];
            e2 = [0.0; 3];
            centroid = v0;
            lo = [v0[0] - radius, v0[1] - radius, v0[2] - radius];
            hi = [v0[0] + radius, v0[1] + radius, v0[2] + radius];
        } else {
            radius = 0.0;
            e1 = [q[7], q[8], q[9]];
            e2 = [q[10], q[11], q[12]];
            let v1 = add(v0, e1);
            let v2 = add(v0, e2);
            centroid = mul(add(add(v0, v1), v2), 1.0 / 3.0);
            let pad = 1e-6;
            lo = [
                v0[0].min(v1[0]).min(v2[0]) - pad,
                v0[1].min(v1[1]).min(v2[1]) - pad,
                v0[2].min(v1[2]).min(v2[2]) - pad,
            ];
            hi = [
                v0[0].max(v1[0]).max(v2[0]) + pad,
                v0[1].max(v1[1]).max(v2[1]) + pad,
                v0[2].max(v1[2]).max(v2[2]) + pad,
            ];
        }
        primitives.push(Prim {
            kind,
            mat: q[1] as usize,
            double_sided: q[2] != 0.0,
            has_normals: q[3] != 0.0,
            v0,
            radius,
            e1,
            e2,
            geo_normal: [q[13], q[14], q[15]],
            normals: [
                [q[16], q[17], q[18]],
                [q[19], q[20], q[21]],
                [q[22], q[23], q[24]],
            ],
            centroid,
            lo,
            hi,
        });
    }
    let mut plane_list = Vec::with_capacity(planes.len() / PLANE_STRIDE);
    for q in planes.chunks_exact(PLANE_STRIDE) {
        plane_list.push(Plane {
            point: [q[0], q[1], q[2]],
            normal: [q[3], q[4], q[5]],
            mat: q[6] as usize,
            checker: if q[7] != 0.0 {
                Some(([q[8], q[9], q[10]], q[11]))
            } else {
                None
            },
        });
    }
    // MIS area lights: emissive spheres, power = area * luminance,
    // exactly as Python Scene builds scene.lights.
    let mut lights = Vec::new();
    let mut light_powers = Vec::new();
    for (i, prim) in primitives.iter().enumerate() {
        if prim.kind == 0 {
            let em = materials[prim.mat].emission;
            if em[0].max(em[1]).max(em[2]) > 0.0 {
                lights.push(i);
                light_powers.push(
                    4.0 * std::f64::consts::PI * prim.radius * prim.radius
                        * (0.2126 * em[0] + 0.7152 * em[1] + 0.0722 * em[2]),
                );
            }
        }
    }
    let light_power_total = light_powers.iter().sum();
    let mut scene = Scene {
        prims: primitives,
        planes: plane_list,
        mats: materials,
        nodes: Vec::new(),
        order: Vec::new(),
        use_bvh,
        lights,
        light_powers,
        light_power_total,
        bvh_leaves: 0,
        bvh_max_depth: 0,
    };
    scene.build_bvh();
    scene
}

/// Create a scene handle. Arrays are copied; caller keeps ownership.
/// Returns null on null pointers with non-zero counts.
#[no_mangle]
pub extern "C" fn ashen_pt_scene_create(
    prims: *const f64, n_prims: usize,
    planes: *const f64, n_planes: usize,
    mats: *const f64, n_mats: usize,
    use_bvh: c_int,
) -> *mut Scene {
    let slice = |ptr: *const f64, n: usize, stride: usize| -> Option<&[f64]> {
        if n == 0 {
            Some(&[])
        } else if ptr.is_null() {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(ptr, n * stride) })
        }
    };
    let (Some(p), Some(pl), Some(m)) = (
        slice(prims, n_prims, PRIM_STRIDE),
        slice(planes, n_planes, PLANE_STRIDE),
        slice(mats, n_mats, MAT_STRIDE),
    ) else {
        return std::ptr::null_mut();
    };
    // Validate material indices so a bad caller cannot panic across FFI.
    if p.chunks_exact(PRIM_STRIDE).any(|q| q[1] < 0.0 || q[1] as usize >= n_mats)
        || pl.chunks_exact(PLANE_STRIDE).any(|q| q[6] < 0.0 || q[6] as usize >= n_mats)
    {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(parse_scene(p, pl, m, use_bvh != 0)))
}

#[no_mangle]
pub extern "C" fn ashen_pt_scene_free(scene: *mut Scene) {
    if !scene.is_null() {
        drop(unsafe { Box::from_raw(scene) });
    }
}

#[no_mangle]
pub extern "C" fn ashen_pt_scene_bvh_nodes(scene: *const Scene) -> usize {
    if scene.is_null() {
        0
    } else {
        unsafe { (*scene).nodes.len() }
    }
}

/// out[6] = [t, code, bary0, bary1, bary2, 0]; returns 1 on hit, 0 miss.
#[no_mangle]
pub extern "C" fn ashen_pt_scene_intersect(
    scene: *const Scene,
    ox: f64, oy: f64, oz: f64, dx: f64, dy: f64, dz: f64,
    t_min: f64, t_max: f64, out: *mut f64,
) -> c_int {
    if scene.is_null() || out.is_null() {
        return 0;
    }
    let scene = unsafe { &*scene };
    match scene.intersect([ox, oy, oz], [dx, dy, dz], t_min, t_max) {
        Some((t, code, bary)) => {
            let out = unsafe { std::slice::from_raw_parts_mut(out, 6) };
            out[0] = t;
            out[1] = code as f64;
            out[2] = bary[0];
            out[3] = bary[1];
            out[4] = bary[2];
            out[5] = 0.0;
            1
        }
        None => 0,
    }
}

#[no_mangle]
pub extern "C" fn ashen_pt_scene_occluded(
    scene: *const Scene,
    ox: f64, oy: f64, oz: f64, dx: f64, dy: f64, dz: f64, max_t: f64,
) -> c_int {
    if scene.is_null() {
        return 0;
    }
    let scene = unsafe { &*scene };
    scene.occluded([ox, oy, oz], [dx, dy, dz], max_t) as c_int
}

/// params[64]: eye3 forward3 right3 true_up3 tan_half aspect width
/// height spp max_depth seed sun_dir3 sun_colour3 sun_power
/// sky_horizon3 sky_zenith3 sun_angle_deg mis caustics adaptive
/// adaptive_threshold adaptive_min_spp medium_density medium_albedo3
/// medium_anisotropy medium_has_box box_lo3 box_hi3 medium_emission3
/// medium_sky_distance pad*10. out_pixels = width*height*3 f64;
/// out_counts (nullable) = width*height u32 samples actually taken.
#[no_mangle]
pub extern "C" fn ashen_pt_scene_render(
    scene: *const Scene, params: *const f64,
    out_pixels: *mut f64, out_rays: *mut u64,
) -> c_int {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    ashen_pt_scene_render_threads(
        scene, params, threads, out_pixels, out_rays, std::ptr::null_mut())
}

/// Render with an explicit thread count (1 = single-thread benchmark).
#[no_mangle]
pub extern "C" fn ashen_pt_scene_render_threads(
    scene: *const Scene, params: *const f64, threads: usize,
    out_pixels: *mut f64, out_rays: *mut u64, out_counts: *mut u32,
) -> c_int {
    if scene.is_null() || params.is_null() || out_pixels.is_null() {
        return 0;
    }
    let q = unsafe { std::slice::from_raw_parts(params, 64) };
    let p = RenderParams {
        eye: [q[0], q[1], q[2]],
        forward: [q[3], q[4], q[5]],
        right: [q[6], q[7], q[8]],
        true_up: [q[9], q[10], q[11]],
        tan_half: q[12],
        aspect: q[13],
        width: q[14] as usize,
        height: q[15] as usize,
        spp: q[16] as usize,
        max_depth: q[17] as usize,
        seed: q[18] as i64,
        sun_dir: [q[19], q[20], q[21]],
        sun_colour: [q[22], q[23], q[24]],
        sun_power: q[25],
        sky_horizon: [q[26], q[27], q[28]],
        sky_zenith: [q[29], q[30], q[31]],
        sun_angle_deg: q[32],
        mis: q[33] != 0.0,
        caustics: q[34] != 0.0,
        adaptive: q[35] != 0.0,
        adaptive_threshold: q[36],
        adaptive_min_spp: q[37] as usize,
        medium_density: q[38],
        medium_albedo: [q[39], q[40], q[41]],
        medium_anisotropy: q[42],
        medium_box: if q[43] != 0.0 {
            Some(([q[44], q[45], q[46]], [q[47], q[48], q[49]]))
        } else {
            None
        },
        medium_emission: [q[50], q[51], q[52]],
        medium_sky_distance: if q[53] > 0.0 { q[53] } else { 40.0 },
        clamp: q[54],
    };
    if p.width == 0 || p.height == 0 || p.spp == 0 {
        return 0;
    }
    let scene = unsafe { &*scene };
    let pixels = unsafe {
        std::slice::from_raw_parts_mut(out_pixels, p.width * p.height * 3)
    };
    let mut counts_owned: Vec<u32> = vec![0; p.width * p.height];
    let counts: &mut [u32] = if out_counts.is_null() {
        &mut counts_owned
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_counts, p.width * p.height) }
    };
    let threads = threads.max(1).min(p.height.max(1));
    let total_rays = render_parallel(scene, &p, pixels, counts, threads);
    if !out_rays.is_null() {
        unsafe { *out_rays = total_rays };
    }
    1
}


/// out[8] = [nodes, leaves, max_depth, prims, planes, lights,
/// light_power_total, use_bvh]. Presence of this symbol also marks
/// the clamp/AOV/batch-capable build for the Python loader.
#[no_mangle]
pub extern "C" fn ashen_pt_scene_stats(scene: *const Scene, out: *mut f64) -> c_int {
    if scene.is_null() || out.is_null() {
        return 0;
    }
    let scene = unsafe { &*scene };
    let out = unsafe { std::slice::from_raw_parts_mut(out, 8) };
    out[0] = scene.nodes.len() as f64;
    out[1] = scene.bvh_leaves as f64;
    out[2] = scene.bvh_max_depth as f64;
    out[3] = scene.prims.len() as f64;
    out[4] = scene.planes.len() as f64;
    out[5] = scene.lights.len() as f64;
    out[6] = scene.light_power_total;
    out[7] = if scene.use_bvh { 1.0 } else { 0.0 };
    1
}

/// Batched closest-hit: rays = n * [ox oy oz dx dy dz], out = n *
/// [t, code, bary0, bary1, bary2] with t = -1 on miss. Row-parallel
/// over `threads`. One ctypes call for the whole batch is the point:
/// per-ray calls cap out around 150k rays/s in Python.
#[no_mangle]
pub extern "C" fn ashen_pt_scene_intersect_batch(
    scene: *const Scene, rays: *const f64, n: usize, threads: usize,
    out: *mut f64,
) -> c_int {
    if scene.is_null() || (n > 0 && (rays.is_null() || out.is_null())) {
        return 0;
    }
    let scene = unsafe { &*scene };
    let rays = unsafe { std::slice::from_raw_parts(rays, n * 6) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, n * 5) };
    let work = |rays: &[f64], out: &mut [f64]| {
        for (ray, slot) in rays.chunks_exact(6).zip(out.chunks_exact_mut(5)) {
            match scene.intersect(
                [ray[0], ray[1], ray[2]], [ray[3], ray[4], ray[5]],
                EPS, f64::INFINITY,
            ) {
                Some((t, code, bary)) => {
                    slot[0] = t;
                    slot[1] = code as f64;
                    slot[2] = bary[0];
                    slot[3] = bary[1];
                    slot[4] = bary[2];
                }
                None => {
                    slot[0] = -1.0;
                    slot[1] = 0.0;
                    slot[2] = 0.0;
                    slot[3] = 0.0;
                    slot[4] = 0.0;
                }
            }
        }
    };
    let threads = threads.max(1).min(n.max(1));
    if threads <= 1 || n < 4096 {
        work(rays, out);
    } else {
        let chunk = n.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut rest_r = rays;
            let mut rest_o = out;
            while !rest_r.is_empty() {
                let take = chunk.min(rest_r.len() / 6);
                let (rh, rt) = rest_r.split_at(take * 6);
                let (oh, ot) = rest_o.split_at_mut(take * 5);
                scope.spawn(move || work(rh, oh));
                rest_r = rt;
                rest_o = ot;
            }
        });
    }
    1
}

/// Primary-ray AOVs for the denoiser hook: albedo / normal / depth,
/// centre-of-pixel rays, same camera params layout as render (spp
/// ignored). Sky: albedo 0.5 grey, normal 0, depth +inf -- matching
/// denoiser.render_aovs so either source feeds the same filter.
#[no_mangle]
pub extern "C" fn ashen_pt_scene_render_aovs(
    scene: *const Scene, params: *const f64, threads: usize,
    out_albedo: *mut f64, out_normal: *mut f64, out_depth: *mut f64,
) -> c_int {
    if scene.is_null() || params.is_null() || out_albedo.is_null()
        || out_normal.is_null() || out_depth.is_null()
    {
        return 0;
    }
    let q = unsafe { std::slice::from_raw_parts(params, 64) };
    let (eye, forward, right, true_up) = (
        [q[0], q[1], q[2]], [q[3], q[4], q[5]],
        [q[6], q[7], q[8]], [q[9], q[10], q[11]],
    );
    let (tan_half, aspect) = (q[12], q[13]);
    let (width, height) = (q[14] as usize, q[15] as usize);
    if width == 0 || height == 0 {
        return 0;
    }
    let scene = unsafe { &*scene };
    let npix = width * height;
    let albedo = unsafe { std::slice::from_raw_parts_mut(out_albedo, npix * 3) };
    let normal = unsafe { std::slice::from_raw_parts_mut(out_normal, npix * 3) };
    let depth = unsafe { std::slice::from_raw_parts_mut(out_depth, npix) };
    let rows = |y0: usize, alb: &mut [f64], nrm: &mut [f64], dep: &mut [f64]| {
        let nrows = dep.len() / width;
        for row in 0..nrows {
            let y = y0 + row;
            for x in 0..width {
                let u = (2.0 * ((x as f64 + 0.5) / width as f64) - 1.0)
                    * aspect * tan_half;
                let v = (1.0 - 2.0 * ((y as f64 + 0.5) / height as f64))
                    * tan_half;
                let d = norm(add(forward,
                    add(mul(right, u), mul(true_up, v))));
                let i = row * width + x;
                match scene.intersect(eye, d, EPS, f64::INFINITY) {
                    Some((t, code, bary)) => {
                        let point = add(eye, mul(d, t));
                        let ((n, alb3, _), _) =
                            scene.shade_hit(code, bary, point, d);
                        alb[i*3..i*3+3].copy_from_slice(&alb3);
                        nrm[i*3..i*3+3].copy_from_slice(&n);
                        dep[i] = t;
                    }
                    None => {
                        alb[i*3] = 0.5; alb[i*3+1] = 0.5; alb[i*3+2] = 0.5;
                        nrm[i*3] = 0.0; nrm[i*3+1] = 0.0; nrm[i*3+2] = 0.0;
                        dep[i] = f64::INFINITY;
                    }
                }
            }
        }
    };
    let threads = threads.max(1).min(height);
    if threads <= 1 {
        rows(0, albedo, normal, depth);
    } else {
        let rows_per = height.div_ceil(threads);
        std::thread::scope(|scope| {
            let (mut ra, mut rn, mut rd) = (albedo, normal, depth);
            let mut y = 0;
            while y < height {
                let take = rows_per.min(height - y);
                let (ah, at) = ra.split_at_mut(take * width * 3);
                let (nh, nt) = rn.split_at_mut(take * width * 3);
                let (dh, dt) = rd.split_at_mut(take * width);
                scope.spawn(move || rows(y, ah, nh, dh));
                ra = at; rn = nt; rd = dt;
                y += take;
            }
        });
    }
    1
}

fn render_parallel(scene: &Scene, p: &RenderParams, pixels: &mut [f64],
                   counts: &mut [u32], threads: usize) -> u64 {
    if threads <= 1 {
        return scene.render_rows(p, 0, pixels, counts);
    }
    let rows_per = p.height.div_ceil(threads);
    let row_len = p.width * 3;
    let mut chunks: Vec<(usize, &mut [f64], &mut [u32])> = Vec::new();
    let mut rest = pixels;
    let mut rest_counts = counts;
    let mut y = 0;
    while y < p.height {
        let rows = rows_per.min(p.height - y);
        let (head, tail) = rest.split_at_mut(rows * row_len);
        let (chead, ctail) = rest_counts.split_at_mut(rows * p.width);
        chunks.push((y, head, chead));
        rest = tail;
        rest_counts = ctail;
        y += rows;
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|(y0, chunk, cchunk)| {
                scope.spawn(move || scene.render_rows(p, y0, chunk, cchunk))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or(0)).sum()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri_scene(use_bvh: bool) -> Scene {
        // One big triangle + one sphere, flat layouts like Python sends.
        let mut prims = vec![0.0; PRIM_STRIDE * 2];
        // sphere at (0,0,1) r=1, mat 0
        prims[1] = 0.0;
        prims[4] = 0.0; prims[5] = 0.0; prims[6] = 1.0; prims[7] = 1.0;
        // triangle (-1,-1,0),(1,-1,0),(0,1,0), mat 0, double-sided
        let b = PRIM_STRIDE;
        prims[b] = 1.0; prims[b + 2] = 1.0;
        prims[b + 4] = -1.0; prims[b + 5] = -1.0;
        prims[b + 7] = 2.0; // e1
        prims[b + 10] = 1.0; prims[b + 11] = 2.0; // e2
        prims[b + 15] = 1.0; // geo normal +Z
        let mut mats = vec![0.0; MAT_STRIDE];
        mats[0] = 0.8; mats[1] = 0.8; mats[2] = 0.8; mats[3] = 0.8;
        parse_scene(&prims, &[], &mats, use_bvh)
    }

    #[test]
    fn rng_matches_cpython_random() {
        // random.Random(1).random() x3, and Random(-5) == Random(5).
        let mut rng = Rng::new(1);
        assert_eq!(rng.f64(), 0.13436424411240122);
        assert_eq!(rng.f64(), 0.8474337369372327);
        assert_eq!(rng.f64(), 0.763774618976614);
        assert_eq!(Rng::new(-5).f64(), Rng::new(5).f64());
        assert_eq!(Rng::new(0).f64(), 0.8444218515250481);
    }

    #[test]
    fn sphere_and_triangle_hits() {
        let s = tri_scene(true);
        let (t, code, _) = s.intersect([0.0, -5.0, 1.0], [0.0, 1.0, 0.0], EPS, f64::INFINITY).unwrap();
        assert!((t - 4.0).abs() < 1e-12 && code == 0);
        let (t, code, bary) = s.intersect([0.0, 0.0, 3.0], [0.0, 0.0, -1.0], EPS, f64::INFINITY).unwrap();
        // Sphere top at z=2 wins over triangle z=0.
        assert!((t - 1.0).abs() < 1e-12 && code == 0);
        assert_eq!(bary, [0.0; 3]);
        assert!(s.occluded([0.0, 0.0, 0.01], [0.0, 0.0, 1.0], f64::INFINITY));
        assert!(!s.occluded([3.0, 0.0, 0.01], [0.0, 0.0, 1.0], f64::INFINITY));
    }

    #[test]
    fn sah_bvh_matches_brute_force_and_occluded() {
        // 300 spheres on a jittered grid: SAH tree vs brute force must
        // agree on every hit distance, and any-hit with closest-hit.
        let n = 300;
        let mut prims = vec![0.0; PRIM_STRIDE * n];
        let mut rng = Rng::new(42);
        for i in 0..n {
            let b = i * PRIM_STRIDE;
            prims[b + 4] = (i % 10) as f64 + rng.f64() * 0.5;
            prims[b + 5] = ((i / 10) % 10) as f64 + rng.f64() * 0.5;
            prims[b + 6] = (i / 100) as f64 * 2.0 + rng.f64() * 0.5;
            prims[b + 7] = 0.3;
        }
        let mut mats = vec![0.0; MAT_STRIDE];
        mats[0] = 0.8; mats[1] = 0.8; mats[2] = 0.8; mats[3] = 0.8;
        let fast = parse_scene(&prims, &[], &mats, true);
        let slow = parse_scene(&prims, &[], &mats, false);
        assert!(fast.nodes.len() > 1 && fast.bvh_leaves > 1);
        assert!(fast.bvh_max_depth <= 32, "depth {}", fast.bvh_max_depth);
        let mut hits = 0;
        for _ in 0..2000 {
            let o = [rng.f64() * 10.0, -5.0, rng.f64() * 6.0];
            let d = norm([rng.f64() - 0.5, 1.0, rng.f64() - 0.5]);
            let a = fast.intersect(o, d, EPS, f64::INFINITY);
            let b = slow.intersect(o, d, EPS, f64::INFINITY);
            match (a, b) {
                (None, None) => {}
                (Some((ta, _, _)), Some((tb, _, _))) => {
                    assert!((ta - tb).abs() < 1e-12);
                    hits += 1;
                }
                _ => panic!("BVH/brute hit mismatch"),
            }
            assert_eq!(fast.occluded(o, d, 20.0), b.is_some());
        }
        assert!(hits > 100, "only {hits} hits -- test scene broken");
    }

    #[test]
    fn cone_light_pdf_is_solid_angle() {
        // Emissive sphere r=0.5 at origin; from 4m away the cone pdf
        // is 1/(2*pi*(1-sqrt(1-(0.5/4)^2))) with choice=1.
        let mut prims = vec![0.0; PRIM_STRIDE];
        prims[6] = 0.0; prims[7] = 0.5;
        let mut mats = vec![0.0; MAT_STRIDE];
        mats[5] = 4.0; mats[6] = 4.0; mats[7] = 4.0;
        let s = parse_scene(&prims, &[], &mats, true);
        let pdf = s.light_pdf([0.0, -4.0, 0.0], 0, [0.0, -0.5, 0.0]);
        let cos_max = (1.0f64 - 0.25 / 16.0).sqrt();
        let want = 1.0 / (2.0 * std::f64::consts::PI * (1.0 - cos_max));
        assert!((pdf - want).abs() < 1e-9, "{pdf} vs {want}");
        // Cone pdf >> old uniform-area pdf (no back-face waste).
        assert!(pdf > 20.0);
    }
}
