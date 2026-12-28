//! Rust scatter / instancing hot paths for `ashen_easy` (100k instances).
//!
//! Zero-dependency `cdylib`, plain C ABI, called from `../rust_scatter.py`
//! via ctypes on NumPy buffers (zero copy in, preallocated out). Every
//! kernel mirrors the Python reference it accelerates:
//!
//! * `ashen_scatter_points`  -- `scatter.scatter_points` (rect/disc/ring/
//!   line, avoid zones, constant height). The RNG is CPython-compatible
//!   MT19937 (`random.Random(int_seed)` seeding + `random()`), and the
//!   draw order is identical, so the same seed yields bit-identical
//!   points/attributes as Python. The one algorithmic change: the
//!   `min_distance` rejection test uses a spatial hash grid instead of
//!   Python's O(n) scan over all accepted points (O(n^2) total); the
//!   accept/reject predicate is the same `hypot(dx, dy) < min_distance`,
//!   and only the 3x3 neighbouring cells can contain a violator, so the
//!   accepted set is identical. Callable `mask`/`height` stay Python.
//! * `ashen_instance_draws`  -- the per-point draws of
//!   `scatter.instance_on_points` (weighted variant via CPython
//!   `random.choices` bisect semantics, scale, turn, tilt), same order.
//! * `ashen_transforms_trs`  -- `ashen_core.Scene.add` transform:
//!   `Rz @ Ry @ Rx @ diag(scale)`, rotation in degrees.
//! * `ashen_pack36`          -- `instancing._pack_instances`: Nx36 f32
//!   instance rows (transform rows + position, 24 material/PBR floats
//!   with row[19] = 1/det), f64 centres, f64 radii
//!   (`local_radius * largest singular value`, Jacobi eigen of A^T A).
//!   Singular (det == 0) is an error, matching NumPy `inv` raising.
//! * `ashen_visible_mask`    -- `instancing.visible_mask` sphere/frustum.
//!
//! Scatter and instance draws are single-threaded (sequential RNG /
//! acceptance order is the semantics). Pack/transform/mask are
//! per-instance independent and fan out over scoped threads for large
//! n; chunking does not change results.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::slice;

/// FxHash-style hasher for the scatter grid: SipHash (std default) costs
/// more than the distance tests it indexes at 100k points. Keys are
/// internal cell coordinates, never attacker-controlled.
#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
    }
    #[inline]
    fn write_i64(&mut self, v: i64) {
        self.0 = (self.0.rotate_left(5) ^ v as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

// ---------------------------------------------------------------------
// CPython-compatible MT19937 (random.Random with an int seed)
// ---------------------------------------------------------------------
pub struct PyRandom {
    mt: [u32; 624],
    index: usize,
}

impl PyRandom {
    /// `random.Random(seed)` for an integer seed: CPython seeds version 2
    /// with `init_by_array` over the little-endian 32-bit words of
    /// `abs(seed)` (seed 0 -> key [0]).
    pub fn new(seed: i64) -> Self {
        let mut key = Vec::new();
        let mut v = (seed as i128).unsigned_abs() as u64;
        if v == 0 {
            key.push(0u32);
        }
        while v > 0 {
            key.push((v & 0xFFFF_FFFF) as u32);
            v >>= 32;
        }
        let mut rng = PyRandom { mt: [0; 624], index: 624 };
        rng.init_by_array(&key);
        rng
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..624 {
            self.mt[i] = 1812433253u32
                .wrapping_mul(self.mt[i - 1] ^ (self.mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        self.index = 624;
    }

    fn init_by_array(&mut self, key: &[u32]) {
        self.init_genrand(19650218);
        let (mut i, mut j) = (1usize, 0usize);
        let mut k = 624usize.max(key.len());
        while k > 0 {
            self.mt[i] = (self.mt[i]
                ^ ((self.mt[i - 1] ^ (self.mt[i - 1] >> 30)).wrapping_mul(1664525)))
            .wrapping_add(key[j])
            .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                self.mt[0] = self.mt[623];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        let mut k = 623usize;
        while k > 0 {
            self.mt[i] = (self.mt[i]
                ^ ((self.mt[i - 1] ^ (self.mt[i - 1] >> 30)).wrapping_mul(1566083941)))
            .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                self.mt[0] = self.mt[623];
                i = 1;
            }
            k -= 1;
        }
        self.mt[0] = 0x8000_0000;
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.generate();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    fn generate(&mut self) {
        for i in 0..624 {
            let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7FFF_FFFF);
            self.mt[i] = self.mt[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                self.mt[i] ^= 0x9908_B0DF;
            }
        }
        self.index = 0;
    }

    /// CPython `random()`: 53-bit float in [0, 1).
    #[inline]
    pub fn random(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)
    }

    /// CPython `uniform(a, b)`.
    #[inline]
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }
}

// ---------------------------------------------------------------------
// Scatter (mirrors scatter.scatter_points, no mask / callable height)
// ---------------------------------------------------------------------
pub const SHAPE_RECT: i32 = 0;
pub const SHAPE_DISC: i32 = 1;
pub const SHAPE_RING: i32 = 2;
pub const SHAPE_LINE: i32 = 3;

#[allow(clippy::too_many_arguments)]
pub fn scatter_points(
    shape: i32,
    count: usize,
    attempts: usize,
    centre: [f64; 3],
    width: f64,
    depth: f64,
    outer_r: f64,
    inner_r: f64,
    min_distance: f64,
    height: f64,
    avoid: &[[f64; 3]], // (x, y, radius)
    seed: i64,
    out_pos: &mut [f64],    // count*3
    out_random: &mut [f64], // count
    out_uv: &mut [f64],     // count*2
) -> usize {
    let (cx, cy, cz) = (centre[0], centre[1], centre[2]);
    let mut rng = PyRandom::new(seed);
    // Spatial grid for min_distance: cell = min_distance, so any point
    // closer than min_distance lies in the 3x3 block of cells around the
    // candidate. Same predicate as Python's full scan -> same accepts.
    // All shapes are bounded, so a dense head/next linked-list grid
    // (no hashing) is used when the cell count is sane; otherwise a
    // hash grid with packed i64 keys.
    let (half_x, half_y) = match shape {
        SHAPE_RECT | SHAPE_LINE => (width / 2.0, depth / 2.0),
        _ => (outer_r, outer_r),
    };
    let (min_x, min_y) = (cx - half_x, cy - half_y);
    let (mut nx, mut ny) = (0usize, 0usize);
    let mut head: Vec<i32> = Vec::new();
    let mut next: Vec<i32> = Vec::new();
    let mut grid: FastMap<i64, Vec<usize>> = FastMap::default();
    if min_distance > 0.0 {
        nx = ((2.0 * half_x / min_distance).ceil() as usize).saturating_add(1);
        ny = ((2.0 * half_y / min_distance).ceil() as usize).saturating_add(1);
        if nx.checked_mul(ny).map_or(false, |c| c <= 4_000_000) {
            head = vec![-1; nx * ny];
            next = vec![-1; count];
        } else {
            nx = 0;
            grid.reserve(count.min(1 << 20));
        }
    }
    let mut accepted = 0usize;
    let mut tries = 0usize;
    while accepted < count && tries < attempts {
        tries += 1;
        let (x, y, u, v) = match shape {
            SHAPE_RECT => {
                let u = rng.random();
                let v = rng.random();
                (cx + (u - 0.5) * width, cy + (v - 0.5) * depth, u, v)
            }
            SHAPE_LINE => {
                let u = rng.random();
                (
                    cx + (u - 0.5) * width,
                    cy + (rng.random() - 0.5) * depth,
                    u,
                    0.5,
                )
            }
            _ => {
                // disc / ring
                let angle = rng.random() * std::f64::consts::TAU;
                let lo = if shape == SHAPE_RING { inner_r } else { 0.0 };
                let r = (lo * lo + rng.random() * (outer_r * outer_r - lo * lo)).sqrt();
                let x = cx + r * angle.cos();
                let y = cy + r * angle.sin();
                (
                    x,
                    y,
                    0.5 + (x - cx) / (2.0 * outer_r),
                    0.5 + (y - cy) / (2.0 * outer_r),
                )
            }
        };
        if avoid.iter().any(|z| (x - z[0]).hypot(y - z[1]) < z[2]) {
            continue;
        }
        if min_distance > 0.0 {
            let mut too_close = false;
            if nx > 0 {
                let gx = (((x - min_x) / min_distance) as i64)
                    .clamp(0, nx as i64 - 1);
                let gy = (((y - min_y) / min_distance) as i64)
                    .clamp(0, ny as i64 - 1);
                'cells: for dx in -1..=1i64 {
                    for dy in -1..=1i64 {
                        let (cell_x, cell_y) = (gx + dx, gy + dy);
                        if cell_x < 0 || cell_y < 0
                            || cell_x >= nx as i64 || cell_y >= ny as i64 {
                            continue;
                        }
                        let mut idx = head[cell_y as usize * nx + cell_x as usize];
                        while idx >= 0 {
                            let i = idx as usize;
                            if (x - out_pos[i * 3]).hypot(y - out_pos[i * 3 + 1])
                                < min_distance {
                                too_close = true;
                                break 'cells;
                            }
                            idx = next[i];
                        }
                    }
                }
                if too_close {
                    continue;
                }
                let cell = gy as usize * nx + gx as usize;
                next[accepted] = head[cell];
                head[cell] = accepted as i32;
            } else {
                let gx = (x / min_distance).floor() as i64;
                let gy = (y / min_distance).floor() as i64;
                'cells: for dx in -1..=1i64 {
                    for dy in -1..=1i64 {
                        let key = ((gx + dx) << 32) | ((gy + dy) & 0xFFFF_FFFF);
                        if let Some(cell) = grid.get(&key) {
                            for &idx in cell {
                                if (x - out_pos[idx * 3])
                                    .hypot(y - out_pos[idx * 3 + 1])
                                    < min_distance {
                                    too_close = true;
                                    break 'cells;
                                }
                            }
                        }
                    }
                }
                if too_close {
                    continue;
                }
                grid.entry((gx << 32) | (gy & 0xFFFF_FFFF))
                    .or_default()
                    .push(accepted);
            }
        }
        out_pos[accepted * 3] = x;
        out_pos[accepted * 3 + 1] = y;
        out_pos[accepted * 3 + 2] = cz + height;
        out_random[accepted] = rng.random();
        out_uv[accepted * 2] = u;
        out_uv[accepted * 2 + 1] = v;
        accepted += 1;
    }
    accepted
}

// ---------------------------------------------------------------------
// Instance draws (mirrors scatter.instance_on_points draw order)
// ---------------------------------------------------------------------
pub const SCALE_FIXED: i32 = 0; // params[0], no draw
pub const SCALE_RANGE: i32 = 1; // uniform(params[0], params[1]), 1 draw
pub const SCALE_VEC3: i32 = 2; // params[0..3], no draw
pub const SCALE_AXIS_RANGES: i32 = 3; // 3 draws, params = lo0,hi0,lo1,hi1,lo2,hi2

#[allow(clippy::too_many_arguments)]
pub fn instance_draws(
    n: usize,
    seed: i64,
    weights: &[f64], // empty = single variant, no variant draw
    scale_mode: i32,
    scale_params: &[f64; 6],
    rot_lo: f64,
    rot_hi: f64,
    tilt_lo: f64,
    tilt_hi: f64,
    out_variant: &mut [u32],
    out_scale: &mut [f64],    // n*3
    out_rotation: &mut [f64], // n*3 degrees (lean_x, lean_y, turn)
) {
    // CPython random.choices: cumdist = accumulate(weights),
    // pick = bisect(cumdist, random() * total, 0, len-1).
    let mut cumdist: Vec<f64> = Vec::with_capacity(weights.len());
    let mut acc = 0.0;
    for w in weights {
        acc += w;
        cumdist.push(acc);
    }
    let total = acc + 0.0;
    let mut rng = PyRandom::new(seed);
    for i in 0..n {
        if !weights.is_empty() {
            let pick = rng.random() * total;
            // bisect_right(cumdist, pick, 0, len-1)
            let (mut lo, mut hi) = (0usize, weights.len() - 1);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if pick < cumdist[mid] {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            out_variant[i] = lo as u32;
        } else {
            out_variant[i] = 0;
        }
        let s = match scale_mode {
            SCALE_RANGE => {
                let v = rng.uniform(scale_params[0], scale_params[1]);
                [v, v, v]
            }
            SCALE_VEC3 => [scale_params[0], scale_params[1], scale_params[2]],
            SCALE_AXIS_RANGES => [
                rng.uniform(scale_params[0], scale_params[1]),
                rng.uniform(scale_params[2], scale_params[3]),
                rng.uniform(scale_params[4], scale_params[5]),
            ],
            _ => [scale_params[0]; 3],
        };
        out_scale[i * 3..i * 3 + 3].copy_from_slice(&s);
        let turn = rng.uniform(rot_lo, rot_hi);
        let mut lean_x = if tilt_hi != 0.0 { rng.uniform(-tilt_hi, tilt_hi) } else { 0.0 };
        let mut lean_y = if tilt_hi != 0.0 { rng.uniform(-tilt_hi, tilt_hi) } else { 0.0 };
        if tilt_lo != 0.0 && tilt_hi != 0.0 {
            lean_x = lean_x.abs().max(tilt_lo).copysign(if lean_x == 0.0 { 1.0 } else { lean_x });
            lean_y = lean_y.abs().max(tilt_lo).copysign(if lean_y == 0.0 { 1.0 } else { lean_y });
        }
        out_rotation[i * 3] = lean_x;
        out_rotation[i * 3 + 1] = lean_y;
        out_rotation[i * 3 + 2] = turn;
    }
}

// ---------------------------------------------------------------------
// Transforms + pack36 + visible mask (per-instance, thread fan-out)
// ---------------------------------------------------------------------
fn threads_for(n: usize) -> usize {
    if n < 16_384 {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(8)
}

/// Run `f(start, end)` over contiguous chunks of `n` items.
fn par_chunks<F>(n: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let t = threads_for(n);
    if t <= 1 || n == 0 {
        f(0, n);
        return;
    }
    let chunk = n.div_ceil(t);
    std::thread::scope(|scope| {
        let mut start = 0;
        while start < n {
            let end = (start + chunk).min(n);
            let f = &f;
            scope.spawn(move || f(start, end));
            start = end;
        }
    });
}

/// rotations: n*3 degrees (x, y, z); scales: n*3; out: n*9 row-major
/// Rz @ Ry @ Rx @ diag(scale), exactly ashen_core.Scene.add.
pub fn transforms_trs(rotations: &[f64], scales: &[f64], out: &mut [f64]) {
    let n = rotations.len() / 3;
    let out_ptr = out.as_mut_ptr() as usize;
    par_chunks(n, |start, end| {
        let out = unsafe { slice::from_raw_parts_mut(out_ptr as *mut f64, n * 9) };
        for i in start..end {
            let ax = rotations[i * 3].to_radians();
            let ay = rotations[i * 3 + 1].to_radians();
            let az = rotations[i * 3 + 2].to_radians();
            let (sx, cx) = ax.sin_cos();
            let (sy, cy) = ay.sin_cos();
            let (sz, cz) = az.sin_cos();
            // Rz @ Ry @ Rx, columns then scaled by (sx_, sy_, sz_).
            let r = [
                cz * cy,
                cz * sy * sx - sz * cx,
                cz * sy * cx + sz * sx,
                sz * cy,
                sz * sy * sx + cz * cx,
                sz * sy * cx - cz * sx,
                -sy,
                cy * sx,
                cy * cx,
            ];
            for row in 0..3 {
                for col in 0..3 {
                    out[i * 9 + row * 3 + col] = r[row * 3 + col] * scales[i * 3 + col];
                }
            }
        }
    });
}

pub fn det3(m: &[f64; 9]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// Largest singular value: sqrt(max eigenvalue of A^T A), Jacobi sweeps.
pub fn largest_singular(m: &[f64; 9]) -> f64 {
    let mut b = [0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            b[i * 3 + j] = m[i] * m[j] + m[3 + i] * m[3 + j] + m[6 + i] * m[6 + j];
        }
    }
    for _ in 0..24 {
        let (mut p, mut q, mut mx) = (0usize, 1usize, b[1].abs());
        if b[2].abs() > mx {
            p = 0;
            q = 2;
            mx = b[2].abs();
        }
        if b[5].abs() > mx {
            p = 1;
            q = 2;
            mx = b[5].abs();
        }
        if mx <= 1e-14 * b[0].max(b[4]).max(b[8]).max(1e-300) {
            break;
        }
        let (app, aqq, apq) = (b[p * 3 + p], b[q * 3 + q], b[p * 3 + q]);
        if apq == 0.0 {
            break;
        }
        let theta = 0.5 * (aqq - app) / apq;
        let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        for k in 0..3 {
            let (bkp, bkq) = (b[k * 3 + p], b[k * 3 + q]);
            b[k * 3 + p] = c * bkp - s * bkq;
            b[k * 3 + q] = s * bkp + c * bkq;
        }
        for k in 0..3 {
            let (bpk, bqk) = (b[p * 3 + k], b[q * 3 + k]);
            b[p * 3 + k] = c * bpk - s * bqk;
            b[q * 3 + k] = s * bpk + c * bqk;
        }
    }
    b[0].max(b[4]).max(b[8]).max(0.0).sqrt()
}

pub const INSTANCE_FLOATS: usize = 36;

/// transforms n*9 f64, positions n*3 f64, attrs 24 f64 broadcast
/// (attr_stride 0) or n*24 (attr_stride 24) for row[12:36].
/// Returns Err(()) if any transform is singular (det == 0), matching
/// NumPy inv raising in instancing._pack_instances. On error the
/// outputs are partially written; callers must discard them.
#[allow(clippy::too_many_arguments)]
pub fn pack36(
    transforms: &[f64],
    positions: &[f64],
    attrs: &[f64],
    attr_stride: usize,
    attr_index: Option<&[u32]>,
    local_centre: [f64; 3],
    local_radius: f64,
    out_rows: &mut [f32],
    out_centres: &mut [f64],
    out_radii: &mut [f64],
) -> Result<(), ()> {
    let n = positions.len() / 3;
    let singular = std::sync::atomic::AtomicBool::new(false);
    let rows_ptr = out_rows.as_mut_ptr() as usize;
    let centres_ptr = out_centres.as_mut_ptr() as usize;
    let radii_ptr = out_radii.as_mut_ptr() as usize;
    par_chunks(n, |start, end| {
        let rows = unsafe { slice::from_raw_parts_mut(rows_ptr as *mut f32, n * 36) };
        let centres = unsafe { slice::from_raw_parts_mut(centres_ptr as *mut f64, n * 3) };
        let radii = unsafe { slice::from_raw_parts_mut(radii_ptr as *mut f64, n) };
        for i in start..end {
            let t: [f64; 9] = transforms[i * 9..i * 9 + 9].try_into().unwrap();
            let det = det3(&t);
            if det == 0.0 {
                singular.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            let a = match attr_index {
                // Per-variant attrs: attrs[variant[i]*24 .. +24], no
                // expanded (n, 24) copy needed.
                Some(idx) => &attrs[idx[i] as usize * 24..idx[i] as usize * 24 + 24],
                None if attr_stride == 0 => &attrs[..24],
                None => &attrs[i * 24..i * 24 + 24],
            };
            let o = &mut rows[i * 36..i * 36 + 36];
            o[0] = t[0] as f32;
            o[1] = t[1] as f32;
            o[2] = t[2] as f32;
            o[3] = positions[i * 3] as f32;
            o[4] = t[3] as f32;
            o[5] = t[4] as f32;
            o[6] = t[5] as f32;
            o[7] = positions[i * 3 + 1] as f32;
            o[8] = t[6] as f32;
            o[9] = t[7] as f32;
            o[10] = t[8] as f32;
            o[11] = positions[i * 3 + 2] as f32;
            for k in 0..24 {
                o[12 + k] = a[k] as f32;
            }
            o[19] = (1.0 / det) as f32;
            for row in 0..3 {
                centres[i * 3 + row] = t[row * 3] * local_centre[0]
                    + t[row * 3 + 1] * local_centre[1]
                    + t[row * 3 + 2] * local_centre[2]
                    + positions[i * 3 + row];
            }
            radii[i] = local_radius * largest_singular(&t);
        }
    });
    if singular.load(std::sync::atomic::Ordering::Relaxed) {
        Err(())
    } else {
        Ok(())
    }
}

/// centres n*3 f64, radii n f64, planes 6*4 f64 -> out n u8 (1 = may
/// be visible). Mirrors instancing.visible_mask.
pub fn visible_mask(centres: &[f64], radii: &[f64], planes: &[f64; 24], out: &mut [u8]) {
    let n = radii.len();
    let out_ptr = out.as_mut_ptr() as usize;
    par_chunks(n, |start, end| {
        let out = unsafe { slice::from_raw_parts_mut(out_ptr as *mut u8, n) };
        for i in start..end {
            let (x, y, z, r) = (centres[i * 3], centres[i * 3 + 1], centres[i * 3 + 2], radii[i]);
            let mut vis = 1u8;
            for p in 0..6 {
                let d = x * planes[p * 4] + y * planes[p * 4 + 1] + z * planes[p * 4 + 2]
                    + planes[p * 4 + 3];
                if d < -r {
                    vis = 0;
                    break;
                }
            }
            out[i] = vis;
        }
    });
}

// ---------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------
#[no_mangle]
pub extern "C" fn ashen_scatter_version() -> i32 {
    1
}

/// Returns accepted count (>= 0), or -1 on bad arguments.
#[no_mangle]
pub unsafe extern "C" fn ashen_scatter_points(
    shape: i32,
    count: usize,
    attempts: usize,
    cx: f64,
    cy: f64,
    cz: f64,
    width: f64,
    depth: f64,
    outer_r: f64,
    inner_r: f64,
    min_distance: f64,
    height: f64,
    avoid: *const f64,
    avoid_n: usize,
    seed: i64,
    out_pos: *mut f64,
    out_random: *mut f64,
    out_uv: *mut f64,
) -> i64 {
    if !(SHAPE_RECT..=SHAPE_LINE).contains(&shape)
        || out_pos.is_null()
        || out_random.is_null()
        || out_uv.is_null()
        || (avoid_n > 0 && avoid.is_null())
    {
        return -1;
    }
    let avoid_slice: &[[f64; 3]] = if avoid_n == 0 {
        &[]
    } else {
        slice::from_raw_parts(avoid as *const [f64; 3], avoid_n)
    };
    scatter_points(
        shape,
        count,
        attempts,
        [cx, cy, cz],
        width,
        depth,
        outer_r,
        inner_r,
        min_distance,
        height,
        avoid_slice,
        seed,
        slice::from_raw_parts_mut(out_pos, count * 3),
        slice::from_raw_parts_mut(out_random, count),
        slice::from_raw_parts_mut(out_uv, count * 2),
    ) as i64
}

#[no_mangle]
pub unsafe extern "C" fn ashen_instance_draws(
    n: usize,
    seed: i64,
    weights: *const f64,
    weights_n: usize,
    scale_mode: i32,
    scale_params: *const f64, // 6
    rot_lo: f64,
    rot_hi: f64,
    tilt_lo: f64,
    tilt_hi: f64,
    out_variant: *mut u32,
    out_scale: *mut f64,
    out_rotation: *mut f64,
) -> i32 {
    if scale_params.is_null()
        || out_variant.is_null()
        || out_scale.is_null()
        || out_rotation.is_null()
        || (weights_n > 0 && weights.is_null())
    {
        return -1;
    }
    let weights_slice: &[f64] = if weights_n == 0 {
        &[]
    } else {
        slice::from_raw_parts(weights, weights_n)
    };
    let params: [f64; 6] = slice::from_raw_parts(scale_params, 6).try_into().unwrap();
    instance_draws(
        n,
        seed,
        weights_slice,
        scale_mode,
        &params,
        rot_lo,
        rot_hi,
        tilt_lo,
        tilt_hi,
        slice::from_raw_parts_mut(out_variant, n),
        slice::from_raw_parts_mut(out_scale, n * 3),
        slice::from_raw_parts_mut(out_rotation, n * 3),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn ashen_transforms_trs(
    rotations: *const f64,
    scales: *const f64,
    n: usize,
    out: *mut f64,
) -> i32 {
    if rotations.is_null() || scales.is_null() || out.is_null() {
        return -1;
    }
    transforms_trs(
        slice::from_raw_parts(rotations, n * 3),
        slice::from_raw_parts(scales, n * 3),
        slice::from_raw_parts_mut(out, n * 9),
    );
    0
}

/// Returns 0 ok, 1 singular transform, -1 bad arguments.
#[no_mangle]
pub unsafe extern "C" fn ashen_pack36(
    transforms: *const f64,
    positions: *const f64,
    attrs: *const f64,
    attr_stride: usize,
    local_centre: *const f64, // 3
    local_radius: f64,
    n: usize,
    out_rows: *mut f32,
    out_centres: *mut f64,
    out_radii: *mut f64,
) -> i32 {
    if transforms.is_null()
        || positions.is_null()
        || attrs.is_null()
        || local_centre.is_null()
        || out_rows.is_null()
        || out_centres.is_null()
        || out_radii.is_null()
        || (attr_stride != 0 && attr_stride != 24)
    {
        return -1;
    }
    let centre: [f64; 3] = slice::from_raw_parts(local_centre, 3).try_into().unwrap();
    let attrs_len = if attr_stride == 0 { 24 } else { n * 24 };
    match pack36(
        slice::from_raw_parts(transforms, n * 9),
        slice::from_raw_parts(positions, n * 3),
        slice::from_raw_parts(attrs, attrs_len),
        attr_stride,
        None,
        centre,
        local_radius,
        slice::from_raw_parts_mut(out_rows, n * 36),
        slice::from_raw_parts_mut(out_centres, n * 3),
        slice::from_raw_parts_mut(out_radii, n),
    ) {
        Ok(()) => 0,
        Err(()) => 1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn ashen_visible_mask(
    centres: *const f64,
    radii: *const f64,
    planes: *const f64, // 24
    n: usize,
    out: *mut u8,
) -> i32 {
    if centres.is_null() || radii.is_null() || planes.is_null() || out.is_null() {
        return -1;
    }
    let planes_arr: [f64; 24] = slice::from_raw_parts(planes, 24).try_into().unwrap();
    visible_mask(
        slice::from_raw_parts(centres, n * 3),
        slice::from_raw_parts(radii, n),
        &planes_arr,
        slice::from_raw_parts_mut(out, n),
    );
    0
}

/// pack36 with per-variant attrs selected by `variant` (n u32 indices
/// into `variant_attrs`, k*24 f64). Returns 0 ok, 1 singular, -1 bad.
#[no_mangle]
pub unsafe extern "C" fn ashen_pack36_indexed(
    transforms: *const f64,
    positions: *const f64,
    variant_attrs: *const f64,
    variant: *const u32,
    local_centre: *const f64, // 3
    local_radius: f64,
    n: usize,
    out_rows: *mut f32,
    out_centres: *mut f64,
    out_radii: *mut f64,
) -> i32 {
    if transforms.is_null()
        || positions.is_null()
        || variant_attrs.is_null()
        || variant.is_null()
        || local_centre.is_null()
        || out_rows.is_null()
        || out_centres.is_null()
        || out_radii.is_null()
    {
        return -1;
    }
    let centre: [f64; 3] = slice::from_raw_parts(local_centre, 3).try_into().unwrap();
    let idx = slice::from_raw_parts(variant, n);
    let k = idx.iter().max().map(|m| *m as usize + 1).unwrap_or(0);
    match pack36(
        slice::from_raw_parts(transforms, n * 9),
        slice::from_raw_parts(positions, n * 3),
        slice::from_raw_parts(variant_attrs, k * 24),
        24,
        Some(idx),
        centre,
        local_radius,
        slice::from_raw_parts_mut(out_rows, n * 36),
        slice::from_raw_parts_mut(out_centres, n * 3),
        slice::from_raw_parts_mut(out_radii, n),
    ) {
        Ok(()) => 0,
        Err(()) => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_random_matches_cpython_vectors() {
        // random.Random(7).random() first values (CPython).
        let mut rng = PyRandom::new(7);
        let expected = [
            0.32383276483316237,
            0.15084917392450192,
            0.6509344730398537,
            0.07243628666754276,
            0.5358820043066892,
        ];
        for e in expected {
            assert_eq!(rng.random(), e);
        }
        let mut rng = PyRandom::new(0);
        assert_eq!(rng.random(), 0.8444218515250481);
        // Negative seed uses abs(), like CPython.
        let mut a = PyRandom::new(-7);
        let mut b = PyRandom::new(7);
        assert_eq!(a.random(), b.random());
    }

    #[test]
    fn scatter_min_distance_respected_and_deterministic() {
        let n = 2000;
        let run = || {
            let (mut pos, mut rnd, mut uv) =
                (vec![0.0; n * 3], vec![0.0; n], vec![0.0; n * 2]);
            let got = scatter_points(
                SHAPE_RECT, n, n * 300, [0.0; 3], 60.0, 60.0, 30.0, 0.0, 1.0, 0.0,
                &[[0.0, 0.0, 5.0]], 7, &mut pos, &mut rnd, &mut uv,
            );
            assert_eq!(got, n);
            pos
        };
        let pos = run();
        assert_eq!(pos, run());
        for i in 0..n {
            assert!((pos[i * 3]).hypot(pos[i * 3 + 1]) >= 5.0);
            for j in i + 1..n.min(i + 50) {
                let d = (pos[i * 3] - pos[j * 3]).hypot(pos[i * 3 + 1] - pos[j * 3 + 1]);
                assert!(d >= 1.0, "pair {i} {j} d={d}");
            }
        }
    }

    #[test]
    fn pack36_layout_and_singular() {
        let transforms = [2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0];
        let positions = [1.0, 2.0, 3.0];
        let attrs = [0.5f64; 24];
        let (mut rows, mut centres, mut radii) = (vec![0f32; 36], vec![0.0; 3], vec![0.0; 1]);
        pack36(&transforms, &positions, &attrs, 0, None, [0.5, 0.5, 0.5], 1.0,
               &mut rows, &mut centres, &mut radii)
        .unwrap();
        assert_eq!(rows[3], 1.0);
        assert_eq!(rows[19], (1.0f64 / 24.0) as f32);
        assert_eq!(centres, vec![2.0, 3.5, 5.0]);
        assert!((radii[0] - 4.0).abs() < 1e-12);
        let singular = [0.0f64; 9];
        assert!(pack36(&singular, &positions, &attrs, 0, None, [0.0; 3], 1.0,
                       &mut rows, &mut centres, &mut radii)
        .is_err());
    }

    #[test]
    fn transforms_trs_identity_and_z90() {
        let mut out = [0.0; 18];
        transforms_trs(&[0.0, 0.0, 0.0, 0.0, 0.0, 90.0], &[2.0, 3.0, 4.0, 1.0, 1.0, 1.0], &mut out);
        assert_eq!(&out[..9], &[2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);
        assert!(out[9].abs() < 1e-15 && (out[10] + 1.0).abs() < 1e-15);
        assert!((out[12] - 1.0).abs() < 1e-15 && out[13].abs() < 1e-15);
    }
}
