//! ashen_pbr_raster -- Rust hot path for `contrib/ashen_easy/pbr_raster.py`.
//!
//! Std-only, no external crates. Exposed to Python through a small C ABI
//! (ctypes), so building needs nothing but `cargo build --release`.
//!
//! The whole deferred pipeline of the Python reference, mirrored stage
//! for stage and formula for formula, but in f32 and tile-parallel:
//!   1. PCF shadow map (640^2 ortho depth from the directional light)
//!   2. G-buffer rasterization (near-plane clip, backface cull,
//!      perspective-correct interpolation, depth test)
//!   3. SSAO (32-sample hemisphere kernel, range+facing checks, blur)
//!   4. Cook-Torrance GGX direct lighting (directional + point lights)
//!      + split-sum IBL (prefiltered mip chain, BRDF LUT, irradiance)
//!      + environment background
//!   5. SSR (view-space ray march + binary refinement)
//!   6. Exponential fog, soft-knee mip-chain bloom
//!   7. ACES / Reinhard / linear tonemap + sRGB encode
//!
//! Tile parallelism: the frame (and the shadow map) is cut into
//! `tile`x`tile` tiles (default 64). Triangles are binned into the
//! tiles their screen bbox overlaps, preserving scene order inside each
//! tile, so the strict-`<` depth test picks exactly the same winner as
//! the sequential Python rasterizer. Every per-pixel stage then runs
//! over tiles with a work-stealing atomic counter across scoped std
//! threads; each tile writes a disjoint pixel rectangle, so output is
//! deterministic and identical for any thread count. All arithmetic is
//! f32 (the Python reference is f64 numpy), so pixels agree to within
//! a couple of sRGB code values, not bit-for-bit.
//!
//! The environment split-sum data (prefiltered mips, irradiance, BRDF
//! LUT) is built once by the Python side (it is cached there across
//! renders, exactly as in the pure-Python path) and passed in as flat
//! f32 buffers; everything per-render happens here.
//!
//! Flat layouts (kept in sync with pbr_raster_rust.py):
//!   tri    stride 26 f32: 3 verts x [world pos xyz, normal xyz],
//!          albedo rgb, roughness, metallic, emissive rgb
//!   point  stride 8 f32: position xyz, colour rgb, intensity, pad
//!   kernel 32 x 3 f32 SSAO hemisphere kernel (numpy-seeded, from Python)
//!   params f32[40]: eye3 right3 up3 fwd3 tan_half aspect exposure
//!          fog_density ibl_intensity bloom_strength bloom_threshold
//!          ssao_strength ssao_radius dir_light_dir3 dir_radiance3
//!          fog_colour3 pad...
//!   iparams i32[40]: width height n_tris n_points shadows bloom ssao
//!          ssr background tonemap(0 aces|1 reinhard|2 none) threads
//!          tile env_w env_h irr_w irr_h lut_size n_mips
//!          then n_mips x (mip_w, mip_h)
//! Outputs are caller-allocated numpy buffers (f32 unless noted):
//!   image u8x3, hdr x3, albedo x3, normal x3, depth, roughness,
//!   metallic, ssao, ssr x3, ssr_weight, bloom x3, shadow, hdr_pre x3.

use std::os::raw::c_int;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const TRI_STRIDE: usize = 26;
const SHADOW_SIZE: usize = 640;
const SSAO_SAMPLES: usize = 32;
const SSAO_BIAS: f32 = 0.015;

type V3 = [f32; 3];

#[inline]
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline]
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline]
fn mul(a: V3, s: f32) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
#[inline]
fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn len(a: V3) -> f32 { dot(a, a).sqrt() }
#[inline]
fn norm(a: V3) -> V3 { mul(a, 1.0 / len(a)) }
/// Python: v / maximum(|v|, 1e-9)
#[inline]
fn norm_floor(a: V3) -> V3 { mul(a, 1.0 / len(a).max(1e-9)) }
#[inline]
fn clamp(x: f32, lo: f32, hi: f32) -> f32 { x.max(lo).min(hi) }

// ------------------------------------------------------------ raw buffers

/// Raw output-buffer pointer shared across tile threads. Safety: every
/// stage writes each pixel from exactly one tile, and stages are
/// separated by thread-scope joins, so no two threads ever touch the
/// same element concurrently.
#[derive(Clone, Copy)]
struct P<T>(*mut T);
unsafe impl<T> Send for P<T> {}
unsafe impl<T> Sync for P<T> {}
impl<T: Copy> P<T> {
    #[inline]
    fn get(self, i: usize) -> T { unsafe { *self.0.add(i) } }
    #[inline]
    fn set(self, i: usize, v: T) { unsafe { *self.0.add(i) = v } }
    #[inline]
    fn get3(self, i: usize) -> [T; 3] { [self.get(i * 3), self.get(i * 3 + 1), self.get(i * 3 + 2)] }
    #[inline]
    fn set3(self, i: usize, v: [T; 3]) {
        self.set(i * 3, v[0]); self.set(i * 3 + 1, v[1]); self.set(i * 3 + 2, v[2]);
    }
}

/// Run `f(x0, y0, x1, y1)` (half-open rect) over all tiles of a w x h
/// image, work-stealing across `threads` scoped threads.
fn run_tiles<F>(w: usize, h: usize, tile: usize, threads: usize, f: F)
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    let tiles_x = (w + tile - 1) / tile;
    let tiles_y = (h + tile - 1) / tile;
    let n_tiles = tiles_x * tiles_y;
    let threads = threads.max(1).min(n_tiles.max(1));
    if threads == 1 {
        for t in 0..n_tiles {
            let (tx, ty) = (t % tiles_x, t / tiles_x);
            f(tx * tile, ty * tile, ((tx + 1) * tile).min(w), ((ty + 1) * tile).min(h));
        }
        return;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let next = &next;
            let f = &f;
            scope.spawn(move || loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= n_tiles { break; }
                let (tx, ty) = (t % tiles_x, t / tiles_x);
                f(tx * tile, ty * tile, ((tx + 1) * tile).min(w), ((ty + 1) * tile).min(h));
            });
        }
    });
}

// ------------------------------------------------------------ parameters

struct Params {
    threads: usize, tile: usize,
    shadows: bool, bloom: bool, ssao: bool, ssr: bool, background: bool,
    tonemap: i32,
    eye: V3, right: V3, up: V3, fwd: V3,
    tan_half: f32, aspect: f32, exposure: f32, fog_density: f32,
    ibl: f32, bloom_strength: f32, bloom_threshold: f32,
    ssao_strength: f32, ssao_radius: f32,
    light_dir: V3, light_radiance: V3, fog_colour: V3,
    env_w: usize, env_h: usize, irr_w: usize, irr_h: usize,
    lut_size: usize, mip_dims: Vec<(usize, usize)>,
}

struct Tri {
    pos: [V3; 3],
    nor: [V3; 3],
    albedo: V3,
    rough: f32,
    metal: f32,
    emissive: V3,
}

/// A near-plane-clipped triangle in view space, ready to rasterize.
#[derive(Clone, Copy)]
struct ClipTri {
    view: [V3; 3],   // vx, vy, vz (vz >= 0.05)
    pos: [V3; 3],
    nor: [V3; 3],
    tri: usize,      // index into tris for material
    sx: [f32; 3],
    sy: [f32; 3],
    area: f32,
}

// ------------------------------------------------------------ env sampling

/// Bilinear equirect sample, mirroring _sample_equirect (wrap in u).
fn sample_equirect(img: &[f32], w: usize, h: usize, d: V3) -> V3 {
    let u = 0.5 + d[2].atan2(d[0]) / (2.0 * std::f32::consts::PI);
    let v = clamp(d[1], -1.0, 1.0).acos() / std::f32::consts::PI;
    let wf = w as f32;
    let x = (u * wf - 0.5).rem_euclid(wf);
    let y = clamp(v * h as f32 - 0.5, 0.0, (h - 1) as f32);
    let x0 = x.floor() as usize % w;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1) % w;
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x.floor();
    let fy = y - y0 as f32;
    let px = |xx: usize, yy: usize| -> V3 {
        let i = (yy * w + xx) * 3;
        [img[i], img[i + 1], img[i + 2]]
    };
    let top = add(mul(px(x0, y0), 1.0 - fx), mul(px(x1, y0), fx));
    let bot = add(mul(px(x0, y1), 1.0 - fx), mul(px(x1, y1), fx));
    add(mul(top, 1.0 - fy), mul(bot, fy))
}

fn sample_prefiltered(mips: &[f32], dims: &[(usize, usize)], offsets: &[usize],
                      d: V3, roughness: f32) -> V3 {
    let level = clamp(roughness, 0.0, 1.0) * (dims.len() - 1) as f32;
    let lo = level.floor() as usize;
    let hi = (lo + 1).min(dims.len() - 1);
    let frac = level - lo as f32;
    let s_lo = sample_equirect(&mips[offsets[lo]..], dims[lo].0, dims[lo].1, d);
    if hi == lo || frac == 0.0 { return s_lo; }
    let s_hi = sample_equirect(&mips[offsets[hi]..], dims[hi].0, dims[hi].1, d);
    add(mul(s_lo, 1.0 - frac), mul(s_hi, frac))
}

fn sample_lut(lut: &[f32], size: usize, ndotv: f32, roughness: f32) -> [f32; 2] {
    let x = clamp(ndotv, 0.0, 1.0) * (size - 1) as f32;
    let y = clamp(roughness, 0.0, 1.0) * (size - 1) as f32;
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(size - 1);
    let y1 = (y0 + 1).min(size - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let px = |xx: usize, yy: usize| -> [f32; 2] {
        let i = (yy * size + xx) * 2;
        [lut[i], lut[i + 1]]
    };
    let mut out = [0.0; 2];
    for c in 0..2 {
        out[c] = (px(x0, y0)[c] * (1.0 - fx) + px(x1, y0)[c] * fx) * (1.0 - fy)
            + (px(x0, y1)[c] * (1.0 - fx) + px(x1, y1)[c] * fx) * fy;
    }
    out
}

// ------------------------------------------------------------ BRDF (mirror)

#[inline]
fn ggx_d(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    a2 / (std::f32::consts::PI * d * d)
}
#[inline]
fn schlick_ggx(ndotx: f32, roughness: f32) -> f32 {
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    ndotx / (ndotx * (1.0 - k) + k)
}
#[inline]
fn fresnel(cos_theta: f32, f0: V3) -> V3 {
    let p = (1.0 - clamp(cos_theta, 0.0, 1.0)).powi(5);
    [f0[0] + (1.0 - f0[0]) * p, f0[1] + (1.0 - f0[1]) * p, f0[2] + (1.0 - f0[2]) * p]
}
#[inline]
fn fresnel_roughness(cos_theta: f32, f0: V3, roughness: f32) -> V3 {
    let p = (1.0 - clamp(cos_theta, 0.0, 1.0)).powi(5);
    let mut out = [0.0; 3];
    for c in 0..3 {
        let fmax = (1.0 - roughness).max(f0[c]);
        out[c] = f0[c] + (fmax - f0[c]) * p;
    }
    out
}

// ------------------------------------------------------------ blur helpers

/// Separable box blur with edge clamping (== Python integral-image
/// version with edge padding), radius r, RGB or single channel.
/// Two passes of 2r+1 taps instead of (2r+1)^2.
fn box_blur(src: P<f32>, dst: P<f32>, w: usize, h: usize, ch: usize,
            radius: i32, tile: usize, threads: usize) {
    let k = (2 * radius + 1) as f32;
    let inv = 1.0 / k;
    let mut tmp = vec![0.0f32; w * h * ch];
    let tmp_p = P(tmp.as_mut_ptr());
    run_tiles(w, h, tile, threads, |x0, y0, x1, y1| {
        for y in y0..y1 {
            for x in x0..x1 {
                let mut acc = [0.0f32; 3];
                for dx in -radius..=radius {
                    let xx = clamp(x as f32 + dx as f32, 0.0, (w - 1) as f32) as usize;
                    let i = (y * w + xx) * ch;
                    for c in 0..ch { acc[c] += src.get(i + c); }
                }
                let o = (y * w + x) * ch;
                for c in 0..ch { tmp_p.set(o + c, acc[c] * inv); }
            }
        }
    });
    run_tiles(w, h, tile, threads, |x0, y0, x1, y1| {
        for y in y0..y1 {
            for x in x0..x1 {
                let mut acc = [0.0f32; 3];
                for dy in -radius..=radius {
                    let yy = clamp(y as f32 + dy as f32, 0.0, (h - 1) as f32) as usize;
                    let i = (yy * w + x) * ch;
                    for c in 0..ch { acc[c] += tmp_p.get(i + c); }
                }
                let o = (y * w + x) * ch;
                for c in 0..ch { dst.set(o + c, acc[c] * inv); }
            }
        }
    });
}

fn downsample(src: &[f32], w: usize, h: usize, tile: usize, threads: usize)
    -> (Vec<f32>, usize, usize) {
    let (ow, oh) = (w / 2, h / 2);
    let mut out = vec![0.0f32; ow * oh * 3];
    let out_p = P(out.as_mut_ptr());
    let src_p = P(src.as_ptr() as *mut f32);
    run_tiles(ow, oh, tile, threads, |x0, y0, x1, y1| {
        for y in y0..y1 {
            for x in x0..x1 {
                for c in 0..3 {
                    let i = |xx: usize, yy: usize| src_p.get((yy * w + xx) * 3 + c);
                    out_p.set((y * ow + x) * 3 + c,
                        (i(2 * x, 2 * y) + i(2 * x + 1, 2 * y)
                            + i(2 * x, 2 * y + 1) + i(2 * x + 1, 2 * y + 1)) * 0.25);
                }
            }
        }
    });
    (out, ow, oh)
}

/// Bilinear upsample to (ow, oh) plus `add` (same size), mirroring
/// _upsample followed by the bloom chain's level addition.
fn upsample_add(src: &[f32], w: usize, h: usize, ow: usize, oh: usize,
                add: &[f32], tile: usize, threads: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; ow * oh * 3];
    let out_p = P(out.as_mut_ptr());
    let src_p = P(src.as_ptr() as *mut f32);
    let add_p = P(add.as_ptr() as *mut f32);
    run_tiles(ow, oh, tile, threads, |x0, y0, x1, y1| {
        for y in y0..y1 {
            let ys = (y as f32 + 0.5) / oh as f32 * h as f32 - 0.5;
            let y0i = ys.floor() as i32;
            let fy = ys - y0i as f32;
            let y0c = clamp(y0i as f32, 0.0, (h - 1) as f32) as usize;
            let y1c = clamp((y0i + 1) as f32, 0.0, (h - 1) as f32) as usize;
            for x in x0..x1 {
                let xs = (x as f32 + 0.5) / ow as f32 * w as f32 - 0.5;
                let x0i = xs.floor() as i32;
                let fx = xs - x0i as f32;
                let x0c = clamp(x0i as f32, 0.0, (w - 1) as f32) as usize;
                let x1c = clamp((x0i + 1) as f32, 0.0, (w - 1) as f32) as usize;
                for c in 0..3 {
                    let px = |xx: usize, yy: usize| src_p.get((yy * w + xx) * 3 + c);
                    let o = (y * ow + x) * 3 + c;
                    out_p.set(o,
                        (px(x0c, y0c) * (1.0 - fx) + px(x1c, y0c) * fx) * (1.0 - fy)
                            + (px(x0c, y1c) * (1.0 - fx) + px(x1c, y1c) * fx) * fy
                            + add_p.get(o));
                }
            }
        }
    });
    out
}

// ------------------------------------------------------------ main entry

/// Returns 0 on success, negative on bad arguments.
#[no_mangle]
pub extern "C" fn ashen_pbr_render(
    tris_ptr: *const f32, points_ptr: *const f32, kernel_ptr: *const f32,
    env_ptr: *const f32, mips_ptr: *const f32, irr_ptr: *const f32,
    lut_ptr: *const f32, params_ptr: *const f32, iparams_ptr: *const c_int,
    image_ptr: *mut u8, hdr_ptr: *mut f32, albedo_ptr: *mut f32,
    normal_ptr: *mut f32, depth_ptr: *mut f32, rough_ptr: *mut f32,
    metal_ptr: *mut f32, ssao_ptr: *mut f32, ssr_ptr: *mut f32,
    ssr_w_ptr: *mut f32, bloom_ptr: *mut f32, shadow_ptr: *mut f32,
    hdr_pre_ptr: *mut f32,
) -> c_int {
    if params_ptr.is_null() || iparams_ptr.is_null() || image_ptr.is_null() {
        return -1;
    }
    let pf = unsafe { std::slice::from_raw_parts(params_ptr, 40) };
    let pi = unsafe { std::slice::from_raw_parts(iparams_ptr, 40) };
    let (w, h) = (pi[0] as usize, pi[1] as usize);
    let n_tris = pi[2] as usize;
    let n_points = pi[3] as usize;
    if w == 0 || h == 0 { return -2; }
    let n_mips = pi[18] as usize;
    let mut mip_dims = Vec::with_capacity(n_mips);
    for i in 0..n_mips {
        mip_dims.push((pi[19 + 2 * i] as usize, pi[20 + 2 * i] as usize));
    }
    let threads = if pi[11] > 0 {
        pi[11] as usize
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    };
    let p = Params {
        threads,
        tile: if pi[12] > 0 { pi[12] as usize } else { 64 },
        shadows: pi[4] != 0, bloom: pi[5] != 0, ssao: pi[6] != 0,
        ssr: pi[7] != 0, background: pi[8] != 0, tonemap: pi[9],
        eye: [pf[0], pf[1], pf[2]], right: [pf[3], pf[4], pf[5]],
        up: [pf[6], pf[7], pf[8]], fwd: [pf[9], pf[10], pf[11]],
        tan_half: pf[12], aspect: pf[13], exposure: pf[14],
        fog_density: pf[15], ibl: pf[16], bloom_strength: pf[17],
        bloom_threshold: pf[18], ssao_strength: pf[19], ssao_radius: pf[20],
        light_dir: [pf[21], pf[22], pf[23]],
        light_radiance: [pf[24], pf[25], pf[26]],
        fog_colour: [pf[27], pf[28], pf[29]],
        env_w: pi[13] as usize, env_h: pi[14] as usize,
        irr_w: pi[15] as usize, irr_h: pi[16] as usize,
        lut_size: pi[17] as usize, mip_dims,
    };
    let npix = w * h;
    let tri_data: &[f32] = if n_tris > 0 {
        unsafe { std::slice::from_raw_parts(tris_ptr, n_tris * TRI_STRIDE) }
    } else { &[] };
    let point_data: &[f32] = if n_points > 0 {
        unsafe { std::slice::from_raw_parts(points_ptr, n_points * 8) }
    } else { &[] };
    let kernel: &[f32] = unsafe { std::slice::from_raw_parts(kernel_ptr, SSAO_SAMPLES * 3) };
    let env: &[f32] = unsafe { std::slice::from_raw_parts(env_ptr, p.env_w * p.env_h * 3) };
    let mut mip_offsets = Vec::with_capacity(n_mips);
    let mut mip_total = 0usize;
    for &(mw, mh) in &p.mip_dims { mip_offsets.push(mip_total); mip_total += mw * mh * 3; }
    let mips: &[f32] = unsafe { std::slice::from_raw_parts(mips_ptr, mip_total) };
    let irr: &[f32] = unsafe { std::slice::from_raw_parts(irr_ptr, p.irr_w * p.irr_h * 3) };
    let lut: &[f32] = unsafe { std::slice::from_raw_parts(lut_ptr, p.lut_size * p.lut_size * 2) };

    let mut tris: Vec<Tri> = Vec::with_capacity(n_tris);
    for i in 0..n_tris {
        let t = &tri_data[i * TRI_STRIDE..(i + 1) * TRI_STRIDE];
        tris.push(Tri {
            pos: [[t[0], t[1], t[2]], [t[6], t[7], t[8]], [t[12], t[13], t[14]]],
            nor: [[t[3], t[4], t[5]], [t[9], t[10], t[11]], [t[15], t[16], t[17]]],
            albedo: [t[18], t[19], t[20]], rough: t[21], metal: t[22],
            emissive: [t[23], t[24], t[25]],
        });
    }

    // output / g-buffer pointers
    let image = P(image_ptr);
    let hdr = P(hdr_ptr);
    let albedo = P(albedo_ptr);
    let normal = P(normal_ptr);
    let depth = P(depth_ptr);
    let rough = P(rough_ptr);
    let metal = P(metal_ptr);
    let ssao = P(ssao_ptr);
    let ssr_rgb = P(ssr_ptr);
    let ssr_w = P(ssr_w_ptr);
    let bloom_buf = P(bloom_ptr);
    let shadow = P(shadow_ptr);
    let hdr_pre = P(hdr_pre_ptr);
    // internal g-buffer
    let mut emissive_v = vec![0.0f32; npix * 3];
    let mut wpos_v = vec![0.0f32; npix * 3];
    let mut vpos_v = vec![0.0f32; npix * 3];
    let emissive = P(emissive_v.as_mut_ptr());
    let wpos = P(wpos_v.as_mut_ptr());
    let vpos = P(vpos_v.as_mut_ptr());

    run_tiles(w, h, p.tile, p.threads, |x0, y0, x1, y1| {
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                depth.set(i, f32::INFINITY);
                rough.set(i, 1.0);
                metal.set(i, 0.0);
                ssao.set(i, 1.0);
                ssr_w.set(i, 0.0);
                shadow.set(i, 1.0);
                albedo.set3(i, [0.0; 3]);
                normal.set3(i, [0.0; 3]);
                ssr_rgb.set3(i, [0.0; 3]);
                bloom_buf.set3(i, [0.0; 3]);
                hdr_pre.set3(i, [0.0; 3]);
            }
        }
    });

    // ---- shadow map (tile-parallel, height along light dir) ----
    let light_l = norm(p.light_dir);
    let mut shadow_depth: Vec<f32> = Vec::new();
    let (mut sh_right, mut sh_up, mut sh_extent) = ([0.0; 3], [0.0; 3], 1.0f32);
    let do_shadow = p.shadows && !tris.is_empty();
    if do_shadow {
        let mut r = cross(light_l, [0.0, 1.0, 0.0]);
        if len(r) < 1e-6 { r = cross(light_l, [1.0, 0.0, 0.0]); }
        sh_right = norm(r);
        sh_up = cross(sh_right, light_l);
        let mut ext = 0.0f32;
        for t in &tris {
            for v in &t.pos {
                ext = ext.max(dot(*v, sh_right).abs()).max(dot(*v, sh_up).abs());
            }
        }
        sh_extent = (ext.max(1.0) * 1.05).min(8.0);
        shadow_depth = vec![f32::NEG_INFINITY; SHADOW_SIZE * SHADOW_SIZE];
        // screen-space shadow triangles, binned into tiles in scene order
        struct STri { sx: [f32; 3], sy: [f32; 3], pz: [f32; 3], area: f32 }
        let mut stris: Vec<STri> = Vec::with_capacity(tris.len());
        for t in &tris {
            let mut sx = [0.0; 3]; let mut sy = [0.0; 3]; let mut pz = [0.0; 3];
            for k in 0..3 {
                let px = dot(t.pos[k], sh_right);
                let py = dot(t.pos[k], sh_up);
                pz[k] = dot(t.pos[k], light_l);
                sx[k] = (px / sh_extent * 0.5 + 0.5) * SHADOW_SIZE as f32;
                sy[k] = (0.5 - py / sh_extent * 0.5) * SHADOW_SIZE as f32;
            }
            let area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0]);
            if area.abs() >= 1e-9 { stris.push(STri { sx, sy, pz, area }); }
        }
        let tile = p.tile;
        let tiles_x = (SHADOW_SIZE + tile - 1) / tile;
        let tiles_y = (SHADOW_SIZE + tile - 1) / tile;
        let mut bins: Vec<Vec<u32>> = vec![Vec::new(); tiles_x * tiles_y];
        for (i, t) in stris.iter().enumerate() {
            let x0 = (t.sx[0].min(t.sx[1]).min(t.sx[2]).floor() as i32).max(0) as usize;
            let x1 = ((t.sx[0].max(t.sx[1]).max(t.sx[2]).floor() as i32 + 1)
                .min(SHADOW_SIZE as i32 - 1)).max(0) as usize;
            let y0 = (t.sy[0].min(t.sy[1]).min(t.sy[2]).floor() as i32).max(0) as usize;
            let y1 = ((t.sy[0].max(t.sy[1]).max(t.sy[2]).floor() as i32 + 1)
                .min(SHADOW_SIZE as i32 - 1)).max(0) as usize;
            if x1 < x0 || y1 < y0 { continue; }
            for ty in (y0 / tile)..=(y1 / tile) {
                for tx in (x0 / tile)..=(x1 / tile) {
                    bins[ty * tiles_x + tx].push(i as u32);
                }
            }
        }
        let sdepth = P(shadow_depth.as_mut_ptr());
        let bins_ref = &bins;
        let stris_ref = &stris;
        run_tiles(SHADOW_SIZE, SHADOW_SIZE, tile, p.threads, |x0, y0, x1, y1| {
            let bin = &bins_ref[(y0 / tile) * tiles_x + (x0 / tile)];
            for &ti in bin {
                let t = &stris_ref[ti as usize];
                let inv_area = 1.0 / t.area;
                let bx0 = x0.max((t.sx[0].min(t.sx[1]).min(t.sx[2]) as i32).max(0) as usize);
                let bx1 = x1.min(((t.sx[0].max(t.sx[1]).max(t.sx[2]) as i32 + 2)
                    .min(SHADOW_SIZE as i32)).max(0) as usize);
                let by0 = y0.max((t.sy[0].min(t.sy[1]).min(t.sy[2]) as i32).max(0) as usize);
                let by1 = y1.min(((t.sy[0].max(t.sy[1]).max(t.sy[2]) as i32 + 2)
                    .min(SHADOW_SIZE as i32)).max(0) as usize);
                for y in by0..by1 {
                    let gy = y as f32 + 0.5;
                    for x in bx0..bx1 {
                        let gx = x as f32 + 0.5;
                        let w0 = ((t.sx[1] - gx) * (t.sy[2] - gy)
                            - (t.sx[2] - gx) * (t.sy[1] - gy)) * inv_area;
                        let w1 = ((t.sx[2] - gx) * (t.sy[0] - gy)
                            - (t.sx[0] - gx) * (t.sy[2] - gy)) * inv_area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 { continue; }
                        let hgt = w0 * t.pz[0] + w1 * t.pz[1] + w2 * t.pz[2];
                        let i = y * SHADOW_SIZE + x;
                        if hgt > sdepth.get(i) { sdepth.set(i, hgt); }
                    }
                }
            }
        });
    }

    // ---- G-buffer rasterization (tile-parallel) ----
    {
        // near-plane clip + project every triangle once, in scene order
        let mut ctris: Vec<ClipTri> = Vec::with_capacity(tris.len());
        for (ti, t) in tris.iter().enumerate() {
            // vertex = [vx, vy, vz, pos3, nor3]
            let mut poly: Vec<[f32; 9]> = Vec::with_capacity(3);
            for k in 0..3 {
                let rel = sub(t.pos[k], p.eye);
                poly.push([dot(rel, p.right), dot(rel, p.up), dot(rel, p.fwd),
                           t.pos[k][0], t.pos[k][1], t.pos[k][2],
                           t.nor[k][0], t.nor[k][1], t.nor[k][2]]);
            }
            let mut clipped: Vec<[f32; 9]> = Vec::with_capacity(4);
            for k in 0..3 {
                let cur = poly[k];
                let nxt = poly[(k + 1) % 3];
                if cur[2] >= 0.05 { clipped.push(cur); }
                if (cur[2] >= 0.05) != (nxt[2] >= 0.05) {
                    let tt = (0.05 - cur[2]) / (nxt[2] - cur[2]);
                    let mut v = [0.0f32; 9];
                    for c in 0..9 { v[c] = cur[c] + (nxt[c] - cur[c]) * tt; }
                    clipped.push(v);
                }
            }
            if clipped.len() < 3 { continue; }
            for k in 1..clipped.len() - 1 {
                let verts = [clipped[0], clipped[k], clipped[k + 1]];
                let mut ct = ClipTri {
                    view: [[0.0; 3]; 3], pos: [[0.0; 3]; 3], nor: [[0.0; 3]; 3],
                    tri: ti, sx: [0.0; 3], sy: [0.0; 3], area: 0.0,
                };
                for v in 0..3 {
                    ct.view[v] = [verts[v][0], verts[v][1], verts[v][2]];
                    ct.pos[v] = [verts[v][3], verts[v][4], verts[v][5]];
                    ct.nor[v] = [verts[v][6], verts[v][7], verts[v][8]];
                    let z = verts[v][2];
                    ct.sx[v] = (verts[v][0] / (z * p.tan_half * p.aspect) * 0.5 + 0.5)
                        * w as f32;
                    ct.sy[v] = (0.5 - verts[v][1] / (z * p.tan_half) * 0.5) * h as f32;
                }
                ct.area = (ct.sx[1] - ct.sx[0]) * (ct.sy[2] - ct.sy[0])
                    - (ct.sx[2] - ct.sx[0]) * (ct.sy[1] - ct.sy[0]);
                // glTF CCW front face = negative signed screen area
                // (sy grows downward); positive area is a backface.
                if ct.area < 0.0 { ctris.push(ct); }
            }
        }
        let tile = p.tile;
        let tiles_x = (w + tile - 1) / tile;
        let tiles_y = (h + tile - 1) / tile;
        let mut bins: Vec<Vec<u32>> = vec![Vec::new(); tiles_x * tiles_y];
        for (i, t) in ctris.iter().enumerate() {
            let x0 = (t.sx[0].min(t.sx[1]).min(t.sx[2]) as i32).max(0);
            let x1 = (t.sx[0].max(t.sx[1]).max(t.sx[2]) as i32 + 1).min(w as i32 - 1);
            let y0 = (t.sy[0].min(t.sy[1]).min(t.sy[2]) as i32).max(0);
            let y1 = (t.sy[0].max(t.sy[1]).max(t.sy[2]) as i32 + 1).min(h as i32 - 1);
            if x1 < x0 || y1 < y0 { continue; }
            for ty in (y0 as usize / tile)..=(y1 as usize / tile) {
                for tx in (x0 as usize / tile)..=(x1 as usize / tile) {
                    bins[ty * tiles_x + tx].push(i as u32);
                }
            }
        }
        let bins_ref = &bins;
        let ctris_ref = &ctris;
        let tris_ref = &tris;
        run_tiles(w, h, tile, p.threads, |x0, y0, x1, y1| {
            let bin = &bins_ref[(y0 / tile) * tiles_x + (x0 / tile)];
            for &ti in bin {
                let t = &ctris_ref[ti as usize];
                let mat = &tris_ref[t.tri];
                let inv_area = 1.0 / t.area;
                let bx0 = x0.max((t.sx[0].min(t.sx[1]).min(t.sx[2]) as i32).max(0) as usize);
                let bx1 = x1.min(((t.sx[0].max(t.sx[1]).max(t.sx[2]) as i32 + 2)
                    .min(w as i32)).max(0) as usize);
                let by0 = y0.max((t.sy[0].min(t.sy[1]).min(t.sy[2]) as i32).max(0) as usize);
                let by1 = y1.min(((t.sy[0].max(t.sy[1]).max(t.sy[2]) as i32 + 2)
                    .min(h as i32)).max(0) as usize);
                let inv_z = [1.0 / t.view[0][2], 1.0 / t.view[1][2], 1.0 / t.view[2][2]];
                for y in by0..by1 {
                    let gy = y as f32 + 0.5;
                    for x in bx0..bx1 {
                        let gx = x as f32 + 0.5;
                        let w0 = ((t.sx[1] - gx) * (t.sy[2] - gy)
                            - (t.sx[2] - gx) * (t.sy[1] - gy)) * inv_area;
                        let w1 = ((t.sx[2] - gx) * (t.sy[0] - gy)
                            - (t.sx[0] - gx) * (t.sy[2] - gy)) * inv_area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 { continue; }
                        let iz = w0 * inv_z[0] + w1 * inv_z[1] + w2 * inv_z[2];
                        let frag_z = 1.0 / iz.max(1e-9);
                        let i = y * w + x;
                        if frag_z >= depth.get(i) { continue; }
                        let bary = [w0 * inv_z[0] * frag_z,
                                    w1 * inv_z[1] * frag_z,
                                    w2 * inv_z[2] * frag_z];
                        let mut pp = [0.0f32; 3];
                        let mut nn = [0.0f32; 3];
                        for c in 0..3 {
                            pp[c] = bary[0] * t.pos[0][c] + bary[1] * t.pos[1][c]
                                + bary[2] * t.pos[2][c];
                            nn[c] = bary[0] * t.nor[0][c] + bary[1] * t.nor[1][c]
                                + bary[2] * t.nor[2][c];
                        }
                        depth.set(i, frag_z);
                        albedo.set3(i, mat.albedo);
                        normal.set3(i, norm_floor(nn));
                        rough.set(i, mat.rough);
                        metal.set(i, mat.metal);
                        emissive.set3(i, mat.emissive);
                        wpos.set3(i, pp);
                        vpos.set3(i, [
                            bary[0] * t.view[0][0] + bary[1] * t.view[1][0]
                                + bary[2] * t.view[2][0],
                            bary[0] * t.view[0][1] + bary[1] * t.view[1][1]
                                + bary[2] * t.view[2][1],
                            frag_z,
                        ]);
                    }
                }
            }
        });
    }

    // ---- SSAO ----
    if p.ssao {
        let radius = p.ssao_radius;
        run_tiles(w, h, p.tile, p.threads, |x0, y0, x1, y1| {
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    let d = depth.get(i);
                    let n = normal.get3(i);
                    let vn = [dot(n, p.right), dot(n, p.up), dot(n, p.fwd)];
                    let tangent = if vn[1].abs() < 0.999 { [0.0, 1.0, 0.0] }
                                  else { [1.0, 0.0, 0.0] };
                    let mut t = sub(tangent, mul(vn, dot(tangent, vn)));
                    t = norm_floor(t);
                    let mut b = cross(vn, t);
                    // per-pixel kernel rotation (integer hash, as Python)
                    let hash = ((x as i64 * 73856093) ^ (y as i64 * 19349663)) % 628;
                    let ang = hash as f32 / 100.0;
                    let (ca, sa) = (ang.cos(), ang.sin());
                    let t2 = add(mul(t, ca), mul(b, sa));
                    let b2 = sub(mul(b, ca), mul(t, sa));
                    t = t2; b = b2;
                    let vp = vpos.get3(i);
                    let safe_vp = if d.is_finite() { vp } else { [0.0, 0.0, 10.0] };
                    let mut occlusion = 0.0f32;
                    for k in 0..SSAO_SAMPLES {
                        let kk = [kernel[k * 3], kernel[k * 3 + 1], kernel[k * 3 + 2]];
                        let sp = add(safe_vp,
                            mul(add(add(mul(t, kk[0]), mul(b, kk[1])), mul(vn, kk[2])),
                                radius));
                        let inv_z = 1.0 / sp[2];
                        let sx = (sp[0] * inv_z / (p.tan_half * p.aspect) * 0.5 + 0.5)
                            * w as f32;
                        let sy = (0.5 - sp[1] * inv_z / p.tan_half * 0.5) * h as f32;
                        let ix = clamp(sx.trunc(), 0.0, (w - 1) as f32) as usize;
                        let iy = clamp(sy.trunc(), 0.0, (h - 1) as f32) as usize;
                        let sample_depth = depth.get(iy * w + ix);
                        let in_frame = sx >= 0.0 && sx < w as f32
                            && sy >= 0.0 && sy < h as f32 && sp[2] > 0.0;
                        let range_check = (vp[2] - sample_depth).abs() < radius * 2.5;
                        if in_frame && range_check && sample_depth < sp[2] - SSAO_BIAS {
                            // facing test only for would-be occluders
                            let occ_dir = norm_floor(sub(vpos.get3(iy * w + ix), safe_vp));
                            if dot(occ_dir, vn) > 0.02 { occlusion += 1.0; }
                        }
                    }
                    let ao = 1.0 - p.ssao_strength * occlusion / SSAO_SAMPLES as f32;
                    ssao.set(i, if d.is_finite() { ao } else { 1.0 });
                }
            }
        });
        let mut blurred = vec![0.0f32; npix];
        box_blur(ssao, P(blurred.as_mut_ptr()), w, h, 1, 2, p.tile, p.threads);
        run_tiles(w, h, p.tile, p.threads, |x0, y0, x1, y1| {
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    ssao.set(i, clamp(blurred[i], 0.0, 1.0));
                }
            }
        });
    }

    // ---- direct GGX + IBL + background (tile-parallel) ----
    {
        let shadow_depth_ref = &shadow_depth;
        run_tiles(w, h, p.tile, p.threads, |x0, y0, x1, y1| {
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    let d = depth.get(i);
                    let hit = d.is_finite();
                    let n = normal.get3(i);
                    let alb = albedo.get3(i);
                    let wp = wpos.get3(i);
                    let rough_c = clamp(rough.get(i), 0.03, 1.0);
                    let met = metal.get(i);
                    // shadow factor (all pixels, as the Python pass)
                    let mut shadow_f = 1.0f32;
                    if do_shadow {
                        let biased = add(wp, mul(n, 0.04));
                        let px = dot(biased, sh_right);
                        let py = dot(biased, sh_up);
                        let pz = dot(biased, light_l);
                        let sx = (px / sh_extent * 0.5 + 0.5) * SHADOW_SIZE as f32;
                        let sy = (0.5 - py / sh_extent * 0.5) * SHADOW_SIZE as f32;
                        let mut lit = 0.0f32;
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                let ix = clamp((sx + dx as f32).trunc(), 0.0,
                                               (SHADOW_SIZE - 1) as f32) as usize;
                                let iy = clamp((sy + dy as f32).trunc(), 0.0,
                                               (SHADOW_SIZE - 1) as f32) as usize;
                                if pz >= shadow_depth_ref[iy * SHADOW_SIZE + ix] - 0.02 {
                                    lit += 1.0;
                                }
                            }
                        }
                        shadow_f = lit / 9.0;
                        // outside the shadow camera there is no occluder
                        // data: lit, not clamped-edge shadow (matches
                        // pbr_raster._shadow_factor; dark band on large
                        // ground planes otherwise)
                        if px.abs() > sh_extent || py.abs() > sh_extent {
                            shadow_f = 1.0;
                        }
                    }
                    shadow.set(i, shadow_f);
                    if !hit {
                        if p.background {
                            let ndc_x = (x as f32 + 0.5) / w as f32 * 2.0 - 1.0;
                            let ndc_y = 1.0 - (y as f32 + 0.5) / h as f32 * 2.0;
                            let dir = norm(add(add(
                                mul(p.right, ndc_x * p.tan_half * p.aspect),
                                mul(p.up, ndc_y * p.tan_half)), p.fwd));
                            hdr_pre.set3(i, sample_equirect(env, p.env_w, p.env_h, dir));
                        }
                        continue;
                    }
                    let v = norm_floor(sub(p.eye, wp));
                    let ndotv = clamp(dot(n, v), 0.0, 1.0);
                    let f0 = [0.04 * (1.0 - met) + alb[0] * met,
                              0.04 * (1.0 - met) + alb[1] * met,
                              0.04 * (1.0 - met) + alb[2] * met];
                    let mut hdr_px = [0.0f32; 3];
                    // directional + point lights
                    for li in 0..(1 + n_points) {
                        let (ldir, radiance, atten) = if li == 0 {
                            (light_l, p.light_radiance, shadow_f)
                        } else {
                            let q = &point_data[(li - 1) * 8..(li - 1) * 8 + 8];
                            let to_l = sub([q[0], q[1], q[2]], wp);
                            let dist = len(to_l);
                            let denom = (dist * dist).max(0.01);
                            (mul(to_l, 1.0 / dist.max(1e-6)),
                             [q[3] * q[6] / denom, q[4] * q[6] / denom,
                              q[5] * q[6] / denom],
                             1.0)
                        };
                        let hv = norm_floor(add(ldir, v));
                        let ndotl = clamp(dot(n, ldir), 0.0, 1.0);
                        let ndoth = clamp(dot(n, hv), 0.0, 1.0);
                        let vdoth = clamp(dot(v, hv), 0.0, 1.0);
                        let dd = ggx_d(ndoth, rough_c);
                        let g = schlick_ggx(ndotv, rough_c)
                            * schlick_ggx(ndotl, rough_c);
                        let f = fresnel(vdoth, f0);
                        let denom = (4.0 * ndotv * ndotl).max(1e-3);
                        for c in 0..3 {
                            let spec = (dd * g * f[c] / denom).min(40.0);
                            let kd = (1.0 - f[c]) * (1.0 - met);
                            let diffuse = kd * alb[c] / std::f32::consts::PI;
                            hdr_px[c] += (diffuse + spec) * radiance[c]
                                * ndotl * atten;
                        }
                    }
                    // IBL split-sum
                    let refl_dir = sub(mul(n, 2.0 * dot(n, v)), v);
                    let prefiltered = sample_prefiltered(
                        mips, &p.mip_dims, &mip_offsets, refl_dir, rough_c);
                    let lut_ab = sample_lut(lut, p.lut_size, ndotv, rough_c);
                    let f_ibl = fresnel_roughness(ndotv, f0, rough_c);
                    let irradiance = sample_equirect(irr, p.irr_w, p.irr_h, n);
                    let ao = ssao.get(i);
                    for c in 0..3 {
                        let spec_ibl = prefiltered[c]
                            * (f_ibl[c] * lut_ab[0] + lut_ab[1]);
                        let kd_ibl = (1.0 - f_ibl[c]) * (1.0 - met);
                        let diffuse_ibl = kd_ibl * alb[c] * irradiance[c]
                            / std::f32::consts::PI;
                        hdr_px[c] += (diffuse_ibl + spec_ibl) * p.ibl * ao;
                    }
                    hdr_px = add(hdr_px, emissive.get3(i));
                    hdr_pre.set3(i, hdr_px);
                }
            }
        });
    }

    // ---- SSR ----
    if p.ssr {
        // roughness-blurred copy of the pre-SSR HDR
        let mut blurred = vec![0.0f32; npix * 3];
        box_blur(hdr_pre, P(blurred.as_mut_ptr()), w, h, 3, 3, p.tile, p.threads);
        let blurred_ref = &blurred;
        run_tiles(w, h, p.tile, p.threads, |x0, y0, x1, y1| {
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    let d = depth.get(i);
                    let rough_raw = rough.get(i);
                    let n = normal.get3(i);
                    let vn = [dot(n, p.right), dot(n, p.up), dot(n, p.fwd)];
                    let vp = vpos.get3(i);
                    let view_dir = norm_floor(vp);
                    let refl = sub(view_dir, mul(vn, 2.0 * dot(view_dir, vn)));
                    let active = d.is_finite() && rough_raw < 0.65 && refl[2] > -0.05;
                    if !active { continue; }
                    let mut pos = vp;
                    let mut step = 0.06 + rough_raw * 0.05;
                    let mut travelled = 0.0f32;
                    let mut hit_uv: Option<(f32, f32)> = None;
                    let mut hit_dist = f32::INFINITY;
                    for _ in 0..56 {
                        let prev = pos;
                        pos = add(pos, mul(refl, step));
                        travelled += step;
                        step *= 1.12;
                        let sx = (pos[0] / (pos[2] * p.tan_half * p.aspect) * 0.5 + 0.5)
                            * w as f32;
                        let sy = (0.5 - pos[1] / (pos[2] * p.tan_half) * 0.5) * h as f32;
                        let ix = clamp(sx.trunc(), 0.0, (w - 1) as f32) as usize;
                        let iy = clamp(sy.trunc(), 0.0, (h - 1) as f32) as usize;
                        let scene_z = depth.get(iy * w + ix);
                        let crossed = pos[2] > scene_z
                            && pos[2] - scene_z < 0.35
                            && scene_z.is_finite()
                            && sx >= 0.0 && sx < w as f32
                            && sy >= 0.0 && sy < h as f32;
                        if crossed {
                            let (mut lo, mut hi) = (prev, pos);
                            for _ in 0..5 {
                                let mid = mul(add(lo, hi), 0.5);
                                let mx = (mid[0] / (mid[2] * p.tan_half * p.aspect)
                                    * 0.5 + 0.5) * w as f32;
                                let my = (0.5 - mid[1] / (mid[2] * p.tan_half) * 0.5)
                                    * h as f32;
                                let mz = depth.get(
                                    clamp(my.trunc(), 0.0, (h - 1) as f32) as usize * w
                                        + clamp(mx.trunc(), 0.0, (w - 1) as f32) as usize);
                                if mid[2] > mz { hi = mid; } else { lo = mid; }
                            }
                            let fx = (hi[0] / (hi[2] * p.tan_half * p.aspect) * 0.5 + 0.5)
                                * w as f32;
                            let fy = (0.5 - hi[1] / (hi[2] * p.tan_half) * 0.5) * h as f32;
                            hit_uv = Some((fx, fy));
                            hit_dist = travelled;
                            break;
                        }
                        if travelled > 14.0 { break; }
                    }
                    if let Some((hu, hv)) = hit_uv {
                        let hx = clamp(hu.trunc(), 0.0, (w - 1) as f32) as usize;
                        let hy = clamp(hv.trunc(), 0.0, (h - 1) as f32) as usize;
                        let hi_px = hy * w + hx;
                        let mixr = clamp(rough_raw * 2.2, 0.0, 1.0);
                        let sharp = hdr_pre.get3(hi_px);
                        let mut col = [0.0f32; 3];
                        for c in 0..3 {
                            col[c] = sharp[c] * (1.0 - mixr)
                                + blurred_ref[hi_px * 3 + c] * mixr;
                        }
                        let edge = clamp(
                            hu.min(w as f32 - hu).min(hv).min(h as f32 - hv)
                                / (0.12 * w as f32), 0.0, 1.0);
                        let fade = edge * clamp(1.0 - hit_dist / 14.0, 0.0, 1.0);
                        let ndotv = clamp(-dot(view_dir, vn), 0.0, 1.0);
                        let fres = 0.04 + 0.96 * (1.0 - ndotv).powi(5);
                        let wgt = fade * (1.0 - rough_raw).powf(1.5)
                            * clamp(fres * 2.2, 0.08, 1.0);
                        ssr_rgb.set3(i, col);
                        ssr_w.set(i, wgt);
                    }
                }
            }
        });
        // composite: hdr = hdr*(1-w*0.85) + ssr*w
        run_tiles(w, h, p.tile, p.threads, |x0, y0, x1, y1| {
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    let wgt = ssr_w.get(i);
                    if wgt != 0.0 {
                        let base = hdr_pre.get3(i);
                        let refl = ssr_rgb.get3(i);
                        hdr_pre.set3(i, [
                            base[0] * (1.0 - wgt * 0.85) + refl[0] * wgt,
                            base[1] * (1.0 - wgt * 0.85) + refl[1] * wgt,
                            base[2] * (1.0 - wgt * 0.85) + refl[2] * wgt,
                        ]);
                    }
                }
            }
        });
    }

    // ---- fog ----
    if p.fog_density > 0.0 {
        run_tiles(w, h, p.tile, p.threads, |x0, y0, x1, y1| {
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    let d = depth.get(i);
                    let dist = if d.is_finite() { d } else { 60.0 };
                    let f = 1.0 - (-p.fog_density * dist).exp();
                    let base = hdr_pre.get3(i);
                    hdr_pre.set3(i, [
                        base[0] * (1.0 - f) + p.fog_colour[0] * f,
                        base[1] * (1.0 - f) + p.fog_colour[1] * f,
                        base[2] * (1.0 - f) + p.fog_colour[2] * f,
                    ]);
                }
            }
        });
    }

    // ---- bloom (soft-knee threshold + mip chain) ----
    if p.bloom {
        let threshold = p.bloom_threshold;
        let knee = threshold * 0.5;
        let mut bright = vec![0.0f32; npix * 3];
        {
            let bright_p = P(bright.as_mut_ptr());
            run_tiles(w, h, p.tile, p.threads, |x0, y0, x1, y1| {
                for y in y0..y1 {
                    for x in x0..x1 {
                        let i = y * w + x;
                        let c = hdr_pre.get3(i);
                        let lum = c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
                        let soft = clamp(lum - threshold + knee, 0.0, 2.0 * knee);
                        let soft = soft * soft / (4.0 * knee + 1e-6);
                        let weight = soft.max(lum - threshold) / lum.max(1e-6);
                        bright_p.set3(i, mul(c, clamp(weight, 0.0, 1.0)));
                    }
                }
            });
        }
        let mut chain: Vec<(Vec<f32>, usize, usize)> = vec![(bright, w, h)];
        for _ in 0..5 {
            let (lw, lh) = (chain.last().unwrap().1, chain.last().unwrap().2);
            if lw.min(lh) < 4 { break; }
            let (down, dw, dh) = downsample(&chain.last().unwrap().0, lw, lh, p.tile, p.threads);
            let mut blurred = vec![0.0f32; dw * dh * 3];
            box_blur(P(down.as_ptr() as *mut f32), P(blurred.as_mut_ptr()),
                     dw, dh, 3, 1, p.tile, p.threads);
            chain.push((blurred, dw, dh));
        }
        let (mut acc, mut aw, mut ah) = chain.pop().unwrap();
        while let Some((lvl, lw, lh)) = chain.pop() {
            acc = upsample_add(&acc, aw, ah, lw, lh, &lvl, p.tile, p.threads);
            aw = lw; ah = lh;
        }
        debug_assert_eq!((aw, ah), (w, h));
        run_tiles(w, h, p.tile, p.threads, |x0, y0, x1, y1| {
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    bloom_buf.set3(i, [
                        acc[i * 3] * p.bloom_strength,
                        acc[i * 3 + 1] * p.bloom_strength,
                        acc[i * 3 + 2] * p.bloom_strength,
                    ]);
                }
            }
        });
    }

    // ---- final HDR + tonemap + sRGB; roughness pass is the clipped one ----
    run_tiles(w, h, p.tile, p.threads, |x0, y0, x1, y1| {
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                rough.set(i, clamp(rough.get(i), 0.03, 1.0));
                let base = hdr_pre.get3(i);
                let bl = bloom_buf.get3(i);
                let fin = add(base, bl);
                hdr.set3(i, fin);
                for c in 0..3 {
                    let exposed = fin[c] * p.exposure;
                    let ldr = match p.tonemap {
                        1 => exposed / (1.0 + exposed),
                        2 => clamp(exposed, 0.0, 1.0),
                        _ => {
                            let x = exposed.max(0.0);
                            clamp((x * (2.51 * x + 0.03))
                                / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
                        }
                    };
                    let srgb = if ldr <= 0.0031308 {
                        ldr * 12.92
                    } else {
                        1.055 * ldr.powf(1.0 / 2.4) - 0.055
                    };
                    image.set(i * 3 + c, clamp(srgb * 255.0 + 0.5, 0.0, 255.0) as u8);
                }
            }
        }
    });
    0
}

/// ABI sanity export: returns TRI_STRIDE.
#[no_mangle]
pub extern "C" fn ashen_pbr_tri_stride() -> c_int { TRI_STRIDE as c_int }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brdf_sane() {
        assert!(ggx_d(1.0, 0.1) > ggx_d(1.0, 0.9));
        assert!((fresnel(1.0, [0.04; 3])[0] - 0.04).abs() < 1e-6);
        assert!((fresnel(0.0, [0.04; 3])[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn equirect_centre() {
        // 4x2 image, all texels distinct reds; dir +x -> u=0.5, +y -> v=0
        let mut img = vec![0.0f32; 4 * 2 * 3];
        for i in 0..8 { img[i * 3] = i as f32; }
        let c = sample_equirect(&img, 4, 2, [1.0, 0.0, 0.0]);
        assert!(c[0] > 3.0 && c[0] < 7.0);
    }
}
