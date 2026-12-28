//! Wave28 incremental 4K (A18-4): fused dirty-tile update.
//!
//! Wave27 path per frame: allocate a fresh 24.9 MB output, memcpy the
//! whole previous frame into it, scalar-scan every tile comparing the
//! half-res render against a 2x2 average of the native frame
//! (recomputed per pixel), bilinear-upscale changed tiles, then a
//! separate full-frame rgb24->yuv420p pass (12.4 MB out) on the
//! writer thread.
//!
//! Wave28 keeps three persistent buffers -- native RGB, the half-res
//! frame those pixels came from (`prev_half`), and native YUV420p --
//! and updates all three in place, touching only dirty 32x32 tiles:
//!   * decision is `|src_half - prev_half|` (exact last half frame,
//!     no per-pixel 2x2 averaging of the native frame), early-exit;
//!   * unchanged tiles are not read from / written to native RGB or
//!     YUV at all (no full-frame copy, no allocation);
//!   * changed tiles are bilinear-upscaled (same integer separable
//!     weights as wave27) into native RGB, copied into `prev_half`,
//!     and converted to YUV420p (same BT.709 limited fixed-point
//!     coefficients as wave26) in the same pass, so the encoder
//!     receives YUV with no separate conversion pass.
//! Row bands (whole tile rows) split across scoped std threads.
//!
//! C ABI (ctypes, no PyO3): returns changed-tile count (>= 0), -1 on
//! bad args. Width must be a multiple of 32, height even.

use std::os::raw::c_int;
use std::slice;

const TILE: usize = 32;

#[inline]
fn blend(a: u8, b: u8) -> u8 {
    // 0.75*a + 0.25*b, rounded (identical to wave27)
    ((a as u32 * 3 + b as u32 + 2) >> 2) as u8
}

#[inline]
fn clamp(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

// BT.709 limited, identical fixed-point to wave26_rust_yuv.
#[inline]
fn y_of(r: i32, g: i32, b: i32) -> u8 {
    clamp(16 + ((2991 * r + 10064 * g + 1016 * b + 8192) >> 14))
}
#[inline]
fn u_of(r: i32, g: i32, b: i32) -> u8 {
    clamp(128 + ((-1649 * r - 5547 * g + 7196 * b + 8192) >> 14))
}
#[inline]
fn v_of(r: i32, g: i32, b: i32) -> u8 {
    clamp(128 + ((7196 * r - 6536 * g - 660 * b + 8192) >> 14))
}

/// Split `buf` into consecutive chunks of `sizes` bytes each.
fn split_sizes<'a>(mut buf: &'a mut [u8], sizes: &[usize]) -> Vec<&'a mut [u8]> {
    let mut out = Vec::with_capacity(sizes.len());
    for &n in sizes {
        let (head, tail) = buf.split_at_mut(n);
        out.push(head);
        buf = tail;
    }
    out
}

/// Band row counts: whole tile rows, as even as possible.
fn band_rows(h: usize, threads: usize) -> Vec<usize> {
    let tile_rows = (h + TILE - 1) / TILE;
    let n = threads.max(1).min(tile_rows).max(1);
    let mut rows = Vec::with_capacity(n);
    let mut done = 0usize;
    for i in 0..n {
        let take_tiles = (tile_rows - done / TILE + (n - i - 1)) / (n - i);
        let take = (take_tiles * TILE).min(h - done);
        rows.push(take);
        done += take;
    }
    rows
}

struct Band<'a> {
    rgb: &'a mut [u8],  // rows x w x 3
    half: &'a mut [u8], // rows/2 x w/2 x 3
    y: &'a mut [u8],    // rows x w
    u: &'a mut [u8],    // rows/2 x w/2
    v: &'a mut [u8],
    y0: usize,
    rows: usize,
}

fn make_bands<'a>(
    rgb: &'a mut [u8],
    half: &'a mut [u8],
    yuv: &'a mut [u8],
    w: usize,
    h: usize,
    threads: usize,
) -> Vec<Band<'a>> {
    let rows_list = band_rows(h, threads);
    let (y_plane, rest) = yuv.split_at_mut(w * h);
    let (u_plane, v_plane) = rest.split_at_mut(w * h / 4);
    let rgb_sizes: Vec<usize> = rows_list.iter().map(|r| r * w * 3).collect();
    let half_sizes: Vec<usize> = rows_list.iter().map(|r| (r / 2) * (w / 2) * 3).collect();
    let y_sizes: Vec<usize> = rows_list.iter().map(|r| r * w).collect();
    let c_sizes: Vec<usize> = rows_list.iter().map(|r| (r / 2) * (w / 2)).collect();
    let rgbs = split_sizes(rgb, &rgb_sizes);
    let halfs = split_sizes(half, &half_sizes);
    let ys = split_sizes(y_plane, &y_sizes);
    let us = split_sizes(u_plane, &c_sizes);
    let vs = split_sizes(v_plane, &c_sizes);
    let mut bands = Vec::with_capacity(rows_list.len());
    let mut y0 = 0usize;
    for ((((rgb, half), y), u), v) in rgbs
        .into_iter()
        .zip(halfs)
        .zip(ys)
        .zip(us)
        .zip(vs)
    {
        let rows = rows_list[bands.len()];
        bands.push(Band { rgb, half, y, u, v, y0, rows });
        y0 += rows;
    }
    bands
}

/// Convert one RGB tile (already written into band.rgb) to band YUV.
fn tile_to_yuv(band: &mut Band, w: usize, tx: usize, ty: usize, tile_rows: usize) {
    let cw = w / 2;
    for ry in 0..tile_rows {
        let row = ty * TILE + ry;
        let src = &band.rgb[row * w * 3 + tx * TILE * 3..row * w * 3 + (tx + 1) * TILE * 3];
        let dst = &mut band.y[row * w + tx * TILE..row * w + (tx + 1) * TILE];
        for x in 0..TILE {
            let i = x * 3;
            dst[x] = y_of(src[i] as i32, src[i + 1] as i32, src[i + 2] as i32);
        }
        if ry % 2 == 0 {
            let crow = row / 2;
            let next_off = (row + 1) * w * 3 + tx * TILE * 3;
            for cx in 0..TILE / 2 {
                let i = cx * 6;
                let (mut r, mut g, mut b) = (2i32, 2i32, 2i32);
                for (off, j) in [(row * w * 3 + tx * TILE * 3, i),
                                 (row * w * 3 + tx * TILE * 3, i + 3),
                                 (next_off, i), (next_off, i + 3)] {
                    r += band.rgb[off + j] as i32;
                    g += band.rgb[off + j + 1] as i32;
                    b += band.rgb[off + j + 2] as i32;
                }
                band.u[crow * cw + tx * (TILE / 2) + cx] = u_of(r >> 2, g >> 2, b >> 2);
                band.v[crow * cw + tx * (TILE / 2) + cx] = v_of(r >> 2, g >> 2, b >> 2);
            }
        }
    }
}

fn init_band(band: &mut Band, w: usize) {
    // prev_half := box downsample of native RGB; YUV := full convert.
    let sw = w / 2;
    for sy in 0..band.rows / 2 {
        for sx in 0..sw {
            let o = (sy * sw + sx) * 3;
            for c in 0..3 {
                let s = band.rgb[((sy * 2) * w + sx * 2) * 3 + c] as u32
                    + band.rgb[((sy * 2) * w + sx * 2 + 1) * 3 + c] as u32
                    + band.rgb[((sy * 2 + 1) * w + sx * 2) * 3 + c] as u32
                    + band.rgb[((sy * 2 + 1) * w + sx * 2 + 1) * 3 + c] as u32;
                band.half[o + c] = ((s + 2) >> 2) as u8;
            }
        }
    }
    let tiles_y = (band.rows + TILE - 1) / TILE;
    for ty in 0..tiles_y {
        let tile_rows = TILE.min(band.rows - ty * TILE);
        for tx in 0..w / TILE {
            tile_to_yuv(band, w, tx, ty, tile_rows);
        }
    }
}

fn update_band(band: &mut Band, src: &[u8], w: usize, h: usize, thr: i32) -> i32 {
    let sw = w / 2;
    let sh = h / 2;
    let tiles_y = (band.rows + TILE - 1) / TILE;
    let mut changed = 0i32;
    for ty in 0..tiles_y {
        let tile_rows = TILE.min(band.rows - ty * TILE);
        let half_rows = tile_rows / 2;
        for tx in 0..w / TILE {
            // Decision: |src - prev_half| over the 16 x half_rows tile.
            let mut dirty = false;
            'scan: for sy in 0..half_rows {
                let src_off = ((band.y0 / 2 + ty * (TILE / 2) + sy) * sw + tx * (TILE / 2)) * 3;
                let half_off = ((ty * (TILE / 2) + sy) * sw + tx * (TILE / 2)) * 3;
                let srow = &src[src_off..src_off + (TILE / 2) * 3];
                let hrow = &band.half[half_off..half_off + (TILE / 2) * 3];
                for i in 0..(TILE / 2) * 3 {
                    if (srow[i] as i32 - hrow[i] as i32).abs() > thr {
                        dirty = true;
                        break 'scan;
                    }
                }
            }
            if !dirty {
                continue;
            }
            changed += 1;
            // Bilinear 2x upscale into native RGB in place (wave27 weights).
            for ry in 0..tile_rows {
                let y = band.y0 + ty * TILE + ry;
                let j = y / 2;
                let (ya, yb) = if y % 2 == 0 {
                    (j.saturating_sub(1), j)
                } else {
                    (j, (j + 1).min(sh - 1))
                };
                let row_off = (ty * TILE + ry) * w * 3 + tx * TILE * 3;
                for rx in 0..TILE {
                    let x = tx * TILE + rx;
                    let i = x / 2;
                    let (xa, xb) = if x % 2 == 0 {
                        (i.saturating_sub(1), i)
                    } else {
                        (i, (i + 1).min(sw - 1))
                    };
                    let o = row_off + rx * 3;
                    for c in 0..3 {
                        let top = blend(src[(ya * sw + xb) * 3 + c],
                                        src[(ya * sw + xa) * 3 + c]);
                        let bot = blend(src[(yb * sw + xb) * 3 + c],
                                        src[(yb * sw + xa) * 3 + c]);
                        band.rgb[o + c] = if y % 2 == 0 {
                            blend(bot, top)
                        } else {
                            blend(top, bot)
                        };
                    }
                }
            }
            // prev_half := src tile (exact, for the next decision).
            for sy in 0..half_rows {
                let src_off = ((band.y0 / 2 + ty * (TILE / 2) + sy) * sw + tx * (TILE / 2)) * 3;
                let half_off = ((ty * (TILE / 2) + sy) * sw + tx * (TILE / 2)) * 3;
                band.half[half_off..half_off + (TILE / 2) * 3]
                    .copy_from_slice(&src[src_off..src_off + (TILE / 2) * 3]);
            }
            tile_to_yuv(band, w, tx, ty, tile_rows);
        }
    }
    changed
}

fn check(w: c_int, h: c_int) -> Option<(usize, usize)> {
    if w < TILE as c_int || h < 2 || w % TILE as c_int != 0 || h % 2 != 0 {
        return None;
    }
    Some((w as usize, h as usize))
}

/// Initialise prev_half + YUV from a native RGB keyframe.
/// Buffers: rgb w*h*3, half (w/2)*(h/2)*3, yuv w*h*3/2. Returns 0/-1.
///
/// # Safety
/// Pointers must hold the stated byte counts.
#[no_mangle]
pub unsafe extern "C" fn ember28_init(
    rgb: *mut u8, half: *mut u8, yuv: *mut u8,
    w: c_int, h: c_int, threads: c_int,
) -> c_int {
    let Some((w, h)) = check(w, h) else { return -1 };
    if rgb.is_null() || half.is_null() || yuv.is_null() {
        return -1;
    }
    let rgb = slice::from_raw_parts_mut(rgb, w * h * 3);
    let half = slice::from_raw_parts_mut(half, (w / 2) * (h / 2) * 3);
    let yuv = slice::from_raw_parts_mut(yuv, w * h * 3 / 2);
    let bands = make_bands(rgb, half, yuv, w, h, threads.max(1) as usize);
    if bands.len() == 1 {
        let mut bands = bands;
        init_band(&mut bands[0], w);
    } else {
        std::thread::scope(|s| {
            for mut band in bands {
                s.spawn(move || init_band(&mut band, w));
            }
        });
    }
    0
}

/// Dirty-tile update in place. Returns changed tile count or -1.
///
/// # Safety
/// Pointers must hold rgb w*h*3, half/src (w/2)*(h/2)*3, yuv w*h*3/2.
#[no_mangle]
pub unsafe extern "C" fn ember28_update(
    rgb: *mut u8, half: *mut u8, src: *const u8, yuv: *mut u8,
    w: c_int, h: c_int, thr: c_int, threads: c_int,
) -> c_int {
    let Some((w, h)) = check(w, h) else { return -1 };
    if rgb.is_null() || half.is_null() || src.is_null() || yuv.is_null() {
        return -1;
    }
    let rgb = slice::from_raw_parts_mut(rgb, w * h * 3);
    let half = slice::from_raw_parts_mut(half, (w / 2) * (h / 2) * 3);
    let yuv = slice::from_raw_parts_mut(yuv, w * h * 3 / 2);
    let src = slice::from_raw_parts(src, (w / 2) * (h / 2) * 3);
    let bands = make_bands(rgb, half, yuv, w, h, threads.max(1) as usize);
    if bands.len() == 1 {
        let mut bands = bands;
        return update_band(&mut bands[0], src, w, h, thr);
    }
    std::thread::scope(|s| {
        let handles: Vec<_> = bands
            .into_iter()
            .map(|mut band| s.spawn(move || update_band(&mut band, src, w, h, thr)))
            .collect();
        handles.into_iter().map(|j| j.join().unwrap_or(0)).sum()
    })
}

#[no_mangle]
pub extern "C" fn ember28_version() -> c_int {
    1
}
