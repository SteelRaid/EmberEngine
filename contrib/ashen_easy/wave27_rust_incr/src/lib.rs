//! Wave27 incremental 4K: dirty-tile composite of a half-res render
//! over the previous native frame.
//! Tile decision at half res (cheap): 32x32 dst tile = 16x16 src;
//! changed if max |src - avg2x2(prev)| > threshold. Only changed
//! tiles are bilinear-upscaled (integer separable 2x); unchanged
//! tiles copy prev (native detail kept). Row bands split across
//! std threads. Returns changed tile count, -1 on bad args.
use std::os::raw::c_int;
use std::slice;

const TILE: usize = 32;

#[inline]
fn blend(a: u8, b: u8) -> u8 {
    // 0.75*a + 0.25*b, rounded
    ((a as u32 * 3 + b as u32 + 2) >> 2) as u8
}

fn band(prev: &[u8], src: &[u8], out: &mut [u8], w: usize, h: usize,
        y0: usize, thr: i32) -> i32 {
    let sw = w / 2;
    let sh = h / 2;
    let rows = out.len() / (w * 3);
    // start from prev (unchanged tiles keep native pixels)
    out.copy_from_slice(&prev[y0 * w * 3..(y0 + rows) * w * 3]);
    let tiles_x = w / TILE;
    let tiles_y = (rows + TILE - 1) / TILE;
    let mut changed = 0i32;
    for ty in 0..tiles_y {
        let tile_rows = TILE.min(rows - ty * TILE);
        for tx in 0..tiles_x {
            // decision at half res
            let mut maxd = 0i32;
            'scan: for sy in 0..tile_rows / 2 {
                let py = y0 + ty * TILE + sy * 2;
                for sx in 0..TILE / 2 {
                    let px = tx * TILE + sx * 2;
                    let s = ((py / 2) * sw + px / 2) * 3;
                    for c in 0..3 {
                        let avg = (prev[(py * w + px) * 3 + c] as i32
                            + prev[(py * w + px + 1) * 3 + c] as i32
                            + prev[((py + 1) * w + px) * 3 + c] as i32
                            + prev[((py + 1) * w + px + 1) * 3 + c] as i32
                            + 2) >> 2;
                        let d = (src[s + c] as i32 - avg).abs();
                        if d > maxd {
                            maxd = d;
                            if maxd > thr { break 'scan; }
                        }
                    }
                }
            }
            if maxd <= thr { continue; }
            changed += 1;
            // bilinear 2x upscale this tile only (integer separable)
            for ry in 0..tile_rows {
                let y = y0 + ty * TILE + ry;
                // src rows + weights: y=2j -> 0.25*src[j-1]+0.75*src[j]
                //                    y=2j+1 -> 0.75*src[j]+0.25*src[j+1]
                let j = y / 2;
                let (ya, yb) = if y % 2 == 0 {
                    (j.saturating_sub(1), j)
                } else {
                    (j, (j + 1).min(sh - 1))
                };
                for rx in 0..TILE {
                    let x = tx * TILE + rx;
                    let i = x / 2;
                    let (xa, xb) = if x % 2 == 0 {
                        (i.saturating_sub(1), i)
                    } else {
                        (i, (i + 1).min(sw - 1))
                    };
                    let o = ((ty * TILE + ry) * w + x) * 3;
                    for c in 0..3 {
                        let top = blend(src[(ya * sw + xb) * 3 + c],
                                        src[(ya * sw + xa) * 3 + c]);
                        let bot = blend(src[(yb * sw + xb) * 3 + c],
                                        src[(yb * sw + xa) * 3 + c]);
                        // vertical: 0.75 toward the nearer row (yb if
                        // even y? y=2j nearer src[j]=yb; y=2j+1 nearer
                        // src[j]=ya)
                        out[o + c] = if y % 2 == 0 {
                            blend(bot, top)
                        } else {
                            blend(top, bot)
                        };
                    }
                }
            }
        }
    }
    changed
}

#[no_mangle]
pub extern "C" fn ember_upscale_tile(
    prev: *const u8, src: *const u8, out: *mut u8,
    w: c_int, h: c_int, thr: c_int, threads: c_int,
) -> c_int {
    if prev.is_null() || src.is_null() || out.is_null() { return -1; }
    let (w, h) = (w as usize, h as usize);
    if w == 0 || h == 0 || w % TILE != 0 || h % 2 != 0 { return -1; }
    let prev_s = unsafe { slice::from_raw_parts(prev, w * h * 3) };
    let src_s = unsafe { slice::from_raw_parts(src, (w / 2) * (h / 2) * 3) };
    let out_s = unsafe { slice::from_raw_parts_mut(out, w * h * 3) };
    let nthreads = (threads.max(1) as usize)
        .min((h + TILE - 1) / TILE).max(1);
    if nthreads == 1 {
        return band(prev_s, src_s, out_s, w, h, 0, thr);
    }
    let band_rows = (h / TILE / nthreads) * TILE;
    let mut chunks: Vec<(usize, &mut [u8])> = Vec::new();
    let mut rest = out_s;
    let mut y = 0usize;
    while y < h {
        let take = if y + band_rows * 2 > h { h - y } else { band_rows };
        let (head, tail) = rest.split_at_mut(take * w * 3);
        chunks.push((y, head));
        rest = tail;
        y += take;
    }
    std::thread::scope(|s| {
        let handles: Vec<_> = chunks.into_iter().map(|(y0, chunk)| {
            s.spawn(move || band(prev_s, src_s, chunk, w, h, y0, thr))
        }).collect();
        handles.into_iter().map(|j| j.join().unwrap_or(0)).sum()
    })
}
