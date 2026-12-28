//! rgb24 -> yuv420p, BT.709 limited range, integer fixed-point.
//!
//! Wave26 A18-4: feeding ffmpeg yuv420p instead of rgb24 halves pipe
//! bytes (12.4 MB vs 24.9 MB per 3840x2160 frame) and removes
//! ffmpeg's rgb->yuv conversion from the encode stage.  Chroma is a
//! 2x2 box average of RGB, then converted (left-sited horizontally is
//! not modelled; values match the float BT.709 equations to <=1 LSB,
//! which the Python tests verify against a float reference).
//!
//! C ABI (ctypes, no PyO3): returns 0 on success, negative on bad args.
//! `threads` splits rows into bands with scoped threads; 1 = serial.

use std::slice;

#[inline]
fn clamp(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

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

fn convert_rows(src: &[u8], w: usize, y_start: usize, y_rows: usize,
                y_plane: &mut [u8], u_plane: &mut [u8], v_plane: &mut [u8],
                h: usize) {
    // y_plane/u_plane/v_plane are this band's slices (band-local rows).
    for row in 0..y_rows {
        let y = y_start + row;
        let src_row = &src[y * w * 3..(y + 1) * w * 3];
        let dst_row = &mut y_plane[row * w..(row + 1) * w];
        for x in 0..w {
            let i = x * 3;
            dst_row[x] = y_of(src_row[i] as i32, src_row[i + 1] as i32,
                              src_row[i + 2] as i32);
        }
        if y % 2 == 0 && y + 1 < h {
            let cw = w / 2;
            let crow = row / 2;
            let src_next = &src[(y + 1) * w * 3..(y + 2) * w * 3];
            for cx in 0..cw {
                let i = cx * 6;
                let r = (src_row[i] as i32 + src_row[i + 3] as i32
                    + src_next[i] as i32 + src_next[i + 3] as i32 + 2) >> 2;
                let g = (src_row[i + 1] as i32 + src_row[i + 4] as i32
                    + src_next[i + 1] as i32 + src_next[i + 4] as i32 + 2) >> 2;
                let b = (src_row[i + 2] as i32 + src_row[i + 5] as i32
                    + src_next[i + 2] as i32 + src_next[i + 5] as i32 + 2) >> 2;
                u_plane[crow * cw + cx] = u_of(r, g, b);
                v_plane[crow * cw + cx] = v_of(r, g, b);
            }
        }
    }
}

/// # Safety
/// `src` must hold `w*h*3` bytes, `dst` `w*h*3/2` bytes; w/h even.
#[no_mangle]
pub unsafe extern "C" fn ember_rgb24_to_yuv420p(
    src: *const u8, w: i32, h: i32, dst: *mut u8, threads: i32,
) -> i32 {
    if src.is_null() || dst.is_null() || w < 2 || h < 2
        || w % 2 != 0 || h % 2 != 0 {
        return -1;
    }
    let (w, h) = (w as usize, h as usize);
    let src = slice::from_raw_parts(src, w * h * 3);
    let dst = slice::from_raw_parts_mut(dst, w * h * 3 / 2);
    let (y_plane, rest) = dst.split_at_mut(w * h);
    let (u_plane, v_plane) = rest.split_at_mut(w * h / 4);
    let threads = (threads.max(1) as usize).min(h / 2).max(1);
    if threads == 1 {
        convert_rows(src, w, 0, h, y_plane, u_plane, v_plane, h);
        return 0;
    }
    // Bands of even row counts so chroma rows never straddle a band.
    let band = ((h / threads) + 1) & !1usize;
    let mut y_bands: Vec<&mut [u8]> = y_plane.chunks_mut(band * w).collect();
    let mut u_bands: Vec<&mut [u8]> =
        u_plane.chunks_mut(band / 2 * (w / 2)).collect();
    let mut v_bands: Vec<&mut [u8]> =
        v_plane.chunks_mut(band / 2 * (w / 2)).collect();
    std::thread::scope(|scope| {
        for (i, ((yb, ub), vb)) in y_bands.iter_mut()
            .zip(u_bands.iter_mut()).zip(v_bands.iter_mut()).enumerate() {
            let y_start = i * band;
            let rows = (yb.len() / w).min(h - y_start);
            scope.spawn(move || {
                convert_rows(src, w, y_start, rows, yb, ub, vb, h);
            });
        }
    });
    0
}

#[no_mangle]
pub extern "C" fn ember_yuv_version() -> i32 {
    1
}
