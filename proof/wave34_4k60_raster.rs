// Wave34 A18-4: wave33 scene/raster unchanged (same 655-obj city), plus
// "seg" (GOP segment-parallel: dispatcher feeds consecutive GOP chunks
// round-robin to N parallel ffmpeg/libx264 workers, each segment starts
// with an IDR; caller stream-copy-concats segments into one mp4) and
// "strip" (tile/strip-parallel diagnostic: horizontal strips to N
// workers; strips cannot be merged into one standard h264 stream
// without re-encode, so strip fps is an upper-bound diagnostic only).
// Native 3840x2160, full-res every frame, no upscaling, no frame reuse.
// Wave33 adds "pipe2": shared buffer-pool pipeline -- render thread(s)
// fill pooled YUV420p buffers, a dedicated writer thread drains them to
// stdout, buffers recycle through a channel. Zero extra copy inside this
// process (render writes the exact bytes the writer sends; the only copy
// left is the unavoidable kernel pipe copy into ffmpeg, which has no
// shared-memory rawvideo input). "pipe" keeps the wave31 sequential
// render->write loop in the same binary for honest A/B.
// Flat-shaded low-poly city: ground tile grid + 80 boxes + 5 spheres +
// pyramids, orbiting camera, directional light, per-face fog.
// Painter's algorithm (objects separated, ground first by depth sort),
// scanline span fills, horizontal band parallelism.
use std::io::Write;
use std::time::Instant;

const W: usize = 3840;
const H: usize = 2160;

#[derive(Clone, Copy)]
struct Tri {
    // screen x,y per vertex
    p: [[f32; 2]; 3],
    z: f32, // centroid camera z (larger = farther)
    rgb: [u8; 3],
}

struct Obj {
    verts: Vec<[f32; 3]>,
    tris: Vec<[usize; 3]>,
    color: [f32; 3],
    pos: [f32; 3],
    rot_speed: f32,
    bob_amp: f32,
    bob_phase: f32,
}

fn box_obj(sx: f32, sy: f32, sz: f32) -> (Vec<[f32; 3]>, Vec<[usize; 3]>) {
    let (x, y, z) = (sx / 2.0, sy / 2.0, sz / 2.0);
    let v = vec![
        [-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z],
        [-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z],
    ];
    // outward winding (CCW seen from outside, right-handed, y up, z toward viewer)
    let t = vec![
        [0, 1, 2], [0, 2, 3], // back (-z)
        [5, 4, 7], [5, 7, 6], // front (+z)
        [4, 0, 3], [4, 3, 7], // left
        [1, 5, 6], [1, 6, 2], // right
        [3, 2, 6], [3, 6, 7], // top
        [4, 5, 1], [4, 1, 0], // bottom
    ];
    (v, t)
}

fn sphere_obj(r: f32, lon: usize, lat: usize) -> (Vec<[f32; 3]>, Vec<[usize; 3]>) {
    let mut v = Vec::new();
    for i in 0..=lat {
        let phi = std::f32::consts::PI * i as f32 / lat as f32;
        for j in 0..lon {
            let th = 2.0 * std::f32::consts::PI * j as f32 / lon as f32;
            v.push([r * phi.sin() * th.cos(), r * phi.cos(), r * phi.sin() * th.sin()]);
        }
    }
    let mut t = Vec::new();
    for i in 0..lat {
        for j in 0..lon {
            let a = i * lon + j;
            let b = i * lon + (j + 1) % lon;
            let c = (i + 1) * lon + j;
            let d = (i + 1) * lon + (j + 1) % lon;
            t.push([a, c, b]);
            t.push([b, c, d]);
        }
    }
    (v, t)
}

fn pyramid_obj(s: f32, h: f32) -> (Vec<[f32; 3]>, Vec<[usize; 3]>) {
    let a = s / 2.0;
    let v = vec![[-a, 0.0, -a], [a, 0.0, -a], [a, 0.0, a], [-a, 0.0, a], [0.0, h, 0.0]];
    let t = vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 2, 1], [0, 3, 2]];
    (v, t)
}

fn build_scene() -> Vec<Obj> {
    let mut objs = Vec::new();
    // ground: 24x24 flat tiles (alternating shades), each a thin box top via quad tris
    let n = 24;
    let tile = 2.0f32;
    for i in 0..n {
        for j in 0..n {
            let x = (i as f32 - n as f32 / 2.0 + 0.5) * tile;
            let z = (j as f32 - n as f32 / 2.0 + 0.5) * tile;
            let (v, t) = box_obj(tile, 0.1, tile);
            let c = if (i + j) % 2 == 0 { [0.16, 0.42, 0.22] } else { [0.13, 0.36, 0.19] };
            objs.push(Obj { verts: v, tris: t, color: c, pos: [x, -0.05, z], rot_speed: 0.0, bob_amp: 0.0, bob_phase: 0.0 });
        }
    }
    // city boxes 10x8, deterministic LCG heights/colors
    let palette: [[f32; 3]; 8] = [
        [0.85, 0.35, 0.25], [0.25, 0.45, 0.85], [0.9, 0.7, 0.25], [0.35, 0.75, 0.45],
        [0.65, 0.4, 0.85], [0.9, 0.5, 0.2], [0.3, 0.7, 0.8], [0.85, 0.85, 0.88],
    ];
    let mut seed: u64 = 0x12345678;
    let mut rnd = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); ((seed >> 33) % 10000) as f32 / 10000.0 };
    for i in 0..10 {
        for j in 0..8 {
            if (i == 4 || i == 5) && j >= 3 { continue; } // street gap
            let h = 0.8 + rnd() * 3.4;
            let (v, t) = box_obj(1.3, h, 1.3);
            objs.push(Obj {
                verts: v, tris: t,
                color: palette[((i * 8 + j) % 8) as usize],
                pos: [(i as f32 - 4.5) * 2.6, h / 2.0, (j as f32 - 3.5) * 2.6 - 2.0],
                rot_speed: 0.0, bob_amp: 0.0, bob_phase: 0.0,
            });
        }
    }
    // bobbing/rotating spheres + pyramids (moving objects)
    for k in 0..5 {
        let (v, t) = sphere_obj(0.85, 20, 14);
        objs.push(Obj {
            verts: v, tris: t,
            color: palette[k * 3 % 8],
            pos: [(k as f32 - 2.0) * 4.2, 3.6, -3.0 + (k % 2) as f32 * 3.0],
            rot_speed: 0.7 + k as f32 * 0.23, bob_amp: 0.45, bob_phase: k as f32 * 1.7,
        });
    }
    for k in 0..4 {
        let (v, t) = pyramid_obj(1.8, 2.2);
        objs.push(Obj {
            verts: v, tris: t,
            color: palette[(k * 2 + 1) % 8],
            pos: [(k as f32 - 1.5) * 6.0, 0.0, 4.5],
            rot_speed: 0.5 + k as f32 * 0.31, bob_amp: 0.0, bob_phase: 0.0,
        });
    }
    objs
}

fn build_tris(objs: &[Obj], t: f32) -> Vec<Tri> {
    // camera: orbit around origin, radius 26, height 9, look at (0,1.2,-2)
    let ang = 0.35 * (t * 0.11).sin() + t * 0.02;
    let eye = [26.0 * ang.sin(), 9.0 + 1.2 * (t * 0.23).sin(), 26.0 * ang.cos()];
    let target = [0.0f32, 1.2, -2.0];
    let fwd = norm(sub(target, eye));
    let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
    let up = cross(right, fwd);
    let focal = (H as f32 / 2.0) / (27.5f32.to_radians()).tan();
    let light = norm([0.55, 0.8, 0.35]);
    let fog_col = [0.62f32, 0.74, 0.88];
    let mut tris = Vec::with_capacity(6000);
    for o in objs {
        let rot = o.rot_speed * t;
        let (sr, cr) = rot.sin_cos();
        let bob = o.bob_amp * (t * 1.6 + o.bob_phase).sin();
        // transform verts to camera space
        let cam: Vec<[f32; 3]> = o.verts.iter().map(|v| {
            let x = v[0] * cr + v[2] * sr;
            let z = -v[0] * sr + v[2] * cr;
            let w = [x + o.pos[0], v[1] + o.pos[1] + bob, z + o.pos[2]];
            let d = sub(w, eye);
            [dot(d, right), dot(d, up), dot(d, fwd)]
        }).collect();
        for tri in &o.tris {
            let a = cam[tri[0]]; let b = cam[tri[1]]; let c = cam[tri[2]];
            if a[2] < 1.0 || b[2] < 1.0 || c[2] < 1.0 { continue; }
            // face normal in camera space; backface cull (normal toward camera => nz<0 for outward winding? use signed area)
            let n = cross(sub(b, a), sub(c, a));
            let nl = (n[0]*n[0] + n[1]*n[1] + n[2]*n[2]).sqrt();
            if nl < 1e-9 { continue; }
            let n = [n[0]/nl, n[1]/nl, n[2]/nl];
            // view dir from face to camera is -centroid; visible if dot(n, -centroid)>0
            let cen = [(a[0]+b[0]+c[0])/3.0, (a[1]+b[1]+c[1])/3.0, (a[2]+b[2]+c[2])/3.0];
            if dot(n, cen) >= 0.0 { continue; }
            // light in camera space
            let lc = [dot(light, right), dot(light, up), dot(light, fwd)];
            let diff = dot(n, lc).max(0.0);
            let inten = 0.34 + 0.72 * diff;
            let fog = ((cen[2] - 18.0) / 55.0).clamp(0.0, 0.75);
            let mut rgb = [0u8; 3];
            for k in 0..3 {
                let col = o.color[k] * inten;
                let col = col * (1.0 - fog) + fog_col[k] * fog;
                rgb[k] = (col.clamp(0.0, 1.0) * 255.0) as u8;
            }
            let proj = |p: [f32; 3]| [W as f32 / 2.0 + focal * p[0] / p[2], H as f32 / 2.0 - focal * p[1] / p[2]];
            tris.push(Tri { p: [proj(a), proj(b), proj(c)], z: cen[2], rgb });
        }
    }
    tris.sort_by(|a, b| b.z.partial_cmp(&a.z).unwrap());
    tris
}

fn sub(a: [f32;3], b: [f32;3]) -> [f32;3] { [a[0]-b[0], a[1]-b[1], a[2]-b[2]] }
fn cross(a: [f32;3], b: [f32;3]) -> [f32;3] { [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]] }
fn dot(a: [f32;3], b: [f32;3]) -> f32 { a[0]*b[0]+a[1]*b[1]+a[2]*b[2] }
fn norm(a: [f32;3]) -> [f32;3] { let l = dot(a,a).sqrt(); [a[0]/l, a[1]/l, a[2]/l] }

// scanline spans for a triangle clipped to y in [y0,y1): calls f(y, x_start, x_end_excl)
fn spans<F: FnMut(usize, usize, usize)>(tri: &Tri, y0: usize, y1: usize, mut f: F) {
    let mut p = tri.p;
    p.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap());
    let (top, mid, bot) = (p[0], p[1], p[2]);
    if bot[1] - top[1] < 0.5 { return; }
    let ya = (top[1].ceil() as i32).max(y0 as i32);
    let yb = (bot[1].ceil() as i32).min(y1 as i32);
    if yb <= ya { return; }
    let edge = |a: [f32;2], b: [f32;2], y: f32| -> f32 {
        if (b[1]-a[1]).abs() < 1e-6 { a[0] } else { a[0] + (b[0]-a[0]) * (y - a[1]) / (b[1]-a[1]) }
    };
    for yi in ya..yb {
        let y = yi as f32 + 0.5;
        let xl_long = edge(top, bot, y);
        let xl_short = if y < mid[1] { edge(top, mid, y) } else { edge(mid, bot, y) };
        let (mut xs, mut xe) = if xl_long < xl_short { (xl_long, xl_short) } else { (xl_short, xl_long) };
        xs = xs.max(0.0); xe = xe.min(W as f32);
        if xe <= xs { continue; }
        f(yi as usize, xs as usize, xe.ceil() as usize);
    }
}

fn sky_row(y: usize) -> [u8;3] {
    let f = y as f32 / H as f32;
    // horizon at ~62% height
    let (r, g, b) = if f < 0.62 {
        let k = f / 0.62;
        (0.30 + 0.32*k, 0.52 + 0.22*k, 0.86 + 0.02*k)
    } else {
        (0.62, 0.74, 0.88)
    };
    [(r*255.0) as u8, (g*255.0) as u8, (b*255.0) as u8]
}

fn render_rgb_band(fb: &mut [u32], y0: usize, tris: &[Tri]) {
    let rows = fb.len() / W;
    for r in 0..rows {
        let c = sky_row(y0 + r);
        let px = (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16) | 0xff000000;
        fb[r*W..(r+1)*W].fill(px);
    }
    for tri in tris {
        let px = (tri.rgb[0] as u32) | ((tri.rgb[1] as u32) << 8) | ((tri.rgb[2] as u32) << 16) | 0xff000000;
        spans(tri, y0, y0 + rows, |y, xs, xe| {
            let row = (y - y0) * W;
            fb[row + xs..row + xe].fill(px);
        });
    }
}

fn rgb_to_yuv(c: [u8;3]) -> [u8;3] {
    let (r, g, b) = (c[0] as f32, c[1] as f32, c[2] as f32);
    let y = 16.0 + (219.0/255.0) * (0.2126*r + 0.7152*g + 0.0722*b);
    let u = 128.0 + (224.0/255.0) * (-0.114572*r - 0.385428*g + 0.5*b);
    let v = 128.0 + (224.0/255.0) * (0.5*r - 0.454153*g - 0.045847*b);
    [y.clamp(0.0,255.0) as u8, u.clamp(0.0,255.0) as u8, v.clamp(0.0,255.0) as u8]
}

// Y plane band + U/V band (chroma rows = band_rows/2). y0 must be even, rows even.
fn render_yuv_band(yp: &mut [u8], up: &mut [u8], vp: &mut [u8], y0: usize, tris: &[Tri]) {
    let rows = yp.len() / W;
    let cw = W / 2;
    for r in 0..rows {
        let c = rgb_to_yuv(sky_row(y0 + r));
        yp[r*W..(r+1)*W].fill(c[0]);
        if r % 2 == 0 {
            up[(r/2)*cw..(r/2+1)*cw].fill(c[1]);
            vp[(r/2)*cw..(r/2+1)*cw].fill(c[2]);
        }
    }
    for tri in tris {
        let c = rgb_to_yuv(tri.rgb);
        spans(tri, y0, y0 + rows, |y, xs, xe| {
            let row = (y - y0) * W;
            yp[row + xs..row + xe].fill(c[0]);
            if y % 2 == 0 {
                let crow = ((y - y0) / 2) * cw;
                up[crow + xs/2..crow + (xe+1)/2].fill(c[1]);
                vp[crow + xs/2..crow + (xe+1)/2].fill(c[2]);
            }
        });
    }
}

fn render_rgb(fb: &mut [u32], tris: &[Tri], threads: usize) {
    if threads <= 1 { render_rgb_band(fb, 0, tris); return; }
    let band_rows = H / threads;
    std::thread::scope(|s| {
        for (i, chunk) in fb.chunks_mut(W * band_rows).enumerate() {
            let y0 = i * band_rows;
            s.spawn(move || render_rgb_band(chunk, y0, tris));
        }
    });
}

fn render_yuv(yuv: &mut [u8], tris: &[Tri], threads: usize) {
    let (yp, rest) = yuv.split_at_mut(W * H);
    let (up, vp) = rest.split_at_mut(W * H / 4);
    if threads <= 1 { render_yuv_band(yp, up, vp, 0, tris); return; }
    let band_rows = H / threads;
    let y_chunks: Vec<&mut [u8]> = yp.chunks_mut(W * band_rows).collect();
    let u_chunks: Vec<&mut [u8]> = up.chunks_mut((W/2) * (band_rows/2)).collect();
    let v_chunks: Vec<&mut [u8]> = vp.chunks_mut((W/2) * (band_rows/2)).collect();
    std::thread::scope(|s| {
        for (i, ((yc, uc), vc)) in y_chunks.into_iter().zip(u_chunks).zip(v_chunks).enumerate() {
            let y0 = i * band_rows;
            s.spawn(move || render_yuv_band(yc, uc, vc, y0, tris));
        }
    });
}

fn stats(mut ms: Vec<f64>) -> (f64, f64, f64) {
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = ms[ms.len()/2];
    let p95 = ms[((ms.len() as f64 * 0.95) as usize).min(ms.len()-1)];
    (med, p95, ms[0])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("bench");
    let objs = build_scene();
    let total_tris: usize = objs.iter().map(|o| o.tris.len()).sum();
    eprintln!("objects={} tris_total={}", objs.len(), total_tris);
    match mode {
        "bench" => {
            // bench <frames>
            let frames: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(240);
            for threads in [1usize, 2, 4] {
                for kind in ["rgb", "yuv"] {
                    let mut fb = vec![0u32; W * H];
                    let mut yuv = vec![0u8; W * H * 3 / 2];
                    // warmup
                    for i in 0..10 {
                        let tris = build_tris(&objs, i as f32 / 60.0);
                        if kind == "rgb" { render_rgb(&mut fb, &tris, threads); } else { render_yuv(&mut yuv, &tris, threads); }
                    }
                    let mut ms = Vec::new();
                    let mut checksum: u64 = 0;
                    let t_all = Instant::now();
                    for i in 0..frames {
                        let t0 = Instant::now();
                        let tris = build_tris(&objs, (10 + i) as f32 / 60.0);
                        if kind == "rgb" { render_rgb(&mut fb, &tris, threads); } else { render_yuv(&mut yuv, &tris, threads); }
                        ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                        checksum = checksum.wrapping_add(if kind == "rgb" { fb[W*H/2] as u64 } else { yuv[W*H/2] as u64 });
                    }
                    let wall = t_all.elapsed().as_secs_f64();
                    let (med, p95, min) = stats(ms);
                    // coverage / distinct colors on last rgb frame
                    println!("{{\"kind\":\"{}\",\"threads\":{},\"frames\":{},\"wall_fps\":{:.3},\"ms_median\":{:.3},\"ms_p95\":{:.3},\"ms_min\":{:.3},\"checksum\":{}}}",
                        kind, threads, frames, frames as f64 / wall, med, p95, min, checksum);
                }
            }
            // coverage check
            let tris = build_tris(&objs, 2.0);
            let mut fb = vec![0u32; W * H];
            render_rgb(&mut fb, &tris, 4);
            let mut colors = std::collections::HashSet::new();
            let mut non_sky = 0usize;
            for (i, &px) in fb.iter().enumerate() {
                colors.insert(px);
                let c = sky_row(i / W);
                let sky = (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16) | 0xff000000;
                if px != sky { non_sky += 1; }
            }
            println!("{{\"coverage\":{{\"visible_tris\":{},\"distinct_colors\":{},\"non_sky_frac\":{:.4}}}}}",
                tris.len(), colors.len(), non_sky as f64 / (W*H) as f64);
        }
        "frame" => {
            // frame <out.ppm> <t>
            let out = args.get(2).unwrap();
            let t: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2.0);
            let tris = build_tris(&objs, t);
            let mut fb = vec![0u32; W * H];
            render_rgb(&mut fb, &tris, 4);
            let mut buf = Vec::with_capacity(W*H*3 + 32);
            buf.extend_from_slice(format!("P6\n{} {}\n255\n", W, H).as_bytes());
            for px in &fb { buf.push((px & 0xff) as u8); buf.push(((px >> 8) & 0xff) as u8); buf.push(((px >> 16) & 0xff) as u8); }
            std::fs::write(out, buf).unwrap();
            eprintln!("wrote {} visible_tris={}", out, tris.len());
        }
        "pipe" => {
            // pipe <frames> <render_threads> -- raw yuv420p to stdout
            let frames: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(240);
            let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
            let mut yuv = vec![0u8; W * H * 3 / 2];
            let stdout = std::io::stdout();
            let mut lock = stdout.lock();
            let t0 = Instant::now();
            for i in 0..frames {
                let tris = build_tris(&objs, i as f32 / 60.0);
                render_yuv(&mut yuv, &tris, threads);
                lock.write_all(&yuv).unwrap();
            }
            lock.flush().unwrap();
            eprintln!("pipe_render_wall_s={:.3} frames={}", t0.elapsed().as_secs_f64(), frames);
        }
        "pipe2" => {
            // pipe2 <frames> <render_threads> <pool_buffers> [chunk_kb]
            // Shared buffer pool: this thread renders into a pooled buffer,
            // writer thread writes it to stdout and returns it to the pool.
            // Render of frame N+1 overlaps pipe drain / encode of frame N.
            // chunk_kb=0 (default) writes each frame in one write_all;
            // >0 splits writes (tests pipe interleaving granularity).
            let frames: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(240);
            let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
            let pool_n: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2);
            let chunk_kb: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
            let frame_bytes = W * H * 3 / 2;
            let (full_tx, full_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(pool_n);
            let (empty_tx, empty_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(pool_n);
            for _ in 0..pool_n { empty_tx.send(vec![0u8; frame_bytes]).unwrap(); }
            let writer = std::thread::spawn(move || {
                let stdout = std::io::stdout();
                let mut lock = stdout.lock();
                let mut written = 0usize;
                while let Ok(buf) = full_rx.recv() {
                    if chunk_kb == 0 {
                        lock.write_all(&buf).unwrap();
                    } else {
                        for c in buf.chunks(chunk_kb * 1024) { lock.write_all(c).unwrap(); }
                    }
                    written += 1;
                    // return buffer to pool; if renderer already done, drop it
                    let _ = empty_tx.send(buf);
                }
                lock.flush().unwrap();
                written
            });
            let t0 = Instant::now();
            for i in 0..frames {
                let mut buf = empty_rx.recv().unwrap();
                let tris = build_tris(&objs, i as f32 / 60.0);
                render_yuv(&mut buf, &tris, threads);
                full_tx.send(buf).unwrap();
            }
            drop(full_tx);
            let written = writer.join().unwrap();
            assert_eq!(written, frames);
            eprintln!("pipe2_wall_s={:.3} frames={} pool={} chunk_kb={}",
                t0.elapsed().as_secs_f64(), frames, pool_n, chunk_kb);
        }
        "seg" => {
            // seg <frames> <workers> <chunk_frames> <threads/worker>
            //     <out_prefix> <x264_params> [crf]
            // Chunked parallel encode: frame range split into contiguous
            // chunks; <workers> threads pull chunks from a queue, each
            // renders its chunk's frames (deterministic scene, t=i/60)
            // and feeds its own ffmpeg/libx264 process writing
            // <out_prefix>{chunk}.mp4 (IDR at chunk start). Caller
            // stream-copy-concats chunks in order into one mp4 and must
            // include concat time in e2e wall. Throughput-oriented:
            // latency = chunk length (stated tradeoff, like frame
            // threads in wave33, only larger).
            let frames: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(120);
            let workers: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let chunk: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(15);
            let threads: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
            let prefix = args.get(6).cloned().unwrap_or_else(|| "seg".into());
            let params = args.get(7).cloned().unwrap_or_default();
            let crf = args.get(8).cloned().unwrap_or_else(|| "28".into());
            assert!(workers >= 1 && chunk >= 1 && frames >= 1);
            let n_chunks = (frames + chunk - 1) / chunk;
            let next = std::sync::atomic::AtomicUsize::new(0);
            let t0 = Instant::now();
            std::thread::scope(|scope| {
                for _ in 0..workers.min(n_chunks) {
                    let next = &next;
                    let objs = &objs;
                    let prefix = &prefix;
                    let params = &params;
                    let crf = &crf;
                    scope.spawn(move || {
                        let mut buf = vec![0u8; W * H * 3 / 2];
                        loop {
                            let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if c >= n_chunks { break; }
                            let start = c * chunk;
                            let end = ((c + 1) * chunk).min(frames);
                            let ext = std::env::var("SEG_EXT").unwrap_or_else(|_| ".mp4".into());
                            let out = format!("{}{}{}", prefix, c, ext);
                            let mut cmd = std::process::Command::new("ffmpeg");
                            cmd.args(["-y", "-loglevel", "error", "-f", "rawvideo",
                                      "-pix_fmt", "yuv420p", "-s", &format!("{}x{}", W, H),
                                      "-r", "60", "-i", "-", "-an",
                                      "-c:v", "libx264", "-preset", "ultrafast",
                                      "-crf", crf, "-threads", &threads.to_string(),
                                      "-pix_fmt", "yuv420p"]);
                            if !params.is_empty() { cmd.args(["-x264-params", params]); }
                            cmd.arg(&out);
                            cmd.stdin(std::process::Stdio::piped());
                            cmd.stdout(std::process::Stdio::null());
                            cmd.stderr(std::process::Stdio::inherit());
                            let mut child = cmd.spawn().expect("spawn ffmpeg worker");
                            let mut stdin = child.stdin.take().unwrap();
                            #[cfg(target_os = "linux")]
                            unsafe {
                                use std::os::unix::io::AsRawFd;
                                extern "C" { fn fcntl(fd: i32, cmd: i32, arg: i32) -> i32; }
                                let _ = fcntl(stdin.as_raw_fd(), 1031, 1 << 20);
                            }
                            for i in start..end {
                                let tris = build_tris(objs, i as f32 / 60.0);
                                render_yuv(&mut buf, &tris, 1);
                                stdin.write_all(&buf).unwrap();
                            }
                            drop(stdin);
                            let st = child.wait().unwrap();
                            assert!(st.success(), "chunk {} worker failed: {}", c, st);
                        }
                    });
                }
            });
            eprintln!("seg_wall_s={:.3} frames={} workers={} chunk={} n_chunks={} threads={}",
                t0.elapsed().as_secs_f64(), frames, workers, chunk, n_chunks, threads);
        }
        "strip" => {
            // strip <frames> <strips> <threads/worker> <out_prefix>
            //       <x264_params> [crf]   (diagnostic only, see header)
            let frames: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(120);
            let workers: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
            let threads: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2);
            let prefix = args.get(5).cloned().unwrap_or_else(|| "strip".into());
            let params = args.get(6).cloned().unwrap_or_default();
            let crf = args.get(7).cloned().unwrap_or_else(|| "28".into());
            assert!(workers >= 1 && H % workers == 0 && (H / workers) % 2 == 0);
            let strip_h = H / workers;
            let mut children = Vec::new();
            let mut stdins: Vec<std::process::ChildStdin> = Vec::new();
            for i in 0..workers {
                let out = format!("{}{}.mp4", prefix, i);
                let mut cmd = std::process::Command::new("ffmpeg");
                cmd.args(["-y", "-loglevel", "error", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-s", &format!("{}x{}", W, strip_h),
                          "-r", "60", "-i", "-", "-an",
                          "-c:v", "libx264", "-preset", "ultrafast",
                          "-crf", &crf, "-threads", &threads.to_string(),
                          "-pix_fmt", "yuv420p"]);
                if !params.is_empty() { cmd.args(["-x264-params", &params]); }
                cmd.arg(&out);
                cmd.stdin(std::process::Stdio::piped());
                cmd.stdout(std::process::Stdio::null());
                cmd.stderr(std::process::Stdio::inherit());
                let mut child = cmd.spawn().expect("spawn ffmpeg worker");
                let stdin = child.stdin.take().unwrap();
                #[cfg(target_os = "linux")]
                unsafe {
                    use std::os::unix::io::AsRawFd;
                    extern "C" { fn fcntl(fd: i32, cmd: i32, arg: i32) -> i32; }
                    let _ = fcntl(stdin.as_raw_fd(), 1031, 1 << 20);
                }
                stdins.push(stdin);
                children.push(child);
            }
            let mut buf = vec![0u8; W * H * 3 / 2];
            let t0 = Instant::now();
            for i in 0..frames {
                let tris = build_tris(&objs, i as f32 / 60.0);
                render_yuv(&mut buf, &tris, 1);
                let (yp, rest) = buf.split_at(W * H);
                let (up, vp) = rest.split_at(W * H / 4);
                for s in 0..workers {
                    let y0 = s * strip_h;
                    stdins[s].write_all(&yp[y0 * W..(y0 + strip_h) * W]).unwrap();
                    let c0 = (y0 / 2) * (W / 2);
                    let c_len = (strip_h / 2) * (W / 2);
                    stdins[s].write_all(&up[c0..c0 + c_len]).unwrap();
                    stdins[s].write_all(&vp[c0..c0 + c_len]).unwrap();
                }
            }
            drop(stdins);
            for (i, mut c) in children.into_iter().enumerate() {
                let st = c.wait().unwrap();
                assert!(st.success(), "strip worker {} failed: {}", i, st);
            }
            eprintln!("strip_wall_s={:.3} frames={} strips={} threads={}",
                t0.elapsed().as_secs_f64(), frames, workers, threads);
        }
        _ => { eprintln!("usage: bench|frame|pipe|pipe2|seg|strip"); std::process::exit(2); }
    }
}
