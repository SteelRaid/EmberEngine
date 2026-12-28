//! Native bench: `cargo run --release` (median ms, deterministic data).
use ashen_rust_pack::*;
use std::time::Instant;

fn bench(name: &str, reps: usize, mut f: impl FnMut() -> f64) {
    let mut times = Vec::new(); let mut acc = 0.0;
    for _ in 0..reps { let t = Instant::now(); acc += f(); times.push(t.elapsed().as_secs_f64()*1e3); }
    times.sort_by(|a,b| a.partial_cmp(b).unwrap());
    println!("{name:<28} median {:8.3} ms  min {:8.3}  (checksum {acc:.3})",
             times[times.len()/2], times[0]);
}
fn rng(seed: &mut u64) -> f32 { // xorshift, deterministic
    *seed ^= *seed << 13; *seed ^= *seed >> 7; *seed ^= *seed << 17;
    ((*seed >> 40) as f32) / (1u64<<24) as f32
}
fn main() {
    let (nv, nf, ni) = (150_000usize, 100_000usize, 10_000usize);
    let mut s = 0x1234_5678_9abc_def0u64;
    let pos: Vec<f32> = (0..nv*3).map(|_| rng(&mut s)*10.0).collect();
    let nrm: Vec<f32> = (0..nv*3).map(|_| rng(&mut s)-0.5).collect();
    let uv: Vec<f32> = (0..nv*2).map(|_| rng(&mut s)).collect();
    let faces: Vec<u32> = (0..nf*3).map(|i| ((i*2654435761usize) % nv) as u32).collect();
    let attrs = [0.5f32,0.4,0.3,0.6,0.1,0.2,0.0];
    let t = [1.2,0.1,0.0, -0.1,0.9,0.05, 0.0,-0.05,1.1];
    let mut out15 = vec![0f32; nv*15];
    bench("pack15 150k verts", 21, || { pack15(&pos,&nrm,&uv,&attrs,&mut out15).unwrap(); out15[123] as f64 });
    bench("pack15_transformed 150k", 21, || { pack15_transformed(&pos,&nrm,&uv,&attrs,&t,&[1.,2.,3.],&mut out15).unwrap(); out15[123] as f64 });
    let (mut ep, mut en, mut euv) = (vec![0f32;nf*9], vec![0f32;nf*9], vec![0f32;nf*6]);
    // random faces may be degenerate-free w.h.p.; ignore error, still timed work
    bench("expand_indexed 100k tris", 21, || { let _ = expand_indexed(&pos,&faces,&uv,&mut ep,&mut en,&mut euv); ep[123] as f64 });
    let transforms: Vec<f64> = (0..ni).flat_map(|i| {
        let a = i as f64 * 0.01; let (sn, cs) = a.sin_cos();
        [cs*1.5,-sn,0.0, sn,cs*0.8,0.0, 0.0,0.0,1.2] }).collect();
    let positions: Vec<f64> = (0..ni*3).map(|i| i as f64 * 0.001).collect();
    let iattrs: Vec<f64> = vec![0.5; ni*7];
    let (mut rows, mut cen, mut rad) = (vec![0f32;ni*20], vec![0f64;ni*3], vec![0f64;ni]);
    bench("pack_instances 10k", 51, || { pack_instances(&transforms,&positions,&iattrs,&[0.1,0.2,0.3],1.7,&mut rows,&mut cen,&mut rad).unwrap(); rad[123] });
    let mut blob = vec![0u8; glb_blob_len(nv, true, nf)];
    bench("pack_glb_blob 150k/100k", 21, || { pack_glb_blob(&pos,&nrm,&uv,&faces,&mut blob).unwrap(); blob[123] as f64 });
    let mut stl = vec![0u8; 84+nf*50];
    bench("pack_binary_stl 100k", 21, || { pack_binary_stl(&pos,&faces,&mut stl).unwrap(); stl[123] as f64 });
    let mut back = vec![0f32; nf*9];
    bench("parse_binary_stl 100k", 21, || { parse_binary_stl(&stl,&mut back).unwrap(); back[123] as f64 });
}
