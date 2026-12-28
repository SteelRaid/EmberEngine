//! Std-only bench harness (no criterion dep = offline, low RAM).
//! Run: cargo bench --bench pack_bench   (or cargo run --release --example ..)
//! Prints median ms for a meridian-sized pack (133,104 vertices).
use std::hint::black_box;
use std::time::Instant;

use ashen_rust::{pack_scene, Instance};

fn main() {
    // 748 instances sharing vertex counts totalling ~133k, like meridian.
    let per = 178usize;
    let positions: Vec<f64> = (0..per * 3).map(|i| (i % 97) as f64 * 0.01).collect();
    let normals: Vec<f64> = (0..per).flat_map(|_| [0.0, 1.0, 0.0]).collect();
    let instances: Vec<Instance> = (0..748)
        .map(|i| Instance {
            positions: &positions,
            normals: &normals,
            transform: [1.0, 0.1, 0.0, -0.1, 1.0, 0.0, 0.0, 0.0, 2.0],
            position: [i as f64 * 0.01, 0.0, 0.0],
            attrs: [0.5; 7],
            casts_shadow: i % 2 == 0,
        })
        .collect();
    let verts: usize = instances.iter().map(|i| i.positions.len() / 3).sum();

    for _ in 0..3 {
        black_box(pack_scene(&instances).unwrap());
    }
    let mut samples = Vec::new();
    for _ in 0..30 {
        let t = Instant::now();
        black_box(pack_scene(&instances).unwrap());
        samples.push(t.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "pack_scene: {verts} verts, median {:.3} ms, min {:.3} ms (n=30)",
        samples[samples.len() / 2],
        samples[0]
    );
}
