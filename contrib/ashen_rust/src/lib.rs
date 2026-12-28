//! ashen_rust — Rust core kernels for Ashen Engine.
//!
//! Approved direction (Heitik, 2026-12-27): Rust core + Python easy API.
//! Python (`contrib/ashen_easy`) stays the agent-facing surface; hot,
//! allocation-heavy kernels move here one at a time, each behind the
//! same contract as its Python twin and benchmarked A/B before wiring.
//!
//! First kernel: geometry packing, the per-frame hot path identified in
//! `ashen_easy/benchmark.py` (`renderer._geometry`): float64 transform +
//! inverse-transpose normals + material attrs -> float32 Nx13 vertices
//! (point3 normal3 pigment3 finish3 mirror1) + Mx3 shadow casters.

pub mod pack;
// PyO3 bindings: crates/ashen_rust_py (separate crate, maturin-built).

pub use pack::{bounds, inv3, pack_instance, pack_scene, Instance, PackError, VERTEX_FLOATS};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
