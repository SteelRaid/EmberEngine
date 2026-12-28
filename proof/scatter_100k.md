# Scatter/instancing 100k proof (x86_64, Python 3.12.3)

Correctness (all must pass; script aborts otherwise):

- scatter_rect_2000_exact: True
- scatter_min_distance_avoid_2000_exact: True
- scatter_disc_2000_exact: True
- scatter_ring_min_distance_2000_exact: True
- scatter_line_2000_exact: True
- instance_draws_2000_exact: True
- pack36_rows_exact_except_inv_det: True
- pack36_inv_det_max_abs_diff: 0.0
- pack36_centres_max_abs_diff: 1.7763568394002505e-15
- pack36_radii_max_rel_diff: 6.645836836340418e-16
- visible_mask_5000_exact: True

| path | Python ms | Rust ms | speedup | note |
|---|---:|---:|---:|---|
| scatter_points 100k rect (arrays vs PointCloud lists) | 187.756 | 3.398 | 55.25 |  |
| scatter_points 100k wired (Rust + PointCloud) | None | 33.646 | None | list conversion included |
| scatter_points 100k min_distance=1.0 | 759773.1 | 39.818 | 19081.1 | ESTIMATE: measured 1215.6 ms at 4k, x625 quadratic; rejection rate at 100k makes Python worse still |
| instance_on_points 100k (weighted, scale range, tilt) | 1371.26 | 4.943 | 277.41 |  |
| pack36 100k (numpy inv+det+svd vs Rust) | 211.182 | 1.553 | 135.98 |  |
| _pack_instances 100k wired (stack+loop+Rust) | None | 57.945 | None | np.array stacking of 100k transforms included |
| visible_mask 100k (numpy vs Rust) | 3.484 | 0.601 | 5.8 |  |

End-to-end `scatter_to_rows` 100k: 46.974 ms, rows sha256[:16] `a870f6265c086cd6`, variant counts [75079, 24921], min_distance verified over all pairs (bucket check): True.
Bytes: rows 14,400,000, centres 2,400,000, radii 800,000, positions 2,400,000; expanding a 36-vertex mesh per instance at 30 floats/vertex would be 432,000,000 bytes.
