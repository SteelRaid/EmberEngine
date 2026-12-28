# Wave38 A18-4 4K60 — NO: micro-candidates measured paired vs qp24 control (PSNR-gated); CPU x264 at 3840x2160 on this quota-shared GPU-less cell remains below 60fps e2e. Needs HW encoder / more CPU quota / accepted quality tradeoff.

- Best counted: `combo_direct` median **22.22 fps**, gap vs 60 = 2.7x. Control (qp24 slices6 t6) same-session median 19.32 fps (wave36: 49.882).
- Render+pipe ceiling: 104.6 fps (encode-bound).
- Combo picks: {"picks": {"merange": "merange2", "slices": "slices12_t6", "threads": "slices6_t8", "input": "filter_threads1"}, "slices": 12, "threads": 8, "merange": 2, "pre_input": [], "post_input": ["-filter_threads", "1"]} counted=True fresh-pair paired_cpu=0.941 (headline needs <1.0).
- Session wall fps is swarm-load bound (see log loadavg); paired ratios are the result. Bit-identical variants show a ~+/-7% paired noise floor; no candidate beat it reproducibly. Projected vs wave36 control: ~49.9 fps, gap ~1.203x (unchanged).
- product_ffmpegpipe e2e relays frames through Python (read+write 12.4MB/f) and starves sliced-threads (spin-wait CPU); headline path is the direct Rust pipe. Write-path gain is measured isolated in write_path_30f.

| encode-only 60f | fps med | paired CPU | paired fps | KiB/f | PSNR | counted |
|---|---|---|---|---|---|---|
| control_qp24_slices6_t6 | 20.67 | 1.0 | 1.0 | 39.3 | 49.704631 | True |
| merange2 | 26.38 | 0.93 | 1.07 | 39.3 | 49.704631 | True |
| merange1 | 21.43 | 1.068 | 1.038 | 39.3 | 49.704631 | True |
| slices3_t6 | 20.5 | 0.985 | 0.998 | 39.3 | 49.704631 | True |
| slices5_t6 | 20.64 | 0.949 | 1.192 | 39.3 | 49.704631 | True |
| slices8_t6 | 21.72 | 0.948 | 0.916 | 39.3 | 49.704631 | True |
| slices12_t6 | 21.92 | 0.923 | 0.878 | 39.3 | 49.704631 | True |
| slices6_t3 | 16.72 | 0.964 | 0.772 | 38.9 | 49.701646 | False |
| slices6_t5 | 24.94 | 0.887 | 0.999 | 39.3 | 49.698591 | False |
| slices6_t8 | 22.74 | 0.954 | 1.04 | 39.6 | 49.712683 | True |
| input_probe | 20.76 | 0.984 | 1.01 | 39.3 | 49.704631 | True |
| fps_passthrough | 18.81 | 0.916 | 0.882 | 39.3 | 49.704631 | True |
| filter_threads1 | 19.11 | 0.884 | 1.104 | 39.3 | 49.704631 | True |
| input_all | 22.07 | 0.905 | 1.077 | 39.3 | 49.704631 | True |
| nv12_input_DIAG | 20.83 | 1.142 | 0.99 | 39.3 | 49.704631 | False |
| mux_null_DIAG | 23.08 | 1.043 | 0.987 | 0.0 | None | False |
| mux_mkv_DIAG | 25.09 | 0.956 | 1.131 | 39.3 | 44.073316 | False |

| combo pair 60f | fps med | paired CPU | KiB/f | PSNR | counted |
|---|---|---|---|---|---|
| control_qp24_slices6_t6 | 20.55 | 1.0 | 39.3 | 49.704631 | True |
| combo_best_counted | 23.73 | 0.941 | 39.6 | 49.712683 | True |

| write path 30f | fps med | paired CPU | paired fps | size |
|---|---|---|---|---|
| buffered_flush | 16.45 | 1.0 | 1.0 | 1404172 |
| raw_bufsize0 | 16.47 | 0.897 | 1.002 | 1404172 |
| os_write | 17.07 | 0.846 | 1.124 | 1404172 |

| e2e 120f | median fps | best | paired fps | paired CPU | KiB/f |
|---|---|---|---|---|---|
| control_direct | 19.32 | 20.729 | 1.0 | 1.0 | 38.0 |
| combo_direct | 22.22 | 22.597 | 1.148 | 1.0 | 38.4 |
| product_ffmpegpipe | 14.15 | 14.943 | 0.721 | 1.774 | 39.6 |

Probe combo_direct: {"width": 3840, "height": 2160, "codec": "h264", "nb_frames": 120}
Note: mux_mkv_DIAG PSNR is a frame-alignment artifact of the compare (mkv timestamps), not a quality claim; slices/merange/input-opt outputs are bit-identical to control (see output_md5 in json) -- slices is ignored under sliced-threads (threads sets slice count).
