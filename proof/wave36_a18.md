# Wave36 A18-4 4K60 — NO: HW encoders all fail to open (no device/driver); tunes/sliced-threads measured; qp24+sliced is a real quality-matched gain but CPU x264 at 3840x2160 on this quota-shared GPU-less cell remains below 60fps e2e. Needs HW encoder / more CPU quota / accepted quality tradeoff.

- Best headline: `cqp24_sliced_slices6_t6` median **49.882 fps**, gap vs 60 = 1.203x. Control (wave35 realtime crf28) same-session median 41.374 fps.
- Render+pipe ceiling: 306.32 fps (encode-bound).
- HW: h264_vaapi=unavailable; h264_nvenc=unavailable; h264_qsv=unavailable; hevc_vaapi=unavailable; hevc_nvenc=unavailable; hevc_qsv=unavailable; h264_v4l2m2m=unavailable.

| e2e config | median fps | best | paired vs control | KiB/f |
|---|---|---|---|---|
| cqp24_sliced_slices6_t6 | 49.882 | 50.235 | 1.169 | 38.0 |
| cqp24_t4 | 48.705 | 52.584 | 1.177 | 37.5 |
| cqp24_sliced_slices4_t4 | 48.158 | 56.415 | 1.2 | 37.8 |
| seg2_chunk30_t2_cqp24_sliced | 44.136 | 46.0 | 1.1 | 41.2 |
| control_rt_crf28_t4 | 41.374 | 42.664 | 1.0 | 36.2 |

| encode-only 60f | fps med | CPU s med | paired CPU | KiB/f | PSNR |
|---|---|---|---|---|---|
| control_rt_crf28_t4 | 45.92 | 1.954 | 1.0 | 37.1 | 49.455115 |
| sliced_threads1 | 52.16 | 1.721 | 0.923 | 37.4 | 49.44726 |
| tune_zerolatency | 50.56 | 1.738 | 0.889 | 37.4 | 49.44726 |
| tune_fastdecode | 48.08 | 1.877 | 0.991 | 37.1 | 49.455115 |
| t2 | 48.73 | 1.752 | 0.897 | 37.1 | 49.455115 |
| t8 | 43.54 | 2.011 | 1.054 | 37.1 | 49.455115 |
| cqp24 | 60.19 | 1.501 | 0.756 | 38.8 | 49.701441 |
| cqp24_sliced_slices4 | 64.77 | 1.378 | 0.73 | 39.0 | 49.684158 |
| cqp24_sliced_slices6_t6 | 60.48 | 1.429 | 0.776 | 39.3 | 49.704631 |
| cqp28_TRADEOFF | 64.97 | 1.378 | 0.705 | 24.1 | 46.725747 |
| mpeg4_q5_TRADEOFF | 58.13 | 1.453 | 0.818 | 50.9 | 47.515031 |

Diagnostics not counted: {"repeat_frame_ceiling_fps_DIAG_not_counted": 71.88}
Probe best: {"width": 3840, "height": 2160, "codec": "h264", "r_frame_rate": "60/1", "nb_frames": 120}
