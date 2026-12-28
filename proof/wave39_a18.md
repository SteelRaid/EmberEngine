# Wave39 A18-4 4K60 — NO: remaining legitimate candidates measured paired PSNR-gated; no proven gain beyond noise / alt codecs and parallel do not close the gap on this GPU-less quota cell. Needs HW encoder / more CPU quota / accepted quality tradeoff.

- e2e control median **26.73 fps** (gap 2.245x vs 60; wave36 49.882), challenger `lookahead_threads0` median 31.45 fps, paired fps 1.066, PSNR control 49.32202 vs challenger 49.32202.
- Render+pipe ceiling 100.02 fps (encode-bound). Best counted=dct_decimate1_explicit, proven gain=False.
- Probe challenger: {"width": 3840, "height": 2160, "codec": "h264", "nb_frames": 120}

## Encode-only 60f x5

| config | fps med | paired CPU | paired fps | KiB/f | PSNR | counted |
|---|---|---|---|---|---|---|
| control_qp24_sliced_t6 | 26.04 | 1.0 | 1.0 | 39.3 | 49.704631 | True |
| thread_input0 | 25.07 | 1.053 | 1.031 | 39.3 | 49.704631 | True |
| lookahead_threads0 | 25.23 | 1.004 | 0.969 | 39.3 | 49.704631 | True |
| ti0_lat0 | 31.46 | 1.018 | 1.173 | 39.3 | 49.704631 | True |
| dct_decimate1_explicit | 36.75 | 0.984 | 1.295 | 39.3 | 49.704631 | True |
| sliced_t12 | 35.05 | 1.039 | 1.028 | 40.5 | 49.714501 | True |
| sliced_t4 | 39.28 | 0.967 | 1.122 | 39.0 | 49.684158 | False |
| frame_thread_t6 | 35.83 | 1.119 | 1.366 | 38.8 | 49.701441 | False |
| frame_thread_t4 | 40.02 | 1.019 | 1.336 | 38.8 | 49.701441 | False |
| low_delay_flag | 34.46 | 1.036 | 1.243 | 39.3 | 49.704631 | True |
| fflags_nobuffer | 43.05 | 0.942 | 1.228 | 38.9 | 40.412926 | False |
| all_intra_keyint1_DIAG | 42.04 | 0.965 | 1.171 | 179.3 | 53.887756 | False |
| file_input_DIAG | 27.17 | 1.026 | 1.152 | 39.3 | 49.704631 | False |

## Confirm lookahead-threads=0 60f x7

| config | fps med | paired CPU | paired fps | KiB/f | PSNR | counted |
|---|---|---|---|---|---|---|
| control_qp24_sliced_t6 | 39.2 | 1.0 | 1.0 | 39.3 | 49.704631 | True |
| lookahead_threads0 | 39.88 | 0.988 | 1.009 | 39.3 | 49.704631 | True |
| lat0_t8 | 39.89 | 0.947 | 1.039 | 39.6 | 49.712683 | True |
| lat0_t12 | 35.77 | 1.035 | 0.902 | 40.5 | 49.714501 | True |

## Segment-parallel 60f x3

| config | fps med | paired CPU | paired fps | KiB/f | PSNR | counted |
|---|---|---|---|---|---|---|
| control_qp24_sliced_t6 | 23.92 | 1.0 | 1.0 | 39.3 | 49.704631 | True |
| seg2_t3 | 12.32 | 1.152 | 0.515 | 41.1 | 50.038727 | True |
| seg3_t2 | 22.48 | 1.286 | 0.953 | 43.5 | 50.315961 | False |
| seg4_t2 | 19.0 | 1.299 | 0.794 | 45.7 | 50.481955 | False |

## Alt codecs 30f x2 (DIAG, never counted)

| config | fps med | paired CPU | paired fps | KiB/f | PSNR | counted |
|---|---|---|---|---|---|---|
| control30 | 34.08 | 1.0 | 1.0 | 41.3 | 50.205554 | False |
| svtav1_p13_qp28 | 5.36 | 4.619 | 0.153 | 18.0 | 45.596028 | False |
| vp9_rt_cpu8_crf20 | 7.88 | 3.223 | 0.224 | 67.3 | 52.087546 | False |
| x265_ultrafast_qp24 | 5.98 | 5.481 | 0.18 | 23.7 | 47.760975 | False |
| mpeg4_q3 | 20.99 | 1.048 | 0.658 | 77.6 | 50.910788 | False |
| mjpeg_q3 | 19.32 | 1.633 | 0.59 | 241.1 | 51.569957 | False |

## e2e 120f x3

| config | median fps | best | paired fps | paired CPU | KiB/f | PSNR |
|---|---|---|---|---|---|---|
| control_direct | 26.73 | 33.671 | 1.0 | 1.0 | 38.0 | 49.32202 |
| lookahead_threads0 | 31.45 | 36.193 | 1.066 | 0.926 | 38.0 | 49.32202 |
