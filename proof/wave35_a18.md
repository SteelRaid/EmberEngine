# Wave35 A18-4 4K60 — NO: deblock bug fixed + chroma-me=0 + slices + segment-parallel measured same-session vs wave34 control; CPU x264 at 3840x2160 on this quota-shared GPU-less cell remains below 60fps e2e. See gap_vs_60 and paired ratios.

- Best headline: `control_wave34extra_t4` median **21.009 fps** (best single 25.918), gap vs 60 = 2.856x, 47.6 ms/frame vs 16.667 budget.
- Control (wave34 extra params) same-session median: 21.009 fps.
- Render+pipe ceiling: 131.22 fps (encode-bound).
- Bug fixed: `deblock=0` re-enabled deblocking (`deblock=1:0:0`); wave35 `no-deblock=1` + `chroma-me=0`, productised as `encoder_pipe.realtime_encode_kwargs()` / `encode_frames_parallel()`.

| config | median fps | best | paired ratio vs control | KiB/f |
|---|---|---|---|---|
| control_wave34extra_t4 | 21.009 | 25.154 | 1.0 | 35.4 |
| realtime_slices2_t4 | 20.621 | 22.281 | 0.898 | 36.2 |
| realtime_nodeblock_chroma0_t4 | 20.596 | 25.918 | 1.006 | 36.2 |
| seg2_chunk30_t2_realtime | 19.934 | 22.667 | 0.944 | 38.5 |

Diagnostics (not counted): realtime_deadzone32_TRADEOFF_t4 23.069 fps 29.8 KiB/f, realtime_allintra_keyint1_DIAG_t4 23.115 fps 101.5 KiB/f

PSNR 60f: {"control_wave34extra_t4": {"psnr_y": 49.606434, "psnr_u": 49.890266, "psnr_v": 49.177599, "psnr_average": 49.577205, "frames_compared": 60}, "realtime_nodeblock_chroma0_t4": {"psnr_y": 49.423167, "psnr_u": 49.882525, "psnr_v": 49.184907, "psnr_average": 49.455115, "frames_compared": 60}, "realtime_deadzone32_TRADEOFF_t4": {"psnr_y": 47.589596, "psnr_u": 49.923161, "psnr_v": 49.209388, "psnr_average": 48.150535, "frames_compared": 60}}
Encode-only profile: {"control_wave34extra_t4": {"runs": [{"wall_fps": 17.62, "cpu_s": 2.645, "cpu_ms_per_frame": 44.1}, {"wall_fps": 20.12, "cpu_s": 2.235, "cpu_ms_per_frame": 37.3}], "cpu_s_median": 2.44, "x264_deblock_option": "1:0:0", "x264_chroma_me_option": "1"}, "realtime_nodeblock_chroma0_t4": {"runs": [{"wall_fps": 18.65, "cpu_s": 2.408, "cpu_ms_per_frame": 40.1}, {"wall_fps": 23.22, "cpu_s": 1.923, "cpu_ms_per_frame": 32.0}], "cpu_s_median": 2.165, "x264_deblock_option": "0:0:0", "x264_chroma_me_option": "0"}}
Probe best: {"width": 3840, "height": 2160, "codec": "h264", "r_frame_rate": "60/1", "nb_frames": 120}
