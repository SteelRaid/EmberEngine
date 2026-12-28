# Wave33 A20 RAM — cold-import lazy split

Upstream `5a0eb6f0e22d` · fork snapshot `486b3064fe6b` (427 files) · load [1.89, 2.79, 2.67] -> [1.22, 2.35, 2.52]

VmHWM MiB (renderer alive), fresh subprocess/run, ABBA, LP/OMP=2, hero 1280x720 shadow1024 samples2 warmup+3. Bar: cold hero median VmHWM ratio <= 0.98. Baseline pre-split cold hero 193.31 vs 196.70 ratio 0.9828 (wave32: 0.9846).

| Arm / leg | Fork median (min-max) | Upstream median (min-max) | Δ | VmHWM ratio | RSS ratio | Blocks below | CI95 Δ | Speedup med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precompiled hero (n=16/side) | 189.81 (189.56-190.52) | 196.11 (195.73-196.66) | -6.30 | 0.9679 | 0.9684 | 8/8 | [-6.59, -5.97] | 1.762x |
| precompiled identical (n=8/side) | 190.34 (190.03-190.75) | 196.03 (195.84-196.59) | -5.69 | 0.9710 | 0.9717 | 4/4 | [-6.20, -5.49] | 2.315x |
| cold hero (n=16/side) | 191.55 (190.98-192.25) | 196.32 (195.70-198.59) | -4.77 | 0.9757 | 0.9765 | 8/8 | [-5.06, -4.47] | 2.399x |
| cold identical (n=8/side) | 191.09 (190.64-194.31) | 196.33 (195.52-196.52) | -5.24 | 0.9733 | 0.9741 | 4/4 | [-5.47, -2.98] | 3.892x |

**Cold hero ratio <= 0.98: YES** (0.9757). Limits: llvmpipe software GL; absolute VmHWM does not transfer to a real GPU/N3060, paired ABBA diffs are the result; hero leg scenes differ (fork golden spec vs upstream hand-built); identical-scene leg isolates renderer/core; concurrent swarm load inflates frame ms / speedup; RAM medians + ABBA blocks are the guard; RAM reduction is last overall: this leg only moves the cold-compile peak; retained code when every lazy sibling is loaded is unchanged (no feature removed).
